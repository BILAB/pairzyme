"""pairzyme CLI entrypoint.

Each sub-command is intentionally thin — argument plumbing only — and
delegates the actual chemistry to module-level functions in `aam/`,
`docking/`, `scoring/`, `validation/`, `receptor/`, `af3/`.

Current surface (6 verbs, fully flat — no sub-sub-cmds):
    map        — AAM mapping (RXNMapper / SLAPMapper / MCS / auto)
    predict    — single cmd with `--steps prepare,run,collect`
                 (AF3 / Boltz backend; backend-agnostic collect)
    build      — end-to-end coupled-multistate dock (yaml `backend:` field
                 dispatches to AF3 / Boltz)
    curate     — receptor curation (AF3-skip mode for apo / analogue /
                 homologue / product PDBs) + optional `--verify-smiles`
                 for atom-order substruct check
    validate   — structural check of a docked complex + SMILES↔atom mapping
    run        — one-command end-to-end (map → predict → build → validate
                 → record), emits SESSION_LOG + REPORT
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from . import __version__
from .defaults import (
    DEFAULT_HEAVY_ATOM_RMSD_THRESH_A,
    DEFAULT_KEEP_STATIC_ENTITIES,
    DEFAULT_RXN_CENTER_RMSD_THRESH_A,
)


@click.group()
@click.version_option(__version__, prog_name="pairzyme")
def cli() -> None:
    """PairZyme: AF3-guided reaction-aware multistate enzyme complex initializer."""


@cli.command("preflight")
@click.option("--mode", type=click.Choice(["existing", "af3", "docking"]), default="existing")
@click.option("--run-config", type=click.Path(path_type=Path, exists=True), default=None)
def preflight_cli(mode: str, run_config: Path | None) -> None:
    """Check prerequisites without running inference or docking."""
    from .preflight import preflight

    result = preflight(mode, run_config)
    click.echo(json.dumps(result, indent=2))
    raise SystemExit(0 if result["ok"] else 1)


@cli.command("handoff")
@click.option("--complex-pdb", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--smiles", default=None, help="reference SMILES of the ligand")
@click.option("--ligand-chain", default="X", show_default=True)
@click.option("--ligand-resseq", default=None,
              help="residue number (with insertion code) of the ligand, when its chain holds several molecules")
@click.option("--components", type=click.Path(path_type=Path, exists=True), default=None,
              help="components.json of a build with several molecules; checks every one (instead of --smiles)")
@click.option("--state", default=None, help="state of --components that the complex shows, e.g. R")
@click.option("--source", "sources", type=click.Path(path_type=Path, exists=True), multiple=True,
              help="Provenance file to include; repeat for mapping, config, seed/log and source metadata.")
@click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
def handoff_cli(complex_pdb: Path, smiles: str | None, ligand_chain: str, ligand_resseq: str | None,
                components: Path | None, state: str | None,
                sources: tuple[Path, ...], out_dir: Path) -> None:
    """Package a validated complex, mapping and provenance for review before mdflow."""
    from .handoff import prepare_handoff

    if (smiles is None) == (components is None):
        raise click.UsageError("give either --smiles or --components")
    molecules = None
    if components is not None:
        table = json.loads(components.read_text())
        if state not in table:
            raise click.UsageError(f"--state must be one of {sorted(table)}")
        molecules = table[state]
        sources = (*sources, components)
    try:
        result = prepare_handoff(complex_pdb, smiles, out_dir, ligand_chain=ligand_chain,
                                 ligand_resseq=ligand_resseq, components=molecules, sources=sources)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))
    raise SystemExit(1 if result["status"] == "rejected" else 0)


@cli.command("mdflow-input")
@click.option("--spec", "spec_path", type=click.Path(path_type=Path, exists=True), required=True,
              help="YAML: complex, protein chains, components with intended-state SMILES, placed atoms, restraints.")
@click.option("--out", "out_dir", type=click.Path(path_type=Path), required=True)
@click.option("--parameterize", is_flag=True,
              help="Run antechamber (GAFF2, ABCG2 unless charge_method is set) and parmchk2 for each component.")
@click.option("--amber-bin", type=click.Path(path_type=Path, exists=True, file_okay=False), default=None,
              help="Directory holding antechamber/parmchk2 when they are not on PATH.")
def mdflow_input_cli(spec_path: Path, out_dir: Path, parameterize: bool, amber_bin: Path | None) -> None:
    """Write mdflow input (complex PDB, components with H, placed atoms, system.yaml) from a reviewed complex."""
    from .mdflow_input import build_mdflow_input

    try:
        result = build_mdflow_input(spec_path, out_dir, parameterize_components=parameterize,
                                    amber_bin=amber_bin)
    except (ValueError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))
    raise SystemExit(1 if result["status"] != "ready_for_mdflow_prepare" else 0)


@cli.command("mdflow-restraints")
@click.option("--input", "input_dir", type=click.Path(path_type=Path, exists=True, file_okay=False),
              required=True, help="Directory written by `pairzyme mdflow-input`.")
@click.option("--prepared", type=click.Path(path_type=Path, exists=True), required=True,
              help="mdflow's prepared PDB (run/a_top/complex.pdb).")
@click.option("--config", type=click.Path(path_type=Path, exists=True), default=None,
              help="mdflow config to update (default: INPUT/system.yaml).")
def mdflow_restraints_cli(input_dir: Path, prepared: Path, config: Path | None) -> None:
    """Resolve requested restraint atoms to mdflow topology residue numbers and write them into system.yaml."""
    from .mdflow_input import resolve_restraints

    try:
        result = resolve_restraints(input_dir, prepared, config)
    except (ValueError, KeyError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2))


@cli.command()
@click.option(
    "--reaction-smiles",
    "-r",
    required=True,
    help="reaction SMILES, e.g. 'CC(=O)O.CO>>CC(=O)OC.O'",
)
@click.option(
    "--out",
    "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="optional JSON output",
)
@click.option(
    "--mapper",
    type=click.Choice(["rxnmapper", "slap", "mcs", "auto"]),
    default="rxnmapper",
    show_default=True,
    help="AAM tool: `rxnmapper` (transformer, Schwaller 2021), `slap` "
    "(deterministic graph matching, Koda 2025), or `mcs` (deterministic "
    "MCS-based per-fragment mapping + heuristic migration matching, "
    "2026-05-12). MCS is recommended for group-transfer reactions where "
    "RXNMapper/SLAP can mis-interpret cofactor methyl/prenyl migration.",
)
@click.option(
    "--analyzer",
    type=click.Choice(["off", "atom-flow"]),
    default="atom-flow",
    show_default=True,
    help="Post-hoc analyzer over the AAM output. `atom-flow` (default) "
    "classifies each atom as stationary / migrating / leaving / arriving "
    "based on map_num diff and neighbor set diff between R and P sides. "
    "Works across all 3 mappers, mapper-independent.",
)
def map(reaction_smiles: str, out: Path | None, mapper: str, analyzer: str) -> None:
    """Run RXNMapper / SLAPMapper / MCS on one reaction SMILES and print bond changes + atom flow."""
    from .aam.bond_changes import extract_bond_changes

    if mapper == "rxnmapper":
        from .aam.rxnmapper_wrap import map_reaction

        res = map_reaction(reaction_smiles)
        mapped = res.mapped_rxn
        confidence = res.confidence
    elif mapper == "slap":
        from slapmapper.aam import SlapAAM  # type: ignore[import-not-found]

        m = SlapAAM(binary=True)
        m.map_smiles(reaction_smiles)
        if not m.results:
            raise click.UsageError(
                "SLAPMapper returned no mapping. Check input SMILES is parseable."
            )
        mapped = m.results[0]["smiles"]
        # SLAPMapper has no probabilistic confidence; report the inverse of the
        # mapping "val" (= cost) as an approximation, capped at 1.0.
        val = float(m.results[0].get("val", 0))
        confidence = 1.0 / (1.0 + val / 10.0)
    elif mapper == "mcs":
        from .aam.mcs_mapper import map_reaction_mcs

        r = map_reaction_mcs(reaction_smiles)
        mapped = r.mapped_rxn
        confidence = r.confidence
    elif mapper == "auto":
        # 3 backend × 2 mode → consistency check + ensemble vote.
        # User 2026-05-12: 「multi と per-fragment の一致 check + 3 backend
        # 全会一致なら final、不一致なら warning + 不一致 mapping を提示」.
        from .aam.auto_mapper import map_reaction_auto

        r = map_reaction_auto(reaction_smiles)
        mapped = r.mapped_rxn
        confidence = r.confidence
        click.echo(
            f"# auto-mapper: ensemble={r.ensemble_status} ({r.n_agree}/3 agree, "
            f"{r.n_backends_consistent}/3 self-consistent); "
            f"distinct mappings = {len(r.mappings)}.",
            err=True,
        )
        for w in r.warnings:
            click.echo(f"# WARNING: {w}", err=True)
        if r.ensemble_status != "unanimous":
            click.echo(
                f"# {len(r.mappings)} distinct mappings will be exposed; "
                "downstream coupled-dock should try each.",
                err=True,
            )
            for i, mp in enumerate(r.mappings):
                click.echo(
                    f"#   mapping[{i}]: source={mp.source_mapper}/{mp.source_mode}, "
                    f"signature={mp.signature}, conf={mp.confidence:.3f}",
                    err=True,
                )
    else:
        raise click.UsageError(f"unknown mapper: {mapper}")

    bcs = extract_bond_changes(mapped)
    r_smi, p_smi = mapped.split(">>", 1)
    payload = {
        "input": reaction_smiles,
        "mapped_rxn": mapped,
        "mapped_smiles": {"R": r_smi, "P": p_smi},
        "sides": ["R", "P"],
        "confidence": confidence,
        "mapper": mapper,
        "bond_changes": [
            {"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind} for b in bcs
        ],
    }
    if mapper == "mcs":
        payload["alternatives"] = r.alternatives
        if r.n_unmapped:
            click.echo(f"map: {r.n_unmapped} heavy atoms have no partner; add the missing molecules "
                       "(leaving group, water) to the reaction SMILES", err=True)
        if r.alternatives:
            click.echo(f"map: {len(r.alternatives)} other mappings change as few bonds; the structures alone do "
                       "not decide between them. Compare `bond_changes` with the known mechanism and take the "
                       "right one from `alternatives`", err=True)
    if analyzer == "atom-flow":
        from .aam.atom_flow import classify_atom_flow
        payload["atom_flow"] = classify_atom_flow(mapped)
    # When auto-mapper produced multiple distinct mappings, expose them all
    # so downstream coupled-dock can try each (user 2026-05-12).
    if mapper == "auto":
        payload["ensemble_status"] = r.ensemble_status
        payload["n_agree"] = r.n_agree
        payload["n_backends_consistent"] = r.n_backends_consistent
        payload["warnings"] = r.warnings
        payload["mappings"] = [
            {
                "mapped_rxn": m.mapped_rxn,
                "bond_changes": m.bond_changes,
                "confidence": m.confidence,
                "source_mapper": m.source_mapper,
                "source_mode": m.source_mode,
                "signature": list(m.signature),
            }
            for m in r.mappings
        ]
        payload["per_backend"] = r.per_backend
    out_str = json.dumps(payload, indent=2)
    click.echo(out_str)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(out_str)


def _predict_prepare(loaded: dict, chosen: str, out_dir: Path,
                     launcher: Path | None, run_config_path: Path | None) -> dict:
    from .backends import get_backend

    backend_obj = get_backend(chosen)
    inputs = loaded["inputs"]
    if inputs is None:
        raise click.UsageError("prediction needs backend, protein_fasta, ligand_entities, "
                               "state_composition and seeds in the YAML")
    prep_dir = out_dir / "prepared"
    prep_dir.mkdir(parents=True, exist_ok=True)
    paths = backend_obj.prepare(inputs, prep_dir)

    launcher_written = None
    if launcher is not None:
        if chosen != "af3":
            raise click.BadParameter(
                f"--launcher is AF3-only (current backend = {chosen})"
            )
        if run_config_path is None:
            raise click.BadParameter("--launcher requires --run-config")
        from .af3.config import AF3RunConfig
        from .af3.local_runner import write_launcher

        cfg = AF3RunConfig.from_yaml(run_config_path)
        write_launcher(launcher, cfg)
        launcher_written = str(launcher)

    return {
        "case": inputs.case,
        "states": list(inputs.state_composition.keys()),
        "seeds": inputs.seeds,
        "jobs_written": len(paths),
        "prepared_dir": str(prep_dir),
        "launcher": launcher_written,
    }


def _predict_run(loaded: dict, chosen: str, out_dir: Path,
                 run_config_path: Path | None, timeout: int | None) -> dict:
    from .backends import get_backend

    input_dir = out_dir / "prepared"
    run_dir = out_dir / "runs"
    if not input_dir.exists():
        raise click.UsageError(
            f"--steps=run needs {input_dir} (output of prepare step). "
            "Run with --steps=prepare,run or point --out at a dir where prepare already ran."
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    if chosen == "af3":
        if run_config_path is None:
            raise click.BadParameter(
                "--backend=af3 + --steps=run requires --run-config (AF3 install paths)"
            )
        from .af3.config import AF3RunConfig
        from .af3.local_runner import run_af3_jobs

        cfg = AF3RunConfig.from_yaml(run_config_path)
        results = run_af3_jobs(input_dir, run_dir, cfg, timeout=timeout)
        failures = [r for r in results if r.returncode != 0]
        if failures:
            raise click.ClickException(
                f"AF3 failed for {len(failures)}/{len(results)} jobs; "
                f"see {run_dir}/*/run.json and stderr.log"
            )
        return {
            "input_dir": str(input_dir),
            "run_dir": str(run_dir),
            "jobs": [
                {"json": r.json_path.name, "rc": r.returncode,
                 "tail": r.stdout_tail[-200:]}
                for r in results
            ],
        }
    backend_obj = get_backend(chosen)
    cfg_dict = {**loaded["cfg"], "output_dir": str(run_dir)}
    backend_obj.run(input_dir, cfg_dict)
    return {"input_dir": str(input_dir), "run_dir": str(run_dir)}


def _predict_collect(out_dir: Path, inputs: tuple[Path, ...],
                     ligand_resname: str | None) -> dict:
    from .receptor.curator import curate_receptor

    collect_in: list[Path]
    if inputs:
        collect_in = list(inputs)
    else:
        # default: collect from the run step's output
        run_dir = out_dir / "runs"
        if not run_dir.exists():
            raise click.UsageError(
                f"--steps=collect needs either positional INPUTS or {run_dir} (output of run step)."
            )
        collect_in = [run_dir]
    receptors_dir = out_dir / "receptors"
    receptors_dir.mkdir(parents=True, exist_ok=True)

    files: list[tuple[Path, Path]] = []
    for entry in collect_in:
        if entry.is_dir():
            for ext in ("*.cif", "*.mmcif", "*.pdb", "*.ent"):
                for f in sorted(entry.rglob(ext)):
                    files.append((f, entry))
        else:
            files.append((entry, entry.parent))
    if not files:
        raise click.ClickException("no PDB / CIF files found")

    rows: list[dict] = []
    used_targets: set[str] = set()
    for src, anchor in files:
        try:
            rel = src.relative_to(anchor).with_suffix("")
            stem = "_".join(rel.parts) if rel.parts else src.stem
        except ValueError:
            stem = src.stem
        target_name = stem
        i = 2
        while target_name in used_targets:
            target_name = f"{stem}_{i}"
            i += 1
        used_targets.add(target_name)
        target = receptors_dir / target_name
        try:
            cur = curate_receptor(
                src,
                target,
                source_mode="af3",
                ligand_resnames=[ligand_resname] if ligand_resname else None,
            )
        except ValueError as e:
            rows.append({"input": str(src), "error": str(e)})
            continue
        rows.append({
            "input": str(src),
            "receptor": str(cur.receptor_pdb),
            "pocket_center": cur.pocket_center,
            "ligand_resname": cur.ligand_resname,
            "static_entities_kept": cur.static_entities_kept,
        })
    return {"receptors_dir": str(receptors_dir), "curated": rows}


@cli.command()
@click.argument(
    "extra_inputs",
    nargs=-1,
    type=click.Path(path_type=Path, exists=True),
)
@click.option(
    "--config", "config_path",
    type=click.Path(path_type=Path, exists=True),
    help="backend-agnostic build YAML; `backend:` field selects af3 / boltz "
         "unless --backend overrides. Required for prepare/run steps; optional "
         "for collect-only (when positional INPUTS are given).",
)
@click.option(
    "--out", "-o", "out_dir",
    required=True, type=click.Path(path_type=Path),
    help="output root: writes `<out>/prepared/`, `<out>/runs/`, `<out>/receptors/`",
)
@click.option(
    "--backend",
    type=click.Choice(["af3", "boltz"], case_sensitive=False),
    default=None,
    help="override yaml's `backend:` field; default = use yaml's backend",
)
@click.option(
    "--steps",
    default="prepare,run,collect",
    show_default=True,
    help="comma-separated subset of {prepare,run,collect}; runs in fixed order",
)
@click.option(
    "--run-config", "run_config_path",
    default=None, type=click.Path(path_type=Path, exists=True),
    help="AF3 run config YAML (af3_dir / db_dir / hmmer_bindir / preflight); "
         "needed for AF3 prepare/run.",
)
@click.option(
    "--launcher", default=None, type=click.Path(path_type=Path),
    help="optional bash launcher target (AF3 prepare; requires --run-config)",
)
@click.option(
    "--timeout", default=None, type=int,
    help="per-job wallclock cap in seconds (AF3 run step only)",
)
@click.option(
    "--ligand-resname", default=None,
    help="ligand 3-letter resname for collect step; auto-detected if omitted",
)
def predict(
    extra_inputs: tuple[Path, ...],
    config_path: Path | None,
    out_dir: Path,
    backend: str | None,
    steps: str,
    run_config_path: Path | None,
    launcher: Path | None,
    timeout: int | None,
    ligand_resname: str | None,
) -> None:
    """Structure prediction: prepare → run → collect (subset selectable).

    Default runs all three steps from a build YAML. Pass `--steps collect`
    with positional INPUTS (PDB / CIF files or directories) to curate an
    existing prediction set without re-running.

    Output layout:

      <out>/prepared/    backend-specific input files (af3 JSON / boltz YAML)
      <out>/runs/        per-job backend output directories
      <out>/receptors/   curated receptor.pdb + pocket.json per model
    """
    from .common.yaml_loader import load_config

    requested = [s.strip().lower() for s in steps.split(",") if s.strip()]
    valid = {"prepare", "run", "collect"}
    unknown = set(requested) - valid
    if unknown:
        raise click.BadParameter(
            f"--steps has unknown values: {sorted(unknown)} "
            f"(valid: prepare, run, collect)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {"steps": requested, "out_dir": str(out_dir)}

    loaded: dict | None = None
    chosen: str | None = None
    if "prepare" in requested or "run" in requested:
        if config_path is None:
            raise click.UsageError("--config is required for prepare/run steps")
        loaded = load_config(config_path)
        yaml_backend = loaded["backend"]
        chosen = (backend or yaml_backend).lower()
        if chosen != yaml_backend.lower():
            click.echo(
                f"--backend={chosen} overrides yaml `backend: {yaml_backend}`",
                err=True,
            )
        summary["backend"] = chosen

    # prepare → run → collect, in fixed order regardless of --steps order
    if "prepare" in requested:
        assert loaded is not None and chosen is not None
        summary["prepare"] = _predict_prepare(
            loaded, chosen, out_dir, launcher, run_config_path,
        )
    if "run" in requested:
        assert loaded is not None and chosen is not None
        summary["run"] = _predict_run(
            loaded, chosen, out_dir, run_config_path, timeout,
        )
    if "collect" in requested:
        summary["collect"] = _predict_collect(out_dir, extra_inputs, ligand_resname)

    click.echo(json.dumps(summary, indent=2))


@cli.command("build")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="coupled-mode build YAML (see plan/coupled_dock_v3.md §3)",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="root directory for predict / receptors / docked / FINAL",
)
@click.option(
    "--reactive-dock",
    type=click.Choice(["gauss", "multiseed", "tether"], case_sensitive=False),
    default="multiseed",
    show_default=True,
    help=(
        "Near-attack conformation (NAC) search mode for coupled-dock. "
        "`gauss` = gnina --user_grid spatial ligand bias; it has no "
        "ligand-atom selector, so assess named reactive geometry separately. "
        "`multiseed` = multi-seed gnina + NAC distance filter + reranking "
        "(default). "
        "`tether` = bridge-bond dummy SMILES embedding + stereo enum + split. "
        "Overrides yaml-side `coupled.{bias_grid|multipass|bridge_dock}.enabled` "
        "so exactly one mode is active. If yaml lacks the chosen block, the "
        "CLI default (multiseed) silently falls back to yaml's enabled flags; "
        "an explicit non-default selection errors out."
    ),
)
@click.option(
    "--gauss-strength",
    type=click.FloatRange(min=0.0),
    default=0.5,
    show_default=True,
    help=(
        "Gaussian well depth magnitude (kcal/mol) for --reactive-dock=gauss. "
        "Sign is fixed negative (attractive) — pass a positive number. "
        "Ignored when --reactive-dock != gauss."
    ),
)
@click.option(
    "--relax/--no-relax",
    default=False,
    show_default=True,
    help=(
        "Post-dock UFF clash relax on the final candidate complex. "
        "OFF by default. The current OpenBabel UFF backend hardcodes "
        "side-chain twin restraint k=50000. ON: multi-state uses NEB-like dual UFF "
        "(`neb_uff_relax`); single-state uses pocket UFF (`pocket_uff_relax`). "
        "Coupled mode only; overrides yaml-side "
        "`coupled.{neb_uff_relax,pocket_uff_relax}` when given."
    ),
)
@click.option(
    "--relax-strength",
    type=click.FloatRange(min=0.0),
    default=1.0,
    show_default=True,
    help=(
        "NEB-like inter-state MCS-pair restraint strength (kcal/(mol·Å²)) "
        "for multi-state --relax. Default 1.0 = mild (slight pull toward "
        "R/P co-localized geometry without crushing ligand bonds). Higher "
        "= more aggressive coupling. NOTE: the current OpenBabel UFF "
        "backend hardcodes the per-constraint spring k=50000 internally; "
        "this CLI value is recorded but takes effect after the RDKit-"
        "backed NEB refactor (planned next iteration)."
    ),
)
@click.pass_context
def build(
    ctx: click.Context,
    config_path: Path,
    out_dir: Path,
    reactive_dock: str | None,
    gauss_strength: float | None,
    relax: bool,
    relax_strength: float,
) -> None:
    """Build R/P (/IM) complex(es) end-to-end via template-initialized coupled-
    multistate dock (predict → collect → dock → merge in one chain).

    Use `--reactive-dock multiseed` here to produce the R complex.
    `build-rp` produces a reaction-coordinate projection for mechanism review.
    Coupled P docking and `pair-search` compare independently docked states;
    `pair-search` preserves native endpoint components and transforms P into
    R's frame. Validate every endpoint against its own chemical state before
    downstream use.

    Output structure (flat enough to skim):

        <out>/predict/                       ← AF3/Boltz raw output + receptors
        <out>/complex_<state>_top<i>.pdb     ← merged complex per pose
        <out>/final_candidate_<state>_complex.pdb

    Backend (af3 / boltz) is picked from the yaml's ``backend:``
    field. See plan/coupled_dock_v3.md §3 for the yaml schema.
    """
    # Distinguish CLI default vs. user-explicit setting so we can silently
    # fall back to yaml-as-is when default --reactive-dock (= "multiseed")
    # hits a yaml that lacks the required block.
    rd_source = ctx.get_parameter_source("reactive_dock")
    rd_explicit = rd_source is not None and rd_source.name != "DEFAULT"
    _run_build_coupled(
        config_path,
        out_dir,
        reactive_dock=reactive_dock.lower() if reactive_dock else None,
        reactive_dock_explicit=rd_explicit,
        gauss_strength=gauss_strength,
        relax=relax,
        relax_strength=relax_strength,
    )


def _run_build_coupled(
    config_path: Path,
    out_dir: Path,
    *,
    reactive_dock: str | None = None,
    reactive_dock_explicit: bool = False,
    gauss_strength: float | None = None,
    relax: bool = True,
    relax_strength: float = 1.0,
) -> None:
    """Drive ``docking.coupled.run_coupled`` from a coupled-mode yaml.

    Expects the yaml to populate the seven coupled-mode top-level keys
    (see plan/coupled_dock_v3.md §3). map.json files referenced under
    ``maps:`` are expected to carry ``mapped_smiles`` per side so the
    AAM-tagged SMILES Mols can be reconstructed without running RXNMapper
    here.

    ``reactive_dock`` (CLI ``--reactive-dock``) overrides the yaml-side
    enabled flags of the three NAC enforcement variants so that exactly one
    is active:
      - "gauss"     → coupled.bias_grid (gnina Gaussian potential bias)
      - "multiseed" → coupled.multipass (multi-seed + NAC filter)
      - "tether"    → coupled.bridge_dock (bridge-bond dummy SMILES embed)
    ``gauss_strength`` overrides ``coupled.bias_grid.well_depth`` (sign forced
    negative) when ``reactive_dock == "gauss"``.
    """
    import json as _json

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from .common.yaml_loader import load_config
    from .docking.coupled import CoupledRunSpec, run_coupled
    from .defaults import (
        DEFAULT_COUPLED_TOP_SEED,
        DEFAULT_GNINA_EXHAUSTIVENESS,
        DEFAULT_GNINA_NUM_MODES,
    )

    loaded = load_config(config_path)
    coupled = loaded.get("coupled")
    if not coupled:
        raise click.UsageError(
            "build --coupled requires a yaml with coupled-mode keys "
            "(receptor / pocket_json / states / maps / coupled). "
            "See plan/coupled_dock_v3.md §3."
        )

    receptor = coupled.get("receptor")
    receptor_pool = coupled.get("receptors_pool")  # list of receptor paths to try
    # State-specific receptors (2026-05-12 user fix for bezA): when
    # `receptors: {R: <r_pdb>, P: <p_pdb>}` is given, each state docks
    # against its own receptor frame (= R-state with SAM-bound, P-state
    # with SAH-bound, matching the chemistry). Mutually exclusive with
    # `receptor:` single and `receptors_pool:` flat-pool modes.
    receptors_by_state = coupled.get("receptors")
    if receptor is None and not receptor_pool and not receptors_by_state:
        raise click.UsageError(
            "build --coupled needs `receptor:` (single shared), "
            "`receptors_pool:` (list of AF3-samples, flat), or "
            "`receptors: {R: ..., P: ...}` (state-specific per-state)."
        )

    states_block = coupled.get("states") or {}
    # A list names every molecule of the state; those builds go to docking/assembly.py.
    several = any(isinstance(v, list) for v in states_block.values())
    if not several:
        states_block = {state: Path(v) for state, v in states_block.items()}
    if not states_block:
        raise click.UsageError("yaml `states:` is required (state -> SDF path)")

    maps_block = coupled.get("maps") or []
    if not maps_block:
        raise click.UsageError(
            "yaml `maps:` is required (>=1 entry with `sides:` + `path:`)"
        )

    # Fail fast on v3.1-only options BEFORE doing any file I/O so the user
    # gets a single clean error message instead of a chain of unrelated
    # "file not found" complaints.
    opts_preflight = coupled.get("options") or {}
    if opts_preflight.get("uff_relax_clash"):
        raise click.UsageError(
            "yaml coupled.uff_relax_clash=true is a v3.1 deliverable "
            "(plan/coupled_dock_v3.md §1.10 Step 8); default OFF is the M1 MVP."
        )
    mfp_preflight = opts_preflight.get("multifragment_policy", "static-merge")
    if mfp_preflight != "static-merge":
        raise click.UsageError(
            f"coupled.multifragment_policy={mfp_preflight!r}: "
            "only `static-merge` is supported in M1 (plan §1.9). "
            "`independent` / `multi-root` are post-MVP."
        )

    # Pocket center / size: prefer pocket_json, then pocket_center+pocket_size.
    pocket_json = coupled.get("pocket_json")
    if pocket_json is not None:
        pocket = _json.loads(Path(pocket_json).read_text())
        pocket_center = tuple(float(v) for v in pocket["pocket_center"])
        pocket_size = tuple(
            float(v) for v in pocket.get("pocket_size", [22.0, 22.0, 22.0])
        )
    else:
        pc = coupled.get("pocket_center")
        ps = coupled.get("pocket_size")
        if pc is None or ps is None:
            raise click.UsageError(
                "yaml needs either pocket_json or both pocket_center+pocket_size"
            )
        pocket_center = tuple(float(v) for v in pc)
        pocket_size = tuple(float(v) for v in ps)

    if several:
        _run_build_assembly(loaded, out_dir, states_block, maps_block, pocket_center, pocket_size)
        return

    # AAM-tagged SMILES Mol per state, recovered from map.json[].mapped_smiles.
    aam_smiles_by_state: dict[str, object] = {}
    for entry in maps_block:
        sides = entry["sides"]
        map_path = entry["path"]
        try:
            map_doc = _json.loads(Path(map_path).read_text())
        except (OSError, _json.JSONDecodeError) as e:
            raise click.UsageError(f"map.json {map_path} unreadable: {e}") from e
        mapped = map_doc.get("mapped_smiles") or {}
        for side in sides:
            if side in aam_smiles_by_state:
                continue
            smi = mapped.get(side)
            if not smi:
                raise click.UsageError(
                    f"map.json {map_path} lacks mapped_smiles[{side!r}] "
                    "(coupled-dock needs the AAM-tagged SMILES of each state)"
                )
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                raise click.UsageError(
                    f"map.json {map_path}: cannot parse mapped_smiles[{side}] = {smi!r}"
                )
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            aam_smiles_by_state[side] = mol

    states = list(states_block.keys())
    opts = coupled.get("options") or {}

    # --reactive-dock CLI override: force exactly one of the three NAC variants
    # active, regardless of yaml settings. Empty string ("") disables override
    # (= keep yaml's enabled flags as-is). Phase D (multi-pair default) is a
    # follow-up extension; for now each mode handles the single reactive pair
    # declared in the relevant yaml block (or auto-derived from mapping).
    if reactive_dock:
        _MODE_TO_KEY = {"gauss": "bias_grid", "multiseed": "multipass", "tether": "bridge_dock"}
        target_key = _MODE_TO_KEY[reactive_dock]
        if target_key not in opts:
            if reactive_dock_explicit:
                # User explicitly asked for this mode but yaml is incomplete.
                # No silent SAM/CE fallback (that would mis-target non-SAM cofactors).
                raise click.UsageError(
                    f"--reactive-dock={reactive_dock} requires `coupled.{target_key}:` "
                    f"block in yaml (with cofactor/target atom specifics; defaults "
                    f"are NOT auto-filled to avoid silent mis-targeting on non-bezA "
                    f"systems). Either:\n"
                    f"  - add `coupled.{target_key}:` with the required sub-keys, or\n"
                    f"  - pass `--reactive-dock=\"\"` to keep yaml's enabled flags as-is."
                )
            # Default value but yaml omits the block → silently fall back to
            # yaml-as-is (= legacy behavior). Print info so the user knows
            # the default did not take effect.
            click.echo(
                f"--reactive-dock={reactive_dock} (default) is a no-op for this "
                f"yaml (no `coupled.{target_key}:` block); using yaml's enabled "
                f"flags as-is. Pass --reactive-dock=\"\" to silence this notice.",
                err=True,
            )
        else:
            for mk in _MODE_TO_KEY.values():
                blk = opts.get(mk)
                if isinstance(blk, dict):
                    blk["enabled"] = (mk == target_key)
            if reactive_dock == "gauss" and gauss_strength is not None:
                opts[target_key]["well_depth"] = -abs(float(gauss_strength))
                click.echo(
                    f"--reactive-dock=gauss --gauss-strength={gauss_strength}: "
                    f"overriding coupled.bias_grid.well_depth = "
                    f"{opts[target_key]['well_depth']}"
                )
            elif reactive_dock != "gauss" and gauss_strength is not None and gauss_strength != 0.5:
                click.echo(
                    "--gauss-strength ignored (only applies when "
                    f"--reactive-dock=gauss, got {reactive_dock})",
                    err=True,
                )
            click.echo(f"--reactive-dock={reactive_dock}: forcing {target_key} enabled, others disabled")

    # --relax CLI override (default ON): post-dock UFF clash relax. For
    # multi-state (R/P pair), apply NEB-like dual UFF (R+P simultaneous with
    # inter-state harmonic restraint). For single state, apply pocket UFF
    # (active-site clash removal with backbone fixed). --no-relax explicitly
    # disables both.
    if relax:
        if len(states) >= 2:
            opts["neb_uff_relax"] = True
            opts.setdefault("pocket_uff_relax", False)
            opts["neb_restraint_k"] = float(relax_strength)
            click.echo(
                f"--relax (default): {len(states)} states detected, enabling "
                f"coupled.neb_uff_relax=True (NEB-like dual UFF), "
                f"k={relax_strength} kcal/(mol·Å²) [openbabel backend ignores "
                f"k; recorded for RDKit-backed pass]"
            )
        else:
            opts["pocket_uff_relax"] = True
            click.echo(
                "--relax (default): 1 state, enabling coupled.pocket_uff_relax=True "
                "(active-site UFF, backbone fixed)"
            )
    else:
        # --no-relax: force both off (override any yaml-side True).
        opts["neb_uff_relax"] = False
        opts["pocket_uff_relax"] = False

    seed_state = opts.get("seed_state") or states[0]
    if seed_state not in states:
        raise click.UsageError(
            f"coupled.seed_state {seed_state!r} not in states ({states})"
        )

    bidirectional = bool(opts.get("bidirectional", False))
    top_seed = int(opts.get("top_seed", DEFAULT_COUPLED_TOP_SEED))
    symmetry_strategy = opts.get("symmetry_strategy", "auto")

    state_sdf = {s: Path(p) for s, p in states_block.items()}
    # Map.json path (single map for now — extended via maps_block when needed).
    first_map_path = Path(maps_block[0]["path"]) if maps_block else None

    # Byproduct SDFs per state — optional, MVP keeps it as []. The yaml
    # extension for static-merge byproducts is `coupled.byproducts: {state:
    # [path, ...]}` (post-M1; for now the user pre-merges into receptor or
    # leaves this empty).
    byproducts_block = opts.get("byproducts") or {}
    byproducts_by_state: dict[str, list[Path]] = {
        s: [Path(p) for p in (byproducts_block.get(s) or [])] for s in states
    }
    # Variant C wire-up (2026-05-12): yaml `coupled.cofactor_from_pdb` lets
    # the user point at a co-crystal PDB + resname; cli aligns to the
    # docking receptor (Kabsch CA) and writes the cofactor as a per-state
    # SDF in receptor frame, then appends to byproducts. This automates the
    # inject_cofactor.py manual workflow used in PHASE 9 bench_30 proper.
    cofactor_from_pdb = opts.get("cofactor_from_pdb")
    if cofactor_from_pdb:
        from .docking.cofactor_inject import resolve_cofactor_yaml
        anchor_receptor = receptor or (receptor_pool[0] if receptor_pool else None)
        if anchor_receptor is None:
            click.echo(
                "cofactor_from_pdb: no anchor receptor available — needs "
                "`receptor:` or `receptors_pool:` first; skipping",
                err=True,
            )
        else:
            receptor_pdb_by_state = {s: Path(anchor_receptor) for s in states}
            cof_dir = out_dir / "_cofactor_sdfs"
            extra = resolve_cofactor_yaml(cofactor_from_pdb, receptor_pdb_by_state, cof_dir)
            for s, paths in extra.items():
                byproducts_by_state.setdefault(s, []).extend(paths)
            click.echo(
                f"cofactor_from_pdb: extracted "
                f"{ {s: len(v) for s, v in extra.items()} } cofactor SDF(s) "
                f"(per state) aligned to {Path(anchor_receptor).name}"
            )

    # Variant L5 (PHASE 11 2026-05-12): multi-pass seed dock + NAC filter.
    # yaml `coupled.multipass: {enabled, n_seeds, nac_threshold_aa, ...}`.
    multipass_block = opts.get("multipass") or {}
    multipass_spec = None
    if multipass_block.get("enabled"):
        from .docking.multipass_seed import resolve_multipass_yaml
        multipass_spec = resolve_multipass_yaml(multipass_block)
        click.echo(
            f"multipass[L5] enabled: n_seeds={multipass_spec.n_seeds}, "
            f"nac_threshold_aa={multipass_spec.nac_threshold_aa}, "
            f"return_top_k={multipass_spec.return_top_k}, "
            f"cofactor={multipass_spec.cofactor_resname}/"
            f"{multipass_spec.cofactor_atom_name}"
        )

    # Variant L6c wire-up (PHASE 11 2026-05-12) — bridge-atom dummy-SMILES
    # dock + stereo enumeration. When ``coupled.bridge_dock.enabled``, the
    # substrate + cofactor are stitched by a single bond at the reactive
    # atom pair and docked as one large multi-fragment ligand; the bridge
    # forces reactive-atom proximity by construction. Stereoisomers of the
    # bridge bond's new chiral centers are enumerated and each is docked.
    # Short-circuits the standard run_coupled path with an L6c summary.
    bridge_dock_block = opts.get("bridge_dock") or {}
    if bridge_dock_block.get("enabled"):
        from .docking.bridge_smiles import (
            resolve_bridge_dock_yaml,
            run_bridge_dock,
        )

        anchor_receptor = (
            receptor
            or (receptor_pool[0] if receptor_pool else None)
            or (next(iter(receptors_by_state.values())) if receptors_by_state else None)
        )
        if anchor_receptor is None:
            raise click.UsageError(
                "bridge_dock.enabled: needs `receptor:` or `receptors_pool:` "
                "or `receptors:` to anchor the per-state receptor."
            )
        bridge_receptor_by_state: dict[str, Path] = (
            {s: Path(p) for s, p in receptors_by_state.items()}
            if receptors_by_state
            else {s: Path(anchor_receptor) for s in states}
        )
        bridge_specs = resolve_bridge_dock_yaml(
            bridge_dock_block,
            out_dir=out_dir,
            receptor_pdb_by_state=bridge_receptor_by_state,
            state_sdf=state_sdf,
            pocket_center=pocket_center,
            pocket_size=pocket_size,
            seed_state=seed_state,
            default_num_modes=int(opts.get("num_modes", DEFAULT_GNINA_NUM_MODES)),
            default_exhaustiveness=int(
                opts.get("exhaustiveness", DEFAULT_GNINA_EXHAUSTIVENESS)
            ),
            default_cpu=int(opts.get("cpu", 4)),
            default_seed=int(opts.get("seed", 42)),
        )
        bridge_summary_per_state: dict[str, dict] = {}
        for state, bridge_spec in bridge_specs.items():
            click.echo(
                f"bridge_dock[L6c] state={state}: "
                f"sub#{bridge_spec.sub_bridge_idx} - cof#{bridge_spec.cof_bridge_idx}, "
                f"enumerate_stereo={bridge_spec.enumerate_stereo}, "
                f"max_isomers={bridge_spec.max_stereoisomers}, "
                f"rank_by={bridge_spec.rank_by}"
            )
            bridge_result = run_bridge_dock(bridge_spec)
            bridge_summary_per_state[state] = {
                "spec": {
                    "state": state,
                    "sub_bridge_idx": bridge_spec.sub_bridge_idx,
                    "cof_bridge_idx": bridge_spec.cof_bridge_idx,
                    "enumerate_stereo": bridge_spec.enumerate_stereo,
                    "max_stereoisomers": bridge_spec.max_stereoisomers,
                    "rank_by": bridge_spec.rank_by,
                    "cofactor_sdf": str(bridge_spec.cofactor_sdf),
                },
                "n_candidates": len(bridge_result.candidates),
                "candidates": [
                    {
                        "stereo_index": c.stereo_index,
                        "smiles": c.smiles,
                        "affinity": c.affinity,
                        "nac_distance": c.nac_distance,
                        "sub_pdb": str(c.sub_pdb),
                        "cof_pdb": str(c.cof_pdb),
                    }
                    for c in bridge_result.candidates
                ],
                "best_stereo_index": (
                    bridge_result.best.stereo_index if bridge_result.best else None
                ),
                "best_nac_distance": (
                    bridge_result.best.nac_distance if bridge_result.best else None
                ),
                "best_affinity": (
                    bridge_result.best.affinity if bridge_result.best else None
                ),
            }
        bridge_summary = {
            "case": loaded["case"],
            "variant": "L6c_bridge_dock",
            "states": bridge_summary_per_state,
        }
        (out_dir / "summary_L6c.json").write_text(
            json.dumps(bridge_summary, indent=2)
        )
        click.echo(json.dumps(bridge_summary, indent=2))
        return


    # Variant L4 wire-up (PHASE 11) — gnina ``--user_grid`` bias on the
    # cofactor reactive atom. Resolved once here so both pool and non-pool
    # spec paths share the same BiasGridSpec. None when yaml omits the block
    # or sets ``enabled: false`` (= identity behaviour with PHASE 10).
    bias_grid_block = opts.get("bias_grid")
    if bias_grid_block is not None:
        from .docking.grid_bias import BiasGridSpec
        bias_grid_spec = BiasGridSpec.from_yaml(bias_grid_block)
        if bias_grid_spec is not None:
            click.echo(
                f"bias_grid: target={bias_grid_spec.target_resname}:"
                f"{bias_grid_spec.target_atom_name}, "
                f"well_depth={bias_grid_spec.well_depth:.2f} kcal/mol, "
                f"sigma={bias_grid_spec.sigma_aa:.2f} Å, "
                f"spacing={bias_grid_spec.spacing_aa:.2f} Å, "
                f"lambda={bias_grid_spec.user_grid_lambda:.2f}"
            )
    else:
        bias_grid_spec = None

    # Receptor pool: if a list, scan each and pick the AF3 sample that gives
    # the best (cR + cP, mcs_rmsd_pocket, sum_affinity) coupled-dock result.
    # User 2026-05-12: "AF3 由来 R/P pair も基質 RMSD で選ぶべき".
    if receptor_pool and not receptor:
        pool_results = []
        pool_selector = str(opts.get("pool_selector", "default")).lower()
        # Variant D (REC-1 from lit-review 2026-05-12): "reactive_distance"
        # selector prefers AF3 sample whose docked R/P pose minimizes the
        # AAM-derived reactive-atom distance. Falls back to default
        # (clash, mcs, aff) when bond_changes or complex PDB unavailable.
        for i, rec_path in enumerate(receptor_pool):
            sub_out = out_dir / f"pool_sample_{i}"
            spec_i = CoupledRunSpec(
                case=loaded["case"],
                states=states, seed_state=seed_state,
                state_sdf=state_sdf, state_aam_smiles_mol=aam_smiles_by_state,
                receptor_pdb=Path(rec_path),
                pocket_center=pocket_center, pocket_size=pocket_size,
                out_dir=sub_out,
                bidirectional=bidirectional, top_seed=top_seed,
                num_modes=int(opts.get("num_modes", DEFAULT_GNINA_NUM_MODES)),
                exhaustiveness=int(opts.get("exhaustiveness", DEFAULT_GNINA_EXHAUSTIVENESS)),
                cpu=int(opts.get("cpu", 4)),
                seed=int(opts.get("seed", 42)),
                ligand_resname=opts.get("ligand_resname", "UNL"),
                symmetry_strategy=symmetry_strategy,
                byproduct_sdfs_by_state=byproducts_by_state,
                map_json_path=first_map_path,
                neb_uff_relax=bool(opts.get("neb_uff_relax", False)),
                pocket_uff_relax=bool(opts.get("pocket_uff_relax", False)),
                neb_inner_radius_aa=float(opts.get("neb_inner_radius_aa", 8.0)),
                neb_outer_radius_aa=float(opts.get("neb_outer_radius_aa", 12.0)),
                neb_restrain_all_mcs=bool(opts.get("neb_restrain_all_mcs", True)),
                neb_restraint_k=float(opts.get("neb_restraint_k", 1.0)),
                pose_selector=str(opts.get("pose_selector", "default")),
                bias_grid=bias_grid_spec,
                multipass=multipass_spec,
            )
            try:
                result_i = run_coupled(spec_i)
            except Exception as exc:
                click.echo(
                    f"  pool sample {i} ({rec_path}) failed: {exc}", err=True
                )
                continue
            if result_i.final_candidate is None:
                continue
            fc = result_i.final_candidate
            clash_max = max(fc.clash_count.values())
            mcs_max = max(fc.mcs_rmsd_pocket.values())
            aff_sum = sum(fc.affinity_by_state.values())
            # Variant D: compute reactive-distance score from final_candidate
            # complex PDBs. NaN → fall back to default ordering for this sample.
            reactive_d = float("nan")
            if pool_selector == "reactive_distance" and first_map_path is not None:
                try:
                    from .docking.reactive_distance import reactive_distance_score
                    reactive_d = reactive_distance_score(
                        sub_out, first_map_path, states,
                        ligand_chain=opts.get("ligand_chain", "X"),
                    )
                except Exception as exc:
                    click.echo(
                        f"  pool sample {i} reactive_distance failed: {exc}",
                        err=True,
                    )
            if pool_selector == "reactive_distance":
                # Reactive_d first (lower = better), then clash/mcs/aff.
                # NaN is sorted last via math.isnan check.
                import math as _math
                rd_sort = float("inf") if _math.isnan(reactive_d) else reactive_d
                score_key = (rd_sort, clash_max, mcs_max, aff_sum)
            else:
                score_key = (clash_max, mcs_max, aff_sum)
            pool_results.append((score_key, i, rec_path, result_i, reactive_d))
        if not pool_results:
            raise click.UsageError(
                "receptors_pool: no sample produced a final candidate. "
                "Check that each receptor file exists + AAM mapping survives."
            )
        # Variant D v2 (2026-05-12): noise-vs-signal guard for pool selector
        # — symmetric to Variant E v2 (commit d934782). If reactive_d spread
        # across pool < pool_reactive_d_guard (default 1.0 Å), fall back to
        # default (clash, mcs, aff) ordering so a sub-noise rd difference
        # doesn't promote a structurally inferior receptor. orf2 PHASE 8
        # incident: rd spread 1.04 Å (barely above) picked sample with mcs_P
        # 2.59 over default's mcs_P 2.21 → R-RMSD 2.05→2.92 regression.
        # Loosening guard to 1.5 Å avoids that edge case.
        if pool_selector == "reactive_distance" and pool_results:
            rd_vals = [t[4] for t in pool_results if not float("nan") == t[4] and t[4] == t[4]]
            if rd_vals:
                rd_spread = max(rd_vals) - min(rd_vals)
                guard = float(opts.get("pool_reactive_d_guard", 1.5))
                if rd_spread <= guard:
                    # Re-sort by default (clash, mcs, aff); use rd as tie-breaker
                    click.echo(
                        f"receptors_pool[reactive_distance] guard fired: "
                        f"rd spread {rd_spread:.2f} Å <= {guard:.2f} Å, "
                        "falling back to default (clash, mcs, aff) ordering"
                    )
                    pool_results = [
                        ((t[0][1], t[0][2], t[0][3], t[0][0]), t[1], t[2], t[3], t[4])
                        for t in pool_results
                    ]
        pool_results.sort(key=lambda t: t[0])
        best = pool_results[0]
        if pool_selector == "reactive_distance":
            click.echo(
                f"receptors_pool[reactive_distance]: scanned "
                f"{len(receptor_pool)} samples, best = #{best[1]} "
                f"({best[2].name}), reactive_d={best[4]:.2f} Å, "
                f"clash={best[0][1]}, mcs={best[0][2]:.2f}, "
                f"sum_aff={best[0][3]:.2f}"
            )
        else:
            click.echo(
                f"receptors_pool: scanned {len(receptor_pool)} samples, "
                f"best = #{best[1]} ({best[2].name}), "
                f"score_key=(clash={best[0][0]}, mcs={best[0][1]:.2f}, "
                f"sum_aff={best[0][2]:.2f})"
            )
        # Copy best sub-output up to the main out_dir
        import shutil
        best_dir = best[3].summary_json.parent
        for fn in best_dir.iterdir():
            tgt = out_dir / fn.name
            if fn.is_file():
                shutil.copy(fn, tgt)
        result = best[3]
        # Skip the single-receptor path
        receptor = None
    else:
        receptor = receptor

    if receptor is None and not receptor_pool and not receptors_by_state:
        raise click.UsageError("internal: lost receptor handle")

    # State-specific receptors path (= use first state's receptor as
    # spec.receptor_pdb for backward compat, and pass full dict as
    # receptor_pdb_by_state for CoupledRunSpec to dispatch per-state).
    if receptors_by_state and receptor is None and not receptor_pool:
        # Use R-state receptor as the "anchor" for shared fields (= pocket
        # box, AAM, ligand prep); per-state receptor_pdb_by_state overrides
        # in run_coupled.
        receptor = receptors_by_state.get(seed_state) or list(receptors_by_state.values())[0]

    if receptor is not None:
        spec = CoupledRunSpec(
            case=loaded["case"],
            states=states,
            seed_state=seed_state,
            state_sdf=state_sdf,
            state_aam_smiles_mol=aam_smiles_by_state,
            receptor_pdb=Path(receptor),
            receptor_pdb_by_state=(
                {s: Path(p) for s, p in receptors_by_state.items()}
                if receptors_by_state else None
            ),
            pocket_center=pocket_center,
            pocket_size=pocket_size,
            out_dir=out_dir,
            bidirectional=bidirectional,
            top_seed=top_seed,
            num_modes=int(opts.get("num_modes", DEFAULT_GNINA_NUM_MODES)),
            exhaustiveness=int(opts.get("exhaustiveness", DEFAULT_GNINA_EXHAUSTIVENESS)),
            cpu=int(opts.get("cpu", 4)),
            seed=int(opts.get("seed", 42)),
            ligand_resname=opts.get("ligand_resname", "UNL"),
            symmetry_strategy=symmetry_strategy,
            byproduct_sdfs_by_state=byproducts_by_state,
            map_json_path=first_map_path,
            neb_uff_relax=bool(opts.get("neb_uff_relax", False)),
            pocket_uff_relax=bool(opts.get("pocket_uff_relax", False)),
            neb_inner_radius_aa=float(opts.get("neb_inner_radius_aa", 8.0)),
            neb_outer_radius_aa=float(opts.get("neb_outer_radius_aa", 12.0)),
            neb_restrain_all_mcs=bool(opts.get("neb_restrain_all_mcs", True)),
                neb_restraint_k=float(opts.get("neb_restraint_k", 1.0)),
            pose_selector=str(opts.get("pose_selector", "default")),
            bias_grid=bias_grid_spec,
            multipass=multipass_spec,
        )
        result = run_coupled(spec)
    final = result.final_candidate
    summary = {
        "case": result.case,
        "states": result.states,
        "n_candidates": len(result.candidates),
        "summary_json": str(result.summary_json),
        "final_candidate": (
            None
            if final is None
            else {
                "affinity_by_state": final.affinity_by_state,
                "mcs_rmsd_pocket": final.mcs_rmsd_pocket,
                "clash_count": final.clash_count,
                "status": final.status,
                "complex_pdb_by_state": {
                    s: str(p) for s, p in final.complex_pdb_by_state.items()
                },
            }
        ),
    }
    click.echo(json.dumps(summary, indent=2))
    if final is None:
        raise click.ClickException("build produced no surviving candidate; see current summary")


def _run_build_assembly(loaded, out_dir: Path, states_block: dict, maps_block: list,
                        pocket_center: tuple, pocket_size: tuple) -> None:
    """``build`` for states with several molecules (docking/assembly.py)."""
    from .docking.assembly import AssemblySpec, parse_entry, run_assembly

    coupled = loaded["coupled"]
    opts = dict(coupled.get("options") or {})
    unused = [k for k in ("multipass", "bias_grid", "bridge_dock", "byproducts", "cofactor_from_pdb",
                          "pocket_uff_relax", "neb_uff_relax", "bidirectional") if opts.get(k)]
    if unused or coupled.get("receptors_pool"):
        raise click.UsageError(
            "states with several molecules do not use " + ", ".join(unused or ["receptors_pool"])
            + "; set the search under `coupled.assembly:` and list every molecule under `states:`")
    if len(maps_block) != 1:
        raise click.UsageError("states with several molecules need exactly one `maps:` entry")
    states = {s: [parse_entry(v) for v in (val if isinstance(val, list) else [val])]
              for s, val in states_block.items()}
    mapped = json.loads(Path(maps_block[0]["path"]).read_text()).get("mapped_smiles") or {}
    missing = [s for s in states if not mapped.get(s)]
    if missing:
        raise click.UsageError(f"map {maps_block[0]['path']} lacks mapped_smiles for {missing}")
    receptors = coupled.get("receptors") or {s: coupled["receptor"] for s in states}
    if set(states) - set(receptors):
        raise click.UsageError(f"`receptors:` lacks {sorted(set(states) - set(receptors))}")
    search = dict(opts.get("assembly") or {})
    known = {"n_seeds": int, "keep": int, "nac_threshold_aa": float, "nac_target_aa": float,
             "nac_score_weight": float, "n_conformers": int}
    contacts = tuple((int(i), int(j)) for i, j in search.pop("contacts", None) or [])
    angles = tuple((int(i), int(j), int(m), float(deg)) for i, j, m, deg in search.pop("angles", None) or [])
    if set(search) - set(known):
        raise click.UsageError(f"unknown coupled.assembly keys: {sorted(set(search) - set(known))}")
    kwargs = {k: known[k](v) for k, v in search.items()}
    kwargs.update({k: int(opts[k]) for k in ("num_modes", "exhaustiveness", "cpu", "seed") if k in opts})
    spec = AssemblySpec(contacts=contacts, angles=angles, states=states, mapped_smiles=mapped, receptors=receptors, out_dir=out_dir,
                        pocket_center=pocket_center, pocket_size=pocket_size,
                        seed_state=opts.get("seed_state") or ("R" if "R" in states else next(iter(states))),
                        case=loaded["case"], **kwargs)
    try:
        summary = run_assembly(spec)
    except (ValueError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    final = summary["final_candidate"]
    click.echo(json.dumps({
        "case": summary["case"], "mode": "assembly", "states": summary["states"],
        "n_candidates": len(summary["candidates"]),
        "n_valid": sum(c["valid"] for c in summary["candidates"]),
        "summary_json": str(out_dir / "summary.json"),
        "final_candidate": final and {k: final[k] for k in (
            "complex_pdb_by_state", "components_by_state", "seed_geometry", "other_geometry", "relaxation")},
    }, indent=2))
    if final is None:
        raise click.ClickException("no pair passed the structural checks; see `checks` in summary.json")


@cli.command("curate")
@click.option(
    "--pdb",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="input complex PDB (AF3 output OR apo / analogue / homologue / product)",
)
@click.option(
    "--mode",
    type=click.Choice(["af3", "apo", "analogue", "homologue", "product"]),
    default="af3",
    show_default=True,
)
@click.option(
    "--ligand",
    "ligand_resname",
    default=None,
    help="ligand 3-letter resname; auto-detected when omitted",
)
@click.option(
    "--pocket-center",
    default=None,
    help="apo-mode pocket centre 'x,y,z' (Å); ignored for other modes",
)
@click.option(
    "--verify-smiles",
    default=None,
    help="optional canonical SMILES; if set, substructure-match the in-PDB "
         "ligand against this SMILES and emit `verify_atom_order` block in "
         "the JSON output (use in `--mode product` to confirm the existing "
         "ligand pose lines up with the SMILES the pipeline assumes).",
)
@click.option("--keep-waters", is_flag=True, help="Retain ordered waters; review their role before docking or MD.")
@click.option("--chain", default=None, help="keep only this chain")
@click.option("--ligand-residue", default=None, metavar="CHAIN:RESSEQ",
              help="the copy of the ligand that marks the pocket, if there are several (default: the first)")
@click.option("--keep-resname", "keep_resnames", multiple=True,
              help="also keep this cofactor/ion residue (added to the default list, e.g. NAP)")
@click.option("--drop-resname", "drop_resnames", multiple=True,
              help="remove this residue first, with its LINK records (e.g. BME, a second-site ion)")
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path))
def curate(
    pdb: Path,
    mode: str,
    ligand_resname: str | None,
    pocket_center: str | None,
    verify_smiles: str | None,
    keep_waters: bool,
    chain: str | None,
    ligand_residue: str | None,
    keep_resnames: tuple[str, ...],
    drop_resnames: tuple[str, ...],
    out_dir: Path,
) -> None:
    """Curate any receptor PDB and emit receptor.pdb + pocket.json.

    Supports AF3-skip mode for apo / analogue / homologue / product PDBs.
    With `--verify-smiles`, additionally substructure-match the in-PDB ligand
    against the given SMILES and append a `verify_atom_order` block.
    """
    from .receptor.curator import curate_receptor

    center = None
    if pocket_center is not None:
        parts = [float(x) for x in pocket_center.split(",")]
        if len(parts) != 3:
            raise click.BadParameter("--pocket-center expects 'x,y,z'")
        center = (parts[0], parts[1], parts[2])
    res = curate_receptor(
        pdb,
        out_dir,
        source_mode=mode,
        ligand_resnames=[ligand_resname] if ligand_resname else None,
        pocket_center=center,
        keep_waters=keep_waters,
        chain=chain,
        ligand_residue=ligand_residue,
        drop_resnames=list(drop_resnames),
        keep_static=(None if not keep_resnames else
                     [*DEFAULT_KEEP_STATIC_ENTITIES, *[r.upper() for r in keep_resnames]]),
    )
    payload: dict = {
        "receptor_pdb": str(res.receptor_pdb),
        "stripped_pdb": str(res.stripped_pdb),
        "pocket_center": res.pocket_center,
        "pocket_size": res.pocket_size,
        "static_entities_kept": res.static_entities_kept,
        "ligand_resname": res.ligand_resname,
        "source_mode": res.source_mode,
    }
    pocket = json.loads((Path(out_dir) / "pocket.json").read_text())
    for key in ("other_residues_removed", "altloc_residues_resolved", "selenomethionine_to_methionine",
                "bonds_to_removed_residues", "other_copies_of_ligand"):
        payload[key] = pocket[key]
    if pocket["other_residues_removed"]:
        click.echo("curate: removed residues not on the keep list: "
                   + ", ".join(f"{k} ({v} atoms)" for k, v in pocket["other_residues_removed"].items())
                   + "; pass --keep-resname to keep one", err=True)
    if verify_smiles:
        from .aam.atom_order import verify_ligand_atom_order

        v_lig = ligand_resname or res.ligand_resname
        if not v_lig:
            raise click.BadParameter(
                "--verify-smiles requires --ligand (or an auto-detected "
                "ligand resname) to identify which residue to match."
            )
        v = verify_ligand_atom_order(pdb, v_lig, verify_smiles)
        payload["verify_atom_order"] = {
            "matched": v.matched,
            "n_atoms_pdb": v.n_atoms_mol,
            "n_atoms_smiles": v.n_atoms_smiles,
            "map_pdb_to_smiles": v.map_pdb_to_smiles,
        }
    click.echo(json.dumps(payload, indent=2))


@cli.command()
@click.option(
    "--complex-pdb",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="docked complex PDB (receptor + ligand on the specified chain)",
)
@click.option(
    "--smiles",
    required=True,
    help="reference SMILES for the ligand (mapped or unmapped); valence + "
         "ring closure + atom-mapping checks are based on this",
)
@click.option(
    "--ligand-chain",
    default="X",
    show_default=True,
    help="PDB chain id of the ligand (substrate)",
)
@click.option(
    "--ligand-resseq",
    default=None,
    help="residue number (with insertion code) of the ligand, when its chain holds several molecules",
)
@click.option(
    "--cofactor-resname",
    default=None,
    help="optional cofactor residue name for NAC-distance probe (e.g. SAM)",
)
@click.option(
    "--cofactor-atom-name",
    default=None,
    help="optional cofactor reactive atom name for NAC-distance probe (e.g. CE)",
)
@click.option(
    "--cofactor-resseq",
    type=int,
    default=None,
    help="residue number of the NAC partner; needed when it is a protein residue "
         "(e.g. --cofactor-resname ASP --cofactor-atom-name OD2 --cofactor-resseq 124)",
)
@click.option(
    "--cofactor-chain",
    default=None,
    help="chain of the NAC partner (with --cofactor-resseq, when several chains are present)",
)
@click.option(
    "--out",
    "out_path",
    default=None,
    type=click.Path(path_type=Path),
    help="optional JSON output (validation.json); stdout if omitted",
)
@click.option(
    "--atom-mapping-out",
    default=None,
    type=click.Path(path_type=Path),
    help="optional separate JSON for SMILES↔complex atom mapping table",
)
def validate(
    complex_pdb: Path,
    smiles: str,
    ligand_chain: str,
    ligand_resseq: str | None,
    cofactor_resname: str | None,
    cofactor_atom_name: str | None,
    cofactor_resseq: int | None,
    cofactor_chain: str | None,
    out_path: Path | None,
    atom_mapping_out: Path | None,
) -> None:
    """Structural validation of a docked complex against reference SMILES.

    Checks: bond_length / valence / ring_closure / clash / nac_distance
    (when cofactor specified). Emits a SMILES↔complex atom-mapping table.

    Exit code: 0 if all checks pass, 1 if any structural defect found.
    """
    from .validation.structure_check import validate_complex

    res = validate_complex(
        complex_pdb,
        smiles,
        ligand_chain=ligand_chain,
        ligand_resseq=ligand_resseq,
        cofactor_resname=cofactor_resname,
        cofactor_atom_name=cofactor_atom_name,
        cofactor_resseq=cofactor_resseq,
        cofactor_chain=cofactor_chain,
    )
    payload = res.to_json()
    if atom_mapping_out is not None:
        atom_mapping_out.parent.mkdir(parents=True, exist_ok=True)
        atom_mapping_out.write_text(json.dumps(payload["atom_mapping"], indent=2))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
    else:
        click.echo(json.dumps(payload, indent=2))
    raise SystemExit(0 if res.overall_ok else 1)


@cli.command("validate-oracle")
@click.option("--candidate-a", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="candidate state-A complex PDB (e.g. R)")
@click.option("--candidate-b", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="candidate state-B complex PDB (e.g. P)")
@click.option("--oracle-a", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="QM/MM oracle state-A PDB (preserved ordering A<->B)")
@click.option("--oracle-b", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="QM/MM oracle state-B PDB")
@click.option("--rxn-center-thresh", type=float,
              default=DEFAULT_RXN_CENTER_RMSD_THRESH_A, show_default=True,
              help="max |candidate - oracle| reaction-centre distance error (A)")
@click.option("--heavy-atom-thresh", type=float,
              default=DEFAULT_HEAVY_ATOM_RMSD_THRESH_A, show_default=True,
              help="maximum superposed heavy-atom RMSD from the reference (A)")
@click.option("--reactive-residue", "reactive_residues", multiple=True,
              help="include a participating residue as CHAIN:RESSEQ; repeat as needed")
@click.option("--residue-map", "residue_maps", multiple=True,
              help="reference-to-candidate CHAIN:RESSEQ=CHAIN:RESSEQ; repeat as needed")
@click.option("--out", "out_path", default=None,
              type=click.Path(path_type=Path),
              help="optional JSON output; stdout if omitted")
def validate_oracle(
    candidate_a: Path, candidate_b: Path, oracle_a: Path, oracle_b: Path,
    rxn_center_thresh: float, heavy_atom_thresh: float, out_path: Path | None,
    reactive_residues: tuple[str, ...], residue_maps: tuple[str, ...],
) -> None:
    """Level-1 reaction-centre gate: compare an PairZyme R/P (or any edge)
    candidate against the QM/MM oracle for one elementary edge.

    Reports the Kabsch reactive-block RMSD (frame-invariant) and the
    reaction-centre distance errors, plus a `notes` list flagging any
    atom-name matching gap (so a name mismatch is never silently read as a
    wrong structure). Exit code: 0 if success else 1 (pipeline-gateable).
    """
    from .validation.reaction_success import evaluate_level1

    from .validation.qmmm_oracle import parse_residue_id

    residue_map = {}
    for value in residue_maps:
        try:
            reference, candidate = value.split("=")
            parse_residue_id(reference)
            parse_residue_id(candidate)
        except ValueError as exc:
            raise click.BadParameter("use CHAIN:RESSEQ=CHAIN:RESSEQ", param_hint="--residue-map") from exc
        if reference in residue_map:
            raise click.BadParameter("give one mapping per reference residue", param_hint="--residue-map")
        residue_map[reference] = candidate
    for residue in reactive_residues:
        try:
            parse_residue_id(residue)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--reactive-residue") from exc
    try:
        res = evaluate_level1(
            candidate_a, candidate_b, oracle_a, oracle_b,
            rxn_center_thresh_a=rxn_center_thresh,
            heavy_atom_thresh_a=heavy_atom_thresh,
            reactive_residues=reactive_residues, residue_map=residue_map,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc).replace("reactive_residues", "--reactive-residue")
                                   .replace("residue_map", "--residue-map")) from exc
    payload = {
        "success": res.success,
        "status": res.status,
        "reaction_center_pass": res.reaction_center_pass,
        "rmsd_pass": res.rmsd_pass,
        "heavy_atom_rmsd_a": res.heavy_atom_rmsd_a,
        "heavy_atom_rmsd_b": res.heavy_atom_rmsd_b,
        "reaction_center_distance_errors": res.reaction_center_distance_errors,
        "bond_changes_used": [
            {"atom_i": b.atom_i, "atom_j": b.atom_j, "kind": b.kind,
             "distance_a": b.distance_a, "distance_b": b.distance_b}
            for b in res.bond_changes_used
        ],
        "thresholds": {"rxn_center_a": rxn_center_thresh,
                       "heavy_atom_a": heavy_atom_thresh},
        "extra_heavy_atoms_a": res.extra_heavy_atoms_a,
        "extra_heavy_atoms_b": res.extra_heavy_atoms_b,
        "notes": res.notes,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
    else:
        click.echo(json.dumps(payload, indent=2))
    raise SystemExit(0 if res.success else 1)


@cli.command()
@click.option(
    "--reaction-smiles",
    "-r",
    required=True,
    help="reaction SMILES (e.g. 'CC(=O)O.CO>>CC(=O)OC.O'); split on >>",
)
@click.option(
    "--protein-fasta",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="protein FASTA for the receptor",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="root output directory",
)
@click.option(
    "--backend",
    type=click.Choice(["af3", "boltz"], case_sensitive=False),
    default="af3",
    show_default=True,
)
@click.option(
    "--reactive-dock",
    type=click.Choice(["gauss", "multiseed", "tether"], case_sensitive=False),
    default="multiseed",
    show_default=True,
)
@click.option(
    "--mapper",
    type=click.Choice(["rxnmapper", "slap", "mcs", "auto"]),
    default="rxnmapper",
    show_default=True,
)
@click.option(
    "--run-config",
    "run_config_path",
    default=None,
    type=click.Path(path_type=Path, exists=True),
    help="AF3 run-config YAML (af3_dir / db_dir / hmmer_bindir / preflight)",
)
@click.option(
    "--ligand-chain",
    default="X",
    show_default=True,
    help="ligand chain id (validation step expects this)",
)
@click.option(
    "--cofactor-resname",
    default=None,
    help="optional cofactor residue name for validation NAC probe",
)
@click.option(
    "--cofactor-atom-name",
    default=None,
    help="optional cofactor reactive atom name for validation NAC probe",
)
@click.option(
    "--build-yaml",
    "build_yaml_path",
    default=None,
    type=click.Path(path_type=Path, exists=True),
    help=(
        "pre-prepared build YAML (case / receptors / pocket / states / maps "
        "/ coupled.*). When supplied, the pipeline runs build + validate "
        "end-to-end; when omitted, only the map step runs (MVP)."
    ),
)
def run(
    reaction_smiles: str,
    protein_fasta: Path,
    out_dir: Path,
    backend: str,
    reactive_dock: str,
    mapper: str,
    run_config_path: Path | None,
    ligand_chain: str,
    cofactor_resname: str | None,
    cofactor_atom_name: str | None,
    build_yaml_path: Path | None,
) -> None:
    """End-to-end pipeline: map → predict → build → validate → record.

    Produces ``out_dir/{map.json, predict/, build/, validate/, SESSION_LOG.md,
    REPORT.md}``. ``--reactive-dock`` picks the NAC enforcement variant
    (default ``multiseed``), ``--backend`` selects AF3 / Boltz.
    """
    from datetime import datetime

    from .aam.bond_changes import extract_bond_changes
    from .aam.atom_flow import classify_atom_flow

    out_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = [
        "# pairzyme run session log", "",
        f"Start: {datetime.now().isoformat(timespec='seconds')}",
        f"Reaction SMILES: `{reaction_smiles}`",
        f"Backend: {backend}, reactive-dock: {reactive_dock}, mapper: {mapper}",
        "",
    ]

    # --- Step 1: map
    map_dir = out_dir / "map"
    map_dir.mkdir(exist_ok=True)
    map_json = map_dir / "mapping.json"
    log_lines.append("## Step 1: map")
    if mapper == "rxnmapper":
        from .aam.rxnmapper_wrap import map_reaction
        res = map_reaction(reaction_smiles)
        mapped, confidence = res.mapped_rxn, res.confidence
    elif mapper == "mcs":
        from .aam.mcs_mapper import map_reaction_mcs
        r = map_reaction_mcs(reaction_smiles)
        mapped, confidence = r.mapped_rxn, r.confidence
    elif mapper == "auto":
        from .aam.auto_mapper import map_reaction_auto
        r = map_reaction_auto(reaction_smiles)
        mapped, confidence = r.mapped_rxn, r.confidence
    else:
        raise click.UsageError(f"mapper={mapper!r} not yet supported by pipeline")

    bcs = extract_bond_changes(mapped)
    r_smi, p_smi = mapped.split(">>", 1)
    map_payload = {
        "input": reaction_smiles,
        "mapped_rxn": mapped,
        "confidence": confidence,
        "mapper": mapper,
        "mapped_smiles": {"R": r_smi, "P": p_smi},
        "sides": ["R", "P"],
        "bond_changes": [
            {"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind} for b in bcs
        ],
        "atom_flow": classify_atom_flow(mapped),
    }
    map_json.write_text(json.dumps(map_payload, indent=2))
    log_lines.append(f"- mapped (confidence {confidence:.3f}): `{mapped}`")
    log_lines.append(f"- bond_changes: {len(bcs)} ({sum(1 for b in bcs if b.kind=='forming')} forming, {sum(1 for b in bcs if b.kind=='breaking')} breaking)")
    log_lines.append(f"- map.json: {map_json}")
    log_lines.append("")

    # --- Step 2 + 3: build (= predict + collect + dock + merge in one pass).
    # Requires a pre-prepared build YAML for case-specific receptor / pocket /
    # ligand SDFs. The pipeline overrides `maps[].path` so the build picks up
    # OUR map.json produced above instead of whatever the YAML referenced.
    build_dir = out_dir / "build"
    build_dir.mkdir(exist_ok=True)
    build_complex: Path | None = None
    build_endpoints: dict[str, Path] = {}
    claimed_states = ["R", "P"]
    build_error: str | None = None
    built_components: dict | None = None
    log_lines.append("## Step 2-3: predict + build (coupled-mode)")
    if build_yaml_path is None:
        log_lines.append("- skipped (no --build-yaml supplied; map-only MVP run)")
        log_lines.append("- to run end-to-end, prepare a build YAML and re-invoke `pairzyme run` with `--build-yaml`")
    else:
        import yaml as _yaml
        import subprocess as _sub
        rewritten_yaml = build_dir / "build.yaml"
        d = _yaml.safe_load(build_yaml_path.read_text())
        claimed_states = list(dict.fromkeys([*claimed_states, *(d.get("states") or {})]))
        base = build_yaml_path.parent
        # Absolutize relative paths so the rewritten yaml works from build_dir.
        if isinstance(d.get("maps"), list):
            for m in d["maps"]:
                # Point every map entry to OUR pipeline-produced mapping.json
                m["path"] = str(map_json.resolve())
        for k in ("protein_fasta", "receptor", "pocket_json"):
            if k in d and isinstance(d[k], str) and not Path(d[k]).is_absolute():
                d[k] = str((base / d[k]).resolve())
        if isinstance(d.get("receptors"), dict):
            for s, p in list(d["receptors"].items()):
                if not Path(str(p)).is_absolute():
                    d["receptors"][s] = str((base / p).resolve())
        def absolute(x):
            if isinstance(x, dict):
                return {**x, "sdf": absolute(x["sdf"])} if x.get("sdf") else x
            if str(x).startswith("receptor:") or Path(str(x)).is_absolute():
                return x
            return str((base / str(x)).resolve())

        if isinstance(d.get("states"), dict):
            for s, p in list(d["states"].items()):
                d["states"][s] = [absolute(x) for x in p] if isinstance(p, list) else absolute(p)
        rewritten_yaml.write_text(_yaml.safe_dump(d, sort_keys=False))

        cmd = [
            sys.executable, "-m", "pairzyme.cli", "build",
            "--config", str(rewritten_yaml),
            "--out", str(build_dir),
            "--reactive-dock", reactive_dock,
        ]
        log_lines.append(f"- yaml (with map.json replaced): {rewritten_yaml}")
        log_lines.append(f"- cmd: `{' '.join(cmd)}`")
        proc = _sub.run(cmd, capture_output=True, text=True, timeout=7200)
        (build_dir / "build_stdout.txt").write_text(proc.stdout)
        (build_dir / "build_stderr.txt").write_text(proc.stderr)
        log_lines.append(f"- exit_code: {proc.returncode}")
        if proc.returncode == 0:
            # The final JSON printed by THIS subprocess is the current-run
            # manifest. Never discover candidates through persistent shortcuts.
            manifest = None
            lines = proc.stdout.splitlines()
            for i in range(len(lines) - 1, -1, -1):
                if lines[i].startswith("{"):
                    try:
                        manifest = json.loads("\n".join(lines[i:]))
                    except json.JSONDecodeError:
                        continue
                    break
            final = manifest.get("final_candidate") if isinstance(manifest, dict) else None
            if isinstance(final, dict) and isinstance(final.get("complex_pdb_by_state"), dict):
                for state, path in final["complex_pdb_by_state"].items():
                    if isinstance(path, str) and path:
                        build_endpoints[state] = Path(path)
                claimed_states = list(dict.fromkeys([*claimed_states,
                                                     *(manifest.get("states") or []),
                                                     *build_endpoints]))
                build_complex = build_endpoints.get("R")
                built_components = final.get("components_by_state")
                log_lines.append(f"- current endpoint manifest: {build_endpoints}")
            else:
                build_error = "current build manifest has no final candidate endpoints"
        else:
            build_error = "build failed; see build_stderr.txt"
        if build_error:
            log_lines.append(f"- {build_error}")
    log_lines.append("")

    # --- Step 4: validate
    log_lines.append("## Step 4: validate")
    validate_dir = out_dir / "validate"
    validate_dir.mkdir(exist_ok=True)
    endpoint_results: dict[str, dict] = {}
    atom_mappings: dict[str, list] = {}
    references = {"R": r_smi, "P": p_smi}
    if build_yaml_path is not None:
        from rdkit import Chem
        from .validation.structure_check import validate_complex
        from .validation.qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES

        for state in claimed_states:
            path, reference = build_endpoints.get(state), references.get(state)
            mol = Chem.MolFromSmiles(reference) if reference else None
            components = (list(Chem.GetMolFrags(mol, asMols=True)) if mol is not None else [])
            entry = {"status": "unassessed", "overall_ok": False,
                     "complex_pdb": str(path) if path else None,
                     "reference_smiles": reference,
                     "components": [Chem.MolToSmiles(m) for m in components]}
            endpoint_results[state] = entry
            if build_error:
                entry["reason"] = build_error
            elif path is None or not path.is_file():
                entry["reason"] = "endpoint absent from current manifest or file missing"
            elif not components:
                entry["reason"] = "no reaction-state reference for this endpoint"
            elif (built_components or {}).get(state):
                from .validation.structure_check import validate_component

                checks = [validate_component(path, c["smiles"], c["residue"], linked=c["part_of_protein"])
                          for c in built_components[state]]
                entry["components"] = checks
                entry["overall_ok"] = len(checks) == len(components) and all(c["ok"] for c in checks)
                entry["status"] = "passed" if entry["overall_ok"] else "failed"
                atom_mappings[state] = built_components[state]
            elif len(components) != 1:
                entry["reason"] = (
                    "multiple reaction components; component-to-chain provenance unavailable; "
                    "no full-state SMILES comparison against a single ligand chain performed"
                )
            else:
                # A single-component reference may only cover one ligand
                # chain. Other non-protein components remain explicitly
                # unassessed until their state/chain provenance is supplied.
                extra = sorted({(ln[17:20].strip(), ln[21:27].strip())
                    for ln in path.read_text().splitlines()
                    if ln.startswith(("ATOM  ", "HETATM")) and ln[21:22] != ligand_chain
                    and ln[17:20].strip() not in STANDARD_AMINO_ACIDS | WATER_RESNAMES})
                try:
                    res = validate_complex(
                        path, reference, ligand_chain=ligand_chain,
                        cofactor_resname=cofactor_resname,
                        cofactor_atom_name=cofactor_atom_name,
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    entry.update(status="failed", reason=str(exc))
                else:
                    entry["validation"] = res.to_json()
                    atom_mappings[state] = res.atom_mapping
                    entry["overall_ok"] = res.overall_ok and not extra
                    entry["status"] = "passed" if entry["overall_ok"] else "failed"
                    if extra:
                        entry.update(status="unassessed", unassessed_components=extra,
                                     reason="component reference/chain provenance unavailable for additional residues")
            log_lines.append(f"- {state}: {entry['status']}" +
                             (f" ({entry['reason']})" if "reason" in entry else ""))
    else:
        log_lines.append("- skipped (map-only run)")
    validation_ok = bool(endpoint_results) and all(e["overall_ok"] for e in endpoint_results.values())
    validation_payload = {"overall_ok": validation_ok, "endpoints": endpoint_results}
    (validate_dir / "validation.json").write_text(json.dumps(validation_payload, indent=2))
    (validate_dir / "atom_mapping.json").write_text(json.dumps(atom_mappings, indent=2))
    log_lines.append("")

    log_lines.append(f"End: {datetime.now().isoformat(timespec='seconds')}")
    (out_dir / "SESSION_LOG.md").write_text("\n".join(log_lines) + "\n")
    (out_dir / "REPORT.md").write_text(
        "# Pipeline report\n\n"
        f"- Map: {map_json}\n"
        f"- Build complex: {build_complex if build_complex else '(skipped)'}\n"
        f"- Endpoints: {build_endpoints}\n"
        f"- Validation: {validate_dir / 'validation.json'}\n"
        f"- Atom mapping: {validate_dir / 'atom_mapping.json'}\n"
    )
    click.echo(json.dumps({
        "out_dir": str(out_dir),
        "map_json": str(map_json),
        "build_complex": str(build_complex) if build_complex else None,
        "build_endpoints": {s: str(p) for s, p in build_endpoints.items()},
        "validation_json": str(validate_dir / "validation.json"),
        "atom_mapping_json": str(validate_dir / "atom_mapping.json"),
        "session_log": str(out_dir / "SESSION_LOG.md"),
        "report": str(out_dir / "REPORT.md"),
        "n_bond_changes": len(bcs),
    }, indent=2))
    if build_yaml_path is not None and not validation_ok:
        raise click.ClickException("build or structural validation failed; see SESSION_LOG.md")


@cli.command("pair-prepare")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="Base build YAML (same shape as `pairzyme build --config`). Used as "
    "template; `coupled.receptors`, `coupled.top_seed`, and reactive-dock "
    "flags are overridden per (predictor, recv, strategy) loop.",
)
@click.option(
    "--receptor-pool",
    "pool_path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Receptor-pool YAML: top-level keys = predictor names "
    "(`af3` / `boltz2`); values = list of {R: <pdb>, P: <pdb>} entries.",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Docked-tree root. Output layout: "
    "<out>/<predictor>/recv<NN>/<state>/<strategy>/{receptor.pdb, complex_top*.pdb}.",
)
@click.option(
    "--num-poses",
    type=click.IntRange(min=1),
    default=None,
    help="`coupled.top_seed` override = pose count per (predictor, recv, state, strategy). "
    "Default: yaml's coupled.top_seed (= defaults.DEFAULT_COUPLED_TOP_SEED if absent).",
)
@click.option(
    "--reactive-dock",
    default="multiseed",
    show_default=True,
    help="Comma-separated reactive-dock strategies pooled per receptor. "
    "Choices: multiseed, tether. e.g. `multiseed,tether`.",
)
@click.option(
    "--predictor",
    type=click.Choice(["af3", "boltz2", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="Which predictor branches to run (must exist in --receptor-pool).",
)
@click.option(
    "--max-receptors",
    type=click.IntRange(min=1),
    default=None,
    help="Optional cap on receptors-per-predictor (truncates the pool).",
)
@click.pass_context
def pair_prepare(
    ctx: click.Context,
    config_path: Path,
    pool_path: Path,
    out_dir: Path,
    num_poses: int | None,
    reactive_dock: str,
    predictor: str,
    max_receptors: int | None,
) -> None:
    """Orchestrate dock across predictor × receptor × strategy → docked-tree.

    For each combination, the existing coupled-multistate build pipeline runs
    in a temp directory. Its ``complex_<state>_top{NN}.pdb`` outputs are
    relocated into the layout consumed by ``pairzyme pair-search``.
    """
    import shutil
    import tempfile

    import yaml as _yaml

    from .common.yaml_loader import load_config

    strategies = [s.strip().lower() for s in reactive_dock.split(",") if s.strip()]
    bad = [s for s in strategies if s not in {"multiseed", "tether"}]
    if bad:
        raise click.BadParameter(
            f"--reactive-dock has unsupported entries {bad}; choose from multiseed, tether"
        )

    pool = _yaml.safe_load(pool_path.read_text()) or {}
    selected_preds = (
        ("af3", "boltz2") if predictor == "both" else (predictor,)
    )
    missing = [p for p in selected_preds if not pool.get(p)]
    if missing:
        raise click.UsageError(
            f"--receptor-pool {pool_path} has no entries for predictor(s) {missing}"
        )

    base_yaml = load_config(config_path)
    if "coupled" not in base_yaml:
        raise click.UsageError("--config yaml needs a `coupled:` block.")

    _MODE_TO_KEY = {"multiseed": "multipass", "tether": "bridge_dock"}
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    total_calls = 0

    for pred in selected_preds:
        entries = pool.get(pred) or []
        if max_receptors is not None:
            entries = entries[:max_receptors]
        for recv_idx, entry in enumerate(entries):
            r_recv = Path(entry["R"]).resolve()
            p_recv = Path(entry["P"]).resolve()
            if not r_recv.exists() or not p_recv.exists():
                raise click.UsageError(
                    f"pool[{pred}][{recv_idx}] missing receptor PDB: R={r_recv}, P={p_recv}"
                )
            for strategy in strategies:
                target_key = _MODE_TO_KEY[strategy]
                # Mutate a deep copy of the base yaml in place.
                cfg = json.loads(json.dumps(base_yaml))
                coupled = cfg["coupled"]
                coupled["receptors"] = {"R": str(r_recv), "P": str(p_recv)}
                coupled.pop("receptor", None)
                coupled.pop("receptors_pool", None)
                if num_poses is not None:
                    coupled["top_seed"] = int(num_poses)
                # Strategy enable flags
                for mk in ("bias_grid", "multipass", "bridge_dock"):
                    blk = coupled.get(mk)
                    if isinstance(blk, dict):
                        blk["enabled"] = (mk == target_key)
                # If the strategy's block is missing, raise — defaults aren't
                # auto-filled (would silently mis-target non-bezA systems).
                if target_key not in coupled:
                    raise click.UsageError(
                        f"--reactive-dock={strategy} requires `coupled.{target_key}:` "
                        f"in --config yaml."
                    )

                with tempfile.TemporaryDirectory(prefix=f"pair_prepare_{pred}_recv{recv_idx:02d}_") as tmp:
                    tmp_path = Path(tmp)
                    tmp_yaml = tmp_path / "build.yaml"
                    tmp_yaml.write_text(_yaml.safe_dump(cfg, sort_keys=False))
                    work_out = tmp_path / "work"
                    click.echo(
                        f"[pair-prepare] {pred} recv{recv_idx:02d} {strategy} → "
                        f"docking in {work_out}",
                        err=True,
                    )
                    try:
                        _run_build_coupled(
                            tmp_yaml,
                            work_out,
                            reactive_dock=strategy,
                            reactive_dock_explicit=True,
                            gauss_strength=None,
                            relax=False,
                            relax_strength=1.0,
                        )
                    except SystemExit as exc:
                        # Click subcommands raise SystemExit on usage error.
                        raise click.UsageError(
                            f"[pair-prepare] build failed for {pred}/recv{recv_idx:02d}/{strategy}: {exc}"
                        ) from exc

                    # Relocate complex_<state>_top<NN>.pdb + receptor_<state>.pdb
                    for state, recv_src in (("R", r_recv), ("P", p_recv)):
                        dest = (
                            out_dir / pred / f"recv{recv_idx:02d}" / state / strategy
                        )
                        dest.mkdir(parents=True, exist_ok=True)
                        # Receptor: prefer the build-emitted curated copy if it
                        # exists, else the original from the pool yaml.
                        built_recv = work_out / f"receptor_{state}.pdb"
                        shutil.copy(built_recv if built_recv.exists() else recv_src, dest / "receptor.pdb")
                        # Pose PDBs: glob for complex_<state>_top*.pdb (1-indexed).
                        pose_files = sorted(work_out.glob(f"complex_{state}_top*.pdb"))
                        if not pose_files:
                            raise click.UsageError(
                                f"[pair-prepare] no complex_{state}_top*.pdb under "
                                f"{work_out} after build for {pred}/recv{recv_idx:02d}/{strategy}"
                            )
                        for pose_path in pose_files:
                            stem = pose_path.stem  # complex_R_top1
                            try:
                                rank = int(stem.split("top")[-1])
                            except ValueError:
                                continue
                            shutil.copy(pose_path, dest / f"complex_top{rank:02d}.pdb")
                        manifest.append(
                            {
                                "predictor": pred,
                                "recv_idx": recv_idx,
                                "state": state,
                                "strategy": strategy,
                                "n_poses": len(pose_files),
                                "receptor": str(recv_src),
                            }
                        )
                total_calls += 1

    manifest_path = out_dir / "prepare_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "n_build_calls": total_calls,
                "strategies": strategies,
                "predictors": list(selected_preds),
                "base_config": str(config_path),
                "receptor_pool": str(pool_path),
                "entries": manifest,
            },
            indent=2,
        )
    )
    click.echo(
        f"pair-prepare: {total_calls} build call(s) complete; "
        f"manifest → {manifest_path}"
    )


@cli.command("pair-search")
@click.option(
    "--docked-dir",
    required=True,
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    help=(
        "Pose-pool root. Expected layout: "
        "<docked-dir>/<predictor>/recv<NN>/<R|P>/<strategy>/{receptor.pdb,complex_top*.pdb}. "
        "Populate via `pairzyme build` per (predictor, recv, state, strategy)."
    ),
)
@click.option(
    "--map-json",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="AAM map.json; reactive scoring requires unique bond_changes_named or --bond-atoms PDB names.",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="Output root. Writes native pairs_top<NN>/{R,P}.pdb, a separate diagnostic when identities match, and summary.json.",
)
@click.option(
    "--top-k",
    type=click.IntRange(min=1),
    default=None,
    show_default=False,
    help="Number of pairs to emit. Default: defaults.DEFAULT_PAIR_SEARCH_TOP_K (= 5).",
)
@click.option(
    "--w-rmsd",
    type=click.FloatRange(min=0.0),
    default=None,
    help="RMSD weight in composite score. Default: defaults.DEFAULT_PAIR_SEARCH_W_RMSD (= 1.0).",
)
@click.option(
    "--w-react",
    type=click.FloatRange(min=0.0),
    default=None,
    help="Reactive-deviation weight. Default: defaults.DEFAULT_PAIR_SEARCH_W_REACT (= 1.0).",
)
@click.option(
    "--w-clash",
    type=click.FloatRange(min=0.0),
    default=None,
    help="Clash-count weight. Default: defaults.DEFAULT_PAIR_SEARCH_W_CLASH (= 0.0; opt-in).",
)
@click.option(
    "--nac-target",
    type=click.FloatRange(min=0.0),
    default=None,
    help="Near-attack target distance Å for R. Default: defaults.DEFAULT_PAIR_SEARCH_NAC_TARGET_A (= 2.9).",
)
@click.option(
    "--bond-target",
    type=click.FloatRange(min=0.0),
    default=None,
    help="Formed-bond target distance Å for P. Default: defaults.DEFAULT_PAIR_SEARCH_BOND_TARGET_A (= 1.52).",
)
@click.option(
    "--ligand-chain",
    default="X",
    show_default=True,
    help="Chain ID of the docked ligand for RMSD (and single-chain reactive distance).",
)
@click.option(
    "--bond-atoms",
    default=None,
    help=(
        "Explicit reactive-atom pairs spanning any chains. "
        "Format: '[forming=|breaking=]RES/ATOM-RES/ATOM', comma separated. "
        "Use CHAIN:RESSEQ for RES or a unique residue name. The default is forming. "
        "Overrides bond_changes_named from --map-json."
    ),
)
def pair_search(
    docked_dir: Path,
    map_json: Path,
    out_dir: Path,
    top_k: int | None,
    w_rmsd: float | None,
    w_react: float | None,
    w_clash: float | None,
    nac_target: float | None,
    bond_target: float | None,
    ligand_chain: str,
    bond_atoms: str | None,
) -> None:
    """Cross-product R/P pair selection from a pose pool. DIAGNOSTIC ONLY.

    Compare independently docked states using complete, unique ligand
    heavy-atom identities. Missing/ambiguous identities or atom-count changes
    fail explicitly; no row-order or common-subset comparison is used.

    For all (R_pose × P_pose) candidates, compute a composite score::

        S = w_rmsd · RMSD_lig(R, P)
          + w_react · Σ|d_reactive - d_target|
          + w_clash · (n_clash_R + n_clash_P)

    after Kabsch backbone alignment of P into R's frame. The top-K pairs
    preserve native R/P components, atom identities and connection records;
    every P atom is transformed into R's frame. Product chemistry remains
    unassessed and the exports are not accepted for MD. Separate
    R_diagnostic.pdb/P_diagnostic.pdb use R atom/connectivity records with
    identity-mapped P coordinates only when ALL native atoms correspond
    uniquely, including hydrogens and other components. Otherwise only that
    diagnostic is omitted, with a reason in common_topology_diagnostic.json.
    This common-R-topology geometry never replaces native P or validates
    product chemistry.
    """
    from .defaults import (
        DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
        DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
        DEFAULT_PAIR_SEARCH_TOP_K,
        DEFAULT_PAIR_SEARCH_W_CLASH,
        DEFAULT_PAIR_SEARCH_W_REACT,
        DEFAULT_PAIR_SEARCH_W_RMSD,
    )
    from .pair_selection import (
        iter_pose_pool,
        pair_score,
        select_top_k,
        write_pair,
    )
    from .scoring.pair_reactive import load_atom_pairs_from_map, parse_atom_pairs_arg

    try:
        map_pairs = parse_atom_pairs_arg(bond_atoms) if bond_atoms else load_atom_pairs_from_map(map_json)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    k = top_k if top_k is not None else DEFAULT_PAIR_SEARCH_TOP_K
    w_r = w_rmsd if w_rmsd is not None else DEFAULT_PAIR_SEARCH_W_RMSD
    w_x = w_react if w_react is not None else DEFAULT_PAIR_SEARCH_W_REACT
    w_c = w_clash if w_clash is not None else DEFAULT_PAIR_SEARCH_W_CLASH
    nac = nac_target if nac_target is not None else DEFAULT_PAIR_SEARCH_NAC_TARGET_A
    bond = bond_target if bond_target is not None else DEFAULT_PAIR_SEARCH_BOND_TARGET_A

    r_poses = list(iter_pose_pool(docked_dir, "R", ligand_chain=ligand_chain))
    p_poses = list(iter_pose_pool(docked_dir, "P", ligand_chain=ligand_chain))
    if not r_poses or not p_poses:
        raise click.UsageError(
            f"pair-search: empty pose pool "
            f"(R={len(r_poses)}, P={len(p_poses)}) under {docked_dir}. "
            "Run `pairzyme build` per (predictor, recv, state, strategy) first."
        )

    clashes = {}
    if w_c:
        from .docking.coupled import count_clashes

        clashes = {pose.complex_pdb: count_clashes(pose.complex_pdb, ligand_chain_id=ligand_chain)
                   for pose in r_poses + p_poses}

    candidates: list[tuple[float, dict]] = []
    for r in r_poses:
        for p in p_poses:
            try:
                ps = pair_score(
                    r, p, map_json, w_rmsd=w_r, w_react=w_x, w_clash=w_c,
                    nac_target_a=nac, bond_target_a=bond, atom_pairs=map_pairs,
                    clash_r=clashes.get(r.complex_pdb, 0), clash_p=clashes.get(p.complex_pdb, 0),
                )
            except ValueError as exc:
                raise click.ClickException(str(exc)) from exc
            candidates.append((ps.total, {"r": r, "p": p, "score": ps}))

    best = select_top_k(candidates, k=k, score_fn=lambda x: x[0])

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []
    for rank, (_total, payload) in enumerate(best, 1):
        r = payload["r"]
        p = payload["p"]
        ps = payload["score"]
        pair_dir = out_dir / f"pairs_top{rank:02d}"
        r_path, p_path = write_pair(
            r,
            p,
            rotation=ps.rotation,
            translation=ps.translation,
            out_dir=pair_dir,
            ligand_chain=ligand_chain,
        )
        meta = {
            "rank": rank,
            "export": {
                "kind": "native_state_endpoints",
                "r_pdb": str(r_path),
                "p_pdb": str(p_path),
                "p_to_r_transform": {
                    "rotation": ps.rotation.tolist(),
                    "translation": ps.translation.tolist(),
                },
                "common_topology_diagnostic": json.loads(
                    (pair_dir / "common_topology_diagnostic.json").read_text()
                ),
                "product_chemistry": {
                    "status": "unassessed",
                    "accepted_for_md": False,
                    "reason": "pair scoring/export does not validate chemical states or graph provenance",
                },
            },
            "score_total": ps.total,
            "score_rmsd": ps.rmsd,
            "score_react_deviation": ps.react_deviation,
            "score_clash": ps.clash,
            "r": {
                "predictor": r.predictor,
                "receptor_idx": r.receptor_idx,
                "strategy": r.strategy,
                "pose_idx": r.pose_idx,
                "complex_pdb": str(r.complex_pdb),
            },
            "p": {
                "predictor": p.predictor,
                "receptor_idx": p.receptor_idx,
                "strategy": p.strategy,
                "pose_idx": p.pose_idx,
                "complex_pdb": str(p.complex_pdb),
            },
        }
        (pair_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        summary.append(meta)

    weights = {"w_rmsd": w_r, "w_react": w_x, "w_clash": w_c}
    targets = {"nac_a": nac, "bond_a": bond}
    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "n_r_poses": len(r_poses),
                "n_p_poses": len(p_poses),
                "n_pairs_scored": len(candidates),
                "top_k": k,
                "weights": weights,
                "targets": targets,
                "ligand_chain": ligand_chain,
                "pairs": summary,
            },
            indent=2,
        )
    )
    click.echo(
        f"pair-search: scored {len(candidates)} pairs, emitted top-{len(best)} "
        f"under {out_dir}"
    )


@cli.command("build-rp")
@click.option("--r-complex", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="docked R complex PDB from `pairzyme build` "
                   "(ligand resname UNL; build-rp does NOT re-run gnina)")
@click.option("--substrate-sdf", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="R-state substrate SDF (for UNL canonicalisation + AAM bridge)")
@click.option("--cofactor-sdf", required=True,
              type=click.Path(path_type=Path, exists=True))
@click.option("--product-substrate-sdf", required=True,
              type=click.Path(path_type=Path, exists=True))
@click.option("--product-cofactor-sdf", required=True,
              type=click.Path(path_type=Path, exists=True))
@click.option("--ref-pdb", required=True,
              type=click.Path(path_type=Path, exists=True),
              help="name authority (CCD / crystal / QM-MM oracle) for "
                   "canonicalising the docked ligand")
@click.option("--substrate-resname", default="GPP", show_default=True)
@click.option("--cofactor-resname", default="SAM", show_default=True,
              help="cofactor residue name as it appears in the docked complex")
@click.option("--oracle-a", default=None, type=click.Path(path_type=Path),
              help="QM/MM oracle state-A; enables deterministic reconcile close")
@click.option("--oracle-b", default=None, type=click.Path(path_type=Path))
@click.option("--curated-mapped-rxn", default=None,
              help="curated atom-mapped reaction (used when auto is distrusted)")
@click.option("--metal-source", default=None,
              type=click.Path(path_type=Path, exists=True),
              help="opt-in: metal-bound PDB (holo crystal / homologue / "
                   "analogue / QM-MM oracle) supplying catalytic metal "
                   "coordination identity; ion is placed at the docked "
                   "substrate's coordinating-atom centroid (frame-correct, "
                   "no superposition). First-shell relax is downstream.")
@click.option("--allow-untrusted-map/--no-allow-untrusted-map",
              default=False, show_default=True,
              help="no-oracle branch: when the auto-mapper is distrusted "
                   "AND no --curated-mapped-rxn is given, fail-loud by "
                   "default (no P_complex.pdb, exit !=0, status="
                   "UNJUDGED_AUTO_MAP). Pass this flag to write an "
                   "UNVALIDATED P; build_rp.json then flags UNVALIDATED=true.")
@click.option("--metal-spec", default=None,
              type=click.Path(path_type=Path, exists=True),
              help="opt-in: JSON list of literature/agent-derived metal "
                   'coordination specs, e.g. [{"element":"MG","resname":'
                   '"MG","donor_atoms":[["X:1","O1"],["A:42","OD1"]]}]. '
                   "No structure file needed; takes precedence over "
                   "--metal-source.")
@click.option("--out", "out_dir", required=True,
              type=click.Path(path_type=Path))
def build_rp(
    r_complex: Path, substrate_sdf: Path, cofactor_sdf: Path,
    product_substrate_sdf: Path, product_cofactor_sdf: Path, ref_pdb: Path,
    substrate_resname: str, cofactor_resname: str, oracle_a: Path | None,
    oracle_b: Path | None, curated_mapped_rxn: str | None,
    allow_untrusted_map: bool,
    metal_source: Path | None, metal_spec: Path | None, out_dir: Path,
) -> None:
    """Diagnostic R/P geometry generator from a docked R complex.

    canonicalise(UNL→proper) → cofactor-inclusive auto-map → resolve →
    reconcile vs oracle (or curated/agent-judged) → minimum-perturbation P.
    The gnina dock itself stays `pairzyme build`; this consumes its output.
    Emits `<out>/{R_canon.pdb,P_complex.pdb,build_rp.json}`. See skill
    `pairzyme-reaction-mapping` for the agent-judgement step when no oracle.
    """
    import json as _json

    from rdkit import Chem

    from .docking.aam_projection import (
        canonicalize_ligand_names,
        derive_atom_moves,
        pair_mapped_fragments,
        place_metals,
        project_state,
        reconcile_moves_with_oracle,
        resolve_map_to_pdb,
        sanity_check_mapping,
        select_reaction_moves,
    )

    def load_sdf(path, option):
        try:
            supplier = Chem.SDMolSupplier(str(path), removeHs=False)
            mol = supplier[0] if len(supplier) == 1 else None
        except (OSError, ValueError):
            mol = None
        if mol is None:
            raise click.BadParameter("supply an SDF containing one readable molecule", param_hint=option)
        return mol

    sub = load_sdf(substrate_sdf, "--substrate-sdf")
    cof = load_sdf(cofactor_sdf, "--cofactor-sdf")
    product_sdfs = [load_sdf(product_cofactor_sdf, "--product-cofactor-sdf"),
                    load_sdf(product_substrate_sdf, "--product-substrate-sdf")]

    def check_graphs(mapped_rxn):
        reactant, product = mapped_rxn.split(">>", 1)
        for side, mols, options in (
            (reactant, [cof, sub], "--cofactor-sdf and --substrate-sdf"),
            (product, product_sdfs, "--product-cofactor-sdf and --product-substrate-sdf"),
        ):
            try:
                pair_mapped_fragments(side, mols)
            except ValueError as exc:
                raise click.ClickException(f"{options}: {exc}. Supply SDFs and a mapping of the same molecules.") from exc

    if curated_mapped_rxn is not None:
        if ">>" not in curated_mapped_rxn:
            raise click.BadParameter("write mapped reactants>>products", param_hint="--curated-mapped-rxn")
        check_graphs(curated_mapped_rxn)
    sel = select_reaction_moves(
        reactant_sdfs=[cof, sub], product_sdfs=product_sdfs, curated_mapped_rxn=curated_mapped_rxn,
    )
    check_graphs(sel.mapped_rxn)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_check = sanity_check_mapping(sel.mapped_rxn)
    if not mapping_check["atom_mapping_valid"]:
        (out_dir / "build_rp.json").write_text(_json.dumps({
            "status": "invalid_atom_mapping", "mapping_check": mapping_check,
        }, indent=2))
        raise click.ClickException("build-rp requires complete unique element/isotope-preserving atom maps")

    r_canon = out_dir / "R_canon.pdb"
    canon = canonicalize_ligand_names(
        r_complex, sub, r_canon, target_resname=substrate_resname,
        src_resname="UNL", ref_pdb=ref_pdb, ref_resname=substrate_resname,
    )
    if canon["unmapped"]:
        raise click.ClickException(
            f"canonicalise left {canon['unmapped']} unmapped heavy atoms"
        )

    metal_report = None
    if metal_spec is not None or metal_source is not None:
        try:
            spec = _json.loads(metal_spec.read_text()) if metal_spec is not None else None
        except _json.JSONDecodeError as exc:
            raise click.BadParameter("supply a JSON list of metal entries", param_hint="--metal-spec") from exc
        if metal_spec is not None and not isinstance(spec, list):
            raise click.BadParameter("supply a JSON list of metal entries", param_hint="--metal-spec")
        try:
            metal_report = place_metals(r_canon, metal_source, r_canon, spec=spec)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if any(mm["status"] != "ok" for mm in metal_report["metals"]):
            click.echo(
                "build-rp: metal placement status not all 'ok' — see "
                "build_rp.json (downstream pre-opt should refine the "
                "first shell)", err=True)

    moves, move_warnings = derive_atom_moves(sel.mapped_rxn, ignore_h=True)
    m2p = resolve_map_to_pdb(
        r_canon, {substrate_resname: sub, cofactor_resname: cof},
        sel.mapped_rxn.split(">>")[0],
    )
    report: dict = {"canonicalize": canon, "map_source": sel.source,
                    "n_raw_moves": len(moves), "diagnostics": sel.diagnostics,
                    "metals": metal_report}
    if move_warnings or not moves:
        report.update(status="incomplete_moves", unsupported_moves=move_warnings)
        (out_dir / "build_rp.json").write_text(_json.dumps(report, indent=2))
        raise click.ClickException("build-rp cannot project all required moves; see build_rp.json")

    if oracle_a and oracle_b:
        rec = reconcile_moves_with_oracle(moves, m2p, Path(oracle_a),
                                          Path(oracle_b))
        kept = rec.kept
        report["reconcile"] = {
            "oracle_forming": rec.oracle_forming,
            "kept": [(m.moved_map, m.center_map) for m in kept],
            "dropped": rec.dropped,
            "uncovered_oracle_bonds": rec.uncovered_oracle_bonds,
        }
        if not kept or rec.uncovered_oracle_bonds:
            (out_dir / "build_rp.json").write_text(_json.dumps(report, indent=2))
            raise click.ClickException(
                "oracle reconcile failed (no kept move or uncovered true "
                "bond) — see build_rp.json"
            )
    else:
        kept = moves
        report["WARNING"] = (
            "no oracle: moves are auto-derived and NOT chemistry-validated. "
            "Use skill pairzyme-reaction-mapping for agent judgement, or "
            "pass --oracle-a/-b / --curated-mapped-rxn."
        )
        if sel.source != "auto" and curated_mapped_rxn is None:
            report["status"] = "UNJUDGED_AUTO_MAP"
            (out_dir / "build_rp.json").write_text(
                _json.dumps(report, indent=2))
            if not allow_untrusted_map:
                raise click.ClickException(
                    f"no-oracle path got source={sel.source!r}: moves are "
                    "auto-derived and NOT chemistry-validated. Provide "
                    "--oracle-a/-b OR --curated-mapped-rxn OR pass "
                    "--allow-untrusted-map to write an UNVALIDATED P "
                    "(downstream gets `build_rp.json[\"UNVALIDATED\"]`). "
                    "See skill pairzyme-reaction-mapping."
                )
            report["UNVALIDATED"] = True
            click.echo(
                "build-rp WARNING: --allow-untrusted-map -> P_complex.pdb "
                "is UNVALIDATED (auto-derived moves, no oracle/curated/agent "
                "judgement). See build_rp.json.", err=True,
            )

    # Every move, including its named neighbours, must resolve. The
    # library's partial diagnostic projection remains available separately.
    n_resolved = sum(1 for mv in kept if all(n in m2p for n in (
        mv.moved_map, mv.center_map, *mv.occupied_maps, *mv.old_partner_maps)))
    report["resolve"] = {"n_kept": len(kept), "n_resolved": n_resolved}
    if n_resolved != len(kept):
        report["status"] = "unresolved_moves"
        (out_dir / "build_rp.json").write_text(_json.dumps(report, indent=2))
        raise click.ClickException(
            f"build-rp: only {n_resolved}/{len(kept)} kept move(s) fully resolved to PDB "
            f"atoms (canonicalise / curated map-id mismatch). "
            "Check --substrate-resname/--cofactor-resname and curated "
            "map ids against the canonicalised atoms. See build_rp.json['resolve']."
        )

    p_out = out_dir / "P_complex.pdb"
    try:
        prep = project_state(r_canon, kept, m2p, p_out, strict=True)
    except ValueError as exc:
        report["status"] = "projection_failed"
        report["error"] = str(exc)
        (out_dir / "build_rp.json").write_text(_json.dumps(report, indent=2))
        raise click.ClickException(str(exc)) from exc
    report["project"] = prep
    report["status"] = prep["status"]
    report["chemical_validation"] = "unassessed"
    (out_dir / "build_rp.json").write_text(_json.dumps(report, indent=2))
    click.echo(
        f"build-rp: diagnostic R_canon.pdb + P_complex.pdb in {out_dir} "
        f"(map={sel.source}, kept={len(kept)} move(s), "
        f"resolved={n_resolved}); see build_rp.json"
    )


@cli.command("project-curated")
@click.option("--r-pdb", "r_pdb", type=click.Path(exists=True, path_type=Path),
              required=True, help="R complex PDB (the docked / built reactant complex)")
@click.option("--spec", type=click.Path(exists=True, path_type=Path),
              required=True,
              help='JSON spec with keys: form_bonds, break_bonds, drop_atoms, rename_atoms. '
                   'Schema -- form_bonds: [[r1,a1,r2,a2,length_aa], ...]; '
                   'break_bonds: [[r1,a1,r2,a2], ...]; '
                   'drop_atoms: [[res,atom], ...]; '
                   'rename_atoms: [[old_res,old_atom,new_res,new_atom], ...].')
@click.option("--out-pdb", "out_pdb", type=click.Path(path_type=Path),
              required=True, help="output P complex PDB path")
@click.option("--report-json", type=click.Path(path_type=Path),
              default=None, help="optional report JSON output")
def project_curated_cli(r_pdb: Path, spec: Path, out_pdb: Path,
                        report_json: Path | None):
    """Apply a curated projection to the reactant complex.

    Select atoms by CHAIN:RESSEQ and atom name. A unique residue name also
    works. A forming bond translates the first residue to the target distance.
    Dropping or renaming atoms also updates their connection records.
    """
    import json as _json
    from .docking.aam_projection import project_curated
    s = _json.loads(spec.read_text())
    try:
        rep = project_curated(
            r_pdb, out_pdb,
            break_bonds=[tuple(x) for x in s.get("break_bonds", [])],
            form_bonds=[tuple(x) for x in s.get("form_bonds", [])],
            drop_atoms=[tuple(x) for x in s.get("drop_atoms", [])],
            rename_atoms=[tuple(x) for x in s.get("rename_atoms", [])],
            strict=True,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"project-curated: wrote diagnostic geometry {out_pdb} "
        f"(form={rep['n_form']} break={rep['n_break']} "
        f"drop={rep['n_drop']} rename={rep['n_rename']})"
    )
    if rep.get("warnings"):
        for w in rep["warnings"]:
            click.echo(f"  warn: {w}", err=True)
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(_json.dumps(rep, indent=2))


@cli.command("add-ligand-conect")
@click.option("--pdb-in", "pdb_in", type=click.Path(exists=True, path_type=Path),
              required=True, help="input PDB; CONECT records of other residues are kept")
@click.option("--pdb-out", "pdb_out", type=click.Path(path_type=Path),
              required=True, help="output PDB with the CONECT records and formal charges")
@click.option("--residue", "residues", multiple=True,
              help='ligand residue, "RESNAME:SMILES". Every residue of that name gets the '
                   'bonds, bond orders and formal charges of the SMILES, matched onto its '
                   'atoms, so close non-bonded pairs (e.g. P-P in a diphosphate) are not '
                   'bonded. Repeat for several ligands.')
@click.option("--cross-bond", "cross_bonds", multiple=True,
              help='bond between residues, "RES1:ATOM1-RES2:ATOM2" or, when a residue name '
                   'occurs more than once, "CHAIN:RESSEQ:ATOM1-CHAIN:RESSEQ:ATOM2". '
                   'Repeat for several.')
@click.option("--bond-multiplier", type=float, default=1.30, show_default=True,
              help="distance cutoff = (cov_radius_i + cov_radius_j) * this, for candidate bonds")
@click.option("--distance-bonds", is_flag=True,
              help="if a SMILES does not match, write single bonds from distances instead of "
                   "stopping (for display only: orders and charges are missing, and close "
                   "contacts may be bonded)")
def add_ligand_conect_cli(
    pdb_in: Path, pdb_out: Path,
    residues: tuple[str, ...], cross_bonds: tuple[str, ...],
    bond_multiplier: float, distance_bonds: bool,
) -> None:
    """Write CONECT records and formal charges of ligand residues from their SMILES.

    Bonds between residues are written only for ``--cross-bond``. A SMILES that
    does not match its residue stops the command.

    Example::

        pairzyme add-ligand-conect --pdb-in complex.pdb --pdb-out out.pdb
          --residue 'DMA:CC(C)=CCOP(=O)([O-])OP(=O)([O-])[O-]' --residue 'MG:[Mg+2]'
    """
    from .ligand_conect import add_ligand_conect

    try:
        report = add_ligand_conect(pdb_in, pdb_out, residues, cross_bonds,
                                   bond_multiplier=bond_multiplier, distance_bonds=distance_bonds)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    for line in report["messages"]:
        click.echo("  " + line)
    click.echo(f"add-ligand-conect: wrote {pdb_out} ({report['n_bonds']} CONECT)")


@cli.command("cofactor-state")
@click.option("--pdb", "pdb_in", type=click.Path(exists=True, path_type=Path), required=True,
              help="PDB containing the cofactor residue (e.g. a crystal receptor).")
@click.option("--chain", required=True, help="chain ID of the residue")
@click.option("--resseq", type=int, required=True, help="residue number of the residue")
@click.option("--resname", required=True, help="residue name in the PDB (e.g. SAH)")
@click.option("--smiles", required=True,
              help="target state as SMILES with explicit stereo (e.g. SAM)")
@click.option("--out-resname", required=True, help="residue name to write (e.g. SAM)")
@click.option("--map", "map_csv", type=click.Path(exists=True, path_type=Path), default=None,
              help="CSV crystal_atom,target_index (0-based SMILES heavy-atom index); "
                   "replaces the MCS mapping")
@click.option("--new-atom-names", default=None,
              help="comma-separated names for the added atoms in SMILES order (e.g. CE)")
@click.option("--any-element", is_flag=True, help="let the MCS match any element")
@click.option("--min-mcs-fraction", type=float, default=0.75, show_default=True,
              help="minimum MCS size as a fraction of the larger heavy-atom count")
@click.option("--out", "out_pdb", type=click.Path(path_type=Path), required=True,
              help="output PDB")
def cofactor_state_cli(pdb_in: Path, chain: str, resseq: int, resname: str, smiles: str,
                       out_resname: str, map_csv: Path | None, new_atom_names: str | None,
                       any_element: bool, min_mcs_fraction: float, out_pdb: Path) -> None:
    """Turn a cofactor residue into the state given by SMILES (e.g. SAH -> SAM).

    Matched atoms keep their crystal coordinates and names; only the missing
    atoms are placed (constrained embedding, SMILES stereo enforced). Prints a
    JSON report (mapping, added atoms with the closest protein heavy atom,
    stereo check). Added atoms are not moved; review their contacts.
    Exit status 1 if the stereo check of the written residue fails.
    """
    from .receptor.cofactor_state import build_cofactor_state

    names = [n.strip() for n in new_atom_names.split(",")] if new_atom_names else None
    try:
        rep = build_cofactor_state(pdb_in, chain, resseq, resname, smiles, out_pdb,
                                   out_resname, mapping_csv=map_csv, new_atom_names=names,
                                   any_element=any_element, min_fraction=min_mcs_fraction)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep["stereo"]["ok"] else 1)


@cli.command("check-stereo")
@click.option("--pdb", "pdb_in", type=click.Path(exists=True, path_type=Path), required=True,
              help="PDB containing the residue")
@click.option("--resname", required=True, help="residue name to check")
@click.option("--smiles", required=True, help="reference SMILES with explicit stereo")
@click.option("--chain", default=None, help="limit to this chain")
@click.option("--resseq", type=int, default=None, help="limit to this residue number")
@click.option("--map", "map_csv", type=click.Path(exists=True, path_type=Path), default=None,
              help="CSV crystal_atom,target_index; replaces the MCS mapping")
@click.option("--any-element", is_flag=True, help="let the MCS match any element")
def check_stereo_cli(pdb_in: Path, resname: str, smiles: str, chain: str | None,
                     resseq: int | None, map_csv: Path | None, any_element: bool) -> None:
    """Compare the 3D CIP label (rdCIPLabeler) of every stereocentre with the SMILES.

    Exit status 1 on any mismatch or unassigned centre.
    """
    from .receptor.cofactor_state import check_stereo

    try:
        res = check_stereo(pdb_in, smiles, resname, chain=chain, resseq=resseq,
                           mapping_csv=map_csv, any_element=any_element)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(res, indent=2))
    raise SystemExit(0 if all(r["ok"] for r in res) else 1)


@cli.command("select-pose")
@click.option("--docked", type=click.Path(exists=True, file_okay=False, path_type=Path),
              required=True, help="build output dir (reads _multipass/multipass_seed*.pdbqt)")
@click.option("--receptor", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              required=True, help="receptor PDB used for docking (protein + cofactors)")
@click.option("--receptor-atom", required=True,
              help='reactive receptor/cofactor atom, "RES:ATOM" or "CHAIN:RESSEQ:ATOM" (e.g. SAM:CE)')
@click.option("--ligand-smarts", required=True,
              help="SMARTS whose first atom is the reactive ligand atom (several equivalent atoms: the closest counts)")
@click.option("--angle-atom", default=None,
              help='atom bonded to --receptor-atom for the attack angle '
                   '(angle-atom - receptor-atom ... ligand-atom, e.g. SAM:SD)')
@click.option("--angle-ligand-index", type=int, default=None,
              help="index, in the --ligand-smarts match, of the ligand atom bonded to the reactive "
                   "one; the angle is then receptor-atom ... ligand-atom - that atom (an SN2 at the "
                   "substrate, e.g. --ligand-smarts '[CX4]Cl' --angle-ligand-index 1 for OD2...C-Cl)")
@click.option("--max-distance", type=float, default=5.0, show_default=True,
              help="keep poses with reactive distance <= this (A)")
@click.option("--min-clearance", type=float, default=2.0, show_default=True,
              help="keep poses whose closest ligand-receptor heavy-atom distance (protein, "
                   "cofactors, metals; as validate's clash check) is >= this (A)")
@click.option("--max-affinity", type=float, default=0.0, show_default=True,
              help="keep poses whose gnina affinity (kcal/mol) is <= this")
@click.option("--rank", type=click.Choice(["angle", "distance", "affinity"]),
              default=None, help="order among kept poses (default: angle if --angle-atom, else distance)")
@click.option("--pose", "pose_key", default=None,
              help='write this pose instead of the ranked best, "SEED:MODE"')
@click.option("--resname", default="LIG", show_default=True, help="ligand residue name in the output")
@click.option("--chain", default="X", show_default=True, help="ligand chain ID in the output")
@click.option("--out", type=click.Path(path_type=Path), required=True, help="output dir")
def select_pose_cli(docked, receptor, receptor_atom, ligand_smarts, angle_atom, angle_ligand_index,
                    max_distance, min_clearance, max_affinity, rank, pose_key, resname, chain, out):
    """Measure every multiseed pose and write one as a receptor complex.

    Writes ``poses.json`` (seed, mode, affinity, distance, angle, clearance
    for every pose), ``complex.pdb`` (receptor + pose with hydrogens and
    CONECT records whose bond orders come from the SMILES, ready for
    ``validate`` / ``handoff``) and ``selection.json``. Exit code 1 if no
    pose passes the filters or the pose's stereochemistry differs from the
    docked SMILES.

    Example::

        pairzyme select-pose --docked docked_s100 --receptor receptor_SAM.pdb \\
          --receptor-atom SAM:CE --angle-atom SAM:SD \\
          --ligand-smarts '[CH1]=[CX3]([CH3])[CH3]' --resname GPP --out select
    """
    from .pose_select import choose, default_pose_files, keep, scan_poses, write_complex

    files = default_pose_files(docked)
    if not files:
        raise click.ClickException(f"no _multipass/multipass_seed*.pdbqt under {docked}")
    if angle_atom and angle_ligand_index is not None:
        raise click.ClickException("give --angle-atom or --angle-ligand-index, not both")
    rows, by_key = scan_poses(files, receptor, receptor_atom, ligand_smarts, angle_atom,
                              angle_ligand_index)
    out.mkdir(parents=True, exist_ok=True)
    (out / "poses.json").write_text(json.dumps(rows, indent=1))
    if rank is None:
        rank = "angle" if (angle_atom or angle_ligand_index is not None) else "distance"
    if pose_key:
        seed, mode = (int(t) for t in pose_key.split(":"))
        pick = next((r for r in rows if (r["seed"], r["mode"]) == (seed, mode)), None)
        if pick is None:
            raise click.ClickException(f"pose {pose_key} not found")
    else:
        pick = choose(rows, max_distance, min_clearance, rank, max_affinity)
    n_ok = sum(1 for r in rows if keep(r, max_distance, min_clearance, max_affinity))
    click.echo(f"select-pose: {len(rows)} poses from {len(files)} files; {n_ok} within "
               f"{max_distance} A, clearance >= {min_clearance} A, affinity <= {max_affinity}")
    sel = {"n_poses": len(rows), "n_kept": n_ok, "rank": rank, "max_distance": max_distance,
           "min_clearance": min_clearance, "max_affinity": max_affinity,
           "receptor_atom": receptor_atom,
           "angle_atom": angle_atom, "angle_ligand_index": angle_ligand_index,
           "ligand_smarts": ligand_smarts, "chosen": pick}
    if pick is None:
        (out / "selection.json").write_text(json.dumps(sel, indent=1))
        click.echo("  no pose passes the filters", err=True)
        sys.exit(1)
    info = write_complex(by_key[(pick["seed"], pick["mode"])], receptor, out / "complex.pdb",
                         resname=resname, chain=chain)
    sel.update(info)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    ang = f", angle {pick['angle']:.1f} deg" if pick["angle"] is not None else ""
    click.echo(f"  chose seed {pick['seed']} mode {pick['mode']}: distance "
               f"{pick['distance']:.2f} A{ang}, affinity {pick['affinity']:.2f}, "
               f"clearance {pick['clearance']:.2f} A -> {out / 'complex.pdb'}")
    if not info["stereo_ok"]:
        click.echo(f"  stereo differs: docked {info['smiles_docked']} vs pose "
                   f"{info['smiles_pose']}", err=True)
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    cli()
