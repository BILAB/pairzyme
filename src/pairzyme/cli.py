"""pairzyme CLI entrypoint.

Each sub-command is intentionally thin — argument plumbing only — and
delegates the actual chemistry to module-level functions in `aam/`,
`docking/`, `scoring/`, `validation/`, `receptor/`, `af3/`.

Main commands (flat, no sub-commands):
    map        — AAM mapping (RXNMapper / SLAPMapper / MCS / auto)
    predict    — single cmd with `--steps prepare,run,collect`
                 (AF3 / Boltz backend; backend-agnostic collect)
    build      — end-to-end coupled-multistate dock (yaml `backend:` field
                 dispatches to AF3 / Boltz)
    solo       — single-state reactant complex from Boltz-2, with reaction
                 restraints only if no free model has the reactive geometry
    paths      — complexes of all states (R, IM, P ...), chosen as the path
                 along which the substrate moves least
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
    COFOLD_SAMPLES,
    COFOLD_SEEDS,
    DEFAULT_HEAVY_ATOM_RMSD_THRESH_A,
    DEFAULT_IN_LINE_ANGLE_MIN_DEG,
    DEFAULT_RXN_CENTER_RMSD_THRESH_A,
    PATHS_BOLTZ_SEEDS,
    PATHS_DOCK_MODES,
    PATHS_DOCK_SCORE_WEIGHT,
    PATHS_DOCK_SEEDS,
    PATHS_DOCKED_COST_A,
    PATHS_KEEP,
    PATHS_STEP_LIMIT_A,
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
              help="ligand residue as CHAIN:RESSEQ, including its insertion code")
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


def _mapped_side(smiles: str):
    """One side of a reaction SMILES; hydrogens with a map number stay atoms."""
    from rdkit import Chem

    from .aam.bond_changes import _read_mapped_smiles

    mol = _read_mapped_smiles(smiles, ignore_h=False)
    keep = Chem.RemoveHsParameters()
    keep.removeMapped = False
    return mol if mol is None else Chem.RemoveHs(mol, keep)


def _given_map(mapped: str) -> str:
    """Check the map numbers that the user wrote: unique on each side, and the same element on both."""
    sides = [_mapped_side(s) for s in mapped.split(">>")]
    if len(sides) != 2 or None in sides:
        raise click.ClickException("--mapper given needs a valid reaction SMILES with map numbers")
    elements = []
    for name, mol in zip(("reactant", "product"), sides):
        atoms = [a for a in mol.GetAtoms() if a.GetAtomMapNum()]
        element = {a.GetAtomMapNum(): (a.GetSymbol(), a.GetIsotope()) for a in atoms}
        if len(element) != len(atoms):
            raise click.ClickException(f"--mapper given: a map number occurs twice on the {name} side")
        elements.append(element)
    common = elements[0].keys() & elements[1].keys()
    if not common:
        raise click.ClickException("--mapper given: the reaction SMILES has no map numbers")
    wrong = sorted(m for m in common if elements[0][m] != elements[1][m])
    if wrong:
        raise click.ClickException(f"--mapper given: map number(s) {wrong} belong to different elements on the two sides")
    return mapped


def _number_all_atoms(mapped: str) -> str:
    """Give atoms without a partner a map number of their own.

    In a reaction SMILES without the co-substrate, the bond to the atom that comes from it is
    then among the bonds that form.
    """
    from rdkit import Chem

    sides = [_mapped_side(s) for s in mapped.split(">>", 1)]
    if None in sides or all(a.GetAtomMapNum() for m in sides for a in m.GetAtoms()):
        return mapped
    number = max(a.GetAtomMapNum() for m in sides for a in m.GetAtoms())
    for mol in sides:
        for atom in mol.GetAtoms():
            if not atom.GetAtomMapNum():
                number += 1
                atom.SetAtomMapNum(number)
    return ">>".join(Chem.MolToSmiles(m) for m in sides)


def _map_payload(reaction_smiles: str, mapper: str) -> dict:
    """The atom map of a reaction, as written by `map` and used by `build`."""
    from .aam.bond_changes import extract_bond_changes

    extra: dict = {}
    if mapper == "given":
        mapped, confidence = _given_map(reaction_smiles), 1.0
    elif mapper == "rxnmapper":
        from .aam.rxnmapper_wrap import map_reaction

        result = map_reaction(reaction_smiles)
        mapped, confidence = result.mapped_rxn, result.confidence
    elif mapper == "slap":
        try:
            from slapmapper.aam import SlapAAM  # type: ignore[import-not-found]
        except ImportError as exc:
            raise click.ClickException("--mapper slap needs SLAPMapper: https://github.com/shin1koda/slap-mapper") from exc

        slap = SlapAAM(binary=True)
        slap.map_smiles(reaction_smiles)
        if not slap.results:
            raise click.ClickException("SLAPMapper returned no mapping; check the reaction SMILES")
        mapped = slap.results[0]["smiles"]
        # SLAPMapper gives a cost and no probability
        confidence = 1.0 / (1.0 + float(slap.results[0].get("val", 0)) / 10.0)
    elif mapper == "mcs":
        from .aam.mcs_mapper import map_reaction_mcs

        result = map_reaction_mcs(reaction_smiles)
        mapped, confidence = result.mapped_rxn, result.confidence
        extra["alternatives"] = result.alternatives
        if result.n_unmapped:
            click.echo(f"map: {result.n_unmapped} heavy atoms have no partner; add the missing molecules "
                       "(leaving group, water) to the reaction SMILES", err=True)
        if result.n_unmapped_h:
            click.echo(f"map: {result.n_unmapped_h} hydrogen(s) written as an atom of their own, such as [H+], are part of "
                       "a molecule on the other side; the mapping does not say where they go. To follow a proton, write "
                       "it with a map number on both sides and use --mapper given", err=True)
        if result.alternatives:
            click.echo(f"map: {len(result.alternatives)} other mappings change as few bonds; the structures alone do "
                       "not decide between them. Compare `bond_changes` with the known mechanism and take the "
                       "right one from `alternatives`", err=True)
    else:
        from .aam.auto_mapper import map_reaction_auto

        result = map_reaction_auto(reaction_smiles)
        mapped, confidence = result.mapped_rxn, result.confidence
        for warning in result.warnings:
            click.echo(f"map: {warning}", err=True)
        if result.ensemble_status != "unanimous":
            click.echo(f"map: the mappers do not agree ({result.n_agree} of 3 give the first mapping); compare "
                       "`mappings` with the known mechanism", err=True)
        extra = {
            "ensemble_status": result.ensemble_status,
            "n_agree": result.n_agree,
            "n_backends_consistent": result.n_backends_consistent,
            "warnings": result.warnings,
            "mappings": [{
                "mapped_rxn": m.mapped_rxn,
                "bond_changes": m.bond_changes,
                "confidence": m.confidence,
                "source_mapper": m.source_mapper,
                "source_mode": m.source_mode,
                "signature": list(m.signature),
            } for m in result.mappings],
            "per_backend": result.per_backend,
        }
    mapped = _number_all_atoms(mapped)
    reactant, product = mapped.split(">>", 1)
    return {
        "input": reaction_smiles,
        "mapped_rxn": mapped,
        "mapped_smiles": {"R": reactant, "P": product},
        "sides": ["R", "P"],
        "confidence": confidence,
        "mapper": mapper,
        "bond_changes": [{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind}
                         for b in extract_bond_changes(mapped)],
        **extra,
    }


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
    type=click.Choice(["rxnmapper", "slap", "mcs", "auto", "given"]),
    default="rxnmapper",
    show_default=True,
    help="rxnmapper: transformer model (Schwaller 2021). mcs: the mapping that changes the fewest "
    "bonds, without a model. slap: graph matching (Koda 2025, installed separately). "
    "auto: all of them, with a comparison. given: the map numbers in the reaction SMILES.",
)
@click.option(
    "--analyzer",
    type=click.Choice(["off", "atom-flow"]),
    default="atom-flow",
    show_default=True,
    help="atom-flow: list the atoms that stay, move to another molecule, leave or arrive",
)
def map(reaction_smiles: str, out: Path | None, mapper: str, analyzer: str) -> None:
    """Map the atoms of a reaction SMILES and list the bonds that form and break."""
    payload = _map_payload(reaction_smiles, mapper)
    if analyzer == "atom-flow":
        from .aam.atom_flow import classify_atom_flow

        payload["atom_flow"] = classify_atom_flow(payload["mapped_rxn"])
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
                     ligand_resname: str | None, backend: str) -> dict:
    from .backends import get_backend

    collect_in = list(inputs) if inputs else [out_dir / "runs"]
    if not all(path.exists() for path in collect_in):
        raise click.UsageError("--steps=collect needs positional INPUTS or the runs directory from predict.")
    into_dir = out_dir / "receptors"
    rows: list[dict] = []
    cfg = {"ligand_resname": ligand_resname, "rows": rows, "used_targets": set()}
    collector = get_backend(backend)
    n_collected = sum(len(collector.collect(path, into_dir, cfg)) for path in collect_in)
    click.echo(f"Collected {n_collected} of {len(rows)} models.", err=True)
    return {"receptors_dir": str(into_dir), "curated": rows, "n_collected": n_collected, "n_models": len(rows)}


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
    help="ligand 3-letter resname for collect step; needed if a model holds several molecules",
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
        if chosen is None:
            chosen = (backend or (load_config(config_path)["backend"] if config_path else "af3")).lower()
            summary["backend"] = chosen
        summary["collect"] = collection = _predict_collect(out_dir, extra_inputs, ligand_resname, chosen)

    click.echo(json.dumps(summary, indent=2))
    if "collect" in requested and collection["n_collected"] == 0:
        raise SystemExit(1)


@cli.command("solo")
@click.option("--config", "config_path", required=True, type=click.Path(path_type=Path, exists=True),
              help="definition of the reaction: proteins, ligands, and the contacts and angles of the reacting atoms")
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path), help="output directory")
@click.option("--seeds", default=",".join(str(s) for s in COFOLD_SEEDS), show_default=True,
              help="random seeds, separated by commas")
@click.option("--samples", type=click.IntRange(min=1), default=COFOLD_SAMPLES, show_default=True,
              help="models per seed")
@click.option("--boltz-python", type=click.Path(path_type=Path, exists=True), default=None,
              help="Python of the environment that has Boltz-2 (default: the one next to `boltz` on PATH)")
@click.option("--cache", type=click.Path(path_type=Path), default=Path("~/.boltz"), show_default=True,
              help="weights and molecule dictionary of Boltz-2")
@click.option("--use-msa-server", is_flag=True,
              help="make missing alignments on the ColabFold server; the sequences are sent there")
@click.option("--boltz-arg", "extra", multiple=True, help="one more argument for `boltz predict`; repeatable")
@click.option("--prepare-only", is_flag=True, help="check the definition and write the Boltz-2 inputs")
def solo_cli(config_path: Path, out_dir: Path, seeds: str, samples: int, boltz_python: Path | None, cache: Path,
             use_msa_server: bool, extra: tuple[str, ...], prepare_only: bool) -> None:
    """Predict a single-state reactant complex with Boltz-2 and keep it only if it can react.

    The complex is first predicted without restraints. If no model has the
    reactive geometry, the right stereochemistry and no clash, it is predicted
    again with restraints on the reacting atoms (needs RGI-toolkit). If none of
    those fits either, the command stops with exit code 1.

    A model that fits is accepted if the free models agree on the place of the
    substrate. If not, it is written to <out>/uncertain and the exit code is 1.

    Writes <out>/result.json, and for an accepted model <out>/complex_R.pdb,
    components.json and pocket.json. Finished seeds are kept on a second run.
    """
    from .cofold.run import cofold, summary

    try:
        numbers = tuple(int(s) for s in seeds.split(","))
    except ValueError:
        raise click.BadParameter("whole numbers separated by commas, e.g. 0,1,2", param_hint="--seeds") from None
    try:
        result = cofold(config_path, out_dir, python=boltz_python, cache=cache, seeds=numbers, samples=samples,
                        msa_server=use_msa_server, prepare_only=prepare_only, extra=extra)
    except (ValueError, RuntimeError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(summary(result))
    if result["status"] not in ("accepted", "prepared"):
        raise SystemExit(1)


@cli.command("paths")
@click.option("--config", "config_path", required=True, type=click.Path(path_type=Path, exists=True),
              help="definition of the reaction: proteins, and for every state its ligands, contacts and angles")
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path), help="output directory")
@click.option("--seeds", default=",".join(str(s) for s in PATHS_BOLTZ_SEEDS), show_default=True,
              help="seeds of Boltz-2, separated by commas; one model each, which is also a receptor for docking")
@click.option("--dock-seeds", type=click.IntRange(min=1), default=PATHS_DOCK_SEEDS, show_default=True,
              help="gnina seeds per receptor, each run without and with the attraction between the reacting atoms")
@click.option("--dock-modes", type=click.IntRange(min=1), default=PATHS_DOCK_MODES, show_default=True,
              help="poses per gnina run, at most; twice as many if the substrate is bonded to the protein")
@click.option("--docked-cost", type=click.FloatRange(min=0), default=PATHS_DOCKED_COST_A, show_default=True,
              help="Å added to the total shift for every docked pose in a path")
@click.option("--dock-score-weight", type=click.FloatRange(min=0), default=PATHS_DOCK_SCORE_WEIGHT, show_default=True,
              help="Å per kcal/mol above the best docked score in each state, added to docked poses")
@click.option("--step-limit", type=click.FloatRange(min=0, min_open=True), default=PATHS_STEP_LIMIT_A, show_default=True,
              help="largest shift of the substrate in one step, Å")
@click.option("--keep", type=click.IntRange(min=1), default=PATHS_KEEP, show_default=True,
              help="paths to write; each passes through another place than the better ones")
@click.option("--threads", type=click.IntRange(min=1), default=8, show_default=True, help="CPU threads for gnina")
@click.option("--boltz-python", type=click.Path(path_type=Path, exists=True), default=None,
              help="Python of the environment that has Boltz-2 (default: the one next to `boltz` on PATH)")
@click.option("--cache", type=click.Path(path_type=Path), default=Path("~/.boltz"), show_default=True,
              help="weights and molecule dictionary of Boltz-2")
@click.option("--use-msa-server", is_flag=True,
              help="make missing alignments on the ColabFold server; the sequences are sent there")
@click.option("--boltz-arg", "extra", multiple=True, help="one more argument for `boltz predict`; repeatable")
@click.option("--stop-after", type=click.Choice(["prepare", "predict"]), default=None,
              help="prepare: check the definition and write the Boltz-2 inputs; predict: also run Boltz-2 (GPU)")
def paths_cli(config_path: Path, out_dir: Path, seeds: str, dock_seeds: int, dock_modes: int, docked_cost: float,
              dock_score_weight: float, step_limit: float, keep: int, threads: int, boltz_python: Path | None,
              cache: Path, use_msa_server: bool, extra: tuple[str, ...], stop_after: str | None) -> None:
    """Build the complex of every state and choose the path with the least motion of the substrate.

    Every state (for example R, IM and P) is built on its own: models of
    Boltz-2 with restraints on the reacting atoms, and poses that gnina docks
    into each of these models. Candidates that cannot react, clash or have the
    wrong stereochemistry are dropped. Among all combinations of the others,
    the path with the smallest total (shifts of the substrate, plus
    --docked-cost for every docked pose) is written to <out>/path1, and paths
    through other places to path2, path3 and so on.

    The exit code is 1 if there is no path. Finished parts are kept on a second run.
    """
    from .paths.run import find_paths, summary

    try:
        numbers = tuple(int(s) for s in seeds.split(","))
    except ValueError:
        raise click.BadParameter("whole numbers separated by commas, e.g. 0,1,2", param_hint="--seeds") from None
    try:
        result = find_paths(config_path, out_dir, python=boltz_python, cache=cache, seeds=numbers, dock_seeds=dock_seeds,
                            dock_modes=dock_modes, docked_cost=docked_cost, dock_score_weight=dock_score_weight,
                            step_limit=step_limit, keep=keep, threads=threads, msa_server=use_msa_server,
                            stop_after=stop_after, extra=extra)
    except (ValueError, RuntimeError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(summary(result))
    if result["status"] == "no_path":
        raise SystemExit(1)


@cli.command("build")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="build YAML: receptor, pocket_json, states, maps and coupled",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="output directory",
)
@click.option(
    "--reactive-dock",
    type=click.Choice(["gauss", "multiseed", "tether", "none"], case_sensitive=False),
    default=None,
    help=(
        "How the docking of states given as one SDF brings the reacting atoms together. "
        "multiseed: several gnina runs, filtered by the distance of the reacting atoms (coupled.multipass). "
        "gauss: an attractive potential at the reacting atom of the receptor; it acts on every ligand atom (coupled.bias_grid). "
        "tether: a temporary bond between the reacting atoms (coupled.bridge_dock). "
        "none: one gnina run. "
        "Default: the search whose block is in the YAML, or none."
    ),
)
@click.option(
    "--gauss-strength",
    type=click.FloatRange(min=0.0),
    default=None,
    help="depth of the potential of --reactive-dock gauss in kcal/mol (default: coupled.bias_grid.well_depth, or 0.5)",
)
@click.option(
    "--relax/--no-relax",
    default=None,
    help=(
        "Relax the ligand and the side chains around it with UFF (needs the Python module of Open Babel); "
        "the backbone, cofactors and metals stay fixed. For states given as one SDF. "
        "Default: coupled.relax, or off."
    ),
)
def build(
    config_path: Path,
    out_dir: Path,
    reactive_dock: str | None,
    gauss_strength: float | None,
    relax: bool | None,
) -> None:
    """Build the complexes of all states from a prepared receptor.

    The seed state is docked with gnina, and the other states are placed from
    it. The YAML names the receptor and pocket (from `curate` or `predict`), the
    molecule(s) of every state and the atom map (from `map`).

    Writes <out>/complex_<state>_top<i>.pdb, <out>/final_candidate_<state>_complex.pdb
    and <out>/summary.json. Check every complex with `validate` before use.
    """
    manifest = _build(config_path, out_dir, reactive_dock=reactive_dock and reactive_dock.lower(),
                      gauss_strength=gauss_strength, relax=relax)
    click.echo(json.dumps(manifest, indent=2))
    if manifest["final_candidate"] is None:
        raise click.ClickException(_no_candidate(manifest))


def _no_candidate(manifest: dict) -> str:
    reason = (manifest.get("failed") or ["see `checks`"])[0]
    return f"no candidate passed the checks ({reason}); see {manifest['summary_json']}"


def _build(config_path: Path, out_dir: Path, *, reactive_dock: str | None = None,
           gauss_strength: float | None = None, relax: bool | None = None) -> dict:
    from .docking.build import build_from_config

    try:
        return build_from_config(config_path, out_dir, search=reactive_dock,
                                 gauss_strength=gauss_strength, relax=relax)
    except (ValueError, RuntimeError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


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
    help="ligand 3-letter resname; needed if the structure holds several molecules",
)
@click.option(
    "--pocket-center",
    default=None,
    help="pocket centre 'x,y,z' (Å); required for apo mode, ignored for other modes",
)
@click.option(
    "--verify-smiles",
    default=None,
    help="match the retained product ligand to this SMILES and report its atom order",
)
@click.option("--keep-waters", is_flag=True, help="Retain ordered waters; review their role before docking or MD.")
@click.option("--chain", default=None, help="keep only this chain")
@click.option("--ligand-residue", default=None, metavar="CHAIN:RESSEQ",
              help="the copy of the ligand that marks the pocket, if there are several (default: the first)")
@click.option("--keep-resname", "keep_resnames", multiple=True,
              help="part of the enzyme: a cofactor that is not the ligand (e.g. NAP), or a modified amino acid")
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

    With `--verify-smiles`, match the retained product ligand and append
    its atom order to the report.
    """
    from .receptor.curator import curate_receptor

    center = None
    if pocket_center is not None:
        parts = [float(x) for x in pocket_center.split(",")]
        if len(parts) != 3:
            raise click.BadParameter("--pocket-center expects 'x,y,z'")
        center = (parts[0], parts[1], parts[2])
    if verify_smiles and mode != "product":
        raise click.BadParameter("Use --mode product to keep the ligand checked by --verify-smiles.")
    try:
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
            keep_static=[r.upper() for r in keep_resnames],
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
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
    if res.static_entities_kept:
        click.echo("curate: kept with the protein: " + ", ".join(res.static_entities_kept)
                   + "; remove what is not part of the enzyme with --drop-resname", err=True)
    if verify_smiles:
        from .aam.atom_order import verify_ligand_atom_order

        v_lig = ligand_resname or res.ligand_resname
        if not v_lig:
            raise click.BadParameter(
                "--verify-smiles requires --ligand (or an auto-detected "
                "ligand resname) to identify which residue to match."
            )
        from .validation.qmmm_oracle import parse_residue_id, residue_id

        candidates = {residue_id(line) for line in res.receptor_pdb.read_text().splitlines()
                      if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() == v_lig}
        if ligand_residue is not None:
            ch, number, icode = parse_residue_id(ligand_residue)
            candidates &= {f"{ch}:{number}{icode}"}
        if len(candidates) != 1:
            raise click.BadParameter("--verify-smiles needs one retained ligand. "
                                     "Use --ligand-residue CHAIN:RESSEQ. "
                                     f"Matching residues: {', '.join(sorted(candidates)) or 'none'}.")
        try:
            v = verify_ligand_atom_order(res.receptor_pdb, candidates.pop(), verify_smiles)
        except ValueError as exc:
            raise click.ClickException(f"--verify-smiles: {exc}") from exc
        payload["verify_atom_order"] = {
            "matched": v.matched,
            "n_atoms_pdb": v.n_atoms_mol,
            "n_atoms_smiles": v.n_atoms_smiles,
            "map_pdb_to_smiles": v.map_pdb_to_smiles,
        }
    click.echo(json.dumps(payload, indent=2))
    if verify_smiles and not v.matched:
        raise SystemExit(1)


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
    help="ligand residue as CHAIN:RESSEQ, including its insertion code",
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
    default=None,
    help="NAC partner residue as CHAIN:RESSEQ, including the insertion code (e.g. A:124B)",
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
    cofactor_resseq: str | None,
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

    try:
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
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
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
@click.option("--reaction-smiles", "-r", required=True,
              help="reaction SMILES (e.g. 'CC(=O)O.CO>>CC(=O)OC.O')")
@click.option("--build-yaml", "build_yaml_path", default=None, type=click.Path(path_type=Path, exists=True),
              help="build YAML with receptor, pocket_json, states and coupled; without it, only the atom map is written")
@click.option("--out", "out_dir", required=True, type=click.Path(path_type=Path), help="output directory")
@click.option("--mapper", type=click.Choice(["rxnmapper", "slap", "mcs", "auto", "given"]), default="rxnmapper", show_default=True)
@click.option("--reactive-dock", type=click.Choice(["gauss", "multiseed", "tether", "none"], case_sensitive=False),
              default=None, help="as in `pairzyme build`")
@click.option("--relax/--no-relax", default=None, help="as in `pairzyme build`")
def run(
    reaction_smiles: str,
    build_yaml_path: Path | None,
    out_dir: Path,
    mapper: str,
    reactive_dock: str | None,
    relax: bool | None,
) -> None:
    """Map the reaction, build the complexes and validate every molecule.

    The receptor and pocket in the build YAML come from `curate` or `predict`.
    The atom map of this run replaces the R/P entry of `maps:` in the YAML.

    Writes <out>/map/mapping.json, <out>/build/, <out>/validate/validation.json
    and <out>/REPORT.md. The exit code is 1 if a complex fails the validation.
    """
    import yaml as _yaml

    from .aam.atom_flow import classify_atom_flow
    from .common.yaml_loader import absolute_build_config

    payload = _map_payload(reaction_smiles, mapper)
    payload["atom_flow"] = classify_atom_flow(payload["mapped_rxn"])
    map_json = out_dir / "map" / "mapping.json"
    map_json.parent.mkdir(parents=True, exist_ok=True)
    map_json.write_text(json.dumps(payload, indent=2))
    kinds = [b["kind"] for b in payload["bond_changes"]]
    report = ["# Pipeline report", "", f"- Reaction: `{reaction_smiles}`",
              f"- Atom map ({mapper}, confidence {payload['confidence']:.3f}): {map_json}",
              f"- Bonds: {kinds.count('forming')} forming, {kinds.count('breaking')} breaking"]
    result = {"out_dir": str(out_dir), "map_json": str(map_json), "n_bond_changes": len(kinds)}
    problem = None
    if build_yaml_path is None:
        report.append("- Build: not requested (no --build-yaml)")
    else:
        build_dir = out_dir / "build"
        build_dir.mkdir(exist_ok=True)
        config = _yaml.safe_load(build_yaml_path.read_text())
        others = [m for m in config.get("maps") or [] if set(m.get("sides") or []) - {"R", "P"}]
        config["maps"] = [{"sides": ["R", "P"], "path": str(map_json.resolve())}, *others]
        build_yaml = build_dir / "build.yaml"
        build_yaml.write_text(_yaml.safe_dump(absolute_build_config(config, build_yaml_path.parent), sort_keys=False))
        validation, final = {"overall_ok": False, "endpoints": {}}, None
        try:
            manifest = _build(build_yaml, build_dir, reactive_dock=reactive_dock and reactive_dock.lower(),
                              relax=relax)
            final = manifest["final_candidate"]
            if final is None:
                problem = _no_candidate(manifest)
        except click.ClickException as exc:
            problem = exc.message
        if final is not None:
            validation = _validate_endpoints(final, payload["mapped_smiles"])
            if not validation["overall_ok"]:
                missing = [s for s, e in validation["endpoints"].items() if e["status"] == "missing"]
                problem = (f"the build result has no complex of state {', '.join(missing)}" if missing
                           else "a complex failed the validation")
            result["complex_pdb_by_state"] = final["complex_pdb_by_state"]
            report += [f"- Complex {s}: {p}" for s, p in final["complex_pdb_by_state"].items()]
        validation_json = out_dir / "validate" / "validation.json"
        validation_json.parent.mkdir(exist_ok=True)
        validation_json.write_text(json.dumps(validation, indent=2))
        result["validation_json"] = str(validation_json)
        report += [f"- {s}: {e['status']}" + (f" ({e['reason']})" if e.get("reason") else "")
                   for s, e in validation["endpoints"].items()]
        report.append(f"- Validation: {validation_json}")
        if problem:
            report.append(f"- Problem: {problem}")
    (out_dir / "REPORT.md").write_text("\n".join(report) + "\n")
    result["report"] = str(out_dir / "REPORT.md")
    click.echo(json.dumps(result, indent=2))
    if problem:
        raise click.ClickException(problem)


def _validate_endpoints(final: dict, mapped_smiles: dict[str, str]) -> dict:
    """Check every molecule that the build placed, and that it placed all molecules of both states."""
    from rdkit import Chem

    from .validation.structure_check import validate_component

    endpoints = {}
    paths, components = final["complex_pdb_by_state"], final["components_by_state"]
    for state in dict.fromkeys([*mapped_smiles, *paths]):
        path, built = paths.get(state), components.get(state)
        if not path or not built:
            endpoints[state] = {"complex_pdb": path and str(path), "reference_smiles": mapped_smiles.get(state),
                                "components": [], "status": "missing",
                                "reason": f"the build result has no {'molecules' if path else 'complex'} for state {state}"}
            continue
        checks = [validate_component(Path(path), c["smiles"], c["residue"], linked=c["part_of_protein"]) for c in built]
        entry = {"complex_pdb": str(path), "reference_smiles": mapped_smiles.get(state), "components": checks,
                 "status": "passed" if all(c["ok"] for c in checks) else "failed"}
        if state in mapped_smiles:
            expected = Chem.MolFromSmiles(mapped_smiles[state])
            n = len(Chem.GetMolFrags(expected)) if expected is not None else 0
            if n != len(built):
                entry.update(status="incomplete", reason=f"the reaction SMILES has {n} molecules, the build placed "
                                                         f"{len(built)}; list every molecule under `states:`")
        endpoints[state] = entry
    return {"overall_ok": all(e["status"] == "passed" for e in endpoints.values()), "endpoints": endpoints}


@cli.command("pair-prepare")
@click.option(
    "--config",
    "config_path",
    required=True,
    type=click.Path(path_type=Path, exists=True),
    help="build YAML as for `pairzyme build`; its receptor is replaced by those of the pool",
)
@click.option(
    "--receptor-pool",
    "pool_path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="YAML with the receptors: `af3:` and/or `boltz2:`, each a list of {R: <file>, P: <file>}",
)
@click.option(
    "--out",
    "out_dir",
    required=True,
    type=click.Path(path_type=Path),
    help="output directory: <out>/<predictor>/recv<NN>/<state>/<strategy>/{receptor.pdb, complex_top*.pdb}",
)
@click.option(
    "--num-poses",
    type=click.IntRange(min=1),
    default=None,
    help="poses to keep per receptor and strategy (default: coupled.top_seed of the build YAML)",
)
@click.option(
    "--reactive-dock",
    default="multiseed",
    show_default=True,
    help="strategies as in `pairzyme build`, separated by commas: multiseed, tether",
)
@click.option(
    "--predictor",
    type=click.Choice(["af3", "boltz2", "both"], case_sensitive=False),
    default="both",
    show_default=True,
    help="which part of the pool to use",
)
@click.option(
    "--max-receptors",
    type=click.IntRange(min=1),
    default=None,
    help="use only the first receptors of each predictor",
)
def pair_prepare(
    config_path: Path,
    pool_path: Path,
    out_dir: Path,
    num_poses: int | None,
    reactive_dock: str,
    predictor: str,
    max_receptors: int | None,
) -> None:
    """Dock every receptor of a pool with every strategy.

    Runs `pairzyme build` for every combination and copies the complexes to the
    tree that `pairzyme pair-search` reads.
    """
    import shutil

    import yaml as _yaml

    from .common.yaml_loader import absolute_build_config

    strategies = [s.strip().lower() for s in reactive_dock.split(",") if s.strip()]
    if not strategies or set(strategies) - {"multiseed", "tether"}:
        raise click.BadParameter(f"--reactive-dock: choose from multiseed and tether, got {reactive_dock!r}")
    pool = _yaml.safe_load(pool_path.read_text()) or {}
    selected = ("af3", "boltz2") if predictor == "both" else (predictor,)
    missing = [p for p in selected if not pool.get(p)]
    if missing:
        raise click.UsageError(f"{pool_path} has no entries for {', '.join(missing)}")
    base = absolute_build_config(_yaml.safe_load(config_path.read_text()) or {}, config_path.parent)
    for key in ("receptor", "receptors", "receptors_pool"):
        base.pop(key, None)
    manifest: list[dict] = []
    total_calls = 0
    for source in selected:
        for n, entry in enumerate(pool[source][:max_receptors]):
            receptors = {state: (pool_path.parent / entry[state]).resolve() for state in ("R", "P")}
            absent = [str(p) for p in receptors.values() if not p.exists()]
            if absent:
                raise click.UsageError(f"{pool_path}, {source} entry {n}: no such file {', '.join(absent)}")
            for strategy in strategies:
                config = {**base, "receptors": {s: str(p) for s, p in receptors.items()}}
                if num_poses is not None:
                    config["coupled"] = {**(base.get("coupled") or {}), "top_seed": num_poses}
                work = out_dir / "_build" / source / f"recv{n:02d}" / strategy
                work.mkdir(parents=True, exist_ok=True)
                build_yaml = work / "build.yaml"
                build_yaml.write_text(_yaml.safe_dump(config, sort_keys=False))
                click.echo(f"pair-prepare: {source} receptor {n}, {strategy}", err=True)
                _build(build_yaml, work, reactive_dock=strategy)
                total_calls += 1
                candidates = json.loads((work / "summary.json").read_text())["candidates"]
                for state in ("R", "P"):
                    dest = out_dir / source / f"recv{n:02d}" / state / strategy
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copy(work / f"receptor_{state}.pdb", dest / "receptor.pdb")
                    for c in candidates:
                        shutil.copy(c["complex_pdb_by_state"][state], dest / f"complex_top{c['rank']:02d}.pdb")
                    manifest.append({"predictor": source, "recv_idx": n, "state": state, "strategy": strategy,
                                     "n_poses": len(candidates), "receptor": str(receptors[state])})
    manifest_path = out_dir / "prepare_manifest.json"
    manifest_path.write_text(json.dumps({
        "n_build_calls": total_calls, "strategies": strategies, "predictors": list(selected),
        "base_config": str(config_path), "receptor_pool": str(pool_path), "entries": manifest}, indent=2))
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
@click.option("--substrate-resname", required=True, help="residue name of the substrate in --ref-pdb")
@click.option("--cofactor-resname", required=True,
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
              help="write single bonds from distances, for display only")
def add_ligand_conect_cli(
    pdb_in: Path, pdb_out: Path,
    residues: tuple[str, ...], cross_bonds: tuple[str, ...],
    bond_multiplier: float, distance_bonds: bool,
) -> None:
    """Write CONECT records and formal charges of ligand residues from their SMILES.

    Bonds between residues are written only for ``--cross-bond``. A SMILES that
    does not match its residue stops the command unless --distance-bonds is set.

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
@click.option("--chain", default=None, help="chain ID when --resseq is a plain number")
@click.option("--resseq", required=True, help="residue as CHAIN:RESSEQ, including its insertion code")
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
def cofactor_state_cli(pdb_in: Path, chain: str | None, resseq: str, resname: str, smiles: str,
                       out_resname: str, map_csv: Path | None, new_atom_names: str | None,
                       any_element: bool, min_mcs_fraction: float, out_pdb: Path) -> None:
    """Turn a cofactor residue into the state given by SMILES (e.g. SAH -> SAM).

    Matched atoms keep their crystal coordinates and names; only the missing
    atoms are placed (constrained embedding, SMILES stereo enforced), where they
    have the most room among all other heavy atoms. Prints a JSON report
    (mapping, added atoms with the closest heavy atom of the protein and of
    metals, ligands and waters, clashes, stereo check). Exit status 1 if the
    stereo check of the written residue fails or an added atom clashes.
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
    raise SystemExit(0 if rep["stereo"]["ok"] and not rep["clashes"] else 1)


@cli.command("check-stereo")
@click.option("--pdb", "pdb_in", type=click.Path(exists=True, path_type=Path), required=True,
              help="PDB containing the residue")
@click.option("--resname", required=True, help="residue name to check")
@click.option("--smiles", required=True, help="reference SMILES with explicit stereo")
@click.option("--chain", default=None, help="limit to this chain")
@click.option("--resseq", default=None, help="residue as CHAIN:RESSEQ, including its insertion code")
@click.option("--map", "map_csv", type=click.Path(exists=True, path_type=Path), default=None,
              help="CSV crystal_atom,target_index; replaces the MCS mapping")
@click.option("--any-element", is_flag=True, help="let the MCS match any element")
def check_stereo_cli(pdb_in: Path, resname: str, smiles: str, chain: str | None,
                     resseq: str | None, map_csv: Path | None, any_element: bool) -> None:
    """Compare 3D stereocentres and double bonds with the SMILES.

    Exit status 1 when specified stereo differs or cannot be assigned.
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
              help="SMARTS whose first atom is the reactive ligand atom (several equivalent atoms: distance and "
                   "angle are measured for each, and the closest one that meets both limits counts)")
@click.option("--angle-atom", default=None,
              help='atom bonded to --receptor-atom for the attack angle '
                   '(angle-atom - receptor-atom ... ligand-atom, e.g. SAM:SD)')
@click.option("--angle-ligand-index", type=int, default=None,
              help="index, in the --ligand-smarts match, of the ligand atom bonded to the reactive "
                   "one; the angle is then receptor-atom ... ligand-atom - that atom (an SN2 at the "
                   "substrate, e.g. --ligand-smarts '[CX4]Cl' --angle-ligand-index 1 for OD2...C-Cl)")
@click.option("--max-distance", type=float, default=5.0, show_default=True,
              help="keep poses with reactive distance <= this (A)")
@click.option("--min-angle", type=float, default=None,
              help="keep poses with an attack angle >= this (degrees), if an angle is measured "
                   f"[default: {DEFAULT_IN_LINE_ANGLE_MIN_DEG:g}, for an in-line displacement]")
@click.option("--min-clearance", type=float, default=2.0, show_default=True,
              help="minimum clearance (A) for heavy atoms. Metal-donor pairs use validate's cutoff.")
@click.option("--max-affinity", type=float, default=0.0, show_default=True,
              help="keep poses whose gnina affinity (kcal/mol) is <= this")
@click.option("--rank", type=click.Choice(["score", "angle", "distance", "affinity"]),
              default="score", show_default=True,
              help="order among kept poses; score: affinity + 1 kcal/mol per A between the distance and 3.0 A")
@click.option("--pose", "pose_key", default=None,
              help='write a pose by "FILE:SEED:MODE", or "SEED:MODE" if unique')
@click.option("--resname", default="LIG", show_default=True, help="ligand residue name in the output")
@click.option("--chain", default="X", show_default=True, help="ligand chain ID in the output")
@click.option("--out", type=click.Path(path_type=Path), required=True, help="output dir")
def select_pose_cli(docked, receptor, receptor_atom, ligand_smarts, angle_atom, angle_ligand_index,
                    max_distance, min_angle, min_clearance, max_affinity, rank, pose_key, resname, chain, out):
    """Measure every multiseed pose and write one as a receptor complex.

    Writes ``poses.json`` (seed, mode, affinity, distance, angle, score, clearance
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
    has_angle = bool(angle_atom) or angle_ligand_index is not None
    if not has_angle and (min_angle is not None or rank == "angle"):
        raise click.UsageError("--min-angle and --rank angle need --angle-atom or --angle-ligand-index")
    if has_angle and min_angle is None:
        min_angle = DEFAULT_IN_LINE_ANGLE_MIN_DEG
    try:
        rows, by_key = scan_poses(files, receptor, receptor_atom, ligand_smarts, angle_atom,
                                  angle_ligand_index, max_distance, min_angle)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    out.mkdir(parents=True, exist_ok=True)
    (out / "poses.json").write_text(json.dumps(rows, indent=1))
    if pose_key:
        parts = pose_key.rsplit(":", 2)
        try:
            seed, mode = (int(t) for t in parts[-2:])
        except ValueError as exc:
            raise click.BadParameter("Use FILE:SEED:MODE or SEED:MODE.", param_hint="--pose") from exc
        hits = [r for r in rows if (r["seed"], r["mode"]) == (seed, mode)
                and (len(parts) == 2 or Path(r["file"]).resolve() == Path(parts[0]).resolve())]
        if len(hits) != 1:
            choices = ", ".join(f"{r['file']}:{seed}:{mode}" for r in hits)
            raise click.BadParameter(f"Use one FILE:SEED:MODE from poses.json. Matches: {choices or 'none'}.",
                                     param_hint="--pose")
        pick = hits[0]
    else:
        pick = choose(rows, max_distance, min_clearance, rank, max_affinity, min_angle)
    n_ok = sum(1 for r in rows if keep(r, max_distance, min_clearance, max_affinity, min_angle))
    limit = f", angle >= {min_angle:g} deg" if has_angle else ""
    click.echo(f"select-pose: {len(rows)} poses from {len(files)} files; {n_ok} within "
               f"{max_distance} A{limit}, non-coordination clearance > {min_clearance} A, affinity <= {max_affinity}")
    sel = {"n_poses": len(rows), "n_kept": n_ok, "rank": rank, "max_distance": max_distance, "min_angle": min_angle,
           "min_clearance": min_clearance, "max_affinity": max_affinity,
           "receptor_atom": receptor_atom,
           "angle_atom": angle_atom, "angle_ligand_index": angle_ligand_index,
           "ligand_smarts": ligand_smarts, "chosen": pick}
    if pick is None:
        (out / "selection.json").write_text(json.dumps(sel, indent=1))
        click.echo("  no pose passes the filters", err=True)
        others = [r for r in rows if keep(r, max_distance, min_clearance, max_affinity)] if has_angle else []
        if others:
            click.echo(f"  {len(others)} pass without the angle; the largest angle is "
                       f"{max(r['angle'] for r in others):.1f} deg. For an attack that is not in line, set "
                       "--min-angle to the angle of the mechanism", err=True)
        sys.exit(1)
    info = write_complex(by_key[(pick["file"], pick["seed"], pick["mode"])], receptor, out / "complex.pdb",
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
