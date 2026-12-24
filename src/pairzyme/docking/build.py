"""``pairzyme build``: from the build YAML to the complexes of all states.

A state given as a list of molecules goes to `docking.assembly`. A state given
as one SDF is built here, with one of three searches (``--reactive-dock``) or
with one plain gnina run.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path

from ..defaults import DEFAULT_COUPLED_TOP_SEED, DEFAULT_GNINA_EXHAUSTIVENESS, DEFAULT_GNINA_NUM_MODES

log = logging.getLogger(__name__)

SEARCH_BLOCK = {"gauss": "bias_grid", "multiseed": "multipass", "tether": "bridge_dock"}

_OPTIONS = {
    "seed_state", "top_seed", "num_modes", "exhaustiveness", "cpu", "seed", "ligand_resname", "ligand_chain",
    "symmetry_strategy", "pose_selector", "pool_selector", "pool_reactive_d_guard", "relax",
    "relax_inner_radius_aa", "relax_outer_radius_aa", "byproducts", "cofactor_from_pdb", *SEARCH_BLOCK.values(),
}


def choose_search(options: dict, requested: str | None) -> str | None:
    """The search to run: the requested one, or the one whose block is in the YAML."""
    if requested == "none":
        return None
    if requested:
        if not options.get(SEARCH_BLOCK[requested]):
            raise ValueError(f"--reactive-dock {requested} needs `coupled.{SEARCH_BLOCK[requested]}:` in the YAML, "
                             "which names the reacting atoms")
        return requested
    given = [m for m, key in SEARCH_BLOCK.items() if options.get(key) and options[key].get("enabled", True)]
    if len(given) > 1:
        raise ValueError(f"the YAML has the blocks of several searches; choose one with --reactive-dock "
                         f"{'|'.join(given)}")
    return given[0] if given else None


def pocket_box(coupled: dict) -> tuple[tuple, tuple]:
    if coupled.get("pocket_json") is not None:
        pocket = json.loads(Path(coupled["pocket_json"]).read_text())
        center, size = pocket["pocket_center"], pocket.get("pocket_size", [22.0, 22.0, 22.0])
    else:
        center, size = coupled.get("pocket_center"), coupled.get("pocket_size")
        if center is None or size is None:
            raise ValueError("the YAML needs pocket_json, or both pocket_center and pocket_size")
    return tuple(float(v) for v in center), tuple(float(v) for v in size)


def _mapped_molecules(maps: list[dict], state_sdf: dict[str, Path]) -> dict[str, object]:
    """The mapped SMILES of the molecule of every state, with hydrogens."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from .coupled import _read_sdf_explicit_h, molecule_in_smiles

    out: dict[str, object] = {}
    for entry in maps:
        mapped = json.loads(Path(entry["path"]).read_text()).get("mapped_smiles") or {}
        for state in entry["sides"] or state_sdf:
            if state in out or state not in state_sdf:
                continue
            if not mapped.get(state):
                raise ValueError(f"{entry['path']} has no mapped_smiles for state {state!r}")
            mol = molecule_in_smiles(mapped[state], _read_sdf_explicit_h(state_sdf[state]), state_sdf[state].name)
            others = mapped[state].count(".")
            if others:
                log.warning("state %s: %d other molecule(s) of the reaction are not placed by this build; "
                            "they must be in the receptor", state, others)
            mol = Chem.AddHs(mol)
            AllChem.EmbedMolecule(mol, randomSeed=42)
            out[state] = mol
    missing = [s for s in state_sdf if s not in out]
    if missing:
        raise ValueError(f"`maps:` has no entry for state(s) {missing}")
    return out


def _receptor_sets(coupled: dict, states: list[str]) -> list[dict[str, Path]]:
    """One receptor per state, for every receptor of a pool."""
    if coupled.get("receptors"):
        missing = [s for s in states if s not in coupled["receptors"]]
        if missing:
            raise ValueError(f"`receptors:` has no entry for state(s) {missing}")
        return [{s: Path(coupled["receptors"][s]) for s in states}]
    pool = [coupled["receptor"]] if coupled.get("receptor") else coupled.get("receptors_pool")
    if not pool:
        raise ValueError("the YAML needs `receptor:`, `receptors:` (one per state) or `receptors_pool:`")
    return [{s: Path(p) for s in states} for p in pool]


def build_from_config(config_path: Path, out_dir: Path, *, search: str | None = None,
                      gauss_strength: float | None = None, relax: bool | None = None) -> dict:
    """Run the build and return the manifest that the command prints."""
    from ..common.yaml_loader import load_config

    loaded = load_config(config_path)
    coupled = loaded.get("coupled")
    if not coupled:
        raise ValueError(f"{config_path} has no build section: receptor, pocket_json, states, maps and coupled")
    states = coupled.get("states") or {}
    if not states:
        raise ValueError("the YAML needs `states:`, the molecule(s) of every state")
    if not coupled.get("maps"):
        raise ValueError("the YAML needs `maps:`, the atom map written by `pairzyme map`")
    if any(isinstance(v, list) for v in states.values()):
        if search or gauss_strength is not None or relax:
            raise ValueError("--reactive-dock, --gauss-strength and --relax are for states given as one SDF; "
                             "set the search of states with several molecules under `coupled.assembly:`")
        return build_assembly(loaded, out_dir)
    return build_single(loaded, out_dir, search=search, gauss_strength=gauss_strength, relax=relax)


def build_single(loaded: dict, out_dir: Path, *, search: str | None, gauss_strength: float | None,
                 relax: bool | None) -> dict:
    """States with one reacting molecule each."""
    from .coupled import CoupledRunSpec

    coupled = loaded["coupled"]
    options = dict(coupled.get("options") or {})
    if set(options) - _OPTIONS:
        raise ValueError(f"unknown coupled keys: {sorted(set(options) - _OPTIONS)}; known are {sorted(_OPTIONS)}")
    search = choose_search(options, search)
    if gauss_strength is not None and search != "gauss":
        raise ValueError("--gauss-strength is for --reactive-dock gauss")
    states = list(coupled["states"])
    seed_state = options.get("seed_state") or states[0]
    if seed_state not in states:
        raise ValueError(f"coupled.seed_state {seed_state!r} is not one of the states {states}")
    center, size = pocket_box(coupled)
    receptor_sets = _receptor_sets(coupled, states)
    state_sdf = {s: Path(p) for s, p in coupled["states"].items()}

    bias_grid = multipass = None
    if search == "gauss":
        from .grid_bias import BiasGridSpec

        block = {**options["bias_grid"], "enabled": True}
        if gauss_strength is not None:
            block["well_depth"] = gauss_strength
        bias_grid = BiasGridSpec.from_yaml(block)
    elif search == "multiseed":
        from .multipass_seed import resolve_multipass_yaml

        multipass = resolve_multipass_yaml({**options["multipass"], "enabled": True})

    spec = CoupledRunSpec(
        case=loaded["case"], states=states, seed_state=seed_state,
        state_sdf=state_sdf,
        state_aam_smiles_mol=_mapped_molecules(coupled["maps"], state_sdf),
        receptor_pdb=Path(),
        pocket_center=center, pocket_size=size, out_dir=out_dir,
        top_seed=int(options.get("top_seed", DEFAULT_COUPLED_TOP_SEED)),
        num_modes=int(options.get("num_modes", DEFAULT_GNINA_NUM_MODES)),
        exhaustiveness=int(options.get("exhaustiveness", DEFAULT_GNINA_EXHAUSTIVENESS)),
        cpu=int(options.get("cpu", 4)),
        seed=int(options.get("seed", 42)),
        ligand_resname=str(options.get("ligand_resname", "UNL")),
        ligand_chain=str(options.get("ligand_chain") or "X"),
        symmetry_strategy=options.get("symmetry_strategy", "auto"),
        relax=bool(options.get("relax", False)) if relax is None else relax,
        relax_inner_radius_aa=float(options.get("relax_inner_radius_aa", 8.0)),
        relax_outer_radius_aa=float(options.get("relax_outer_radius_aa", 12.0)),
        map_json_path=Path(coupled["maps"][0]["path"]),
        pose_selector=str(options.get("pose_selector", "default")),
        bias_grid=bias_grid, multipass=multipass,
    )

    if coupled.get("receptors"):
        from .assembly import require_same_frame

        for state in states:
            require_same_frame(receptor_sets[0][seed_state], receptor_sets[0][state])
    results, failed = [], []
    for i, receptors in enumerate(receptor_sets):
        one = replace(spec, receptor_pdb_by_state=receptors,
                      out_dir=out_dir if len(receptor_sets) == 1 else out_dir / f"pool_sample_{i}")
        one.out_dir.mkdir(parents=True, exist_ok=True)
        one = replace(one, byproduct_sdfs_by_state=_added_molecules(options, receptors, one.out_dir))
        try:
            result = run_search(one, search, options)
        except (ValueError, RuntimeError) as exc:
            if len(receptor_sets) == 1:
                raise
            log.warning("receptor %d (%s): %s", i, next(iter(receptors.values())).name, exc)
            failed.append(f"{next(iter(receptors.values()))}: {exc}")
            continue
        if result.final_candidate is not None:
            results.append((i, result))
    if len(receptor_sets) > 1:
        if not results:
            raise ValueError("no receptor of the pool gave a candidate: " + "; ".join(failed))
        i, result = _best_of_pool(results, spec, options)
        log.info("receptors_pool: %d receptors, the best is %s", len(receptor_sets), receptor_sets[i][seed_state])
        for path in result.summary_json.parent.iterdir():
            if path.is_file():
                shutil.copy(path, out_dir / path.name)
    final = result.final_candidate
    components = final and _components(final, result.ligand_chain, spec, search, options)
    if final:
        (out_dir / "components.json").write_text(json.dumps(components, indent=2) + "\n")
    return {
        "case": result.case,
        "mode": "single",
        "search": search or "none",
        "states": result.states,
        "ligand_chain": result.ligand_chain,
        "n_candidates": len(result.candidates),
        "summary_json": str(result.summary_json),
        "failed": result.failed,
        "final_candidate": final and {
            "affinity_by_state": final.affinity_by_state,
            "mcs_rmsd_pocket": final.mcs_rmsd_pocket,
            "clash_count": final.clash_count,
            "status": final.status,
            "complex_pdb_by_state": {s: str(p) for s, p in final.complex_pdb_by_state.items()},
            "components_by_state": components,
        },
    }


def _components(final, chain: str, spec, search: str | None, options: dict) -> dict[str, list[dict]]:
    """The docked molecules of every state, in the format of `docking.assembly`."""
    from .coupled import component_record, _read_sdf_explicit_h

    out = {}
    for state, path in final.complex_pdb_by_state.items():
        sdf = spec.state_sdf[state]
        out[state] = [component_record(_read_sdf_explicit_h(sdf), spec.state_aam_smiles_mol[state], path, chain, sdf.name)]
        if search == "tether":
            block = options["bridge_dock"].get(state) or options["bridge_dock"]
            sdf = Path(block["cofactor_sdf"])
            cofactor_chain = final.cofactor_chain_by_state[state]
            out[state].append(component_record(_read_sdf_explicit_h(sdf), spec.state_aam_smiles_mol[state], path,
                                               cofactor_chain, sdf.name))
    return out


def _added_molecules(options: dict, receptors: dict[str, Path], out_dir: Path) -> dict[str, list[Path]]:
    """SDF files of the molecules to add to the receptor of each state."""
    out = {s: [Path(p) for p in (options.get("byproducts") or {}).get(s) or []] for s in receptors}
    unknown = set(options.get("byproducts") or {}) - set(receptors)
    if unknown:
        raise ValueError(f"coupled.byproducts names unknown state(s) {sorted(unknown)}")
    if options.get("cofactor_from_pdb"):
        from .cofactor_inject import resolve_cofactor_yaml

        extracted = resolve_cofactor_yaml(options["cofactor_from_pdb"], receptors, out_dir / "cofactors")
        for state, paths in extracted.items():
            out[state] += paths
    return out


def run_search(spec, search: str | None, options: dict):
    from .coupled import run_coupled

    return run_tether(spec, options) if search == "tether" else run_coupled(spec)


def run_tether(spec, options: dict):
    """Dock every state with the temporary bond and write its complexes like `run_coupled` does."""
    from .bridge_smiles import resolve_bridge_dock_yaml, run_bridge_dock
    from .coupled import (
        CoupledCandidate,
        CoupledResult,
        aam_map_to_atom_pairs,
        count_clashes,
        mcs_rmsd_intrinsic,
        mcs_rmsd_pocket_frame,
        openbabel_module,
        prepare_receptors,
        _read_sdf_explicit_h,
        _sdf_row_coordinates,
        set_aside_previous_results,
        status_from_rmsd_and_clash,
        uff_relax_complex,
    )
    from .merge import free_chain, merge_receptor_and_top_pose

    if spec.relax:
        openbabel_module()
    set_aside_previous_results(spec.out_dir, ("final_candidate_*_complex.pdb", "complex_*_top*.pdb", "summary.json"))
    receptors, _ = prepare_receptors(spec.states, spec.receptor_pdb_by_state, spec.byproduct_sdfs_by_state, spec.out_dir)
    texts = [p.read_text() for p in receptors.values()]
    chain = free_chain(texts, prefer=spec.ligand_chain)
    specs = resolve_bridge_dock_yaml(
        options["bridge_dock"], out_dir=spec.out_dir, receptor_pdb_by_state=receptors, state_sdf=spec.state_sdf,
        pocket_center=spec.pocket_center, pocket_size=spec.pocket_size, seed_state=spec.seed_state,
        default_num_modes=spec.num_modes, default_exhaustiveness=spec.exhaustiveness, default_cpu=spec.cpu,
        default_seed=spec.seed)
    missing = [s for s in spec.states if s not in specs]
    if missing:
        raise ValueError(f"coupled.bridge_dock has no block for state(s) {missing}")
    cofactor_chain = {s: free_chain(texts, prefer=specs[s].cofactor_chain, avoid=chain) for s in spec.states}
    docked = {s: run_bridge_dock(replace(specs[s], substrate_chain=chain, substrate_resname=spec.ligand_resname,
                                         cofactor_chain=cofactor_chain[s])) for s in spec.states}
    seed = spec.seed_state
    molecules = {s: _read_sdf_explicit_h(spec.state_sdf[s]) for s in spec.states}
    candidates = []
    for n in range(min(len(d.candidates) for d in docked.values())):
        paths, positions, relaxed = {}, {}, {}
        for state in spec.states:
            pose = docked[state].candidates[n]
            path = spec.out_dir / f"complex_{state}_top{n + 1}.pdb"
            merge_receptor_and_top_pose(receptors[state], pose.cof_pdb, path, specs[state].cofactor_resname,
                                        cofactor_chain[state])
            merge_receptor_and_top_pose(path, pose.sub_pdb, path, spec.ligand_resname, chain)
            if spec.relax:
                out = path.with_name(path.stem + "_relaxed.pdb")
                relaxed[state] = uff_relax_complex(path, out, ligand_chain=chain,
                                                   inner_radius_aa=spec.relax_inner_radius_aa,
                                                   outer_radius_aa=spec.relax_outer_radius_aa)
                path = out
            paths[state] = path
            positions[state] = _sdf_row_coordinates(molecules[state], pose.sub_pdb, path, chain)
        pocket, intrinsic = {seed: 0.0}, {seed: 0.0}
        for state in spec.states:
            if state != seed:
                pairs = aam_map_to_atom_pairs(
                    spec.state_aam_smiles_mol[seed], spec.state_aam_smiles_mol[state],
                    molecules[seed], molecules[state], symmetry_strategy=spec.symmetry_strategy)
                a, b = [positions[seed][i] for i, _ in pairs], [positions[state][j] for _, j in pairs]
                pocket[state], intrinsic[state] = mcs_rmsd_pocket_frame(a, b), mcs_rmsd_intrinsic(a, b)
        clashes = {s: count_clashes(p, ligand_chain_id=chain) for s, p in paths.items()}
        worst = max(spec.states, key=lambda s: (clashes[s], pocket[s]))
        candidates.append(CoupledCandidate(
            seed_state=seed,
            affinity_by_state={s: docked[s].candidates[n].affinity for s in spec.states},
            mcs_rmsd_pocket=pocket, mcs_rmsd_intrinsic=intrinsic, clash_count=clashes,
            status=status_from_rmsd_and_clash(pocket[worst], clashes[worst]),
            complex_pdb_by_state=paths, relaxed_by_state=relaxed,
            reactive_distance_by_state={s: docked[s].candidates[n].nac_distance for s in spec.states},
            cofactor_chain_by_state=cofactor_chain))
    candidates.sort(key=lambda c: max(c.clash_count.values()))      # stable: keeps rank_by otherwise
    return CoupledResult.write(spec, candidates, chain, order="tether")


def _best_of_pool(results: list, spec, options: dict):
    """The receptor whose best candidate has the fewest clashes, the smallest RMSD and the best affinity.

    With ``pool_selector: reactive_distance`` the distances of the reacting atoms
    decide first, if they differ by more than ``pool_reactive_d_guard`` between the receptors.
    """
    import math

    from .reactive_distance import reactive_distance_score

    def quality(item):
        final = item[1].final_candidate
        return (max(final.clash_count.values()), max(final.mcs_rmsd_pocket.values()),
                sum(final.affinity_by_state.values()))
    selector = options.get("pool_selector", "default")
    if selector == "default":
        return min(results, key=quality)
    if selector != "reactive_distance":
        raise ValueError(f"coupled.pool_selector is default or reactive_distance, not {selector!r}")
    distance = {}
    for i, result in results:
        d = reactive_distance_score(result.summary_json.parent, spec.map_json_path, spec.states,
                                    ligand_chain=result.ligand_chain)
        distance[i] = float("inf") if math.isnan(d) else d
    finite = [d for d in distance.values() if math.isfinite(d)]
    if finite and max(finite) - min(finite) > float(options.get("pool_reactive_d_guard", 1.5)):
        return min(results, key=lambda item: (distance[item[0]], quality(item)))
    return min(results, key=lambda item: (quality(item), distance[item[0]]))


def build_assembly(loaded: dict, out_dir: Path) -> dict:
    """States with several molecules (`docking.assembly`)."""
    from .assembly import AssemblySpec, parse_entry, run_assembly

    coupled = loaded["coupled"]
    options = dict(coupled.get("options") or {})
    known_options = {"assembly", "seed_state", "num_modes", "exhaustiveness", "cpu", "seed"}
    if set(options) - known_options:
        raise ValueError(f"states with several molecules do not use {sorted(set(options) - known_options)}; "
                         "set the search under `coupled.assembly:` and list every molecule under `states:`")
    if coupled.get("receptors_pool"):
        raise ValueError("states with several molecules do not use receptors_pool; give `receptor:` or `receptors:`")
    if len(coupled["maps"]) != 1:
        raise ValueError("states with several molecules need exactly one `maps:` entry")
    states = {s: [parse_entry(v) for v in (value if isinstance(value, list) else [value])]
              for s, value in coupled["states"].items()}
    map_path = coupled["maps"][0]["path"]
    mapped = json.loads(Path(map_path).read_text()).get("mapped_smiles") or {}
    missing = [s for s in states if not mapped.get(s)]
    if missing:
        raise ValueError(f"{map_path} has no mapped_smiles for state(s) {missing}")
    search = dict(options.pop("assembly", None) or {})
    known = {"n_seeds": int, "keep": int, "nac_threshold_aa": float, "nac_target_aa": float,
             "nac_score_weight": float, "n_conformers": int}
    contacts = tuple((int(i), int(j)) for i, j in search.pop("contacts", None) or [])
    angles = tuple((int(i), int(j), int(m), float(deg)) for i, j, m, deg in search.pop("angles", None) or [])
    if set(search) - set(known):
        raise ValueError(f"unknown coupled.assembly keys: {sorted(set(search) - set(known))}")
    settings = {k: known[k](v) for k, v in search.items()}
    settings.update({k: int(options[k]) for k in ("num_modes", "exhaustiveness", "cpu", "seed") if k in options})
    center, size = pocket_box(coupled)
    summary = run_assembly(AssemblySpec(
        states=states, mapped_smiles=mapped, receptors=_receptor_sets(coupled, list(states))[0], out_dir=out_dir,
        pocket_center=center, pocket_size=size, contacts=contacts, angles=angles, case=loaded["case"],
        seed_state=options.get("seed_state") or ("R" if "R" in states else next(iter(states))), **settings))
    final = summary["final_candidate"]
    return {
        "case": summary["case"], "mode": "assembly", "states": summary["states"],
        "n_candidates": len(summary["candidates"]),
        "n_valid": sum(c["valid"] for c in summary["candidates"]),
        "summary_json": str(out_dir / "summary.json"),
        "final_candidate": final and {k: final[k] for k in (
            "complex_pdb_by_state", "components_by_state", "seed_geometry", "other_geometry", "relaxation")},
    }
