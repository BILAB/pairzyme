"""Several gnina runs with a filter on the reacting atoms (``--reactive-dock multiseed``).

gnina's best pose is not always one that can react. The seed state is therefore
docked with several random seeds, and only poses are kept in which the reacting
atom of the substrate is near the reacting atom of the receptor (a cofactor or a
protein residue), optionally also in line with the leaving group. The kept poses
are ranked by ``affinity + nac_score_weight * (distance - nac_target_aa)``. This
is a heuristic, not a validated scoring function.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .reactive_distance import receptor_atom

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MultipassSpec:
    """The YAML block ``coupled.multipass``."""

    cofactor_resname: str            # residue of the reacting atom in the receptor
    cofactor_atom_name: str          # the reacting atom, e.g. CE of SAM
    enabled: bool = True
    n_seeds: int = 30                # gnina runs
    nac_threshold_aa: float = 5.0    # largest distance (A) of the reacting atoms
    return_top_k: int = 3            # poses that are kept
    nac_score_weight: float = 1.0    # kcal/mol per A
    nac_target_aa: float = 3.0       # distance (A) without a penalty
    # Which residue, if several have this name, e.g. "A:124" for an Asp of the protein.
    cofactor_residue: Optional[str] = None     # CHAIN:RESSEQ, or a residue number
    # Reacting atom of the substrate: the first atom of this SMARTS (the closest match counts),
    # instead of the one whose bond forms in map.json. For proton or hydride transfer and
    # isomerization, where no bond to another molecule forms between heavy atoms.
    acceptor_smarts: Optional[str] = None
    base_seed: int = 1               # gnina --seed = base_seed .. base_seed+N-1
    # Atom of the same residue that leaves, e.g. SD of SAM. The angle leaving - reacting -
    # substrate atom is then recorded, and filtered with nac_angle_min_deg.
    cofactor_leaving_atom_name: Optional[str] = None
    nac_angle_min_deg: Optional[float] = None
    # The same with the leaving atom on the substrate: its index in acceptor_smarts.
    acceptor_leaving_index: Optional[int] = None

    def __post_init__(self) -> None:
        if self.cofactor_leaving_atom_name and self.acceptor_leaving_index is not None:
            raise ValueError(
                "multipass: give cofactor_leaving_atom_name or acceptor_leaving_index, not both"
            )
        if self.acceptor_leaving_index is not None and not self.acceptor_smarts:
            raise ValueError("multipass: acceptor_leaving_index requires acceptor_smarts")
        if (self.nac_angle_min_deg is not None and not self.cofactor_leaving_atom_name
                and self.acceptor_leaving_index is None):
            raise ValueError(
                "multipass: nac_angle_min_deg requires cofactor_leaving_atom_name "
                "or acceptor_leaving_index"
            )


@dataclass
class PoseRecord:
    """Per-pose record used for filtering and histogram output."""

    seed: int
    mode: int                 # gnina output rank (1-based) within that seed
    affinity: float           # kcal/mol
    nac_distance_aa: float    # cofactor reactive atom -> substrate acceptor atom (Å)
    combined_score: float     # affinity + nac_score_weight * |nac - nac_target|
    pdbqt_block: str          # the MODEL...ENDMDL block (for re-emission)
    # angle at the reacting atom, if a leaving atom is named
    nac_angle_deg: Optional[float] = None


# ---------------------------------------------------------------------------
# The reacting atom of the substrate from map.json
# ---------------------------------------------------------------------------


def reacting_map_numbers(mapped_smiles: dict[str, str], side: str, mine: set[int]) -> list[int]:
    """Atoms of the docked molecule (map numbers ``mine``) that form a bond when state ``side`` reacts.

    Bonds to another molecule are preferred; bonds inside the molecule count
    only if there is no such bond.
    """
    from ..aam.bond_changes import extract_bond_changes

    # seen from P, the bonds that break from R to P are the ones to form
    kind = "forming" if side == "R" else "breaking"
    outside, inside = [], []
    for bond in extract_bond_changes(f"{mapped_smiles['R']}>>{mapped_smiles['P']}"):
        here = [m for m in (bond.map_i, bond.map_j) if m in mine]
        if bond.kind == kind and here:
            (inside if len(here) == 2 else outside).append(here[0])
    return list(dict.fromkeys(outside or inside))


# ---------------------------------------------------------------------------
# Cofactor reactive-atom xyz from receptor PDB
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Per-pose acceptor atom xyz from a gnina PDBQT MODEL block
# ---------------------------------------------------------------------------


_ATOM_LINE = re.compile(r"^(ATOM|HETATM)")


def _pdbqt_heavy_xyz(pdbqt_block: str) -> list[tuple[float, float, float]]:
    """Heavy-atom xyz, in file order, from a gnina output PDBQT MODEL block.

    Element column at PDBQT pos 76:78 is used; 'H' entries are skipped.
    """
    out: list[tuple[float, float, float]] = []
    for ln in pdbqt_block.splitlines():
        if not _ATOM_LINE.match(ln):
            continue
        el = ln[76:78].strip().upper() if len(ln) >= 78 else ""
        if not el:
            el = ln[12:16].strip()[0:1].upper()
        if el == "H":
            continue
        try:
            x = float(ln[30:38])
            y = float(ln[38:46])
            z = float(ln[46:54])
        except ValueError:
            continue
        out.append((x, y, z))
    return out


def _distance(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def _angle_deg(
    a: tuple[float, float, float],
    vertex: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    """Angle a–vertex–b in degrees (0–180)."""
    u = [a[i] - vertex[i] for i in range(3)]
    v = [b[i] - vertex[i] for i in range(3)]
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))
    if nu == 0.0 or nv == 0.0:
        return float("nan")
    c = sum(u[i] * v[i] for i in range(3)) / (nu * nv)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------------------
# Main driver — run gnina N times, filter by NAC, emit synthetic PDBQT
# ---------------------------------------------------------------------------


def _acceptor_rows_from_map(map_json_path, source, input_graph, ligand_mol, side) -> list[int]:
    """Rows in the ligand of the atoms that react, from the atom map."""
    from rdkit import Chem

    from ..aam.mapping import atom_map_to_idx, bridge_smiles_to_sdf
    from .coupled import molecule_in_smiles

    data = json.loads(Path(map_json_path).read_text())
    mapped = data.get("mapped_smiles") or dict(zip("RP", data["mapped_rxn"].split(">>", 1)))
    reactive_mol = molecule_in_smiles(mapped[side], source, f"the ligand of state {side}")
    index = atom_map_to_idx(reactive_mol)
    idxs = [index[m] for m in reacting_map_numbers(mapped, side, set(index))]
    if ligand_mol is None and idxs:
        # Without the SDF, equivalent atoms cannot be told apart.
        matches = input_graph.GetSubstructMatches(Chem.RemoveHs(reactive_mol), uniquify=False, useChirality=True)
        if len({tuple(match[i] for i in idxs) for match in matches}) != 1:
            raise ValueError("multipass: the reacting atom is ambiguous without the SDF of the ligand")
    row = bridge_smiles_to_sdf(reactive_mol, source)
    return [row[i] for i in idxs]


def run_multipass_seed_dock(
    receptor_pdbqt: Path,
    receptor_pdb: Path,
    ligand_pdbqt: Path,
    out_pdbqt: Path,
    *,
    spec: MultipassSpec,
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float],
    map_json_path: Path,
    num_modes: int,
    exhaustiveness: int,
    cpu: int,
    run_gnina_fn=None,
    out_dir: Optional[Path] = None,
    ligand_mol=None,
    side: str = "R",
) -> dict:
    """Dock, filter and rank; the kept poses are written to ``out_pdbqt`` like one gnina output.

    ``out_dir`` (default: the directory of ``out_pdbqt``) receives the output of
    every run and ``multipass_histogram.json`` with all distances and angles.
    Raises ``RuntimeError`` if no pose passes the filters.
    """
    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .coupled import _pdbqt_smiles_map, _pdbqt_coordinates_by_source
    from rdkit import Chem

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    scratch = out_dir if out_dir is not None else out_pdbqt.parent
    scratch.mkdir(parents=True, exist_ok=True)

    # 1) the reacting atom(s) of the substrate
    input_block = ligand_pdbqt.read_text()
    input_graph, _ = _pdbqt_smiles_map(input_block)
    source = ligand_mol if ligand_mol is not None else input_graph
    if spec.acceptor_smarts:
        patt = Chem.MolFromSmarts(spec.acceptor_smarts)
        if patt is None:
            raise ValueError(f"multipass: invalid acceptor_smarts {spec.acceptor_smarts!r}")
        # every distinct first atom is an acceptor (e.g. the two equivalent
        # C of 1,2-dichloroethane); the closest one gives the distance.
        hits = source.GetSubstructMatches(patt, uniquify=False)
        firsts = sorted({m[0] for m in hits})
        acceptor_rows = firsts
        if spec.acceptor_leaving_index is not None:
            k = spec.acceptor_leaving_index
            if not 0 < k < patt.GetNumAtoms():
                raise ValueError(f"multipass: acceptor_leaving_index {k} outside the "
                                 f"{patt.GetNumAtoms()} atoms of acceptor_smarts")
            leaving_rows = {i: sorted({m[k] for m in hits if m[0] == i}) for i in firsts}
    else:
        acceptor_rows = _acceptor_rows_from_map(map_json_path, source, input_graph, ligand_mol, side)
    if not acceptor_rows:
        raise RuntimeError(
            f"multipass: acceptor_smarts {spec.acceptor_smarts!r} does not match the substrate" if spec.acceptor_smarts
            else f"multipass: no bond of the substrate forms in {map_json_path.name}; name its reacting atom "
                 "with `acceptor_smarts:`"
        )

    _pdbqt_coordinates_by_source(source, input_block, input_block)

    # 2) the reacting atom of the receptor
    residue, cof_xyz = receptor_atom(receptor_pdb, spec.cofactor_resname, spec.cofactor_atom_name,
                                     spec.cofactor_residue, "multipass: reactive atom")
    leaving_xyz = None
    if spec.cofactor_leaving_atom_name:
        # inside the same residue, so that the angle belongs to the atom that gives the distance
        leaving_xyz = receptor_atom(
            receptor_pdb, spec.cofactor_resname, spec.cofactor_leaving_atom_name,
            f"{residue[4].strip()}:{residue[5:].replace(' ', '')}", "multipass: leaving atom")[1]

    log.info(
        "multipass: reacting atoms %s of the ligand, cofactor %s/%s xyz=(%.3f, %.3f, %.3f)",
        acceptor_rows,
        spec.cofactor_resname, spec.cofactor_atom_name,
        cof_xyz[0], cof_xyz[1], cof_xyz[2],
    )

    # 3) all poses of all runs
    records: list[PoseRecord] = []
    n_total = 0
    n_skipped_oob = 0
    for k in range(spec.n_seeds):
        s = spec.base_seed + k
        per_seed_pdbqt = scratch / f"multipass_seed{s}.pdbqt"
        if per_seed_pdbqt.exists():
            from uuid import uuid4
            previous = scratch / "previous_results" / uuid4().hex
            previous.mkdir(parents=True)
            per_seed_pdbqt.rename(previous / per_seed_pdbqt.name)
        try:
            run_gnina_fn(
                receptor_pdbqt,
                ligand_pdbqt,
                per_seed_pdbqt,
                center=pocket_center,
                size=pocket_size,
                num_modes=num_modes,
                exhaustiveness=exhaustiveness,
                cpu=cpu,
                seed=s,
            )
        except Exception as exc:
            log.warning("multipass: seed=%d gnina failed: %s", s, exc)
            continue
        try:
            poses = parse_gnina_pdbqt(per_seed_pdbqt)
        except Exception as exc:
            log.warning("multipass: seed=%d parse failed: %s", s, exc)
            continue
        for p in poses:
            n_total += 1        # the poses skipped below count in the pass rate
            try:
                pose_xyz = _pdbqt_coordinates_by_source(source, input_block, p.pdbqt_block)
            except ValueError as exc:
                n_skipped_oob += 1
                log.warning("multipass: seed=%d mode=%d identity failed: %s", s, p.rank, exc)
                continue
            per_acceptor = [
                _distance(pose_xyz[idx], cof_xyz)
                for idx in acceptor_rows
            ]
            if not per_acceptor:
                n_skipped_oob += 1
                continue
            def angle_of(row):
                if leaving_xyz is not None:
                    return _angle_deg(leaving_xyz, cof_xyz, pose_xyz[row])
                if spec.acceptor_leaving_index is not None:
                    # vertex on the substrate; the most in-line leaving atom when several
                    return max(_angle_deg(cof_xyz, pose_xyz[row], pose_xyz[j]) for j in leaving_rows[row])
                return None
            # distance and angle belong to one acceptor: the closest that meets both conditions,
            # or the closest one if none does
            options = [(x, angle_of(row)) for x, row in zip(per_acceptor, acceptor_rows)]
            good = [o for o in options if o[0] <= spec.nac_threshold_aa and (
                spec.nac_angle_min_deg is None or (o[1] is not None and o[1] >= spec.nac_angle_min_deg))]
            d, angle = min(good or options, key=lambda o: o[0])
            combined = (
                p.affinity
                + spec.nac_score_weight * abs(d - spec.nac_target_aa)
            )
            records.append(
                PoseRecord(
                    seed=s,
                    mode=p.rank,
                    affinity=p.affinity,
                    nac_distance_aa=d,
                    combined_score=combined,
                    pdbqt_block=p.pdbqt_block,
                    nac_angle_deg=angle,
                )
            )

    if not records:
        raise RuntimeError(
            f"multipass: no poses harvested from {spec.n_seeds} seeds "
            f"(out-of-bounds skipped={n_skipped_oob}); check exhaustiveness "
            f"and gnina binary availability"
        )

    # 4) NAC histogram (every pose with the atoms of the ligand, pre-filter).
    nac_vals = [r.nac_distance_aa for r in records]
    histogram = _bin_distances(nac_vals, bins=(0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0, math.inf))
    angle_vals = [
        r.nac_angle_deg for r in records
        if r.nac_angle_deg is not None and not math.isnan(r.nac_angle_deg)
    ]

    def _fmt_angle(r: PoseRecord) -> str:
        return "n/a" if r.nac_angle_deg is None else f"{r.nac_angle_deg:.1f}°"

    def _angle_or_neg(r: PoseRecord) -> float:
        a = r.nac_angle_deg
        return -1.0 if a is None or math.isnan(a) else a

    # 5) Filter by threshold.
    kept = [r for r in records if r.nac_distance_aa <= spec.nac_threshold_aa]
    if not kept:
        # Hard fail with diagnostic — surface the best NAC we found.
        best = min(records, key=lambda r: r.nac_distance_aa)
        raise RuntimeError(
            f"multipass: 0 of {n_total} poses passed NAC threshold "
            f"{spec.nac_threshold_aa:.2f} Å (best NAC found: "
            f"{best.nac_distance_aa:.2f} Å, angle {_fmt_angle(best)}, "
            f"affinity {best.affinity:.2f}); "
            f"increase n_seeds, exhaustiveness, or relax threshold"
        )
    n_passed_distance = len(kept)
    if spec.nac_angle_min_deg is not None:
        kept_angle = [r for r in kept if _angle_or_neg(r) >= spec.nac_angle_min_deg]
        angle_label = (
            f"{spec.cofactor_leaving_atom_name}-{spec.cofactor_atom_name}···acceptor"
            if spec.cofactor_leaving_atom_name
            else f"{spec.cofactor_atom_name}···acceptor-ligand[{spec.acceptor_leaving_index}]"
        )
        if not kept_angle:
            best_angle = max(kept, key=_angle_or_neg)
            best_dist = min(kept, key=lambda r: r.nac_distance_aa)
            raise RuntimeError(
                f"multipass: 0 of {n_passed_distance} poses within NAC "
                f"threshold {spec.nac_threshold_aa:.2f} Å passed NAC angle "
                f">= {spec.nac_angle_min_deg:.1f}° "
                f"({angle_label}; best angle found: {_fmt_angle(best_angle)} at "
                f"{best_angle.nac_distance_aa:.2f} Å, affinity "
                f"{best_angle.affinity:.2f}; best NAC found: "
                f"{best_dist.nac_distance_aa:.2f} Å at {_fmt_angle(best_dist)}); "
                f"increase n_seeds, exhaustiveness, or relax the angle threshold"
            )
        kept = kept_angle

    # 6) Rerank by combined score and keep top_k.
    kept.sort(key=lambda r: r.combined_score)
    top = kept[: max(1, spec.return_top_k)]

    # 7) Write synthetic PDBQT containing the top-k MODEL blocks, ranked 1..K.
    out_pdbqt.parent.mkdir(parents=True, exist_ok=True)
    with out_pdbqt.open("w") as fh:
        for new_rank, rec in enumerate(top, start=1):
            block = _rewrite_model_header(rec.pdbqt_block, new_rank)
            fh.write(block)
            if not block.endswith("\n"):
                fh.write("\n")

    # 8) Histogram + summary json for the user (next to out_pdbqt).
    angle_hist = (
        _bin_distances(angle_vals, bins=(0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 165.0, math.inf))
        if angle_vals else None
    )
    summary = {
        "spec": {
            "n_seeds": spec.n_seeds,
            "nac_threshold_aa": spec.nac_threshold_aa,
            "return_top_k": spec.return_top_k,
            "cofactor_resname": spec.cofactor_resname,
            "cofactor_atom_name": spec.cofactor_atom_name,
            "nac_score_weight": spec.nac_score_weight,
            "nac_target_aa": spec.nac_target_aa,
            "base_seed": spec.base_seed,
            "cofactor_leaving_atom_name": spec.cofactor_leaving_atom_name,
            "nac_angle_min_deg": spec.nac_angle_min_deg,
            "acceptor_leaving_index": spec.acceptor_leaving_index,
        },
        "acceptor_source_rows": acceptor_rows,
        "cofactor_xyz": list(cof_xyz),
        "n_total_poses": n_total,
        "n_skipped_oob": n_skipped_oob,
        "n_passed_distance": n_passed_distance,
        "n_passed": len(kept),
        "pass_rate": len(kept) / max(1, n_total),
        "nac_min": min(nac_vals),
        "nac_max": max(nac_vals),
        "nac_mean": sum(nac_vals) / len(nac_vals),
        "histogram_bins_aa": list(histogram["bin_edges"]),
        "histogram_counts": list(histogram["counts"]),
        "nac_angle_min": min(angle_vals) if angle_vals else None,
        "nac_angle_max": max(angle_vals) if angle_vals else None,
        "nac_angle_mean": sum(angle_vals) / len(angle_vals) if angle_vals else None,
        "angle_histogram_bins_deg": list(angle_hist["bin_edges"]) if angle_hist else None,
        "angle_histogram_counts": list(angle_hist["counts"]) if angle_hist else None,
        "top_k": [
            {
                "rank": i + 1,
                "seed": r.seed,
                "mode": r.mode,
                "affinity_kcal_mol": r.affinity,
                "nac_distance_aa": r.nac_distance_aa,
                "combined_score": r.combined_score,
                "nac_angle_deg": r.nac_angle_deg,
            }
            for i, r in enumerate(top)
        ],
    }
    (scratch / "multipass_histogram.json").write_text(
        json.dumps(summary, indent=2)
    )
    log.info(
        "multipass: %d/%d poses passed NAC <= %.2f Å, top NAC=%.2f Å (combined=%.2f)",
        len(kept), n_total, spec.nac_threshold_aa,
        top[0].nac_distance_aa, top[0].combined_score,
    )
    return summary


def _bin_distances(
    values: list[float], bins: tuple[float, ...]
) -> dict:
    """Right-open bin histogram. ``bins`` is a sorted edge list; last edge
    can be ``math.inf``. Returns ``{bin_edges, counts}``.
    """
    counts = [0] * (len(bins) - 1)
    for v in values:
        for i in range(len(bins) - 1):
            if bins[i] <= v < bins[i + 1]:
                counts[i] += 1
                break
    return {"bin_edges": list(bins), "counts": counts}


_MODEL_RE = re.compile(r"^MODEL\s+\d+", re.MULTILINE)


def _rewrite_model_header(block: str, new_rank: int) -> str:
    """Replace the ``MODEL <n>`` header so downstream parsers see contiguous
    ranks 1..K instead of the original (seed, mode) ranks.
    """
    return _MODEL_RE.sub(f"MODEL {new_rank}", block, count=1)


# ---------------------------------------------------------------------------
# Yaml resolver — wired in cli.py
# ---------------------------------------------------------------------------


def resolve_multipass_yaml(block: dict) -> MultipassSpec:
    """The YAML block ``coupled.multipass``.

    Unknown and missing keys raise ``ValueError``. ``cofactor_resseq`` is an
    older name of ``cofactor_residue``.
    """
    known = {*MultipassSpec.__dataclass_fields__, "cofactor_resseq"}
    if set(block) - known:
        raise ValueError(f"unknown coupled.multipass keys: {sorted(set(block) - known)}")
    for key in ("cofactor_resname", "cofactor_atom_name"):
        if not block.get(key):
            raise ValueError(f"coupled.multipass needs `{key}:`, the atom that the substrate is brought to")
    residue = block.get("cofactor_residue", block.get("cofactor_resseq"))
    return MultipassSpec(
        enabled=bool(block.get("enabled", True)),
        n_seeds=int(block.get("n_seeds", 30)),
        nac_threshold_aa=float(block.get("nac_threshold_aa", 5.0)),
        return_top_k=int(block.get("return_top_k", 3)),
        cofactor_resname=str(block["cofactor_resname"]),
        cofactor_atom_name=str(block["cofactor_atom_name"]),
        nac_score_weight=float(block.get("nac_score_weight", 1.0)),
        nac_target_aa=float(block.get("nac_target_aa", 3.0)),
        cofactor_residue=(str(residue) if residue is not None else None),
        base_seed=int(block.get("base_seed", 1)),
        acceptor_smarts=(str(block["acceptor_smarts"]) if block.get("acceptor_smarts") else None),
        cofactor_leaving_atom_name=(
            str(block["cofactor_leaving_atom_name"])
            if block.get("cofactor_leaving_atom_name") else None
        ),
        nac_angle_min_deg=(
            float(block["nac_angle_min_deg"])
            if block.get("nac_angle_min_deg") is not None else None
        ),
        acceptor_leaving_index=(
            int(block["acceptor_leaving_index"])
            if block.get("acceptor_leaving_index") is not None else None
        ),
    )
