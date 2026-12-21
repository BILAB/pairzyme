"""Variant L5 — multi-pass seed dock + NAC filter (PHASE 11).

Motivation (lit-review 2026-05-12 + user feedback):
gnina's single-seed search is stochastic; a binding pose with low affinity is
often the chemically productive one (= near-attack conformation, NAC) because
the global minimum of the gnina scoring function is geometry-agnostic toward
the cofactor's reactive atom. PHASE 9 v3 baseline on bezA achieved NAC
distance (SAM_CE - GPP acceptor C) **2.53 Å** by chance with default seed=42
exhaustiveness=6 num_modes=15 (5-pool variant E). The L5 hypothesis:
running gnina with N independent random seeds (= ``--seed 1..N``) widens the
pose distribution, then NAC-filtering rejects affinity-only winners that are
oriented away from the cofactor's reactive atom, and finally reranking by
``affinity + lambda * NAC`` recovers a chemistry-aware top pose.

This multi-seed search, distance filter and weighted reranking are an
implementation heuristic; they are not a validated reactive-docking method.

Algorithm:
1. Identify the substrate "acceptor" atom — from AAM map.json, the
   ``forming``-bond heavy atom whose map_num exists on the R-side substrate
   SMILES (= the atom that will bond to the cofactor migrating atom in P).
   Map this map_num to a heavy-atom index inside the docked ligand chain.
2. Extract the cofactor reactive atom xyz from the receptor PDB (HETATM
   record with ``resname == cofactor_resname`` and ``atom name ==
   cofactor_atom_name``).
3. For seed in 1..N_seeds: run gnina with ``--seed=<seed>`` and the user's
   exhaustiveness / num_modes; harvest all M output poses.
4. For each pose, compute the heavy-atom xyz of the substrate acceptor atom
   (via the pdbqt block parser) and the Euclidean distance to the cofactor
   reactive atom. Build a histogram, record per-pose `(seed, mode, affinity,
   nac_distance_aa)`.
5. Reject poses with ``nac > nac_threshold_aa``. Optionally (when
   ``cofactor_leaving_atom_name`` is set) measure the in-line angle
   leaving atom – cofactor reactive atom ··· acceptor (SAM: SD–CE···C) for
   the same acceptor used for the distance, or (when
   ``acceptor_leaving_index`` is set) cofactor reactive atom ··· acceptor –
   substrate leaving atom (DhlA: OD2···C1–Cl1), record it, and (when
   ``nac_angle_min_deg`` is set) reject poses below that angle.
6. Combined score = ``affinity + nac_score_weight * (nac - nac_target_aa)``
   (lower-better; gnina affinity is already lower-better). Default weight 1.0.
7. Keep top-K by combined score, emit a synthetic gnina-format PDBQT
   containing only those poses (= drop-in replacement for the seed-dock
   output so ``run_coupled`` step 3 picks them up unchanged).

CLI wire-up: yaml flag ``coupled.multipass`` (see :func:`resolve_multipass_yaml`).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MultipassSpec:
    """User-facing config for variant L5.

    Mirrors the yaml block ``coupled.multipass``.
    """

    enabled: bool = False
    n_seeds: int = 30                # number of independent gnina seeds
    nac_threshold_aa: float = 5.0    # reject pose with NAC > threshold (Å)
    return_top_k: int = 3            # how many poses survive into seed-dock output
    cofactor_resname: str = "SAM"    # cofactor residue name (receptor HETATM)
    cofactor_atom_name: str = "CE"   # cofactor reactive atom (= SAM CE methyl)
    nac_score_weight: float = 1.0    # combined score = affinity + w * (nac - target)
    nac_target_aa: float = 3.0       # "ideal" NAC distance (Å); below = bonus
    ligand_chain: str = "X"          # docked ligand chain in complex PDBs
    # When set, the reactive atom may be a protein atom (ATOM record): it is
    # looked up by residue name + residue number (e.g. ASP 124 OD2).
    cofactor_resseq: Optional[int] = None
    # When set, the substrate acceptors are the first atoms of this SMARTS
    # matches on the docked ligand (the closest one counts) instead of the forming-bond atom
    # from map.json: for reactions whose map has no intermolecular forming
    # heavy-atom bond (proton or hydride transfer, isomerization) or whose map
    # includes the cofactor in the R-side SMILES.
    acceptor_smarts: Optional[str] = None
    base_seed: int = 1               # gnina --seed = base_seed .. base_seed+N-1
    # Optional in-line (SN2) angle: leaving atom – cofactor reactive atom ···
    # substrate acceptor, e.g. SAM SD–CE···C. ``None`` (default) = not
    # measured, so existing configurations give identical results. The angle
    # filter ``nac_angle_min_deg`` needs ``cofactor_leaving_atom_name``.
    # There is no package default for the threshold; published methyl-
    # transfer NAC definitions are examples only, e.g. S–C–O > 165° for COMT
    # (Lau & Bruice 1998) or 180° ± 15° for PRMT1 (Price 2021).
    cofactor_leaving_atom_name: Optional[str] = None
    nac_angle_min_deg: Optional[float] = None
    # Substrate-side angle for an SN2 at the substrate (e.g. DhlA Asp OD2···C1–Cl1):
    # index, in the ``acceptor_smarts`` match, of the substrate atom bonded to
    # the acceptor (the leaving group). The angle is then cofactor reactive
    # atom ··· acceptor – that atom, with the vertex on the substrate.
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
    combined_score: float     # affinity + nac_score_weight * (nac - nac_target)
    pdbqt_block: str          # the MODEL...ENDMDL block (for re-emission)
    # leaving atom – cofactor reactive atom ··· acceptor angle (degrees) for
    # the closest acceptor; None when cofactor_leaving_atom_name is unset.
    nac_angle_deg: Optional[float] = None


# ---------------------------------------------------------------------------
# AAM helpers — pick the substrate's reactive acceptor atom from map.json
# ---------------------------------------------------------------------------


def _substrate_acceptor_map_nums(
    map_json: dict, side: str = "R"
) -> list[int]:
    """Return the substrate-side map_nums that gain bonds going R -> P.

    Multi-pair extension (PHASE 11 Phase D, 2026-05-13): returns ALL forming-
    bond substrate-side endpoints, prioritizing **intermolecular** forming
    bonds (= one endpoint exists in R, the other only in P — = the partner
    atom comes from an external cofactor). Intramolecular forming bonds
    (both endpoints in R) are returned only when no intermolecular pair is
    found, since their geometry is enforced by the SDF.

    For bezA: forming bonds (4,5) intramol + (9,10) intermol → returns [9]
    (the C9 that accepts SAM-CE methyl). Previous single-pair code returned
    [4] (intramol allylic-shift endpoint), which is correlated but not the
    actual reactive atom.
    """
    from rdkit import Chem

    from ..aam.bond_changes import extract_bond_changes

    ms = map_json.get("mapped_smiles") or {}
    r_smi = ms.get("R")
    p_smi = ms.get("P")
    if not r_smi or not p_smi:
        rxn = map_json.get("mapped_rxn", "")
        if ">>" in rxn:
            parts = rxn.split(">>", 1)
            r_smi = r_smi or parts[0]
            p_smi = p_smi or parts[1]
    if not r_smi or not p_smi:
        return []

    try:
        bcs = extract_bond_changes(f"{r_smi}>>{p_smi}")
    except Exception as exc:
        log.warning("multipass_seed: bond_change extraction failed: %s", exc)
        return []

    r_mol = Chem.MolFromSmiles(r_smi)
    if r_mol is None:
        return []
    r_map_nums = {a.GetAtomMapNum() for a in r_mol.GetAtoms() if a.GetAtomMapNum() != 0}

    intermol, intramol = [], []
    for bc in bcs:
        if bc.kind != "forming":
            continue
        in_R_i = bc.map_i in r_map_nums
        in_R_j = bc.map_j in r_map_nums
        if in_R_i and in_R_j:
            intramol.append(bc.map_i)
        elif in_R_i:
            intermol.append(bc.map_i)
        elif in_R_j:
            intermol.append(bc.map_j)
    # Intermolecular pairs are the NAC targets; only fall back to intramol
    # when no intermolecular bond exists (= purely intramolecular reaction).
    return intermol if intermol else intramol


def _substrate_acceptor_heavy_idxs(
    map_json_path: Path, side: str = "R"
) -> list[int]:
    """Resolve substrate acceptor atom(s) to heavy-atom indices inside the
    docked ligand chain. Returns one or more 0-based indices per the
    multi-pair extension; empty list when no forming bond can be resolved.
    """
    from rdkit import Chem

    from ..aam.mapping import atom_map_to_idx

    map_json = json.loads(Path(map_json_path).read_text())
    map_nums = _substrate_acceptor_map_nums(map_json, side=side)
    if not map_nums:
        return []

    smi = (map_json.get("mapped_smiles") or {}).get(side)
    if smi is None:
        rxn = map_json.get("mapped_rxn", "")
        if ">>" in rxn:
            r_smi, p_smi = rxn.split(">>", 1)
            smi = r_smi if side == "R" else p_smi
    if smi is None:
        return []

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    m2i = atom_map_to_idx(mol)
    return [m2i[m] for m in map_nums if m in m2i]


# Back-compat shim: legacy single-acceptor API used by older tests / callers.
def _substrate_acceptor_map_num(map_json: dict, side: str = "R") -> Optional[int]:
    nums = _substrate_acceptor_map_nums(map_json, side=side)
    return nums[0] if nums else None


def _substrate_acceptor_heavy_idx(map_json_path: Path, side: str = "R") -> Optional[int]:
    idxs = _substrate_acceptor_heavy_idxs(map_json_path, side=side)
    return idxs[0] if idxs else None


# ---------------------------------------------------------------------------
# Cofactor reactive-atom xyz from receptor PDB
# ---------------------------------------------------------------------------


def _reactive_record(line: str, resseq: Optional[int]) -> bool:
    if resseq is None:
        return line.startswith("HETATM")
    return line.startswith(("ATOM", "HETATM")) and line[22:26].strip() == str(resseq)


def cofactor_reactive_xyz(
    receptor_pdb: Path, resname: str, atom_name: str, resseq: Optional[int] = None,
) -> Optional[tuple[float, float, float]]:
    """Return xyz of the first HETATM line matching ``resname`` + ``atom_name``.

    With ``resseq``, ATOM lines are searched too and the residue number must
    match (a protein residue as the reactive partner). Atom-name comparison
    ignores leading/trailing whitespace.
    """
    target = atom_name.strip().upper()
    target_res = resname.strip().upper()
    for line in Path(receptor_pdb).read_text().splitlines():
        if not _reactive_record(line, resseq):
            continue
        if line[17:20].strip().upper() != target_res:
            continue
        if line[12:16].strip().upper() != target:
            continue
        try:
            return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
    return None


def cofactor_atom_xyz_in_residue(
    receptor_pdb: Path, resname: str, anchor_atom_name: str, atom_name: str,
    resseq: Optional[int] = None,
) -> Optional[tuple[float, float, float]]:
    """Return xyz of ``atom_name`` in the same residue (chain, resseq,
    insertion code) as the first HETATM ``resname``/``anchor_atom_name``.

    Used for the cofactor leaving atom, so that the angle is measured inside
    the cofactor whose reactive atom gives the distance.
    """
    anchor = anchor_atom_name.strip().upper()
    target = atom_name.strip().upper()
    target_res = resname.strip().upper()
    lines = [
        ln for ln in Path(receptor_pdb).read_text().splitlines()
        if _reactive_record(ln, resseq) and ln[17:20].strip().upper() == target_res
    ]
    residue = next(
        (ln[21:27] for ln in lines if ln[12:16].strip().upper() == anchor), None
    )
    if residue is None:
        return None
    for line in lines:
        if line[21:27] != residue or line[12:16].strip().upper() != target:
            continue
        try:
            return (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
    return None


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


def _acceptor_rows_from_map(map_json_path, acceptor_idxs, source, input_graph, ligand_mol):
    """Ligand atom indices of the map's acceptor atoms (R-side SMILES bridged to the ligand)."""
    from ..aam.mapping import bridge_smiles_to_sdf
    from rdkit import Chem

    data = json.loads(Path(map_json_path).read_text())
    r_smiles = (data.get("mapped_smiles") or {}).get("R")
    if not r_smiles:
        r_smiles = data.get("mapped_rxn", "").split(">>", 1)[0]
    reactive_mol = Chem.MolFromSmiles(r_smiles)
    if reactive_mol is None:
        raise ValueError("multipass_seed: invalid reactant SMILES")
    bridge = bridge_smiles_to_sdf(reactive_mol, source)
    if not all(idx in bridge for idx in acceptor_idxs):
        raise ValueError("multipass_seed: incomplete reactive-atom correspondence")
    if ligand_mol is None:
        # Without SDF provenance, a symmetry-equivalent atom must not be
        # chosen arbitrarily when its reactive identity is ambiguous.
        query = Chem.RemoveHs(reactive_mol)
        matches = input_graph.GetSubstructMatches(query, uniquify=False, useChirality=True)
        choices = {tuple(match[idx] for idx in acceptor_idxs) for match in matches}
        if len(choices) != 1:
            raise ValueError("multipass_seed: ambiguous reactive-atom correspondence")
    return [bridge[idx] for idx in acceptor_idxs]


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
) -> dict:
    """Run gnina ``spec.n_seeds`` times with distinct ``--seed`` values, harvest
    all poses, NAC-filter, rerank, write the top-K survivors to ``out_pdbqt``.

    ``out_dir`` (defaults to ``out_pdbqt.parent``) hosts per-seed scratch
    PDBQTs and a histogram json (``multipass_histogram.json``) for the user.

    When ``spec.cofactor_leaving_atom_name`` is set, the in-line angle
    leaving atom – cofactor reactive atom ··· acceptor is recorded per pose
    (closest acceptor) and, when ``spec.nac_angle_min_deg`` is set, poses
    below it are rejected after the distance filter.

    Returns a summary dict with NAC histogram, pass-rate, and top-K records.
    Raises ``RuntimeError`` if no poses survive the distance or angle filter.
    """
    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .coupled import _pdbqt_smiles_map, _pdbqt_coordinates_by_source
    from rdkit import Chem

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    scratch = out_dir if out_dir is not None else out_pdbqt.parent
    scratch.mkdir(parents=True, exist_ok=True)

    # 1) Substrate acceptor heavy-atom idxs (multi-pair extension, PHASE 11
    # Phase D). Single-pair systems return [idx]; multi-pair systems with
    # multiple intermolecular forming bonds return all acceptor idxs.
    input_block = ligand_pdbqt.read_text()
    input_graph, _ = _pdbqt_smiles_map(input_block)
    source = ligand_mol if ligand_mol is not None else input_graph
    if spec.acceptor_smarts:
        patt = Chem.MolFromSmarts(spec.acceptor_smarts)
        if patt is None:
            raise ValueError(f"multipass_seed: invalid acceptor_smarts {spec.acceptor_smarts!r}")
        # every distinct first atom is an acceptor (e.g. the two equivalent
        # C of 1,2-dichloroethane); the closest one gives the distance.
        hits = source.GetSubstructMatches(patt, uniquify=False)
        firsts = sorted({m[0] for m in hits})
        acceptor_idxs = firsts
        acceptor_rows = firsts
        if spec.acceptor_leaving_index is not None:
            k = spec.acceptor_leaving_index
            if not 0 < k < patt.GetNumAtoms():
                raise ValueError(f"multipass_seed: acceptor_leaving_index {k} outside the "
                                 f"{patt.GetNumAtoms()} atoms of acceptor_smarts")
            leaving_rows = {i: sorted({m[k] for m in hits if m[0] == i}) for i in firsts}
    else:
        acceptor_idxs = _substrate_acceptor_heavy_idxs(map_json_path, side="R")
    if not acceptor_idxs:
        raise RuntimeError(
            f"multipass_seed: could not resolve substrate acceptor atom(s) "
            f"from {map_json_path.name} (no forming bond with R-side endpoint)"
        )

    # Map the reactive SMILES atoms to the actual input ligand, then carry
    # their verified serial identities into each output pose.
    if not spec.acceptor_smarts:
        acceptor_rows = _acceptor_rows_from_map(
            map_json_path, acceptor_idxs, source, input_graph, ligand_mol)
    _pdbqt_coordinates_by_source(source, input_block, input_block)

    # 2) Cofactor reactive atom xyz from receptor.
    cof_xyz = cofactor_reactive_xyz(
        receptor_pdb, spec.cofactor_resname, spec.cofactor_atom_name,
        spec.cofactor_resseq,
    )
    if cof_xyz is None:
        raise RuntimeError(
            f"multipass_seed: cofactor {spec.cofactor_resname}/"
            f"{spec.cofactor_atom_name} not found as HETATM in "
            f"{receptor_pdb.name}"
        )

    leaving_xyz = None
    if spec.cofactor_leaving_atom_name:
        leaving_xyz = cofactor_atom_xyz_in_residue(
            receptor_pdb, spec.cofactor_resname, spec.cofactor_atom_name,
            spec.cofactor_leaving_atom_name, spec.cofactor_resseq,
        )
        if leaving_xyz is None:
            raise RuntimeError(
                f"multipass_seed: cofactor leaving atom {spec.cofactor_resname}/"
                f"{spec.cofactor_leaving_atom_name} not found as HETATM in the "
                f"residue of {spec.cofactor_atom_name} in {receptor_pdb.name}"
            )

    log.info(
        "multipass_seed: acceptor idxs=%s, cofactor %s/%s xyz=(%.3f, %.3f, %.3f)",
        acceptor_idxs,
        spec.cofactor_resname, spec.cofactor_atom_name,
        cof_xyz[0], cof_xyz[1], cof_xyz[2],
    )

    # 3) Run gnina N times with --seed varied; harvest all poses.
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
            log.warning("multipass_seed: seed=%d gnina failed: %s", s, exc)
            continue
        try:
            poses = parse_gnina_pdbqt(per_seed_pdbqt)
        except Exception as exc:
            log.warning("multipass_seed: seed=%d parse failed: %s", s, exc)
            continue
        for p in poses:
            try:
                pose_xyz = _pdbqt_coordinates_by_source(source, input_block, p.pdbqt_block)
            except ValueError as exc:
                n_skipped_oob += 1
                log.warning("multipass_seed: seed=%d mode=%d identity failed: %s", s, p.rank, exc)
                continue
            # Multi-acceptor: take the MIN distance across acceptors (= the
            # closest substrate atom to the cofactor). Min is conservative
            # for NAC: any acceptor within NAC distance counts as "reactive
            # pose"; the user can re-rank by per-acceptor distance if needed.
            per_acceptor = [
                _distance(pose_xyz[idx], cof_xyz)
                for idx in acceptor_rows
            ]
            if not per_acceptor:
                n_skipped_oob += 1
                continue
            d = min(per_acceptor)
            angle = None
            if leaving_xyz is not None:
                # Same acceptor as the distance (closest one when several).
                closest = acceptor_rows[per_acceptor.index(d)]
                angle = _angle_deg(leaving_xyz, cof_xyz, pose_xyz[closest])
            elif spec.acceptor_leaving_index is not None:
                closest = acceptor_rows[per_acceptor.index(d)]
                # vertex on the substrate; the most in-line leaving atom when several
                angle = max(_angle_deg(cof_xyz, pose_xyz[closest], pose_xyz[j])
                            for j in leaving_rows[closest])
            combined = (
                p.affinity
                + spec.nac_score_weight * (d - spec.nac_target_aa)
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
            n_total += 1

    if not records:
        raise RuntimeError(
            f"multipass_seed: no poses harvested from {spec.n_seeds} seeds "
            f"(out-of-bounds skipped={n_skipped_oob}); check exhaustiveness "
            f"and gnina binary availability"
        )

    # 4) NAC histogram (every harvested pose, pre-filter).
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
            f"multipass_seed: 0 of {n_total} poses passed NAC threshold "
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
                f"multipass_seed: 0 of {n_passed_distance} poses within NAC "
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
        "acceptor_heavy_idxs": acceptor_idxs,
        "acceptor_source_rows": acceptor_rows,
        "acceptor_heavy_idx": acceptor_idxs[0],  # back-compat single-value key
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
        # In-line angle distribution over every harvested pose (pre-filter);
        # None when neither cofactor_leaving_atom_name nor acceptor_leaving_index is set.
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
        "multipass_seed: %d/%d poses passed NAC <= %.2f Å, top NAC=%.2f Å (combined=%.2f)",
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
    """Convert the yaml ``coupled.multipass`` mapping into a ``MultipassSpec``.

    Unknown keys are tolerated (= forward compatibility). Required keys with
    no sensible default raise ``ValueError``.
    """
    if not block:
        return MultipassSpec(enabled=False)
    return MultipassSpec(
        enabled=bool(block.get("enabled", False)),
        n_seeds=int(block.get("n_seeds", 30)),
        nac_threshold_aa=float(block.get("nac_threshold_aa", 5.0)),
        return_top_k=int(block.get("return_top_k", 3)),
        cofactor_resname=str(block.get("cofactor_resname", "SAM")),
        cofactor_atom_name=str(block.get("cofactor_atom_name", "CE")),
        nac_score_weight=float(block.get("nac_score_weight", 1.0)),
        nac_target_aa=float(block.get("nac_target_aa", 3.0)),
        ligand_chain=str(block.get("ligand_chain", "X")),
        cofactor_resseq=(
            int(block["cofactor_resseq"]) if block.get("cofactor_resseq") is not None else None
        ),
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
