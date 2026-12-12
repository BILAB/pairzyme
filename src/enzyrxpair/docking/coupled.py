"""Coupled-multistate docking — template-initialized EnzyDock-inspired flow.

See ``plan/coupled_dock_v3.md`` for the full design. The MVP supports:

- shared-receptor mode (``--state-specific-receptor`` lives in
  ``docking/receptor_align.py`` as a NotImplementedError stub).
- ``static-merge`` multifragment policy: byproducts (CO2 / H2O / PPi etc.)
  are merged into the receptor PDB as HETATM, only the main ligand fragment
  is passed to gnina. ``independent`` / ``multi-root`` are post-MVP.
- ``--no-bidirectional`` (single seed state) and ``--bidirectional`` ON
  (run once per state in the topology, pick the best by total score).
- No UFF active-site relax (``--uff-relax-clash`` raises NotImplementedError
  in M1; the v3.1 step 8 wires in ``openbabel.OBForceField``).

The "drift-as-signal" philosophy means we do NOT impose a hard MCS restraint
during gnina minimization. ConstrainedEmbed seeds the MCS atoms at the
template coordinates; gnina --minimize is then free to drift. The
``mcs_rmsd_pocket_frame`` value reported per candidate is the signal.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..defaults import (
    DEFAULT_COUPLED_CLASH_VDW_FACTOR,
    DEFAULT_COUPLED_MCS_WARN_AA,
    DEFAULT_COUPLED_TOP_SEED,
    DEFAULT_VDW_RADII,
    DEFAULT_GNINA_EXHAUSTIVENESS,
    DEFAULT_GNINA_NUM_MODES,
)

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.rdchem import Mol  # type: ignore[import-not-found]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledCandidate:
    """One candidate pose pair (seed-state pose + its other-state companion)."""

    seed_state: str
    # affinity_by_state[state] = gnina top-pose affinity kcal/mol
    affinity_by_state: dict[str, float]
    # mcs_rmsd_pocket: receptor-frame RMSD between seed pose and other-state refined pose
    mcs_rmsd_pocket: dict[str, float]
    # mcs_rmsd_intrinsic: Kabsch-aligned counterpart, log-only
    mcs_rmsd_intrinsic: dict[str, float]
    # clash_count: heavy-heavy clash count per state pose
    clash_count: dict[str, int]
    # status: one of "consensus", "diverge", "clash_warn"
    status: str
    # per-state complex PDB paths (receptor + top pose merged)
    complex_pdb_by_state: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class CoupledResult:
    """``run_coupled`` return value."""

    case: str
    states: list[str]
    candidates: list[CoupledCandidate]  # sorted: best first
    final_candidate: CoupledCandidate | None
    summary_json: Path


# ---------------------------------------------------------------------------
# AAM <-> atom_idx bridges (per plan §1.1)
# ---------------------------------------------------------------------------


def aam_map_to_atom_pairs(
    smiles_mol_a: "Mol",
    smiles_mol_b: "Mol",
    sdf_mol_a: "Mol",
    sdf_mol_b: "Mol",
    *,
    symmetry_strategy: str = "auto",
) -> list[tuple[int, int]]:
    """For every AAM map_num shared between the two SMILES Mols, return the
    ``(sdf_a_row, sdf_b_row)`` 0-based pair of SDF rows.

    Requires ``smiles_mol_*`` to be RXNMapper-tagged (``GetAtomMapNum != 0`` on
    the reactive atoms). The two SDF Mols must be loadable by the
    ``bridge_smiles_to_sdf`` helper (= explicit Hs + 3D conformer).
    """
    from ..aam.mapping import atom_map_to_idx, bridge_smiles_to_sdf

    smi_to_idx_a = atom_map_to_idx(smiles_mol_a)
    smi_to_idx_b = atom_map_to_idx(smiles_mol_b)
    common = sorted(set(smi_to_idx_a) & set(smi_to_idx_b))
    if not common:
        raise ValueError(
            "aam_map_to_atom_pairs: no AAM map numbers are common to both SMILES Mols"
        )
    bridge_a = bridge_smiles_to_sdf(
        smiles_mol_a, sdf_mol_a, symmetry_strategy=symmetry_strategy
    )
    bridge_b = bridge_smiles_to_sdf(
        smiles_mol_b, sdf_mol_b, symmetry_strategy=symmetry_strategy
    )
    out: list[tuple[int, int]] = []
    for m in common:
        ia = smi_to_idx_a[m]
        ib = smi_to_idx_b[m]
        # The bridge maps SMILES heavy-atom-idx -> SDF row idx. SMILES atoms
        # whose row could not be resolved (e.g., they live in the H part)
        # are absent from the bridge dict.
        if ia in bridge_a and ib in bridge_b:
            out.append((bridge_a[ia], bridge_b[ib]))
    if not out:
        raise ValueError(
            "aam_map_to_atom_pairs: no AAM pair survived the SMILES↔SDF "
            "bridge; check that SMILES and SDF use the same heavy-atom set."
        )
    return out


# ---------------------------------------------------------------------------
# Template / core construction + ConstrainedEmbed
# ---------------------------------------------------------------------------


def build_core_from_state_side(
    other_mol: "Mol",
    atom_pairs: list[tuple[int, int]],
    seed_pose_coords: list[tuple[float, float, float]],
) -> tuple["Mol", list[tuple[int, int]], list[tuple[float, float, float]]]:
    """Build the template Mol (``core``) for ConstrainedEmbed.

    ``other_mol`` is the SDF Mol of the state we are about to
    ConstrainedEmbed (= S_other in plan §1.2). We extract the heavy-atom
    subgraph at the indices listed in ``atom_pairs[:][1]`` and stamp the
    matching seed-pose coordinates onto the kept atoms.

    Returns ``(core, filtered_pairs, filtered_seed_coords)``. The filtered
    pairs / coords are a subset of the inputs: when the kept atom set is
    not connected (= the reaction broke connectivity of the MCS), we apply
    plan §1.9's static-merge policy by retaining the **largest connected
    component** and dropping the smaller ones. This is the normal case for
    aldol-like reactions where the AAM-mapped CH3 / OH of the seed state
    end up isolated in the product state.

    The RDKit ``coordMap`` fallback the v2 plan considered does not work
    on multi-fragment Mols (Council Skeptic S1), so we never go that route.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    if len(atom_pairs) != len(seed_pose_coords):
        raise ValueError(
            f"build_core_from_state_side: atom_pairs ({len(atom_pairs)}) and "
            f"seed_pose_coords ({len(seed_pose_coords)}) must have equal length"
        )

    # Pairs address original SDF rows, including any interspersed hydrogens.
    heavy = other_mol
    if any(heavy.GetAtomWithIdx(ib).GetAtomicNum() == 1 for _, ib in atom_pairs):
        raise ValueError("build_core_from_state_side: anchor refers to hydrogen")

    def _extract(keep_set: set[int]) -> tuple["Mol", dict[int, int]]:
        rw = Chem.RWMol(heavy)
        drop_idx = sorted(
            (a.GetIdx() for a in heavy.GetAtoms() if a.GetIdx() not in keep_set),
            reverse=True,
        )
        for d in drop_idx:
            rw.RemoveAtom(d)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
        # Map: new_idx (within mol) -> old heavy idx (= other_mol heavy idx).
        new_to_old: dict[int, int] = {}
        new_idx = 0
        for old_idx in range(heavy.GetNumAtoms()):
            if old_idx in keep_set:
                new_to_old[new_idx] = old_idx
                new_idx += 1
        return mol, new_to_old

    keep_set = {ib for _, ib in atom_pairs}
    core, new_to_old = _extract(keep_set)

    frags = Chem.GetMolFrags(core, asMols=False)
    if len(frags) > 1:
        # Largest connected component (= the reactive backbone in plan §1.9
        # static-merge terms). Smaller components are isolated terminal
        # atoms whose neighbour was reaction-side-only — we discard them.
        largest_new = max(frags, key=len)
        largest_old = {new_to_old[i] for i in largest_new}
        log.warning(
            "build_core_from_state_side: %d disconnected components in MCS "
            "template; keeping largest (%d atoms) and dropping %d atoms in "
            "smaller components (plan §1.9 static-merge applied to MCS atoms).",
            len(frags),
            len(largest_new),
            len(keep_set) - len(largest_old),
        )
        keep_set = largest_old
        core, new_to_old = _extract(keep_set)

    old_to_new = {old: new for new, old in new_to_old.items()}

    filtered_pairs: list[tuple[int, int]] = []
    filtered_coords: list[tuple[float, float, float]] = []
    for (ia, ib), xyz in zip(atom_pairs, seed_pose_coords, strict=True):
        if ib in keep_set:
            filtered_pairs.append((ia, ib))
            filtered_coords.append(xyz)

    # RWMol-via-RemoveAtom inherits the original SDF conformer; without
    # ``RemoveAllConformers`` first, ``AddConformer`` becomes the *second*
    # conformer and ``GetConformer()`` still returns the SDF one — which is
    # how ConstrainedEmbed ended up using SDF coords instead of the
    # seed-pose coords, drifting the non-seed state ~10 Å away in the bezA
    # smoke (user-reported "R/P 全然一致してない", 2026-05-11).
    core.RemoveAllConformers()
    conf = Chem.Conformer(core.GetNumAtoms())
    for (_, sdf_b_row), xyz in zip(filtered_pairs, filtered_coords, strict=True):
        new = old_to_new[sdf_b_row]
        conf.SetAtomPosition(new, Point3D(*xyz))
    core.AddConformer(conf, assignId=True)
    return core, filtered_pairs, filtered_coords


def constrained_embed(
    state_mol: "Mol",
    core: "Mol",
    *,
    randomseed: int = 42,
    n_attempts: int = 3,
    atom_pairs: list[tuple[int, int]] | None = None,
    seed_pair_xyz: list[tuple[float, float, float]] | None = None,
) -> "Mol":
    """Place ``state_mol`` so its MCS atoms best-fit ``seed_pair_xyz``.

    Two paths:

    1. **Rigid Kabsch (default, robust)** — when ``atom_pairs`` and
       ``seed_pair_xyz`` are given. Computes the rigid (rotation,
       translation) that takes the SDF-side MCS atom coords (from
       ``state_mol``'s current conformer) onto ``seed_pair_xyz``, then
       applies it to every atom in ``state_mol``. This is what we use in
       production: ConstrainedEmbed's distance-smoothing fails when MCS
       is large (~19 atoms in bezA) and the seed-pose geometry imposes
       distance constraints incompatible with ``state_mol``'s intrinsic
       bond lengths / angles.
    2. **AllChem.ConstrainedEmbed fallback** — when the rigid path is
       unavailable (no atom_pairs supplied). The classic
       ``useTethers=True`` route, kept for unit-test compatibility.

    ``state_mol`` MUST be single-fragment with explicit Hs (we assert
    this so the failure surfaces at the EnzyRxPair API boundary).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    if len(Chem.GetMolFrags(state_mol)) > 1:
        raise ValueError(
            "constrained_embed: state_mol is multi-fragment; use the "
            "static-merge policy and call this helper on the main fragment only."
        )
    if not any(a.GetSymbol() == "H" for a in state_mol.GetAtoms()):
        raise ValueError(
            "constrained_embed: state_mol has no explicit Hs. Call "
            "Chem.AddHs(mol, addCoords=True) before invoking this helper."
        )

    if atom_pairs is not None and seed_pair_xyz is not None:
        if len(atom_pairs) != len(seed_pair_xyz):
            raise ValueError(
                f"constrained_embed: atom_pairs ({len(atom_pairs)}) and "
                f"seed_pair_xyz ({len(seed_pair_xyz)}) must have equal length"
            )
        import numpy as np

        conf = state_mol.GetConformer()
        p_mcs = np.array(
            [
                (conf.GetAtomPosition(pb).x,
                 conf.GetAtomPosition(pb).y,
                 conf.GetAtomPosition(pb).z)
                for _, pb in atom_pairs
            ],
            dtype=float,
        )
        s_mcs = np.asarray(seed_pair_xyz, dtype=float)
        p_centroid = p_mcs.mean(axis=0)
        s_centroid = s_mcs.mean(axis=0)
        if len(atom_pairs) < 3:
            # Under-determined: just translate centroids onto each other
            # (rotation is not uniquely defined for < 3 points). The MCS
            # RMSD that results is the spread of the under-determined pair.
            rot = np.eye(3)
            log.warning(
                "constrained_embed (rigid Kabsch): only %d MCS pairs; "
                "translation only, no rotation (under-determined).",
                len(atom_pairs),
            )
        else:
            p_c = p_mcs - p_centroid
            s_c = s_mcs - s_centroid
            h = p_c.T @ s_c
            u, _, vt = np.linalg.svd(h)
            d = float(np.sign(np.linalg.det(vt.T @ u.T)))
            rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
        residual = float(
            np.sqrt((((p_mcs - p_centroid) @ rot.T - (s_mcs - s_centroid)) ** 2).sum() / len(p_mcs))
        )
        log.info(
            "constrained_embed (rigid Kabsch): %d MCS atoms, post-fit RMSD = %.3f Å",
            len(p_mcs),
            residual,
        )
        state_mol.SetProp("EmbedRMS", str(residual))
        # Apply the rigid Kabsch transform to every atom — this is the
        # final placement. We intentionally do NOT snap MCS atoms to the
        # seed coordinates afterwards: that would force P's bond lengths
        # and angles to take the R-gnina-pose values exactly, which
        # collapses the ligand geometry whenever R adopted a twisted
        # conformer that P's intrinsic skeleton can't reproduce. The
        # residual we accept here is the "drift-as-signal" (plan §1)
        # report of how much R and P diverge inside the same pocket.
        for i in range(state_mol.GetNumAtoms()):
            old = conf.GetAtomPosition(i)
            v = np.array([old.x, old.y, old.z]) - p_centroid
            new = v @ rot.T + s_centroid
            conf.SetAtomPosition(i, Point3D(float(new[0]), float(new[1]), float(new[2])))
        return state_mol

    last_err: Exception | None = None
    for attempt in range(n_attempts):
        try:
            return AllChem.ConstrainedEmbed(
                state_mol, core, useTethers=True, randomseed=randomseed + attempt
            )
        except (ValueError, RuntimeError) as e:
            last_err = e
            log.warning(
                "constrained_embed attempt %d/%d failed: %s",
                attempt + 1,
                n_attempts,
                e,
            )
    raise RuntimeError(
        f"constrained_embed: all {n_attempts} attempts failed; last error = {last_err!r}"
    )


# ---------------------------------------------------------------------------
# Geometry: RMSDs, clashes
# ---------------------------------------------------------------------------


def _pdb_heavy_coords(pdb_path: Path) -> list[tuple[str, tuple[float, float, float]]]:
    """Return ``[(element, (x, y, z)), ...]`` for ATOM/HETATM heavy atoms."""
    out: list[tuple[str, tuple[float, float, float]]] = []
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:16].strip()[0:1].upper()
            if element == "H":
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            out.append((element, (x, y, z)))
    return out


def mcs_rmsd_pocket_frame(
    seed_xyz: list[tuple[float, float, float]],
    refined_xyz: list[tuple[float, float, float]],
) -> float:
    """Unaligned RMSD in the shared receptor frame.

    Both inputs are coordinate lists aligned by MCS pair order. We do NOT
    Kabsch-superpose because we want the absolute residual *in the pocket
    frame*, not a shape similarity.
    """
    if len(seed_xyz) != len(refined_xyz):
        raise ValueError(
            f"mcs_rmsd_pocket_frame: length mismatch {len(seed_xyz)} vs "
            f"{len(refined_xyz)}"
        )
    if not seed_xyz:
        return float("nan")
    s = 0.0
    for (a, b, c), (x, y, z) in zip(seed_xyz, refined_xyz, strict=True):
        s += (a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2
    return math.sqrt(s / len(seed_xyz))


def mcs_rmsd_intrinsic(
    seed_xyz: list[tuple[float, float, float]],
    refined_xyz: list[tuple[float, float, float]],
) -> float:
    """Kabsch-aligned RMSD (= shape similarity, log-only diagnostic).

    Numpy-based SVD: works on small N (MCS size ~ 5-30) without external deps.
    """
    if len(seed_xyz) != len(refined_xyz):
        raise ValueError(
            "mcs_rmsd_intrinsic: length mismatch "
            f"{len(seed_xyz)} vs {len(refined_xyz)}"
        )
    n = len(seed_xyz)
    if n < 3:
        # Kabsch is ill-defined for < 3 points; fall back to pocket-frame.
        return mcs_rmsd_pocket_frame(seed_xyz, refined_xyz)

    import numpy as np

    a = np.asarray(seed_xyz, dtype=float)
    b = np.asarray(refined_xyz, dtype=float)
    a_c = a - a.mean(axis=0)
    b_c = b - b.mean(axis=0)
    h = a_c.T @ b_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    aligned = a_c @ rot.T
    diff = aligned - b_c
    return float(np.sqrt((diff ** 2).sum() / n))


_METAL_ELEMENTS = frozenset({"MG", "ZN", "FE", "MN", "NA", "K", "CA", "CO", "CU", "NI"})


def count_clashes(
    complex_pdb: Path,
    *,
    ligand_chain_id: str = "X",
    vdw_radii: dict[str, float] = DEFAULT_VDW_RADII,
    factor: float = DEFAULT_COUPLED_CLASH_VDW_FACTOR,
    skip_metal_coord: bool = True,
) -> int:
    """Count heavy-heavy clashes between the ligand and the rest of the complex.

    ``ligand_chain_id`` (default ``"X"``) selects which atoms count as the
    ligand; every other ATOM/HETATM is part of the "receptor side". This is
    intentional — counting receptor-internal pairs would flag every covalent
    peptide bond as a clash because the C–N distance (~1.3 Å) is below
    ``2 × 1.7 Å × 0.6 = 2.04 Å``.

    A pair (ligand atom, receptor atom) clashes when their distance is below
    ``(vdw_lig + vdw_rec) * factor`` Å (default factor = ``0.6``).

    ``skip_metal_coord`` (default True): pairs where one side is a metal
    (Mg, Zn, Fe, ...) are excluded — metal-coordination distances are
    naturally ~1.9-2.2 Å on functional contacts and would otherwise
    register as a false-positive clash (Bondi vdW sum × 0.6 ≈ 1.95 Å for
    O / N partners).
    """
    ligand_atoms: list[tuple[str, tuple[float, float, float]]] = []
    other_atoms: list[tuple[str, tuple[float, float, float]]] = []
    with open(complex_pdb) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:16].strip()[0:1].upper()
            if element == "H":
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            chain = line[21:22]
            entry = (element, (x, y, z))
            if chain == ligand_chain_id:
                ligand_atoms.append(entry)
            else:
                other_atoms.append(entry)

    clashes = 0
    for el_lig, (xl, yl, zl) in ligand_atoms:
        vdw_lig = vdw_radii.get(el_lig, 1.7)
        for el_rec, (xr, yr, zr) in other_atoms:
            if skip_metal_coord and (el_lig in _METAL_ELEMENTS or el_rec in _METAL_ELEMENTS):
                continue
            vdw_rec = vdw_radii.get(el_rec, 1.7)
            cutoff = (vdw_lig + vdw_rec) * factor
            if abs(xl - xr) > cutoff:
                continue
            d2 = (xl - xr) ** 2 + (yl - yr) ** 2 + (zl - zr) ** 2
            if d2 < cutoff * cutoff:
                clashes += 1
    return clashes


def status_from_rmsd_and_clash(
    rmsd_pocket: float,
    clash: int,
    *,
    rmsd_warn: float = DEFAULT_COUPLED_MCS_WARN_AA,
) -> str:
    """Map (mcs_rmsd_pocket, clash) -> human-readable status enum."""
    if clash > 0:
        return "clash_warn"
    if rmsd_pocket > rmsd_warn:
        return "diverge"
    return "consensus"


# ---------------------------------------------------------------------------
# Multifragment static-merge policy (plan §1.9)
# ---------------------------------------------------------------------------


def merge_static_byproducts(
    receptor_pdb: Path,
    byproduct_sdfs: list[Path],
    out_pdb: Path,
    *,
    chain_id: str = "Y",
    start_resseq: int | None = None,
) -> Path:
    """Append byproduct heavy atoms and their native bonds to the receptor.

    The byproducts get a chain id (``Y`` by default to avoid clashing with
    the receptor's chain ``A`` or the ligand's chain ``X`` used by
    :func:`docking.merge.merge_receptor_and_top_pose`) and unique resSeqs
    starting at ``start_resseq`` (or one past the receptor's last resSeq).
    """
    from rdkit import Chem

    receptor_lines: list[str] = []
    max_resseq = 0
    max_serial = 0
    with open(receptor_pdb) as rf:
        for line in rf:
            if line.startswith(("ATOM", "HETATM", "TER", "LINK", "SSBOND", "CONECT")):
                receptor_lines.append(line)
            if line.startswith(("ATOM", "HETATM")):
                try:
                    max_resseq = max(max_resseq, int(line[22:26]))
                    max_serial = max(max_serial, int(line[6:11]))
                except ValueError:
                    pass

    next_resseq = start_resseq if start_resseq is not None else max_resseq + 1
    new_lines: list[str] = []
    serial = max_serial + 1
    for sdf in byproduct_sdfs:
        mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
        if mol is None or mol.GetNumConformers() == 0:
            log.warning("merge_static_byproducts: skipped %s (no conformer)", sdf)
            continue
        mol = Chem.RemoveHs(mol)
        resname = sdf.stem[:3].upper() or "BPR"
        if serial + mol.GetNumAtoms() - 1 > 99999 or next_resseq > 9999:
            raise ValueError("merge_static_byproducts: PDB serial/residue field overflow")
        offset = serial - 1
        for line in Chem.MolToPDBBlock(mol, flavor=4).splitlines():
            if line.startswith(("ATOM", "HETATM")):
                padded = line.ljust(80)
                new_lines.append(
                    "HETATM" + f"{int(line[6:11]) + offset:5d}" + padded[11:17]
                    + f"{resname:<3s} {chain_id}{next_resseq:4d}" + padded[26:] + "\n"
                )
            elif line.startswith("CONECT"):
                ids = [int(line[i:i + 5]) + offset for i in range(6, len(line), 5)
                       if line[i:i + 5].strip()]
                new_lines.append("CONECT" + "".join(f"{i:5d}" for i in ids) + "\n")
        serial += mol.GetNumAtoms()
        next_resseq += 1

    with open(out_pdb, "w") as wf:
        wf.writelines(receptor_lines)
        if not receptor_lines or not receptor_lines[-1].startswith("TER"):
            wf.write("TER\n")
        wf.writelines(new_lines)
        wf.write("END\n")
    return out_pdb


# ---------------------------------------------------------------------------
# Scoring + status
# ---------------------------------------------------------------------------


def score_total(affinity_by_state: dict[str, float]) -> float:
    """Sum of per-state top-pose affinities.

    The v3 design (plan §1.8) drops the λ · mcs_rmsd term that v1 / v2 had,
    because the drift-as-signal philosophy treats mcs_rmsd_pocket as a
    REPORT, not a penalty. So total_score = Σ affinity over states.
    """
    return float(sum(affinity_by_state.values()))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledRunSpec:
    """Inputs for one ``run_coupled`` invocation.

    Built by ``cli.py::build --coupled`` from the loaded coupled-mode yaml.
    Kept as a thin, frozen value type so unit tests can monkeypatch
    ``run_gnina`` without faking a full Click context.
    """

    case: str
    states: list[str]               # e.g. ["R", "P"] (3-state: ["R", "IM", "P"])
    seed_state: str                  # the topological seed (= shared with bidirectional=True)
    state_sdf: dict[str, Path]       # state -> ligand SDF (single fragment after static-merge)
    state_aam_smiles_mol: dict[str, object]  # state -> AAM-tagged RDKit Mol
    receptor_pdb: Path
    pocket_center: tuple[float, float, float]
    pocket_size: tuple[float, float, float]
    out_dir: Path
    bidirectional: bool = False
    top_seed: int = DEFAULT_COUPLED_TOP_SEED
    num_modes: int = DEFAULT_GNINA_NUM_MODES
    exhaustiveness: int = DEFAULT_GNINA_EXHAUSTIVENESS
    cpu: int = 4
    seed: int = 42
    ligand_resname: str = "UNL"
    symmetry_strategy: str = "auto"
    # NEB UFF is disabled by default after 2026-05-11 PDCA verify caught
    # bond-length compression (P-side bonds 0.77-0.97 Å) caused by the
    # hardcoded obabel constraint spring k = 50000 kcal/(mol·Å²) + 300
    # ConjugateGradients steps occasionally overshooting and compressing
    # ligand bonds. UFF-off baseline (rigid Kabsch + gnina score_only)
    # gives clean structures (min heavy-heavy distance 1.2-1.35 Å) at
    # the cost of slightly higher clash counts (bezA P 12 vs 9).
    pocket_uff_relax: bool = False  # plan §1.10 active-site UFF relax (P-only)
    neb_uff_relax: bool = False  # NEB-like dual UFF (R+P simultaneous with inter-state harmonic restraint)
    # Optional per-state receptor override: when supplied, run_coupled uses
    # receptor_pdb_by_state[state] instead of spec.receptor_pdb for that state.
    # Caller is responsible for putting both receptors into the SAME coordinate
    # frame (= use docking.receptor_align.align_protein_backbone +
    # apply_transform_to_pdb to bring P-receptor onto R-receptor's frame first).
    receptor_pdb_by_state: dict[str, Path] | None = None
    map_json_path: Path | None = None  # consumed by NEB for bond-change classification
    neb_inner_radius_aa: float = 8.0   # inner free shell (residues with any atom within → side chain free)
    neb_outer_radius_aa: float = 12.0  # outer extraction cutoff (residues beyond are dropped from mega-PDB)
    neb_restrain_all_mcs: bool = True  # if False, exclude reactive-center atoms from MCS restraint (= reactive region free)
    # NEB inter-state restraint strength (kcal/(mol·Å²)). Used by the
    # forthcoming RDKit-backed NEB pass for MCS-pair distance restraints.
    # Default 1.0 = mild "若干聞く" (user 2026-05-13). The current OpenBabel
    # backend hardcodes k=50000 in AddDistanceConstraint and ignores this
    # value; protein side-chain twin restraint is benign because R/P start at
    # identical coords. Pending RDKit refactor for full honoring.
    neb_restraint_k: float = 1.0
    # Byproduct SDFs to be merged into the receptor for each state's gnina
    # run (= the static-merge policy; main fragment alone goes into the
    # ligand PDBQT, byproducts ride on the receptor).
    byproduct_sdfs_by_state: dict[str, list[Path]] = field(default_factory=dict)
    # Variant E (REC-2 from lit-review 2026-05-12) — post-dock pose
    # re-ranker. When "reactive_distance", after the standard (clash, mcs,
    # aff) sort, the AAM-derived reactive-atom distance is computed per
    # candidate and the lowest reactive_d candidate wins ties. Set to
    # "default" (current behaviour) or "reactive_distance" (re-rank by
    # reactive_d as the PRIMARY key, before clash/mcs/aff). This is a heuristic.
    pose_selector: str = "default"
    # Variant L4 (PHASE 11) — gnina ``--user_grid`` bias on the cofactor
    # reactive atom. When set, run_coupled builds an AutoDock-format
    # Gaussian map per-state (centred on the resolved cofactor atom in the
    # per-state receptor) and forwards ``--user_grid`` + ``--user_grid_lambda``
    # to the seed dock. None / disabled → identical behaviour to PHASE 10.
    bias_grid: object | None = None  # docking.grid_bias.BiasGridSpec | None
    # Variant L5 (PHASE 11) — multi-pass seed-dock + NAC filter. When set
    # and ``multipass.enabled``, step 2 (seed gnina) runs ``n_seeds`` times
    # with distinct ``--seed`` values; harvested poses are filtered by
    # cofactor reactive-atom distance and rewritten as a synthetic gnina
    # output PDBQT that ``top_seed`` then reads unchanged.
    multipass: object | None = None  # docking.multipass_seed.MultipassSpec


def _multipass_order_key(idx_and_c):
    """Rank key that keeps the multipass MODEL order (= combined score).

    ``idx`` is the candidate's position in seed-pose order. Only the worst
    per-state clash count can move a candidate down; MCS RMSD and affinity
    are not used, so they cannot overturn the NAC-aware multipass order.
    """
    idx, c = idx_and_c
    max_clash = max(c.clash_count.values()) if c.clash_count else 0
    return (max_clash, idx)


def run_coupled(
    spec: CoupledRunSpec,
    *,
    run_gnina_fn=None,
) -> CoupledResult:
    """Execute the coupled-multistate flow for one (case, states) input.

    ``run_gnina_fn`` is optional and defaults to
    :func:`enzyrxpair.docking.gnina.run_gnina`. Unit tests inject a fake.
    An exhausted candidate set returns a diagnostic result with
    ``final_candidate=None``; callers must not treat it as a successful build.
    """

    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .meeko_prep import write_mol_pdbqt
    from .merge import merge_receptor_and_top_pose
    from .receptor_prep import receptor_pdb_to_pdbqt

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    spec.out_dir.mkdir(parents=True, exist_ok=True)
    # Preserve previous results, but remove their success shortcuts from this run.
    previous = list(spec.out_dir.glob("final_candidate_*_complex.pdb"))
    previous += list(spec.out_dir.glob("score_*_top*.pdbqt"))
    previous += list(spec.out_dir.glob("dock_*_seed.pdbqt"))
    if (spec.out_dir / "summary.json").exists():
        previous.append(spec.out_dir / "summary.json")
    if previous:
        from uuid import uuid4
        archive = spec.out_dir / "previous_results" / uuid4().hex
        archive.mkdir(parents=True)
        for old in previous:
            old.rename(archive / old.name)

    # 1) Bake per-state receptor (with static-merge byproducts).
    per_state_receptor_pdb: dict[str, Path] = {}
    per_state_receptor_pdbqt: dict[str, Path] = {}
    for state in spec.states:
        rec = spec.out_dir / f"receptor_{state}.pdb"
        # Per-state receptor override (= state-specific AF3 sample pool route).
        if spec.receptor_pdb_by_state is not None and state in spec.receptor_pdb_by_state:
            src_receptor = spec.receptor_pdb_by_state[state]
        else:
            src_receptor = spec.receptor_pdb
        bps = spec.byproduct_sdfs_by_state.get(state, [])
        if bps:
            merge_static_byproducts(src_receptor, bps, rec)
        else:
            shutil.copyfile(src_receptor, rec)
        per_state_receptor_pdb[state] = rec
        rec_qt = spec.out_dir / f"receptor_{state}.pdbqt"
        receptor_pdb_to_pdbqt(rec, rec_qt, strip=False)  # rec is already protein-merged
        per_state_receptor_pdbqt[state] = rec_qt

    # 2) Dock the seed state to get the anchor pose.
    seed_state = spec.seed_state
    seed_lig_pdbqt = spec.out_dir / f"ligand_{seed_state}_seed.pdbqt"
    seed_mol = _read_sdf_explicit_h(spec.state_sdf[seed_state])
    write_mol_pdbqt(seed_mol, seed_lig_pdbqt)
    seed_out = spec.out_dir / f"dock_{seed_state}_seed.pdbqt"
    # Variant L4 (PHASE 11) — build a Gaussian bias map on the cofactor
    # reactive atom in the seed-state receptor and forward via
    # ``--user_grid`` so the score function pulls poses toward it. The
    # map is rebuilt against the actual seed-state receptor (post static
    # merge) so cofactor positions baked in by Variant C are honoured.
    seed_user_grid_args: list[str] = []
    if spec.bias_grid is not None:
        from .grid_bias import build_bias_grid, gnina_user_grid_args
        bias_map_path = build_bias_grid(
            spec.bias_grid,
            per_state_receptor_pdb[seed_state],
            spec.out_dir / f"bias_grid_{seed_state}.map",
            pocket_center=spec.pocket_center,
            pocket_size=spec.pocket_size,
        )
        seed_user_grid_args = gnina_user_grid_args(
            bias_map_path, spec.bias_grid.user_grid_lambda
        )
    # Variant L5 (PHASE 11): when ``spec.multipass.enabled``, replace the
    # single seed-dock gnina call with N gnina invocations (varied
    # ``--seed``), filter by cofactor NAC distance, and write the top-K
    # survivors as the seed-dock output PDBQT.
    multipass_active = (
        getattr(spec, "multipass", None) is not None
        and getattr(spec.multipass, "enabled", False)
        and spec.map_json_path is not None
    )
    if multipass_active:
        from .multipass_seed import run_multipass_seed_dock
        run_multipass_seed_dock(
            per_state_receptor_pdbqt[seed_state],
            per_state_receptor_pdb[seed_state],
            seed_lig_pdbqt,
            seed_out,
            spec=spec.multipass,
            pocket_center=spec.pocket_center,
            pocket_size=spec.pocket_size,
            map_json_path=spec.map_json_path,
            num_modes=spec.num_modes,
            exhaustiveness=spec.exhaustiveness,
            cpu=spec.cpu,
            run_gnina_fn=run_gnina_fn,
            out_dir=spec.out_dir / "_multipass",
            ligand_mol=seed_mol,
        )
    else:
        run_gnina_fn(
            per_state_receptor_pdbqt[seed_state],
            seed_lig_pdbqt,
            seed_out,
            center=spec.pocket_center,
            size=spec.pocket_size,
            num_modes=spec.num_modes,
            exhaustiveness=spec.exhaustiveness,
            cpu=spec.cpu,
            seed=spec.seed,
            extra_args=seed_user_grid_args or None,
        )
    if not seed_out.is_file():
        raise RuntimeError("run_coupled: gnina produced no current seed output")
    seed_poses = parse_gnina_pdbqt(seed_out)
    if not seed_poses:
        raise RuntimeError(
            f"run_coupled: gnina returned no poses for seed state {seed_state!r}"
        )

    # 3) ConstrainedEmbed each non-seed state from the top seed pose.
    candidates: list[CoupledCandidate] = []
    for top_idx in range(min(spec.top_seed, len(seed_poses))):
        seed_pose = seed_poses[top_idx]
        seed_pose_pdb = spec.out_dir / f"seed_{seed_state}_top{top_idx + 1}.pdb"
        _gnina_pose_block_to_pdb(
            seed_pose.pdbqt_block, seed_pose_pdb, spec.ligand_resname,
            reference_mol=seed_mol, reference_pdbqt=seed_lig_pdbqt,
        )
        # Build merged complex PDB for the seed pose.
        seed_complex_pdb = spec.out_dir / f"complex_{seed_state}_top{top_idx + 1}.pdb"
        merge_receptor_and_top_pose(
            per_state_receptor_pdb[seed_state], seed_pose_pdb, seed_complex_pdb, spec.ligand_resname
        )

        affinity_by_state: dict[str, float] = {seed_state: seed_pose.affinity}
        mcs_rmsd_pocket: dict[str, float] = {seed_state: 0.0}
        mcs_rmsd_intrinsic_d: dict[str, float] = {seed_state: 0.0}
        clash_by_state: dict[str, int] = {
            seed_state: count_clashes(seed_complex_pdb)
        }
        complex_by_state: dict[str, Path] = {seed_state: seed_complex_pdb}

        seed_xyz = _sdf_row_coordinates(seed_mol, seed_pose_pdb, seed_pose_pdb)

        # For each non-seed state, build a core from the seed pose and
        # ConstrainedEmbed the other-state Mol, then dock with --minimize.
        ok = True
        for other in spec.states:
            if other == seed_state:
                continue
            try:
                pairs = aam_map_to_atom_pairs(
                    spec.state_aam_smiles_mol[seed_state],
                    spec.state_aam_smiles_mol[other],
                    _read_sdf_explicit_h(spec.state_sdf[seed_state]),
                    _read_sdf_explicit_h(spec.state_sdf[other]),
                    symmetry_strategy=spec.symmetry_strategy,
                )
                seed_pair_xyz = [seed_xyz[pa] for pa, _ in pairs]
                other_mol = _read_sdf_explicit_h(spec.state_sdf[other])
                core, pairs, seed_pair_xyz = build_core_from_state_side(
                    other_mol, pairs, seed_pair_xyz
                )
                if not pairs:
                    raise ValueError(
                        "MCS template collapsed to zero atoms after "
                        "largest-fragment filter; no anchor for ConstrainedEmbed"
                    )
                embedded = constrained_embed(
                    other_mol,
                    core,
                    randomseed=spec.seed + top_idx,
                    atom_pairs=pairs,
                    seed_pair_xyz=seed_pair_xyz,
                )
                # UFF relax the embedded Mol with MCS atoms fixed so the
                # non-MCS atoms (= reaction-specific decorations + Hs) can
                # escape pocket clashes without dragging the MCS frame.
                mcs_p_indices = [pb for _, pb in pairs]
                embedded, _uff_energy = uff_relax_ligand_with_mcs_fixed(
                    embedded, mcs_p_indices
                )
                # Write the ConstrainedEmbed pose to PDBQT for gnina scoring.
                # We use gnina --score_only (NOT --minimize) so the MCS atoms
                # stay locked to the seed pose's pocket-frame coordinates;
                # otherwise BFGS minimization happily walks the non-seed
                # state into a different sub-pocket (= the 12 Å drift the
                # user saw on bezA). The clash count we report on the
                # embedded pose is the real signal that v3.1's UFF relax /
                # state-specific receptor is needed.
                other_lig_pdbqt = (
                    spec.out_dir / f"ligand_{other}_top{top_idx + 1}.pdbqt"
                )
                write_mol_pdbqt(embedded, other_lig_pdbqt)
                other_out = (
                    spec.out_dir / f"score_{other}_top{top_idx + 1}.pdbqt"
                )
                run_gnina_fn(
                    per_state_receptor_pdbqt[other],
                    other_lig_pdbqt,
                    other_out,
                    center=spec.pocket_center,
                    size=spec.pocket_size,
                    num_modes=1,
                    exhaustiveness=1,
                    cpu=spec.cpu,
                    seed=spec.seed,
                    score_only=True,
                )
                if not other_out.is_file():
                    raise RuntimeError(f"run_coupled: no current score output for {other!r}")
                other_poses = parse_gnina_pdbqt(other_out)
                if not other_poses:
                    raise RuntimeError(
                        f"gnina --score_only returned no poses for state {other!r}"
                    )
                other_top_affinity = other_poses[0].affinity
                # Emit the embedded pose (NOT gnina's output) as the canonical
                # geometry. We render via RDKit so CONECT records survive and
                # the column layout matches the obabel pipeline used by the
                # seed-state writer.
                other_pose_pdb = (
                    spec.out_dir / f"refined_{other}_top{top_idx + 1}.pdb"
                )
                _rdkit_mol_to_pdb(
                    embedded,
                    other_pose_pdb,
                    resname=spec.ligand_resname,
                    chainid="X",
                    resseq=1,
                )
                other_complex_pdb = (
                    spec.out_dir / f"complex_{other}_top{top_idx + 1}.pdb"
                )
                merge_receptor_and_top_pose(
                    per_state_receptor_pdb[other],
                    other_pose_pdb,
                    other_complex_pdb,
                    spec.ligand_resname,
                )
                # NEB-like dual UFF (R/P simultaneous) takes precedence
                # over the P-only pocket UFF. Both fix the protein backbone;
                # NEB additionally pairs R/P side-chain twin atoms and
                # non-reactive MCS atom pairs with inter-state harmonic
                # restraints so the R complex co-relaxes with the P complex.
                if spec.neb_uff_relax:
                    relaxed_R = (
                        spec.out_dir / f"complex_{seed_state}_top{top_idx + 1}.neb.pdb"
                    )
                    relaxed_P = (
                        spec.out_dir / f"complex_{other}_top{top_idx + 1}.neb.pdb"
                    )
                    if spec.map_json_path is not None:
                        non_react, _react = _aam_reactive_pair_indices(
                            pairs, spec.map_json_path
                        )
                    else:
                        non_react = list(range(len(pairs)))
                    uff_relax_pair_neb(
                        per_state_receptor_pdb[other],
                        seed_pose_pdb,
                        other_pose_pdb,
                        pairs,
                        non_react,
                        relaxed_R,
                        relaxed_P,
                        pocket_center=spec.pocket_center,
                        pocket_radius_aa=spec.neb_inner_radius_aa,
                        outer_radius_aa=spec.neb_outer_radius_aa,
                        restrain_all_mcs=spec.neb_restrain_all_mcs,
                        ligand_resname=spec.ligand_resname,
                        restraint_k=spec.neb_restraint_k,
                    )
                    if relaxed_R.exists() and relaxed_P.exists():
                        seed_complex_pdb = relaxed_R
                        complex_by_state[seed_state] = seed_complex_pdb
                        clash_by_state[seed_state] = count_clashes(seed_complex_pdb)
                        other_complex_pdb = relaxed_P
                elif spec.pocket_uff_relax:
                    relaxed = (
                        spec.out_dir / f"complex_{other}_top{top_idx + 1}.uff.pdb"
                    )
                    uff_relax_pocket_complex(other_complex_pdb, relaxed)
                    if relaxed.exists():
                        other_complex_pdb = relaxed

                # Read the FINAL ligand coords from the (possibly UFF-relaxed)
                # complex so mcs_rmsd / clash both reflect the same snapshot.
                # For NEB, also refresh seed_xyz from the relaxed R complex.
                if spec.neb_uff_relax:
                    seed_xyz = _sdf_row_coordinates(seed_mol, seed_pose_pdb, seed_complex_pdb)
                other_xyz = _sdf_row_coordinates(other_mol, other_pose_pdb, other_complex_pdb)
                seed_pair = [seed_xyz[pa] for pa, _ in pairs]
                other_pair = [other_xyz[pb] for _, pb in pairs]
                affinity_by_state[other] = other_top_affinity
                mcs_rmsd_pocket[other] = mcs_rmsd_pocket_frame(seed_pair, other_pair)
                mcs_rmsd_intrinsic_d[other] = mcs_rmsd_intrinsic(seed_pair, other_pair)
                clash_by_state[other] = count_clashes(other_complex_pdb)
                complex_by_state[other] = other_complex_pdb
            except (ValueError, RuntimeError) as e:
                log.warning(
                    "run_coupled: top_idx=%d state=%s failed: %s",
                    top_idx,
                    other,
                    e,
                )
                ok = False
                break

        if not ok:
            continue

        # Compose candidate-level status from the worst non-seed state.
        worst_state = max(
            (s for s in spec.states if s != seed_state),
            key=lambda s: (clash_by_state.get(s, 0), mcs_rmsd_pocket.get(s, 0.0)),
            default=seed_state,
        )
        candidates.append(
            CoupledCandidate(
                seed_state=seed_state,
                affinity_by_state=affinity_by_state,
                mcs_rmsd_pocket=mcs_rmsd_pocket,
                mcs_rmsd_intrinsic=mcs_rmsd_intrinsic_d,
                clash_count=clash_by_state,
                status=status_from_rmsd_and_clash(
                    mcs_rmsd_pocket.get(worst_state, 0.0),
                    clash_by_state.get(worst_state, 0),
                ),
                complex_pdb_by_state=complex_by_state,
            )
        )

    # 4) Sort candidates: prefer (clash == 0 across all states), then lowest
    # max-state mcs_rmsd_pocket, then lowest sum_affinity. The user-facing
    # final candidate should always be the most "physically compatible" R/P
    # pair — picking only by affinity could promote a candidate with a
    # negative R affinity but a clashing P pose.
    # Variant E (pose_selector == "reactive_distance"): re-rank by AAM-
    # derived reactive-atom distance. To avoid noise-level re-ordering
    # (= orf2 negative result 2026-05-12: 5 candidates with reactive_d
    # spread 0.57 Å picked the structurally worst one), Variant E v2
    # is GUARDED: re-rank only fires when max(rd) - min(rd) > guard_gap
    # (default 1.0 Å). If the gap is below threshold, reactive_d is used
    # only as a tie-breaker AFTER default (clash, mcs, aff) keys.
    # Falls back to default ordering for candidates whose reactive_d cannot
    # be computed (no bond_changes / missing map / no docked atoms).
    reactive_d_by_candidate: dict[int, float] = {}
    reactive_d_guard_gap = 1.0  # Å, min spread for primary re-rank
    if spec.pose_selector == "reactive_distance" and spec.map_json_path is not None:
        from .reactive_distance import compute_reactive_distance
        import math as _math
        for c_idx, c in enumerate(candidates):
            total = 0.0
            n_states = 0
            for state, pdb in c.complex_pdb_by_state.items():
                try:
                    rd = compute_reactive_distance(
                        pdb, spec.map_json_path, state,
                    )
                except Exception:
                    rd = {"n_pairs": 0, "mean": float("nan")}
                if rd["n_pairs"] > 0 and not _math.isnan(rd["mean"]):
                    total += rd["mean"]
                    n_states += 1
            if n_states > 0:
                reactive_d_by_candidate[c_idx] = total

    rd_spread = 0.0
    use_rd_primary = False
    if reactive_d_by_candidate:
        rd_values = list(reactive_d_by_candidate.values())
        rd_spread = max(rd_values) - min(rd_values)
        use_rd_primary = rd_spread > reactive_d_guard_gap

    # Multipass (L5) with the default selector: the synthetic PDBQT is
    # already ordered by the multipass combined score (affinity + NAC
    # distance term), and ``candidates`` follows that MODEL order. Keep it:
    # only the physical clash screen may move a candidate down; MCS RMSD and
    # affinity must not overturn the NAC-aware order.
    preserve_multipass_order = multipass_active and spec.pose_selector == "default"

    def _rank_key(idx_and_c):
        idx, c = idx_and_c
        if preserve_multipass_order:
            return _multipass_order_key(idx_and_c)
        max_clash = max(c.clash_count.values()) if c.clash_count else 0
        max_mcs = max(c.mcs_rmsd_pocket.values()) if c.mcs_rmsd_pocket else 0.0
        aff_sum = score_total(c.affinity_by_state)
        if reactive_d_by_candidate:
            import math as _math
            rd = reactive_d_by_candidate.get(idx, float("inf"))
            if _math.isnan(rd):
                rd = float("inf")
            if use_rd_primary:
                return (rd, max_clash, max_mcs, aff_sum)
            # Tie-breaker mode: reactive_d after default keys
            return (max_clash, max_mcs, aff_sum, rd)
        return (max_clash, max_mcs, aff_sum)

    indexed = list(enumerate(candidates))
    indexed.sort(key=_rank_key)
    candidates = [c for _, c in indexed]
    final = candidates[0] if candidates else None

    # 5) Write summary.json.
    summary_path = spec.out_dir / "summary.json"
    summary = {
        "status": "success" if final is not None else "no_candidates",
        "case": spec.case,
        "states": spec.states,
        "seed_state": spec.seed_state,
        "bidirectional": spec.bidirectional,
        "candidate_order": (
            "multipass_combined_score" if preserve_multipass_order else spec.pose_selector
        ),
        "candidates": [
            {
                "rank": i + 1,
                "seed_state": c.seed_state,
                "affinity_by_state": c.affinity_by_state,
                "mcs_rmsd_pocket": c.mcs_rmsd_pocket,
                "mcs_rmsd_intrinsic": c.mcs_rmsd_intrinsic,
                "clash_count": c.clash_count,
                "status": c.status,
                "complex_pdb_by_state": {
                    s: str(p) for s, p in c.complex_pdb_by_state.items()
                },
                "total_score": score_total(c.affinity_by_state),
            }
            for i, c in enumerate(candidates)
        ],
        "final_candidate": (
            {
                "seed_state": final.seed_state,
                "affinity_by_state": final.affinity_by_state,
                "mcs_rmsd_pocket": final.mcs_rmsd_pocket,
                "mcs_rmsd_intrinsic": final.mcs_rmsd_intrinsic,
                "clash_count": final.clash_count,
                "status": final.status,
                "complex_pdb_by_state": {
                    s: str(p) for s, p in final.complex_pdb_by_state.items()
                },
                "total_score": score_total(final.affinity_by_state),
            }
            if final is not None
            else None
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    # 6) Write `final_candidate_<state>_complex.pdb` shallow-layout shortcuts
    # so the user does not have to dig into raw_output/ for the headline
    # result.
    if final is not None:
        for state, path in final.complex_pdb_by_state.items():
            shortcut = spec.out_dir / f"final_candidate_{state}_complex.pdb"
            shutil.copyfile(path, shortcut)

    return CoupledResult(
        case=spec.case,
        states=spec.states,
        candidates=candidates,
        final_candidate=final,
        summary_json=summary_path,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_sdf_explicit_h(sdf_path: Path):
    """Read one Mol from ``sdf_path`` and return it with explicit Hs.

    Multi-fragment Mols (= multi-entity ligand merged via
    ``docking/multi_entity.combine_entities_to_sdf``) are auto-reduced to
    a single connected fragment.

    Variant A v2 (2026-05-12): the **first fragment** in atom-index order
    is kept as primary, which equals the yaml `states: R: [primary, ...]`
    order because :func:`docking.multi_entity.combine_entities_to_sdf`
    appends entities in yaml-listed order. This honors user intent (= the
    first SDF in the yaml is the docking target). The previous "largest
    fragment" heuristic silently swapped substrate for cofactor when the
    cofactor was bigger (e.g. SAM 27 heavy > GPP 19 heavy for bezA), which
    is the wrong physics — the docked ligand is the substrate, not the
    cofactor (cofactor stays as receptor HETATM via byproducts or via
    AF3-predicted receptor preservation with strip=False).
    """
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    if not len(suppl) or suppl[0] is None:
        raise ValueError(f"_read_sdf_explicit_h: cannot read {sdf_path}")
    mol = suppl[0]
    # Multi-fragment auto-split: pick the FIRST connected component (= yaml order).
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        first = frags[0]
        log.info(
            "_read_sdf_explicit_h(%s): multi-fragment input (%d fragments); "
            "picked first (%d heavy atoms) per yaml entity order",
            sdf_path.name,
            len(frags),
            first.GetNumHeavyAtoms(),
        )
        mol = first
    # If the SDF lacks Hs, add them now (caller must guarantee 3D coords).
    n_h = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "H")
    if n_h == 0:
        mol = Chem.AddHs(mol, addCoords=True)
    return mol


def _pdbqt_records(block: str) -> dict[int, tuple[str, str, tuple[float, float, float]]]:
    """Index PDBQT atoms by serial; row order is never an atom identifier."""
    records = {}
    for line in block.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        serial = int(line[6:11])
        xyz = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
        if serial in records or not all(math.isfinite(v) for v in xyz):
            raise ValueError("PDBQT has duplicate serials or nonfinite coordinates")
        records[serial] = (line[12:16].strip(), line[77:].strip(), xyz)
    return records


def _pdbqt_smiles_map(block: str):
    """Read Meeko's authoritative SMILES graph and SMILES-index/serial map."""
    from rdkit import Chem
    from meeko.utils.autodock4_atom_types_elements import autodock4_atom_types_elements

    smiles = [ln[len("REMARK SMILES "):].strip() for ln in block.splitlines()
              if ln.startswith("REMARK SMILES ") and not ln.startswith("REMARK SMILES IDX")]
    if len(smiles) != 1:
        raise ValueError("PDBQT needs one Meeko REMARK SMILES graph")
    mol = Chem.MolFromSmiles(smiles[0])
    if mol is None:
        raise ValueError("PDBQT contains invalid REMARK SMILES")
    mapping = {}
    for line in block.splitlines():
        if not line.startswith("REMARK SMILES IDX"):
            continue
        fields = list(map(int, line[len("REMARK SMILES IDX"):].split()))
        if len(fields) % 2:
            raise ValueError("PDBQT SMILES IDX must contain index/serial pairs")
        for idx, serial in zip(fields[::2], fields[1::2]):
            if idx - 1 in mapping or serial in mapping.values():
                raise ValueError("PDBQT SMILES IDX is not a bijection")
            mapping[idx - 1] = serial
    records = _pdbqt_records(block)
    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1}
    serials = {s for s, (_, typ, _) in records.items()
               if autodock4_atom_types_elements.get(typ) != "H"
               and typ not in {"G0", "G1", "G2", "G3"}}  # Meeko macrocycle glue pseudoatoms
    if not heavy.issubset(mapping) or {mapping[i] for i in heavy} != serials:
        raise ValueError("PDBQT SMILES IDX does not cover the heavy atoms exactly")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx, serial in mapping.items():
        if serial not in records or idx < 0 or idx >= mol.GetNumAtoms():
            raise ValueError("PDBQT SMILES IDX contains an invalid atom reference")
        _, typ, xyz = records[serial]
        if autodock4_atom_types_elements.get(typ) != mol.GetAtomWithIdx(idx).GetSymbol():
            raise ValueError("PDBQT atom type conflicts with its SMILES identity")
        conf.SetAtomPosition(idx, xyz)
    mol.AddConformer(conf)
    return mol, mapping


def _pdbqt_coordinates_by_source(reference_mol, input_block: str, pose_block: str):
    """Verify graph and input coordinates, then carry serial identity into a pose.

    Input coordinates are compared at PDBQT's three-decimal file precision,
    which disambiguates equivalent atoms without inferring a pose graph.
    """
    from rdkit import Chem

    graph, mapping = _pdbqt_smiles_map(input_block)
    ref = Chem.Mol(reference_mol)
    for atom in ref.GetAtoms():
        atom.SetIntProp("_source_row", atom.GetIdx())
        atom.SetAtomMapNum(0)
    ref = Chem.RemoveHs(ref)
    clean_graph = Chem.RemoveHs(graph)
    for atom in clean_graph.GetAtoms():
        atom.SetAtomMapNum(0)
    for mol in (ref, clean_graph):
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if Chem.MolToSmiles(ref) != Chem.MolToSmiles(clean_graph):
        raise ValueError("PDBQT graph is incompatible with the source molecule")
    input_records, pose_records = _pdbqt_records(input_block), _pdbqt_records(pose_block)
    if set(input_records) != set(pose_records) or any(
        input_records[s][:2] != pose_records[s][:2] for s in input_records
    ):
        raise ValueError("docked PDBQT changed atom serial/name/type identity")
    def branches(block):
        return sorted(tuple(map(int, ln.split()[1:])) for ln in block.splitlines()
                      if ln.startswith("BRANCH "))
    if branches(input_block) != branches(pose_block):
        raise ValueError("docked PDBQT changed the torsion-tree connectivity")
    if "REMARK SMILES " in pose_block:
        pose_graph, pose_mapping = _pdbqt_smiles_map(pose_block)
        if Chem.MolToSmiles(pose_graph) != Chem.MolToSmiles(graph) or pose_mapping != mapping:
            raise ValueError("docked PDBQT changed its explicit chemical mapping")
    # The SMILES atom order is unchanged by H removal for ordinary Meeko output.
    graph_rows = [a.GetIdx() for a in graph.GetAtoms() if a.GetAtomicNum() != 1]
    conf = ref.GetConformer()
    verified = []
    for match in clean_graph.GetSubstructMatches(ref, uniquify=False, useChirality=True):
        serial_by_row = {a.GetIntProp("_source_row"): mapping[graph_rows[match[a.GetIdx()]]]
                         for a in ref.GetAtoms()}
        if all(tuple(round(float(v), 3) for v in conf.GetAtomPosition(a.GetIdx()))
               == input_records[serial_by_row[a.GetIntProp("_source_row")]][2]
               for a in ref.GetAtoms()):
            verified.append(serial_by_row)
    if len(verified) != 1:
        raise ValueError("PDBQT source correspondence is absent or ambiguous")
    coordinates = {row: pose_records[serial][2] for row, serial in verified[0].items()}
    pose = Chem.Mol(ref)
    for atom in pose.GetAtoms():
        pose.GetConformer().SetAtomPosition(atom.GetIdx(), coordinates[atom.GetIntProp("_source_row")])
    Chem.AssignStereochemistryFrom3D(pose)
    if not pose.HasSubstructMatch(ref, useChirality=True):
        raise ValueError("docked coordinates are incompatible with source stereochemistry")
    return coordinates


def _sdf_row_coordinates(source_mol, template_pdb: Path, complex_pdb: Path):
    """Resolve final ligand coordinates by the names written from source rows."""
    template = [ln for ln in template_pdb.read_text().splitlines()
                if ln.startswith(("ATOM", "HETATM")) and ln[76:78].strip() != "H"]
    rows = [a for a in source_mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(template) != len(rows):
        raise ValueError("ligand PDB and SDF have different heavy-atom counts")
    final = {}
    for ln in complex_pdb.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")) and ln[21:22] == "X" and ln[76:78].strip() != "H":
            key = (ln[12:16], ln[76:78])
            if key in final:
                raise ValueError("ambiguous ligand atom names in final complex")
            final[key] = tuple(float(ln[i:i + 8]) for i in (30, 38, 46))
    if len(final) != len(rows):
        raise ValueError("final complex changed the ligand atom set")
    result = {}
    for atom, line in zip(rows, template, strict=True):
        key = (line[12:16], line[76:78])
        if line[76:78].strip().upper() != atom.GetSymbol().upper() or key not in final:
            raise ValueError("final ligand identity differs from the source SDF")
        result[atom.GetIdx()] = final[key]
    return result


def _gnina_pose_block_to_pdb(
    pdbqt_block: str,
    out_pdb: Path,
    resname: str,
    *,
    chainid: str = "X",
    resseq: int = 1,
    reference_mol=None,
    reference_pdbqt: Path | None = None,
) -> None:
    """Convert a gnina MODEL block (PDBQT) into a PDB **with CONECT records**.

    With source provenance, verify Meeko's chemical graph and atom serials
    before transferring coordinates. Legacy calls without provenance route
    through ``obabel`` so the AutoDock atom-type column (`OA` / `HD`
    / `NA` / `CA`) is collapsed back to the proper element, and so the bond
    graph is recovered as CONECT lines (gnina's PDBQT carries TORSDOF /
    BRANCH topology but no explicit CONECT; PDB viewers without CONECT
    guess bonds by distance, which produces the "spaghetti" geometry that
    motivated this fix).

    After obabel emits a generic PDB, we rewrite ATOM → HETATM, force the
    resname / chainID / resSeq, and keep CONECT lines verbatim (the atom
    serials line up because obabel renumbers from 1 within a single
    MODEL).
    """

    if reference_mol is not None and reference_pdbqt is not None:
        from rdkit import Chem
        coords = _pdbqt_coordinates_by_source(reference_mol, reference_pdbqt.read_text(), pdbqt_block)
        native = Chem.Mol(reference_mol)
        for atom in native.GetAtoms():
            atom.SetIntProp("_source_row", atom.GetIdx())
        native = Chem.RemoveHs(native)
        conf = native.GetConformer()
        for atom in native.GetAtoms():
            conf.SetAtomPosition(atom.GetIdx(), coords[atom.GetIntProp("_source_row")])
        native = Chem.AddHs(native, addCoords=True)
        _rdkit_mol_to_pdb(native, out_pdb, resname=resname, chainid=chainid, resseq=resseq)
        return

    pdbqt_path = out_pdb.with_suffix(".gnina_input.pdbqt")
    raw_pdb_path = out_pdb.with_suffix(".obabel_raw.pdb")
    try:
        # obabel needs the MODEL/ENDMDL wrapper so it reads a single conformer.
        with open(pdbqt_path, "w") as f:
            if not pdbqt_block.lstrip().startswith("MODEL"):
                f.write("MODEL     1\n")
            f.write(pdbqt_block)
            if "ENDMDL" not in pdbqt_block:
                f.write("ENDMDL\n")
        cmd = ["obabel", str(pdbqt_path), "-O", str(raw_pdb_path)]
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode != 0 or not raw_pdb_path.exists():
            raise RuntimeError(
                f"obabel pdbqt→pdb failed: rc={proc.returncode}, "
                f"stderr={proc.stderr[-300:]}"
            )

        out_lines: list[str] = []
        for line in raw_pdb_path.read_text().splitlines(keepends=True):
            if line.startswith(("ATOM", "HETATM")):
                # Force HETATM; rewrite resname (col 18-20), chain (col 22),
                # resseq (col 23-26). Other columns (atom name, x/y/z,
                # element) are obabel-correct so we keep them.
                rewritten = "HETATM" + line[6:]
                # Pad if line is shorter than col 26.
                rewritten = rewritten.ljust(80)
                rewritten = (
                    rewritten[:17]
                    + f"{resname[:3]:<3s}"
                    + rewritten[20:21]
                    + chainid
                    + f"{resseq:>4d}"
                    + rewritten[26:]
                )
                out_lines.append(rewritten.rstrip() + "\n")
            elif line.startswith("CONECT"):
                out_lines.append(line)
        Path(out_pdb).write_text("MODEL     1\n" + "".join(out_lines) + "ENDMDL\n")
    finally:
        pdbqt_path.unlink(missing_ok=True)
        raw_pdb_path.unlink(missing_ok=True)


_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "H", "HA", "H1", "H2", "H3"})


def _heavy_xyz_from_pdb_text(
    pdb_text: str,
    *,
    chain_filter: set[str] | None = None,
    resname_filter: set[str] | None = None,
) -> list[tuple[float, float, float]]:
    """Return heavy-atom (x, y, z) tuples from a PDB text.

    ``chain_filter`` / ``resname_filter`` (if set) restrict the returned atoms.
    Hydrogens (element H, or atom-name starting with H) are skipped.
    """
    out: list[tuple[float, float, float]] = []
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        elem = line[76:78].strip().upper() or line[12:16].strip()[0:1].upper()
        if elem == "H":
            continue
        if line[12:16].strip().startswith("H"):
            continue
        if chain_filter is not None and line[21:22] not in chain_filter:
            continue
        if resname_filter is not None and line[17:20].strip() not in resname_filter:
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        out.append((x, y, z))
    return out


def _min_dist2_to_set(x: float, y: float, z: float,
                     points: list[tuple[float, float, float]]) -> float:
    """Return the squared min distance from (x, y, z) to any point in ``points``."""
    if not points:
        return float("inf")
    best = float("inf")
    for (px, py, pz) in points:
        d2 = (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2
        if d2 < best:
            best = d2
    return best


def _chain_renumber_pdb_lines(
    pdb_text: str,
    *,
    new_chain: str,
    serial_offset: int = 0,
    accept_record: callable = lambda line: True,
) -> tuple[list[str], int]:
    """Re-emit ATOM/HETATM lines with a new chain id + shifted serial.

    Returns ``(lines, max_serial_after_shift)``. Lines that don't pass
    ``accept_record`` are dropped. CONECT records are NOT processed here
    (the NEB UFF caller rebuilds CONECT from obabel bond perception).
    """
    out: list[str] = []
    max_serial = serial_offset
    for line in pdb_text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        if not accept_record(line):
            continue
        try:
            old_serial = int(line[6:11])
        except ValueError:
            continue
        new_serial = old_serial + serial_offset
        padded = line.ljust(80)
        rewritten = (
            padded[:6]
            + f"{new_serial:>5d}"
            + padded[11:21]
            + new_chain
            + padded[22:]
        )
        out.append(rewritten.rstrip() + "\n")
        if new_serial > max_serial:
            max_serial = new_serial
    return out, max_serial


def _chains_in_pdb(pdb_text: str) -> list[str]:
    """Return the ordered list of unique chain ids in a PDB text."""
    seen: list[str] = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            ch = line[21:22]
            if ch.strip() and ch not in seen:
                seen.append(ch)
    return seen


def _pick_free_chain(used: set[str]) -> str:
    """Return first ASCII chain id NOT in ``used``. Walks A-Z then a-z then 0-9."""
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789":
        if c not in used:
            return c
    raise RuntimeError("ran out of PDB chain ids")


def _build_chain_map(orig_chains: list[str], used: set[str]) -> dict[str, str]:
    """Remap every original chain to a fresh chain id disjoint from ``used``."""
    out: dict[str, str] = {}
    used = set(used)
    for c in orig_chains:
        new = _pick_free_chain(used)
        used.add(new)
        out[c] = new
    return out


def uff_relax_pair_neb(
    receptor_pdb: Path,
    r_pose_pdb: Path,
    p_pose_pdb: Path,
    atom_pairs: list[tuple[int, int]],
    non_reactive_pair_indices: list[int],
    out_r_complex_pdb: Path,
    out_p_complex_pdb: Path,
    *,
    pocket_center: tuple[float, float, float] | None = None,
    pocket_radius_aa: float = 8.0,
    outer_radius_aa: float | None = None,
    restrain_all_mcs: bool = True,
    ligand_resname: str = "UNL",
    max_iters: int = 300,
    spring_target_dist: float = 0.0,
    restraint_k: float = 1.0,
) -> tuple[Path, Path]:
    """NEB-like dual UFF relax of R/P endpoints with inter-state restraints.

    ``restraint_k`` (kcal/(mol·Å²)) records the requested spring constant
    for inter-state distance restraints. The current OpenBabel UFF backend
    hardcodes the per-constraint k=50000 in ``AddDistanceConstraint`` and
    ignores this value; protein side-chain twin restraint is benign because
    R/P start at identical coords. Ligand MCS-pair inter-state restraint is
    DISABLED on the OBabel backend for this reason — see commit history for
    2026-05-11 bond-compression incident on bezA / cqsB. RDKit-backed UFF
    refactor (planned next iteration) will honor restraint_k via
    ``ff.UFFAddDistanceConstraint(..., forceConstant=k)``.

    Builds a mega-PDB carrying two receptor copies (chain A = R, chain B = P)
    plus the two ligands (chain X = R, chain Y = P), then runs OpenBabel UFF
    with:

      - every protein backbone atom (chains A and B) fixed
      - distance constraints (target = ``spring_target_dist``) between:
          (a) every chain-A side-chain heavy atom and its chain-B twin
              (= "same residue, same atom name" → R/P side chains move
              together, the user's NEB analogue)
          (b) every "non-reactive" MCS atom pair listed in
              ``non_reactive_pair_indices`` (= R ligand atom in chain X
              and its P counterpart in chain Y → bond-graph-distant atoms
              stay aligned)

    Reactive-center MCS atoms (i.e., pairs NOT listed in
    ``non_reactive_pair_indices``) are intentionally left unrestrained
    so the bond-change region can move freely.

    Returns the two relaxed complex PDB paths. Falls back to a no-op
    copy when obabel UFF fails (no force-field parameters for some
    residue, mega-PDB too big, etc.).
    """
    try:
        from openbabel import openbabel as ob
    except ImportError:
        log.warning("uff_relax_pair_neb: openbabel not installed; skipping")
        out_r_complex_pdb.write_text(r_pose_pdb.read_text())
        out_p_complex_pdb.write_text(p_pose_pdb.read_text())
        return out_r_complex_pdb, out_p_complex_pdb

    receptor_text_full = receptor_pdb.read_text()
    r_pose_text = r_pose_pdb.read_text()
    p_pose_text = p_pose_pdb.read_text()

    # ------------------------------------------------------------------
    # Pocket extraction: residue is kept iff its closest heavy atom is within
    # ``outer_radius`` of ANY ligand heavy atom (R or P pose, union). Single
    # 3D ``pocket_center`` is not used for the distance basis — long ligands
    # (e.g. GPP, 14 Å end-to-end) get partially dropped if a single point is
    # used. ``pocket_center`` is retained only as a fallback when neither
    # pose PDB has ligand atoms (which should not happen in practice).
    # Within kept residues, atoms inside ``pocket_radius_aa`` of any ligand
    # heavy atom are FREE during UFF (= inner shell); atoms in
    # ``(pocket_radius_aa, outer_radius]`` act as FIXED boundary anchors.
    # ------------------------------------------------------------------
    outer_radius = outer_radius_aa if outer_radius_aa is not None else pocket_radius_aa + 4.0
    ligand_coords = (
        _heavy_xyz_from_pdb_text(r_pose_text)
        + _heavy_xyz_from_pdb_text(p_pose_text)
    )
    if not ligand_coords and pocket_center is not None:
        # Legacy fallback: synthesize a single-atom "ligand" at pocket_center.
        ligand_coords = [tuple(pocket_center)]
    if ligand_coords:
        kept_resids: set[tuple[str, int]] = set()
        outer_r2 = outer_radius * outer_radius
        for line in receptor_text_full.splitlines():
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            except ValueError:
                continue
            element = line[76:78].strip().upper() or line[12:16].strip()[0:1].upper()
            if element == "H":
                continue
            if _min_dist2_to_set(x, y, z, ligand_coords) < outer_r2:
                ch = line[21:22]
                try:
                    rs = int(line[22:26])
                except ValueError:
                    continue
                kept_resids.add((ch, rs))
        kept_lines: list[str] = []
        for line in receptor_text_full.splitlines(keepends=True):
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                kept_lines.append(line)
                continue
            try:
                rs = int(line[22:26])
            except ValueError:
                kept_lines.append(line)
                continue
            ch = line[21:22]
            if (ch, rs) in kept_resids:
                kept_lines.append(line)
        receptor_text = "".join(kept_lines)
        log.info(
            "uff_relax_pair_neb (extract): kept %d residues within %.1f Å of any ligand heavy "
            "atom (%d ligand atoms used); inner free radius = %.1f Å",
            len(kept_resids), outer_radius, len(ligand_coords), pocket_radius_aa,
        )
    else:
        receptor_text = receptor_text_full

    # Multi-chain receptor support: discover original chains, keep R-copy on
    # the originals, assign P-copy to a disjoint set of fresh chain ids, and
    # pick non-overlapping single chain ids for R/P ligands.
    orig_chains = _chains_in_pdb(receptor_text)
    used: set[str] = set(orig_chains)
    p_chain_map = _build_chain_map(orig_chains, used)
    used |= set(p_chain_map.values())
    r_lig_chain = _pick_free_chain(used)
    used.add(r_lig_chain)
    p_lig_chain = _pick_free_chain(used)
    used.add(p_lig_chain)

    def _rewrite_with_chain_map(
        text: str, chain_map: dict[str, str], serial_offset: int
    ) -> tuple[list[str], int]:
        out: list[str] = []
        max_serial = serial_offset
        for line in text.splitlines():
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            try:
                old_serial = int(line[6:11])
            except ValueError:
                continue
            new_serial = old_serial + serial_offset
            padded = line.ljust(80)
            new_ch = chain_map.get(padded[21:22], padded[21:22])
            rewritten = (
                padded[:6]
                + f"{new_serial:>5d}"
                + padded[11:21]
                + new_ch
                + padded[22:]
            )
            out.append(rewritten.rstrip() + "\n")
            if new_serial > max_serial:
                max_serial = new_serial
        return out, max_serial

    rec_A, max_A = _rewrite_with_chain_map(receptor_text, {c: c for c in orig_chains}, 0)
    rec_B, max_B = _rewrite_with_chain_map(receptor_text, p_chain_map, max_A)
    lig_X, max_X = _chain_renumber_pdb_lines(
        r_pose_text, new_chain=r_lig_chain, serial_offset=max_B,
        accept_record=lambda L: L.startswith(("ATOM", "HETATM")),
    )
    lig_Y, max_Y = _chain_renumber_pdb_lines(
        p_pose_text, new_chain=p_lig_chain, serial_offset=max_X,
        accept_record=lambda L: L.startswith(("ATOM", "HETATM")),
    )

    r_receptor_chains = set(orig_chains)
    p_receptor_chains = set(p_chain_map.values())

    mega_pdb = out_r_complex_pdb.with_suffix(".neb_mega.pdb")
    mega_pdb.write_text("".join(rec_A) + "TER\n" + "".join(rec_B) + "TER\n" + "".join(lig_X) + "TER\n" + "".join(lig_Y) + "END\n")

    obconv = ob.OBConversion()
    obconv.SetInAndOutFormats("pdb", "pdb")
    obmol = ob.OBMol()
    if not obconv.ReadFile(obmol, str(mega_pdb)):
        log.warning("uff_relax_pair_neb: obabel read failed on mega-PDB")
        out_r_complex_pdb.write_text(r_pose_pdb.read_text())
        out_p_complex_pdb.write_text(p_pose_pdb.read_text())
        return out_r_complex_pdb, out_p_complex_pdb

    # Map OBatom 1-based idx → (chain, resseq, atom_name, is_backbone)
    ob_meta: dict[int, tuple[str, int, str, bool]] = {}
    for ob_atom in ob.OBMolAtomIter(obmol):
        res = ob_atom.GetResidue()
        if res is None:
            continue
        chain = res.GetChain()
        rs = res.GetNum()
        name = res.GetAtomID(ob_atom).strip()
        is_bb = name in _BACKBONE_NAMES
        ob_meta[ob_atom.GetIdx()] = (chain, rs, name, is_bb)

    by_chain_key: dict[tuple[str, int, str], int] = {}
    for ob_idx, (chain, rs, name, _bb) in ob_meta.items():
        by_chain_key[(chain, rs, name)] = ob_idx

    # Residue-based classification within the extracted mega-PDB:
    #   - "inner residue" = residue with at least one heavy atom within
    #     pocket_radius_aa of pocket_center. Within an inner residue,
    #     BACKBONE atoms are fixed and SIDE-CHAIN atoms (+ side-chain Hs)
    #     are free. This matches the v2 semantics (full side-chain relax
    #     for pocket residues) without splitting a side chain across
    #     free / fixed atoms mid-residue.
    #   - "boundary residue" = a residue kept by the outer_radius cut-out
    #     but no atom inside the inner shell. Every atom is fixed (= acts
    #     as anchor for the inner shell against the cut-out boundary).
    #   - Atoms beyond outer_radius are not in the mega-PDB at all.
    inner_residue_keys: set[tuple[str, int]] = set()
    if ligand_coords:
        r_inner_2 = pocket_radius_aa * pocket_radius_aa
        for ob_atom in ob.OBMolAtomIter(obmol):
            res = ob_atom.GetResidue()
            if res is None or ob_atom.GetAtomicNum() == 1:
                continue
            if _min_dist2_to_set(ob_atom.GetX(), ob_atom.GetY(), ob_atom.GetZ(),
                                  ligand_coords) < r_inner_2:
                inner_residue_keys.add((res.GetChain(), res.GetNum()))

    fixed: list[int] = []
    for ob_idx, (chain, rs, name, is_bb) in ob_meta.items():
        in_receptor = chain in r_receptor_chains or chain in p_receptor_chains
        if not in_receptor:
            continue  # ligand atoms never fixed
        if (chain, rs) in inner_residue_keys:
            # Inner residue: keep backbone fixed, side chain free.
            if is_bb:
                fixed.append(ob_idx)
            continue
        # Boundary residue (kept by outer_radius but no atom in inner) →
        # every atom fixed.
        fixed.append(ob_idx)

    constraints = ob.OBFFConstraints()
    for idx in fixed:
        constraints.AddAtomConstraint(idx)

    # (a) Side-chain twin restraint: every pocket side-chain atom in the
    # R receptor paired with its (resseq, atom_name) twin in P receptor.
    r_chain_to_p_chain = p_chain_map  # original chain -> P-copy chain
    sc_restraints = 0
    for ob_idx, (chain, rs, name, is_bb) in ob_meta.items():
        if chain not in r_receptor_chains or is_bb:
            continue
        if (chain, rs) not in inner_residue_keys:
            continue
        p_chain = r_chain_to_p_chain.get(chain)
        if p_chain is None:
            continue
        twin = by_chain_key.get((p_chain, rs, name))
        if twin is None:
            continue
        constraints.AddDistanceConstraint(ob_idx, twin, spring_target_dist)
        sc_restraints += 1

    # (b) MCS-atom-pair restraint: every R-ligand atom ↔ P-ligand atom.
    # With ``restrain_all_mcs=True`` (default per 2026-05-11 user proposal),
    # we restrain every pair. With ``False``, only ``non_reactive_pair_indices``.
    sorted(
        [idx for idx, (ch, _rs, _n, _bb) in ob_meta.items() if ch == r_lig_chain
         and obmol.GetAtom(idx).GetAtomicNum() != 1]
    )
    sorted(
        [idx for idx, (ch, _rs, _n, _bb) in ob_meta.items() if ch == p_lig_chain
         and obmol.GetAtom(idx).GetAtomicNum() != 1]
    )
    # ligand inter-state harmonic restraint DISABLED:
    # OpenBabel's AddDistanceConstraint hard-codes spring k = 50000
    # kcal/(mol·Å²) and there is no per-constraint weight API. With 19+
    # ligand atom-pair springs at target dist = 0, the ligand bond network
    # gets crushed (atom pairs collapse to 0.3-0.8 Å apart during the SD
    # iterations) — verified 2026-05-11 across bezA / cqsB1 / cqsB2 / cqsB4.
    # The protein-side side-chain twin restraint stays (= R/P receptors
    # follow each other because they start at identical coords, so the
    # k=50000 spring is benign — twins drift only mildly during UFF).
    # mcs_rmsd_pocket now reports the natural Kabsch + UFF drift of P
    # vs the seed pose, which IS the "drift-as-signal" report the plan
    # asks for.
    mcs_restraints = 0

    ff = ob.OBForceField.FindForceField("UFF")
    if ff is None or not ff.Setup(obmol, constraints):
        log.warning("uff_relax_pair_neb: UFF setup failed")
        out_r_complex_pdb.write_text(r_pose_pdb.read_text())
        out_p_complex_pdb.write_text(p_pose_pdb.read_text())
        return out_r_complex_pdb, out_p_complex_pdb
    ff.SetConstraints(constraints)
    ff.ConjugateGradients(max_iters)
    energy = float(ff.Energy())
    ff.GetCoordinates(obmol)
    log.info(
        "uff_relax_pair_neb: %d fixed, %d sidechain-twin restraints, %d MCS-pair restraints, "
        "requested k=%.2f kcal/(mol·Å²) [openbabel backend hardcodes 50000 — see docstring], "
        "final E = %.1f",
        len(fixed), sc_restraints, mcs_restraints, restraint_k, energy,
    )

    # Split: write chain A + chain X = R complex, chain B + chain Y = P complex.
    sink = ob.OBConversion()
    sink.SetInAndOutFormats("pdb", "pdb")
    relaxed_pdb_str = sink.WriteString(obmol)

    def _split(out_pdb: Path, keep_chains: set[str], chain_rewrite: dict[str, str]) -> None:
        """Keep ATOM/HETATM/CONECT for ``keep_chains`` and rewrite chain ids.

        ``chain_rewrite`` maps original NEB chain -> output chain. Used to
        standardize the output PDBs onto "chain A = receptor / chain X =
        ligand" so downstream helpers (count_clashes,
        _ligand_heavy_xyz_from_complex) work without knowing about the
        NEB mega-PDB chain scheme.
        """
        kept_lines: list[str] = []
        kept_serials: set[int] = set()
        for line in relaxed_pdb_str.splitlines():
            if line.startswith(("ATOM", "HETATM")):
                ch = line[21:22]
                if ch not in keep_chains:
                    continue
                new_ch = chain_rewrite.get(ch, ch)
                padded = line.ljust(80)
                rewritten = padded[:21] + new_ch + padded[22:]
                kept_lines.append(rewritten.rstrip() + "\n")
                try:
                    kept_serials.add(int(line[6:11]))
                except ValueError:
                    pass
        for line in relaxed_pdb_str.splitlines():
            if line.startswith("CONECT"):
                ts = line.split()[1:]
                try:
                    serials = [int(t) for t in ts]
                except ValueError:
                    continue
                if all(s in kept_serials for s in serials):
                    kept_lines.append(line + "\n")
        out_pdb.write_text("".join(kept_lines) + "END\n")

    # Split: R complex keeps R-receptor chains (originals) + R-ligand chain.
    # P complex keeps P-receptor chains (rewritten back to originals) +
    # P-ligand chain → rename to a standardized layout for downstream.
    r_keep = set(orig_chains) | {r_lig_chain}
    r_rewrite = {c: c for c in orig_chains}
    r_rewrite[r_lig_chain] = "X"
    p_keep = set(p_chain_map.values()) | {p_lig_chain}
    p_rewrite = {p_chain_map[c]: c for c in orig_chains}  # reverse map
    p_rewrite[p_lig_chain] = "X"
    _split(out_r_complex_pdb, r_keep, r_rewrite)
    _split(out_p_complex_pdb, p_keep, p_rewrite)
    return out_r_complex_pdb, out_p_complex_pdb


def _aam_reactive_pair_indices(
    atom_pairs: list[tuple[int, int]],
    map_json_path: Path,
    *,
    radius: int = 2,
) -> tuple[list[int], list[int]]:
    """Classify atom_pairs into (non_reactive_indices, reactive_indices).

    For each AAM map_num in bond_changes (forming/breaking), both
    endpoints are reactive. Any MCS atom within ``radius`` bonds of a
    reactive atom is also "near reactive" and not restrained. Returns
    list of indices into ``atom_pairs``.

    Falls back to "everything non-reactive except literal bond endpoints"
    when graph-distance computation is unavailable.
    """
    import json as _json
    from rdkit import Chem

    try:
        data = _json.loads(Path(map_json_path).read_text())
    except (OSError, _json.JSONDecodeError):
        return list(range(len(atom_pairs))), []

    bond_changes = data.get("bond_changes", [])
    mapped_smiles = data.get("mapped_smiles", {})
    reactive_map_nums: set[int] = set()
    for bc in bond_changes:
        reactive_map_nums.update([int(bc["map_i"]), int(bc["map_j"])])

    if not reactive_map_nums:
        return list(range(len(atom_pairs))), []

    sides = list(mapped_smiles.keys())
    if not sides:
        return list(range(len(atom_pairs))), []

    # Walk graph distance on the R-side mapped SMILES Mol — both sides
    # share the same map_num topology near the reactive region.
    r_mol = Chem.MolFromSmiles(mapped_smiles[sides[0]])
    if r_mol is None:
        return list(range(len(atom_pairs))), []

    # Inline: BFS on heavy mol for graph distance.
    map_to_idx = {a.GetAtomMapNum(): a.GetIdx() for a in r_mol.GetAtoms() if a.GetAtomMapNum()}
    near_map_nums: set[int] = set(reactive_map_nums)
    frontier = list(reactive_map_nums)
    for _ in range(radius):
        next_frontier: list[int] = []
        for m in frontier:
            idx = map_to_idx.get(m)
            if idx is None:
                continue
            for nb in r_mol.GetAtomWithIdx(idx).GetNeighbors():
                nb_map = nb.GetAtomMapNum()
                if nb_map and nb_map not in near_map_nums:
                    near_map_nums.add(nb_map)
                    next_frontier.append(nb_map)
        frontier = next_frontier

    # Now identify which atom_pairs correspond to near-reactive map_nums.
    # We need: for each pair (r_sdf_row, p_sdf_row), figure out the map_num.
    # The aam_map_to_atom_pairs function iterates common map_nums in sorted
    # order, so pair index k corresponds to the k-th common map_num.
    from ..aam.mapping import atom_map_to_idx

    smi_a_mol = Chem.MolFromSmiles(mapped_smiles[sides[0]])
    smi_b_mol = Chem.MolFromSmiles(mapped_smiles[sides[1]]) if len(sides) > 1 else smi_a_mol
    if smi_a_mol is None or smi_b_mol is None:
        return list(range(len(atom_pairs))), []
    a_map = atom_map_to_idx(smi_a_mol)
    b_map = atom_map_to_idx(smi_b_mol)
    common = sorted(set(a_map) & set(b_map))

    non_reactive_indices: list[int] = []
    reactive_indices: list[int] = []
    # atom_pairs may be shorter than common due to bridge filtering, but the
    # ordering is preserved.
    for k, _pair in enumerate(atom_pairs):
        if k >= len(common):
            non_reactive_indices.append(k)
            continue
        m = common[k]
        if m in near_map_nums:
            reactive_indices.append(k)
        else:
            non_reactive_indices.append(k)
    return non_reactive_indices, reactive_indices


def uff_relax_pocket_complex(
    complex_pdb: Path,
    out_pdb: Path,
    *,
    max_iters: int = 300,
    ligand_chain: str = "X",
    pocket_radius_aa: float = 8.0,
    outer_radius_aa: float | None = None,
) -> Path:
    """OpenBabel UFF minimize on a full complex PDB with pocket-only relax.

    Pocket = residues with any heavy atom within ``outer_radius_aa`` of any
    ligand heavy atom (chain ``ligand_chain``). Within the pocket:

      - inner residues (any heavy atom < ``pocket_radius_aa`` of a ligand
        heavy atom): backbone fixed, side-chain free
      - shell residues (in the band ``[pocket_radius_aa, outer_radius_aa)``):
        every atom fixed (boundary anchor)
      - residues beyond ``outer_radius_aa`` from every ligand atom: every
        atom fixed (their coords cannot move, and removing them would break
        the OBabel topology so they remain in the molecule but are pinned)

    Ligand chain ``ligand_chain`` atoms are never fixed.

    Returns the relaxed PDB path. Falls back to returning the input PDB
    unchanged when UFF parameters cannot be assigned (= force field
    setup fails) so callers always get a usable file.
    """
    try:
        from openbabel import openbabel as ob
    except ImportError:
        log.warning("uff_relax_pocket: openbabel not installed; skipping")
        out_pdb.write_text(complex_pdb.read_text())
        return out_pdb

    obconv = ob.OBConversion()
    obconv.SetInAndOutFormats("pdb", "pdb")
    obmol = ob.OBMol()
    if not obconv.ReadFile(obmol, str(complex_pdb)):
        log.warning("uff_relax_pocket: obabel read failed on %s", complex_pdb)
        out_pdb.write_text(complex_pdb.read_text())
        return out_pdb

    outer_radius = outer_radius_aa if outer_radius_aa is not None else pocket_radius_aa + 4.0
    ligand_coords = _heavy_xyz_from_pdb_text(
        complex_pdb.read_text(), chain_filter={ligand_chain}
    )
    inner_r2 = pocket_radius_aa * pocket_radius_aa

    inner_resids: set[tuple[str, int]] = set()
    if ligand_coords:
        for ob_atom in ob.OBMolAtomIter(obmol):
            res = ob_atom.GetResidue()
            if res is None or ob_atom.GetAtomicNum() == 1:
                continue
            if res.GetChain() == ligand_chain:
                continue
            if _min_dist2_to_set(ob_atom.GetX(), ob_atom.GetY(), ob_atom.GetZ(),
                                  ligand_coords) < inner_r2:
                inner_resids.add((res.GetChain(), res.GetNum()))

    fixed_indices: list[int] = []
    for ob_atom in ob.OBMolAtomIter(obmol):
        res = ob_atom.GetResidue()
        if res is None:
            continue
        chain = res.GetChain()
        if chain == ligand_chain:
            continue  # ligand never fixed
        name = res.GetAtomID(ob_atom).strip()
        rs = res.GetNum()
        if not ligand_coords:
            # legacy: fix backbone everywhere when no ligand reference
            if name in _BACKBONE_NAMES:
                fixed_indices.append(ob_atom.GetIdx())
            continue
        # ligand_coords available: pocket classification
        if (chain, rs) in inner_resids:
            # inner: backbone fixed, side-chain free
            if name in _BACKBONE_NAMES:
                fixed_indices.append(ob_atom.GetIdx())
            continue
        # shell / outer: check whether any heavy atom of this residue is in
        # outer band — if yes, fix every atom (shell anchor); if no, also fix
        # (outer-outer, fully frozen).
        fixed_indices.append(ob_atom.GetIdx())

    ff = ob.OBForceField.FindForceField("UFF")
    if ff is None or not ff.Setup(obmol):
        log.warning("uff_relax_pocket: UFF setup failed on %s", complex_pdb)
        out_pdb.write_text(complex_pdb.read_text())
        return out_pdb
    for idx in fixed_indices:
        ff.SetFixAtom(idx)
    ff.ConjugateGradients(max_iters)
    energy = float(ff.Energy())
    ff.GetCoordinates(obmol)
    log.info(
        "uff_relax_pocket: %s, %d inner residues (ligand-atom basis, inner < %.1f Å, "
        "outer < %.1f Å), %d atoms fixed, %d max_iters, final E = %.1f kcal/mol",
        complex_pdb.name,
        len(inner_resids),
        pocket_radius_aa,
        outer_radius,
        len(fixed_indices),
        max_iters,
        energy,
    )

    if not obconv.WriteFile(obmol, str(out_pdb)):
        log.warning("uff_relax_pocket: obabel write failed; returning input")
        out_pdb.write_text(complex_pdb.read_text())
    return out_pdb


def uff_relax_ligand_with_mcs_fixed(
    mol,
    mcs_indices: list[int],
    *,
    max_iters: int = 200,
) -> tuple["Mol", float]:
    """UFF minimize ``mol`` with MCS atom indices ``mcs_indices`` held fixed.

    Returns ``(mol, residual_kcal)``. The residual is the post-relax UFF
    energy ratio (Minimize returns 0 on converge, 1 on iteration cap,
    -1 on error). Non-MCS atoms (= reaction-specific decorations + Hs)
    move to relieve clashes and angle strain introduced by the rigid
    Kabsch alignment, while MCS atoms stay anchored to the seed-pose
    coordinates so ``mcs_rmsd_pocket`` is preserved by construction.

    Falls back to a no-op when the ForceField cannot be built (e.g. UFF
    parameters missing for a transition-metal cofactor).
    """
    from rdkit.Chem import AllChem

    try:
        ff = AllChem.UFFGetMoleculeForceField(mol)
    except (RuntimeError, ValueError) as e:
        log.warning("uff_relax_ligand: UFF force field setup failed: %s", e)
        return mol, float("nan")
    if ff is None:
        log.warning("uff_relax_ligand: UFFGetMoleculeForceField returned None")
        return mol, float("nan")
    for idx in mcs_indices:
        ff.AddFixedPoint(int(idx))
    rc = ff.Minimize(maxIts=max_iters)
    energy = float(ff.CalcEnergy())
    log.info(
        "uff_relax_ligand: %d MCS atoms fixed, %d max_iters, rc=%d, energy=%.2f kcal/mol",
        len(mcs_indices),
        max_iters,
        rc,
        energy,
    )
    return mol, energy


def _rdkit_mol_to_pdb(
    mol,
    out_pdb: Path,
    *,
    resname: str,
    chainid: str = "X",
    resseq: int = 1,
) -> None:
    """Write an RDKit Mol to a PDB file with CONECT records, forcing the
    resname / chainID / resSeq on every emitted atom.

    Used to emit the ConstrainedEmbed pose for non-seed states (the docking
    flow uses gnina --score_only for affinity, but the geometry we ship is
    the embedded pose so MCS atoms stay anchored to the seed-state pocket
    frame instead of drifting via BFGS minimization).
    """
    from rdkit import Chem

    # RDKit's MolToPDBBlock emits proper CONECT for non-protein Mols.
    block = Chem.MolToPDBBlock(mol, flavor=4)  # flavor=4 keeps CONECT
    out_lines: list[str] = ["MODEL     1\n"]
    for line in block.splitlines(keepends=True):
        if line.startswith(("ATOM", "HETATM")):
            padded = line.ljust(80)
            rewritten = (
                "HETATM"
                + padded[6:17]
                + f"{resname[:3]:<3s}"
                + padded[20:21]
                + chainid
                + f"{resseq:>4d}"
                + padded[26:]
            )
            out_lines.append(rewritten.rstrip() + "\n")
        elif line.startswith("CONECT"):
            out_lines.append(line)
    out_lines.append("ENDMDL\n")
    Path(out_pdb).write_text("".join(out_lines))


def _ligand_heavy_xyz_from_complex(
    complex_pdb: Path, ligand_chain: str = "X"
) -> list[tuple[float, float, float]]:
    """Heavy-atom xyz list of the ligand chain only, in file order."""
    out: list[tuple[float, float, float]] = []
    with open(complex_pdb) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if line[21:22] != ligand_chain:
                continue
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:16].strip()[0:1].upper()
            if element == "H":
                continue
            try:
                out.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
            except ValueError:
                continue
    return out


def _heavy_xyz_from_pdb(pdb_path: Path) -> list[tuple[float, float, float]]:
    """Heavy-atom xyz list from a single-MODEL PDB, in file order."""
    out: list[tuple[float, float, float]] = []
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            element = line[76:78].strip().upper()
            if not element:
                element = line[12:16].strip()[0:1].upper()
            if element == "H":
                continue
            try:
                out.append(
                    (float(line[30:38]), float(line[38:46]), float(line[46:54]))
                )
            except ValueError:
                continue
    return out
