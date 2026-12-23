"""Complexes of all states for one reacting molecule per state.

gnina docks the seed state. Every other state is laid on the pose through the
atoms that the atom map has in common, scored without moving it, and merged
with its receptor. Nothing pulls the states together afterwards: the RMSD of
the common atoms (``mcs_rmsd_pocket``) is reported, and tells how well the
other state fits in the same place.

Molecules that do not react (``byproducts``) are part of the receptor. States
with several molecules are built by `docking.assembly`.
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
    # with a relaxation: whether UFF could be used for each state
    relaxed_by_state: dict[str, bool] = field(default_factory=dict)
    # with the tether search: distance of the two reacting atoms
    reactive_distance_by_state: dict[str, float] = field(default_factory=dict)
    cofactor_chain_by_state: dict[str, str] = field(default_factory=dict)

    def record(self) -> dict:
        out = {
            "seed_state": self.seed_state,
            "affinity_by_state": self.affinity_by_state,
            "mcs_rmsd_pocket": self.mcs_rmsd_pocket,
            "mcs_rmsd_intrinsic": self.mcs_rmsd_intrinsic,
            "clash_count": self.clash_count,
            "status": self.status,
            "complex_pdb_by_state": {s: str(p) for s, p in self.complex_pdb_by_state.items()},
            "total_score": score_total(self.affinity_by_state),
        }
        if self.relaxed_by_state:
            out["relaxed"] = self.relaxed_by_state
        if self.reactive_distance_by_state:
            out["reactive_distance_aa"] = self.reactive_distance_by_state
        return out


@dataclass(frozen=True)
class CoupledResult:
    """``run_coupled`` return value."""

    case: str
    states: list[str]
    candidates: list[CoupledCandidate]  # sorted: best first
    final_candidate: CoupledCandidate | None
    summary_json: Path
    ligand_chain: str = "X"
    failed: list[str] = field(default_factory=list)      # poses that gave no candidate, with the reason

    @classmethod
    def write(cls, spec: "CoupledRunSpec", candidates: list[CoupledCandidate], chain: str, *, order: str,
              failed: list[str] = ()) -> "CoupledResult":
        """Write ``summary.json`` and the ``final_candidate_<state>_complex.pdb`` of the first candidate."""
        final = candidates[0] if candidates else None
        summary_path = spec.out_dir / "summary.json"
        summary_path.write_text(json.dumps({
            "status": "success" if final else "no_candidates",
            "case": spec.case,
            "states": spec.states,
            "seed_state": spec.seed_state,
            "ligand_chain": chain,
            "candidate_order": order,
            "candidates": [{"rank": i, **c.record()} for i, c in enumerate(candidates, start=1)],
            "final_candidate": final and final.record(),
            "failed": list(failed),
        }, indent=2) + "\n")
        for state, path in (final.complex_pdb_by_state if final else {}).items():
            shutil.copyfile(path, spec.out_dir / f"final_candidate_{state}_complex.pdb")
        return cls(spec.case, spec.states, candidates, final, summary_path, chain, list(failed))


# ---------------------------------------------------------------------------
# Atom map numbers -> rows of the SDF files
# ---------------------------------------------------------------------------


def molecule_in_smiles(smiles: str, mol, label: str):
    """The molecule of a (multi-molecule) mapped SMILES that ``mol`` is."""
    from rdkit import Chem

    whole = Chem.MolFromSmiles(smiles)
    if whole is None:
        raise ValueError(f"cannot parse the mapped SMILES {smiles}")
    parts = Chem.GetMolFrags(whole, asMols=True)
    if len(parts) == 1:
        return whole
    heavy = Chem.RemoveHs(mol)
    fits = [p for p in parts if p.GetNumAtoms() == heavy.GetNumAtoms() and heavy.HasSubstructMatch(p)]
    if len(fits) != 1:
        raise ValueError(f"{label} is {'not a molecule' if not fits else 'several molecules'} of the mapped SMILES "
                         f"{smiles}; list every molecule under `states:`")
    return fits[0]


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

    ``other_mol`` is the molecule of the state to place. The core has the atoms
    listed in ``atom_pairs[:][1]``, at the positions of the seed pose.

    Returns ``(core, filtered_pairs, filtered_seed_coords)``. If the reaction
    breaks the common atoms into several pieces, the largest piece is kept.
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
        largest_new = max(frags, key=len)
        largest_old = {new_to_old[i] for i in largest_new}
        log.warning(
            "the common atoms form %d pieces; the largest (%d atoms) places the molecule, "
            "%d atoms of the others are not used",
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

    # the copy still has the conformer of the SDF, and GetConformer() would return that one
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
    """Place ``state_mol`` so that its common atoms best fit ``seed_pair_xyz``.

    With ``atom_pairs`` and ``seed_pair_xyz`` the whole molecule is moved as a
    rigid body (least-squares fit), so its bond lengths and angles stay intact.
    Without them RDKit's ``ConstrainedEmbed`` is used on ``core``.

    ``state_mol`` must be one molecule with explicit hydrogens.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    if len(Chem.GetMolFrags(state_mol)) > 1:
        raise ValueError(
            "constrained_embed: the state has several molecules; list them in the YAML instead"
        )
    if Chem.AddHs(state_mol).GetNumAtoms() != state_mol.GetNumAtoms():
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
        if len(atom_pairs) == 1:
            rot = np.eye(3)
            log.warning("only one common atom: its place is kept, the orientation is not determined")
        elif len(atom_pairs) == 2:
            # one direction is known: turn it by the smallest angle; the turn around it stays as it is
            a = (p_mcs[1] - p_mcs[0]) / np.linalg.norm(p_mcs[1] - p_mcs[0])
            b = (s_mcs[1] - s_mcs[0]) / np.linalg.norm(s_mcs[1] - s_mcs[0])
            v, c = np.cross(a, b), float(a @ b)
            if c < -0.999999:
                axis = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
                axis /= np.linalg.norm(axis)
                rot = 2 * np.outer(axis, axis) - np.eye(3)
            else:
                k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                rot = np.eye(3) + k + k @ k / (1 + c)
            log.warning("only two common atoms: the turn around their axis is not determined")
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
        # The common atoms are not snapped to the seed positions: that would force the bond lengths
        # and angles of the other state on them. The remaining RMSD is reported.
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
# Molecules that do not react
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

    from ..validation.structure_io import read_as_pdb_text
    from .merge import free_chain, last_serial, receptor_records

    text = read_as_pdb_text(receptor_pdb)
    receptor_lines = receptor_records(text)
    max_serial = last_serial(receptor_lines)
    chain_id = free_chain([text], prefer=chain_id, avoid="X")
    next_resseq = start_resseq if start_resseq is not None else 1
    new_lines: list[str] = []
    serial = max_serial + 1
    for sdf in byproduct_sdfs:
        mol = Chem.SDMolSupplier(str(sdf), removeHs=False)[0]
        if mol is None or mol.GetNumConformers() == 0 or not mol.GetConformer().Is3D():
            raise ValueError(f"{sdf} has no 3D structure; a molecule that stays in the receptor needs its position")
        given = mol.GetProp("ATOM_NAMES").split() if mol.HasProp("ATOM_NAMES") else []
        if len(given) == mol.GetNumAtoms():
            for atom, name in zip(mol.GetAtoms(), given):
                atom.SetProp("name", name if name != "-" else "")
        mol = Chem.RemoveHs(mol)
        names = [a.GetProp("name") if a.HasProp("name") else "" for a in mol.GetAtoms()]
        resname = mol.GetProp("RESNAME") if mol.HasProp("RESNAME") else sdf.stem[:3].upper() or "BPR"
        if serial + mol.GetNumAtoms() - 1 > 99999 or next_resseq > 9999:
            raise ValueError("merge_static_byproducts: PDB serial/residue field overflow")
        offset = serial - 1
        for line in Chem.MolToPDBBlock(mol, flavor=4).splitlines():
            if line.startswith(("ATOM", "HETATM")):
                padded = line.ljust(80)
                name = names[int(line[6:11]) - 1]
                if name:
                    wide = len(padded[76:78].strip()) == 2 or len(name) == 4
                    padded = padded[:12] + (f"{name:<4s}" if wide else f" {name:<3s}") + padded[16:]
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
    """Sum of the affinities of all states."""
    return float(sum(affinity_by_state.values()))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoupledRunSpec:
    """Inputs of one ``run_coupled`` call; `docking.build` fills them from the YAML."""

    case: str
    states: list[str]               # e.g. ["R", "P"] (3-state: ["R", "IM", "P"])
    seed_state: str                  # the state that is docked; the others are placed from it
    state_sdf: dict[str, Path]       # state -> ligand SDF (one molecule)
    state_aam_smiles_mol: dict[str, object]  # state -> AAM-tagged RDKit Mol
    receptor_pdb: Path
    pocket_center: tuple[float, float, float]
    pocket_size: tuple[float, float, float]
    out_dir: Path
    top_seed: int = DEFAULT_COUPLED_TOP_SEED
    num_modes: int = DEFAULT_GNINA_NUM_MODES
    exhaustiveness: int = DEFAULT_GNINA_EXHAUSTIVENESS
    cpu: int = 4
    seed: int = 42
    ligand_resname: str = "UNL"
    symmetry_strategy: str = "auto"
    relax: bool = False                  # UFF relaxation of the ligand and the side chains around it
    relax_inner_radius_aa: float = 8.0   # side chains with an atom this close to the ligand are free
    relax_outer_radius_aa: float = 12.0  # residues farther away are not part of the relaxation
    ligand_chain: str = "X"
    # One receptor per state instead of receptor_pdb. They must be superposed.
    receptor_pdb_by_state: dict[str, Path] | None = None
    map_json_path: Path | None = None
    # Molecules that do not react and are not in the receptor file; they are added to it.
    byproduct_sdfs_by_state: dict[str, list[Path]] = field(default_factory=dict)
    # "default": fewest clashes, then smallest RMSD of the common atoms, then affinity.
    # "reactive_distance": shortest distances of the bonds that form or break first.
    pose_selector: str = "default"
    bias_grid: object | None = None      # docking.grid_bias.BiasGridSpec
    multipass: object | None = None      # docking.multipass_seed.MultipassSpec


def prepare_receptors(
    states: list[str],
    receptor_by_state: dict[str, Path],
    byproducts_by_state: dict[str, list[Path]],
    out_dir: Path,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """``receptor_<state>.pdb`` (with the added molecules) and its PDBQT for gnina."""
    from ..validation.structure_io import read_as_pdb_text, require_single_model
    from .receptor_prep import receptor_pdb_to_pdbqt

    pdb, pdbqt = {}, {}
    for state in states:
        pdb[state] = out_dir / f"receptor_{state}.pdb"
        text = read_as_pdb_text(receptor_by_state[state])       # PDB or mmCIF
        require_single_model(text, str(receptor_by_state[state]))
        pdb[state].write_text(text)
        if byproducts_by_state.get(state):
            merge_static_byproducts(pdb[state], byproducts_by_state[state], pdb[state])
        pdbqt[state] = out_dir / f"receptor_{state}.pdbqt"
        receptor_pdb_to_pdbqt(pdb[state], pdbqt[state], strip=False)
    return pdb, pdbqt


def component_record(mol, mapped, complex_pdb: Path, chain: str, label: str) -> dict:
    """One placed molecule: residue, SMILES, and atom names with their map numbers."""
    from rdkit import Chem

    from ..aam.mapping import bridge_smiles_to_sdf

    lines = [ln for ln in Path(complex_pdb).read_text().splitlines()
             if ln.startswith("HETATM") and ln[21:22] == chain and ln[76:78].strip() != "H"]
    rows = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    name = {row: ln[12:16].strip() for row, ln in zip(rows, lines, strict=True)}
    try:
        row_of = bridge_smiles_to_sdf(mapped, mol)
    except ValueError:
        row_of = {}             # a molecule that the mapped SMILES does not contain
    atoms = sorted((mapped.GetAtomWithIdx(i).GetAtomMapNum(), name[row]) for i, row in row_of.items()
                   if mapped.GetAtomWithIdx(i).GetAtomMapNum())
    smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    return {"residue": f"{chain}:{int(lines[0][22:26])}", "resname": lines[0][17:20].strip(),
            "smiles": smiles, "mapped_smiles": Chem.MolToSmiles(Chem.RemoveHs(mapped)) if atoms else smiles,
            "source": label, "part_of_protein": False,
            "atoms": [{"name": n, "map": m} for m, n in atoms]}


def set_aside_previous_results(out_dir: Path, patterns: tuple[str, ...]) -> None:
    """Move the results of an earlier build away, so that they cannot pass for this one."""
    from uuid import uuid4

    previous = [p for pattern in patterns for p in out_dir.glob(pattern)]
    if previous:
        archive = out_dir / "previous_results" / uuid4().hex
        archive.mkdir(parents=True)
        for old in previous:
            old.rename(archive / old.name)


def _multipass_order_key(idx_and_c):
    """Rank key that keeps the given order; only clashes move a candidate down."""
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
    :func:`pairzyme.docking.gnina.run_gnina`. Unit tests inject a fake.
    An exhausted candidate set returns a diagnostic result with
    ``final_candidate=None``; callers must not treat it as a successful build.
    """

    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .meeko_prep import write_mol_pdbqt
    from .merge import free_chain, merge_receptor_and_top_pose

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    spec.out_dir.mkdir(parents=True, exist_ok=True)
    set_aside_previous_results(spec.out_dir, (
        "final_candidate_*_complex.pdb", "score_*_top*.pdbqt", "dock_*_seed.pdbqt", "complex_*_top*.pdb", "summary.json"))
    if spec.relax:
        openbabel_module()          # say now, and not after the docking, that it is missing

    # 1) receptors
    receptors = spec.receptor_pdb_by_state or {state: spec.receptor_pdb for state in spec.states}
    per_state_receptor_pdb, per_state_receptor_pdbqt = prepare_receptors(
        spec.states, receptors, spec.byproduct_sdfs_by_state, spec.out_dir)
    chain = free_chain([p.read_text() for p in per_state_receptor_pdb.values()], prefer=spec.ligand_chain)
    if chain != spec.ligand_chain:
        log.warning("the receptor has a chain %s; the ligand is written as chain %s", spec.ligand_chain, chain)

    # 2) Dock the seed state to get the anchor pose.
    seed_state = spec.seed_state
    seed_lig_pdbqt = spec.out_dir / f"ligand_{seed_state}_seed.pdbqt"
    seed_mol = _read_sdf_explicit_h(spec.state_sdf[seed_state])
    write_mol_pdbqt(seed_mol, seed_lig_pdbqt)
    seed_out = spec.out_dir / f"dock_{seed_state}_seed.pdbqt"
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
    multipass_active = spec.multipass is not None and spec.multipass.enabled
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
            side=seed_state,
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

    # 3) Every kept pose of the seed state gives one candidate.
    candidates: list[CoupledCandidate] = []
    failed: list[str] = []
    for top_idx in range(min(spec.top_seed, len(seed_poses))):
        seed_pose = seed_poses[top_idx]
        seed_pose_pdb = spec.out_dir / f"seed_{seed_state}_top{top_idx + 1}.pdb"
        _gnina_pose_block_to_pdb(
            seed_pose.pdbqt_block, seed_pose_pdb, spec.ligand_resname,
            reference_mol=seed_mol, reference_pdbqt=seed_lig_pdbqt, chainid=chain,
        )
        # Build merged complex PDB for the seed pose.
        seed_complex_pdb = spec.out_dir / f"complex_{seed_state}_top{top_idx + 1}.pdb"
        merge_receptor_and_top_pose(
            per_state_receptor_pdb[seed_state], seed_pose_pdb, seed_complex_pdb, spec.ligand_resname, chain
        )
        relaxed_states: dict[str, bool] = {}

        def relaxed(state: str, path: Path) -> Path:
            if not spec.relax:
                return path
            out = path.with_name(path.stem + "_relaxed.pdb")
            if state != seed_state:
                # start from the side chains of the seed state, so that the pockets do not differ without a reason
                copy_moved_atoms(seed_docked_pdb, seed_complex_pdb, path, chain)
            relaxed_states[state] = uff_relax_complex(
                path, out, ligand_chain=chain,
                inner_radius_aa=spec.relax_inner_radius_aa, outer_radius_aa=spec.relax_outer_radius_aa)
            return out
        seed_xyz = _sdf_row_coordinates(seed_mol, seed_pose_pdb, seed_pose_pdb, chain)
        seed_docked_pdb = seed_complex_pdb
        seed_complex_pdb = relaxed(seed_state, seed_docked_pdb)

        affinity_by_state: dict[str, float] = {seed_state: seed_pose.affinity}
        mcs_rmsd_pocket: dict[str, float] = {seed_state: 0.0}
        mcs_rmsd_intrinsic_d: dict[str, float] = {seed_state: 0.0}
        clash_by_state: dict[str, int] = {
            seed_state: count_clashes(seed_complex_pdb, ligand_chain_id=chain)
        }
        complex_by_state: dict[str, Path] = {seed_state: seed_complex_pdb}

        # Place every other state on the common atoms of the seed pose, then score it.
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
                # Relax the atoms that are not common to both states; the common ones stay in place.
                mcs_p_indices = [pb for _, pb in pairs]
                embedded, _uff_energy = uff_relax_ligand_with_mcs_fixed(
                    embedded, mcs_p_indices
                )
                # Score without minimization, which could move this state to another part of the pocket.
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
                # The complex takes the placed molecule, not gnina's output, so its bonds are kept.
                other_pose_pdb = (
                    spec.out_dir / f"refined_{other}_top{top_idx + 1}.pdb"
                )
                _rdkit_mol_to_pdb(
                    embedded,
                    other_pose_pdb,
                    resname=spec.ligand_resname,
                    chainid=chain,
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
                    chain,
                )
                other_complex_pdb = relaxed(other, other_complex_pdb)
                # the relaxed complex, if any, gives the RMSD and the clashes
                final_seed_xyz = _sdf_row_coordinates(seed_mol, seed_pose_pdb, seed_complex_pdb, chain)
                other_xyz = _sdf_row_coordinates(other_mol, other_pose_pdb, other_complex_pdb, chain)
                seed_pair = [final_seed_xyz[pa] for pa, _ in pairs]
                other_pair = [other_xyz[pb] for _, pb in pairs]
                affinity_by_state[other] = other_top_affinity
                mcs_rmsd_pocket[other] = mcs_rmsd_pocket_frame(seed_pair, other_pair)
                mcs_rmsd_intrinsic_d[other] = mcs_rmsd_intrinsic(seed_pair, other_pair)
                clash_by_state[other] = count_clashes(other_complex_pdb, ligand_chain_id=chain)
                complex_by_state[other] = other_complex_pdb
            except (ValueError, RuntimeError) as e:
                log.warning("pose %d, state %s: %s", top_idx + 1, other, e)
                failed.append(f"pose {top_idx + 1}, state {other}: {e}")
                ok = False
                break

        if not ok:
            continue

        # the candidate is as good as its worst state, the seed state included
        worst_state = max(spec.states, key=lambda s: (clash_by_state.get(s, 0), mcs_rmsd_pocket.get(s, 0.0)))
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
                relaxed_by_state=relaxed_states,
            )
        )

    # 4) Rank: fewest clashes, then smallest RMSD of the common atoms, then the sum of the affinities.
    # With pose_selector "reactive_distance" the distances of the reacting atoms come first, but only
    # if they differ by more than 1 A between the candidates; smaller differences only break ties.
    reactive_d_by_candidate: dict[int, float] = {}
    reactive_d_guard_gap = 1.0
    if spec.pose_selector == "reactive_distance" and spec.map_json_path is not None:
        from .reactive_distance import compute_reactive_distance
        import math as _math
        for c_idx, c in enumerate(candidates):
            total = 0.0
            n_states = 0
            for state, pdb in c.complex_pdb_by_state.items():
                try:
                    rd = compute_reactive_distance(
                        pdb, spec.map_json_path, state, ligand_chain=chain,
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

    # Several gnina runs: the poses already are in the order of affinity and reactive distance. Keep it.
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
    return CoupledResult.write(spec, candidates, chain, order=(
        "multipass_combined_score" if preserve_multipass_order else spec.pose_selector), failed=failed)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _read_sdf_explicit_h(sdf_path: Path):
    """Read the one molecule of ``sdf_path`` and return it with explicit Hs.

    A state with several molecules is a list of SDF files and is built by
    ``docking/assembly.py``; no molecule of an SDF is dropped here.
    """
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    if not len(suppl) or suppl[0] is None:
        raise ValueError(f"_read_sdf_explicit_h: cannot read {sdf_path}")
    mol = suppl[0]
    if len(suppl) > 1 or len(Chem.GetMolFrags(mol)) > 1:
        raise ValueError(f"{sdf_path} holds several molecules; write one SDF per molecule and list "
                         "them under the state")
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


def _sdf_row_coordinates(source_mol, template_pdb: Path, complex_pdb: Path, ligand_chain: str = "X"):
    """Resolve final ligand coordinates by the names written from source rows."""
    template = [ln for ln in template_pdb.read_text().splitlines()
                if ln.startswith(("ATOM", "HETATM")) and ln[76:78].strip() != "H"]
    rows = [a for a in source_mol.GetAtoms() if a.GetAtomicNum() != 1]
    if len(template) != len(rows):
        raise ValueError("ligand PDB and SDF have different heavy-atom counts")
    final = {}
    for ln in complex_pdb.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")) and ln[21:22] == ligand_chain and ln[76:78].strip() != "H":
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
        from .gnina import obabel

        cmd = [obabel(), str(pdbqt_path), "-O", str(raw_pdb_path)]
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


def openbabel_module():
    """The Open Babel Python module, which the relaxation with UFF needs."""
    try:
        from openbabel import openbabel
    except ImportError as exc:
        raise RuntimeError("the relaxation (--relax) needs the Python module of Open Babel; install it with "
                           "`conda install -c conda-forge openbabel`") from exc
    return openbabel


def copy_moved_atoms(before: Path, after: Path, target: Path, ligand_chain: str) -> None:
    """Give ``target`` the new positions of the receptor atoms that it has in common with ``before``."""
    def lines(path):
        return [ln for ln in Path(path).read_text().splitlines() if ln.startswith(("ATOM  ", "HETATM"))]
    moved = {(a[12:27], a[30:54]): b[30:54] for a, b in zip(lines(before), lines(after), strict=True)
             if a[21:22] != ligand_chain and a[30:54] != b[30:54]}
    out = []
    for ln in Path(target).read_text().splitlines():
        new = moved.get((ln[12:27], ln[30:54])) if ln.startswith(("ATOM  ", "HETATM")) else None
        out.append(ln[:30] + new + ln[54:] if new else ln)
    Path(target).write_text("\n".join(out) + "\n")


def uff_relax_complex(
    complex_pdb: Path,
    out_pdb: Path,
    *,
    ligand_chain: str = "X",
    inner_radius_aa: float = 8.0,
    outer_radius_aa: float = 12.0,
    max_iters: int = 300,
) -> bool:
    """Relax the ligand and the side chains around it with UFF (Open Babel).

    The residues within ``outer_radius_aa`` of the ligand are minimized. Free are
    the ligand and the side chains with an atom within ``inner_radius_aa`` of it;
    the backbone, cofactors, metals and the outer shell are fixed.

    Only coordinates change: they are written back into a copy of the complex,
    which keeps every residue, bond and record. Returns False, with an unchanged
    copy, if UFF cannot be set up.
    """
    import numpy as np

    ob = openbabel_module()
    text = Path(complex_pdb).read_text().splitlines()

    def is_atom(ln):
        return ln.startswith(("ATOM  ", "HETATM"))

    def xyz(ln):
        return float(ln[30:38]), float(ln[38:46]), float(ln[46:54])

    def is_hydrogen(ln):
        return (ln[76:78].strip() or ln[12:16].strip().lstrip("0123456789")[:1]).upper() in {"H", "D"}

    def unchanged(why: str) -> bool:
        log.warning("%s; %s is not relaxed", why, Path(complex_pdb).name)
        Path(out_pdb).write_text(Path(complex_pdb).read_text())
        return False
    ligand = np.array([xyz(ln) for ln in text if is_atom(ln) and ln[21:22] == ligand_chain and not is_hydrogen(ln)])
    if not len(ligand):
        raise ValueError(f"no ligand on chain {ligand_chain!r} in {complex_pdb}")
    reach: dict[str, float] = {}
    for ln in text:
        if is_atom(ln) and not is_hydrogen(ln):
            d = float(np.linalg.norm(ligand - np.array(xyz(ln)), axis=1).min())
            reach[ln[17:27]] = min(d, reach.get(ln[17:27], d))
    # the pocket as a PDB of its own, with every residue under its own number
    rows, lines, fixed, new_serial = [], [], [], {}
    number, previous = 0, None
    for n, ln in enumerate(text):
        if not is_atom(ln) or reach.get(ln[17:27], float("inf")) > outer_radius_aa:
            continue
        if ln[17:27] != previous:
            previous, number = ln[17:27], number + 1
        rows.append(n)
        new_serial[int(ln[6:11])] = len(rows)
        padded = ln.ljust(80)
        lines.append(f"{padded[:6]}{len(rows):5d}{padded[11:16]} {padded[17:20]} A{number:4d} {padded[27:]}")
        if ln[21:22] != ligand_chain and (ln[12:16].strip() in _BACKBONE_NAMES or ln.startswith("HETATM")
                                          or reach[ln[17:27]] >= inner_radius_aa):
            fixed.append(len(rows))
    conect = []
    for ln in text:
        if ln.startswith("CONECT"):
            serials = [new_serial.get(int(ln[i:i + 5])) for i in range(6, len(ln.rstrip()), 5) if ln[i:i + 5].strip()]
            if serials and serials[0] and any(serials[1:]):
                conect.append("CONECT" + "".join(f"{x:5d}" for x in serials if x))
    conversion, mol = ob.OBConversion(), ob.OBMol()
    conversion.SetInFormat("pdb")
    if not conversion.ReadString(mol, "\n".join([*lines, "TER", *conect, "END"]) + "\n") or mol.NumAtoms() != len(rows):
        return unchanged("Open Babel could not read the pocket")
    constraints = ob.OBFFConstraints()
    for i in fixed:
        constraints.AddAtomConstraint(i)
    force_field = ob.OBForceField.FindForceField("UFF")
    if force_field is None or not force_field.Setup(mol, constraints):
        return unchanged("UFF has no parameters for the pocket")
    force_field.SetConstraints(constraints)
    force_field.ConjugateGradients(max_iters)
    force_field.GetCoordinates(mol)
    for i, n in enumerate(rows, start=1):
        atom, ln = mol.GetAtom(i), text[n]
        text[n] = f"{ln[:30]}{atom.GetX():8.3f}{atom.GetY():8.3f}{atom.GetZ():8.3f}{ln[54:]}"
    Path(out_pdb).write_text("\n".join(text) + "\n")
    log.info("%s: %d atoms relaxed with UFF, %d fixed", Path(complex_pdb).name, len(rows) - len(fixed), len(fixed))
    return True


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
