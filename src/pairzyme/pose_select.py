"""Pick one docked pose by reactive geometry and write it as a receptor complex.

Two pieces used between ``build`` and ``validate``:

* :func:`smiles_bonds` assigns ligand bonds (with bond orders) by matching the
  SMILES graph onto the atoms, so close non-bonded pairs (e.g. the two P of a
  diphosphate, 2.7-2.8 A apart) are never written as bonds.
* :func:`scan_poses` / :func:`write_complex` measure every multiseed pose
  (reactive distance, optional attack angle, score, clearance from the protein)
  and write the chosen pose with hydrogens and CONECT records.
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D
from scipy.optimize import linear_sum_assignment

from .validation.structure_check import covalent_radius
from .validation.structure_io import atom_serial, conect_line, encode_pdb_number


class BondAssignError(ValueError):
    """The SMILES graph could not be matched onto the atom coordinates."""


def _finish(rw: Chem.RWMol) -> Chem.Mol:
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(m)
    return m


def _candidate_graph(elems: list[str], xyz: np.ndarray, multiplier: float,
                     recorded: set[tuple[int, int]] | None = None) -> Chem.Mol:
    """Bonds between close atoms, or the recorded ones."""
    rw = Chem.RWMol()
    for el in elems:
        a = Chem.Atom(el.capitalize() if len(el) > 1 else el)
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    for i in range(len(elems)):
        for j in range(i + 1, len(elems)):
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if ((i, j) in recorded if recorded
                    else 0.4 < d < (covalent_radius(elems[i]) + covalent_radius(elems[j])) * multiplier):
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    return _finish(rw)


def _plain_template(mol: Chem.Mol) -> Chem.Mol:
    rw = Chem.RWMol()
    for a in mol.GetAtoms():
        b = Chem.Atom(a.GetAtomicNum())
        b.SetNoImplicit(True)
        rw.AddAtom(b)
    for b in mol.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return _finish(rw)


def smiles_bonds(
    elems: list[str], xyz: np.ndarray, smiles: str, multiplier: float = 1.30,
) -> list[tuple[int, int, int]]:
    """Return ``(i, j, order)`` bonds for atoms ``elems``/``xyz`` from ``smiles``."""
    return smiles_graph(elems, xyz, smiles, multiplier)[0]


def smiles_graph(
    elems: list[str], xyz: np.ndarray, smiles: str, multiplier: float = 1.30,
) -> tuple[list[tuple[int, int, int]], dict[int, int]]:
    """Return ``(bonds, charges)`` for atoms ``elems``/``xyz`` from ``smiles``.

    ``bonds`` are ``(i, j, order)``, with the orders of the Kekule form of the
    SMILES; ``charges`` maps an atom index to its nonzero formal charge. See
    :func:`match_smiles` for the matching. Each H is bonded to its nearest
    heavy atom.
    """
    ref, match = match_smiles(elems, xyz, smiles, multiplier)
    bonds = []
    for b in ref.GetBonds():
        i, j = match[b.GetBeginAtomIdx()], match[b.GetEndAtomIdx()]
        bonds.append((min(i, j), max(i, j), int(b.GetBondTypeAsDouble())))
    for h in (i for i, e in enumerate(elems) if e.upper() == "H"):
        k = match[int(np.argmin(np.linalg.norm(xyz[match] - xyz[h], axis=1)))]
        bonds.append((min(h, k), max(h, k), 1))
    charges = {match[a.GetIdx()]: a.GetFormalCharge() for a in ref.GetAtoms() if a.GetFormalCharge()}
    return sorted(bonds), charges


# usual lengths (A) of single, double and triple bonds between heavy atoms
_USUAL_LENGTH = {
    ("C", "C"): (1.52, 1.34, 1.20), ("C", "N"): (1.46, 1.29, 1.16), ("C", "O"): (1.42, 1.22, 1.13),
    ("N", "N"): (1.42, 1.25, 1.10), ("N", "O"): (1.40, 1.22), ("O", "P"): (1.60, 1.49), ("O", "S"): (1.60, 1.45),
    ("C", "S"): (1.81, 1.66), ("N", "P"): (1.65, 1.57), ("N", "S"): (1.63, 1.52), ("P", "S"): (2.08, 1.95),
}


_H_REACH = 1.21     # times the sum of the covalent radii, 1.65 A for S-H, and at least 1.3 A
_MAX_MATCHES = 100000
_NO_BOND = 1e9      # cost of a place that an atom cannot take
# A^2. Exchanging the atoms of a double and a single bond, 0.2 A apart in length, changes the
# fit by 0.4 A times the difference of the two lengths found: this is 0.05 A
_SAME_FIT = 0.02


def _equal_end_atoms(ref: Chem.Mol) -> dict[int, int]:
    """{atom: its only neighbour} for atoms of one element that end at the same neighbour."""
    out: dict[int, int] = {}
    for centre in ref.GetAtoms():
        ends: dict[int, list[int]] = {}
        for n in centre.GetNeighbors():
            if n.GetDegree() == 1 and centre.GetDegree() > 1:
                ends.setdefault(n.GetAtomicNum(), []).append(n.GetIdx())
        out.update((i, centre.GetIdx()) for same in ends.values() if len(same) > 1 for i in same)
    return out


def match_smiles(
    elems: list[str], xyz: np.ndarray, smiles: str | Chem.Mol, multiplier: float = 1.30,
    known: dict[int, int] | None = None,
) -> tuple[Chem.Mol, list[int]]:
    """Match the molecule ``smiles`` onto atoms ``elems``/``xyz``.

    Returns the Kekule molecule and, per atom of it, the index in ``elems``.
    Heavy atoms are matched as a subgraph of the distance-based candidate
    graph (extra close contacts are allowed and ignored). Atoms that the plain
    graph cannot tell apart (P=O and P-OH, or C=O and C-OH) are told apart by
    their hydrogens first and then by how well the distances fit the bond
    orders. If there are hydrogens, their number per heavy atom must agree with
    the SMILES. ``known`` fixes atoms: {atom of the SMILES: index in ``elems``}.
    """
    found = assign_atoms(elems, xyz, smiles, multiplier, known)
    if found.wrong_h:
        raise BondAssignError(f"H count differs from the SMILES at {found.wrong_h} heavy atom(s)")
    return found.ref, found.match


@dataclass
class Assignment:
    """Atoms of a molecule found among atoms with coordinates."""

    ref: Chem.Mol               # Kekule form
    match: list[int]            # per atom of `ref`, the index of its place
    wrong_h: int                # heavy atoms with another number of hydrogens than in `ref`
    ties: list[list[int]]       # other matches, chemically different, that fit as well
    undecided: set[int]         # atoms of `ref` whose place is not decided by the input


def assign_atoms(
    elems: list[str], xyz: np.ndarray, smiles: str | Chem.Mol, multiplier: float = 1.30,
    known: dict[int, int] | None = None, orders: dict[tuple[int, int], int] | None = None,
    skip_stray_h: bool = False,
) -> Assignment:
    """`match_smiles` with the choices that the input leaves open, and without its stop on hydrogens.

    ``orders``: recorded bond orders, {(i, j) with i < j: order}. They are used instead of the
    distances. A choice is open if bond lengths that differ by less than about 0.05 A decide it.
    ``skip_stray_h``: ignore a hydrogen that lies at no heavy atom.
    """
    ref = Chem.Mol(smiles) if isinstance(smiles, Chem.Mol) else Chem.MolFromSmiles(smiles)
    if ref is None:
        raise BondAssignError(f"cannot parse SMILES {smiles!r}")
    known = known or {}
    aromatic = {b.GetIdx() for b in ref.GetBonds() if b.GetIsAromatic()}
    ends = _equal_end_atoms(ref)
    kinds = _kinds(ref, ends)
    Chem.Kekulize(ref, clearAromaticFlags=True)
    heavy = [i for i, e in enumerate(elems) if e.upper() != "H"]
    hyd = [i for i, e in enumerate(elems) if e.upper() == "H"]
    if len(heavy) != ref.GetNumAtoms():
        raise BondAssignError(
            f"heavy-atom count {len(heavy)} != SMILES heavy-atom count {ref.GetNumAtoms()}")
    hxyz = xyz[heavy]
    cand = _candidate_graph([elems[i] for i in heavy], hxyz, multiplier, orders and {
        (heavy.index(i), heavy.index(j)) for i, j in orders if i in heavy and j in heavy})

    def measured(a, b):
        """What tells the order of the bond between two places: its length, or the recorded order."""
        if orders is None:
            return float(np.linalg.norm(hxyz[a] - hxyz[b]))
        return float(orders.get((min(heavy[a], heavy[b]), max(heavy[a], heavy[b])), 0))

    usual = []
    for b in ref.GetBonds():
        pair = tuple(sorted((b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol())))
        by_order, order = _USUAL_LENGTH.get(pair, ()), int(b.GetBondTypeAsDouble())
        want = by_order[order - 1] if 0 < order <= len(by_order) else None
        if orders is not None:
            want = None if b.GetIdx() in aromatic else float(order)
        usual.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), want))

    def misfit(m):
        d = [measured(m[i], m[j]) for i, j, _ in usual]
        return (round(sum((x - want) ** 2 for x, (_, _, want) in zip(d, usual) if want), 6), round(sum(d), 6))

    near: dict[int, int] = {}
    for h in hyd:
        d = np.linalg.norm(hxyz - xyz[h], axis=1)
        k = int(np.argmin(d))
        if float(d[k]) > max(1.3, _H_REACH * (covalent_radius(elems[heavy[k]]) + covalent_radius("H"))):
            if skip_stray_h:
                continue
            raise BondAssignError(f"H atom {h} is {d[k]:.2f} A from any heavy atom")
        near[h] = k
    got = [0] * len(heavy)
    for k in near.values():
        got[k] += 1
    want_h = [a.GetTotalNumHs() for a in ref.GetAtoms()]

    def h_mismatch(m):
        return sum(got[k] != want_h[i] for i, k in enumerate(m)) if hyd else 0

    # Only the rest of the molecule is enumerated. The end atoms, such as the O of a phosphate,
    # then get the places with the smallest sum of their costs: with them, inositol
    # hexaphosphate would match in 559872 ways.
    length = {i: want for a, b, want in usual for i in (a, b) if i in ends}
    core, inner = Chem.RWMol(_plain_template(ref)), [i for i in range(len(heavy)) if i not in ends]
    for i in sorted(ends, reverse=True):
        core.RemoveAtom(i)
    found = cand.GetSubstructMatches(_finish(core), uniquify=False, maxMatches=_MAX_MATCHES)
    if len(found) == _MAX_MATCHES:
        raise BondAssignError(f"the SMILES fits the atoms in {_MAX_MATCHES} ways or more")

    def end_cost(i, k, place):
        """h_mismatch and misfit of the end atom ``i`` at ``k``, in this order."""
        if (k in place.values() or cand.GetBondBetweenAtoms(place[ends[i]], k) is None
                or cand.GetAtomWithIdx(k).GetAtomicNum() != ref.GetAtomWithIdx(i).GetAtomicNum()
                or known.get(i, heavy[k]) != heavy[k]):
            return _NO_BOND
        d = measured(place[ends[i]], k)
        return 1e4 * (bool(hyd) and got[k] != want_h[i]) + ((d - length[i]) ** 2 if length[i] else 0.0) + 1e-6 * d

    matches = []
    for m in found:
        place = dict(zip(inner, m))
        if any(heavy[place[i]] != k for i, k in known.items() if i in place):
            continue
        if ends:
            cost = np.array([[end_cost(i, k, place) for k in range(len(heavy))] for i in ends])
            rows, columns = linear_sum_assignment(cost)
            if cost[rows, columns].max() >= _NO_BOND:
                continue
            place.update(zip(ends, map(int, columns)))
        matches.append([place[i] for i in range(len(heavy))])
    if not matches:
        raise BondAssignError("SMILES bond graph not found among close heavy-atom pairs")

    best = min(matches, key=lambda m: (h_mismatch(m), misfit(m)))
    atom_at = {k: i for i, k in enumerate(best)}
    ties = [m for m in matches if h_mismatch(m) == h_mismatch(best) and misfit(m)[0] - misfit(best)[0] < _SAME_FIT
            and any(kinds[i] != kinds[atom_at[k]] for i, k in enumerate(m))]
    undecided = {i for m in ties for i, k in enumerate(m) if kinds[i] != kinds[atom_at[k]]}
    for i, j in combinations(ends, 2):
        if ends[i] == ends[j] and kinds[i] != kinds[j] and got[best[i]] == got[best[j]]:
            gap = measured(best[i], best[ends[i]]) - measured(best[j], best[ends[i]])
            if abs(2 * gap * ((length[i] or 0) - (length[j] or 0))) < _SAME_FIT:
                undecided |= {i, j}
    if orders is None:
        for i, j in end_atoms_to_exchange(ref, hxyz[best]):
            if got[best[i]] == got[best[j]] and not {i, j} & known.keys():
                best[i], best[j] = best[j], best[i]
    return Assignment(ref, [heavy[k] for k in best], h_mismatch(best), [[heavy[k] for k in m] for m in ties], undecided)


def _kinds(ref: Chem.Mol, ends: dict[int, int]) -> list[int]:
    """The same number for atoms that a symmetry of the molecule or a resonance form exchanges.

    Two end atoms of one centre with the same number of hydrogens are resonance forms (the O
    of a carboxylate); those with another number are not (C=O and C-OH).
    """
    mol = Chem.RWMol(ref)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
        hydrogens = a.GetTotalNumHs()
        a.SetNoImplicit(True)
        a.SetNumExplicitHs(hydrogens)
    for i, centre in ends.items():
        mol.GetAtomWithIdx(i).SetFormalCharge(0)
        mol.GetBondBetweenAtoms(i, centre).SetBondType(Chem.BondType.SINGLE)
    mol.UpdatePropertyCache(strict=False)
    return list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))


def end_atoms_to_exchange(ref: Chem.Mol, xyz: np.ndarray) -> list[tuple[int, int]]:
    """Pairs of equal end atoms to exchange so that their centre has the configuration of ``ref``.

    The positions of the heavy atoms do not tell which O of a phosphodiester has the double
    bond, so R and S at this P depend only on the choice.
    """
    mol = Chem.Mol(ref)
    Chem.RemoveStereochemistry(mol)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(mol)
    by_centre: dict[int, list[int]] = {}
    for i, centre in _equal_end_atoms(ref).items():
        by_centre.setdefault(centre, []).append(i)
    unset = Chem.ChiralType.CHI_UNSPECIFIED
    return [tuple(pair) for centre, pair in by_centre.items() if len(pair) == 2
            and unset not in (tags := {m.GetAtomWithIdx(centre).GetChiralTag() for m in (ref, mol)}) and len(tags) == 2]


def conect_lines(bonds: list[tuple[int, int, int]], serial: list[int]) -> list[str]:
    """CONECT records; bond order is written as repeated partners (PDB convention)."""
    partners: dict[int, list[int]] = {}
    for i, j, order in bonds:
        partners.setdefault(serial[i], []).extend([serial[j]] * order)
    out = []
    for s in sorted(partners):
        js = partners[s]
        for k in range(0, len(js), 4):
            out.append(conect_line((s, *js[k:k + 4])))
    return out


# ---------------------------------------------------------------- multiseed poses

@dataclass
class Pose:
    path: str
    seed: int
    mode: int
    affinity: float
    smiles: str
    mol: Chem.Mol          # heavy atoms, conformer from the pose, PDBQT order kept in `order`
    order: list[int]       # SMILES atom index sorted by PDBQT serial


def read_pdbqt_poses(path: str) -> list[Pose]:
    m = re.search(r"seed(\d+)", Path(path).name)
    seed = int(m.group(1)) if m else 0
    poses = []
    for k, block in enumerate(Path(path).read_text().split("MODEL")[1:], start=1):
        lines = block.splitlines()
        aff = float([x for x in lines if "minimizedAffinity" in x][0].split()[-1])
        smi = [x.split(None, 2)[2] for x in lines
               if x.startswith("REMARK SMILES ") and "IDX" not in x][0]
        idx = [int(t) for x in lines if x.startswith("REMARK SMILES IDX") for t in x.split()[3:]]
        s2p = dict(zip(idx[0::2], idx[1::2]))
        at = {int(x[6:11]): (float(x[30:38]), float(x[38:46]), float(x[46:54]))
              for x in lines if x.startswith(("ATOM", "HETATM"))}
        mol = Chem.MolFromSmiles(smi)
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(*at[s2p[i + 1]]))
        mol.AddConformer(conf, assignId=True)
        order = sorted(range(mol.GetNumAtoms()), key=lambda i: s2p[i + 1])
        poses.append(Pose(path, seed, k, aff, smi, mol, order))
    return poses


def _xyz(line: str) -> np.ndarray:
    return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])


def receptor_atom(rec_lines: list[str], spec: str) -> np.ndarray:
    """``RESNAME:ATOM`` (or ``CHAIN:RESSEQ:ATOM``) -> coordinates; must be unique."""
    from .validation.qmmm_oracle import parse_residue_id, residue_id

    parts = spec.split(":")
    if len(parts) == 2:
        hits = [ln for ln in rec_lines
                if ln[17:20].strip() == parts[0] and ln[12:16].strip() == parts[1]]
    elif len(parts) == 3:
        chain, number, icode = parse_residue_id(":".join(parts[:2]))
        label = f"{chain}:{number}{icode}"
        hits = [ln for ln in rec_lines if residue_id(ln) == label and ln[12:16].strip() == parts[2]]
    else:
        raise ValueError(f"atom spec must be RES:ATOM or CHAIN:RESSEQ:ATOM, got {spec!r}")
    if len(hits) != 1:
        raise ValueError(f"atom spec {spec!r} matched {len(hits)} receptor atoms (need 1)")
    return _xyz(hits[0])


def _angle(a, b, c) -> float:
    u, v = a - b, c - b
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def scan_poses(
    pose_files: list[str], receptor_pdb: Path, receptor_spec: str, ligand_smarts: str,
    angle_spec: str | None = None, angle_ligand_index: int | None = None,
    max_distance: float | None = None, min_angle: float | None = None,
) -> tuple[list[dict], dict[tuple[str, int, int], Pose]]:
    """Measure every pose. Row keys: seed, mode, affinity, distance, angle, score, clearance.

    The angle is ``angle_spec`` atom - receptor atom ... ligand atom (vertex on
    the receptor side, e.g. SAM SD-CE...O), or, with ``angle_ligand_index``,
    receptor atom ... ligand atom - ligand atom ``k`` of the same SMARTS match
    (vertex on the substrate, e.g. Asp OD2...C1-Cl1 of an SN2 at the substrate).

    If several atoms match as the first atom of the SMARTS, each has its own distance and
    angle, listed under ``acceptors``. The row has those of one atom: the closest one within
    ``max_distance`` and ``min_angle``, or the closest one if none is within both.
    ``score`` is the affinity plus 1 kcal/mol per A between the distance and 3.0 A.
    """
    if angle_spec and angle_ligand_index is not None:
        raise ValueError("give either a receptor angle atom or a ligand angle index, not both")
    from .defaults import DEFAULT_ASSEMBLY_NAC_SCORE_WEIGHT, DEFAULT_ASSEMBLY_NAC_TARGET_A
    from .receptor.curator import _resolve_altlocs
    from .validation.structure_check import METAL_CLASH_A, is_metal_donor_pair
    from .validation.structure_io import pdb_element, read_as_pdb_text

    rec = [ln for ln in _resolve_altlocs(read_as_pdb_text(receptor_pdb))[0].splitlines()
           if ln.startswith(("ATOM", "HETATM")) and pdb_element(ln) not in {"H", "D"}]
    r_at = receptor_atom(rec, receptor_spec)
    a_at = receptor_atom(rec, angle_spec) if angle_spec else None
    prot = np.array([_xyz(ln) for ln in rec])
    receptor_elements = np.array([pdb_element(ln) for ln in rec])
    masks = {el: receptor_elements == el for el in set(receptor_elements)}
    patt = Chem.MolFromSmarts(ligand_smarts)
    if patt is None:
        raise ValueError(f"cannot parse SMARTS {ligand_smarts!r}")
    if angle_ligand_index is not None and not 0 < angle_ligand_index < patt.GetNumAtoms():
        raise ValueError(f"ligand angle index {angle_ligand_index} outside the SMARTS's "
                         f"{patt.GetNumAtoms()} atoms (index 0 is the reactive atom)")
    rows, by_key = [], {}
    for f in pose_files:
        for p in read_pdbqt_poses(f):
            hits = p.mol.GetSubstructMatches(patt, uniquify=False)
            firsts = sorted({h[0] for h in hits})
            if not firsts:
                raise ValueError(f"SMARTS {ligand_smarts!r} does not match {p.smiles}")
            pos = p.mol.GetConformer().GetPositions()

            def angle_of(i):
                if a_at is not None:
                    return _angle(a_at, r_at, pos[i])
                if angle_ligand_index is not None:
                    # several partners of the same reactive atom (e.g. CCl3): the most in-line one
                    return max(_angle(r_at, pos[i], pos[h[angle_ligand_index]]) for h in hits if h[0] == i)
                return None
            acceptors = sorted(({"smiles_atom": i, "distance": float(np.linalg.norm(pos[i] - r_at)),
                                 "angle": angle_of(i)} for i in firsts), key=lambda a: a["distance"])
            used = next((a for a in acceptors if _within(a, max_distance, min_angle)), acceptors[0])
            distances = np.linalg.norm(pos[:, None] - prot[None], axis=2)
            donor_pairs = np.zeros(distances.shape, dtype=bool)
            for i, atom in enumerate(p.mol.GetAtoms()):
                for el, mask in masks.items():
                    if is_metal_donor_pair(atom.GetSymbol().upper(), el):
                        donor_pairs[i] |= mask
            other = distances[~donor_pairs]
            rows.append({
                "file": str(p.path),
                "seed": p.seed, "mode": p.mode, "affinity": p.affinity,
                "distance": used["distance"],
                "angle": used["angle"],
                "score": p.affinity + DEFAULT_ASSEMBLY_NAC_SCORE_WEIGHT * abs(
                    used["distance"] - DEFAULT_ASSEMBLY_NAC_TARGET_A),
                "acceptors": acceptors,
                "clearance": float(distances.min()),
                "noncoordination_clearance": float(other.min()) if other.size else None,
                "coordination_clash": bool(np.any(distances[donor_pairs] <= METAL_CLASH_A)),
            })
            by_key[(str(p.path), p.seed, p.mode)] = p
    return rows, by_key


def _within(r: dict, max_distance: float | None, min_angle: float | None) -> bool:
    """Whether the reactive distance and the angle, if one was measured, are inside the limits."""
    return ((max_distance is None or r["distance"] <= max_distance)
            and (min_angle is None or r["angle"] is None or r["angle"] >= min_angle))


def keep(r: dict, max_distance: float, min_clearance: float, max_affinity: float,
         min_angle: float | None = None) -> bool:
    clearance = r.get("noncoordination_clearance", r["clearance"])
    return (_within(r, max_distance, min_angle) and not r.get("coordination_clash")
            and (clearance is None or clearance > min_clearance)
            and r["affinity"] <= max_affinity)


def choose(rows: list[dict], max_distance: float, min_clearance: float, rank: str,
           max_affinity: float = 0.0, min_angle: float | None = None) -> dict | None:
    """Among poses within ``max_distance``, with an angle of at least ``min_angle``, clearance above
    ``min_clearance`` and gnina affinity <= ``max_affinity`` (0: drop poses scored as repulsive).

    rank: ``score`` (lowest first, see `scan_poses`), ``angle`` (largest angle first), ``distance``
    (shortest first) or ``affinity`` (most negative first); ties are broken by affinity.
    """
    ok = [r for r in rows if keep(r, max_distance, min_clearance, max_affinity, min_angle)]
    if not ok:
        return None
    if rank == "angle":
        if ok[0]["angle"] is None:
            raise ValueError("--rank angle needs --angle-atom or --angle-ligand-index")
        key = lambda r: (-r["angle"], r["affinity"])  # noqa: E731
    elif rank == "distance":
        key = lambda r: (r["distance"], r["affinity"])  # noqa: E731
    elif rank == "score":
        key = lambda r: (r["score"], r["affinity"])  # noqa: E731
    else:
        key = lambda r: (r["affinity"], r["distance"])  # noqa: E731
    return min(ok, key=key)


def write_complex(
    pose: Pose, receptor_pdb: Path, out: Path, resname: str = "LIG", chain: str = "X",
) -> dict:
    """Receptor + pose with RDKit hydrogens, PDBQT-order atom names, SMILES CONECT.

    Returns the stereo check: the pose's 3D stereo against the docked SMILES.
    """
    molh = Chem.AddHs(pose.mol, addCoords=True)
    Chem.AssignStereochemistryFrom3D(molh)
    want = Chem.MolToSmiles(Chem.MolFromSmiles(pose.smiles))
    got = Chem.MolToSmiles(Chem.RemoveHs(molh))
    names, count = {}, {}
    for i in pose.order:
        el = pose.mol.GetAtomWithIdx(i).GetSymbol()
        count[el] = count.get(el, 0) + 1
        names[i] = f"{el}{count[el]}"
    nh = 0
    for a in molh.GetAtoms():
        if a.GetIdx() >= pose.mol.GetNumAtoms():
            nh += 1
            names[a.GetIdx()] = f"H{nh}"
    from .receptor.curator import _resolve_altlocs
    from .validation.structure_io import read_as_pdb_text

    text = _resolve_altlocs(read_as_pdb_text(receptor_pdb))[0].splitlines()
    rec = [ln for ln in text if ln.startswith(("ATOM", "HETATM"))]
    if any(ln[21:22] == chain for ln in rec):
        raise ValueError(f"receptor already has a chain {chain!r}; pass another --chain for the ligand")
    # receptor lines keep their serials, so its connection records stay valid;
    # the ligand continues after the largest serial
    first = max((atom_serial(ln) for ln in rec), default=0) + 1
    head = [ln for ln in text if ln.startswith(("SSBOND", "LINK"))]
    rec_conect = [ln for ln in text if ln.startswith("CONECT")]
    body = [ln for ln in text if ln.startswith(("ATOM", "HETATM", "TER"))]
    lines = head + body + ([] if body and body[-1].startswith("TER") else ["TER"])
    xyz = molh.GetConformer().GetPositions()
    for a in molh.GetAtoms():
        q, nm, el = xyz[a.GetIdx()], names[a.GetIdx()], a.GetSymbol()
        fc = a.GetFormalCharge()
        chg = f"{abs(fc)}{'+' if fc > 0 else '-'}" if fc else ""
        lines.append(f"HETATM{encode_pdb_number(first + a.GetIdx(), 5)} {nm:<4s} {resname:>3s} {chain}   1    "
                     f"{q[0]:8.3f}{q[1]:8.3f}{q[2]:8.3f}  1.00  0.00          {el.upper():>2s}{chg}")
    # bonds straight from the pose molecule (it is the SMILES graph), so bond
    # orders stay on the same atoms as the formal charges; geometric matching
    # could swap equivalent atoms (e.g. P=O vs P-O-)
    kek = Chem.Mol(molh)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    bonds = sorted((min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
                    int(b.GetBondTypeAsDouble())) for b in kek.GetBonds())
    lines.append("TER")
    lines += rec_conect
    lines += conect_lines(bonds, [first + i for i in range(molh.GetNumAtoms())])
    out.write_text("\n".join(lines) + "\nEND\n")
    return {"n_receptor_atoms": len(rec), "n_ligand_atoms": molh.GetNumAtoms(),
            "n_bonds": len(bonds), "stereo_ok": want == got,
            "smiles_docked": want, "smiles_pose": got}


def default_pose_files(docked: Path) -> list[str]:
    return sorted(glob.glob(str(docked / "_multipass" / "multipass_seed*.pdbqt")))
