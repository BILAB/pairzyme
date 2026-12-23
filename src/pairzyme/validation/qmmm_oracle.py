"""Read QM/MM stationary-point PDBs and infer reaction-center bond changes.

For an elementary reaction edge (state A → state B), the QM/MM oracle gives us
two PDBs whose atom ordering is preserved across states. The forming /
breaking bond pairs are inferred from per-pair distance changes between the
two snapshots, restricted to heavy atoms of the substrate / cofactor block
(i.e. not the protein scaffold).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STANDARD_AMINO_ACIDS = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
    # AMBER protonation / cap variants
    "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN",
    "ACE", "NME", "NHE",
    # CHARMM protonation variants (HSD/HSE/HSP = neutral δ / neutral ε / +)
    "HSD", "HSE", "HSP",
    # GROMACS / OPLS-AA His variants
    "HISA", "HISB", "HISH",
})

WATER_RESNAMES = frozenset({
    "HOH", "WAT", "TIP", "TIP3", "TIP4", "TIP3X", "T3P", "TP3",
    "HWAT", "LWAT", "H2O", "WT1", "WT2", "WT3",
})


@dataclass(frozen=True)
class Atom:
    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    element: str
    x: float
    y: float
    z: float
    icode: str = ""

    @property
    def residue_key(self) -> tuple[str, int, str]:
        return self.chain, self.resseq, self.icode

    @property
    def residue_id(self) -> str:
        return f"{self.chain}:{self.resseq}{self.icode}"

    @property
    def coord(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @property
    def is_heavy(self) -> bool:
        return self.element.strip().upper() not in {"H", "D", "T"}


@dataclass
class Structure:
    atoms: list[Atom]

    def coords(self, indices: list[int] | None = None) -> np.ndarray:
        if indices is None:
            return np.array([a.coord for a in self.atoms], dtype=np.float64)
        return np.array([self.atoms[i].coord for i in indices], dtype=np.float64)


def parse_pdb(path: Path | str) -> Structure:
    """Read atoms with their original chain, sequence number and insertion code."""
    from .structure_io import detect_format

    path = Path(path)
    if detect_format(path) == "cif":
        import gemmi

        structure = gemmi.read_structure(str(path))
        if len(structure) != 1:
            raise ValueError("write one structure model per input")
        return Structure([
            Atom(atom.serial, atom.name, res.name, chain.name, res.seqid.num,
                 atom.element.name, atom.pos.x, atom.pos.y, atom.pos.z, res.seqid.icode.strip())
            for chain in structure[0] for res in chain for atom in res
        ])

    atoms: list[Atom] = []
    text = path.read_text()
    from .structure_io import require_single_model

    require_single_model(text, path.name)
    for line in text.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        try:
            serial = decode_pdb_number(line[6:11])
            name = line[12:16].strip()
            resname = line[17:20].strip()
            chain = line[21:22].strip()
            resseq = decode_pdb_number(line[22:26])
            icode = line[26:27].strip()
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            element = line[76:78].strip() or _guess_element(name)
        except ValueError:
            continue
        atoms.append(Atom(serial, name, resname, chain, resseq, element, x, y, z, icode))
    return Structure(atoms=atoms)


_RESIDUE_ID = re.compile(r"\s*([^:\s]*)\s*:\s*(-?\d+)([A-Za-z]?)\s*")


def parse_residue_id(value: str) -> tuple[str, int, str]:
    """``CHAIN:RESSEQ`` with an optional insertion code (``A:52A``); the chain may be blank (``:-7``)."""
    m = _RESIDUE_ID.fullmatch(str(value))
    if m is None:
        raise ValueError(f"residue must be CHAIN:RESSEQ (with the insertion code, if any), got {value!r}")
    return m.group(1), int(m.group(2)), m.group(3)


def decode_pdb_number(field: str) -> int:
    """Read decimal or hybrid-36 PDB identifiers."""
    if field and field[0].isalpha():
        width = len(field)
        value = int(field, 36) - 10 * 36 ** (width - 1) + 10 ** width
        return value + (26 * 36 ** (width - 1) if field[0].islower() else 0)
    return int(field)


def encode_pdb_number(number: int, width: int) -> str:
    """Write a decimal or hybrid-36 PDB identifier."""
    if -(10 ** (width - 1)) < number < 10 ** width:
        return f"{number:>{width}}"
    value = number - 10 ** width
    block = 26 * 36 ** (width - 1)
    if not 0 <= value < 2 * block:
        raise ValueError("identifier is outside the PDB range; use mmCIF")
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if value >= block:
        value -= block
        alphabet = alphabet.lower()
    value += 10 * 36 ** (width - 1)
    digits = []
    for _ in range(width):
        value, digit = divmod(value, 36)
        digits.append(alphabet[digit])
    return "".join(reversed(digits))


def residue_id(line: str) -> str:
    """Return the PDB residue identifier in decimal notation."""
    return f"{line[21:22].strip()}:{decode_pdb_number(line[22:26])}{line[26:27].strip()}"


PEPTIDE_BOND_A = 1.7


def chain_residues(lines: list[str]) -> set[str]:
    """Columns 18-27 of the residues that a peptide bond joins to another residue.

    Atom names do not tell: SAM, SAH and free amino acids also have N, CA and C.
    ``lines`` are ATOM / HETATM records.
    """
    ends: dict[str, list[tuple[str, np.ndarray]]] = {"N": [], "C": []}
    for line in lines:
        name = line[12:16].strip()
        if name in ends and line[16:17] in {" ", "A", ""}:
            ends[name].append((line[17:27], np.array([float(line[i:i + 8]) for i in (30, 38, 46)])))
    if not ends["N"] or not ends["C"]:
        return set()
    carbon = np.array([p for _, p in ends["C"]])
    out = set()
    for key, p in ends["N"]:
        d = np.linalg.norm(carbon - p, axis=1)
        for k in np.nonzero(d < PEPTIDE_BOND_A)[0]:
            if ends["C"][k][0] != key:
                out |= {key, ends["C"][k][0]}
    return out


def _guess_element(atom_name: str) -> str:
    """Fallback element guess from PDB atom name (column 76 missing)."""
    stripped = atom_name.strip()
    if not stripped:
        return ""
    if stripped[0].isdigit() and len(stripped) > 1:
        return stripped[1].upper()
    return stripped[0].upper()


def select_reactive_block(
    structure: Structure,
    *,
    exclude_water: bool = True,
    include_h: bool = False,
    catalytic_water_contact_aa: float | None = None,
    reactive_residues: frozenset[tuple[str, int, str]] = frozenset(),
) -> list[int]:
    """Return ligand atoms and any explicitly selected residue atoms.

    Water near the ligand can also be included by setting
    ``catalytic_water_contact_aa``. Hydrogen isotopes are excluded by default.
    """
    indices: list[int] = []
    water_idx: list[int] = []
    for i, atom in enumerate(structure.atoms):
        if not include_h and not atom.is_heavy:
            continue
        if atom.residue_key in reactive_residues:
            indices.append(i)
            continue
        if atom.resname in STANDARD_AMINO_ACIDS:
            continue
        if exclude_water and atom.resname in WATER_RESNAMES:
            water_idx.append(i)
            continue
        indices.append(i)
    if catalytic_water_contact_aa is not None and water_idx and indices:
        block = np.array([structure.atoms[i].coord for i in indices])
        cut2 = catalytic_water_contact_aa ** 2
        for wi in water_idx:
            w = structure.atoms[wi].coord
            if float(np.min(np.sum((block - w) ** 2, axis=1))) <= cut2:
                indices.append(wi)
        indices.sort()
    return indices


@dataclass(frozen=True)
class BondChange:
    atom_i: int  # index into Structure.atoms
    atom_j: int
    distance_a: float  # in state A
    distance_b: float  # in state B
    kind: str  # "forming" if shrinks A→B; "breaking" if grows A→B

    @property
    def delta(self) -> float:
        return self.distance_b - self.distance_a


REACTION_BOND_CUTOFF_A = 1.9


def infer_reaction_center(
    state_a: Structure,
    state_b: Structure,
    *,
    indices: list[int] | None = None,
    bond_cutoff_a: float = REACTION_BOND_CUTOFF_A,
    far_cutoff_a: float = 2.5,
    min_change_a: float = 0.6,
    include_hydrogen: bool = False,
) -> list[BondChange]:
    """Find atom pairs whose distance crosses a bond/non-bond threshold between
    state_a and state_b. The two structures must share atom ordering.

    Forming bond: distance > far_cutoff_a in A and < bond_cutoff_a in B.
    Breaking bond: distance < bond_cutoff_a in A and > far_cutoff_a in B.

    Heavy-atom only by default. Pass `include_hydrogen=True` to also include
    hydrogen-anchored pairs (proton transfers); the function still filters
    out trivial H-H pairs by requiring at least one heavy atom on each side.
    To filter scaffold motion, optionally restrict pair search to `indices`
    (e.g. output of `select_reactive_block`).
    """
    if len(state_a.atoms) != len(state_b.atoms):
        raise ValueError(
            f"state_a and state_b have different atom counts "
            f"({len(state_a.atoms)} vs {len(state_b.atoms)}); "
            f"oracle requires preserved atom ordering."
        )
    if indices is None:
        indices = list(range(len(state_a.atoms)))

    if len(indices) < 2:
        return []
    coords_a = state_a.coords(indices)
    coords_b = state_b.coords(indices)
    diff_a = coords_a[:, None, :] - coords_a[None, :, :]
    diff_b = coords_b[:, None, :] - coords_b[None, :, :]
    dist_a = np.linalg.norm(diff_a, axis=-1)
    dist_b = np.linalg.norm(diff_b, axis=-1)

    n = len(indices)
    iu = np.triu_indices(n, k=1)
    da = dist_a[iu]
    db = dist_b[iu]

    forming_mask = (da >= far_cutoff_a) & (db <= bond_cutoff_a) & (np.abs(db - da) >= min_change_a)
    breaking_mask = (da <= bond_cutoff_a) & (db >= far_cutoff_a) & (np.abs(db - da) >= min_change_a)

    out: list[BondChange] = []
    for k in np.where(forming_mask)[0]:
        i, j = iu[0][k], iu[1][k]
        atom_i = state_a.atoms[indices[i]]
        atom_j = state_a.atoms[indices[j]]
        if not include_hydrogen and (not atom_i.is_heavy or not atom_j.is_heavy):
            continue
        if include_hydrogen and not (atom_i.is_heavy or atom_j.is_heavy):
            # exclude H-H pairs (would be trivially close anyway)
            continue
        out.append(BondChange(indices[i], indices[j], float(da[k]), float(db[k]), "forming"))
    for k in np.where(breaking_mask)[0]:
        i, j = iu[0][k], iu[1][k]
        atom_i = state_a.atoms[indices[i]]
        atom_j = state_a.atoms[indices[j]]
        if not include_hydrogen and (not atom_i.is_heavy or not atom_j.is_heavy):
            continue
        if include_hydrogen and not (atom_i.is_heavy or atom_j.is_heavy):
            continue
        out.append(BondChange(indices[i], indices[j], float(da[k]), float(db[k]), "breaking"))
    return out


def reacting_water_residues(oracle_a: Structure, oracle_b: Structure) -> set[tuple[str, int, str]]:
    """Find waters whose oxygen forms or breaks a bond to a non-water heavy atom."""
    water = [i for i, a in enumerate(oracle_a.atoms)
             if a.resname in WATER_RESNAMES and a.element.upper() == "O"]
    other = [i for i, a in enumerate(oracle_a.atoms)
             if a.resname not in WATER_RESNAMES and a.is_heavy]
    if not water or not other:
        return set()
    from scipy.spatial import cKDTree

    a_near = cKDTree(oracle_a.coords(other)).query_ball_point(oracle_a.coords(water), REACTION_BOND_CUTOFF_A)
    b_near = cKDTree(oracle_b.coords(other)).query_ball_point(oracle_b.coords(water), REACTION_BOND_CUTOFF_A)
    residues = set()
    for i, left, right in zip(water, a_near, b_near):
        for j in set(left) ^ set(right):
            k = other[j]
            if infer_reaction_center(oracle_a, oracle_b, indices=[i, k]):
                residues.update((oracle_a.atoms[i].residue_key, oracle_a.atoms[k].residue_key))
    return residues
