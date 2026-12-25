"""Donors and acceptors of a receptor PDBQT.

gnina and Vina read the hydrogen-bond role of an atom from its PDBQT: the type (``NA`` and ``OA`` accept,
``N`` does not) and a bonded polar hydrogen (``HD``: the atom donates). Open Babel has to guess bond orders from
the coordinates of a PDB file. It turns one oxygen of each carboxylate and phosphate into a hydroxyl group, and
leaves the N-H of Trp, the NE of Arg and many His without a hydrogen. Here the roles come from the residue names
(standard states at pH 7), from the hydrogens in the file, or from ``roles`` given by the caller.
"""

from __future__ import annotations


import numpy as np

A, D, AD, NONE = (True, False), (False, True), (True, True), (False, False)      # (accepts, donates)

_CARBOXYLATE = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
_SIDE_CHAIN = {
    "ARG": {"NE": D, "NH1": D, "NH2": D},
    "ASN": {"OD1": A, "ND2": D},
    "ASP": {"OD1": A, "OD2": A},
    "ASH": {"OD1": A, "OD2": AD},
    "GLN": {"OE1": A, "NE2": D},
    "GLU": {"OE1": A, "OE2": A},
    "GLH": {"OE1": A, "OE2": AD},
    "HID": {"ND1": D, "NE2": A},
    "HIE": {"ND1": A, "NE2": D},
    "HIP": {"ND1": D, "NE2": D},
    "HIM": {"ND1": A, "NE2": A},          # between two metals
    "LYS": {"NZ": D},
    "LYN": {"NZ": AD},
    "SER": {"OG": AD},
    "THR": {"OG1": AD},
    "TRP": {"NE1": D},
    "TYR": {"OH": AD},
}
_ALIAS = {"HSD": "HID", "HSE": "HIE", "HSP": "HIP", "HISA": "HID", "HISB": "HIE", "HISH": "HIP"}
_METALS = {"LI", "NA", "K", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "MO", "W", "V"}
_COVALENT = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "P": 1.07, "S": 1.05, "SE": 1.20, "CL": 1.02,
             "BR": 1.20, "I": 1.39, "B": 0.84, "SI": 1.11, "AS": 1.19}
_NH = 1.01          # gnina bonds a hydrogen to a nitrogen or oxygen within 1.2 Å


def _records(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))]


def _xyz(line: str) -> np.ndarray:
    return np.array([float(line[k:k + 8]) for k in (30, 38, 46)])


def _residue(line: str) -> tuple[str, str]:
    return line[21], line[22:27].strip()


def _part(line: str) -> tuple[str, str, str, bool]:
    """Residue with its name, and whether the atom belongs to the backbone."""
    return *_residue(line), line[17:21].strip(), line[12:16].strip() in ("N", "O", "OXT")


def _element(line: str) -> str:
    """Element of a PDB record; the atom name decides if the column is empty."""
    e = line[76:78].strip().upper()
    if e:
        return "H" if e == "D" else e
    name = line[12:16]
    return "H" if name.strip().lstrip("0123456789")[:1] in ("H", "D") else (
        name[:2].strip() if name[:1].isalpha() else name.strip()[:1]).upper()


class _Atoms:
    """Heavy atoms of the PDB file, their covalent neighbours, and the hydrogens that the file has."""

    def __init__(self, pdb_text: str):
        from scipy.spatial import cKDTree

        lines = _records(pdb_text)
        self.heavy = [ln for ln in lines if _element(ln) != "H"]
        self.element = [_element(ln) for ln in self.heavy]
        self.xyz = np.array([_xyz(ln) for ln in self.heavy]).reshape(-1, 3)
        self.tree = cKDTree(self.xyz)
        self.altloc = [ln[16] for ln in self.heavy]
        self.given = [False] * len(self.heavy)
        for ln in lines:
            if _element(ln) == "H":
                distance, i = self.tree.query(_xyz(ln))
                if distance < 1.35:
                    self.given[i] = True
        # parts of residues for which the file shows where the protons are
        self.states = {_part(ln) for ln, g, e in zip(self.heavy, self.given, self.element, strict=True)
                       if g and e in ("N", "O")}

    def bonded(self, i: int) -> list[int]:
        out = []
        for j in self.tree.query_ball_point(self.xyz[i], 2.6):
            r = _COVALENT.get(self.element[i]), _COVALENT.get(self.element[j])
            other = {self.altloc[i], self.altloc[j]} - {" "}
            if j != i and len(other) < 2 and None not in r and np.linalg.norm(self.xyz[i] - self.xyz[j]) < sum(r) + 0.35:
                out.append(j)
        return out

    def near(self, i: int, reach: float, wanted) -> float:
        """Shortest distance to another residue's atom that ``wanted`` accepts; infinity without one."""
        d = [float(np.linalg.norm(self.xyz[i] - self.xyz[j])) for j in self.tree.query_ball_point(self.xyz[i], reach)
             if _part(self.heavy[j])[:3] != _part(self.heavy[i])[:3] and wanted(j)]
        return min(d, default=float("inf"))


def _histidine(atoms: _Atoms, nd1: int, ne2: int) -> str:
    """A nitrogen on a metal has no proton. Else ND1 has it if only ND1 is next to a carboxylate or carbonyl O."""
    def metal(j):
        return atoms.element[j] in _METALS

    def accepts(j):
        ln = atoms.heavy[j]
        name, res = ln[12:16].strip(), ln[17:20].strip()
        return name in ("O", "OXT") and res not in ("HOH", "WAT") or name in _CARBOXYLATE.get(res, ())

    on_metal = [atoms.near(i, 2.8, metal) < float("inf") for i in (nd1, ne2)]
    if any(on_metal):
        return {(True, True): "HIM", (True, False): "HIE", (False, True): "HID"}[tuple(on_metal)]
    return "HID" if atoms.near(nd1, 3.3, accepts) < atoms.near(ne2, 3.3, accepts) else "HIE"


def _standard_roles(atoms: _Atoms) -> dict[int, tuple[bool, bool]]:
    """Roles of the standard residues, and of the backbone of modified ones."""
    residues: dict[tuple[str, str, str], dict[str, list[int]]] = {}
    for i, ln in enumerate(atoms.heavy):
        residues.setdefault(_part(ln)[:3], {}).setdefault(ln[12:16].strip(), []).append(i)
    roles = {}
    for (_, _, resname), names in residues.items():
        if not {"N", "CA", "C"} <= set(names) or not set(names["CA"]) & set(atoms.bonded(names["N"][0])):
            continue
        resname = _ALIAS.get(resname, resname)
        if resname == "HIS" and {"ND1", "NE2"} <= set(names):
            resname = _histidine(atoms, names["ND1"][0], names["NE2"][0])
        table = {"N": D, "O": A, "OXT": A, **_SIDE_CHAIN.get(resname, {})}
        for name, role in table.items():
            for i in names.get(name, []):
                accepts, donates = role
                if _part(atoms.heavy[i]) in atoms.states:
                    donates = atoms.given[i]
                    if name in ("ND1", "NE2"):
                        accepts = not donates
                elif donates:                                  # a substituted atom has no hydrogen
                    donates = len(atoms.bonded(i)) <= {"N": 2, "O": 1}[atoms.element[i]]
                roles[i] = accepts, donates
    return roles


def _acid_oxygens(atoms: _Atoms) -> set[int]:
    """Terminal oxygens of carboxylates, phosphates and sulfates."""
    out = set()
    for i, element in enumerate(atoms.element):
        if element not in ("C", "P", "S", "AS"):
            continue
        bonded = atoms.bonded(i)
        ends = [j for j in bonded if atoms.element[j] == "O" and len(atoms.bonded(j)) == 1]
        if len(ends) < 2:
            continue
        if atoms.element[i] == "C":
            around = atoms.xyz[bonded] - atoms.xyz[i]
            if len(around) != 3 or abs(np.linalg.det(around / np.linalg.norm(around, axis=1)[:, None])) > 0.25:
                continue                                      # two hydroxyl groups on an sp3 carbon
        out.update(ends)
    return out


def set_hydrogen_bond_roles(
    pdb_text: str,
    pdbqt_text: str,
    roles: dict[tuple[str, str, str], tuple[bool, bool]] | None = None,
) -> str:
    """The PDBQT with the types and polar hydrogens that match the chemistry of the receptor.

    ``roles`` maps (chain, residue number, atom name) to (accepts, donates) and takes precedence, for example for a
    cofactor of known structure or a side chain that is protonated for the reaction. Without an entry, a standard
    residue follows its name (ASP and GLU ionised, LYS and ARG protonated; ASH, GLH, LYN, HID, HIE and HIP as
    named), or the hydrogens of the file: its side chain if the file has any on N or O there, and its backbone
    likewise. For other molecules the hydrogens of Open Babel stay, except those it added to carboxylates,
    phosphates and sulfates.
    """
    from scipy.spatial import cKDTree

    atoms = _Atoms(pdb_text)
    want = _standard_roles(atoms)
    for i in _acid_oxygens(atoms):
        want.setdefault(i, (True, atoms.given[i]))
    key = {(*_residue(ln), ln[12:16].strip()): i for i, ln in enumerate(atoms.heavy)}
    for k, role in (roles or {}).items():
        if k not in key:
            raise KeyError(f"no receptor atom {k}")
        want[key[k]] = role

    lines = pdbqt_text.splitlines()
    rows = [n for n, ln in enumerate(lines) if ln.startswith(("ATOM", "HETATM"))]
    hydrogens = [n for n in rows if lines[n][77:].strip() == "HD"]
    heavy = [n for n in rows if lines[n][77:].strip() not in ("HD", "H")]
    if len(heavy) != len(atoms.heavy):
        raise ValueError(f"the PDBQT has {len(heavy)} heavy atoms, the PDB file {len(atoms.heavy)}")
    if not heavy:
        return pdbqt_text
    distance, row_of = atoms.tree.query(np.array([_xyz(lines[n]) for n in heavy]))
    if distance.max() > 0.01:
        raise ValueError("the atoms of the PDBQT are not those of the PDB file")
    of_heavy: dict[int, list[int]] = {}
    if hydrogens:
        tree = cKDTree(np.array([_xyz(lines[n]) for n in heavy]))
        for n in hydrogens:
            of_heavy.setdefault(heavy[int(tree.query(_xyz(lines[n]))[1])], []).append(n)

    drop, add = set(), {}
    for n, i in zip(heavy, row_of, strict=True):
        if i not in want or atoms.element[i] not in ("N", "O"):
            continue
        accepts, donates = want[i]
        kind = atoms.element[i] + ("A" if accepts else "")
        lines[n] = f"{lines[n][:77]}{kind:<2s}"
        if not donates:
            drop.update(of_heavy.get(n, []))
        elif n not in of_heavy:
            away = -sum(((v := atoms.xyz[j] - atoms.xyz[i]) / np.linalg.norm(v) for j in atoms.bonded(i)), np.zeros(3))
            size = np.linalg.norm(away)
            x = atoms.xyz[i] + _NH * (away / size if size > 1e-3 else np.array([0.0, 0.0, 1.0]))
            add[n] = f"{lines[n][:12]} H  {lines[n][16:30]}{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}{lines[n][54:77]}HD"
    out = []
    for n, ln in enumerate(lines):
        if n not in drop:
            out.append(ln)
        if n in add:
            out.append(add[n])
    return "\n".join(out) + "\n"


def roles_of_molecule(mol) -> dict[int, tuple[bool, bool]]:
    """(accepts, donates) of each N and O of an RDKit molecule, by atom index.

    Acids count as ionised and aliphatic amines as protonated, however the molecule is drawn.
    """
    from rdkit import Chem

    acid = {m[0] for m in mol.GetSubstructMatches(Chem.MolFromSmarts("[OX2H1]-[C,P,S;$([C,P,S]=O)]"))}
    out = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "O":
            out[a.GetIdx()] = a.GetFormalCharge() <= 0, a.GetTotalNumHs(includeNeighbors=True) > 0 and a.GetIdx() not in acid
        elif a.GetSymbol() == "N":
            hydrogens = a.GetTotalNumHs(includeNeighbors=True)
            planar = a.GetIsAromatic() or any(b.GetIsConjugated() for b in a.GetBonds())
            lone_pair = a.GetFormalCharge() <= 0 and a.GetTotalDegree() < (3 if planar else 4)
            amine = (not planar and a.GetHybridization() == Chem.HybridizationType.SP3
                     and all(b.GetSymbol() in ("C", "H") for b in a.GetNeighbors()))
            out[a.GetIdx()] = lone_pair and not amine, hydrogens > 0 or amine and lone_pair
    return out
