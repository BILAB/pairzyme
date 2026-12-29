"""Definition of a reacting complex, and the check of a predicted model against it.

Atoms are written as ``S@7`` (ligand S, map number 7 of its SMILES), ``D@CE`` (ligand D, atom name of the chemical
component dictionary) or ``A:H319@NE2`` (protein chain A, residue in the author's numbering).
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
from pathlib import Path

import numpy as np

from ..defaults import (
    COFOLD_CARBONYL_DEG,
    COFOLD_CLASH_A,
    COFOLD_HYDRIDE_MIN_DEG,
    COFOLD_IN_LINE_MIN_DEG,
    COFOLD_LIMIT_A,
    COFOLD_RECEPTOR_CLASH_A,
    IONIC_RADII_A,
)

CONTACT_TYPES = ("form", "hydride", "proton", "metal", "hat")
ANGLE_TYPES = ("inline", "carbonyl")
_KEYS = {"case", "proteins", "ligands", "substrate", "contacts", "angles", "stereo", "equivalent_atoms",
         "equivalent_together", "bonds"}
_CONTACT_KEYS = {"type", "a", "b", "a_any_of", "a_alternatives", "b_alternatives", "note"}
_NO_CLASH = {"MG", "ZN", "MN", "FE", "CA", "NA", "K", "CO", "NI", "CU", "H", "D"}
_CCD_ALIAS = {"COB": "B12"}     # not in the dictionary of Boltz-2 under its own name


class DefinitionError(ValueError):
    """The definition of the reaction is incomplete or contradicts itself."""


def boltz_atom_names(symbols: list[str], ranks: list[int]) -> list[str]:
    """Atom names that Boltz-2 gives to a ligand written as SMILES (its ``schema.py``, MIT licence)."""
    symbols = [s.upper() for s in symbols]
    names = [f"{s}{int(r) + 1}" for s, r in zip(symbols, ranks, strict=True)]
    if all(len(n) <= 4 for n in names):
        return names
    count: dict[str, int] = {}
    for i in sorted(range(len(symbols)), key=ranks.__getitem__):
        count[symbols[i]] = count.get(symbols[i], 0) + 1
        names[i] = f"{symbols[i]}{count[symbols[i]]}"
        if len(names[i]) > 4:
            raise DefinitionError(f"more atoms of {symbols[i]} than a PDB atom name can count")
    return names


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - b0 @ b1 * b1, b2 - b2 @ b1 * b1
    return math.atan2(np.cross(b1, v) @ w, v @ w)


def angle(a, b, c) -> float:
    u, v = a - b, c - b
    return math.degrees(math.acos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def _side_sign() -> int:
    """Sign of dihedral(S, C, x, y) for an atom S on the side of x cross y."""
    c, x, y = np.zeros(3), np.array([1.0, 0, 0]), np.array([-0.5, 0.866, 0])
    return int(np.sign(dihedral(np.cross(x, y) * 3.4, c, x, y)))


_SIDE = _side_sign()


class Ligand:
    """One molecule besides the protein, with the atom names it has in the output of Boltz-2."""

    def __init__(self, d: dict, substrate: str, dictionary: Path):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        self.key = d["key"]
        ccd = _CCD_ALIAS.get(d.get("ccd"), d.get("ccd"))
        entry = dictionary / f"{ccd}.pkl" if ccd else None
        smiles = d.get("smiles")
        self.numbers: dict[str, str] = {}      # map number -> atom name
        self.state = None                      # the molecule as given: charges and hydrogens
        self.state_names: list[str | None] = []
        if smiles:
            state = Chem.MolFromSmiles(smiles)
            if state is None:
                raise DefinitionError(f"ligand {self.key}: cannot read the SMILES {smiles}")
            numbers = [a.GetAtomMapNum() for a in state.GetAtoms()]
            used = [n for n in numbers if n]
            if len(set(used)) != len(used):
                raise DefinitionError(f"ligand {self.key}: a map number occurs twice")
            for a in state.GetAtoms():
                a.SetAtomMapNum(0)
            self.state = state
        if entry is not None and entry.exists() and (self.key != substrate or not smiles):
            self.kind, self.value = "ccd", ccd
            with entry.open("rb") as handle:
                mol = Chem.RemoveHs(pickle.load(handle), sanitize=False)
            Chem.SanitizeMol(mol)
            self.mol, self.names = mol, [a.GetProp("name") for a in mol.GetAtoms()]
            if smiles:
                given = {str(k): v for k, v in (d.get("ccd_atom_map") or {}).items()}
                self.state_names = self._match(state, numbers, given)
                self.numbers = {str(n): x for n, x in zip(numbers, self.state_names) if n and x}
        elif smiles:
            self.kind, self.value = "smiles", Chem.MolToSmiles(state)
            order = list(state.GetPropsAsDict(True, True)["_smilesAtomOutputOrder"])
            full = AllChem.AddHs(AllChem.MolFromSmiles(self.value))      # as Boltz-2 does
            for a, n in zip(full.GetAtoms(), boltz_atom_names([a.GetSymbol() for a in full.GetAtoms()],
                                                              list(AllChem.CanonicalRankAtoms(full)))):
                a.SetProp("name", n)
            mol = Chem.RemoveHs(full)
            self.mol, self.names = mol, [a.GetProp("name") for a in mol.GetAtoms()]
            if mol.GetNumAtoms() != len(order):
                raise DefinitionError(f"ligand {self.key}: write the SMILES without separate hydrogen atoms")
            self.state_names = [None] * len(order)
            for i, o in enumerate(order):
                self.state_names[o] = self.names[i]
            self.numbers = {str(n): x for n, x in zip(numbers, self.state_names) if n}
        else:
            raise DefinitionError(f"ligand {self.key}: {ccd or 'no component'} is not in {dictionary}; give its SMILES")
        self.ion = self.mol.GetNumAtoms() == 1

    def _match(self, state, numbers: list[int], given: dict[str, str]) -> list[str | None]:
        """Name of the dictionary per atom of the state; bond orders and charges may differ."""
        from rdkit import Chem
        from rdkit.Chem import rdFMCS

        unknown = [f"{n}: {x}" for n, x in given.items() if n not in map(str, numbers) or x not in self.names]
        if unknown or len(set(given.values())) != len(given):
            raise DefinitionError(f"ligand {self.key}: ccd_atom_map does not fit the molecule ({', '.join(unknown) or 'a name occurs twice'})")
        if given and all(str(n) in given for n in numbers):
            return [given[str(n)] for n in numbers]
        found = rdFMCS.FindMCS([state, self.mol], bondCompare=rdFMCS.BondCompare.CompareAny, ringMatchesRingOnly=True,
                               timeout=30)
        if found.numAtoms < state.GetNumAtoms() - 1:
            raise DefinitionError(f"ligand {self.key}: the SMILES and the component {self.value} are different molecules")
        pattern = Chem.MolFromSmarts(found.smartsString)
        here = state.GetSubstructMatch(pattern)
        there = [self.mol.GetSubstructMatch(pattern)]
        if given:                              # equal atoms, also those that only the bond orders tell apart
            generic = Chem.AdjustQueryParameters.NoAdjustments()
            generic.makeBondsGeneric = True
            for p in (pattern, Chem.AdjustQueryProperties(pattern, generic)):
                there += self.mol.GetSubstructMatches(p, uniquify=False, maxMatches=10000)
        for match in there:
            out: list[str | None] = [None] * state.GetNumAtoms()
            for i, j in zip(here, match):
                out[i] = self.names[j]
            if all(x == given[str(n)] for n, x in zip(numbers, out) if str(n) in given):
                return out
        raise DefinitionError(f"ligand {self.key}: ccd_atom_map does not fit the bonds of {self.value}; map every atom")

    def name(self, atom: str) -> str:
        if atom in self.numbers:
            return self.numbers[atom]
        if atom in self.names:
            return atom
        if self.ion:
            return self.names[0]
        raise DefinitionError(f"ligand {self.key} has no atom {atom}; names: {', '.join(self.names)}")


class Reaction:
    """The proteins, the ligands and the geometry that a reactive complex must have."""

    def __init__(self, data: dict, dictionary: Path):
        unknown = set(data) - _KEYS
        if unknown:
            raise DefinitionError(f"unknown key(s) {sorted(unknown)}; known: {sorted(_KEYS)}")
        for key in ("case", "proteins", "ligands"):
            if not data.get(key):
                raise DefinitionError(f"the definition needs {key}")
        if not data.get("contacts") and not data.get("bonds"):
            raise DefinitionError("the definition needs contacts, or bonds to the protein")
        self.data = data
        self.case = str(data["case"])
        keys = [x["key"] for x in [*data["proteins"], *data["ligands"]]]
        if len(set(keys)) != len(keys) or len(keys) > 26:
            raise DefinitionError("proteins and ligands need different keys, 26 at most")
        substrate = data.get("substrate")
        if substrate is not None and substrate not in [d["key"] for d in data["ligands"]]:
            raise DefinitionError(f"substrate {substrate} is not one of the ligands")
        letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.proteins = {p["key"]: p for p in data["proteins"]}
        self.protein_chain = {k: next(letters) for k in self.proteins}
        self.ligands = {d["key"]: Ligand(d, substrate, dictionary) for d in data["ligands"]}
        self.ligand_chain = {k: next(letters) for k in self.ligands}
        self.substrate = substrate or next(iter(self.ligands))
        self.contacts = [dict(c) for c in data.get("contacts") or []]
        self.angles = [dict(a) for a in data.get("angles") or []]
        self.bonds = []                            # [["P@3", "B:T502@N"]]: a group of the enzyme written as a ligand
        for bond in data.get("bonds") or []:
            if not isinstance(bond, (list, tuple)) or len(bond) != 2 or sum(":" in str(t).split("@")[0] for t in bond) != 1:
                raise DefinitionError(f"a bond joins an atom of a ligand and one of a protein: {bond}")
            self.bonds.append(sorted(bond, key=lambda t: ":" in t.split("@")[0]))
        for c in self.contacts:
            if c.get("type") not in CONTACT_TYPES or "a" not in c or "b" not in c:
                raise DefinitionError(f"a contact needs a, b and one of the types {CONTACT_TYPES}: {c}")
            if set(c) - _CONTACT_KEYS:
                raise DefinitionError(f"unknown key(s) {sorted(set(c) - _CONTACT_KEYS)} in contact {c}; "
                                      f"known: {sorted(_CONTACT_KEYS)}")
        for a in self.angles:
            if a.get("type") not in ANGLE_TYPES or not {"a", "b", "c"} <= set(a):
                raise DefinitionError(f"an angle needs a, b, c and one of the types {ANGLE_TYPES}: {a}")
            if set(a) - {"type", "a", "b", "c", "note"}:
                raise DefinitionError(f"unknown key(s) {sorted(set(a) - {'type', 'a', 'b', 'c', 'note'})} in angle {a}")
        for g in data.get("equivalent_together") or []:
            if not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in g):
                raise DefinitionError("equivalent_together is a list of groups, each a list of pairs: "
                                      "[[[S@1, S@2], [S@3, S@4]]]")
        for t in itertools.chain(*self.bonds):     # every atom that is named must exist
            self.atom(t)
        for m in self.readings():
            for t in [*(c[k] for c in self.contacts for k in "ab"), *(a[k] for a in self.angles for k in "abc")]:
                self.atom(m.get(t, t))
        for c in self.contacts:
            for t in c.get("a_any_of") or []:
                self.atom(t)
            if c["type"] == "hydride":
                key, name = c["a"].split("@", 1)
                donor = self.ligands[key] if key in self.ligands else None
                if donor is None or not 1 <= donor.mol.GetAtomWithIdx(donor.names.index(donor.name(name))).GetDegree() <= 3:
                    raise DefinitionError(f"contact {c}: a is the ligand carbon that gives the hydride")
        self._faces = self._find_faces()
        stereo = data.get("stereo") or {}
        self.face_undecided = bool(stereo.get("product_smiles")) and not self._faces

    # ---- atoms
    def _numbering(self, key: str) -> list[tuple[int, int]]:
        p = self.proteins[key]
        return [tuple(x) for x in p.get("numbering_offsets") or [[1, int(p.get("first_residue", 1))]]]

    def index(self, key: str, author: int) -> int:
        """Position in the sequence, from 1, of a residue in the author's numbering."""
        parts = self._numbering(key)
        ends = [start for start, _ in parts[1:]] + [len(self.proteins[key]["sequence"]) + 1]
        for (start, number), end in zip(parts, ends):
            if number <= author < number + end - start:
                return start + author - number
        raise DefinitionError(f"protein {key} has no residue {author}")

    def author_number(self, key: str, index: int) -> int:
        start, number = [x for x in self._numbering(key) if x[0] <= index][-1]
        return number + index - start

    def atom(self, t: str) -> tuple[str, int, str]:
        """(chain in the model, position in the chain, atom name)"""
        where, sep, name = t.partition("@")
        if not sep:
            raise DefinitionError(f"atom {t}: write it as LIGAND@ATOM or CHAIN:RESIDUE@ATOM")
        if ":" in where:
            key, residue = where.split(":")
            if key not in self.proteins:
                raise DefinitionError(f"atom {t}: there is no protein {key}")
            i, sequence = self.index(key, int(residue[1:])), self.proteins[key]["sequence"]
            if sequence[i - 1] != residue[0]:
                raise DefinitionError(f"atom {t}: the sequence has {sequence[i - 1]} there")
            return self.protein_chain[key], i, name
        if where not in self.ligands:
            raise DefinitionError(f"atom {t}: there is no ligand {where}")
        return self.ligand_chain[where], 1, self.ligands[where].name(name)

    def bond_length(self, a: str, b: str) -> float:
        """Usual length (A) of a single bond between two atoms: the sum of their covalent radii."""
        from rdkit import Chem

        table = Chem.GetPeriodicTable()

        def radius(t):
            chain, _, name = self.atom(t)
            for key, c in self.ligand_chain.items():
                if c == chain:
                    lig = self.ligands[key]
                    return table.GetRcovalent(lig.mol.GetAtomWithIdx(lig.names.index(name)).GetAtomicNum())
            return table.GetRcovalent("Se" if name == "SE" else name[0])
        return radius(a) + radius(b)

    def contact_kind(self, c: dict) -> str:
        """The key of the distance limits: a hydrogen abstraction depends on what takes the hydrogen."""
        if c["type"] != "hat":
            return c["type"]
        where, name = c["b"].split("@", 1)
        if ":" in where:       # a Cys, Tyr or Gly radical; the lysine of a halogenase passes on HOCl or HOBr, which needs room
            return "hat_metal" if name.startswith("N") else "hat_radical"
        lig = self.ligands[where]
        element = lig.mol.GetAtomWithIdx(lig.names.index(lig.name(name))).GetSymbol()
        return "hat_radical" if element == "C" else "hat_metal"

    def readings(self) -> list[dict[str, str]]:
        """Ways to read the atoms: {atom of the definition: equivalent atom}."""
        used = {c[k] for c in self.contacts for k in "ab"} | {a[k] for a in self.angles for k in "abc"}
        groups = []
        for g in self.data.get("equivalent_atoms") or []:
            hit = [x for x in g if x in used]
            if hit:
                groups.append([dict(zip(hit, p)) for p in itertools.permutations(g, len(hit))])
        for c in self.contacts:
            for k in "ab":
                other = c.get(k + "_alternatives")
                if other:
                    groups.append([{}] + [{c[k]: x} for x in other if x != c[k]])
        for g in self.data.get("equivalent_together") or []:     # [["C1", "C2"], ["CL1", "CL2"]]
            groups.append([{}, {k: v for a, b in g for k, v in ((a, b), (b, a))}])
        out: list[dict[str, str]] = []
        for combo in itertools.product(*groups):
            m: dict[str, str] = {}
            for g in combo:
                m.update(g)
            if m not in out:
                out.append(m)
        return out or [{}]

    # ---- the face that the new bond comes to
    def faces(self) -> list[tuple[str, str, str, str, int]]:
        """(centre, arriving atom, x, y, sign of dihedral(arriving, centre, x, y))"""
        return self._faces

    def _find_faces(self) -> list[tuple[str, str, str, str, int]]:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdFMCS

        stereo = self.data.get("stereo")
        if not stereo or not stereo.get("product_smiles"):
            return []
        product = Chem.MolFromSmiles(stereo["product_smiles"])
        if product is None:
            raise DefinitionError("cannot read stereo.product_smiles")
        full = Chem.AddHs(product)
        if AllChem.EmbedMolecule(full, randomSeed=7) != 0 and \
                AllChem.EmbedMolecule(full, randomSeed=7, useRandomCoords=True) != 0:
            raise DefinitionError("no 3D structure for stereo.product_smiles")
        xyz = full.GetConformer().GetPositions()

        def sign(c, new, x, y) -> int:
            o = xyz[c.GetIdx()]
            return int(np.sign((xyz[new.GetIdx()] - o) @ np.cross(xyz[x.GetIdx()] - o, xyz[y.GetIdx()] - o))) * _SIDE

        moved = [a for a in full.GetAtoms() if a.GetIsotope() == 2 and a.GetSymbol() == "H"]
        if moved:                                  # hydride transfer: the side of the hydrogen written as 2H
            c = moved[0].GetNeighbors()[0]
            hydride = [x for x in self.contacts if x["type"] == "hydride"]
            near = [n for n in c.GetNeighbors() if n.GetSymbol() != "H"][:2]
            if len(hydride) != 1 or len(near) != 2:
                return []
            source, centre = hydride[0]["a"], hydride[0]["b"]
            key, name = centre.split("@", 1)
            numbers = self.ligands[key].numbers if key in self.ligands else {}
            wanted = [str(a.GetAtomMapNum()) for a in (c, *near)]
            if any(n not in numbers for n in wanted) or numbers[wanted[0]] != self.ligands[key].name(name):
                return []
            return [(centre, source, f"{key}@{wanted[1]}", f"{key}@{wanted[2]}", sign(c, moved[0], *near))]
        # a trigonal carbon of the substrate that becomes a stereocentre
        out = []
        lig = self.ligands[self.substrate]
        number = {v: k for k, v in lig.numbers.items()}
        found = rdFMCS.FindMCS([lig.mol, product], bondCompare=rdFMCS.BondCompare.CompareAny, timeout=30)
        pattern = Chem.MolFromSmarts(found.smartsString)
        before = {b: a for a, b in zip(lig.mol.GetSubstructMatch(pattern), product.GetSubstructMatch(pattern))}
        mapped = {a.GetIdx(): lig.names.index(lig.numbers[str(a.GetAtomMapNum())]) for a in product.GetAtoms()
                  if str(a.GetAtomMapNum()) in lig.numbers}
        if set(mapped.values()) == set(range(lig.mol.GetNumAtoms())) and len(mapped) == lig.mol.GetNumAtoms():
            before = mapped                    # the map numbers tell equal ends of a molecule apart
        for ct in self.contacts:
            if ct["type"] != "form":
                continue
            for centre, source in ((ct["a"], ct["b"]), (ct["b"], ct["a"])):
                if centre.split("@")[0] != self.substrate or ":" in source:
                    continue
                name = lig.name(centre.split("@", 1)[1])
                rows = [b for b, a in before.items() if lig.names[a] == name]
                if not rows:
                    continue
                old = lig.mol.GetAtomWithIdx(before[rows[0]])
                if old.GetHybridization() != Chem.HybridizationType.SP2 or \
                        product.GetAtomWithIdx(rows[0]).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                    continue
                c = full.GetAtomWithIdx(rows[0])
                old_neighbours = {x.GetIdx() for x in old.GetNeighbors()}
                near = [x for x in c.GetNeighbors() if x.GetSymbol() != "H"]
                keep = [x for x in near if before.get(x.GetIdx()) in old_neighbours]
                new = [x for x in near if x.GetIdx() not in {k.GetIdx() for k in keep}]
                if len(new) != 1 or len(keep) < 2:
                    continue
                x, y = keep[:2]
                nx, ny = (f"{self.substrate}@{number.get(lig.names[before[v.GetIdx()]], lig.names[before[v.GetIdx()]])}"
                          for v in (x, y))
                out.append((centre, source, nx, ny, sign(c, new[0], x, y)))
        return out

    # ---- check of a model
    def _same_chains(self) -> list[dict[str, str]]:
        """Chains of one sequence may come out in any order, except those that a ligand is bonded to."""
        keys = list(self.proteins)
        bonded = {b.split(":")[0] for _, b in self.bonds}

        def what(k):
            return self.proteins[k]["sequence"], self.proteins[k].get("modifications") or []
        return [{a: self.protein_chain[b] for a, b in zip(keys, p)} for p in itertools.permutations(keys)
                if all(what(a) == what(b) and (a == b or a not in bonded) for a, b in zip(keys, p))]

    def wrong_stereo(self, model: dict) -> list[str]:
        """Stereocentres and double bonds, as LIGAND@ATOM, that differ from the SMILES.

        Without conformer restraints, Boltz-2 often inverts centres. Phosphorus is left out, because the SMILES cannot
        tell its equivalent oxygens apart in a model, and so are atoms that are bonded to a metal.
        """
        from rdkit import Chem
        from rdkit.Geometry import Point3D

        cis = (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
        trans = (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS)
        out = []
        for key, lig in self.ligands.items():
            mol, names = (lig.state, lig.state_names) if lig.state is not None and None not in lig.state_names \
                else (lig.mol, lig.names)
            if lig.ion:
                continue
            at_metal = {n.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in IONIC_RADII_A for n in a.GetNeighbors()}
            residue = model[self.ligand_chain[key]][0][1]
            xyz = [residue[n] for n in names]
            found = Chem.Mol(mol)
            conformer = Chem.Conformer(mol.GetNumAtoms())
            for i, x in enumerate(xyz):
                conformer.SetAtomPosition(i, Point3D(*(float(v) for v in x)))
            found.RemoveAllConformers()
            found.AddConformer(conformer, assignId=True)
            Chem.AssignAtomChiralTagsFromStructure(found, replaceExistingTags=True)
            for a, b in zip(mol.GetAtoms(), found.GetAtoms()):
                if a.GetSymbol() in ("C", "S") and a.GetIdx() not in at_metal and a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED \
                        and a.GetChiralTag() != b.GetChiralTag():
                    out.append(f"{key}@{names[a.GetIdx()]}")
            for b in mol.GetBonds():
                if b.GetStereo() in cis + trans and not at_metal & {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}:
                    first, last = b.GetStereoAtoms()
                    i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                    if (abs(dihedral(xyz[first], xyz[i], xyz[j], xyz[last])) < math.pi / 2) != (b.GetStereo() in cis):
                        out.append(f"{key}@{names[i]}={names[j]}")
        return out

    def check(self, model: dict) -> dict:
        """Conditions that ``model`` (see `read_model`) misses, the measured values, clashes and the chain order."""
        cl = self.split_clashes(model)
        clashes = cl["substrate_clashes"] + cl["receptor_severe_clashes"]
        missed, _, text, chains = min(self._chain_orders_scored(model), key=lambda r: r[:2])
        stereo = self.wrong_stereo(model)
        return {"missed": missed, "geometry": text, "clashes": clashes,
                "substrate_clashes": cl["substrate_clashes"],
                "receptor_clashes": cl["receptor_clashes"],
                "receptor_severe_clashes": cl["receptor_severe_clashes"],
                "closest_contact_A": round(cl["substrate_closest_A"], 2),
                "receptor_closest_A": round(cl["receptor_closest_A"], 2) if cl["receptor_closest_A"] is not None else None,
                "wrong_stereo": stereo, "chains": chains, "ok": missed == 0 and clashes == 0 and not stereo}

    def _chain_orders_scored(self, model: dict) -> list[tuple[int, float, str, dict[str, str]]]:
        """(conditions missed, total contact distance, measured values, chain map) per order of equal chains."""
        first, rows = self.protein_chain, []
        try:
            for chains in self._same_chains():
                self.protein_chain = chains
                missed, total, text = self._geometry_scored(model)
                rows.append((missed, total, text, chains))
        finally:
            self.protein_chain = first
        return rows

    def chain_orders(self, model: dict) -> list[tuple[int, str, dict[str, str]]]:
        """(conditions missed, measured values, chain of every protein) for each order of the equal chains."""
        return [(missed, text, chains) for missed, _, text, chains in self._chain_orders_scored(model)]

    def _geometry(self, model: dict) -> tuple[int, str]:
        missed, _, text = self._geometry_scored(model)
        return missed, text

    def _geometry_scored(self, model: dict) -> tuple[int, float, str]:
        def xyz(t):
            chain, i, name = self.atom(t)
            return model[chain][i - 1][1][name]

        best = None
        for m in self.readings():
            def q(t, m=m):
                return xyz(m.get(t, t))
            text, missed, total = [], 0, 0.0
            for c in self.contacts:
                kind = self.contact_kind(c)
                d = min(float(np.linalg.norm(q(a) - q(c["b"]))) for a in c.get("a_any_of") or [c["a"]])
                text.append(f"{kind} {d:.2f}")
                missed += d > COFOLD_LIMIT_A[kind]
                total += d
            for a in self.angles:
                v = angle(q(a["a"]), q(a["b"]), q(a["c"]))
                text.append(f"{a['type']} {v:.0f}")
                if a["type"] == "inline":
                    missed += v < COFOLD_IN_LINE_MIN_DEG
                else:
                    missed += not COFOLD_CARBONYL_DEG[0] <= v <= COFOLD_CARBONYL_DEG[1]
            for centre, source, x, y, sign in self._faces:
                v = math.degrees(dihedral(q(source), q(centre), q(x), q(y)))
                text.append(f"face {v:.0f}")
                missed += v * sign <= 0
            for c in self.contacts:
                if c["type"] == "hydride":
                    v = self._hydride_angle(model, m.get(c["a"], c["a"]), q(c["b"]))
                    if v is not None:
                        text.append(f"CHC {v:.0f}")
                        missed += v < COFOLD_HYDRIDE_MIN_DEG
            if best is None or (missed, total) < best[:2]:
                best = (missed, total, "; ".join(text))
        return best[0], best[1], best[2]

    def _hydride_angle(self, model: dict, donor: str, acceptor) -> float | None:
        """C-H...C with the hydrogen at its ideal place on the donor; the best one of a CH2 or a CH3."""
        where, name = donor.split("@", 1)
        if ":" in where:
            return None
        lig = self.ligands[where]
        i = lig.names.index(lig.name(name))
        residue = model[self.ligand_chain[where]][0][1]
        o = residue[lig.names[i]]
        v = [residue[lig.names[n.GetIdx()]] - o for n in lig.mol.GetAtomWithIdx(i).GetNeighbors()]
        v = [x / np.linalg.norm(x) for x in v]
        if len(v) == 3:
            hydrogens = [-sum(v)]
        elif len(v) == 2:
            b, p = -(v[0] + v[1]), np.cross(v[0], v[1])
            b, p = b / np.linalg.norm(b), p / np.linalg.norm(p)
            hydrogens = [b * 0.577 + p * 0.816, b * 0.577 - p * 0.816]
        elif len(v) == 1:                      # a methyl group turns until a hydrogen points to the acceptor
            side = (acceptor - o) - (acceptor - o) @ v[0] * v[0]
            hydrogens = [-0.333 * v[0] + 0.943 * side / max(np.linalg.norm(side), 1e-6)]
        else:
            return None
        return max(angle(o, o + 1.09 * h / np.linalg.norm(h), acceptor) for h in hydrogens)

    def split_clashes(self, model: dict) -> dict:
        """Close contacts of the substrate (< `COFOLD_CLASH_A`) and of non-substrate ligands separately.

        Non-substrate ligands (cofactors, water) reject a model only when they severely interpenetrate another
        receptor molecule (< `COFOLD_RECEPTOR_CLASH_A`); contacts up to `COFOLD_CLASH_A` are counted for warning."""
        sub_chain = self.ligand_chain[self.substrate]
        ligand_chains = set(self.ligand_chain.values())
        joined = {self.atom(a)[0]: self.atom(b)[0] for a, b in self.bonds}     # one molecule with the protein
        atoms = [(chain, x) for chain, residues in model.items() for _, xyz, elements in residues
                 for name, x in xyz.items() if elements[name] not in _NO_CLASH]
        xyz = np.array([x for _, x in atoms])
        molecule = np.array([joined.get(c, c) for c, _ in atoms])
        sub_mol = joined.get(sub_chain, sub_chain)
        n_sub, sub_near = 0, 99.0
        n_rec, n_rec_sev, rec_near, has_rec_lig = 0, 0, 99.0, False
        for chain, x in atoms:
            if chain == sub_chain:
                d = np.linalg.norm(xyz - x, axis=1)[molecule != sub_mol]
                sub_near = min(sub_near, float(d.min(initial=99.0)))
                n_sub += int((d < COFOLD_CLASH_A).sum())
            elif chain in ligand_chains:
                has_rec_lig = True
                m_this = joined.get(chain, chain)
                d = np.linalg.norm(xyz - x, axis=1)[(molecule != m_this) & (molecule != sub_mol)]
                rec_near = min(rec_near, float(d.min(initial=99.0)))
                n_rec += int((d < COFOLD_CLASH_A).sum())
                n_rec_sev += int((d < COFOLD_RECEPTOR_CLASH_A).sum())
        return {
            "substrate_clashes": n_sub,
            "substrate_closest_A": sub_near,
            "receptor_clashes": n_rec,
            "receptor_severe_clashes": n_rec_sev,
            "receptor_closest_A": rec_near if has_rec_lig else None,
        }

    def clashes(self, model: dict) -> tuple[int, float]:
        """Rejecting close contacts (substrate < `COFOLD_CLASH_A` plus severe receptor ligand < `COFOLD_RECEPTOR_CLASH_A`)
        and the closest substrate contact."""
        cl = self.split_clashes(model)
        return cl["substrate_clashes"] + cl["receptor_severe_clashes"], cl["substrate_closest_A"]

    def _substrate_symmetry(self) -> tuple[list[list[int]], list[list[int]]]:
        """(exchanges of equal atoms, groups of end atoms that may change places in each of them).

        End atoms N, O and S at one neighbour are equal whatever their charge and bond order. They are kept
        apart from the exchanges, because a molecule with six phosphates has more than 100,000 of these."""
        from rdkit import Chem

        mol, graph, ends = self.ligands[self.substrate].mol, Chem.RWMol(), {}
        for a in mol.GetAtoms():
            if a.GetDegree() == 1 and a.GetSymbol() in "NOS":
                ends.setdefault((a.GetNeighbors()[0].GetIdx(), a.GetSymbol()), []).append(a.GetIdx())
        groups = [g for g in ends.values() if len(g) > 1]
        rank = {i: k for g in groups for k, i in enumerate(g, 1)}
        for a in mol.GetAtoms():
            b = Chem.Atom(a.GetAtomicNum())
            end = a.GetDegree() == 1 and a.GetSymbol() in "NOS"
            b.SetIsotope(rank.get(a.GetIdx(), 1) if end else 10 + 5 * a.GetDegree() + a.GetTotalNumHs())
            b.SetNoImplicit(True)
            graph.AddAtom(b)
        for b in mol.GetBonds():
            graph.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
        g = graph.GetMol()
        lig = self.ligands[self.substrate]
        fixed = [lig.names.index(lig.name(t.split("@", 1)[1])) for b in self.bonds for t in b
                 if t.split("@", 1)[0] == self.substrate]
        exchanges = [list(m) for m in g.GetSubstructMatches(g, uniquify=False, maxMatches=5000)]
        return [m for m in exchanges if all(m[i] == i for i in fixed)], [x for x in groups if not set(x) & set(fixed)]

    def placement_distances(self, model: dict, others: list[dict]) -> list[float]:
        """RMSD (A) of the substrate between ``model`` and each of ``others``, after a fit of the CA atoms
        within 10 A of the substrate, or of the whole protein if there are fewer than 4. Equal atoms and equal
        chains may change places."""
        lig, chain = self.ligands[self.substrate], self.ligand_chain[self.substrate]
        exchanges, groups = self._substrate_symmetry()
        single = [i for i in range(len(lig.names)) if not any(i in g for g in groups)]

        def place(m):
            return np.array([m[chain][0][1][n] for n in lig.names])

        def alphas(m, c):
            return np.array([r[1].get("CA", np.full(3, np.nan)) for r in m[c]])
        x = place(model)
        near = {k: np.flatnonzero((np.linalg.norm(alphas(model, c)[:, None] - x[None], axis=2) < 10).any(1))
                for k, c in self.protein_chain.items()}
        if sum(len(v) for v in near.values()) < 4:
            near = {k: np.arange(len(alphas(model, c))) for k, c in self.protein_chain.items()}
        goal = np.vstack([alphas(model, c)[near[k]] for k, c in self.protein_chain.items()])
        out = []
        for m in others:
            y, found = place(m), []
            for chains in self._same_chains():
                p = np.vstack([alphas(m, chains[k])[near[k]] for k in self.protein_chain])
                known = np.isfinite(p).all(1) & np.isfinite(goal).all(1)
                pc, qc = p[known].mean(0), goal[known].mean(0)
                u, _, vt = np.linalg.svd((p[known] - pc).T @ (goal[known] - qc))
                r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
                d = ((((y - pc) @ r.T + qc)[:, None] - x[None]) ** 2).sum(2)        # atoms of m, atoms of model
                for s in exchanges:
                    total = sum(d[s[i], i] for i in single)
                    total += sum(min(sum(d[s[a], b] for a, b in zip(g, q)) for q in itertools.permutations(g)) for g in groups)
                    found.append(float(np.sqrt(total / len(x))))
            out.append(min(found))
        return out

    def chain_contacts(self, model: dict) -> int:
        """Pairs of atoms of two protein chains closer than 2 A, without the sulfur pairs of disulfides."""
        from scipy.spatial import cKDTree

        chains = [[(x, e[n]) for _, xyz, e in model[c] for n, x in xyz.items() if e[n] not in _NO_CLASH]
                  for c in self.protein_chain.values()]
        trees = [cKDTree(np.array([x for x, _ in c])) for c in chains]
        return sum(chains[a][i][1] != "S" or chains[b][j][1] != "S"
                   for a, b in itertools.combinations(range(len(chains)), 2)
                   for i, near in enumerate(trees[a].query_ball_tree(trees[b], 2.0)) for j in near)

    def fit_names(self, models: list[dict]) -> list[bool]:
        """Whether the ligands of each model have the bonds of the definition. Names of another RDKit version are wrong in
        every model, and the restraints then hold other atoms, so stop if no model fits; a single one is distorted."""
        wrong = [self._wrong_bonds(m) for m in models]
        if wrong and all(wrong):
            raise RuntimeError(f"{wrong[0]}. Boltz-2 names the atoms by their RDKit rank; "
                               "use the same RDKit version in both environments, or more seeds if the model is distorted")
        return [not w for w in wrong]

    def _wrong_bonds(self, model: dict) -> str:
        for key, lig in self.ligands.items():
            residue = model.get(self.ligand_chain[key], [(None, {}, {})])[0]
            missing = [n for n in lig.names if n not in residue[1]]
            stretched, collapsed = [], []
            if not missing:
                for b in lig.mol.GetBonds():
                    n1, n2 = lig.names[b.GetBeginAtomIdx()], lig.names[b.GetEndAtomIdx()]
                    d = float(np.linalg.norm(residue[1][n1] - residue[1][n2]))
                    if d > 2.8:
                        stretched.append(f"{n1}-{n2}")
                    elif d < 0.7:
                        collapsed.append(f"{n1}-{n2}")
            bad = collapsed + stretched
            if (missing and len(missing) == len(lig.names)) or collapsed or len(stretched) > max(1, lig.mol.GetNumBonds() // 10):
                return f"ligand {key}: the atom names in the model do not fit its bonds ({', '.join((missing or bad)[:5])})"
        return ""


def read_model(path: Path) -> dict:
    """{chain: [(residue name, {atom: xyz}, {atom: element})]} of the first model."""
    import gemmi

    out: dict[str, list] = {}
    for chain in gemmi.read_structure(str(path))[0]:
        for res in chain:
            out.setdefault(chain.name, []).append(
                (res.name, {a.name: np.array(a.pos.tolist()) for a in res},
                 {a.name: a.element.name.upper() for a in res}))
    return out


def load_definition(path: Path) -> dict:
    """The YAML or JSON file, with paths of alignments resolved against its directory."""
    import yaml

    text = Path(path).read_text()
    data = json.loads(text) if Path(path).suffix == ".json" else yaml.safe_load(text)
    if not isinstance(data, dict):
        raise DefinitionError(f"{path} is not a mapping")
    for p in data.get("proteins") or []:
        msa = p.get("msa")
        if msa and msa != "empty" and not Path(msa).is_absolute():
            p["msa"] = str((Path(path).parent / msa).resolve())
    return data
