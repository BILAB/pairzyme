"""Docking of a substrate into a predicted complex, with and without an attraction between the reacting atoms.

The receptor is a model of Boltz-2 without its substrate: protein, cofactors, metals and the other molecules stay.
For the attraction, the reacting atoms get atom types that nothing else in the system uses. gnina then takes their
radii and roles from ``--custom_atoms`` and the attraction from ``--custom_scoring``, so that only these atoms feel it.
The score without the attraction is computed afterwards with the original types.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .gnina import GNINA_BINARY, parse_gnina_pdbqt, run_gnina
from .receptor_hbond import roles_of_molecule
from .receptor_prep import receptor_pdb_to_pdbqt

log = logging.getLogger(__name__)

PULL_KCAL = -5.0
PULL_WELLS = ((0.6, 0.7), (2.0, 0.3))           # (width in Å, share): a narrow well and a wide one that leads to it
PULL_GOAL_A = {"form": 3.2, "hydride": 3.4, "proton": 3.0, "metal": 2.1, "hat_metal": 4.3, "hat_radical": 3.5,
               "carbonyl": 3.6}
"""Distances (Å) that are attractive, inside the limits of an accepted model. The same for every reaction."""

_BOND_A = {"C": 1.50, "N": 1.47, "O": 1.45, "S": 1.81, "P": 1.62, "CL": 1.79, "SE": 1.95}
_TAGS = {"B": "Boron", "I": "Iodine", "Br": "Bromine", "F": "Fluorine", "Fe": "Iron", "Ca": "Calcium", "Mn": "Manganese",
         "Cl": "Chlorine"}
_VINA = ("-0.035579 gauss(o=0,_w=0.5,_c=8)\n-0.005156 gauss(o=3,_w=2,_c=8)\n0.840245 repulsion(o=0,_c=8)\n"
         "-0.035069 hydrophobic(g=0.5,_b=1.5,_c=8)\n-0.587439 non_dir_h_bond(g=-0.7,_b=0,_c=8)\n1.923 num_tors_div\n")
_COVALENT_A = {"C": 0.77, "A": 0.77, "N": 0.75, "NA": 0.75, "O": 0.73, "OA": 0.73, "S": 1.02, "SA": 1.02, "P": 1.06,
               "F": 0.71, "Cl": 0.99, "Br": 1.14, "I": 1.33, "Mg": 1.30, "Zn": 1.31}      # the table of gnina
_PLAIN_TYPES = {"S": "Sulfur", "SA": "SulfurAcceptor", "P": "Phosphorus", "Cl": "Chlorine", "Mg": "Magnesium", "Zn": "Zinc",
                "Fe": "Iron", "Mn": "Manganese", "Ca": "Calcium", "F": "Fluorine", "Br": "Bromine", "I": "Iodine"}


def _is_atom(line: str) -> bool:
    return line.startswith(("ATOM", "HETATM"))


def _xyz(line: str) -> np.ndarray:
    return np.array([float(line[k:k + 8]) for k in (30, 38, 46)])


# --------------------------------------------------------------------------- what is pulled together


def pulled_pairs(rx) -> list[tuple[tuple, tuple, float]]:
    """(place, place, distance) of the reacting atoms, one of them in the substrate. A place is (chain, position in the
    chain, atom names), with equal atoms side by side. The most important ones come first."""
    equal = {}
    for group in rx.data.get("equivalent_atoms") or []:
        for t in group:
            equal[t] = group

    def place(t, any_of=None):
        chain, i, _ = rx.atom(t)
        return chain, i, tuple(sorted({rx.atom(y)[2] for x in any_of or [t] for y in equal.get(x, [x])}))

    def element(t):
        chain, _, name = rx.atom(t)
        for key, c in rx.ligand_chain.items():
            if c == chain:
                lig = rx.ligands[key]
                return lig.mol.GetAtomWithIdx(lig.names.index(name)).GetSymbol().upper()
        return name[0]
    out = [(place(c["a"], c.get("a_any_of")), place(c["b"]), PULL_GOAL_A[rx.contact_kind(c)]) for c in rx.contacts]
    for a in rx.angles:
        if a["type"] == "inline":       # attacking and leaving atom, seen across the centre
            d = PULL_GOAL_A["form"] + 0.98 * (1.61 if element(a["b"]) == "P" else _BOND_A.get(element(a["c"]), 1.5))
        else:
            d = PULL_GOAL_A["carbonyl"]
        out.append((place(a["a"]), place(a["c"]), d))
    own = rx.ligand_chain[rx.substrate]
    return [x for x in out if (x[0][0] == own) != (x[1][0] == own)]


def _joined(pairs: list[tuple[tuple, tuple, float]]) -> list[tuple[tuple, tuple, float]]:
    """The same pairs, with places that share an atom made one place: an atom can carry one tag only."""
    groups: list[tuple[str, int, set[str]]] = []
    for chain, i, names in (p for a, b, _ in pairs for p in (a, b)):
        same = [g for g in groups if g[:2] == (chain, i) and g[2] & set(names)]
        groups = [g for g in groups if g not in same] + [(chain, i, set(names).union(*(g[2] for g in same)))]

    def place(p):
        chain, i, names = next(g for g in groups if g[:2] == p[:2] and g[2] >= set(p[2]))
        return chain, i, tuple(sorted(names))
    return [(place(a), place(b), d) for a, b, d in pairs]


def _inner_pairs(rx) -> list[tuple[int, int]]:
    """Atoms of the substrate that react with each other, by index in the molecule."""
    own, lig = rx.ligand_chain[rx.substrate], rx.ligands[rx.substrate]
    at = [(rx.atom(c["a"]), rx.atom(c["b"])) for c in rx.contacts if c["type"] == "form"]
    return [(lig.state_names.index(a[2]), lig.state_names.index(b[2])) for a, b in at if a[0] == own == b[0]]


def receptor_roles(rx) -> dict[tuple[str, str, str], tuple[bool, bool]]:
    """Hydrogen-bond roles that the residue names do not tell: cofactors, and side chains that move a proton."""
    out = {}
    for key, lig in rx.ligands.items():
        if key == rx.substrate:
            continue
        for mol, names in ((lig.mol, lig.names), (lig.state, lig.state_names)):
            if mol is not None:
                for i, role in roles_of_molecule(mol).items():
                    if names[i]:
                        out[rx.ligand_chain[key], "1", names[i]] = role
    both = {"D": ("OD1", "OD2"), "E": ("OE1", "OE2")}
    for c in rx.contacts:
        for t, gives in ((c["a"], True), (c["b"], False)) if c["type"] == "proton" else ():
            if ":" not in t.split("@")[0]:
                continue
            chain, i, name = rx.atom(t)
            residue = t.split(":")[1][0]
            if residue in both:
                out.update({(chain, str(i), o): (True, gives) for o in both[residue]})
            elif residue == "H":
                out[chain, str(i), name] = (not gives, gives)
                out[chain, str(i), {"ND1": "NE2", "NE2": "ND1"}[name]] = (False, True)
            elif residue == "K":
                out[chain, str(i), name] = (not gives, True)
    return out


# --------------------------------------------------------------------------- files


def write_receptor(rx, model: dict, path: Path) -> None:
    """The model without the substrate, with its own chain names and positions as residue numbers."""
    from .assembly import _pdb_name

    lines, serial = [], 0
    proteins = set(rx.protein_chain.values())
    for chain, residues in model.items():
        if chain == rx.ligand_chain[rx.substrate]:
            continue
        record = "ATOM  " if chain in proteins else "HETATM"
        for i, (name, xyz, elements) in enumerate(residues, 1):
            for atom, x in xyz.items():
                serial += 1
                lines.append(f"{record}{serial % 100000:5d} {_pdb_name(atom, elements[atom])} {name[:3]:>3s} {chain}{i:4d}    "
                             f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {elements[atom]:>2s}")
        lines.append("TER")
    path.write_text("\n".join(lines) + "\nEND\n")


def conformers(mol, count: int, seed: int = 7) -> list:
    """Up to ``count`` starting shapes with hydrogens. They differ in the shape of their rings, which docking keeps;
    a molecule without flexible rings has one."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    def relaxed(ids, m):
        good = AllChem.UFFHasAllMoleculeParams(m)
        out = []
        for i in ids:
            energy = 0.0
            if good:
                field = AllChem.UFFGetMoleculeForceField(m, confId=i)
                field.Minimize(maxIts=1000)
                energy = field.CalcEnergy()
            out.append((energy, i))
        return sorted(out)
    full = Chem.AddHs(mol)
    ring = sorted({i for r in mol.GetRingInfo().AtomRings() for i in r
                   if not all(mol.GetAtomWithIdx(k).GetIsAromatic() for k in r)})
    tries = 40 if ring and count > 1 else 1
    ids = list(AllChem.EmbedMultipleConfs(full, tries, randomSeed=seed)) or \
        list(AllChem.EmbedMultipleConfs(full, tries, randomSeed=seed, useRandomCoords=True))
    if not ids:
        raise RuntimeError("RDKit found no 3D structure for the substrate")
    # the ring atoms with what is bonded to them: axial and equatorial groups count as different shapes
    shape = sorted({n.GetIdx() for i in ring for n in mol.GetAtomWithIdx(i).GetNeighbors()} | set(ring))
    kept: list[int] = []
    rows = relaxed(ids, full)
    for energy, i in rows:
        if energy > rows[0][0] + 10.0 or len(kept) == count:
            break
        x = full.GetConformer(i).GetPositions()[shape] if shape else None
        if kept and (x is None or min(_fitted(x, full.GetConformer(k).GetPositions()[shape]) for k in kept) < 0.3):
            continue
        kept.append(i)
    return [Chem.Mol(full, confId=i) for i in kept]


def _fitted(p: np.ndarray, q: np.ndarray) -> float:
    a, b = p - p.mean(0), q - q.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max((a**2).sum() + (b**2).sum() - 2 * s.sum(), 0) / len(p)))


def near_conformers(mol, pairs: list[tuple[int, int]], count: int) -> list:
    """Shapes of a substrate that reacts with itself: the reacting atoms are 3.0 to 3.4 Å apart. Lowest energy first."""
    from rdkit import Chem, DistanceGeometry, rdBase
    from rdkit.Chem import rdDistGeom, rdForceFieldHelpers as ffh, rdMolAlign

    full = Chem.AddHs(mol)
    bounds = rdDistGeom.GetMoleculeBoundsMatrix(full)
    for i, j in pairs:
        bounds[min(i, j), max(i, j)], bounds[max(i, j), min(i, j)] = 3.4, 3.0
    if not DistanceGeometry.DoTriangleSmoothing(bounds):
        raise RuntimeError("the reacting atoms of the substrate cannot come close to each other")
    options = rdDistGeom.EmbedParameters()
    options.SetBoundsMat(bounds)
    options.randomSeed, options.useRandomCoords = 7, True
    rows = []
    with rdBase.BlockLogs():
        for i in rdDistGeom.EmbedMultipleConfs(full, 200, options):
            field = ffh.UFFGetMoleculeForceField(full, confId=i)
            for a, b in pairs:
                field.UFFAddDistanceConstraint(a, b, False, 3.0, 3.4, 100.0)
            field.Minimize(maxIts=2000)
            x = full.GetConformer(i).GetPositions()
            if all(np.linalg.norm(x[a] - x[b]) <= 3.6 for a, b in pairs):
                rows.append((ffh.UFFGetMoleculeForceField(full, confId=i).CalcEnergy(), i))
    heavy, kept = Chem.RemoveHs(full), []
    for _, i in sorted(rows):
        if all(rdMolAlign.GetBestRMS(Chem.Mol(heavy, confId=i), Chem.Mol(heavy, confId=k), i, k) > 0.5 for k in kept):
            kept.append(i)
        if len(kept) == count:
            break
    if not kept:
        raise RuntimeError("no shape of the substrate brings its reacting atoms together")
    return [Chem.Mol(full, confId=i) for i in kept]


def _without_selenium(mol):
    """A copy with sulfur in the place of selenium, for which gnina has no type."""
    from rdkit import Chem

    out = Chem.Mol(mol)
    for a in out.GetAtoms():
        if a.GetSymbol() == "Se":
            a.SetAtomicNum(16)
    return out


def write_ligand(mol, names: list[str], path: Path, frozen: list[tuple[int, int]] = ()) -> dict[int, str]:
    """PDBQT of the substrate, and the atom name of every serial number in it. ``frozen`` bonds do not turn."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    marked = _without_selenium(mol)
    for i in {i for b in frozen for i in b}:
        marked.GetAtomWithIdx(i).SetIsotope(200 + i)
    prep = MoleculePreparation(rigid_macrocycles=True,
                               rigidify_bonds_smarts=[f"[{200 + i}*]~[{200 + j}*]" for i, j in frozen],
                               rigidify_bonds_indices=[(0, 1)] * len(frozen))
    text, fine, error = PDBQTWriterLegacy.write_string(prep.prepare(marked)[0])
    if not fine:
        raise RuntimeError(f"meeko could not write the substrate: {error}")
    path.write_text(text)
    xyz = mol.GetConformer().GetPositions()[:len(names)]           # heavy atoms come first
    out = {}
    for line in filter(_is_atom, text.splitlines()):
        d = np.linalg.norm(xyz - _xyz(line), axis=1)
        if d.min() < 0.005:
            out[int(line[6:11])] = names[int(d.argmin())]
    if sorted(out.values()) != sorted(names):
        raise RuntimeError("the PDBQT of the substrate does not have its atoms")
    return out


# --------------------------------------------------------------------------- the attraction


def _type_table() -> dict[str, list[str]]:
    text = subprocess.run([GNINA_BINARY, "--print_atom_types"], capture_output=True, text=True).stdout
    return {ln.split()[0]: ln.split()[1:] for ln in text.splitlines() if ln and not ln.startswith("#")}


def _gnina_type(line: str, molecule: list[str]) -> str:
    """The name that gnina gives to an atom of a PDBQT; hydrogens and hetero atoms nearby decide."""
    kind = line[77:79].strip()
    near = [(x[77:79].strip(), float(np.linalg.norm(_xyz(x) - _xyz(line)))) for x in molecule if x is not line]
    donates = any(t == "HD" and d < 1.25 for t, d in near)
    if kind in ("C", "A"):
        polar = any(t not in ("C", "A", "H", "HD") and d < 1.1 * (0.77 + _COVALENT_A.get(t, 0.0)) for t, d in near)
        return ("Aliphatic" if kind == "C" else "Aromatic") + "CarbonXS" + ("Non" if polar else "") + "Hydrophobe"
    if kind in ("O", "OA"):
        return "OxygenXS" + ("DonorAcceptor" if donates else "Acceptor")
    if kind == "NA":
        return "NitrogenXS" + ("DonorAcceptor" if donates else "Acceptor")
    if kind == "N":
        return "NitrogenXSDonor" if donates else "Nitrogen"
    return _PLAIN_TYPES[kind]


class Attraction:
    """The tagged files for one receptor."""

    def __init__(self, rx, model: dict, receptor: Path, ligand_lines: list[str], names: dict[int, str], folder: Path):
        own = rx.ligand_chain[rx.substrate]
        rows = receptor.read_text().splitlines()
        atoms, ligand = [x for x in rows if _is_atom(x)], [x for x in ligand_lines if _is_atom(x)]
        used = {x[77:79].strip() for x in atoms + ligand}
        free = [t for t in _TAGS if t not in used]
        tag: dict[tuple, str] = {}
        self.pairs, self.left_out = [], []
        for a, b, d in _joined(pulled_pairs(rx)):
            new = [p for p in dict.fromkeys((a, b)) if p not in tag]
            if len(new) > len(free):
                self.left_out.append(f"{'/'.join(a[2])} - {'/'.join(b[2])}")
                continue
            tag.update({p: free.pop(0) for p in new})
            self.pairs.append((a, b, d))
        where = [(model[c][i - 1][1][n], t) for (c, i, group), t in tag.items() if c != own
                 for n in group if n in model[c][i - 1][1]]
        self.ligand_tag = {n: t for (c, _, group), t in tag.items() if c == own for n in group}
        kinds: dict[str, set[str]] = {}

        def mark(line, t, molecule):
            kinds.setdefault(t, set()).add(_gnina_type(line, molecule))
            return f"{line[:77]}{t:<2s}"
        out = []
        for x in rows:
            heavy = _is_atom(x) and x[77:79].strip() not in ("H", "HD")
            t = next((t for y, t in where if np.abs(y - _xyz(x)).max() < 0.002), None) if heavy else None
            out.append(mark(x, t, atoms) if t else x)
        for x in ligand:
            if names.get(int(x[6:11])) in self.ligand_tag:
                mark(x, self.ligand_tag[names[int(x[6:11])]], ligand)
        if set(kinds) != set(tag.values()):
            raise RuntimeError(f"reacting atoms are missing from the files of gnina: {sorted(set(tag.values()) - set(kinds))}")
        table = _type_table()
        radius, custom = {}, []
        for t, k in kinds.items():
            if len(k) > 1:              # equal atoms of the definition with different roles: the one that accepts
                k = {x for x in k if "Acceptor" in x} or k
            entry = table[sorted(k)[0]]
            custom.append(" ".join([_TAGS[t], *entry]))
            radius[t] = float(entry[5])
        terms = _VINA + "".join(
            f"{PULL_KCAL * share:.3f} atom_type_gaussian(t1={_TAGS[tag[a]]},t2={_TAGS[tag[b]]},"
            f"o={d - radius[tag[a]] - radius[tag[b]]:.3f},_w={width:.2f},_c=12)\n"
            for a, b, d in self.pairs for width, share in PULL_WELLS)
        self.receptor, self.plain = folder / "receptor_tagged.pdbqt", folder / "plain.txt"
        self.receptor.write_text("\n".join(out) + "\n")
        self.plain.write_text(_VINA)
        (folder / "atoms.txt").write_text("\n".join(custom) + "\n")
        (folder / "pull.txt").write_text(terms)
        self.arguments = ["--custom_atoms", str(folder / "atoms.txt"), "--custom_scoring"]
        self.scoring = str(folder / "pull.txt")

    def tagged(self, lines: list[str], names: dict[int, str]) -> str:
        return _tagged(lines, names, self.ligand_tag)


# --------------------------------------------------------------------------- docking


class Docking:
    """Everything needed to dock the substrate of ``rx`` into ``model`` and to score its poses there."""

    def __init__(self, rx, model: dict, folder: Path, *, shapes: int = 1):
        from rdkit import Chem

        self.rx, self.folder = rx, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        own, lig = rx.ligand_chain[rx.substrate], rx.ligands[rx.substrate]
        write_receptor(rx, model, self.folder / "receptor.pdb")
        self.receptor = receptor_pdb_to_pdbqt(self.folder / "receptor.pdb", self.folder / "receptor.pdbqt", strip=False,
                                              roles=receptor_roles(rx))
        mol = lig.state
        x = np.array(list(model[own][0][1].values()))
        self.box = {"center": [float(v) for v in x.mean(0)],
                    "size": [float(v) for v in np.maximum(18.0, np.ptp(x, axis=0) + 10.0)]}
        self.free, self.bent, self.pull = [], [], None
        self.bond = substrate_bond(rx)
        if self.bond:                           # gnina holds the bond, so no attraction is needed
            chain, i, name = self.bond[1]
            anchor = model[chain][i - 1][1][name]
            self.tethered = [_Tethered(rx, m, self.folder / f"tethered{k}.sdf", anchor)
                             for k, m in enumerate(conformers(mol, shapes))]
            return
        inner = _inner_pairs(rx)
        self.free = [self._ligand(m, f"free{k}") for k, m in enumerate(conformers(mol, shapes))]
        if inner:                               # shapes ready to react with themselves, for the runs with attraction
            paths = [Chem.GetShortestPath(mol, i, j) for i, j in inner]
            frozen = sorted({tuple(sorted(b)) for p in paths for b in zip(p, p[1:])})
            self.bent = [self._ligand(m, f"bent{k}", frozen) for k, m in enumerate(near_conformers(mol, inner, shapes))]
        path, lines, names = self.free[0]
        self.pull = Attraction(rx, model, self.receptor, lines, names, self.folder) if pulled_pairs(rx) or inner else None
        if self.pull:
            self._tags_are_neutral(lines, names)

    def _ligand(self, mol, stem: str, frozen=()):
        path = self.folder / f"{stem}.pdbqt"
        names = write_ligand(mol, list(self.rx.ligands[self.rx.substrate].state_names), path, frozen)
        return path, path.read_text().splitlines(), names

    def _gnina(self, receptor: Path, ligand: Path, out: Path, **kwargs) -> Path | None:
        """One search. None if it ends without a pose, which happens in a pocket that is too small."""
        try:
            return run_gnina(receptor, ligand, out, **self.box, timeout=7200, **kwargs)
        except RuntimeError as exc:
            if "wrote no pose" not in str(exc):
                raise
            log.warning("%s", exc)
            return None

    def _tags_are_neutral(self, lines, names) -> None:
        plain = _score("\n".join(lines) + "\n", self.receptor, self.box)
        tagged = _score(self.pull.tagged(lines, names), self.pull.receptor, self.box,
                        [*self.pull.arguments, str(self.pull.plain)])
        if abs(plain - tagged) > 1e-3:
            raise RuntimeError(f"the tags of the reacting atoms change the score from {plain} to {tagged}")

    def run(self, seed: int, turn: int, *, pull: bool, modes: int, exhaustiveness: int, cpu: int) -> list[dict]:
        """Poses of one gnina run, with the score of the search and the coordinates in the order of the PDBQT."""
        if self.bond:
            lig = self.tethered[turn % len(self.tethered)]
            chain, i, name = self.bond[1]
            out = self._gnina(self.receptor, lig.path, self.folder / f"s{seed}_bonded.sdf", num_modes=2 * modes,
                              exhaustiveness=exhaustiveness, cpu=cpu, seed=seed,
                              extra_args=["--no_gpu", "--covalent_rec_atom", f"{chain}:{i}:{name}",
                                          "--covalent_lig_atom_pattern", lig.pattern])
            return [{**p, "pull": False, "seed": seed, "shape": lig.path.stem} for p in lig.read(out)] if out else []
        shapes = self.bent if pull and self.bent else self.free
        path, lines, names = shapes[turn % len(shapes)]
        shape = path.stem
        extra, receptor = ["--no_gpu"], self.receptor
        stem = f"s{seed}_{'pull' if pull else 'plain'}"
        if pull:
            path = self.folder / f"{stem}_in.pdbqt"
            path.write_text(self.pull.tagged(lines, names))
            extra += [*self.pull.arguments, self.pull.scoring]
            receptor = self.pull.receptor
        out = self._gnina(receptor, path, self.folder / f"{stem}.pdbqt", num_modes=modes,
                          exhaustiveness=exhaustiveness, cpu=cpu, seed=seed, extra_args=extra)
        if out is None:
            return []
        order = [int(x[6:11]) for x in lines if _is_atom(x)]
        poses = []
        for p in parse_gnina_pdbqt(out):
            at = {int(x[6:11]): [round(float(v), 3) for v in _xyz(x)] for x in p.pdbqt_block.splitlines() if _is_atom(x)}
            if set(at) != set(order):
                raise RuntimeError(f"{out}: a pose does not have the atoms of the substrate")
            poses.append({"coordinates": [at[i] for i in order], "score": p.affinity, "pull": pull, "seed": seed,
                          "shape": shape})
        return poses


def substrate_bond(rx) -> tuple[tuple, tuple] | None:
    """(atom of the substrate, atom of the protein) if the state has a bond between them."""
    own = rx.ligand_chain[rx.substrate]
    found = [(a, b) if a[0] == own else (b, a) for a, b in ((rx.atom(x), rx.atom(y)) for x, y in rx.bonds) if own in (a[0], b[0])]
    if len(found) > 1:
        raise RuntimeError("the substrate has more than one bond to the protein, which gnina cannot dock")
    return found[0] if found else None


class _Tethered:
    """A substrate that is bonded to the protein, as an SDF file for the covalent docking of gnina."""

    def __init__(self, rx, mol, path: Path, anchor: np.ndarray):
        from rdkit import Chem

        self.path, self.names, self.anchor = path, list(rx.ligands[rx.substrate].state_names), anchor
        self.at = self.names.index(substrate_bond(rx)[0][2])
        self.xyz = mol.GetConformer().GetPositions()
        mol = _without_selenium(mol)
        self.heavy = Chem.RemoveHs(mol, sanitize=False)
        skeleton = Chem.RWMol()                 # elements and connections only: Open Babel reads bond orders its own way
        for a in self.heavy.GetAtoms():
            skeleton.AddAtom(Chem.AtomFromSmarts(f"[#{a.GetAtomicNum()}]"))
        for b in self.heavy.GetBonds():
            skeleton.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
            skeleton.ReplaceBond(skeleton.GetNumBonds() - 1, Chem.BondFromSmarts("~"))
        self.skeleton = skeleton.GetMol()
        self.pattern = Chem.MolToSmarts(self.skeleton, rootedAtAtom=self.at)
        Chem.MolToMolFile(mol, str(path))

    def _senses(self, x: np.ndarray) -> list[float]:
        """Signs of the stereocentres and of the double bonds with a fixed side, for atoms in the order of the substrate."""
        from rdkit import Chem

        out = []
        for a in self.heavy.GetAtoms():
            near = [n.GetIdx() for n in a.GetNeighbors()]
            if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED and len(near) > 2:
                out.append(np.sign(np.linalg.det(x[near[:3]] - x[a.GetIdx()])))
        for b in self.heavy.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing():
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                u = [n.GetIdx() for n in b.GetBeginAtom().GetNeighbors() if n.GetIdx() != j]
                v = [n.GetIdx() for n in b.GetEndAtom().GetNeighbors() if n.GetIdx() != i]
                if u and v:
                    out.append(np.sign((x[u[0]] - x[i]) @ (x[v[0]] - x[j])))
        return out

    def read(self, path: Path) -> list[dict]:
        """The poses with the atoms in the order of the substrate; Open Babel writes them in another one.

        Among equal atoms, such as the oxygens of a carboxylate, the bonded one is that next to the protein atom."""
        from rdkit import Chem, rdBase

        want, out = self._senses(self.xyz), []
        with rdBase.BlockLogs():                # Open Babel marks the file as 2D
            poses = [m for m in Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False) if m]
        if any(m.GetNumAtoms() == 0 for m in poses):        # seen for groups without a bond that turns
            log.warning("%s: gnina gave no coordinates for the bonded substrate", path)
        for m in filter(lambda m: m.GetNumAtoms(), poses):
            x = m.GetConformer().GetPositions()
            ways = m.GetSubstructMatches(self.skeleton, uniquify=False, maxMatches=5000)
            if not ways:
                raise RuntimeError(f"{path}: a pose does not have the atoms of the substrate")
            best = max(ways, key=lambda w: (sum(p == q for p, q in zip(self._senses(x[list(w)]), want)),
                                            -np.linalg.norm(x[w[self.at]] - self.anchor)))
            out.append({"coordinates": x[list(best)].round(3).tolist(), "score": float(m.GetProp("minimizedAffinity"))})
        return out


def _score(lines: str, receptor: Path, box: dict, extra=()) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        given, out = Path(tmp) / "in.pdbqt", Path(tmp) / "out.pdbqt"
        given.write_text(lines)
        run_gnina(receptor, given, out, **box, cpu=1, score_only=True, extra_args=["--no_gpu", *extra])
        return float(re.search(r"REMARK\s+(?:VINA RESULT:|minimizedAffinity)\s+([-\d.]+)", out.read_text())[1])


def plain_score(folder: Path, pose: dict) -> float:
    """The score (kcal/mol) of a pose that `dock` found in ``folder``, without the attraction."""
    if not pose["pull"]:
        return pose["score"]
    at, lines = iter(pose["coordinates"]), []
    for x in (Path(folder) / f"{pose['shape']}.pdbqt").read_text().splitlines():
        if _is_atom(x):
            a, b, c = next(at)
            x = f"{x[:30]}{a:8.3f}{b:8.3f}{c:8.3f}{x[54:]}"
        lines.append(x)
    box = json.loads((Path(folder) / "poses.json").read_text())["box"]
    return _score("\n".join(lines) + "\n", Path(folder) / "receptor.pdbqt", box)


def settle(rx, folder: Path, mol) -> tuple[dict[str, np.ndarray], float]:
    """Minimize a shape of the substrate, given in the frame of the receptor that `dock` used in ``folder``.

    The attraction between the reacting atoms acts here too. Returns the heavy atoms by name and the score with it."""
    folder = Path(folder)
    setup = json.loads((folder / "poses.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        given, out = Path(tmp) / "in.pdbqt", Path(tmp) / "out.pdbqt"
        names = write_ligand(mol, list(rx.ligands[rx.substrate].state_names), given)
        extra, receptor = ["--no_gpu"], folder / "receptor.pdbqt"
        if setup["tags"]:
            given.write_text(_tagged(given.read_text().splitlines(), names, setup["tags"]))
            extra += ["--custom_atoms", str(folder / "atoms.txt"), "--custom_scoring", str(folder / "pull.txt")]
            receptor = folder / "receptor_tagged.pdbqt"
        run_gnina(receptor, given, out, **setup["box"], cpu=1, minimize=True, extra_args=extra)
        text = out.read_text()
    xyz = {names[int(x[6:11])]: _xyz(x) for x in text.splitlines() if _is_atom(x) and int(x[6:11]) in names}
    return xyz, float(re.search(r"REMARK\s+(?:VINA RESULT:|minimizedAffinity)\s+([-\d.]+)", text)[1])


def _tagged(lines: list[str], names: dict[int, str], tags: dict[str, str]) -> str:
    """The PDBQT of the substrate with the tags on its reacting atoms."""
    return "\n".join(f"{x[:77]}{tags[names[int(x[6:11])]]:<2s}" if _is_atom(x) and names.get(int(x[6:11])) in tags else x
                     for x in lines) + "\n"


def _fingerprint(rx, model: dict) -> str:
    """What the poses depend on besides the settings: the receptor, the substrate and the reacting atoms."""
    own, lig = rx.ligand_chain[rx.substrate], rx.ligands[rx.substrate]
    rest = {c: [[name, {a: [round(float(v), 3) for v in x] for a, x in xyz.items()}] for name, xyz, _ in residues]
            for c, residues in model.items() if c != own}
    text = json.dumps([rest, lig.value, lig.names, pulled_pairs(rx), _inner_pairs(rx), rx.bonds,
                       sorted(map(repr, receptor_roles(rx).items()))])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def dock(rx, model: dict, folder: Path, *, seeds: list[int], modes: int, exhaustiveness: int, threads: int) -> list[dict]:
    """Poses in one receptor: every seed once without and once with the attraction. A finished folder is read again.
    A substrate with a bond to the protein is docked with that bond instead, for as many poses.

    ``pose["xyz"]`` holds the heavy atoms by name."""
    folder = Path(folder)
    kept = folder / "poses.json"
    settings = {"seeds": list(seeds), "modes": modes, "exhaustiveness": exhaustiveness, "system": _fingerprint(rx, model)}
    if not kept.exists():
        job = Docking(rx, model, folder, shapes=len(seeds))
        plan = [(s, k, pull) for k, s in enumerate(seeds) for pull in ((False, True) if job.pull else (False,))]
        workers = max(1, min(len(plan), threads // 2))
        with cf.ThreadPoolExecutor(workers) as pool:
            runs = list(pool.map(lambda x: job.run(x[0], x[1], pull=x[2], modes=modes, exhaustiveness=exhaustiveness,
                                                   cpu=max(1, threads // workers)), plan))
        names = {path.stem: [n.get(int(x[6:11])) for x in lines if _is_atom(x)] for path, lines, n in job.free + job.bent}
        names.update({x.path.stem: x.names for x in job.tethered} if job.bond else {})
        part = kept.with_suffix(".part")
        part.write_text(json.dumps({"settings": settings, "box": job.box, "names": names,
                                    "tags": job.pull.ligand_tag if job.pull else {},
                                    "not_pulled": job.pull.left_out if job.pull else [],
                                    "poses": [p for run in runs for p in run]}))
        part.replace(kept)
    data = json.loads(kept.read_text())
    if data["settings"] != settings:
        raise ValueError(f"{kept} was made with another receptor or other settings; use another output directory")
    if data["not_pulled"]:
        log.warning("%s: more reacting atoms than free atom types; docked without the attraction of %s", folder, ", ".join(data["not_pulled"]))
    for p in data["poses"]:
        p["xyz"] = {n: np.array(x) for n, x in zip(data["names"][p["shape"]], p["coordinates"]) if n}
    return data["poses"]
