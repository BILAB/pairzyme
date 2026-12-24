"""Reactant and product complexes that consist of several molecules.

``docking/coupled.py`` moves one ligand. Here a state is a list of molecules
(substrates, cofactors, waters, leaving groups, a modified residue) and the
mapped reaction SMILES says which atom goes where:

1. Every molecule of the mapped SMILES is paired with one entry of the state.
   A molecule too many or too few stops the build.
2. Seed state: molecules that are already in the receptor keep their place;
   the others are docked one after another, each against the receptor plus the
   molecules placed before it. Poses are ranked by affinity and by the
   distances of the atom pairs that will be bonded.
3. Other state: its molecules start from conformers fitted to the seed-state
   positions of the same atoms, and are relaxed together. New bonds pull the
   fragments together while the other atoms stay near their seed positions,
   out of contact with the pocket and at their metals.

Nothing here knows a particular cofactor or residue. The relaxation is a
geometric construction (UFF without electrostatics), not an energy ranking.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ..defaults import (
    DEFAULT_ASSEMBLY_CLASH_A,
    DEFAULT_ASSEMBLY_CONTACT_FACTOR,
    DEFAULT_ASSEMBLY_CONFORMERS,
    DEFAULT_ASSEMBLY_DUPLICATE_RMSD_A,
    DEFAULT_ASSEMBLY_FRAME_SHIFT_A,
    DEFAULT_ASSEMBLY_KEEP,
    DEFAULT_ASSEMBLY_NAC_SCORE_WEIGHT,
    DEFAULT_ASSEMBLY_NAC_TARGET_A,
    DEFAULT_ASSEMBLY_NAC_THRESHOLD_A,
    DEFAULT_ASSEMBLY_RELIEF_HOLDS,
    DEFAULT_ASSEMBLY_SEEDS,
    DEFAULT_GNINA_EXHAUSTIVENESS,
    DEFAULT_GNINA_NUM_MODES,
    DEFAULT_METAL_COORD_CUTOFF_A,
    DEFAULT_VDW_RADII,
)

from ..validation.qmmm_oracle import parse_residue_id, residue_id
from ..validation.structure_check import METALS as _METALS

log = logging.getLogger(__name__)



@dataclass(frozen=True)
class Entry:
    """One molecule of a state as written in the YAML."""

    sdf: Path | None = None
    residue: str | None = None     # "CHAIN:RESSEQ" in the receptor
    resname: str | None = None

    @property
    def label(self) -> str:
        return f"receptor residue {self.residue}" if self.sdf is None else self.sdf.name


@dataclass
class Component:
    """One molecule of a state: chemistry, atom map and place in the PDB."""

    mol: object                    # RDKit Mol with explicit H
    smiles: str
    maps: dict[int, int]           # map number -> atom row
    resname: str
    chain: str
    resseq: int
    names: dict[int, str]          # atom row -> PDB atom name
    icode: str = ""
    in_receptor: bool = False      # seed state: the coordinates come from the receptor
    linked: bool = False           # part of the protein chain (joined by a peptide bond)
    label: str = ""

    @property
    def residue(self) -> str:
        return f"{self.chain}:{self.resseq}{self.icode}"

    @property
    def heavy(self) -> list[int]:
        return [a.GetIdx() for a in self.mol.GetAtoms() if a.GetAtomicNum() > 1]


@dataclass
class Assembly:
    """Coordinates of the seed-state components, by component index."""

    xyz: dict[int, np.ndarray] = field(default_factory=dict)
    affinity: dict[int, float] = field(default_factory=dict)
    score: float = 0.0
    names: dict[int, dict[int, str]] = field(default_factory=dict)   # where they differ from the component's


@dataclass(frozen=True)
class AssemblySpec:
    states: dict[str, list[Entry]]
    mapped_smiles: dict[str, str]
    receptors: dict[str, Path]
    out_dir: Path
    pocket_center: tuple[float, float, float]
    pocket_size: tuple[float, float, float]
    seed_state: str = "R"
    case: str = ""
    contacts: tuple[tuple[int, int], ...] = ()   # map numbers to bring together besides the bonds to form
    angles: tuple[tuple[int, int, int, float], ...] = ()   # attacking, central, leaving atom, minimum degrees
    n_seeds: int = DEFAULT_ASSEMBLY_SEEDS
    keep: int = DEFAULT_ASSEMBLY_KEEP
    nac_threshold_aa: float = DEFAULT_ASSEMBLY_NAC_THRESHOLD_A
    nac_target_aa: float = DEFAULT_ASSEMBLY_NAC_TARGET_A
    nac_score_weight: float = DEFAULT_ASSEMBLY_NAC_SCORE_WEIGHT
    n_conformers: int = DEFAULT_ASSEMBLY_CONFORMERS
    num_modes: int = DEFAULT_GNINA_NUM_MODES
    exhaustiveness: int = DEFAULT_GNINA_EXHAUSTIVENESS
    cpu: int = 4
    seed: int = 42


# --------------------------------------------------------------------------- YAML


def parse_entry(value, base: Path | None = None) -> Entry:
    """``path.sdf``, ``receptor:CHAIN:RESSEQ`` or a mapping with sdf / residue / resname."""
    if isinstance(value, Entry):
        return value
    if isinstance(value, dict):
        unknown = set(value) - {"sdf", "residue", "resname"}
        if unknown or not (value.get("sdf") or value.get("residue")):
            raise ValueError(f"state entry needs sdf or residue (optional resname), got {value}")
        sdf, residue, resname = value.get("sdf"), value.get("residue"), value.get("resname")
    elif str(value).startswith("receptor:"):
        sdf, residue, resname = None, str(value)[len("receptor:"):], None
    else:
        sdf, residue, resname = value, None, None
    path = Path(str(sdf)) if sdf else None
    if path is not None and base is not None and not path.is_absolute():
        path = base / path
    if residue is not None:
        chain, number, icode = parse_residue_id(residue)
        residue = f"{chain}:{number}{icode}"
    if resname is not None and not re.fullmatch(r"[A-Za-z0-9]{1,3}", str(resname)):
        raise ValueError(f"residue name must have 1 to 3 letters or digits, got {resname!r}")
    return Entry(path, residue, str(resname).upper() if resname else None)


# --------------------------------------------------------------------------- PDB text


def _atom_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.startswith(("ATOM  ", "HETATM"))]


def _line_xyz(line: str) -> np.ndarray:
    return np.array([float(line[i:i + 8]) for i in (30, 38, 46)])


def _line_element(line: str) -> str:
    from ..validation.qmmm_oracle import _guess_element

    return (line[76:78].strip() or _guess_element(line[12:16])).upper()


_residue_key = residue_id


_PLACE = "REMARK place of residue "


def _without_residues(text: str, residues: set[str]) -> str:
    """Receptor text without the named residues and the records that point to them.

    A ``REMARK`` keeps the place of each residue, so that ``write_state`` can put
    a residue of the protein chain back between its neighbours.
    """
    from ..receptor.curator import _conect_serials, _link_residues, _ssbond_residues

    gone = {int(ln[6:11]) for ln in _atom_lines(text) if _residue_key(ln) in residues}
    out: list[str] = []
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM", "ANISOU")) and _residue_key(line) in residues:
            mark = _PLACE + _residue_key(line)
            if mark not in out:
                out.append(mark)
            continue
        if line.startswith(("LINK", "SSBOND")):
            ends = _link_residues(line) if line.startswith("LINK") else _ssbond_residues(line)
            if ends and any(f"{c.strip()}:{r.replace(' ', '')}" in residues for c, r in ends):
                continue
        if line.startswith("CONECT"):
            serials = _conect_serials(line)
            partners = [s for s in serials[1:] if s not in gone]
            if serials[0] in gone or not partners:
                continue
            line = "CONECT" + "".join(f"{s:5d}" for s in (serials[0], *partners))
        if line.startswith(("END", "MASTER")):
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def coordination(text: str, components: list[Component]) -> list[tuple]:
    """Contacts of the listed molecules with a metal that the receptor records (LINK or CONECT).

    Each end is ``("map", number)`` for an atom of a molecule, which may be in
    another place or molecule in the other state, or ``("atom", columns 13-27)``.
    """
    from ..receptor.curator import _conect_serials

    ends = {}
    for comp in components:
        for number, row in comp.maps.items():
            ends[comp.residue, comp.names[row]] = ("map", number)
    atoms = {int(ln[6:11]): ln for ln in _atom_lines(text)}
    by_place = {ln[12:16] + ln[17:27]: ln for ln in atoms.values()}

    def end(line):
        return ends.get((_residue_key(line), line[12:16].strip())) or ("atom", line[12:27])
    pairs = []
    for ln in text.splitlines():
        if ln.startswith("LINK  "):
            pairs.append((by_place.get(ln[12:16] + ln[17:27]), by_place.get(ln[42:46] + ln[47:57])))
        elif ln.startswith("CONECT"):
            serials = _conect_serials(ln)
            pairs += [(atoms.get(serials[0]), atoms.get(k)) for k in serials[1:]]
    out = {}
    for a, b in pairs:
        if a and b and (_line_element(a) in _METALS) != (_line_element(b) in _METALS):
            found = end(a), end(b)
            if "map" in (found[0][0], found[1][0]):
                out[frozenset(found)] = found
    return list(out.values())


def _link_records(contacts: list[tuple], parts: list[tuple[Component, np.ndarray]], atom_lines: list[str]) -> list[str]:
    """LINK records of the contacts that still are within coordination distance."""
    place = {("atom", ln[12:27]): ln for ln in atom_lines}
    where = {("map", m): (comp.residue, comp.names[row]) for comp, _ in parts for m, row in comp.maps.items()}
    named = {(_residue_key(ln), ln[12:16].strip()): ln for ln in atom_lines}
    out = []
    for ends in contacts:
        a, b = (named.get(where.get(e)) if e[0] == "map" else place.get(e) for e in ends)
        if a is None or b is None:
            continue
        d = float(np.linalg.norm(_line_xyz(a) - _line_xyz(b)))
        if d <= DEFAULT_METAL_COORD_CUTOFF_A:
            out.append(f"LINK        {a[12:27]}{'':15s}{b[12:27]}    1555   1555 {d:5.2f}")
    return out


def _pdb_name(name: str, element: str) -> str:
    return f"{name:<4s}" if len(name) >= 4 or len(element) == 2 else f" {name:<3s}"


def component_records(comp: Component, xyz: np.ndarray, first: int) -> tuple[list[str], list[str]]:
    """HETATM and CONECT lines (bond orders, formal charges) of one molecule.

    A residue of the protein chain is written without hydrogens: its SMILES
    ends at the peptide bonds, so the ones added there are not real.
    """
    from rdkit import Chem

    from ..pose_select import conect_lines
    from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS

    record = "ATOM  " if comp.linked and comp.resname in STANDARD_AMINO_ACIDS else "HETATM"
    kek = Chem.Mol(comp.mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    rows = comp.heavy if comp.linked else list(range(comp.mol.GetNumAtoms()))
    serial = {row: first + k for k, row in enumerate(rows)}
    if first + len(rows) - 1 > 99999:
        raise ValueError("PDB atom serial overflow; renumber the receptor first")
    atoms = []
    for row in rows:
        atom = kek.GetAtomWithIdx(row)
        el, q, p = atom.GetSymbol().upper(), atom.GetFormalCharge(), xyz[row]
        charge = f"{abs(q)}{'+' if q > 0 else '-'}" if q else ""
        atoms.append(f"{record}{serial[row]:5d} {_pdb_name(comp.names[row], el)} {comp.resname:>3s} "
                     f"{comp.chain or ' '}{comp.resseq:4d}{comp.icode or ' '}   {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                     f"  1.00  0.00          {el:>2s}{charge}")
    bonds = sorted((serial[b.GetBeginAtomIdx()], serial[b.GetEndAtomIdx()], int(b.GetBondTypeAsDouble()))
                   for b in kek.GetBonds()
                   if b.GetBeginAtomIdx() in serial and b.GetEndAtomIdx() in serial)
    numbers = sorted(serial.values())
    index = {s: i for i, s in enumerate(numbers)}
    return atoms, conect_lines([(index[a], index[b], o) for a, b, o in bonds], numbers)


def write_state(base_text: str, parts: list[tuple[Component, np.ndarray]], out: Path,
                contacts: list[tuple] = ()) -> Path:
    """Receptor text plus the given components, with all connection records at the end.

    A residue of the protein chain goes back to its place in the sequence; the
    other molecules follow the receptor, each after a TER. ``contacts``: see
    `coordination`.
    """
    from .merge import last_serial

    serial = last_serial(base_text.splitlines()) + 1
    conect = [ln for ln in base_text.splitlines() if ln.startswith("CONECT")]
    in_chain: dict[str, list[str]] = {}
    after: list[str] = []
    for comp, xyz in parts:
        atoms, bonds = component_records(comp, xyz, serial)
        serial += len(atoms)
        conect += bonds
        if comp.linked:
            in_chain[comp.residue] = atoms
        else:
            after += [*atoms, "TER"]
    lines: list[str] = []
    for line in base_text.splitlines():
        if line.startswith(_PLACE):
            lines += in_chain.pop(line[len(_PLACE):], [])
        elif not line.startswith(("CONECT", "END")):
            lines.append(line)
    if in_chain:
        raise ValueError(f"no place in the receptor for residue(s) {sorted(in_chain)}")
    if lines and not lines[-1].startswith("TER"):
        lines.append("TER")
    links = _link_records(contacts, parts, _atom_lines("\n".join([*lines, *after])))
    first = next((i for i, ln in enumerate(lines) if ln.startswith(("ATOM", "HETATM"))), len(lines))
    out.write_text("\n".join([*lines[:first], *links, *lines[first:], *after, *conect, "END"]) + "\n")
    return out


# --------------------------------------------------------------------------- components


def _plain(mol):
    """Copy without map numbers."""
    from rdkit import Chem

    out = Chem.Mol(mol)
    for atom in out.GetAtoms():
        atom.SetAtomMapNum(0)
    return out


def _canonical(mol) -> str:
    from rdkit import Chem

    return Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(_plain(Chem.RemoveHs(mol)))))


def _same_molecule(mol, ref) -> bool:
    """Same graph, charges, hydrogens, and the stereochemistry that ``ref`` specifies."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    a, b = _plain(Chem.RemoveHs(mol)), _plain(Chem.RemoveHs(ref))
    return (rdMolDescriptors.CalcMolFormula(a) == rdMolDescriptors.CalcMolFormula(b)
            and a.GetNumBonds() == b.GetNumBonds()
            and a.HasSubstructMatch(b, useChirality=True))


def _names(mol, given: dict[int, str] | None = None) -> dict[int, str]:
    names, count = dict(given or {}), {}
    used = set(names.values())
    for atom in mol.GetAtoms():
        if atom.GetIdx() in names:
            continue
        el = atom.GetSymbol()          # Cl1, not CL1: antechamber and tleap tell the case
        while True:
            count[el] = count.get(el, 0) + 1
            name = f"{el}{count[el]}"
            if name not in used:
                break
        if len(name) > 4:
            raise ValueError(f"atom name {name} does not fit the PDB format")
        names[atom.GetIdx()] = name
        used.add(name)
    return names


def _read_sdf(path: Path):
    from rdkit import Chem

    records = Chem.SDMolSupplier(str(path), removeHs=False)
    mol = records[0] if len(records) else None
    if mol is None:
        raise ValueError(f"cannot read {path}")
    if len(records) > 1 or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError(f"{path} holds several molecules; list one SDF per molecule")
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def _residue_coordinates(lines: list[str], fragment, label: str) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Positions and names of the fragment's atoms in a receptor residue (heavy atoms)."""
    from rdkit import Chem

    from ..pose_select import BondAssignError, match_smiles

    heavy = [ln for ln in lines if _line_element(ln) not in {"H", "D"}]
    elems = [_line_element(ln) for ln in heavy]
    xyz = np.array([_line_xyz(ln) for ln in heavy])
    names = [ln[12:16].strip() for ln in heavy]
    known = None
    if {"N", "CA", "C", "O"} <= set(names):
        # a residue of a chain, written from N to C=O: the backbone is known by its names
        backbone = _plain(fragment).GetSubstructMatches(Chem.MolFromSmarts("[N][C;!$(C=O)][CX3;H1]=O"))
        if len(backbone) == 1:
            known = {i: names.index(n) for i, n in zip(backbone[0], ("N", "CA", "C", "O"))}
    try:
        _, match = match_smiles(elems, xyz, _plain(fragment), known=known)
    except BondAssignError as exc:
        raise ValueError(f"{label} is not the molecule of the mapped SMILES ({exc})") from exc
    return ({i: xyz[k] for i, k in enumerate(match)},
            {i: heavy[k][12:16].strip() for i, k in enumerate(match)})


def _with_coordinates(fragment, position: dict[int, np.ndarray]):
    """Fragment with explicit H, heavy atoms at ``position``; atom order is kept."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    mol = Chem.Mol(fragment)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in position.items():
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol.AddConformer(conf, assignId=True)
    return Chem.AddHs(mol, addCoords=True)


def _fragments(smiles: str, state: str) -> list:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse the mapped SMILES of state {state}")
    numbers = [a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetAtomMapNum()]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"the mapped SMILES of state {state} repeats an atom map number")
    return list(Chem.GetMolFrags(mol, asMols=True))


def load_components(state: str, entries: list[Entry], mapped_smiles: str, receptor_text: str,
                    *, seed_state: bool, seed: list[Component] | None = None,
                    changed: list[dict] | None = None, box: tuple | None = None) -> list[Component]:
    """Pair every molecule of the mapped SMILES with one entry of the state.

    Copies of the same molecule are taken in the order of the mapped SMILES,
    unless an SDF carries map numbers. ``seed``: the components of the seed
    state, by which a residue without an SDF is recognised in the other state.
    ``changed`` collects residues whose recorded charge or hydrogens differ
    from the SMILES. ``box`` (centre, size) is where a second copy is refused.
    """
    from rdkit import Chem

    from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, chain_residues

    fragments = _fragments(mapped_smiles, state)
    if len(fragments) != len(entries):
        raise ValueError(
            f"state {state}: the mapped SMILES has {len(fragments)} molecules "
            f"({', '.join(_canonical(f) for f in fragments)}) but the YAML lists {len(entries)} "
            f"({', '.join(e.label for e in entries)}). List every molecule; write "
            "receptor:CHAIN:RESSEQ for one that is already in the receptor")
    by_residue: dict[str, list[str]] = {}
    for line in _atom_lines(receptor_text):
        by_residue.setdefault(_residue_key(line), []).append(line)
    in_chain = {_residue_key(k.rjust(27)) for k in chain_residues(_atom_lines(receptor_text))}
    chains = {ln[21:22] for ln in _atom_lines(receptor_text)}
    free = [c for c in "XYZABCDEFGHIJKLMNOPQRSTUVW" "abcdefghijklmnopqrstuvwxyz0123456789" if c not in chains]
    left = list(range(len(fragments)))
    out: list[Component | None] = [None] * len(entries)
    # molecules with an SDF are recognised by their structure, receptor residues by their atoms
    for k, entry in enumerate(entries):
        in_receptor = seed_state and entry.residue is not None
        if in_receptor:
            if entry.residue not in by_residue:
                raise ValueError(f"state {state}: no residue {entry.residue} in the receptor")
            lines, found, errors = by_residue[entry.residue], None, []
            for i in left:
                try:
                    found = (i, *_residue_coordinates(lines, fragments[i], entry.label))
                    break
                except ValueError as exc:
                    errors.append(str(exc))
            if found is None:
                raise ValueError(f"state {state}: " + (errors[-1] if errors else entry.label))
            i, position, given = found
            difference = _state_change(lines, fragments[i])
            if difference and changed is not None:
                changed.append({"residue": entry.residue, **difference})
            mol = _with_coordinates(fragments[i], position)
            Chem.AssignStereochemistryFrom3D(mol)
            if not _same_molecule(mol, fragments[i]):
                raise ValueError(f"state {state}: {entry.label} has another stereochemistry "
                                 f"({_canonical(mol)}) than the mapped SMILES ({_canonical(fragments[i])})")
        else:
            if entry.sdf is not None:
                given_mol = _read_sdf(entry.sdf)
                same = [i for i in left if _same_molecule(given_mol, fragments[i])]
                # map numbers in the SDF, on all atoms or only some, tell copies apart
                numbers = {a.GetAtomMapNum() for a in given_mol.GetAtoms()} - {0}
                same.sort(key=lambda i: bool(numbers - {a.GetAtomMapNum() for a in fragments[i].GetAtoms()}))
                i = same[0] if same else None
                if i is None:
                    raise ValueError(f"state {state}: {entry.sdf.name} ({_canonical(given_mol)}) is not a molecule of the "
                                     f"mapped SMILES ({', '.join(_canonical(fragments[i]) for i in left)})")
            else:
                i = None  # a residue in the other state: matched below, after the SDF entries
            mol, given = None, None
        if i is None:
            continue
        left.remove(i)
        out[k] = _component(entry, fragments[i], mol, given, state, by_residue, free, in_receptor, in_chain)
    for k, entry in enumerate(entries):
        if out[k] is None:
            before = {m for c in seed or [] if c.residue == entry.residue for m in c.maps}
            shared = {i: len(before & {a.GetAtomMapNum() for a in fragments[i].GetAtoms()}) for i in left}
            best = [i for i in left if shared[i] == max(shared.values())]
            if len(best) > 1:
                # a residue under another number than in the seed state: by its atoms
                best = [i for i in best if _readable(by_residue.get(entry.residue, []), fragments[i], entry.label)]
            if len(best) != 1:
                raise ValueError(f"state {state}: give an SDF for {entry.label}, so that it can be told "
                                 "apart from the other molecules")
            i = best[0]
            left.remove(i)
            out[k] = _component(entry, fragments[i], None, None, state, by_residue, free, False, in_chain)
    places = [c.residue for c in out]
    if len(set(places)) != len(places):
        raise ValueError(f"state {state}: two molecules are written to the same chain and residue number")
    for comp in out:
        if comp.resname in STANDARD_AMINO_ACIDS and not comp.linked:
            raise ValueError(f"state {state}: residue name {comp.resname} of {comp.label} is an amino "
                             "acid; set resname in the YAML")
    if seed_state:
        _refuse_duplicates(state, out, entries, {k: v for k, v in by_residue.items() if k not in in_chain}, box)
    return out


def _readable(lines: list[str], fragment, label: str) -> bool:
    try:
        return bool(lines) and bool(_residue_coordinates(lines, fragment, label))
    except ValueError:
        return False


def _state_change(lines: list[str], fragment) -> dict | None:
    """Charge and hydrogens recorded for a receptor residue, if they differ from the SMILES."""
    from rdkit import Chem

    texts = [ln[78:80].strip() for ln in lines]
    charge = sum(int(t[0]) * (1 if t[1] == "+" else -1) for t in texts if len(t) == 2 and t[0].isdigit())
    hydrogens = sum(_line_element(ln) in {"H", "D"} for ln in lines)
    want_h = sum(a.GetTotalNumHs() for a in fragment.GetAtoms())
    out = {}
    if any(texts) and charge != Chem.GetFormalCharge(fragment):
        out["formal_charge"] = {"receptor": charge, "smiles": Chem.GetFormalCharge(fragment)}
    if hydrogens and hydrogens != want_h:
        out["hydrogens"] = {"receptor": hydrogens, "smiles": want_h}
    return out or None


def _component(entry, fragment, mol, given, state, by_residue, free, in_receptor, in_chain) -> Component:
    from rdkit import Chem

    if mol is None:
        mol = Chem.AddHs(fragment)
    maps = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    mol = _plain(mol)
    linked = False
    if entry.residue is not None:
        chain, resseq, icode = parse_residue_id(entry.residue)
        lines = by_residue.get(entry.residue, [])
        linked = entry.residue in in_chain
        resname = entry.resname or (lines[0][17:20].strip() if lines else None)
    else:
        if not free:
            raise ValueError("no free chain ID is left for the molecules")
        chain, resseq, icode = free.pop(0), 1, ""
        resname = entry.resname or re.sub(r"[^A-Za-z0-9]", "", entry.sdf.stem)[:3].upper()
    if not resname:
        raise ValueError(f"state {state}: set resname for {entry.label}")
    return Component(mol, _canonical(mol), maps, resname, chain, resseq, _names(mol, given),
                     icode, in_receptor, linked, entry.label)


def _refuse_duplicates(state, components, entries, by_residue, box) -> None:
    """A molecule to dock must not be in the pocket already. Water may: there usually are several."""
    from ..pose_select import BondAssignError, match_smiles

    used = {e.residue for e in entries if e.residue}

    def in_box(lines):
        return box is None or any(np.all(np.abs(_line_xyz(ln) - box[0]) <= np.array(box[1]) / 2) for ln in lines)
    for comp in components:
        if comp.in_receptor or comp.smiles == "O":
            continue
        for key, lines in by_residue.items():
            heavy = [ln for ln in lines if _line_element(ln) not in {"H", "D"}]
            if key in used or len(heavy) != len(comp.heavy) or not in_box(heavy):
                continue
            try:
                match_smiles([_line_element(ln) for ln in heavy],
                             np.array([_line_xyz(ln) for ln in heavy]), comp.smiles)
            except BondAssignError:
                continue
            raise ValueError(f"state {state}: {comp.label} is already in the receptor as residue {key}; "
                             f"write receptor:{key} to keep it there, or remove it from the receptor")


# --------------------------------------------------------------------------- reaction


@dataclass(frozen=True)
class BondChanges:
    forming: list[tuple[int, int]]    # map numbers, bonds only in the other state
    breaking: list[tuple[int, int]]   # map numbers, bonds only in the seed state


def bond_changes(mapped_seed: str, mapped_other: str) -> BondChanges:
    from ..aam.bond_changes import extract_bond_changes

    changes = extract_bond_changes(f"{mapped_seed}>>{mapped_other}")
    # a bond to an atom that is absent on one side is not a change of two mapped atoms
    from rdkit import Chem

    both = set.intersection(*({a.GetAtomMapNum() for a in Chem.MolFromSmiles(s).GetAtoms()}
                              for s in (mapped_seed, mapped_other))) - {0}
    pick = {kind: [(c.map_i, c.map_j) for c in changes if c.kind == kind and {c.map_i, c.map_j} <= both]
            for kind in ("forming", "breaking")}
    return BondChanges(pick["forming"], pick["breaking"])


def check_balance(seed: list[Component], other: list[Component]) -> None:
    """Every heavy atom needs a partner with the same element on the other side."""
    def table(components):
        out, loose = {}, []
        for c in components:
            rows = {row: m for m, row in c.maps.items()}
            for row in c.heavy:
                atom = c.mol.GetAtomWithIdx(row)
                el = (atom.GetSymbol(), atom.GetIsotope())
                if row in rows:
                    out[rows[row]] = el
                else:
                    loose.append(f"{c.label} {c.names[row]}")
        return out, loose
    (a, loose_a), (b, loose_b) = table(seed), table(other)
    problems = []
    if loose_a or loose_b:
        problems.append(f"atoms without a map number: {', '.join((loose_a + loose_b)[:8])}")
    if set(a) != set(b):
        problems.append(f"map numbers on one side only: {sorted(set(a) ^ set(b))[:12]}")
    wrong = [m for m in set(a) & set(b) if a[m] != b[m]]
    if wrong:
        problems.append(f"map numbers that change element or isotope: {sorted(wrong)[:12]}")
    if problems:
        raise ValueError("the reaction is not balanced: " + "; ".join(problems)
                         + ". Add the missing molecules (leaving group, water, proton acceptor) to both "
                           "the mapped SMILES and the states")


def _angle(a: np.ndarray, vertex: np.ndarray, b: np.ndarray) -> float:
    u, v = a - vertex, b - vertex
    return float(np.degrees(np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def reaction_geometry(position: dict[int, np.ndarray], changes: BondChanges) -> dict:
    """Distances of the bonds to form, and the angles to the bonds to break at the same atom."""
    out = {"distances": [], "angles": []}
    for i, j in changes.forming:
        out["distances"].append({"maps": [i, j],
                                 "distance_A": round(float(np.linalg.norm(position[i] - position[j])), 3)})
        for vertex, attack in ((i, j), (j, i)):
            for pair in changes.breaking:
                if vertex in pair:
                    leaving = pair[0] if pair[1] == vertex else pair[1]
                    if leaving == attack:
                        continue
                    out["angles"].append({"maps": [attack, vertex, leaving], "angle_deg": round(
                        _angle(position[attack], position[vertex], position[leaving]), 1)})
    return out


# --------------------------------------------------------------------------- seed state


def _own(comp: Component) -> np.ndarray:
    return np.array(comp.mol.GetConformer().GetPositions())


def _dock(comp: Component, receptor_pdb: Path, spec: AssemblySpec, work: Path, run_gnina_fn) -> list:
    """All poses of one molecule: (affinity, coordinates incl. H)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from .coupled import _pdbqt_coordinates_by_source
    from .gnina import parse_gnina_pdbqt
    from .meeko_prep import write_mol_pdbqt
    from .receptor_prep import receptor_pdb_to_pdbqt

    work.mkdir(parents=True, exist_ok=True)
    receptor = receptor_pdb_to_pdbqt(receptor_pdb, work / "receptor.pdbqt", strip=False)
    mol = Chem.Mol(comp.mol)
    if AllChem.EmbedMolecule(mol, randomSeed=spec.seed) != 0:
        if AllChem.EmbedMolecule(mol, randomSeed=spec.seed, useRandomCoords=True) != 0:
            raise ValueError(f"no 3D structure for {comp.label}")
    if AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol)
    ligand = write_mol_pdbqt(mol, work / "ligand.pdbqt")
    block = ligand.read_text()
    poses = []
    for k in range(spec.n_seeds):
        out = work / f"dock_seed{spec.seed + k}.pdbqt"
        run_gnina_fn(receptor, ligand, out, center=spec.pocket_center, size=spec.pocket_size,
                     num_modes=spec.num_modes, exhaustiveness=spec.exhaustiveness, cpu=spec.cpu,
                     seed=spec.seed + k)
        for pose in parse_gnina_pdbqt(out):
            rows = _pdbqt_coordinates_by_source(mol, block, pose.pdbqt_block)
            heavy = Chem.RemoveHs(mol)
            order = comp.heavy
            placed = _with_coordinates(heavy, {i: np.array(rows[row]) for i, row in enumerate(order)})
            poses.append((pose.affinity, _reorder_h(comp.mol, placed, order)))
    if not poses:
        raise RuntimeError(f"gnina returned no pose for {comp.label}")
    return poses


def _reorder_h(target, placed, order: list[int]) -> np.ndarray:
    """Coordinates of ``placed`` (heavy atoms first) in the atom order of ``target``."""
    pos = placed.GetConformer().GetPositions()
    xyz = np.zeros((target.GetNumAtoms(), 3))
    for i, row in enumerate(order):
        xyz[row] = pos[i]
        want = [n.GetIdx() for n in target.GetAtomWithIdx(row).GetNeighbors() if n.GetAtomicNum() == 1]
        have = [n.GetIdx() for n in placed.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() == 1]
        for a, b in zip(want, have, strict=True):
            xyz[a] = pos[b]
    return xyz


def _positions(components: list[Component], xyz: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """map number -> position, for the components that are placed."""
    return {m: xyz[k][row] for k, coords in xyz.items() for m, row in components[k].maps.items()}


def build_seed(components: list[Component], changes: BondChanges, base_text: str, spec: AssemblySpec,
               run_gnina_fn) -> tuple[list[Assembly], dict]:
    """Place all components of the seed state; the best ``keep`` assemblies, best first."""
    start, relief = relieve_contacts(components, base_text)
    if relief:
        log.warning("a molecule of the receptor overlapped with it and was moved: %s", relief)
    beams, report = [Assembly(start)], []
    reactive = {m for group in [*changes.forming, *changes.breaking, *spec.contacts,
                                *(a[:3] for a in spec.angles)] for m in group}
    for k in start:
        beams = [Assembly({**b.xyz, k: xyz}, names={**b.names, k: names})
                 for b in beams for xyz, names in _roles(components[k], start[k], reactive)]
    report_roles = len(beams)
    unmet = [_unmet(components, b, changes, spec) for b in beams]
    if all(unmet):
        raise RuntimeError(f"the molecules in the receptor do not meet the conditions: {'; '.join(unmet[0])}. "
                           "Correct their positions, or change nac_threshold_aa / angles")
    beams = [b for b, problem in zip(beams, unmet) if not problem]
    for k, comp in enumerate(components):
        if comp.in_receptor:
            continue
        found, closest, docked, narrow = [], float("inf"), {}, 0
        for beam in beams:
            # beams that differ only in the reading of the same atoms share the docking
            key = b"".join(_rows_sorted(beam.xyz[i][components[i].heavy]).tobytes() for i in sorted(beam.xyz))
            if key not in docked:
                work = spec.out_dir / "assembly" / f"{k + 1}_{comp.resname}" / f"start{len(docked) + 1}"
                work.mkdir(parents=True, exist_ok=True)
                receptor = write_state(base_text, _placed(components, beam), work / "receptor.pdb")
                docked[key] = _dock(comp, receptor, spec, work, run_gnina_fn)
            for affinity, xyz in docked[key]:
                position = _positions(components, {**beam.xyz, k: xyz})
                pairs = [p for p in [*changes.forming, *spec.contacts] if p[0] in position and p[1] in position
                         and (p[0] in comp.maps or p[1] in comp.maps)]
                d = [float(np.linalg.norm(position[i] - position[j])) for i, j in pairs]
                # the limit applies to bonds with a molecule placed before; a ring closure inside this
                # molecule is only scored, because its conformer may have to fold after docking
                between = [x for x, (i, j) in zip(d, pairs) if (i in comp.maps) != (j in comp.maps)]
                if between:
                    closest = min(closest, max(between))
                    if max(between) > spec.nac_threshold_aa:
                        continue
                if any({i, j, m} <= set(position) and {i, j, m} & set(comp.maps)
                       and _angle(position[i], position[j], position[m]) < least
                       for i, j, m, least in spec.angles):
                    narrow += 1
                    continue
                score = beam.score + affinity + spec.nac_score_weight * sum(
                    abs(x - spec.nac_target_aa) for x in d)
                found.append(Assembly({**beam.xyz, k: xyz}, {**beam.affinity, k: affinity}, score, beam.names))
        report.append({"component": comp.label, "poses_kept": len(found), "poses_below_angle": narrow,
                       "closest_reactive_distance_A": None if closest == float("inf") else round(closest, 3)})
        if not found and narrow:
            raise RuntimeError(f"{narrow} poses of {comp.label} are close enough but none reaches the "
                               "minimum angle; widen the search (n_seeds) or lower the angle")
        if not found:
            raise RuntimeError(
                f"no pose of {comp.label} brings the atoms to be bonded within {spec.nac_threshold_aa} A "
                f"(closest {closest:.2f} A); widen the search (n_seeds, pocket) or check the atom map")
        beams = _distinct(sorted(found, key=lambda a: a.score), components, k, spec.keep)
    if not report:
        # nothing was docked: prefer the reading with the shortest distances to react
        beams.sort(key=lambda b: sum(d["distance_A"] for d in reaction_geometry(
            _positions(components, b.xyz), changes)["distances"]))
    return beams[:spec.keep], {"receptor_contact_relief": relief, "readings_of_receptor_atoms": report_roles,
                               "docked": report}


def _unmet(components: list[Component], beam: Assembly, changes: BondChanges, spec: AssemblySpec) -> list[str]:
    """Distance and angle conditions between placed molecules that a beam does not meet."""
    position = _positions(components, beam.xyz)
    owner = {m: k for k in beam.xyz for m in components[k].maps}
    out = []
    for i, j in [*changes.forming, *spec.contacts]:
        if i in owner and j in owner and owner[i] != owner[j]:
            d = float(np.linalg.norm(position[i] - position[j]))
            if d > spec.nac_threshold_aa:
                out.append(f"atoms {i} and {j} are {d:.2f} A apart (limit {spec.nac_threshold_aa})")
    for i, j, m, least in spec.angles:
        if {i, j, m} <= set(owner):
            angle = _angle(position[i], position[j], position[m])
            if angle < least:
                out.append(f"the angle {i}-{j}-{m} is {angle:.0f} degrees (minimum {least:.0f})")
    return out


def _rows_sorted(x: np.ndarray) -> np.ndarray:
    """The rows in a fixed order, whole rows together."""
    x = np.round(x, 3)
    return x[np.lexsort(x.T[::-1])]


def _placed(components: list[Component], beam: Assembly) -> list[tuple[Component, np.ndarray]]:
    return [(replace(components[i], names=beam.names.get(i, components[i].names)), beam.xyz[i])
            for i in sorted(beam.xyz)]


def _distinct(found: list[Assembly], components: list[Component], k: int, keep: int) -> list[Assembly]:
    out: list[Assembly] = []
    heavy = components[k].heavy
    for a in found:
        # two readings of the same receptor atoms are one placement; the better score is kept
        same = any(all(np.allclose(_rows_sorted(a.xyz[i]), _rows_sorted(b.xyz[i])) for i in a.xyz if i != k)
                   and np.sqrt(((a.xyz[k][heavy] - b.xyz[k][heavy]) ** 2).sum(1).mean())
                   < DEFAULT_ASSEMBLY_DUPLICATE_RMSD_A for b in out)
        if not same:
            out.append(a)
        if len(out) == keep:
            break
    return out


# --------------------------------------------------------------------------- other state


def _bonded_maps(components: list[Component]) -> set[frozenset]:
    out = set()
    for c in components:
        rows = {row: m for m, row in c.maps.items()}
        for b in c.mol.GetBonds():
            i, j = rows.get(b.GetBeginAtomIdx()), rows.get(b.GetEndAtomIdx())
            if i and j:
                out.add(frozenset((i, j)))
    return out


def _equivalent_maps(comp: Component, seed_bonds: set[frozenset], limit: int = 2000) -> list[dict[int, int]]:
    """Relabelings of the component's map numbers that describe the same reaction.

    Two atoms may trade places only if they are equivalent in both states
    (e.g. the free oxygens of a phosphate).
    """
    rows = {row: m for m, row in comp.maps.items()}
    out = []
    for match in comp.mol.GetSubstructMatches(comp.mol, uniquify=False, useChirality=True, maxMatches=limit):
        swap = {rows[i]: rows[j] for i, j in enumerate(match) if i in rows}
        if swap in out:
            continue
        mine = {b for b in seed_bonds if b & set(swap)}
        if {frozenset(swap.get(m, m) for m in b) for b in mine} == mine:
            out.append(swap)
    return out or [{m: m for m in comp.maps}]


def _superpose(mobile: np.ndarray, target: np.ndarray, every: np.ndarray) -> tuple[np.ndarray, float]:
    """``every`` moved by the rigid fit of ``mobile`` onto ``target``, and the RMSD of the fit."""
    pc, qc = mobile.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((mobile - pc).T @ (target - qc))
    rot = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T)) or 1.0]) @ u.T
    rmsd = float(np.sqrt((((mobile - pc) @ rot.T + qc - target) ** 2).sum(1).mean()))
    return (every - pc) @ rot.T + qc, rmsd


def _starts(comp: Component, goal: dict[int, np.ndarray], seed_bonds, spec: AssemblySpec) -> list:
    """Conformers of one molecule fitted to the seed positions: (rmsd, xyz, {row: goal position})."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.Mol(comp.mol)
    mol.RemoveAllConformers()
    ids = list(AllChem.EmbedMultipleConfs(mol, spec.n_conformers, randomSeed=spec.seed))
    if not ids:
        ids = list(AllChem.EmbedMultipleConfs(mol, spec.n_conformers, randomSeed=spec.seed,
                                              useRandomCoords=True))
    if not ids:
        raise ValueError(f"no 3D structure for {comp.label}")
    out = []
    swaps = _equivalent_maps(comp, seed_bonds)
    maps = list(comp.maps)
    rows = [comp.maps[m] for m in maps]
    for cid in ids:
        xyz = np.array(mol.GetConformer(cid).GetPositions())
        best = None
        for swap in swaps:
            target = np.array([goal[swap[m]] for m in maps])
            moved, rmsd = _superpose(xyz[rows], target, xyz)
            if best is None or rmsd < best[0]:
                best = (rmsd, moved, {row: goal[swap[m]] for m, row in zip(maps, rows)}, swap)
        out.append(best)
    return sorted(out, key=lambda s: s[0])


@dataclass
class _Pocket:
    xyz: np.ndarray
    radius: np.ndarray
    metal: np.ndarray


def _pocket(base_text: str, goal: dict[int, np.ndarray], reach: float = 12.0) -> _Pocket:
    lines = [ln for ln in _atom_lines(base_text) if _line_element(ln) not in {"H", "D"}]
    xyz = np.array([_line_xyz(ln) for ln in lines]).reshape(-1, 3)
    near = np.array([np.linalg.norm(np.array(list(goal.values())) - p, axis=1).min() < reach for p in xyz],
                    dtype=bool)
    elements = [_line_element(ln) for ln, n in zip(lines, near) if n]
    return _Pocket(xyz[near], np.array([DEFAULT_VDW_RADII.get(e, 1.7) for e in elements]),
                   np.array([e in _METALS for e in elements], dtype=bool))


def _relax(components: list[Component], starts: list, pocket: _Pocket, linked_fixed: list[set[int]],
           holds: tuple[float, ...] = (5.0, 1.0, 0.2)):
    """Relax all molecules together. Returns (coordinates per component, energy terms, energy).

    ``holds``: successive force constants (kcal/mol/A^2) towards the seed
    positions; they hold the frame first and then let the new bonds close.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy.optimize import minimize

    whole, offsets = None, []
    for comp in components:
        offsets.append(0 if whole is None else whole.GetNumAtoms())
        whole = Chem.Mol(comp.mol) if whole is None else Chem.CombineMols(whole, comp.mol)
    whole = Chem.Mol(whole)
    whole.RemoveAllConformers()
    x0 = np.concatenate([s[1] for s in starts])
    conf = Chem.Conformer(whole.GetNumAtoms())
    conf.SetPositions(x0.astype(np.double))
    whole.AddConformer(conf, assignId=True)
    Chem.GetSymmSSSR(whole)
    whole.UpdatePropertyCache(strict=False)
    field_ = AllChem.UFFGetMoleculeForceField(whole, vdwThresh=100.0, ignoreInterfragInteractions=False)
    if field_ is None:
        raise ValueError("UFF has no parameters for a molecule of the other state")
    field_.Initialize()

    goal_rows = np.array([o + row for o, s in zip(offsets, starts) for row in s[2]])
    goal_xyz = np.array([p for s in starts for p in s[2].values()])
    stiff = np.array([row in fixed for s, fixed in zip(starts, linked_fixed) for row in s[2]])
    elements = [a.GetSymbol().upper() for a in whole.GetAtoms()]
    heavy = np.array([i for i, e in enumerate(elements) if e != "H"])
    radius = np.array([DEFAULT_VDW_RADII.get(elements[i], 1.7) for i in heavy])
    limit = DEFAULT_ASSEMBLY_CONTACT_FACTOR * (radius[:, None] + pocket.radius[None])
    # atoms that hold a metal in the seed state keep their distance to it
    ties = []
    for row, p in zip(goal_rows, goal_xyz):
        if elements[row] in {"O", "N", "S"} and pocket.metal.any():
            d = np.linalg.norm(pocket.xyz - p, axis=1)
            ties += [(int(row), int(m), float(d[m])) for m in np.nonzero(pocket.metal)[0]
                     if d[m] <= DEFAULT_METAL_COORD_CUTOFF_A]
    index = {int(r): i for i, r in enumerate(heavy)}
    for row, m, _ in ties:
        limit[index[row], m] = 0.0
    # a residue of the chain keeps the distances it has to its neighbours
    in_chain = np.array([c.linked for c, st in zip(components, starts) for _ in st[2]])
    for row, p, chain in zip(goal_rows, goal_xyz, in_chain):
        if chain and len(pocket.xyz) and int(row) in index:
            i = index[int(row)]
            limit[i] = np.minimum(limit[i], np.linalg.norm(pocket.xyz - p, axis=1))

    def terms(flat, k_goal):
        x = flat.reshape(-1, 3)
        e = field_.CalcEnergy(flat.tolist())
        g = np.array(field_.CalcGrad(flat.tolist())).reshape(-1, 3)
        k = np.where(stiff, 500.0, k_goal)
        dx = x[goal_rows] - goal_xyz
        e += float((k * (dx ** 2).sum(1)).sum())
        np.add.at(g, goal_rows, 2 * k[:, None] * dx)
        if len(pocket.xyz):
            delta = x[heavy][:, None] - pocket.xyz[None]
            d = np.maximum(np.linalg.norm(delta, axis=2), 1e-6)
            over = np.clip(limit - d, 0, None)
            e += float(50.0 * (over ** 2).sum())
            np.add.at(g, heavy, ((-100.0 * over / d)[..., None] * delta).sum(1))
        for row, m, d0 in ties:
            v = x[row] - pocket.xyz[m]
            d = max(float(np.linalg.norm(v)), 1e-6)
            e += 200.0 * (d - d0) ** 2
            g[row] += 400.0 * (d - d0) * v / d
        return e, g.ravel()

    flat = x0.ravel().astype(np.double)
    for k_goal in holds:
        flat = minimize(terms, flat, args=(k_goal,), jac=True, method="L-BFGS-B",
                        options={"maxiter": 400}).x
    x = flat.reshape(-1, 3)
    contacts = 0.0
    if len(pocket.xyz):
        d = np.linalg.norm(x[heavy][:, None] - pocket.xyz[None], axis=2)
        contacts = float(np.clip(limit - d, 0, None).sum())
    drift = np.linalg.norm(x[goal_rows] - goal_xyz, axis=1)
    info = {"uff_kcal_mol": round(float(field_.CalcEnergy(flat.tolist())), 2),
            "contact_overlap_A": round(contacts, 3),
            "mapped_atom_rmsd_A": round(float(np.sqrt((drift ** 2).mean())), 3),
            "mapped_atom_max_shift_A": round(float(drift.max()), 3)}
    bounds = [*offsets, whole.GetNumAtoms()]
    return [x[a:b] for a, b in zip(bounds, bounds[1:])], info, terms(flat, holds[-1])[0]


def build_other(components: list[Component], goal: dict[int, np.ndarray], seed_components: list[Component],
                base_text: str, spec: AssemblySpec) -> tuple[list[np.ndarray], dict]:
    """Coordinates of the other state's molecules from the seed-state positions of their atoms."""
    from rdkit import Chem

    seed_bonds = _bonded_maps(seed_components)
    pocket = _pocket(base_text, goal)
    options = [_starts(c, goal, seed_bonds, spec) for c in components]
    fixed = [{row for m, row in c.maps.items() if _is_backbone(seed_components, m)} for c in components]
    best = None
    for k in range(min(5, max(len(o) for o in options))):
        starts = [o[min(k, len(o) - 1)] for o in options]
        coords, info, energy = _relax(components, starts, pocket, fixed)
        if best is None or energy < best[2]:
            best = (coords, info, energy, [s[3] for s in starts])
    coords, info, _, swaps = best
    for comp, xyz in zip(components, coords):
        mol = Chem.Mol(comp.mol)
        mol.RemoveAllConformers()
        conf = Chem.Conformer(mol.GetNumAtoms())
        conf.SetPositions(xyz.astype(np.double))
        mol.AddConformer(conf, assignId=True)
        Chem.AssignStereochemistryFrom3D(mol)
        if not _same_molecule(mol, Chem.MolFromSmiles(comp.smiles)):
            raise ValueError(f"{comp.label}: the relaxed structure has another stereochemistry")
    # atoms that traded places keep the map number of the position they took
    for comp, swap in zip(components, swaps):
        comp.maps = {swap[m]: row for m, row in comp.maps.items()}
    return coords, info


def closest_contact(comp: Component, xyz: np.ndarray, base_text: str) -> float:
    """Shortest heavy-atom distance to the receptor; metals and the neighbours in the chain do not count."""
    best = float("inf")
    for line in _atom_lines(base_text):
        el = _line_element(line)
        if el in {"H", "D"} or el in _METALS or (
                comp.linked and line[21:22].strip() == comp.chain and abs(int(line[22:26]) - comp.resseq) <= 1):
            continue
        best = min(best, float(np.linalg.norm(xyz[comp.heavy] - _line_xyz(line), axis=1).min()))
    return best


def _roles(comp: Component, xyz: np.ndarray, reactive: set[int]) -> list[tuple[np.ndarray, dict[int, str]]]:
    """Ways to read a molecule of the receptor that differ in which atom is the reactive one.

    Coordinates do not tell C=O from C-O(-) of a carboxylate or phosphate, so
    each atom that the plain graph and the hydrogens allow is tried.
    """
    from ..pose_select import _plain_template

    rows = comp.heavy
    order = {row: i for i, row in enumerate(rows)}
    mol = comp.mol
    plain = _plain_template(_heavy_only(mol))
    wanted = [order[comp.maps[m]] for m in sorted(reactive & set(comp.maps))]

    def hydrogens(row):
        return [n.GetIdx() for n in mol.GetAtomWithIdx(row).GetNeighbors() if n.GetAtomicNum() == 1]
    out, seen = [], set()
    for match in plain.GetSubstructMatches(plain, uniquify=False, maxMatches=2000):
        key = tuple(match[i] for i in wanted)
        if key in seen or any(len(hydrogens(rows[i])) != len(hydrogens(rows[j])) for i, j in enumerate(match)):
            continue
        seen.add(key)
        new, names = xyz.copy(), dict(comp.names)
        for i, j in enumerate(match):
            new[rows[i]], names[rows[i]] = xyz[rows[j]], comp.names[rows[j]]
            for a, b in zip(hydrogens(rows[i]), hydrogens(rows[j])):
                new[a], names[a] = xyz[b], comp.names[b]
        out.append((new, names))
    return out


def _heavy_only(mol):
    from rdkit import Chem

    return Chem.RemoveHs(mol)


def relieve_contacts(components: list[Component], base_text: str) -> tuple[dict[int, np.ndarray], dict | None]:
    """Coordinates of the molecules that are already in the receptor, moved off atoms they overlap with.

    A modelled or superposed cofactor can come with such a contact. It is
    removed before anything is docked against the molecule, with the strongest
    hold that is enough; without a contact nothing is moved.
    """
    keys = [k for k, c in enumerate(components) if c.in_receptor]
    xyz = {k: _own(components[k]) for k in keys}
    before = {k: closest_contact(components[k], xyz[k], base_text) for k in keys}
    if min(before.values(), default=9.9) > DEFAULT_ASSEMBLY_CLASH_A:
        return xyz, None
    parts = [components[k] for k in keys]
    goal = _positions(components, xyz)
    starts = [(0.0, xyz[k], {row: xyz[k][row] for row in components[k].maps.values()}, None) for k in keys]
    fixed = [{row for m, row in c.maps.items() if _is_backbone(components, m)} for c in parts]
    pocket = _pocket(base_text, goal)
    for hold in DEFAULT_ASSEMBLY_RELIEF_HOLDS:
        coords, info, _ = _relax(parts, starts, pocket, fixed, holds=(hold,))
        moved = dict(zip(keys, coords))
        after = {k: closest_contact(components[k], moved[k], base_text) for k in keys}
        if min(after.values()) > DEFAULT_ASSEMBLY_CLASH_A:
            break
    return moved, {"closest_contact_A": {components[k].label: [round(before[k], 3), round(after[k], 3)]
                                         for k in keys if before[k] <= DEFAULT_ASSEMBLY_CLASH_A},
                   "max_shift_A": info["mapped_atom_max_shift_A"], "hold_kcal_mol_A2": hold}


def _is_backbone(components: list[Component], number: int) -> bool:
    return any(c.linked and number in c.maps and c.names[c.maps[number]] in {"N", "CA", "C", "O"}
               for c in components)


# --------------------------------------------------------------------------- run


def _keep_names(seed: list[Component], other: list[Component]) -> None:
    """A molecule that keeps a receptor residue also keeps the atom names of that residue."""
    names = {m: (c.residue, c.names[row]) for c in seed if c.in_receptor for m, row in c.maps.items()}
    for comp in other:
        given = {row: names[m][1] for m, row in comp.maps.items()
                 if m in names and names[m][0] == comp.residue}
        if given:
            comp.names = _names(comp.mol, given)


def _mapped_smiles(comp: Component) -> str:
    from rdkit import Chem

    mol = _plain(comp.mol)
    for number, row in comp.maps.items():
        mol.GetAtomWithIdx(row).SetAtomMapNum(number)
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _component_table(components: list[Component]) -> list[dict]:
    return [{"residue": c.residue, "resname": c.resname, "smiles": c.smiles, "mapped_smiles": _mapped_smiles(c),
             "source": c.label, "part_of_protein": c.linked,
             "atoms": [{"name": c.names[row], "map": m} for m, row in sorted(c.maps.items())]}
            for c in components]


def require_same_frame(seed: Path, other: Path) -> None:
    """Two receptors must already be superposed: positions are carried from one to the other."""
    from .receptor_align import frame_shift

    shift = frame_shift(seed, other)
    if shift is None:
        log.warning("%s and %s have no protein residues to compare; they are taken to be superposed",
                    seed.name, other.name)
    elif shift > DEFAULT_ASSEMBLY_FRAME_SHIFT_A:
        raise ValueError(f"the receptors {seed.name} and {other.name} are not superposed (median CA shift "
                         f"{shift:.1f} A); superpose them first, because positions are carried from one to the other")


def _elements(lines: list[str]) -> Counter:
    return Counter(e for e in map(_line_element, lines) if e not in {"H", "D"})


def _taken_out(state: str, components: list[Component], seed: list[Component], entries: list[Entry],
               text: str, one_file: bool) -> set[str]:
    """Residues of the receptor of the other state that its molecules replace.

    These are the molecules of the seed state and residues that already are the
    molecule of this state. Anything else in the place of a molecule stops the
    build, so that an ion with the same number does not disappear.
    """
    there: dict[str, list[str]] = {}
    for line in _atom_lines(text):
        there.setdefault(_residue_key(line), []).append(line)

    def size(c: Component) -> Counter:
        return Counter(c.mol.GetAtomWithIdx(i).GetSymbol().upper() for i in c.heavy)

    def name(residue: str) -> str:
        return there[residue][0][17:20].strip()
    before = {c.residue: c for c in seed if c.in_receptor}
    out = {r for r, c in before.items() if one_file or (r in there and (
        name(r) == c.resname or _elements(there[r]) == size(c)))}
    for c, entry in zip(components, entries, strict=True):
        if c.residue not in there or c.residue in out:
            continue
        if one_file or not (entry.resname == name(c.residue) or _elements(there[c.residue]) == size(c)):
            raise ValueError(f"state {state}: {c.residue} is {name(c.residue)} in the receptor, not "
                             f"{_canonical(c.mol)}; give {c.label} another chain or residue number")
        out.add(c.residue)
    return out


def run_assembly(spec: AssemblySpec, *, run_gnina_fn=None) -> dict:
    """Build every kept pair of complexes, validate each molecule and write ``summary.json``."""
    from ..validation.structure_check import validate_component

    if run_gnina_fn is None:
        from .gnina import run_gnina as run_gnina_fn
    if len(spec.states) != 2 or spec.seed_state not in spec.states:
        raise ValueError("several molecules per state are built for two states, one of them the seed state")
    if spec.out_dir.exists() and any(spec.out_dir.glob("summary.json")):
        raise ValueError(f"{spec.out_dir} already holds a build; use another output directory")
    spec.out_dir.mkdir(parents=True, exist_ok=True)
    seed_name = spec.seed_state
    other_name = next(s for s in spec.states if s != seed_name)
    from ..validation.structure_io import read_as_pdb_text, require_single_model

    texts = {s: read_as_pdb_text(spec.receptors[s]) for s in spec.states}
    for s in spec.states:
        require_single_model(texts[s], str(spec.receptors[s]))
    one_file = Path(spec.receptors[seed_name]).resolve() == Path(spec.receptors[other_name]).resolve()
    if not one_file:
        require_same_frame(Path(spec.receptors[seed_name]), Path(spec.receptors[other_name]))
    changed: list[dict] = []
    entries = {s: [parse_entry(e) for e in spec.states[s]] for s in spec.states}
    seed_parts = load_components(seed_name, entries[seed_name], spec.mapped_smiles[seed_name], texts[seed_name],
                                 seed_state=True, changed=changed, box=(spec.pocket_center, spec.pocket_size))
    other_parts = load_components(other_name, entries[other_name], spec.mapped_smiles[other_name],
                                  texts[other_name], seed_state=False, seed=seed_parts)
    for c in changed:
        log.warning("residue %s takes the state of the mapped SMILES: %s", c["residue"],
                    {k: v for k, v in c.items() if k != "residue"})
    check_balance(seed_parts, other_parts)
    changes = bond_changes(spec.mapped_smiles[seed_name], spec.mapped_smiles[other_name])
    known = {m for c in seed_parts for m in c.maps}
    if any(m not in known for group in [*spec.contacts, *(a[:3] for a in spec.angles)] for m in group):
        raise ValueError(f"contacts or angles name a map number that state {seed_name} does not have")
    gone = {c.residue for c in seed_parts if c.in_receptor}
    gone_other = _taken_out(other_name, other_parts, seed_parts, entries[other_name], texts[other_name], one_file)
    base = {seed_name: _without_residues(texts[seed_name], gone),
            other_name: _without_residues(texts[other_name], gone_other)}
    beams, report = build_seed(seed_parts, changes, base[seed_name], spec, run_gnina_fn)
    report["receptor_state_changes"] = changed

    candidates = []
    for n, beam in enumerate(beams, start=1):
        goal = _positions(seed_parts, beam.xyz)
        now = [replace(c, maps=dict(c.maps)) for c in other_parts]
        seed_now = _placed(seed_parts, beam)
        try:
            coords, info = build_other(now, goal, seed_parts, base[other_name], spec)
        except (ValueError, RuntimeError) as exc:
            log.warning("assembly %d: %s", n, exc)
            report.setdefault("failed", []).append({"assembly": n, "reason": str(exc)})
            continue
        _keep_names([c for c, _ in seed_now], now)   # after the equivalent atoms have found their places
        contacts = coordination(texts[seed_name], [c for c, _ in seed_now if c.in_receptor])
        files = {
            seed_name: write_state(base[seed_name], seed_now, spec.out_dir / f"complex_{seed_name}_top{n}.pdb",
                                   contacts),
            other_name: write_state(base[other_name], list(zip(now, coords)),
                                    spec.out_dir / f"complex_{other_name}_top{n}.pdb", contacts)}
        checks = {s: [validate_component(files[s], c.smiles, c.residue, linked=c.linked)
                      for c in comps] for s, comps in ((seed_name, seed_parts), (other_name, now))}
        final = {m: xyz[row] for c, xyz in zip(now, coords) for m, row in c.maps.items()}
        candidates.append({
            "assembly": n,
            "valid": all(r["ok"] for state in checks.values() for r in state),
            "complex_pdb_by_state": {s: str(p) for s, p in files.items()},
            "affinity_by_component": {seed_parts[k].label: a for k, a in beam.affinity.items()},
            "score": round(beam.score, 3),
            "seed_geometry": {**reaction_geometry(goal, changes), "contacts": [
                {"maps": list(p), "distance_A": round(float(np.linalg.norm(goal[p[0]] - goal[p[1]])), 3)}
                for p in spec.contacts]},
            "other_geometry": reaction_geometry(final, changes),
            "relaxation": info,
            "checks": checks,
            "components_by_state": {seed_name: _component_table([c for c, _ in seed_now]),
                                    other_name: _component_table(now)},
        })
    # a valid pair first, then the order of the seed-state score
    candidates.sort(key=lambda c: (not c["valid"], c["assembly"]))
    final = candidates[0] if candidates and candidates[0]["valid"] else None
    summary = {"status": "success" if final else "no_valid_pair", "case": spec.case, "mode": "assembly",
               "states": list(spec.states), "seed_state": seed_name,
               "bond_changes": {"forming": changes.forming, "breaking": changes.breaking},
               "search": report, "candidates": candidates, "final_candidate": final}
    (spec.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if final:
        for state, path in final["complex_pdb_by_state"].items():
            (spec.out_dir / f"final_candidate_{state}_complex.pdb").write_text(Path(path).read_text())
        (spec.out_dir / "components.json").write_text(json.dumps(final["components_by_state"], indent=2) + "\n")
    return summary
