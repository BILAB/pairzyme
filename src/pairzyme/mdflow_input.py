"""Turn a reviewed complex into mdflow input: charge state, placed metals/waters, system.yaml.

`build_mdflow_input` reads a spec (YAML) that names, for one docked or curated
complex, the protein chains to keep, every non-protein component with the SMILES
of its intended charge/protonation state, and optional atoms (metal ions,
coordinating waters) copied from a cited structure. It writes:

  complex_md.pdb          protein heavy atoms + components with H + placed atoms
  components/RES.pdb      each component with H and unique atom names
  components/RES.prep, frcmod.RES   only with ``parameterize`` (antechamber; GAFF2, or GAFF with ``bcc``)
  system.yaml             mdflow config skeleton (input, custom parameters, overrides)
  restraints.request.json restraint atoms with their coordinates in complex_md.pdb
  mdflow_input.json       charges, stereo check, placement report, hashes, next steps

Every residue of the complex must be a component or listed under ``omit``;
disulfides are carried over as SSBOND records, and a chain break gets a TER.
Hydrogens of the input decide the protonation states and which of two equivalent
atoms of a component has the proton; what the input leaves open stops the run.

mdflow numbers residues of its tleap topology sequentially and places ions
before solvent, so a water's residue number is known only after ``mdflow run
--to prepare``. ``resolve_restraints`` therefore matches every requested atom
by coordinates in the prepared PDB and writes the restraints into system.yaml.

Nothing here validates force-field parameters or the chemistry of the chosen
state; those remain review items (see the md-ligand-parameters guidance).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import re
import shutil
import string
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import gemmi
import numpy as np
import yaml

from .validation.qmmm_oracle import PEPTIDE_BOND_A, STANDARD_AMINO_ACIDS, parse_residue_id
from .validation.structure_io import decode_pdb_number, encode_pdb_number, pdb_element, read_as_pdb_text

METALS = {"LI", "NA", "K", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD"}
COORDINATION_A = 2.6  # as the default of `within` for atoms near a metal
WATER_NAMES = {"WAT", "HOH", "H2O", "TIP3", "SOL"}
# AMBER residue names for protonation states that tleap builds from heavy atoms
PROTONATION_STATES = {
    "ASP": {"ASP", "ASH"}, "GLU": {"GLU", "GLH"}, "LYS": {"LYS", "LYN"},
    "HIS": {"HIS", "HID", "HIE", "HIP"}, "CYS": {"CYS", "CYM"},
}
for _k, _v in list(PROTONATION_STATES.items()):
    for _n in _v:
        PROTONATION_STATES.setdefault(_n, _v)


# --------------------------------------------------------------------------- PDB


@dataclass
class Atom:
    record: str
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    altloc: str
    xyz: np.ndarray
    element: str
    reskey: str = ""  # PDB columns 18-27
    charge: int = 0

    @property
    def is_h(self) -> bool:
        return self.element.upper() in ("H", "D")


def read_pdb(path: Path, *, text: str | None = None) -> list[Atom]:
    atoms: list[Atom] = []
    for line in (read_as_pdb_text(path) if text is None else text).splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atoms.append(Atom(
            record=line[:6].strip(), name=line[12:16].strip(), resname=line[17:20].strip(),
            chain=line[21:22].strip(), resseq=decode_pdb_number(line[22:26]), icode=line[26:27].strip(),
            altloc=line[16:17].strip(),
            xyz=np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            element=pdb_element(line).capitalize(), reskey=line[17:27]))
    return atoms


def _fmt_name(name: str, element: str) -> str:
    if len(name) >= 4 or len(element) == 2:
        return f"{name:<4s}"[:4]
    return f" {name:<3s}"


def pdb_line(serial: int, a: Atom) -> str:
    charge = f"{abs(a.charge)}{'+' if a.charge > 0 else '-'}" if a.charge else ""
    return (f"{a.record:<6s}{serial % 100000:5d} {_fmt_name(a.name, a.element)} {a.resname:>3s} "
            f"{a.chain or ' '}{encode_pdb_number(a.resseq, 4)}{a.icode or ' '}   "
            f"{a.xyz[0]:8.3f}{a.xyz[1]:8.3f}{a.xyz[2]:8.3f}  1.00  0.00          {a.element:>2s}{charge}\n")


def _select(atoms: list[Atom], sel: dict) -> list[Atom]:
    out = []
    for a in atoms:
        if "chain" in sel and a.chain != str(sel["chain"]):
            continue
        if "resname" in sel and a.resname != str(sel["resname"]):
            continue
        if "resseq" in sel and a.resseq != int(sel["resseq"]):
            continue
        if "icode" in sel and a.icode != str(sel["icode"]):
            continue
        if "name" in sel and a.name != str(sel["name"]):
            continue
        out.append(a)
    return out


def _place(a: Atom) -> str:
    """CHAIN:RESSEQ, with the insertion code: how a residue is named in the selectors."""
    return f"{a.chain}:{a.resseq}{a.icode}"


def parse_selector(sel: str) -> tuple[str, int, str]:
    """`A:277@OG` -> ('A', 277, 'OG')."""
    if ":" not in sel or "@" not in sel:
        raise ValueError(f"atom selector must look like CHAIN:RESSEQ@NAME: {sel!r}")
    chain, rest = sel.split(":", 1)
    resseq, name = rest.split("@", 1)
    return chain.strip(), int(resseq), name.strip()


# --------------------------------------------------------------------------- components


def build_component(atoms: list[Atom], smiles: str, resname: str, chain: str, resseq: int):
    """Heavy atoms of one residue + intended SMILES -> atoms with H and names, bonds, charge, stereo check."""
    return _build_component(atoms, smiles, resname, chain, resseq)[:4]


def _resolve_smarts_selector(sel: str, comp_mols: dict) -> str:
    """``X:1@smarts:<SMARTS>`` -> ``X:1@<name>`` of the SMARTS's first atom in that component.

    Ligand atom names are set by docking, so restraints on ligand atoms can be
    written before docking by SMARTS. The first atom must be unique.
    """
    if "@smarts:" not in sel:
        return sel
    from rdkit import Chem

    head, smarts = sel.split("@smarts:", 1)
    chain, _, resseq = head.partition(":")
    key = f"{chain.strip()}:{resseq.strip()}"
    if key not in comp_mols:
        raise ValueError(f"restraint selector {sel!r}: {head} is not a component")
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        raise ValueError(f"restraint selector {sel!r}: invalid SMARTS")
    molh, c_atoms, same = comp_mols[key]
    firsts = sorted({m[0] for m in molh.GetSubstructMatches(patt, uniquify=False)})
    if len(firsts) != 1:
        raise ValueError(f"restraint selector {sel!r}: the SMARTS's first atom matches "
                         f"{len(firsts)} atoms (need 1)")
    if firsts[0] >= len(c_atoms):
        raise ValueError(f"restraint selector {sel!r}: the hydrogens of this component are not written, because "
                         "their names in the supplied prep file are not known")
    # the same atom in the other ways to read the molecule, and the ends of the same neighbour that differ only in
    # the formal charge or bond order, such as the oxygens of a carboxylate
    equal = {way.get(firsts[0], firsts[0]) for way in same}
    for i in list(equal):
        atom = molh.GetAtomWithIdx(i)
        if atom.GetDegree() - atom.GetTotalNumHs(includeNeighbors=True) != 1:
            continue
        centre = next(n for n in atom.GetNeighbors() if n.GetAtomicNum() > 1)
        length = {n.GetIdx(): float(np.linalg.norm(c_atoms[n.GetIdx()].xyz - c_atoms[centre.GetIdx()].xyz))
                  for n in centre.GetNeighbors() if n.GetAtomicNum() == atom.GetAtomicNum()
                  and n.GetDegree() == atom.GetDegree() and n.GetTotalNumHs(True) == atom.GetTotalNumHs(True)}
        equal |= {k for k, d in length.items() if abs(d - length[i]) < _LENGTH_DECIDES_A}
    if len(equal) > 1:
        raise ValueError(f"restraint selector {sel!r}: the structure does not tell "
                         f"{', '.join(sorted(c_atoms[i].name for i in equal))} apart; select the atom by its name")
    return f"{key}@{c_atoms[firsts[0]].name}"


# Bond lengths decide between two places of a proton (C=O or C-OH) from the first difference on: conformers
# show 0.10-0.13 A for acids, while refinement leaves up to 0.1 A between equal oxygens. From the second one
# on they show another molecule (aldehyde or alcohol, 0.2 A), whatever the stereochemistry of the SMILES.
_LENGTH_DECIDES_A = 0.09
_OTHER_MOLECULE_A = 0.15
_MAX_ASSIGNMENTS = 100000


def _attached(heavy: list[Atom], hyd: list[Atom], what: str) -> list[list[Atom]]:
    """The hydrogens on each heavy atom, by distance."""
    out: list[list[Atom]] = [[] for _ in heavy]
    for h in hyd:
        d = [float(np.linalg.norm(a.xyz - h.xyz)) for a in heavy]
        k = int(np.argmin(d))
        if d[k] > gemmi.Element(heavy[k].element).covalent_r + gemmi.Element("H").covalent_r + 0.4:
            raise ValueError(f"{what}: hydrogen {h.name} is {d[k]:.2f} A from the closest heavy atom")
        out[k].append(h)
    return out


def _assignments(ref, match: list[int], xyz: np.ndarray) -> list[list[int]]:
    """Every way to put the SMILES atoms on the structure atoms with the same bonds, apart from orders.

    ``match`` is one of them. End atoms of one element on one atom that carry the same number of
    hydrogens, such as the three oxygens of a phosphate dianion, are one case: the shorter bond gets
    the higher order.
    """
    from rdkit import Chem

    from .pose_select import _plain_template

    plain = _plain_template(ref)
    for atom in plain.GetAtoms():
        atom.SetIsotope(atom.GetDegree() + 1)       # only atoms with as many neighbours match
    alike: list[tuple[int, list[int]]] = []         # neighbour, its end atoms
    for centre in ref.GetAtoms():
        if centre.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        ends: dict = {}
        for n in centre.GetNeighbors():
            if n.GetDegree() == 1 and centre.GetDegree() > 1:
                ends.setdefault(n.GetAtomicNum(), {}).setdefault(n.GetTotalNumHs(), []).append(n.GetIdx())
        for by_h in ends.values():
            most = max(by_h.values(), key=len)
            if len(most) > 1:
                alike.append((centre.GetIdx(), most))
    left_out = {i for _, most in alike for i in most}
    inner = [i for i in range(ref.GetNumAtoms()) if i not in left_out]
    query = Chem.RWMol(plain)
    for i in sorted(left_out, reverse=True):
        query.RemoveAtom(i)
    query = query.GetMol()
    query.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(query)
    found = plain.GetSubstructMatches(query, uniquify=False, maxMatches=_MAX_ASSIGNMENTS)
    if len(found) == _MAX_ASSIGNMENTS:
        raise ValueError(f"the SMILES fits the structure in {_MAX_ASSIGNMENTS} ways or more")
    out = []
    for m in found:
        place = dict(zip(inner, m))
        for centre, most in alike:
            at = place[centre]
            free = [n.GetIdx() for n in plain.GetAtomWithIdx(at).GetNeighbors()
                    if n.GetIdx() not in place.values() and n.GetDegree() == 1
                    and n.GetAtomicNum() == ref.GetAtomWithIdx(most[0]).GetAtomicNum()]
            if len(free) != len(most):
                break
            free.sort(key=lambda i: float(np.linalg.norm(xyz[match[i]] - xyz[match[at]])))
            most = sorted(most, key=lambda i: -ref.GetBondBetweenAtoms(centre, i).GetBondTypeAsDouble())
            place.update(zip(most, free))
        else:
            out.append([match[place[i]] for i in range(ref.GetNumAtoms())])
    return out


def _with_positions(ref, xyz: np.ndarray):
    """Copy of ``ref`` at ``xyz``, with the stereochemistry of these positions."""
    from rdkit import Chem

    mol = Chem.Mol(ref)
    Chem.RemoveStereochemistry(mol)
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, [float(x) for x in p])
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def _place_smiles(ref, heavy: list[Atom], shown: list[int] | None, what: str) -> tuple[list[int], list[list[int]]]:
    """Which structure atom is which SMILES atom, and the other ways that describe the same molecule.

    Atoms that the bonds alone do not tell apart (the two oxygens of an acid) are told apart by their
    hydrogens (``shown``: number per heavy atom), then by the stereochemistry of the SMILES (which oxygen of
    a phosphate has the proton), then by the bond lengths. If the hydrogens could still go to different atoms,
    nothing in the input decides.
    """
    from rdkit import Chem

    from .pose_select import BondAssignError, match_smiles

    xyz = np.array([a.xyz for a in heavy])
    try:
        _, match = match_smiles([a.element for a in heavy], xyz, ref)
    except BondAssignError as exc:
        raise ValueError(f"{what}: structure does not match the SMILES graph ({exc})") from exc
    want = [a.GetTotalNumHs() for a in ref.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()) for b in ref.GetBonds()]
    try:
        ways = _assignments(ref, match, xyz)
    except ValueError as exc:
        raise ValueError(f"{what}: {exc}") from exc

    def hydrogens(way):
        """Number of hydrogens per structure atom."""
        return tuple(n for _, n in sorted(zip(way, want)))

    def misplaced(way):
        return sum(n != m for n, m in zip(hydrogens(way), shown)) if shown else 0

    def length(way):
        """Small if the bonds of higher order are the short ones."""
        return sum(order * float(np.linalg.norm(xyz[way[i]] - xyz[way[j]])) for i, j, order in bonds)

    def wrong_stereo(way):
        mol = _with_positions(ref, xyz[way])
        return (sum(a.GetChiralTag() not in (Chem.ChiralType.CHI_UNSPECIFIED, b.GetChiralTag())
                    for a, b in zip(ref.GetAtoms(), mol.GetAtoms()))
                + sum(a.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY, b.GetStereo())
                      for a, b in zip(ref.GetBonds(), mol.GetBonds())))

    fewest = min(map(misplaced, ways))
    ways = sorted((w for w in ways if misplaced(w) == fewest), key=length)
    limit = length(ways[0]) + _OTHER_MOLECULE_A
    possible: dict[tuple, list] = {hydrogens(w): [] for w in ways if length(w) <= limit}
    for w in ways:                    # the same hydrogens: the same molecule, whatever the formal charges
        if hydrogens(w) in possible:
            possible[hydrogens(w)].append(w)
    best: dict[tuple, tuple] = {}     # per place of the hydrogens: stereo errors, and the way that has them
    for key, same in possible.items():
        for w in same:
            n = wrong_stereo(w)
            if key not in best or n < best[key][0]:
                best[key] = (n, w)
            if n == 0:
                break
    fewest = min(n for n, _ in best.values())
    left = [key for key, (n, _) in best.items() if n == fewest]
    shortest = min(length(possible[key][0]) for key in left)
    left = [key for key in left if length(possible[key][0]) <= shortest + _LENGTH_DECIDES_A]
    if len(left) > 1:
        differ = [heavy[i].name for i in range(len(heavy)) if len({key[i] for key in left}) > 1]
        raise ValueError(f"{what}: the structure does not show which of {', '.join(differ)} carry the hydrogens "
                         "of the SMILES (no hydrogens that tell, and similar bond lengths). Give this residue the "
                         "hydrogens of the intended state in the complex")
    chosen = best[left[0]][1]
    return chosen, [w for w in possible[left[0]] if abs(length(w) - length(chosen)) <= _LENGTH_DECIDES_A]


def _build_component(atoms: list[Atom], smiles: str, resname: str, chain: str, resseq: int,
                     prep_h: dict[str, list[str]] | None = None):
    """Atoms, bonds, charge, stereo check, molecule and equal ways to read it (see `_place_smiles`).

    ``prep_h``: hydrogens per heavy atom of a supplied prep file, used if the structure has none.
    """
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler, rdMolTransforms

    what = f"component {resname}"
    heavy = [a for a in atoms if not a.is_h]
    if not heavy:
        raise ValueError(f"{what}: no heavy atoms selected")
    names = [a.name for a in heavy]
    if len(set(names)) != len(names):
        raise ValueError(f"{what}: duplicate heavy-atom names {names}")
    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None:
        raise ValueError(f"{what}: invalid SMILES {smiles!r}")
    # MolFromSmiles keeps a hydrogen that defines the geometry of a double bond ([H]/N=C)
    params = Chem.RemoveHsParameters()
    params.removeDefiningBondStereo = params.removeIsotopes = True
    ref = Chem.RemoveHs(tmpl, params)
    if ref.GetNumAtoms() != len(heavy):
        raise ValueError(f"{what}: {len(heavy)} heavy atoms in the structure, "
                         f"{ref.GetNumAtoms()} in the SMILES")
    given = _attached(heavy, [a for a in atoms if a.is_h], what)
    shown = [len(h) for h in given]
    if not any(shown):
        shown = [len(prep_h.get(n, [])) for n in names] if prep_h else None
    if len(heavy) == 1:
        element = ref.GetAtomWithIdx(0).GetSymbol()
        if heavy[0].element.upper() != element.upper():
            raise ValueError(f"{what}: structure has {heavy[0].element}, SMILES has {element}")
        match, same = [0], [[0]]
    else:
        match, same = _place_smiles(ref, heavy, shown, what)
    # the molecule of the SMILES, with its atoms in the order and at the positions of the structure
    mol = Chem.RenumberAtoms(ref, [int(i) for i in np.argsort(match)])
    molh = Chem.AddHs(_with_positions(mol, np.array([a.xyz for a in heavy])), addCoords=True)
    conf = molh.GetConformer()
    source: dict[int, Atom] = {}                    # hydrogen of the molecule -> hydrogen of the input
    for k, hs in enumerate(given):
        added = [n.GetIdx() for n in molh.GetAtomWithIdx(k).GetNeighbors() if n.GetIdx() >= len(heavy)]
        if len(hs) == len(added):
            for i, h in zip(added, hs):
                conf.SetAtomPosition(i, [float(x) for x in h.xyz])
                source[i] = h
    # full SMILES graph, whose heavy atoms are those of ref in the same order
    full = Chem.AddHs(tmpl)
    rows = [a.GetIdx() for a in full.GetAtoms() if a.GetAtomicNum() != 1]
    where = {row: match[i] for i, row in enumerate(rows)}

    def atom_at(i):
        """Atom of molh for an atom of ``full``: a heavy atom, or the only hydrogen of one."""
        if i in where:
            return where[i]
        parent = where[full.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()]
        return next(n.GetIdx() for n in molh.GetAtomWithIdx(parent).GetNeighbors() if n.GetIdx() >= len(heavy))
    for bond in full.GetBonds():
        if bond.GetStereo() in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            continue
        ends = list(zip(bond.GetStereoAtoms(), (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for (i, a), (j, b) in (ends, ends[::-1]):
            # the hydrogen of C=N-H, which the heavy atoms do not place
            if i not in where and full.GetAtomWithIdx(a).GetDegree() == 2 and atom_at(i) not in source:
                cis = bond.GetStereo() in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS)
                rdMolTransforms.SetDihedralDeg(conf, *map(atom_at, (j, b, a, i)), 0.0 if cis else 180.0)
    # stereo: CIP labels (new labeler) from 3D vs SMILES
    Chem.AssignStereochemistryFrom3D(molh)
    rdCIPLabeler.AssignCIPLabels(molh)
    rdCIPLabeler.AssignCIPLabels(full)

    def label(obj):
        return obj.GetProp("_CIPCode") if obj.HasProp("_CIPCode") else None
    stereo = []
    for row, k in where.items():
        want, got = label(full.GetAtomWithIdx(row)), label(molh.GetAtomWithIdx(k))
        if want is not None:
            stereo.append({"atom": names[k], "smiles": want, "structure": got, "ok": want == got})
    for bond in full.GetBonds():
        if label(bond) is None:
            continue
        i, j = where[bond.GetBeginAtomIdx()], where[bond.GetEndAtomIdx()]
        want, got = label(bond), label(molh.GetBondBetweenAtoms(i, j))
        stereo.append({"atom": f"{names[i]}={names[j]}", "smiles": want, "structure": got, "ok": want == got})
    # names: heavy keep the input names, H become H1..Hn
    out: list[Atom] = []
    for atom in molh.GetAtoms():
        i = atom.GetIdx()
        nm, el = (names[i], heavy[i].element) if i < len(heavy) else (f"H{i - len(heavy) + 1}", "H")
        p = conf.GetAtomPosition(i)
        out.append(Atom("HETATM", nm, resname, chain, resseq, "", "", np.array([p.x, p.y, p.z]), el,
                        charge=atom.GetFormalCharge()))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molh.GetBonds()]
    return out, bonds, Chem.GetFormalCharge(molh), stereo, molh, [dict(zip(match, w)) for w in same], source


def write_component_pdb(path: Path, atoms: list[Atom], bonds) -> None:
    lines = [pdb_line(i + 1, a) for i, a in enumerate(atoms)]
    neigh: dict[int, list[int]] = {}
    for i, j in bonds:
        neigh.setdefault(i, []).append(j)
        neigh.setdefault(j, []).append(i)
    for i in sorted(neigh):
        partners = sorted(neigh[i])
        for k in range(0, len(partners), 4):
            lines.append("CONECT" + f"{i + 1:5d}" + "".join(f"{j + 1:5d}" for j in partners[k:k + 4]) + "\n")
    Path(path).write_text("".join(lines) + "END\n")


# --------------------------------------------------------------------------- placed atoms


def _kabsch(P: np.ndarray, Q: np.ndarray):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    rmsd = float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
    return (lambda x: R @ (np.asarray(x) - pc) + qc), rmsd


def place_atoms(spec: dict, base: Path, complex_atoms: list[Atom], out_atoms: list[Atom],
                ions: list[tuple], aliases: dict[str, str]) -> tuple[list[Atom], dict]:
    """Copy atoms from a cited structure by a local backbone fit, then optionally adjust them.

    ``ions``: see `ion_units`. ``aliases`` leads from the name of an atom in the input to its name in the
    output; the atoms that get another name here are added.
    """
    from scipy.optimize import minimize

    src_path = (base / spec["source"]).resolve()
    if not spec.get("citation"):
        raise ValueError("placed.citation is required: name the model or structure the atoms come from")
    src = read_pdb(src_path)
    offset = int(spec.get("resseq_offset", 0))
    chain_map = {str(k): str(v) for k, v in (spec.get("chain_map") or {}).items()}
    radius = float(spec.get("fit_radius", 10.0))
    picked = []
    for entry in spec["atoms"]:
        sel = dict(entry["select"])
        near = sel.pop("near", None)
        within = float(sel.pop("within", 2.6))
        cand = _select(src, sel)
        if near is not None:
            anchors = [a.xyz for a in _select(src, dict(near))]
            if not anchors:
                raise ValueError(f"placed atom {entry}: 'near' selects nothing in the source")
            cand = [a for a in cand if min(np.linalg.norm(a.xyz - x) for x in anchors) <= within]
        if len(cand) != 1:
            raise ValueError(f"placed atom {entry['select']}: {len(cand)} atoms selected in the source, need 1")
        picked.append((entry, cand[0]))
    centre = np.mean([a.xyz for _, a in picked], axis=0)
    prot = {(a.chain, a.resseq, a.icode, a.name): a.xyz for a in complex_atoms if a.record == "ATOM"}
    prot_chains = sorted({a.chain for a in complex_atoms if a.record == "ATOM"})
    amino = {(a.chain, a.resseq) for a in src if a.name == "CA" and a.resname not in WATER_NAMES}
    pairs = []
    for a in src:
        if (a.chain, a.resseq) not in amino or a.name not in ("N", "CA", "C", "O"):
            continue
        if np.linalg.norm(a.xyz - centre) > radius:
            continue
        chain = chain_map.get(a.chain, a.chain)
        if not chain and len(prot_chains) == 1:
            chain = prot_chains[0]  # source without chain IDs, complex with one protein chain
        key = (chain, a.resseq - offset, a.icode, a.name)
        if key in prot:
            pairs.append((a.xyz, prot[key]))
    if len(pairs) < 12:
        raise ValueError(f"local fit: only {len(pairs)} backbone atoms matched within {radius} A; "
                         "check resseq_offset / chain_map")
    tf, rmsd = _kabsch(np.array([p for p, _ in pairs]), np.array([q for _, q in pairs]))
    report = {"source": str(src_path), "citation": spec["citation"], "resseq_offset": offset,
              "fit_backbone_atoms": len(pairs), "fit_rmsd_A": round(rmsd, 3), "atoms": []}
    used = {(a.chain, a.resseq) for a in out_atoms}
    free = [c for c in string.ascii_uppercase if c not in {a.chain for a in out_atoms}]
    placed: list[Atom] = []
    for entry, a in picked:
        out_chain = str(entry.get("chain") or free.pop(0))
        resseq = int(entry.get("resseq", 1))
        if (out_chain, resseq) in used:
            raise ValueError(f"placed atom {entry['select']}: chain {out_chain} residue {resseq} already used")
        used.add((out_chain, resseq))
        element = str(entry.get("element") or a.element).capitalize()
        name, resname, charge = str(entry.get("name", a.name)), str(entry.get("resname", a.resname)), 0
        if resname not in WATER_NAMES:
            what = f"placed atom {entry['select']}"
            charge = _charge_of_unit(ions, resname, element, what)
            resname, atom_name = _ion_unit(ions, resname, element, charge, what)
            aliases[f"{out_chain}:{resseq}@{name}"] = f"{out_chain}:{resseq}@{atom_name}"
            name = atom_name
        placed.append(Atom("HETATM", name, resname, out_chain, resseq, "", "", tf(a.xyz), element, charge=charge))
    # optional adjustment: target distance to listed donors, clearance from every other heavy atom
    by_sel = {f"{_place(a)}@{a.name}": a for a in out_atoms + placed}
    moved = []
    for (entry, _), atom in zip(picked, placed):
        adj = entry.get("adjust")
        fitted = atom.xyz.copy()
        if adj:
            # `min_other` would push a metal away from a donor that is not listed
            wanted = [aliases.get(d, d) for d in adj["donors"]]
            listed = set(wanted)
            forgotten = [f"{b.chain}:{b.resseq}@{b.name} ({np.linalg.norm(b.xyz - fitted):.2f} A)" for b in out_atoms
                         if atom.element.upper() in METALS and b.element.upper() in {"O", "N", "S"}
                         and f"{b.chain}:{b.resseq}@{b.name}" not in listed
                         and np.linalg.norm(b.xyz - fitted) <= COORDINATION_A]
            if forgotten:
                raise ValueError(f"placed atom {entry['select']}: {', '.join(forgotten)} also coordinates the metal "
                                 "in the fitted position; add it to adjust.donors")
            donors = [by_sel[d].xyz for d in wanted if d in by_sel]
            missing = [d for d in wanted if d not in by_sel]
            if missing:
                raise ValueError(f"adjust donors not found in the output complex: {missing}")
            target = float(adj.get("target", 2.1))
            clear = float(adj.get("min_other", 2.8))
            # clearance from the complex only; distances between placed atoms are set by donors
            others = np.array([b.xyz for b in out_atoms
                               if not b.is_h
                               and not any(np.allclose(b.xyz, d) for d in donors)])

            def energy(x, donors=donors, target=target, clear=clear, others=others, x0=fitted):
                e = sum((np.linalg.norm(x - d) - target) ** 2 for d in donors)
                if len(others):
                    dd = np.linalg.norm(others - x, axis=1)
                    e += 10.0 * float(np.sum(np.clip(clear - dd, 0, None) ** 2))
                return e + 0.01 * float(np.sum((x - x0) ** 2))
            atom.xyz = minimize(energy, fitted).x
        moved.append((atom, fitted, adj))
    for atom, fitted, adj in moved:
        heavy = [b for b in out_atoms + placed if b is not atom and not b.is_h]
        near = sorted((float(np.linalg.norm(b.xyz - atom.xyz)), f"{b.chain}:{b.resseq}@{b.name}", b.resname)
                      for b in heavy)[:6]
        report["atoms"].append({
            "atom": f"{atom.chain}:{atom.resseq}@{atom.name}", "resname": atom.resname, "charge": atom.charge,
            "moved_from_fit_A": round(float(np.linalg.norm(atom.xyz - fitted)), 3),
            "adjust": adj or None,
            "nearest_heavy_atoms": [{"atom": s, "resname": r, "distance_A": round(d, 2)} for d, s, r in near]})
    return placed, report


# --------------------------------------------------------------------------- parameters


def parameterize(comp_pdb: Path, resname: str, charge: int, amber_bin: Path | None,
                 charge_method: str = "abcg2") -> dict:
    """antechamber (given charge method) + parmchk2 next to comp_pdb; integer net charge."""
    def tool(name: str) -> str:
        if amber_bin is not None:
            return str(Path(amber_bin) / name)
        found = shutil.which(name)
        if not found:
            raise ValueError(f"{name} not found on PATH; pass --amber-bin")
        return found
    work = comp_pdb.parent
    prep = work / f"{resname}.prep"
    frcmod = work / f"frcmod.{resname}"
    types = _atom_types(charge_method)
    cmd = [tool("antechamber"), "-i", comp_pdb.name, "-fi", "pdb", "-o", prep.name, "-fo", "prepi",
           "-c", charge_method, "-nc", str(charge), "-at", types, "-rn", resname, "-pf", "y"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    (work / f"antechamber_{resname}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not prep.is_file():
        sqm = work / "sqm.out"
        if sqm.is_file() and "No convergence in SCF" in sqm.read_text(errors="replace"):
            raise ValueError(
                f"{resname} (charge {charge}): the AM1 calculation for its charges did not converge, which is "
                "common for molecules with several charged groups in vacuum (NADP, CoA, nucleotides). Give prep "
                "and frcmod files for this component: published cofactor parameters, or charges from a QM "
                "calculation. The output is in components/sqm.out")
        raise ValueError(f"antechamber failed for {resname} (exit {r.returncode}); see antechamber_{resname}.log")
    _restore_names(prep, comp_pdb)
    residual = _fix_prepi_charge(prep, charge)
    r2 = subprocess.run([tool("parmchk2"), "-i", prep.name, "-f", "prepi", "-o", frcmod.name, "-s", types],
                        cwd=work, capture_output=True, text=True)
    if r2.returncode != 0 or not frcmod.is_file():
        raise ValueError(f"parmchk2 failed for {resname} (exit {r2.returncode})")
    text = frcmod.read_text()
    penalties = [float(x) for x in re.findall(r"penalty score=\s*([0-9.]+)", text)]
    return {"prep": prep.name, "frcmod": frcmod.name, "charge_method": charge_method, "atom_types": types,
            "rounding_moved_e": round(residual, 4), "frcmod_attn": text.upper().count("ATTN"),
            "max_penalty": max(penalties) if penalties else 0.0,
            "validated": False}


def _atom_types(charge_method: str) -> str:
    """The force field that a charge method belongs to: AM1-BCC was fitted with GAFF, ABCG2 with GAFF2."""
    return "gaff" if charge_method == "bcc" else "gaff2"


def _restore_names(prep: Path, comp_pdb: Path) -> None:
    """Give the atoms of ``prep`` the names of the structure.

    antechamber writes CL1 as Cl1; tleap tells the case, and an atom without a
    template atom has no parameters.
    """
    names = [line[12:16].strip() for line in comp_pdb.read_text().splitlines() if line.startswith(("ATOM", "HETATM"))]
    by_upper = {n.upper(): n for n in names}
    if len(by_upper) != len(names):
        raise ValueError(f"{comp_pdb.name}: atom names that differ only in case")
    text = prep.read_text()
    written = [ln.split()[1] for ln in text.splitlines()
               if len(ln.split()) >= 11 and ln.split()[0].isdigit() and ln.split()[1] != "DUMM"]
    unknown = [n for n in written if n.upper() not in by_upper]
    if unknown:
        raise ValueError(f"{prep.name}: atoms {unknown[:6]} are not atoms of {comp_pdb.name}")
    for n in written:
        want = by_upper[n.upper()]
        if n != want:
            text = re.sub(rf"(?<!\S){re.escape(n)}(?!\S)", want, text)
    prep.write_text(text)


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _fix_prepi_charge(prep: Path, charge: int) -> float:
    """Move the rounding residual of the prepi charges onto the atom with the largest |q|."""
    lines = prep.read_text().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 11 and parts[0].isdigit() and parts[1] != "DUMM" and _is_float(parts[-1]):
            rows.append((i, float(parts[-1])))
    if not rows:
        raise ValueError(f"no atom charges read from {prep}")
    total = sum(q for _, q in rows)
    residual = charge - total
    if abs(residual) > 0.02:
        raise ValueError(f"{prep.name}: charges sum to {total:.4f}, expected {charge}")
    if abs(residual) >= 5e-7:
        i, q = max(rows, key=lambda r: abs(r[1]))
        line = lines[i]
        old = line.rstrip("\n").split()[-1]
        pos = line.rstrip("\n").rfind(old)
        lines[i] = line[:pos] + f"{q + residual:.6f}".rjust(len(old)) + "\n"
        prep.write_text("".join(lines))
    return residual


def _prep_hydrogens(prep: Path, resname: str, heavy: set[str]) -> dict[str, list[str]] | None:
    """Hydrogens on each heavy atom of residue ``resname`` in a prep file; None if the file is of another
    format (mol2, lib) or has no such residue."""
    rows: dict[int, list[str]] = {}
    inside = False
    for line in prep.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in ("INT", "XYZ"):
            if rows:
                break
            inside = parts[:2] == [resname, "INT"]
        elif inside and len(parts) >= 11 and parts[0].isdigit() and parts[4].lstrip("-").isdigit():
            rows[int(parts[0])] = parts
    atoms = {n: r for n, r in rows.items() if r[1] != "DUMM"}
    if not atoms:
        return None
    hydrogens = {n for n, r in atoms.items() if r[1] not in heavy and r[2][0] in "hH"}
    names = {r[1] for n, r in atoms.items() if n not in hydrogens}
    if names != heavy:
        raise ValueError(f"{prep.name}: the heavy atoms of residue {resname} differ from those of the structure: "
                         f"only in the prep file {sorted(names - heavy)}, only in the structure {sorted(heavy - names)}")
    out: dict[str, list[str]] = {name: [] for name in names}
    for n in sorted(hydrogens):
        parent = atoms.get(int(atoms[n][4]), [None, None])[1]
        if parent not in out:
            return None
        out[parent].append(atoms[n][1])
    return out


def _hydrogens_by_parent(atoms: list[Atom], bonds) -> dict[str, list[Atom]]:
    out: dict[str, list[Atom]] = {a.name: [] for a in atoms if not a.is_h}
    for i, j in bonds:
        for a, b in ((atoms[i], atoms[j]), (atoms[j], atoms[i])):
            if b.is_h:
                out[a.name].append(b)
    return out


# --------------------------------------------------------------------------- ions

# Single-atom units of atomic_ions.lib in AmberTools 25 (unit, atom, atomic number, charge), read by every
# leaprc.water file. Used only if no AmberTools is found.
_ION_UNITS = """
AG,AG,47,+1 AL,AL,13,+3 Ag,Ag,47,+2 BA,BA,56,+2 BR,BR,35,-1 Be,Be,4,+2 CA,CA,20,+2 CD,CD,48,+2 CE,CE,58,+3
CL,CL,17,-1 CO,CO,27,+2 CR,CR,24,+3 CS,CS,55,+1 CU,CU,29,+2 CU1,CU,29,+1 Ce,Ce,58,+4 Cl-,Cl-,17,-1 Cr,Cr,24,+2
Dy,Dy,66,+3 EU,EU,63,+2 EU3,EU3,63,+3 Er,Er,68,+3 F,F,9,-1 FE,FE,26,+3 FE2,FE2,26,+2 GD3,GD,64,+3 HG,HG,80,+2
Hf,Hf,72,+4 IN,IN,49,+3 IOD,I,53,-1 K+,K+,19,+1 K,K,19,+1 LA,LA,57,+3 LI,LI,3,+1 LU,LU,71,+3 MG,MG,12,+2
MN,MN,25,+2 NA,NA,11,+1 NI,NI,28,+2 Na+,Na+,11,+1 Nd,Nd,60,+3 PB,PB,82,+2 PD,PD,46,+2 PR,PR,59,+3 PT,PT,78,+2
Pu,Pu,94,+4 RB,RB,37,+1 Ra,Ra,88,+2 SM,SM,62,+3 SR,SR,38,+2 Sm,Sm,62,+2 Sn,Sn,50,+2 TB,TB,65,+3 TL,TL,81,+1
Th,Th,90,+4 Tl,Tl,81,+3 Tm,Tm,69,+3 U4+,U,92,+4 V2+,V2+,23,+2 Y,Y,39,+3 YB2,YB2,70,+2 ZN,ZN,30,+2 Zr,Zr,40,+4
"""


def ion_units(amber_bin: Path | None) -> tuple[list[tuple[str, str, int, int]], str]:
    """(unit, atom name, atomic number, charge) of the ions that tleap knows, and where they were read.

    The unit gives an ion its charge, and names do not tell it: FE is Fe3+ and FE2 is Fe2+.
    """
    tleap = shutil.which("tleap")
    homes = [Path(amber_bin).parent if amber_bin else None, Path(tleap).resolve().parent.parent if tleap else None,
             Path(os.environ["AMBERHOME"]) if os.environ.get("AMBERHOME") else None]
    for home in filter(None, homes):
        lib = home / "dat" / "leap" / "lib" / "atomic_ions.lib"
        if lib.is_file():
            tables = re.findall(r"^!entry\.(\S+)\.unit\.atoms table.*\n((?: .*\n)+)", lib.read_text(), re.M)
            rows = [(unit, [line.split() for line in table.splitlines()]) for unit, table in tables]
            return [(unit, r[0][0].strip('"'), int(r[0][6]), round(float(r[0][7]))) for unit, r in rows
                    if len(r) == 1], str(lib)
    rows = [entry.split(",") for entry in _ION_UNITS.split()]
    return [(unit, atom, int(z), int(q)) for unit, atom, z, q in rows], "built-in copy of atomic_ions.lib"


def _charge_text(charge: int) -> str:
    return f"{abs(charge) if abs(charge) > 1 else ''}{'+' if charge > 0 else '-'}" if charge else " (neutral)"


def _known_ions(ions: list[tuple], element: str) -> str:
    z = gemmi.Element(element).atomic_number
    return ", ".join(f"{unit} ({element}{_charge_text(q)})" for unit, _, number, q in ions if number == z) or "none"


def _ion_unit(ions: list[tuple], resname: str, element: str, charge: int, what: str) -> tuple[str, str]:
    """Residue and atom name of the LEaP unit for an ion of this element and charge."""
    z = gemmi.Element(element).atomic_number
    fits = [(unit, atom) for unit, atom, number, q in ions if (number, q) == (z, charge)]
    if not fits:
        raise ValueError(f"{what}: the AMBER ion library has no unit for {element}{_charge_text(charge)} "
                         f"(units of this element: {_known_ions(ions, element)}). Give prep and frcmod files "
                         "for this ion, or the charge that is meant")
    # mdflow writes Na+ and Cl- for its salt; otherwise the name of the input stays if it is right
    return min(fits, key=lambda u: (u[0] != f"{element}{_charge_text(charge)}", u[0] != resname, u[0]))


def _charge_of_unit(ions: list[tuple], resname: str, element: str, what: str) -> int:
    """Charge of the LEaP unit ``resname``, which must be an ion of ``element``."""
    z = gemmi.Element(element).atomic_number
    for unit, _, number, q in ions:
        if (unit, number) == (resname, z):
            return q
    raise ValueError(f"{what}: {resname} is not the name of a {element} ion in AMBER, so its charge is not known. "
                     f"Set resname to one of: {_known_ions(ions, element)}")


def _is_salt(atoms: list[Atom]) -> bool:
    """One alkali or halide ion, which mdflow counts as solvent."""
    from rdkit import Chem

    a = atoms[0]
    return (len(atoms) == 1 and abs(a.charge) == 1
            and Chem.GetPeriodicTable().GetNOuterElecs(a.element) - a.charge in (0, 8))


# --------------------------------------------------------------------------- inventory


def _sel_text(atom: Atom) -> str:
    return f"{atom.resname} {atom.chain or '-'}:{atom.resseq}{atom.icode}"


def _disulfides(text: str, protein: list[Atom]) -> list[tuple[Atom, Atom]]:
    """Cys pairs to bond: SSBOND records of the complex whose residues are both kept.

    Two sulfurs at bonding distance without a record would reach tleap as two
    reduced cysteines, so they stop the build.
    """
    from .receptor.curator import _pair_records, _ssbond_residues

    sulfur = {(a.chain, f"{a.resseq}{a.icode}"): a for a in protein
              if a.name == "SG" and a.resname in {"CYS", "CYX"}}
    pairs = []
    for line in [*text.splitlines(), *_pair_records(text)[0]]:       # also those that only CONECT names
        if line.startswith("SSBOND"):
            ends = _ssbond_residues(line)
            if ends is None:
                raise ValueError(f"SSBOND record does not join two Cys: {line.strip()}")
            found = [sulfur.get((c.strip(), f"{decode_pdb_number(line[i:i+4])}{line[i+4:i+5].strip()}"))
                     for (c, _), i in zip(ends, (17, 31))]
            if all(found):
                pairs.append((found[0], found[1]))
            elif any(found):
                raise ValueError(f"only one Cys of a disulfide is in protein.chains: {line.strip()}")
    declared = {frozenset(id(a) for a in p) for p in pairs}
    atoms = list(sulfur.values())
    for i, a in enumerate(atoms):
        for b in atoms[i + 1:]:
            if frozenset((id(a), id(b))) not in declared and np.linalg.norm(a.xyz - b.xyz) < 2.5:
                raise ValueError(f"{_sel_text(a)} and {_sel_text(b)} SG are at bonding distance without "
                                 "an SSBOND record; add the record or separate them")
    return pairs


def _ssbond_line(k: int, a: Atom, b: Atom) -> str:
    return (f"SSBOND {k:3d} CYS {a.chain or ' '} {encode_pdb_number(a.resseq, 4)}{a.icode or ' '}   "
            f"CYS {b.chain or ' '} {encode_pdb_number(b.resseq, 4)}{b.icode or ' '}\n")


def _in_chain(residue: list[Atom], atoms: list[Atom]) -> bool:
    """True if a peptide bond joins the residue to another one."""
    own = {(a.chain, a.resseq, a.icode) for a in residue}
    return any({a.name, b.name} == {"N", "C"} and np.linalg.norm(a.xyz - b.xyz) < PEPTIDE_BOND_A
               for a in residue if a.name in {"N", "C"}
               for b in atoms if b.name in {"N", "C"} and b.chain == a.chain and (b.chain, b.resseq, b.icode) not in own)


def _modified_residues(spec: dict, atoms: list[Atom], chains: list[str]) -> list[dict]:
    """``protein.modified`` entries with their atoms: residues of the chain with their own parameters."""
    out = []
    for entry in (spec.get("protein") or {}).get("modified") or []:
        chain, resseq, icode = parse_residue_id(entry.get("residue", ""))
        hits = [a for a in atoms if (a.chain, a.resseq, a.icode) == (chain, resseq, icode)]
        if not hits or chain not in chains:
            raise ValueError(f"protein.modified: no residue {entry.get('residue')!r} in protein.chains")
        if not _in_chain(hits, atoms):
            raise ValueError(f"protein.modified: {entry['residue']} is not part of the protein chain")
        if not (entry.get("prep") and entry.get("frcmod")):
            raise ValueError(f"protein.modified: give prep and frcmod for {entry['residue']}; a residue of "
                             "the chain cannot be parameterized as a free molecule")
        out.append({**entry, "atoms": hits, "resname": hits[0].resname})
    return out


def _check_inventory(atoms: list[Atom], chains: list[str], used: set, spec: dict) -> dict:
    """Every residue of the complex is a component, listed under ``omit``, or an omitted chain."""
    omit = [dict(s) for s in spec.get("omit") or []]
    omitted: set[str] = set()
    left: dict = {}
    other_chains: set[str] = set()
    hits = [0] * len(omit)
    for a in atoms:
        key = (a.chain, a.resseq, a.icode, a.resname)
        if key in used:
            continue
        if a.record == "ATOM" and a.resname in STANDARD_AMINO_ACIDS and a.chain not in chains:
            other_chains.add(a.chain)
            continue
        matched = [i for i, sel in enumerate(omit) if _select([a], sel)]
        for i in matched:
            hits[i] += 1
        if matched:
            omitted.add(_sel_text(a))
        else:
            left[key] = a
    if left:
        names = sorted({_sel_text(a) for a in left.values()})
        shown = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
        raise ValueError(f"residues of the complex are neither in components nor in omit: {shown}. "
                         "List each one, so that nothing is lost without notice")
    unused = [omit[i] for i, n in enumerate(hits) if not n]
    if unused:
        raise ValueError(f"omit entries match nothing: {unused}")
    return {"omitted_residues": sorted(omitted), "omitted_protein_chains": sorted(other_chains)}


# --------------------------------------------------------------------------- main build


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _copy_parameters(entry: dict, base: Path, output: Path, shared: dict) -> dict:
    names = {}
    for kind in ("prep", "frcmod"):
        source = base / entry[kind]
        if not source.is_file():
            raise ValueError(f"{kind}: {source.name} was not found. Give an existing parameter file.")
        key = kind, _sha(source)
        if key not in shared:
            name = f"supplied_{source.name}"
            suffix = 2
            while (output / name).exists():
                name = f"supplied_{suffix}_{source.name}"
                suffix += 1
            shutil.copyfile(source, output / name)
            shared[key] = name
        names[kind] = shared[key]
    return names


def apply_protonation(protein: list[Atom], states: dict) -> list[dict]:
    """Rename protein residues to AMBER protonation-state names, e.g. ``{"A:345": "LYN"}``.

    Only heavy atoms are written, so tleap adds the hydrogens of the named state.
    """
    out = []
    for key, new in states.items():
        try:
            chain, resseq, icode = parse_residue_id(key)
        except ValueError as exc:
            raise ValueError(f"protein.protonation: {exc}") from exc
        res = [a for a in protein if (a.chain, a.resseq, a.icode) == (chain, resseq, icode)]
        if len({a.resname for a in res}) != 1:
            raise ValueError(f"protein.protonation: {key} must match one protein residue. Use CHAIN:RESSEQ.")
        old = res[0].resname
        new = str(new).upper()
        if new not in PROTONATION_STATES.get(old, {old}):
            raise ValueError(f"protonation: {key} is {old}; allowed states "
                             f"{sorted(PROTONATION_STATES.get(old, {old}))}, got {new}")
        for a in res:
            a.resname = new
        out.append({"residue": key, "from": old, "to": new})
    return out


# Side-chain atoms that gain or lose a hydrogen, and the AMBER residue for the number of hydrogens on each.
# A count that is not listed has no residue in the protein force field.
_SIDE_CHAIN_H = {
    "HIS": (("ND1", "NE2"), {(1, 0): "HID", (0, 1): "HIE", (1, 1): "HIP"}),
    "ASP": (("OD1", "OD2"), {(0, 0): "ASP", (1, 0): "ASH", (0, 1): "ASH"}),
    "GLU": (("OE1", "OE2"), {(0, 0): "GLU", (1, 0): "GLH", (0, 1): "GLH"}),
    "LYS": (("NZ",), {(3,): "LYS", (2,): "LYN"}),
    "CYS": (("SG",), {(1,): "CYS", (0,): "CYM"}),
    "ARG": (("NE", "NH1", "NH2"), {(1, 2, 2): "ARG"}),
    "TYR": (("OH",), {(1,): "TYR"}),
}
# Two atoms are bonded up to the sum of their covalent radii (Cordero 2008) plus a tolerance. The CCDC recommends
# 0.40 A; Baber & Hodgkin and Hendlich et al. (BALI) use 0.45 A (compared in daylight.com/meetings/mug01/Sayle).
# Between the two a bond is open. In 27 PDB entries the bonds of Cys to a metal end at 0.21 A, and the next
# sulfur follows at 2 A.
_BOND_TOLERANCE_A, _NO_BOND_A = 0.40, 0.45


def _residues(atoms: list[Atom]) -> list[list[Atom]]:
    """Consecutive atoms of the same residue."""
    out: list[list[Atom]] = []
    for a in atoms:
        if out and (a.chain, a.resseq, a.icode) == (out[-1][0].chain, out[-1][0].resseq, out[-1][0].icode):
            out[-1].append(a)
        else:
            out.append([a])
    return out


def _beyond_bond(position: np.ndarray, element: str, metals: list[Atom]) -> tuple[float, str]:
    """Distance to the closest metal minus the sum of the covalent radii, and which metal at what distance."""
    from .validation.structure_check import covalent_radius

    found = [(float(np.linalg.norm(position - m.xyz)), m) for m in metals]
    return min(((d - covalent_radius(element) - covalent_radius(m.element), f"{d:.2f} A from {_sel_text(m)}")
                for d, m in found), default=(float("inf"), ""))


def _leaves_out_hydroxyls(residues: list[list[Atom]], hydrogens: dict[str, list[Atom]]) -> bool:
    """Whether a Ser, Thr or Tyr has hydrogens on its side chain, but none on its oxygen.

    They are always protonated, so such a model does not show where O-H and S-H hydrogens are missing.
    """
    for res in residues:
        oxygen, hs = {"SER": "OG", "THR": "OG1", "TYR": "OH"}.get(res[0].resname), hydrogens.get(_place(res[0]))
        if hs and {oxygen, "CB"} <= {a.name for a in res}:
            on = {a.name: len(h) for a, h in zip(res, _attached(res, hs, _sel_text(res[0])))}
            if on["CB"] and not on[oxygen]:
                return True
    return False


def _added_hydrogen(res: list[Atom], nitrogen: Atom) -> np.ndarray | None:
    """Where tleap puts the hydrogen of a ring nitrogen of His: 1.01 A away from the ring, in its plane."""
    ring = [a.xyz for a in res if a.name in ("CG", "CD2", "CE1") and np.linalg.norm(a.xyz - nitrogen.xyz) < 1.6]
    if not ring:
        return None
    outward = nitrogen.xyz - np.mean(ring, axis=0)
    return nitrogen.xyz + 1.01 * outward / np.linalg.norm(outward)


def protonation_states(protein: list[Atom], atoms: list[Atom], others: list[Atom], explicit: dict,
                       disulfides: list[tuple[Atom, Atom]], aliases: dict[str, str]) -> list[dict]:
    """Set the residue names of the states that the input shows, and list them.

    A state comes from ``explicit`` (`protein.protonation`, already applied), from the hydrogens of the
    input (``atoms``), or from a metal (in ``others``) on the side chain. Hydrogens can be missing in a model:
    if they fit several states, the usual one is taken and listed as not shown. Hydrogens that no state has,
    or that contradict the residue name or a metal, stop the run. ASH and GLH have their proton on the second
    oxygen; ``aliases`` gets the oxygens that change places.
    """
    from .validation.structure_check import is_metal_donor_pair

    hydrogens: dict[str, list[Atom]] = {}
    for a in atoms:
        if a.is_h:
            hydrogens.setdefault(_place(a), []).append(a)
    residues = _residues(protein)
    metals = [m for m in others if is_metal_donor_pair("N", m.element.upper())]
    given = {f"{c}:{n}{i}" for c, n, i in map(parse_residue_id, explicit)}
    bridged = {_place(a) for pair in disulfides for a in pair}
    thiols_shown = not _leaves_out_hydroxyls(residues, hydrogens)
    out, unclear = [], []
    for res in residues:
        place, name = _place(res[0]), res[0].resname
        family = next((f for f in _SIDE_CHAIN_H if name in PROTONATION_STATES.get(f, {f})), None)
        if family is None or place in bridged:
            continue
        donors, states = _SIDE_CHAIN_H[family]
        at = {a.name: a for a in res}
        hs = hydrogens.get(place, [])
        shown, count, counted = None, (), ""
        if hs and set(donors) <= set(at):
            on = {a.name: len(h) for a, h in zip(res, _attached(res, hs, _sel_text(res[0])))}
            count = tuple(on[d] for d in donors)
            counted = ", ".join(f"{n} H on {d}" for d, n in zip(donors, count))
            shown = states.get(count)
            if shown != family and not any(count) and not (shown and on.get("CB") and thiols_shown):
                shown = None            # no hydrogen is a state only if the model shows the others (CYM)
            wanted = [c for c, s in states.items() if name == family or s == name]
            if place not in given and not any(all(n <= m for n, m in zip(count, c)) for c in wanted):
                unclear.append(f"{_sel_text(res[0])} ({f'its hydrogens show {shown}' if shown else counted})")
                continue
        near = {d: _beyond_bond(at[d].xyz, at[d].element, metals) for d in donors if d in at}
        bound = {d for d, (beyond, _) in near.items() if beyond <= _BOND_TOLERANCE_A}
        close = {d for d, (beyond, _) in near.items() if beyond <= _NO_BOND_A}
        if family == "HIS":             # nor may its hydrogen come to bonding distance of the metal
            for d in near:
                h = _added_hydrogen(res, at[d])
                if h is not None and _beyond_bond(h, "H", metals)[0] <= _NO_BOND_A:
                    close.add(d)
        metal = ", ".join(f"{d} is {near[d][1]}" for d in donors if d in close)
        state, reason, open_ = name, "protein.protonation" if place in given else "residue name", False
        if place not in given and name == family:
            if shown:
                state, reason = shown, f"hydrogens of the input ({counted})"
            elif metal and family in ("HIS", "CYS"):
                # His: the hydrogen is on the other nitrogen. Cys: a thiolate, if the bond is one
                state = states.get(tuple(int(d not in close) for d in donors))
                if state is None or family == "CYS" and not bound:
                    unclear.append(f"{_sel_text(res[0])} ({metal})")
                    continue
                reason = metal
            elif family == "HIS" or counted:
                open_ = True
                reason = (f"not shown by the input{f' ({counted})' if counted else ''}; "
                          f"tleap builds {'HIE' if family == 'HIS' else family}")
        on_metal = {"HID": {"ND1"}, "HIE": {"NE2"}, "HIP": {"ND1", "NE2"}, "HIS": {"NE2"}, "LYS": {"NZ"},
                    "CYS": {"SG"} if any(count) else set()}
        blocked = bound & on_metal.get(state, set())
        if blocked and not (state == "CYS" and place in given):
            unclear.append(f"{_sel_text(res[0])} ({state} has a hydrogen on {'/'.join(sorted(blocked))}, but {metal})")
            continue
        if state in ("ASH", "GLH") and shown == state and count[0]:
            first, second = donors
            aliases.update({f"{place}@{first}": f"{place}@{second}", f"{place}@{second}": f"{place}@{first}"})
            for a in res:
                a.name = {first: second, second: first}.get(a.name, a.name)
        for a in res:
            a.resname = state
        if state != family or family == "HIS" or open_:
            out.append({"residue": place, "from": family, "to": state, "reason": reason})
    if unclear:
        raise ValueError(f"the protonation state of these residues is contradictory or open: "
                         f"{'; '.join(unclear)}. Name the state under protein.protonation (e.g. {{\"A:94\": HID}}), "
                         "or correct the hydrogens of the residue. A state that AMBER lacks needs protein.modified "
                         "with its own prep and frcmod")
    return out


# C-N or O3'-P: a bond up to the first distance, a chain break from the second one on. Among 16000 neighbours of
# 27 PDB entries the longest bond has 1.83 A and the closest ends of a gap are 3.25 A apart.
_JOINED_A, _BREAK_A = 2.5, 3.0


def chain_breaks(polymer: list[Atom]) -> list[tuple[Atom, Atom, float]]:
    """Neighbours in the file and the chain that no bond joins, with the distance of the ends.

    tleap bonds every residue to the next one unless a TER stands between them, whatever the distance.
    """
    out = []
    residues = _residues(polymer)
    for first, second in zip(residues, residues[1:]):
        a, b = {x.name: x for x in first}, {x.name: x for x in second}
        if first[0].chain != second[0].chain:
            continue
        where = f"{_sel_text(first[0])} and {_sel_text(second[0])}"
        ends = [float(np.linalg.norm(a[u].xyz - b[v].xyz)) for u, v in (("C", "N"), ("O3'", "P")) if u in a and v in b]
        if ends:
            gap, joined, broken = min(ends), _JOINED_A, _BREAK_A
        elif "CA" in a and "CA" in b:             # an end atom is missing in the model
            gap = float(np.linalg.norm(a["CA"].xyz - b["CA"].xyz))
            joined = broken = 4.3
        elif "O3'" in a or "O3'" in b:            # a strand that starts without phosphate, or next to protein
            gap, joined, broken = min(float(np.linalg.norm(x.xyz - y.xyz)) for x in first for y in second), 0.0, 0.0
        else:
            raise ValueError(f"{where} follow each other in chain {first[0].chain}, but they lack the atoms that "
                             "show whether they are bonded. Complete them in the model")
        if joined < gap < broken:
            raise ValueError(f"{where}: the chain ends are {gap:.2f} A apart, too far for a bond and too close for "
                             "a gap in the model. Repair the model there")
        if gap > joined:
            out.append((first[0], second[0], gap))
    return out


def _polymer_lines(polymer: list[Atom], breaks: list[tuple[Atom, Atom, float]]) -> tuple[list[str], list[list[Atom]]]:
    """SEQRES records and the segments of the chains.

    mdflow joins two residues whose numbers skip only if SEQRES has them next to each other, and separates
    them at a TER. SEQRES therefore lists the residues of this file, without the missing ones.
    """
    starts = {id(b) for _, b, _ in breaks}
    segments: list[list[Atom]] = []
    chains: dict[str, list[str]] = {}
    for res in _residues(polymer):
        new = not segments or segments[-1][-1].chain != res[0].chain or id(res[0]) in starts
        if new:
            segments.append([])
        segments[-1] += res
        chains.setdefault(res[0].chain, []).append(res[0].resname)
    lines = []
    for chain, names in chains.items():
        for k in range(0, len(names), 13):
            lines.append(f"SEQRES {k // 13 + 1:3d} {chain or ' '} {len(names):4d}  "
                         + " ".join(f"{n:>3s}" for n in names[k:k + 13]) + "\n")
    return lines, segments


def _check_segment_ends(segments: list[list[Atom]]) -> None:
    """tleap has no terminal form of these residues and would leave the backbone open there."""
    for segment in segments:
        residues = _residues(segment)
        for res in (residues[0], residues[-1]):
            if res[0].resname in {"ASH", "GLH", "LYN", "CYM"}:
                raise ValueError(f"{_sel_text(res[0])} is at a chain end, and AMBER has {res[0].resname} only inside a "
                                 "chain. Name another state under protein.protonation, or cap the chain (ACE, NME)")


# keys of the spec; a list holds entries of the same form, and None is any value
_SELECTOR = dict.fromkeys(("chain", "resname", "resseq", "icode", "name"))
_SPEC = {
    "complex": None,
    "protein": {"chains": None, "protonation": None, "modified": [dict.fromkeys(("residue", "prep", "frcmod"))]},
    "components": [{"from": _SELECTOR, **dict.fromkeys(("smiles", "resname", "chain", "resseq", "charge", "prep",
                                                        "frcmod", "charge_method"))}],
    "omit": [_SELECTOR],
    "placed": {"source": None, "citation": None, "resseq_offset": None, "chain_map": None, "fit_radius": None,
               "atoms": [{"select": {**_SELECTOR, "near": _SELECTOR, "within": None},
                          "adjust": dict.fromkeys(("donors", "target", "min_other")),
                          **dict.fromkeys(("chain", "resseq", "name", "resname", "element"))}]},
    "restraints": [dict.fromkeys(("atoms", "r1", "r2", "r3", "r4", "k", "comment"))],
    "restrained_production": None,
    "mdflow": None,            # merged into system.yaml; mdflow checks the keys
}


def _check_keys(value, known, where: str = "") -> None:
    """Stop at a key that nothing reads: a misspelled option would be ignored."""
    if isinstance(known, list):
        for i, item in enumerate(value or []):
            _check_keys(item, known[0], f"{where}[{i}]")
    elif isinstance(known, dict) and isinstance(value, dict):
        for key, item in value.items():
            here = f"{where}.{key}" if where else str(key)
            if key not in known:
                near = difflib.get_close_matches(str(key), known, n=1)
                raise ValueError(f"unknown key {here} in the spec"
                                 + (f"; did you mean {near[0]}?" if near else f"; known keys: {', '.join(known)}"))
            _check_keys(item, known[key], here)


def _check_window(r: dict, where: str) -> None:
    """The conditions that mdflow sets for r1..r4 and k. It reads them only after the topology is built."""
    atoms, given = r.get("atoms") or [], {k: r[k] for k in ("r1", "r2", "r3", "r4", "k") if r.get(k) is not None}
    if len(atoms) not in (2, 3) or len(set(atoms)) != len(atoms):
        raise ValueError(f"{where} needs 2 different atoms (distance) or 3 (angle), got {atoms}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in given.values()):
        raise ValueError(f"{where}: r1..r4 and k must be finite numbers, got {given}")
    if len(atoms) == 3 and not {"r2", "r3", "k"} <= set(given):
        raise ValueError(f"{where}: an angle needs r2, r3 and k (degrees, kcal/mol/rad^2)")
    if len(atoms) == 3 and max(given[k] for k in ("r2", "r3", "r4") if k in given) > 180:
        raise ValueError(f"{where}: an angle has no value above 180 degrees; leave out r4 for a window that ends at 180")
    upper = given.get("r3", 3.2)            # below: the values that mdflow takes for what is left out
    usual = {"r1": 0.0, "r4": 180.0} if len(atoms) == 3 else \
        {"r1": 0.0, "r2": 0.5, "r3": 3.2, "r4": 8.0 if upper <= 5.0 else upper + 3.0, "k": 2.0}
    r1, r2, r3, r4, k = ({**usual, **given}[x] for x in ("r1", "r2", "r3", "r4", "k"))
    if not 0 <= r1 <= r2 <= r3 <= r4:
        raise ValueError(f"{where} needs 0 <= r1 <= r2 <= r3 <= r4, got {r1}, {r2}, {r3}, {r4}")
    if k <= 0 or r1 == r2 > 0 or (r3 == r4 and not (len(atoms) == 3 and r3 == 180)):
        raise ValueError(f"{where} exerts no force on one side: k must be positive, r1 < r2 and r3 < r4")


def build_mdflow_input(spec_path: Path, out_dir: Path, *, parameterize_components: bool = False,
                       amber_bin: Path | None = None) -> dict:
    spec_path = Path(spec_path)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing populated output directory: {out_dir}")
    spec = yaml.safe_load(spec_path.read_text())
    _check_keys(spec, _SPEC)
    for i, r in enumerate(spec.get("restraints") or []):
        _check_window(r, f"restraints[{i}]")
    held = spec.get("restrained_production", True)
    if not isinstance(held, bool):
        raise ValueError(f"restrained_production must be true or false, not {held!r}: whether the stages rest_pr and "
                         "pre_pr run before the production run, which is not restrained")
    base = spec_path.parent
    complex_path = (base / spec["complex"]).resolve()
    from .receptor.curator import _resolve_altlocs
    from .validation.structure_io import require_single_model

    text = read_as_pdb_text(complex_path)
    require_single_model(text, str(complex_path))
    text, altlocs = _resolve_altlocs(text)
    atoms = read_pdb(complex_path, text=text)
    chains = [str(c) for c in spec.get("protein", {}).get("chains", [])]
    if not chains:
        raise ValueError("protein.chains is required")
    modified = _modified_residues(spec, atoms, chains)
    custom_atoms = {id(a) for m in modified for a in m["atoms"]}
    residue_info = {a.resname: gemmi.find_tabulated_residue(a.resname) for a in atoms}
    protein = [a for a in atoms if id(a) in custom_atoms or
               (a.chain in chains and a.record == "ATOM" and not a.is_h
                and (residue_info[a.resname].is_amino_acid() or a.resname in PROTONATION_STATES
                     or a.resname in {"CYX", "ACE", "NME", "NHE"}))]
    # caps and other force-field residues of the chain that are HETATM records
    kept = {id(a) for a in protein}
    for res in _residues([a for a in atoms if a.chain in chains and a.record == "HETATM" and not a.is_h
                          and a.resname in STANDARD_AMINO_ACIDS and id(a) not in kept]):
        if _in_chain(res, atoms):
            kept |= {id(a) for a in res}
    protein = [a for a in atoms if id(a) in kept]
    if not protein:
        raise ValueError(f"no protein atoms in protein.chains {chains}. Select a protein chain.")
    omit = spec.get("omit") or []
    nucleic = [a for a in atoms if a.chain in chains and not a.is_h
               and residue_info[a.resname].is_nucleic_acid()
               and not any(_select([a], sel) for sel in omit)]
    nucleic_types = {residue_info[a.resname].kind.name for a in nucleic}
    forcefield = (spec.get("mdflow") or {}).get("forcefield") or {}
    general = str(forcefield.get("general", ""))
    if nucleic_types and not (len(nucleic_types) == 1 and general.startswith(next(iter(nucleic_types)) + ".")):
        types = " and ".join(sorted(nucleic_types))
        raise ValueError(f"protein.chains keeps {types} residues. Set mdflow.forcefield.general to a matching "
                         "leaprc name (e.g. DNA.OL15 or RNA.OL3). For mixed DNA/RNA, prepare the topology "
                         "with both force fields. Use omit for nucleic acids you intend to remove.")
    disulfides = _disulfides(text, protein)
    protonation = apply_protonation(protein, spec.get("protein", {}).get("protonation") or {})
    keep_ids = {id(a) for a in protein + nucleic}
    polymer = [a for a in atoms if id(a) in keep_ids]
    breaks = chain_breaks(polymer)
    used = {(a.chain, a.resseq, a.icode, a.resname) for a in polymer}
    ions, ion_source = ion_units(amber_bin)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "components").mkdir()
    out_atoms: list[Atom] = list(polymer)
    blocks: list[list[Atom]] = []
    comps = []
    comp_mols: dict = {}
    by_resname: dict[str, dict] = {}
    supplied: dict[tuple[str, str], str] = {}
    aliases: dict[str, str] = {}        # atoms renamed for the force field: selector -> selector
    atom_types: set[str] = set()        # gaff or gaff2, from the charge methods
    molecules: list[str] = []           # residue names of the components with more than one heavy atom
    for entry in spec.get("components") or []:
        sel = entry["from"]
        if isinstance(sel, str):
            try:
                chain, number, icode = parse_residue_id(sel)
            except ValueError as exc:
                raise ValueError(f"components.from: {exc}") from exc
            sel = {"chain": chain, "resseq": number, "icode": icode}
        res_atoms = [a for a in _select(atoms, sel) if a.record in ("ATOM", "HETATM")]
        if _in_chain(res_atoms, protein):
            raise ValueError(f"component selection {sel} is a residue of the protein chain; list it under "
                             "protein.modified with its prep and frcmod")
        keys = {(a.chain, a.resseq, a.icode, a.resname) for a in res_atoms}
        if len(keys) != 1:
            raise ValueError(f"components.from {sel} matches {len(keys)} residues. Use CHAIN:RESSEQ for one residue.")
        whole = [a for a in atoms if (a.chain, a.resseq, a.icode, a.resname)
                 == (res_atoms[0].chain, res_atoms[0].resseq, res_atoms[0].icode, res_atoms[0].resname)]
        if len(whole) != len(res_atoms):
            raise ValueError(f"component selection {sel} takes {len(res_atoms)} of the {len(whole)} atoms of "
                             f"{_sel_text(res_atoms[0])}; select whole residues")
        resname = str(entry.get("resname") or res_atoms[0].resname)
        water = _is_water(str(entry.get("smiles", "")))
        if water:
            # a water of the reaction is a water of the solvent model, which adds its hydrogens
            resname = "WAT"
        if len(resname) > 3:
            raise ValueError(f"resname {resname!r} longer than 3 characters")
        chain = str(entry.get("chain") or res_atoms[0].chain)
        resseq = int(entry.get("resseq", res_atoms[0].resseq))
        icode = "" if "resseq" in entry else res_atoms[0].icode
        same = by_resname.get(resname)
        supplied_files = bool(entry.get("prep") and entry.get("frcmod"))
        prep_h = same["prep_h"] if same else None
        prep_only = same is not None and same["prep_only"]         # hydrogens under names that are not known
        if same is None and supplied_files and not parameterize_components and (base / entry["prep"]).is_file():
            prep_h = _prep_hydrogens(base / entry["prep"], resname, {a.name for a in res_atoms if not a.is_h})
            prep_only = prep_h is None
        c_atoms, bonds, charge, stereo, molh, equal, from_input = _build_component(
            res_atoms, entry["smiles"], resname, chain, resseq, prep_h)
        for a in c_atoms:
            a.icode = icode
        place = f"{chain}:{resseq}{icode}"
        source = {(a.chain, a.resseq, a.icode, a.resname) for a in res_atoms}
        if source & used:
            raise ValueError(f"component selection {sel} repeats a residue that is already in use")
        used |= source
        if water:
            aliases[f"{place}@{c_atoms[0].name}"] = f"{place}@O"
            c_atoms[0].name = "O"
        elif len(c_atoms) == 1 and not supplied_files:
            resname, ion_name = _ion_unit(ions, resname, c_atoms[0].element, charge, f"component {resname} {place}")
            aliases[f"{place}@{c_atoms[0].name}"] = f"{place}@{ion_name}"
            c_atoms[0].name, c_atoms[0].resname = ion_name, resname
            same = by_resname.get(resname)
        # one residue name has one set of atom names: those of the prep file, or of the first copy
        by_parent = _hydrogens_by_parent(c_atoms, bonds)
        names = prep_h if prep_h is not None else same["h_names"] if same else None
        if names is not None:
            other = sorted(n for n, hs in by_parent.items() if len(hs) != len(names.get(n, [])))
            if other and prep_h is not None:
                raise ValueError(f"component {resname} {place}: the SMILES and the structure put another number of "
                                 f"hydrogens on {', '.join(other)} than the prep file. Both must describe one state, "
                                 "with the same atom names")
            if not other:
                for n, hs in by_parent.items():
                    for h, new in zip(hs, names[n]):
                        h.name = new
        h_names = {n: [h.name for h in hs] for n, hs in by_parent.items()}
        if prep_only or water:
            c_atoms = [a for a in c_atoms if not a.is_h]
            bonds = [(i, j) for i, j in bonds if max(i, j) < len(c_atoms)]
            from_input = {}
        # restraints use the hydrogen names of the input
        for h in res_atoms:
            if h.is_h:
                aliases[f"{place}@{h.name}"] = f"{place}@{h.name} (this hydrogen is not written)"
        for i, h in from_input.items():
            aliases[f"{place}@{h.name}"] = f"{place}@{c_atoms[i].name}"
        if place in comp_mols:
            raise ValueError(f"two components are written as {place}; give one another chain or resseq")
        comp_mols[place] = (molh, c_atoms, equal)
        if "charge" in entry and int(entry["charge"]) != charge:
            raise ValueError(f"component {resname}: SMILES charge {charge}, spec charge {entry['charge']}")
        # one residue name is one residue template in tleap: copies must be the same molecule
        signature = (charge, sorted((a.name, a.element.upper()) for a in c_atoms),
                     sorted(tuple(sorted((c_atoms[i].name, c_atoms[j].name))) for i, j in bonds))
        if same is not None and same["signature"] != signature:
            raise ValueError(f"components {same['place']} and {place} share the "
                             f"residue name {resname} but differ in charge, atoms or bonds; rename one")
        stem = resname if same is None else f"{resname}_{chain}{resseq}{icode}"
        comp_pdb = out_dir / "components" / f"{stem}.pdb"
        write_component_pdb(comp_pdb, [replace(a, icode="") for a in c_atoms], bonds)
        rec = {"resname": resname, "chain": chain, "resseq": resseq, "from": sel, "smiles": entry["smiles"],
               "net_charge": charge, "n_atoms": len(c_atoms),
               "n_h_added": sum(a.is_h for a in c_atoms) - len(from_input), "n_h_from_input": len(from_input),
               "stereo": stereo, "stereo_ok": all(s["ok"] for s in stereo), "pdb": f"components/{comp_pdb.name}"}
        if same is not None:
            parameters = same["record"].get("parameters", {})
            if supplied_files and not parameterize_components:
                for kind in ("prep", "frcmod"):
                    source = base / entry[kind]
                    if (kind not in parameters or not source.is_file()
                            or _sha(source) != _sha(out_dir / "components" / parameters[kind])):
                        raise ValueError(f"components for {resname} need one shared {kind} file. "
                                         "Give the same files on the first copy or rename one residue.")
            if parameters:
                rec["parameters"] = {**parameters, "shared_with": same["record"]["pdb"]}
        elif water or (molh.GetNumAtoms() == 1 and not supplied_files):
            # monatomic ion or water: the residue and its parameters come with the mdflow force field
            rec["parameters"] = {"force_field_water" if water else "force_field_ion": True}
        elif parameterize_components and molh.GetNumAtoms() > 1:
            method = str(entry.get("charge_method", "abcg2"))
            atom_types.add(_atom_types(method))
            if len(atom_types | ({general} if general.startswith("gaff") else set())) > 1:
                raise ValueError(f"component {resname}: charge_method {method} needs mdflow.forcefield.general: "
                                 f"{_atom_types(method)}, but the other components or the spec use another one. mdflow "
                                 "loads one of them: use bcc (gaff) or abcg2 (gaff2) for every component")
            rec["parameters"] = parameterize(comp_pdb, resname, charge, amber_bin, method)
        elif supplied_files:
            rec["parameters"] = {
                **_copy_parameters(entry, base, out_dir / "components", supplied),
                "supplied": True,
            }
        if prep_only:
            rec["hydrogens"] = "not written: tleap builds them from the supplied file"
        if icode:
            rec["icode"] = icode
        by_resname.setdefault(resname, {"signature": signature, "place": place, "record": rec, "h_names": h_names,
                                        "prep_h": prep_h, "prep_only": prep_only})
        comps.append(rec)
        out_atoms += c_atoms
        blocks.append(c_atoms)
        if molh.GetNumHeavyAtoms() > 1:
            molecules.append(resname)
    inventory = _check_inventory(atoms, chains, used, spec)
    placement = None
    if spec.get("placed"):
        placed, placement = place_atoms(spec["placed"], base, atoms, out_atoms, ions, aliases)
        for a in placed:
            out_atoms.append(a)
            blocks.append([a])
    polymer_ids = {id(a) for a in polymer}
    states = protonation_states([a for a in protein if id(a) not in custom_atoms], atoms,
                                [a for a in out_atoms if id(a) not in polymer_ids],
                                spec["protein"].get("protonation") or {}, disulfides, aliases)
    # complex_md.pdb; mdflow expects the residues that it counts as solvent after all others
    seqres, segments = _polymer_lines(polymer, breaks)
    _check_segment_ends(segments)
    blocks.sort(key=lambda b: 2 if b[0].resname in WATER_NAMES else int(_is_salt(b)))
    lines, serial = seqres, 0
    for block in segments + blocks:
        for a in block:
            serial += 1
            lines.append(pdb_line(serial, a))
        lines.append("TER\n")
    ssbond = "".join(_ssbond_line(k, a, b) for k, (a, b) in enumerate(disulfides, start=1))
    (out_dir / "complex_md.pdb").write_text(ssbond + "".join(lines) + "END\n")
    stereo_bad = [c["resname"] for c in comps if not c["stereo_ok"]]
    # restraints request
    restraints = spec.get("restraints") or []
    by_sel = {f"{_place(a)}@{a.name}": a for a in out_atoms}
    req = []
    for r in restraints:
        sels = [_resolve_smarts_selector(s_, comp_mols) if "@smarts:" in s_ else aliases.get(s_, s_)
                for s_ in r["atoms"]]
        missing = [s for s in sels if s not in by_sel]
        if missing:
            raise ValueError(f"restraint atoms not in complex_md.pdb: {missing}")
        item = {k: v for k, v in r.items() if k != "atoms"}
        item["atoms"] = [{"selector": s, "resname": by_sel[s].resname, "name": by_sel[s].name,
                          "xyz": [round(float(x), 3) for x in by_sel[s].xyz]} for s in sels]
        for a_, given in zip(item["atoms"], r["atoms"]):
            if given != a_["selector"]:
                a_["given"] = given
        item["distance_A_now"] = (round(float(np.linalg.norm(by_sel[sels[0]].xyz - by_sel[sels[1]].xyz)), 2)
                                  if len(sels) == 2 else None)
        req.append(item)
    (out_dir / "restraints.request.json").write_text(json.dumps(req, indent=2) + "\n")
    # system.yaml skeleton
    cfg: dict = {"input": {"pdb": "complex_md.pdb"}}
    own = [c["parameters"] for c in comps if "prep" in (c.get("parameters") or {})]
    for m in modified:
        own.append(_copy_parameters(m, base, out_dir / "components", supplied))
    preps = list(dict.fromkeys(f"components/{p['prep']}" for p in own))
    frcmods = list(dict.fromkeys(f"components/{p['frcmod']}" for p in own))
    if preps:
        cfg["forcefield"] = {"custom_prep": preps, "custom_frcmod": frcmods}
    if atom_types == {"gaff"}:
        cfg["forcefield"]["general"] = "gaff"       # mdflow's default is gaff2
    # Without a mask, mdflow takes the second chain of the file as the ligand of MM/PBSA
    mmpbsa = (spec.get("mdflow") or {}).get("mmpbsa") or {}
    names = [res[0].resname for res in _residues(out_atoms)]
    ligand_mask = None
    if (len(molecules) == 1 and names.count(molecules[0]) == 1 and not molecules[0].isdigit()
            and not any(mmpbsa.get(k) for k in ("ligand_mask", "ligand_chains", "receptor_chains", "receptor_extra"))):
        ligand_mask = f":{molecules[0]}"
        cfg["mmpbsa"] = {"ligand_mask": ligand_mask}
    no_ligand = not (ligand_mask or mmpbsa.get("ligand_mask") or mmpbsa.get("ligand_chains"))
    if req and not held:
        # Without these two stages the restraints end with the equilibration, and production starts
        # from a pose that was never released stepwise.
        cfg["md"] = {"rest_pr": {"enabled": False}, "pre_pr": {"enabled": False}}
    cfg = _merge(cfg, spec.get("mdflow") or {})
    stages = {"rest_pr": "rest_pr (50 ns by default)", "pre_pr": "pre_pr (stepwise release, about 10 ns)"}
    on = [text for key, text in stages.items() if ((cfg.get("md") or {}).get(key) or {}).get("enabled", True)]
    acting = (f"Restraints act in {', '.join(['equilibrate', *on])}{'' if on else ' only'}. "
              "The production run is not restrained.")
    set_ligand = ("set mmpbsa.ligand_mask in system.yaml to the substrate (AMBER mask) before MM/PBSA; without it "
                  "mdflow takes the second chain of complex_md.pdb as the ligand. Molecules: "
                  + (", ".join(f":{m}" for m in sorted(set(molecules))) or "none"))
    header = ("# mdflow config written by `pairzyme mdflow-input`.\n"
              + ("# Restraints are added by `pairzyme mdflow-restraints` after `mdflow run --to prepare`.\n"
                 f"# {acting}\n" if req else "")
              + (f"# To do: {set_ligand}\n" if no_ligand else ""))
    (out_dir / "system.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    missing_params = sorted({c["resname"] for c in comps if not c.get("parameters")})
    steps = []
    if missing_params:
        steps.append(f"supply prep/frcmod for {missing_params} (or rerun with --parameterize) and list them "
                     "under forcefield.custom_prep / custom_frcmod")
    if no_ligand:
        steps.append(set_ligand)
    steps.append("mdflow run -c system.yaml -w run --to prepare")
    if req:
        steps.append("pairzyme mdflow-restraints --input . --prepared run/a_top/complex.pdb")
        steps.append("mdflow run -c system.yaml -w run --from minimize")
    else:
        steps.append("mdflow run -c system.yaml -w run --from minimize")
    manifest = {
        "schema_version": 1, "spec": str(spec_path.resolve()), "complex": str(complex_path),
        "complex_sha256": _sha(complex_path), "protein_chains": chains,
        "protein_heavy_atoms": sum(not a.is_h for a in protein),
        "nucleic_acid_heavy_atoms": len(nucleic),
        "other_heavy_atoms": sum(not a.is_h for a in out_atoms) - sum(not a.is_h for a in polymer),
        "protonation": protonation, "protonation_states": states,
        "chain_breaks": [{"between": [_sel_text(a), _sel_text(b)], "distance_A": round(d, 2)} for a, b, d in breaks],
        "modified_residues": [{"residue": m["residue"], "resname": m["resname"]} for m in modified],
        "disulfides": [[_sel_text(a), _sel_text(b)] for a, b in disulfides],
        "altloc_residues_resolved": altlocs, **inventory,
        "components": comps, "placement": placement,
        "ion_library": ion_source, "mmpbsa_ligand_mask": ligand_mask or mmpbsa.get("ligand_mask"),
        "restraints": len(req), **({"restraint_stages": acting} if req else {}),
        "net_charge_ligands": sum(c["net_charge"] for c in comps),
        "status": "stereo_mismatch" if stereo_bad else "ready_for_mdflow_prepare",
        "review": ["chemical state of each component", "placed atoms against their citation",
                   "ligand parameters (not validated here)"],
        "next": steps,
    }
    manifest["files_sha256"] = {str(p.relative_to(out_dir)): _sha(p) for p in sorted(out_dir.rglob("*"))
                                if p.is_file()}
    (out_dir / "mdflow_input.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _is_water(smiles: str) -> bool:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return (mol is not None and mol.GetNumHeavyAtoms() == 1 and Chem.GetFormalCharge(mol) == 0
            and Chem.MolToSmiles(Chem.RemoveHs(mol)) == "O")


def _merge(a: dict, b: dict) -> dict:
    """``b`` over ``a``. Lists are joined, with ``b`` last: a file of ``b`` is loaded after those of ``a``."""
    out = dict(a)
    for k, v in b.items():
        old = out.get(k)
        if isinstance(v, dict) and isinstance(old, dict):
            v = _merge(old, v)
        elif isinstance(v, list) and isinstance(old, list):
            v = old + [x for x in v if x not in old]
        out[k] = v
    return out


# --------------------------------------------------------------------------- restraints after prepare


# Names that prepare changes on purpose. tleap: HIS = HIE, and addPdbAtomMap of the nucleic acid leaprc files;
# mdflow: the Cys of a disulfide, and its names for salt ions
_PREPARED_RESIDUE = {"CYS": "CYX", "HIS": "HIE", "NA": "Na+", "CL": "Cl-", "K": "K+"}
_PREPARED_ATOM = {"O1P": "OP1", "O2P": "OP2", "O3P": "OP3", "OA": "OP1", "OB": "OP2", "C5M": "C7", "O1'": "O4'"}


def _name_after_prepare(old: str, name: str, prepared: Atom) -> bool:
    """Whether ``prepared`` has the names that mdflow and tleap give atom ``name`` of a residue ``old``."""
    new = prepared.resname
    if (old, name) == (new, prepared.name):
        return True
    if gemmi.find_tabulated_residue(old).is_nucleic_acid():
        name = name.replace("*", "'")
        return new in (old, f"{old}5", f"{old}3") and prepared.name in (name, _PREPARED_ATOM.get(name))
    if new != old and new != _PREPARED_RESIDUE.get(old) and not {old, new} <= WATER_NAMES:
        return False
    ion = old == name and old in _PREPARED_RESIDUE
    return prepared.name == (new if ion else name)


def _translation(orig: list[Atom], prep: list[Atom], resid: list[int], tol: float) -> np.ndarray:
    """The shift from complex_md.pdb to the prepared PDB that puts every solute atom on the same atom.

    One matched atom does not give it: another copy of the residue has the same names. Nor do the
    coordinates alone show that the atoms still have their names, which the restraints select.
    ``resid``: residue index of each atom of ``prep``.
    """
    from scipy.spatial import cKDTree

    heavy = [a for a in orig if not a.is_h and a.resname not in WATER_NAMES]
    xyz, target = np.array([a.xyz for a in heavy]), np.array([a.xyz for a in prep])
    tree = cKDTree(target)
    where: dict[str, list[int]] = {}
    for i, a in enumerate(prep):
        where.setdefault(a.name, []).append(i)
    anchors = [k for k, a in enumerate(heavy) if a.name in where]
    if not anchors:
        raise ValueError("the prepared PDB has none of the atom names of complex_md.pdb; is it of this input?")
    k = min(anchors, key=lambda k: len(where[heavy[k].name]))
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    most = 0
    for i in where[heavy[k].name]:
        shift = target[i] - xyz[k]
        distance, partner = tree.query(xyz + shift)
        found = int((distance <= tol).sum())
        most = max(most, found)
        if found == len(heavy) and all(np.linalg.norm(shift - f) > tol for f, _ in fits):
            fits.append((shift, partner))
    if len(fits) != 1:
        raise ValueError(f"{len(fits)} translations put all {len(heavy)} heavy solute atoms of complex_md.pdb on atoms "
                         f"of the prepared PDB, need 1 (best: {most} atoms within {tol} A). Give the "
                         "a_top/complex.pdb that mdflow prepared from this complex_md.pdb, before any MD")
    shift, partner = fits[0]
    residue: dict[str, int] = {}          # residue of complex_md.pdb -> its residue in the prepared PDB
    wrong = [f"{_sel_text(a)}@{a.name} is {prep[j].resname} {resid[j]}@{prep[j].name}" for a, j in zip(heavy, partner)
             if not _name_after_prepare(a.resname, a.name, prep[j]) or residue.setdefault(a.reskey, resid[j]) != resid[j]]
    if wrong:
        raise ValueError(f"names in the prepared PDB differ from complex_md.pdb at the same places, for {len(wrong)} "
                         f"atoms: {'; '.join(wrong[:4])}{' ...' if len(wrong) > 4 else ''}. Give the "
                         "a_top/complex.pdb that mdflow prepared from this complex_md.pdb")
    return shift


def resolve_restraints(input_dir: Path, prepared_pdb: Path, config: Path | None = None,
                       tol: float = 0.05) -> dict:
    """Find each requested atom in mdflow's prepared PDB and write `restraints.distance` into system.yaml."""
    input_dir = Path(input_dir)
    req = json.loads((input_dir / "restraints.request.json").read_text())
    if not req:
        raise ValueError("restraints.request.json is empty")
    config = Path(config) if config else input_dir / "system.yaml"
    prep = read_pdb(prepared_pdb)
    resid, prev, idx = [], None, 0
    for a in prep:
        key = a.reskey
        if key != prev:
            idx += 1
            prev = key
        resid.append(idx)
    shift = _translation(read_pdb(input_dir / "complex_md.pdb"), prep, resid, tol)
    coords = np.array([a.xyz for a in prep])
    out = []
    for r in req:
        iat = []
        for at in r["atoms"]:
            target = np.array(at["xyz"]) + shift
            d = np.linalg.norm(coords - target, axis=1)
            j = int(np.argmin(d))
            if d[j] > tol or not _name_after_prepare(at.get("resname", prep[j].resname), at["name"], prep[j]):
                raise ValueError(f"{at['selector']}: no atom {at['name']} within {tol} A in the prepared PDB "
                                 f"(nearest {prep[j].name} at {d[j]:.3f} A)")
            iat.append(f"{resid[j]}@{prep[j].name}")
        item = {"atoms": iat}
        item.update({k: v for k, v in r.items() if k not in ("atoms", "distance_A_now")})
        out.append(item)
    text = config.read_text()
    cfg = yaml.safe_load(text) or {}
    # keep the restraints of the user; those of an earlier run of this command are written anew
    done = input_dir / "restraints.resolved.json"
    earlier = [r["atoms"] for r in json.loads(done.read_text())] if done.is_file() else []
    section = cfg.get("restraints") or {}
    kept = [r for r in section.get("distance") or [] if r.get("atoms") not in earlier]
    twice = [r["atoms"] for r in out if any(set(r["atoms"]) == set(k.get("atoms") or []) for k in kept)]
    if twice:
        raise ValueError(f"{config.name} already restrains {twice}; remove those entries or the ones of the spec")
    cfg["restraints"] = {**section, "distance": kept + out}
    done.write_text(json.dumps(out, indent=2) + "\n")
    header = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#"))
    config.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return {"config": str(config), "prepared": str(prepared_pdb), "kept_restraints": kept,
            "translation_A": [round(float(x), 3) for x in shift],
            "restraints": [{"from": [a["selector"] for a in r["atoms"]], "to": o["atoms"]} for r, o in zip(req, out)]}
