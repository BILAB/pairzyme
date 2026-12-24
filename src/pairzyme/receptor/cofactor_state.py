"""Turn a crystal cofactor into another chemical state and check its stereo.

Nothing here edits cofactor chemistry by rule. The target state is a complete
molecule given as SMILES with explicit stereo (e.g. SAM for a crystal SAH,
ATP for a crystal ADP), following EnzyDock (doi:10.1021/acs.jctc.9b00366,
10.1021/acs.jcim.5c00201):

1. The crystal residue becomes an RDKit molecule from its heavy-atom
   coordinates (proximity bonds; bond orders are not used).
2. Crystal atoms are mapped onto the target heavy atoms by RDKit MCS
   (elements must match, any bond order, ring matches ring) or by a user
   CSV (``crystal_atom,target_index``) that replaces the MCS.
3. Matched atoms keep their crystal coordinates and names. Only unmatched
   target atoms are placed: the target is embedded with the matched crystal
   coordinates as a coordinate map (SMILES stereo enforced), aligned onto the
   matched atoms, and the new atoms are relaxed with the matched atoms fixed.
   Of several conformers, the one with the most room among the other atoms of
   the structure is kept.
4. The stereo of the written residue is checked against the target SMILES
   with the new CIP labeler (``rdCIPLabeler``); the legacy ``_CIPCode`` from
   ``AssignStereochemistryFrom3D`` can invert, e.g., the SAM sulfonium.

The closest heavy atom of the protein, and of all else (metals, ligands,
waters), is reported for each added atom. An added atom within bonding
distance of another residue is listed under ``clashes``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from ..defaults import DEFAULT_ASSEMBLY_CONTACT_FACTOR
from ..ligand_conect import _with_charge
from ..pose_select import BondAssignError, assign_atoms, conect_lines, end_atoms_to_exchange
from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES, Atom, parse_pdb, parse_residue_id
from ..validation.structure_check import METAL_CLASH_A, covalent_radius, is_metal_donor_pair
from ..validation.structure_io import read_as_pdb_text, require_single_model
from .curator import _conect_serials, _resolve_altlocs

# A bond is drawn when the distance is below the sum of covalent radii + this.
BOND_TOLERANCE_A = 0.45
# MCS must cover at least this fraction of max(crystal, target) heavy atoms.
MIN_MCS_FRACTION = 0.75
_MAX_ALTERNATIVES = 24
# Atoms of other residues within this distance of a new atom take part in its relaxation.
_REACH_A = 10.0
# kcal/mol/A^2 for each contact that is too short. This turns torsions, but does not hide a clash that has
# no way out behind a wrong bond length or angle.
_PUSH = 5.0


@dataclass
class ResidueMapping:
    """Crystal heavy atoms (``atoms``) mapped onto target heavy-atom indices."""

    atoms: list[Atom]
    target: object  # rdkit Mol, heavy atoms only, sanitized
    pairs: dict[int, int]  # crystal index -> target index
    source: str  # "mcs" or "csv"
    n_alternatives: int = 1
    ties: tuple[dict[int, int], ...] = ()  # other pairs that fit the bond lengths as well


# ---------------------------------------------------------------------------
# molecules


def _rdkit():
    from rdkit import Chem, rdBase
    from rdkit.Chem import AllChem, rdCIPLabeler, rdFMCS, rdMolAlign

    return Chem, rdBase, AllChem, rdCIPLabeler, rdFMCS, rdMolAlign


def target_from_smiles(smiles: str):
    """Heavy-atom RDKit molecule of the target state (stereo kept)."""
    Chem = _rdkit()[0]
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"cannot parse SMILES: {smiles}")
    return Chem.RemoveHs(mol)


def crystal_mol(atoms: list[Atom]):
    """RDKit molecule of heavy ``atoms`` with proximity single bonds and coordinates."""
    Chem = _rdkit()[0]
    from rdkit.Geometry import Point3D

    pt = Chem.GetPeriodicTable()
    rw = Chem.RWMol()
    for a in atoms:
        at = Chem.Atom(pt.GetAtomicNumber(a.element.strip().capitalize()))
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    xyz = np.array([a.coord for a in atoms])
    rcov = [pt.GetRcovalent(rw.GetAtomWithIdx(i).GetAtomicNum()) for i in range(len(atoms))]
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            d = float(np.linalg.norm(xyz[i] - xyz[j]))
            if 0.4 < d < rcov[i] + rcov[j] + BOND_TOLERANCE_A:
                rw.AddBond(i, j, Chem.BondType.SINGLE)
    mol = rw.GetMol()
    conf = Chem.Conformer(len(atoms))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol.AddConformer(conf, assignId=True)
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)
    return mol


def _graph_classes(mol) -> list[int]:
    """Symmetry classes by element and connectivity only (no bond orders/charges)."""
    Chem = _rdkit()[0]
    rw = Chem.RWMol()
    for a in mol.GetAtoms():
        at = Chem.Atom(a.GetAtomicNum())
        at.SetNoImplicit(True)
        rw.AddAtom(at)
    for b in mol.GetBonds():
        rw.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    skel = rw.GetMol()
    skel.UpdatePropertyCache(strict=False)
    return list(Chem.CanonicalRankAtoms(skel, breakTies=False))


# ---------------------------------------------------------------------------
# atom mapping


def read_mapping_csv(path: Path | str) -> list[tuple[str, int]]:
    """Read ``crystal_atom,target_index`` rows (target_index: 0-based heavy-atom
    index in SMILES order)."""
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                rows.append((row["crystal_atom"].strip(), int(row["target_index"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{path}: need columns crystal_atom,target_index (bad row {row})"
                ) from exc
    if not rows:
        raise ValueError(f"{path}: no mapping rows")
    return rows


def _pairs_from_csv(atoms, target, rows, any_element: bool) -> dict[int, int]:
    idx = {a.name: i for i, a in enumerate(atoms)}
    pairs: dict[int, int] = {}
    for name, t in rows:
        if name not in idx:
            raise ValueError(f"mapping CSV: crystal atom {name} not in residue")
        if not 0 <= t < target.GetNumAtoms():
            raise ValueError(f"mapping CSV: target index {t} out of range")
        if idx[name] in pairs or t in pairs.values():
            raise ValueError(f"mapping CSV: {name} or target {t} mapped twice")
        el_c = atoms[idx[name]].element.strip().capitalize()
        el_t = target.GetAtomWithIdx(t).GetSymbol()
        if not any_element and el_c != el_t:
            raise ValueError(f"mapping CSV: {name} is {el_c} but target {t} is {el_t}")
        pairs[idx[name]] = t
    return pairs


def _pairs_from_mcs(cmol, target, any_element: bool, min_fraction: float,
                    timeout: int) -> tuple[list[dict[int, int]], int]:
    Chem, _, _, _, rdFMCS, _ = _rdkit()
    params = rdFMCS.MCSParameters()
    params.AtomTyper = (rdFMCS.AtomCompare.CompareAny if any_element
                        else rdFMCS.AtomCompare.CompareElements)
    params.BondTyper = rdFMCS.BondCompare.CompareAny
    params.BondCompareParameters.RingMatchesRingOnly = True
    params.BondCompareParameters.CompleteRingsOnly = True
    params.Timeout = timeout
    res = rdFMCS.FindMCS([cmol, target], params)
    n_big = max(cmol.GetNumAtoms(), target.GetNumAtoms())
    if res.numAtoms < min_fraction * n_big:
        raise ValueError(
            f"MCS covers {res.numAtoms} of {cmol.GetNumAtoms()} crystal and "
            f"{target.GetNumAtoms()} target heavy atoms (< {min_fraction:.0%} of "
            f"{n_big}); check the residue and SMILES or give a mapping CSV"
        )
    query = Chem.MolFromSmarts(res.smartsString)
    cm = cmol.GetSubstructMatches(query, uniquify=False, maxMatches=1000)
    tm = target.GetSubstructMatches(query, uniquify=False, maxMatches=1000)
    if not cm or not tm:  # pragma: no cover - MCS query always matches both
        raise ValueError("MCS query does not match the crystal residue or target")
    cc, tc = _graph_classes(cmol), _graph_classes(target)
    by_detail: dict[tuple, dict[int, int]] = {}
    class_sigs = set()
    for c in cm:
        for t in tm[:50]:
            pairs = dict(zip(c, t))
            detail = tuple(sorted((ci, tc[ti]) for ci, ti in pairs.items()))
            by_detail.setdefault(detail, pairs)
            class_sigs.add(tuple(sorted((cc[ci], tc[ti]) for ci, ti in pairs.items())))
    if len(class_sigs) > 1:
        raise ValueError(
            f"ambiguous MCS: {len(class_sigs)} chemically different atom mappings; "
            "give a mapping CSV"
        )
    alts = list(by_detail.values())
    return alts[:_MAX_ALTERNATIVES], len(alts)


def map_residue(atoms: list[Atom], smiles: str, mapping_csv: Path | str | None = None,
                any_element: bool = False, min_fraction: float = MIN_MCS_FRACTION,
                timeout: int = 30) -> list[ResidueMapping]:
    """Map heavy ``atoms`` of one residue onto the SMILES heavy atoms.

    Returns one mapping per alternative that differs only by the topological
    symmetry of the crystal residue (e.g. which terminal phosphate O of ADP
    becomes the bridging O of ATP). Raises ValueError when the MCS is too
    small or chemically ambiguous.
    """
    heavy = [a for a in atoms if a.is_heavy]
    names = [a.name for a in heavy]
    if len(set(names)) != len(names):
        raise ValueError("duplicate atom names in residue (alternate locations?)")
    target = target_from_smiles(smiles)
    if mapping_csv is not None:
        pairs = _pairs_from_csv(heavy, target, read_mapping_csv(mapping_csv), any_element)
        return [ResidueMapping(heavy, target, pairs, "csv")]
    cmol = crystal_mol(heavy)
    alts, n = _pairs_from_mcs(cmol, target, any_element, min_fraction, timeout)
    hydrogens = [a for a in atoms if not a.is_heavy]
    return [_told_apart(ResidueMapping(heavy, target, p, "mcs", n), hydrogens) for p in alts]


def _told_apart(m: ResidueMapping, hydrogens: list[Atom]) -> ResidueMapping:
    """The mapping with atoms of equal connectivity, such as CHO and CH2OH, told apart.

    `assign_atoms` uses the hydrogens, if the residue is complete, and the bond lengths. Atoms
    next to a part that only the target has keep their partner.
    """
    Chem = _rdkit()[0]
    rows, places = sorted(m.pairs), {t: c for c, t in m.pairs.items()}
    if any(m.atoms[c].element.strip().capitalize() != m.target.GetAtomWithIdx(t).GetSymbol()
           for c, t in m.pairs.items()):
        return m        # --any-element
    kept = sorted(places)
    grows = {t for t in kept if any(n.GetIdx() not in places for n in m.target.GetAtomWithIdx(t).GetNeighbors())}
    part = Chem.RWMol(m.target)
    if len(kept) < part.GetNumAtoms():
        Chem.Kekulize(part, clearAromaticFlags=True)
        for t in grows:
            part.GetAtomWithIdx(t).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        for t in sorted(set(range(part.GetNumAtoms())) - set(kept), reverse=True):
            part.RemoveAtom(t)
        part.UpdatePropertyCache(strict=False)
    if grows or len(rows) < len(m.atoms):
        hydrogens = []      # another state has other hydrogens
    known = {kept.index(t): rows.index(places[t]) for t in grows}
    found = None
    for extra in (hydrogens, []):       # without hydrogens that lie at no atom
        atoms = [m.atoms[c] for c in rows] + extra
        elements = [a.element.strip() if a.is_heavy else "H" for a in atoms]
        try:
            # 1.4: at least the bonds of crystal_mol
            found = found or assign_atoms(elements, np.array([a.coord for a in atoms]), part.GetMol(), 1.4, known)
        except BondAssignError:
            continue
    if found is None:       # a bond of the target is open in the crystal
        return m
    match, *ties = [{rows[k]: t for t, k in zip(kept, match)} for match in (found.match, *found.ties)]
    if grows:       # the configuration of a P next to the new part shows only in the whole target
        places = {t: c for c, t in match.items()}
        for t, other in end_atoms_to_exchange(m.target, _positions(m, places)):
            centre = m.target.GetAtomWithIdx(t).GetNeighbors()[0]
            if all(n.GetIdx() in places for n in centre.GetNeighbors()):
                match[places[t]], match[places[other]] = other, t
    return ResidueMapping(m.atoms, m.target, match, m.source, m.n_alternatives, tuple(ties))


def _stop_on_open_stereo(m: ResidueMapping, stereo: dict, residue: str) -> None:
    """Stop if another mapping, as good as ``m``, gives another answer for the stereochemistry."""
    for pairs in m.ties:
        other = check_stereo_mapping(ResidueMapping(m.atoms, m.target, pairs, m.source))
        if other["ok"] != stereo["ok"]:
            moved = sorted(m.atoms[c].name for c, t in pairs.items() if m.pairs[c] != t)
            raise ValueError(
                f"{residue}: the stereochemistry depends on which of {', '.join(moved)} are which atoms of the SMILES, "
                "and neither hydrogens nor bond lengths tell. Give the mapping with --map, or a structure with hydrogens")


# ---------------------------------------------------------------------------
# stereo check


def _positions(m: ResidueMapping, places: dict[int, int]) -> np.ndarray:
    """Coordinates of the target atoms; unmapped ones at distinct far points (their centres are not assessed)."""
    return np.array([m.atoms[places[t]].coord if t in places else 1000.0 + np.array([7.0, 3.0, -5.0]) * t
                     for t in range(m.target.GetNumAtoms())])


def check_stereo_mapping(m: ResidueMapping) -> dict:
    """Compare the target and 3D stereo of atom centres and double bonds."""
    Chem, rdBase, _, rdCIPLabeler, _, _ = _rdkit()
    from rdkit.Geometry import Point3D

    ref = Chem.Mol(m.target)
    with rdBase.BlockLogs():
        rdCIPLabeler.AssignCIPLabels(ref)
    centres = {a.GetIdx() for a in ref.GetAtoms()
               if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}
    centres.update(info.centeredOn for info in Chem.FindPotentialStereo(ref)
                   if info.type == Chem.StereoType.Atom_Tetrahedral)
    inv = {t: c for c, t in m.pairs.items()}
    mol = Chem.Mol(m.target)
    Chem.RemoveStereochemistry(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for t, p in enumerate(_positions(m, inv)):
        conf.SetAtomPosition(t, Point3D(*map(float, p)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    with rdBase.BlockLogs():
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        rdCIPLabeler.AssignCIPLabels(mol)
    def verdict(expected, observed):
        if expected is None:
            return {"status": "not specified", "ok": True}
        ok = expected == observed
        return {"status": "matches" if ok else "differs", "ok": ok}

    out = []
    for t in sorted(centres):
        expected = ref.GetAtomWithIdx(t).GetPropsAsDict().get("_CIPCode")
        nbrs = [n.GetIdx() for n in ref.GetAtomWithIdx(t).GetNeighbors()]
        if t in inv and all(n in inv for n in nbrs):
            observed = mol.GetAtomWithIdx(t).GetPropsAsDict().get("_CIPCode")
        else:
            observed = None
        out.append({
            "target_index": t,
            "atom": m.atoms[inv[t]].name if t in inv else None,
            "element": ref.GetAtomWithIdx(t).GetSymbol(),
            "expected": expected,
            "observed": observed,
            **verdict(expected, observed),
        })
    bonds = []
    for bond in ref.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        required = {i, j} | {n.GetIdx() for k in (i, j) for n in ref.GetAtomWithIdx(k).GetNeighbors()}
        expected = bond.GetPropsAsDict().get("_CIPCode")
        observed = (mol.GetBondWithIdx(bond.GetIdx()).GetPropsAsDict().get("_CIPCode")
                    if required <= inv.keys() else None)
        bonds.append({"target_indices": [i, j],
                      "atoms": [m.atoms[inv[k]].name if k in inv else None for k in (i, j)],
                      "expected": expected, "observed": observed, **verdict(expected, observed)})
    return {"centres": out, "bonds": bonds, "ok": all(c["ok"] for c in out + bonds)}


def check_stereo(pdb_path: Path | str, smiles: str, resname: str, chain: str | None = None,
                 resseq: int | str | None = None, mapping_csv: Path | str | None = None,
                 any_element: bool = False) -> list[dict]:
    """Check every matching residue in ``pdb_path`` against ``smiles``."""
    text = read_as_pdb_text(pdb_path)
    require_single_model(text, Path(pdb_path).name)
    text = _resolve_altlocs(text)[0]
    atoms = parse_pdb(pdb_path, text=text).atoms
    results = []
    for ch, rs, ic in _residue_keys(atoms, resname, chain, resseq):
        res = [a for a in atoms if a.resname == resname and (a.chain, a.resseq, a.icode) == (ch, rs, ic)]
        mappings = map_residue(res, smiles, mapping_csv, any_element)
        rep = check_stereo_mapping(mappings[0])
        _stop_on_open_stereo(mappings[0], rep, f"{resname} {ch}:{rs}{ic}")
        results.append({"residue": f"{resname} {ch}:{rs}{ic}", **rep})
    return results


def _residue_keys(atoms: list[Atom], resname: str, chain: str | None,
                  resseq: int | str | None) -> list[tuple[str, int, str]]:
    keys = {(a.chain, a.resseq, a.icode) for a in atoms if a.resname == resname
            and (chain is None or chain == a.chain)}
    if resseq is not None:
        value = str(resseq)
        exact = ":" in value
        try:
            ch, number, icode = parse_residue_id(value if exact else f"{chain or ''}:{value}")
        except ValueError as exc:
            raise ValueError(f"--resseq: {exc}") from exc
        if exact and chain is not None and chain != ch:
            raise ValueError("--chain conflicts with --resseq. Give one CHAIN:RESSEQ.")
        keys = {key for key in keys if key[1] == number and (not exact or key[0] == ch)
                and (not (exact or icode) or key[2] == icode)}
        if len(keys) > 1:
            choices = ", ".join(f"{c}:{n}{i}" for c, n, i in sorted(keys))
            raise ValueError(f"--resseq matches several residues ({choices}). Use CHAIN:RESSEQ.")
    if not keys:
        raise ValueError(f"{resname} residue not found with --resseq and --chain. Use a CHAIN:RESSEQ in the structure.")
    return sorted(keys)


def _closest(xyz: np.ndarray, atoms: list[Atom]) -> dict | None:
    if not atoms:
        return None
    d = np.linalg.norm(np.array([a.coord for a in atoms]) - xyz, axis=1)
    i = int(np.argmin(d))
    a = atoms[i]
    return {"distance_A": round(float(d[i]), 3),
            "atom": f"{a.resname} {a.chain} {a.resseq}{a.icode} {a.name}"}


@cache
def _contact_distance(first: str, second: str) -> float:
    """Distance (A) from which two atoms of different residues have room, metal coordination included."""
    import gemmi

    if is_metal_donor_pair(first, second):
        return covalent_radius(first) + covalent_radius(second)
    return DEFAULT_ASSEMBLY_CONTACT_FACTOR * (gemmi.Element(first).vdw_r + gemmi.Element(second).vdw_r)


def _room(new: dict[int, np.ndarray], target, others: list[Atom]) -> float:
    """1 if no new atom is closer to ``others`` than the contact distance, else the smallest fraction of it."""
    if not new or not others:
        return 1.0
    xyz = np.array([a.coord for a in others])
    elements = [a.element.strip().upper() for a in others]
    return min(1.0, *(float((np.linalg.norm(xyz - p, axis=1) / [
        _contact_distance(target.GetAtomWithIdx(t).GetSymbol().upper(), e) for e in elements]).min())
        for t, p in new.items()))


def _clashes(new: dict[int, np.ndarray], target, names: dict[int, str], others: list[Atom]) -> list[dict]:
    """New atoms within bonding distance of an atom that they are not bonded to."""
    out = []
    for t, p in new.items():
        element = target.GetAtomWithIdx(t).GetSymbol().upper()
        for a in others:
            other = a.element.strip().upper()
            limit = (METAL_CLASH_A if is_metal_donor_pair(element, other)
                     else max(2.0, covalent_radius(element) + covalent_radius(other) + BOND_TOLERANCE_A))
            d = float(np.linalg.norm(a.coord - p))
            if d < limit:
                out.append({"atom": names[t], "with": f"{a.resname} {a.chain} {a.resseq}{a.icode} {a.name}",
                            "distance_A": round(d, 3)})
    return out


def _place_new_atoms(m: ResidueMapping, n_confs: int, seed: int, others: list[Atom]) -> list[tuple]:
    """(rmsd, {target_index: xyz}, warnings) of each conformer of the unmatched target atoms.

    They are kept off ``others``, the atoms of the other residues.
    """
    Chem, rdBase, AllChem, _, _, rdMolAlign = _rdkit()
    from rdkit.Geometry import Point3D

    if len(m.pairs) == m.target.GetNumAtoms():
        return [(0.0, {}, [])]  # every heavy atom keeps its crystal position
    molh = Chem.AddHs(m.target)
    cmap = {t: Point3D(*map(float, m.atoms[c].coord)) for c, t in m.pairs.items()}
    # Embed with fixed coordinates before relaxing the new atoms.
    ps = AllChem.EmbedParameters()
    ps.randomSeed = seed
    ps.useRandomCoords = True
    ps.enforceChirality = True
    ps.SetCoordMap(cmap)
    with rdBase.BlockLogs():
        cids = list(AllChem.EmbedMultipleConfs(molh, n_confs, ps))
    if not cids:
        raise ValueError("embedding of the target with the crystal coordinate map failed")
    ref = Chem.Mol(molh, confId=cids[0])
    refconf = ref.GetConformer()
    for t, p in cmap.items():
        refconf.SetAtomPosition(t, p)
    amap = [(t, t) for t in cmap]
    return [(float(rdMolAlign.AlignMol(molh, ref, prbCid=cid, atomMap=amap)),
             *_relax_new_atoms(Chem.Mol(molh, confId=cid), cmap, m.target.GetNumAtoms(), others)) for cid in cids]


def _relax_new_atoms(mol, cmap: dict, n_heavy: int, others: list[Atom]) -> tuple[dict[int, np.ndarray], list[str]]:
    """Put the matched atoms at their crystal positions and relax the new ones between ``others``."""
    _, rdBase, AllChem, _, _, _ = _rdkit()
    conf = mol.GetConformer()
    for t, p in cmap.items():
        conf.SetAtomPosition(t, p)
    warn = []
    with rdBase.BlockLogs():
        if AllChem.MMFFHasAllMoleculeParams(mol):
            props = AllChem.MMFFGetMoleculeProperties(mol)
            # the full charges of a phosphate, without solvent, would decide the torsions
            props.SetMMFFEleTerm(False)
            ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        elif AllChem.UFFHasAllMoleculeParams(mol):
            ff = AllChem.UFFGetMoleculeForceField(mol)
        else:
            ff = None
    new = [t for t in range(n_heavy) if t not in cmap]
    if ff is None:
        warn.append("no MMFF/UFF parameters; added atoms not relaxed")
    else:
        for t in cmap:
            ff.AddFixedPoint(t)
        start = conf.GetPositions()[new]
        for a in others:
            if np.linalg.norm(start - a.coord, axis=1).min() > _REACH_A:
                continue
            point = ff.AddExtraPoint(*map(float, a.coord), fixed=True) - 1
            for t in new:
                contact = _contact_distance(mol.GetAtomWithIdx(t).GetSymbol().upper(), a.element.strip().upper())
                ff.AddDistanceConstraint(point, t, contact, 1000.0, _PUSH)
        ff.Initialize()
        try:
            ff.Minimize(maxIts=2000)
        except RuntimeError as exc:  # RDKit line-search failure
            warn.append(f"added atoms not relaxed: {str(exc).strip().splitlines()[0]}")
    return {t: np.array(conf.GetAtomPosition(t)) for t in new}, warn


def _new_names(target, new_idx: list[int], used: set[str], given: list[str] | None):
    if given is not None:
        if len(given) != len(new_idx):
            raise ValueError(f"{len(given)} new atom names for {len(new_idx)} added atoms")
        if set(given) & used or len(set(given)) != len(given):
            raise ValueError(f"new atom names {given} clash with existing names")
        return dict(zip(new_idx, given))
    out = {}
    for t in new_idx:
        el = target.GetAtomWithIdx(t).GetSymbol().upper()
        k = 1
        while f"{el}{k}" in used:
            k += 1
        out[t] = f"{el}{k}"
        used.add(out[t])
    return out


def _fmt_name(name: str, element: str) -> str:
    if len(name) >= 4 or len(element) == 2:
        return f"{name:<4s}"
    return f" {name:<3s}"


def build_cofactor_state(pdb_path: Path | str, chain: str | None, resseq: int | str, resname: str,
                         smiles: str, out_pdb: Path | str, out_resname: str,
                         mapping_csv: Path | str | None = None,
                         new_atom_names: list[str] | None = None,
                         any_element: bool = False,
                         min_fraction: float = MIN_MCS_FRACTION,
                         n_confs: int = 10, seed: int = 42) -> dict:
    """Write ``out_pdb`` with residue ``resname chain resseq`` turned into the
    state ``smiles`` and renamed ``out_resname``; return a JSON-able report.

    Matched atoms keep their lines (coordinates, names, serials); crystal
    heavy atoms not in the mapping and all residue hydrogens are removed; new
    atoms are appended after the residue with serials above the file maximum.
    """
    pdb_path = Path(pdb_path)
    text = read_as_pdb_text(pdb_path)
    require_single_model(text, Path(pdb_path).name)
    text = _resolve_altlocs(text)[0]
    atoms = parse_pdb(pdb_path, text=text).atoms
    ((chain, resseq, icode),) = _residue_keys(atoms, resname, chain, resseq)
    res = [a for a in atoms if a.resname == resname and (a.chain, a.resseq, a.icode) == (chain, resseq, icode)]
    if not 1 <= len(out_resname) <= 3:
        raise ValueError("--out-resname needs one to three characters.")
    mappings = map_residue(res, smiles, mapping_csv, any_element, min_fraction)
    pre = check_stereo_mapping(mappings[0])
    bad = [str(c.get("atom", c.get("atoms"))) for c in pre["centres"] + pre["bonds"]
           if c["observed"] is not None and not c["ok"]]
    if bad:
        raise ValueError(f"crystal {resname} {chain} {resseq} disagrees with the SMILES "
                         f"stereo at {', '.join(bad)}")
    _stop_on_open_stereo(mappings[0], pre, f"{resname} {chain}:{resseq}{icode}")

    # waters come second: they fill the place of a group that the crystal molecule does not have
    others = [a for a in atoms if a.is_heavy and (a.chain, a.resseq, a.icode) != (chain, resseq, icode)]
    dry = [a for a in others if a.resname not in WATER_RESNAMES]
    best = None
    for m in mappings:
        for rmsd, new, warn in _place_new_atoms(m, n_confs, seed, dry):
            rank = (-round(_room(new, m.target, dry), 2), -round(_room(new, m.target, others), 2), round(rmsd, 6))
            if best is None or rank < best[0]:
                best = (rank, m, rmsd, new, warn)
    _, m, rmsd, new, warnings = best
    warnings = list(warnings)
    if m.n_alternatives > 1:
        warnings.append(
            f"{m.n_alternatives} mappings differ only by crystal-residue symmetry; "
            "kept the one with the most room for the new atoms, then the lowest RMSD (give a mapping CSV to choose)"
        )
    heavy = m.atoms
    target = m.target
    kept = {heavy[c].serial for c in m.pairs}
    removed = [a for a in res if a.serial not in kept]
    kept_names = {heavy[c].name for c in m.pairs}
    new_idx = sorted(new)
    names = _new_names(target, new_idx, kept_names, new_atom_names)
    inv = {t: c for c, t in m.pairs.items()}

    # Check stereo after placing missing heavy atoms.
    new_atoms = [Atom(0, names[t], out_resname, chain, resseq,
                      target.GetAtomWithIdx(t).GetSymbol(), *map(float, new[t]))
                 for t in new_idx]
    out_atoms = [heavy[c] for c in sorted(m.pairs)] + new_atoms
    out_pairs = {i: m.pairs[c] for i, c in enumerate(sorted(m.pairs))}
    out_pairs.update({len(m.pairs) + k: t for k, t in enumerate(new_idx)})
    stereo = check_stereo_mapping(ResidueMapping(out_atoms, target, out_pairs, m.source))

    Chem = _rdkit()[0]
    lines = text.splitlines()
    serial_to_target = {heavy[c].serial: t for c, t in m.pairs.items()}
    residue_serials = {a.serial for a in res}
    max_serial = max(int(line[6:11]) for line in lines
                     if line.startswith(("ATOM  ", "HETATM", "TER   ")) and line[6:11].strip())
    ref = next(line for line in lines if line.startswith(("ATOM  ", "HETATM"))
               and int(line[6:11]) in kept)
    residue_field = ref[17:27]
    new_field = f"{out_resname:>3s}" + residue_field[3:]
    out = []
    last_idx = None
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM", "ANISOU")):
            serial = int(line[6:11])
            if serial in residue_serials:
                if serial not in kept:
                    continue
                atom = target.GetAtomWithIdx(serial_to_target[serial])
                line = _with_charge(line[:17] + new_field + line[27:],
                                    atom.GetSymbol().upper(), atom.GetFormalCharge())
                last_idx = len(out)
        elif line.startswith("LINK"):
            for atom_start, residue_start in ((12, 17), (42, 47)):
                if line[residue_start:residue_start + 10] == residue_field:
                    if line[atom_start:atom_start + 4].strip() not in kept_names:
                        raise ValueError("--smiles or --map removes an atom named by LINK. Keep the linked atom.")
                    line = (line[:atom_start + 4] + " " + line[atom_start + 5:residue_start]
                            + new_field + line[residue_start + 10:])
        elif line.startswith("CONECT"):
            source, *partners = _conect_serials(line)
            cross = [other for other in partners if (source in residue_serials) != (other in residue_serials)]
            if cross and (source in residue_serials - kept or any(a in residue_serials - kept for a in cross)):
                raise ValueError("--smiles or --map removes an atom bonded to another residue. Keep that atom.")
            if source in residue_serials:
                partners = cross
            if not partners:
                continue
            line = "CONECT" + "".join(f"{a:5d}" for a in (source, *partners))
        out.append(line)
    assert last_idx is not None

    placed = Chem.Mol(target)
    conf = Chem.Conformer(target.GetNumAtoms())
    for t in range(target.GetNumAtoms()):
        conf.SetAtomPosition(t, tuple(heavy[inv[t]].coord if t in inv else new[t]))
    placed.AddConformer(conf)
    placed = Chem.AddHs(placed, addCoords=True)
    Chem.Kekulize(placed, clearAromaticFlags=True)
    serials = [heavy[inv[t]].serial if t in inv else 0 for t in range(placed.GetNumAtoms())]
    added = []
    added_lines = []
    used = kept_names | set(names.values())
    conf = placed.GetConformer()
    for t, atom in enumerate(placed.GetAtoms()):
        if serials[t]:
            continue
        max_serial += 1
        if max_serial > 99999:
            raise ValueError("--pdb has no room for extra atom serials. Renumber the structure.")
        serials[t] = max_serial
        el = atom.GetSymbol()
        if t in names:
            name = names[t]
        else:
            name = next(f"H{i}" for i in range(1, 1000) if f"H{i}" not in used)
            used.add(name)
        xyz = conf.GetAtomPosition(t)
        line = (f"HETATM{max_serial:5d} {_fmt_name(name, el)} {new_field}   "
                f"{xyz.x:8.3f}{xyz.y:8.3f}{xyz.z:8.3f}  1.00  0.00")
        added_lines.append(_with_charge(line, el.upper(), atom.GetFormalCharge()))
        if t in new:
            bonded = [{"atom": heavy[inv[nb.GetIdx()]].name if nb.GetIdx() in inv else names[nb.GetIdx()],
                       "distance_A": round(xyz.Distance(conf.GetAtomPosition(nb.GetIdx())), 3)}
                      for nb in target.GetAtomWithIdx(t).GetNeighbors()]
            point = np.array([xyz.x, xyz.y, xyz.z])
            added.append({"name": name, "element": el, "target_index": t,
                          "xyz": [round(float(v), 3) for v in point], "bonded_to": bonded,
                          "closest_protein_heavy": _closest(
                              point, [a for a in others if a.resname in STANDARD_AMINO_ACIDS]),
                          "closest_other_heavy": _closest(
                              point, [a for a in others if a.resname not in STANDARD_AMINO_ACIDS])})
    out[last_idx + 1:last_idx + 1] = added_lines
    end = next((i for i, line in enumerate(out) if line.strip() == "END"), len(out))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble())) for b in placed.GetBonds()]
    out[end:end] = conect_lines(bonds, serials)
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out) + "\n")

    if not stereo["ok"]:
        warnings.append("stereo check failed; see 'stereo'")
    clashes = _clashes(new, target, names, others)
    if clashes:
        warnings.append("added atoms overlap other residues; see 'clashes'. Remove or move these residues, or "
                        "choose another mapping with --map")
    return {
        "out_pdb": str(out_pdb),
        "residue": f"{out_resname} {chain}:{resseq}{icode}",
        "from_residue": f"{resname} {chain}:{resseq}{icode}",
        "smiles": smiles,
        "mapping_source": m.source,
        "mapping": [{"crystal_atom": heavy[c].name, "target_index": t}
                    for c, t in sorted(m.pairs.items(), key=lambda x: x[1])],
        "matched_rmsd_A": round(rmsd, 3),
        "added_atoms": added,
        "clashes": clashes,
        "removed_atoms": [a.name for a in removed],
        "stereo": stereo,
        "warnings": warnings,
    }
