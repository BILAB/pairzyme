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
4. The stereo of the written residue is checked against the target SMILES
   with the new CIP labeler (``rdCIPLabeler``); the legacy ``_CIPCode`` from
   ``AssignStereochemistryFrom3D`` can invert, e.g., the SAM sulfonium.

Added atoms are not moved away from the protein; the closest protein heavy
atom to each is reported for review.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, Atom, parse_pdb

# A bond is drawn when the distance is below the sum of covalent radii + this.
BOND_TOLERANCE_A = 0.45
# MCS must cover at least this fraction of max(crystal, target) heavy atoms.
MIN_MCS_FRACTION = 0.75
_MAX_ALTERNATIVES = 24


@dataclass
class ResidueMapping:
    """Crystal heavy atoms (``atoms``) mapped onto target heavy-atom indices."""

    atoms: list[Atom]
    target: object  # rdkit Mol, heavy atoms only, sanitized
    pairs: dict[int, int]  # crystal index -> target index
    source: str  # "mcs" or "csv"
    n_alternatives: int = 1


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
    return [ResidueMapping(heavy, target, p, "mcs", n) for p in alts]


# ---------------------------------------------------------------------------
# stereo check


def check_stereo_mapping(m: ResidueMapping) -> dict:
    """Compare the CIP label of every specified stereocentre of the target with
    the label assigned from the crystal coordinates of the mapped atoms."""
    Chem, rdBase, _, rdCIPLabeler, _, _ = _rdkit()
    from rdkit.Geometry import Point3D

    ref = Chem.Mol(m.target)
    with rdBase.BlockLogs():
        rdCIPLabeler.AssignCIPLabels(ref)
    centres = [a.GetIdx() for a in ref.GetAtoms()
               if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED]
    inv = {t: c for c, t in m.pairs.items()}
    mol = Chem.Mol(m.target)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for t in range(mol.GetNumAtoms()):
        # unmapped atoms: distinct far points (their centres are not assessed)
        p = m.atoms[inv[t]].coord if t in inv else 1000.0 + np.array([7.0, 3.0, -5.0]) * t
        conf.SetAtomPosition(t, Point3D(*map(float, p)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    with rdBase.BlockLogs():
        Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        rdCIPLabeler.AssignCIPLabels(mol)
    out = []
    for t in centres:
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
            "ok": observed is not None and observed == expected,
        })
    return {"centres": out, "ok": all(c["ok"] for c in out)}


def check_stereo(pdb_path: Path | str, smiles: str, resname: str, chain: str | None = None,
                 resseq: int | None = None, mapping_csv: Path | str | None = None,
                 any_element: bool = False) -> list[dict]:
    """Check every matching residue in ``pdb_path`` against ``smiles``."""
    atoms = parse_pdb(pdb_path).atoms
    keys = sorted({(a.chain, a.resseq) for a in atoms if a.resname == resname
                   and (chain is None or a.chain == chain)
                   and (resseq is None or a.resseq == resseq)})
    if not keys:
        raise ValueError(f"no {resname} residue found in {pdb_path}")
    results = []
    for ch, rs in keys:
        res = _residue_atoms(atoms, ch, rs, resname)
        mappings = map_residue(res, smiles, mapping_csv, any_element)
        rep = check_stereo_mapping(mappings[0])
        results.append({"residue": f"{resname} {ch} {rs}", **rep})
    return results


# ---------------------------------------------------------------------------
# builder


def _residue_atoms(atoms: list[Atom], chain: str, resseq: int, resname: str) -> list[Atom]:
    res = [a for a in atoms if a.chain == chain and a.resseq == resseq
           and a.resname == resname]
    if not res:
        raise ValueError(f"residue {resname} {chain} {resseq} not found")
    return res


def _closest_protein_heavy(xyz: np.ndarray, atoms: list[Atom]) -> dict | None:
    prot = [a for a in atoms if a.resname in STANDARD_AMINO_ACIDS and a.is_heavy]
    if not prot:
        return None
    d = np.linalg.norm(np.array([a.coord for a in prot]) - xyz, axis=1)
    i = int(np.argmin(d))
    a = prot[i]
    return {"distance_A": round(float(d[i]), 3),
            "atom": f"{a.resname} {a.chain} {a.resseq} {a.name}"}


def _place_new_atoms(m: ResidueMapping, n_confs: int, seed: int):
    """Return (rmsd, {target_index: xyz}, warnings) for the unmatched target atoms."""
    Chem, rdBase, AllChem, _, _, rdMolAlign = _rdkit()
    from rdkit.Geometry import Point3D

    if len(m.pairs) == m.target.GetNumAtoms():
        return 0.0, {}, []  # every heavy atom keeps its crystal position
    molh = Chem.AddHs(m.target)
    cmap = {t: Point3D(*map(float, m.atoms[c].coord)) for c, t in m.pairs.items()}
    # Plain distance geometry: ETKDG torsion terms fight a large coordinate map
    # (15 s vs 0.02 s for SAH -> SAM); the new atoms are relaxed below.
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
    best = min(cids, key=lambda cid: rdMolAlign.AlignMol(molh, ref, prbCid=cid, atomMap=amap))
    rmsd = rdMolAlign.AlignMol(molh, ref, prbCid=best, atomMap=amap)
    mol = Chem.Mol(molh, confId=best)
    conf = mol.GetConformer()
    for t, p in cmap.items():
        conf.SetAtomPosition(t, p)
    warn = []
    with rdBase.BlockLogs():
        if AllChem.MMFFHasAllMoleculeParams(mol):
            ff = AllChem.MMFFGetMoleculeForceField(mol, AllChem.MMFFGetMoleculeProperties(mol))
        elif AllChem.UFFHasAllMoleculeParams(mol):
            ff = AllChem.UFFGetMoleculeForceField(mol)
        else:
            ff = None
    if ff is None:
        warn.append("no MMFF/UFF parameters; added atoms not relaxed")
    else:
        for t in cmap:
            ff.AddFixedPoint(t)
        try:
            ff.Minimize(maxIts=2000)
        except RuntimeError as exc:  # RDKit line-search failure
            warn.append(f"added atoms not relaxed: {str(exc).strip().splitlines()[0]}")
    new = {t: np.array(conf.GetAtomPosition(t)) for t in range(m.target.GetNumAtoms())
           if t not in cmap}
    return float(rmsd), new, warn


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


def build_cofactor_state(pdb_path: Path | str, chain: str, resseq: int, resname: str,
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
    atoms = parse_pdb(pdb_path).atoms
    res = _residue_atoms(atoms, chain, resseq, resname)
    mappings = map_residue(res, smiles, mapping_csv, any_element, min_fraction)
    pre = check_stereo_mapping(mappings[0])
    bad = [f"{c['atom']} {c['observed']} (SMILES {c['expected']})" for c in pre["centres"]
           if c["observed"] is not None and not c["ok"]]
    if bad:
        raise ValueError(f"crystal {resname} {chain} {resseq} disagrees with the SMILES "
                         f"stereo at {', '.join(bad)}")

    best = None
    for m in mappings:
        rmsd, new, warn = _place_new_atoms(m, n_confs, seed)
        if best is None or rmsd < best[1] - 1e-6:
            best = (m, rmsd, new, warn)
    m, rmsd, new, warnings = best
    warnings = list(warnings)
    if m.n_alternatives > 1:
        warnings.append(
            f"{m.n_alternatives} mappings differ only by crystal-residue symmetry; "
            "kept the lowest-RMSD one, first on ties (give a mapping CSV to choose)"
        )
    heavy = m.atoms
    target = m.target
    kept = {heavy[c].serial for c in m.pairs}
    removed = [a for a in res if a.serial not in kept]
    new_idx = sorted(new)
    names = _new_names(target, new_idx, {heavy[c].name for c in m.pairs}, new_atom_names)
    inv = {t: c for c, t in m.pairs.items()}

    # stereo check on the written residue
    new_atoms = [Atom(0, names[t], out_resname, chain, resseq,
                      target.GetAtomWithIdx(t).GetSymbol(), *map(float, new[t]))
                 for t in new_idx]
    out_atoms = [heavy[c] for c in sorted(m.pairs)] + new_atoms
    out_pairs = {i: m.pairs[c] for i, c in enumerate(sorted(m.pairs))}
    out_pairs.update({len(m.pairs) + k: t for k, t in enumerate(new_idx)})
    stereo = check_stereo_mapping(ResidueMapping(out_atoms, target, out_pairs, m.source))

    lines = pdb_path.read_text().splitlines()
    removed_serials = {a.serial for a in removed}
    max_serial = max((a.serial for a in atoms), default=0)
    out: list[str] = []
    last_idx = None
    for ln in lines:
        if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == resname \
                and ln[21:22].strip() == chain and ln[22:26].strip() == str(resseq):
            if int(ln[6:11]) in removed_serials:
                continue
            ln = ln[:17] + f"{out_resname:>3s}" + ln[20:]
            out.append(ln)
            last_idx = len(out) - 1
            continue
        if ln.startswith("CONECT") and removed_serials:
            ser = [int(ln[i:i + 5]) for i in range(6, len(ln.rstrip()), 5)
                   if ln[i:i + 5].strip()]
            if ser[0] in removed_serials:
                continue
            rest = [s for s in ser[1:] if s not in removed_serials]
            if not rest:
                continue
            ln = "CONECT" + "".join(f"{s:5d}" for s in [ser[0], *rest])
        out.append(ln)
    ref = out[last_idx]
    added = []
    for k, t in enumerate(new_idx):
        el = target.GetAtomWithIdx(t).GetSymbol()
        xyz = new[t]
        out.insert(last_idx + 1 + k,
                   f"HETATM{max_serial + 1 + k:5d} {_fmt_name(names[t], el)}"
                   f"{ref[16:27]}   {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                   f"  1.00  0.00          {el.upper():>2s}")
        bonded = []
        for nb in target.GetAtomWithIdx(t).GetNeighbors():
            j = nb.GetIdx()
            if j in inv:
                p, nm = heavy[inv[j]].coord, heavy[inv[j]].name
            else:
                p, nm = new[j], names[j]
            bonded.append({"atom": nm, "distance_A": round(float(np.linalg.norm(xyz - p)), 3)})
        added.append({
            "name": names[t], "element": el, "target_index": t,
            "xyz": [round(float(v), 3) for v in xyz], "bonded_to": bonded,
            "closest_protein_heavy": _closest_protein_heavy(xyz, atoms),
        })
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out) + "\n")

    if not stereo["ok"]:
        warnings.append("stereo check failed; see 'stereo'")
    return {
        "out_pdb": str(out_pdb),
        "residue": f"{out_resname} {chain} {resseq}",
        "from_residue": f"{resname} {chain} {resseq}",
        "smiles": smiles,
        "mapping_source": m.source,
        "mapping": [{"crystal_atom": heavy[c].name, "target_index": t}
                    for c, t in sorted(m.pairs.items(), key=lambda x: x[1])],
        "matched_rmsd_A": round(rmsd, 3),
        "added_atoms": added,
        "removed_atoms": [a.name for a in removed],
        "stereo": stereo,
        "warnings": warnings,
    }
