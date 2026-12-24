"""Structure validation for docked / built complexes.

Checks (per pose / per ligand chain):
    1. bond_length    — every bond within 0.75-1.15 times the sum of the
                        covalent radii of its two elements
    2. valence        — exact heavy-atom graph, charges, hydrogen counts
                        and 3D stereochemistry match the input SMILES
    3. ring_closure   — every SMILES ring is closed in the complex PDB
    4. atom_mapping   — table of (smiles_atom_idx, smiles_atom, complex_pdb_idx,
                        complex_chain, complex_resname, complex_atom_name,
                        xyz) for each ligand heavy atom (= SubstructMatch
                        between mapped SMILES and complex Mol)
    5. nac_distance   — informational closest 3 ligand-to-cofactor distances
    6. clash          — count of receptor-ligand heavy-heavy pairs < 2.0 Å
                        (metal to O / N / S: < 1.7 Å)

A single pose yields ``StructureValidationResult`` with per-check ``ok``
flags + ``details``. ``ok = True`` iff every check passes.
Coordinates must be finite, receptor atoms must be present, and ligand
sanitization must succeed. Explicit CONECT bond orders are required;
missing bonds are never inferred or assigned from the desired reference.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Optional

from .. import __version__
from .qmmm_oracle import PEPTIDE_BOND_A, parse_residue_id, residue_id
from .structure_io import atom_serial, decode_pdb_number, read_as_pdb_text, with_decimal_serials


# Metal elements exposed for assembly.
METALS = {"LI", "NA", "K", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "MO", "W", "V"}
METAL_CLASH_A = 1.7
DONOR_ELEMENTS = {"O", "N", "S"}


@cache
def is_metal_donor_pair(first: str, second: str) -> bool:
    import gemmi

    return ((first in DONOR_ELEMENTS and gemmi.Element(second).is_metal)
            or (second in DONOR_ELEMENTS and gemmi.Element(first).is_metal))


@cache
def covalent_radius(element: str) -> float:
    """Single-bond covalent radius (A, Cordero 2008) of an element symbol in any case."""
    from rdkit import Chem

    return Chem.GetPeriodicTable().GetRcovalent(element.capitalize())


def bond_length_range(first: str, second: str) -> tuple[float, float]:
    """Shortest and longest length (A) accepted for a bond between two elements.

    0.75 leaves room for triple bonds (N2 is at 0.77 of the sum of the radii); bonds of
    cofactors in crystal structures reach 1.10.
    """
    total = covalent_radius(first) + covalent_radius(second)
    return round(0.75 * total, 3), round(1.15 * total, 3)


@dataclass
class CheckResult:
    name: str
    ok: bool
    details: dict


@dataclass
class StructureValidationResult:
    pose_pdb: str
    ligand_chain: str
    smiles: str
    n_smiles_heavy: int
    n_complex_atoms: int
    checks: list[CheckResult] = field(default_factory=list)
    atom_mapping: list[dict] = field(default_factory=list)
    overall_ok: bool = False
    provenance: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "pose_pdb": self.pose_pdb,
            "ligand_chain": self.ligand_chain,
            "smiles": self.smiles,
            "n_smiles_heavy": self.n_smiles_heavy,
            "n_complex_atoms": self.n_complex_atoms,
            "overall_ok": self.overall_ok,
            "checks": [
                {"name": c.name, "ok": c.ok, "details": c.details}
                for c in self.checks
            ],
            "atom_mapping": self.atom_mapping,
            "provenance": self.provenance,
        }


def _load_mol_from_pdb(pdb: Path, *, proximityBonding: bool = True):
    from rdkit import Chem

    from ..receptor.curator import _resolve_altlocs

    text = _resolve_altlocs(read_as_pdb_text(pdb))[0]
    lines = text.splitlines()
    # RDKit reads decimal numbers only; the atoms get those of the file afterwards
    numbers = [(atom_serial(ln), decode_pdb_number(ln[22:26])) for ln in lines if ln.startswith(("ATOM  ", "HETATM"))]
    hybrid = False
    for i, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")) and (line[6:7].isalpha() or line[22:23].isalpha()):
            hybrid = True
            if line[22:23].isalpha():
                lines[i] = line[:22] + "   0" + line[26:]
    mol = Chem.MolFromPDBBlock("\n".join(with_decimal_serials(lines)) + "\n", removeHs=False, sanitize=False,
                              proximityBonding=proximityBonding)
    if mol is None or (hybrid and mol.GetNumAtoms() != len(numbers)):
        raise ValueError(f"could not parse {pdb.name}")
    if hybrid:
        for atom, (serial, number) in zip(mol.GetAtoms(), numbers):
            atom.GetPDBResidueInfo().SetSerialNumber(serial)
            atom.GetPDBResidueInfo().SetResidueNumber(number)
    return mol


def _is_ligand(info, chain: str, resseq: Optional[int | str]) -> bool:
    """``resseq`` may carry an insertion code (``"52A"``)."""
    return info.GetChainId().strip() == chain.strip() and (
        resseq is None or f"{info.GetResidueNumber()}{info.GetInsertionCode().strip()}" == str(resseq))


def _filter_by_chain(mol, chain: str, resseq: Optional[int | str] = None):
    """Return a sub-Mol containing only atoms on ``chain`` (and residue ``resseq``)."""
    from rdkit import Chem

    keep_idxs = []
    for atom in mol.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if info is None:
            continue
        if _is_ligand(info, chain, resseq):
            keep_idxs.append(atom.GetIdx())
    if not keep_idxs:
        return None
    rw = Chem.RWMol()
    old_to_new = {}
    for new_idx, old in enumerate(keep_idxs):
        atom = mol.GetAtomWithIdx(old)
        new_a = Chem.Atom(atom)
        if atom.GetPDBResidueInfo() is not None:
            new_a.SetPDBResidueInfo(atom.GetPDBResidueInfo())
        rw.AddAtom(new_a)
        old_to_new[old] = new_idx
    # Preserve bonds between kept atoms
    keep_set = set(keep_idxs)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in keep_set and j in keep_set:
            rw.AddBond(old_to_new[i], old_to_new[j], bond.GetBondType())
    # Copy conformer
    conf_src = mol.GetConformer()
    conf_dst = Chem.Conformer(len(keep_idxs))
    for old, new_idx in old_to_new.items():
        conf_dst.SetAtomPosition(new_idx, conf_src.GetAtomPosition(old))
    rw.AddConformer(conf_dst)
    return rw.GetMol()


def _match_reference(mol_pose, smiles: str):
    """Exact heavy-atom graph and 3D stereo match; never repair the pose."""
    from rdkit import Chem

    ref = Chem.MolFromSmiles(smiles)
    if ref is None:
        return None, None
    if mol_pose.GetNumHeavyAtoms() != ref.GetNumHeavyAtoms():
        return ref, None
    if any(a.GetAtomicNum() == 1 and a.GetDegree() != 1 for a in mol_pose.GetAtoms()):
        return ref, None        # a hydrogen without a bond is not part of the molecule
    heavy_bonds = sum(
        b.GetBeginAtom().GetAtomicNum() != 1 and b.GetEndAtom().GetAtomicNum() != 1
        for b in mol_pose.GetBonds()
    )
    if heavy_bonds != ref.GetNumBonds():
        return ref, None
    # the N and NH of an imidazole match either way without their hydrogens, so these are compared in every match
    hydrogens = [[a.GetTotalNumHs(includeNeighbors=True) for a in m.GetAtoms()] for m in (ref, mol_pose)]
    params = Chem.SubstructMatchParameters()
    params.useChirality = True
    params.maxMatches = 1
    params.setExtraFinalCheck(lambda _, match: all(hydrogens[0][i] == hydrogens[1][j] for i, j in enumerate(match)))
    matches = mol_pose.GetSubstructMatches(ref, params)
    return ref, (matches[0] if matches else None)


def _check_bond_length(mol) -> CheckResult:
    """Every bond within the range of its two elements."""
    conf = mol.GetConformer()
    defects = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        a_i = mol.GetAtomWithIdx(i)
        a_j = mol.GetAtomWithIdx(j)
        pi = conf.GetAtomPosition(i)
        pj = conf.GetAtomPosition(j)
        d = math.sqrt((pi.x - pj.x) ** 2 + (pi.y - pj.y) ** 2 + (pi.z - pj.z) ** 2)
        lo, hi = bond_length_range(a_i.GetSymbol(), a_j.GetSymbol())
        if not (lo <= d <= hi):
            defects.append({
                "i": i, "j": j,
                "elements": (a_i.GetSymbol(), a_j.GetSymbol()),
                "distance_aa": round(d, 3),
                "expected_range": [lo, hi],
            })
    return CheckResult(
        name="bond_length",
        ok=len(defects) == 0,
        details={"n_bonds": mol.GetNumBonds(), "n_defects": len(defects), "defects": defects[:20]},
    )


def _check_valence(mol_pose, smiles: str) -> CheckResult:
    """Per-atom bonded heavy-neighbor count must match SMILES."""
    ref, match = _match_reference(mol_pose, smiles)
    if ref is None:
        return CheckResult(name="valence", ok=False, details={"error": "smiles parse fail"})
    if not match:
        return CheckResult(
            name="valence", ok=False,
            details={"error": "atom count, bonds, charge, hydrogen count or stereo differs from SMILES; explicit CONECT bond orders required"},
        )
    ref_degrees = [a.GetDegree() for a in ref.GetAtoms()]
    defects = []
    for ref_idx, pose_idx in enumerate(match):
        pose_atom = mol_pose.GetAtomWithIdx(pose_idx)
        # Count heavy neighbors only
        heavy_deg = sum(1 for nb in pose_atom.GetNeighbors() if nb.GetSymbol() != "H")
        if heavy_deg != ref_degrees[ref_idx]:
            defects.append({
                "smiles_atom_idx": ref_idx,
                "smiles_atom": ref.GetAtomWithIdx(ref_idx).GetSymbol(),
                "smiles_degree": ref_degrees[ref_idx],
                "pose_atom_idx": pose_idx,
                "pose_degree": heavy_deg,
            })
    return CheckResult(
        name="valence",
        ok=len(defects) == 0,
        details={"n_atoms": len(match), "n_defects": len(defects), "defects": defects[:20]},
    )


def _check_ring_closure(mol_pose, smiles: str) -> CheckResult:
    """Every SMILES ring must close in the pose."""
    from rdkit import Chem

    ref, match = _match_reference(mol_pose, smiles)
    if ref is None:
        return CheckResult(name="ring_closure", ok=False, details={"error": "smiles parse fail"})
    ref_rings = ref.GetRingInfo().AtomRings()
    if not ref_rings:
        return CheckResult(name="ring_closure", ok=True, details={"n_smiles_rings": 0})
    if not match:
        return CheckResult(
            name="ring_closure", ok=False,
            details={"error": "SubstructMatch failed"},
        )
    Chem.GetSSSR(mol_pose)
    pose_ring_info = mol_pose.GetRingInfo()
    defects = []
    for ring_idx, ref_ring in enumerate(ref_rings):
        pose_ring_atoms = {match[r] for r in ref_ring}
        # Check the pose Mol has a ring containing exactly these atoms.
        found = False
        for pose_ring in pose_ring_info.AtomRings():
            if set(pose_ring) == pose_ring_atoms:
                found = True
                break
        if not found:
            defects.append({
                "smiles_ring_idx": ring_idx,
                "smiles_atoms": list(ref_ring),
                "pose_atoms": list(pose_ring_atoms),
            })
    return CheckResult(
        name="ring_closure",
        ok=len(defects) == 0,
        details={"n_smiles_rings": len(ref_rings), "n_defects": len(defects), "defects": defects[:20]},
    )


def _atom_mapping_table(mol_pose, smiles: str) -> list[dict]:
    """Build SMILES atom → pose atom table for heavy atoms."""
    ref, match = _match_reference(mol_pose, smiles)
    if ref is None or not match:
        return []
    conf = mol_pose.GetConformer()
    out = []
    for ref_idx, pose_idx in enumerate(match):
        ref_atom = ref.GetAtomWithIdx(ref_idx)
        pose_atom = mol_pose.GetAtomWithIdx(pose_idx)
        info = pose_atom.GetPDBResidueInfo()
        p = conf.GetAtomPosition(pose_idx)
        out.append({
            "smiles_atom_idx": ref_idx,
            "smiles_atom_symbol": ref_atom.GetSymbol(),
            "smiles_atom_map_num": ref_atom.GetAtomMapNum(),
            "pose_atom_idx": pose_idx,
            "pose_atom_symbol": pose_atom.GetSymbol(),
            "pose_chain": info.GetChainId() if info else None,
            "pose_resname": info.GetResidueName().strip() if info else None,
            "pose_atom_name": info.GetName().strip() if info else None,
            "pose_resseq": info.GetResidueNumber() if info else None,
            "pose_icode": info.GetInsertionCode().strip() if info else None,
            "pose_serial": info.GetSerialNumber() if info else None,
            "pose_xyz": [round(p.x, 3), round(p.y, 3), round(p.z, 3)],
        })
    return out


def _check_clash(mol_complex, ligand_chain: str, *, threshold: float = 2.0,
                 ligand_resseq: Optional[int | str] = None) -> CheckResult:
    """Count receptor-ligand heavy-heavy pairs within threshold Å."""
    conf = mol_complex.GetConformer()
    lig_xyzs = []
    rec_xyzs = []
    for atom in mol_complex.GetAtoms():
        if atom.GetSymbol() == "H":
            continue
        info = atom.GetPDBResidueInfo()
        if info is None:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        entry = (p.x, p.y, p.z, atom.GetSymbol().upper())
        if _is_ligand(info, ligand_chain, ligand_resseq):
            lig_xyzs.append(entry)
        else:
            rec_xyzs.append(entry)
    n_clash = 0
    sample = []
    for lx in lig_xyzs:
        for rx in rec_xyzs:
            dx, dy, dz = lx[0] - rx[0], lx[1] - rx[1], lx[2] - rx[2]
            d2 = dx * dx + dy * dy + dz * dz
            limit = METAL_CLASH_A if is_metal_donor_pair(lx[3], rx[3]) else threshold
            if d2 <= limit * limit:
                n_clash += 1
                if len(sample) < 10:
                    sample.append({"d_aa": round(math.sqrt(d2), 3)})
    return CheckResult(
        name="clash",
        ok=n_clash == 0,
        details={"threshold_aa": threshold, "n_lig_heavy": len(lig_xyzs),
                 "n_rec_heavy": len(rec_xyzs), "n_clash": n_clash, "sample": sample},
    )


def _check_nac(mol_complex, ligand_chain: str,
               cofactor_resname: Optional[str], cofactor_atom_name: Optional[str],
               cofactor_resseq: Optional[int | str] = None,
               cofactor_chain: Optional[str] = None,
               ligand_resseq: Optional[int | str] = None) -> CheckResult:
    """Closest 3 heavy-heavy distances between ligand chain and cofactor atom (when supplied).

    The partner may be a protein residue atom (e.g. ASP/OD2); ``cofactor_resseq``
    (and ``cofactor_chain``) then pick the one residue.
    """
    if bool(cofactor_resname) != bool(cofactor_atom_name) or (
            not cofactor_resname and (cofactor_resseq is not None or cofactor_chain is not None)):
        return CheckResult(name="nac_distance", ok=False,
                           details={"error": "supply both --cofactor-resname and --cofactor-atom-name"})
    if not cofactor_resname:
        return CheckResult(name="nac_distance", ok=True, details={"skipped": "cofactor not specified"})
    exact = cofactor_resseq is not None and ":" in str(cofactor_resseq)
    number, icode = None, ""
    if cofactor_resseq is not None:
        value = str(cofactor_resseq) if exact else f"{cofactor_chain or ''}:{cofactor_resseq}"
        try:
            chain, number, icode = parse_residue_id(value)
        except ValueError as exc:
            raise ValueError(f"--cofactor-resseq: {exc}") from exc
        if exact:
            if cofactor_chain is not None and cofactor_chain != chain:
                raise ValueError("--cofactor-chain conflicts with --cofactor-resseq. Give one CHAIN:RESSEQ.")
            cofactor_chain = chain
        exact = exact or bool(icode)
    conf = mol_complex.GetConformer()
    cof_xyzs = []
    cofactor_ids = []
    lig_xyzs = []
    for atom in mol_complex.GetAtoms():
        if atom.GetSymbol() == "H":
            continue
        info = atom.GetPDBResidueInfo()
        if info is None:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        if _is_ligand(info, ligand_chain, ligand_resseq):
            lig_xyzs.append((p.x, p.y, p.z))
        elif (info.GetResidueName().strip() == cofactor_resname and
              info.GetName().strip() == cofactor_atom_name and
              (number is None or info.GetResidueNumber() == number) and
              (not exact or info.GetInsertionCode().strip() == icode) and
              (cofactor_chain is None or info.GetChainId().strip() == cofactor_chain)):
            cof_xyzs.append((p.x, p.y, p.z))
            cofactor_ids.append(f"{info.GetChainId().strip()}:{info.GetResidueNumber()}"
                                f"{info.GetInsertionCode().strip()}")
    if len(cof_xyzs) != 1:
        return CheckResult(name="nac_distance", ok=False,
                           details={"error": f"cofactor atom {cofactor_resname}/{cofactor_atom_name} "
                                             "must match once. Use --cofactor-resseq CHAIN:RESSEQ.",
                                    "n_matches": len(cof_xyzs), "residues": sorted(set(cofactor_ids))})
    cof_xyz = cof_xyzs[0]
    label = f"{cofactor_resname} {cofactor_ids[0]}@{cofactor_atom_name}"
    if not lig_xyzs:
        return CheckResult(name="nac_distance", ok=False,
                           details={"error": f"ligand chain {ligand_chain} empty"})
    dists = sorted(
        math.sqrt((lx[0] - cof_xyz[0]) ** 2 + (lx[1] - cof_xyz[1]) ** 2 + (lx[2] - cof_xyz[2]) ** 2)
        for lx in lig_xyzs
    )
    return CheckResult(
        name="nac_distance",
        ok=True,  # informational; "ok" doesn't fail
        details={"closest_3_aa": [round(d, 3) for d in dists[:3]],
                 "cofactor": label},
    )


def validate_complex(
    complex_pdb: Path,
    smiles: str,
    *,
    ligand_chain: str = "X",
    ligand_resseq: Optional[int | str] = None,
    cofactor_resname: Optional[str] = None,
    cofactor_atom_name: Optional[str] = None,
    cofactor_resseq: Optional[int | str] = None,
    cofactor_chain: Optional[str] = None,
) -> StructureValidationResult:
    """Run all checks on one complex_pdb + reference SMILES.

    ``ligand_resseq`` selects one residue when the chain holds several
    molecules (e.g. a cofactor and its metal ions).
    """
    from rdkit import Chem

    # Proximity bonding would invent covalent bonds from a clash or silently
    # replace absent chemistry. Validate the supplied CONECT graph instead.
    complex_pdb = Path(complex_pdb)
    lines = read_as_pdb_text(complex_pdb).splitlines()
    if sum(line.startswith("MODEL ") for line in lines) > 1:
        raise ValueError("select a single model before validation")
    if ligand_resseq is not None:
        value = str(ligand_resseq)
        exact = ":" in value
        try:
            ligand_chain, number, icode = parse_residue_id(value if exact else f"{ligand_chain}:{value}")
        except ValueError as exc:
            raise ValueError(f"--ligand-resseq: {exc}") from exc
        if not exact and not icode:
            candidates = {residue_id(line) for line in lines if line.startswith(("ATOM  ", "HETATM"))
                          and line[21:22].strip() == ligand_chain and decode_pdb_number(line[22:26]) == number}
            if len(candidates) > 1:
                raise ValueError("--ligand-resseq matches several residues. Use CHAIN:RESSEQ.")
            if candidates:
                _, _, icode = parse_residue_id(candidates.pop())
        ligand_resseq = f"{number}{icode}"
    selected = [line for line in lines if line.startswith(("ATOM  ", "HETATM"))
                and line[21:22].strip() == ligand_chain.strip()
                and (ligand_resseq is None or residue_id(line) == f"{ligand_chain}:{ligand_resseq}")]
    identities = [(line[22:27], line[12:16]) for line in selected]
    if any(line[16:17] not in {"", " "} for line in selected) or len(set(identities)) != len(identities):
        raise ValueError("select unambiguous ligand atoms (no alternate locations or duplicate names)")
    mol_complex = _load_mol_from_pdb(complex_pdb, proximityBonding=False)
    lig_only = _filter_by_chain(mol_complex, ligand_chain, ligand_resseq)
    if lig_only is None:
        where = f"chain {ligand_chain!r}" + ("" if ligand_resseq is None else f" residue {ligand_resseq}")
        raise ValueError(f"no atoms on {where} in {complex_pdb}")
    ref = Chem.MolFromSmiles(smiles)
    n_smiles_heavy = ref.GetNumHeavyAtoms() if ref is not None else 0

    checks: list[CheckResult] = []
    atom_mapping = []
    coords = mol_complex.GetConformer().GetPositions()
    finite = all(math.isfinite(float(v)) for row in coords for v in row)
    checks.append(CheckResult("coordinates", finite, {"all_finite": finite}))
    n_receptor = sum(
        a.GetAtomicNum() > 1 and a.GetPDBResidueInfo() is not None
        and not _is_ligand(a.GetPDBResidueInfo(), ligand_chain, ligand_resseq)
        and not a.GetPDBResidueInfo().GetIsHeteroAtom()
        for a in mol_complex.GetAtoms()
    )
    checks.append(CheckResult("receptor_presence", n_receptor > 0,
                              {"n_protein_heavy": n_receptor}))
    try:
        Chem.SanitizeMol(lig_only)
        Chem.AssignStereochemistryFrom3D(lig_only)
    except (ValueError, RuntimeError) as exc:
        checks.append(CheckResult("chemistry", False, {"error": str(exc)}))
    else:
        checks.append(CheckResult("chemistry", ref is not None,
                                  {"reference_parsed": ref is not None,
                                   "bond_source": "PDB CONECT; no proximity inference"}))
        checks.append(_check_bond_length(lig_only))
        checks.append(_check_valence(lig_only, smiles))
        checks.append(_check_ring_closure(lig_only, smiles))
        atom_mapping = _atom_mapping_table(lig_only, smiles)
    if finite:
        checks.append(_check_clash(mol_complex, ligand_chain, ligand_resseq=ligand_resseq))
        checks.append(_check_nac(mol_complex, ligand_chain, cofactor_resname, cofactor_atom_name,
                                  cofactor_resseq, cofactor_chain, ligand_resseq))
    overall_ok = all(c.ok for c in checks)

    return StructureValidationResult(
        pose_pdb=str(complex_pdb),
        ligand_chain=ligand_chain,
        smiles=smiles,
        n_smiles_heavy=n_smiles_heavy,
        n_complex_atoms=mol_complex.GetNumAtoms(),
        checks=checks,
        atom_mapping=atom_mapping,
        overall_ok=overall_ok,
        provenance={
            "schema_version": 1,
            "pairzyme_version": __version__,
            "rdkit_version": Chem.rdBase.rdkitVersion,
            "input_sha256": hashlib.sha256(complex_pdb.read_bytes()).hexdigest(),
            "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "input_path": str(complex_pdb.resolve()),
            "reference_smiles": smiles,
            "ligand_resseq": ligand_resseq,
            "cofactor_resname": cofactor_resname,
            "cofactor_atom_name": cofactor_atom_name,
            "cofactor_resseq": cofactor_resseq,
            "cofactor_chain": cofactor_chain,
            "clash_threshold_aa": 2.0,
            "nac_is_informational": True,
        },
    )


def validate_component(complex_pdb: Path, smiles: str, residue: str, *, linked: bool = False) -> dict:
    """Checks of one molecule of a complex, as a short record. ``residue`` is CHAIN:RESSEQ.

    ``linked``: the molecule is a residue of the protein chain, written without
    hydrogens. Its recorded bonds, bond orders and charges are compared with the
    SMILES. The two atoms of a peptide bond, or of a recorded bond to another
    residue, are no clash if their distance is that of a bond; all others are.
    """
    chain, number, icode = parse_residue_id(residue)
    record = {"residue": residue, "smiles": smiles}
    if not linked:
        res = validate_complex(complex_pdb, smiles, ligand_chain=chain or " ", ligand_resseq=f"{chain}:{number}{icode}")
        failed = {c.name: c.details for c in res.checks if not c.ok}
        return {**record, "ok": res.overall_ok, "failed": failed}
    from rdkit import Chem

    whole = _load_mol_from_pdb(Path(complex_pdb), proximityBonding=False)
    mine = _filter_by_chain(whole, chain, f"{number}{icode}")
    if mine is None:
        return {**record, "ok": False, "failed": {"presence": {"error": "no such residue"}}}
    failed = {}
    lengths = _check_bond_length(mine)
    if not lengths.ok:
        failed["bond_length"] = lengths.details
    ref = Chem.MolFromSmiles(smiles)
    try:
        heavy = Chem.RemoveHs(mine, sanitize=False)
        Chem.SanitizeMol(heavy)
        Chem.AssignStereochemistryFrom3D(heavy)
    except (ValueError, RuntimeError) as exc:
        failed["chemistry"] = {"error": str(exc)}
    else:
        same = (heavy.GetNumAtoms() == ref.GetNumAtoms() and heavy.GetNumBonds() == ref.GetNumBonds()
                and Chem.GetFormalCharge(heavy) == Chem.GetFormalCharge(ref))
        if not (same and heavy.HasSubstructMatch(ref)):
            failed["valence"] = {"error": "atoms, bonds, bond orders or charges differ from the SMILES; "
                                          "explicit CONECT bond orders required"}
        elif not heavy.HasSubstructMatch(ref, useChirality=True):
            failed["stereo"] = {"error": "3D stereochemistry differs from the SMILES"}
    conf = whole.GetConformer()
    own, others = [], []
    for atom in whole.GetAtoms():
        info = atom.GetPDBResidueInfo()
        if atom.GetAtomicNum() == 1 or info is None:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        key = (info.GetChainId().strip(), info.GetResidueNumber(), info.GetInsertionCode().strip())
        entry = ((p.x, p.y, p.z), atom.GetSymbol().upper(), info.GetName().strip(), key, atom.GetIdx())
        if key == (chain, number, icode):
            own.append(entry)
        else:
            others.append(entry)

    def bonded(other, mine, distance):
        (_, element, name, key, i), (_, own_element, own_name, _, j) = other, mine
        shortest, longest = bond_length_range(element, own_element)
        if key[0] == chain and {name, own_name} == {"C", "N"}:
            return shortest <= distance < PEPTIDE_BOND_A
        return whole.GetBondBetweenAtoms(i, j) is not None and shortest <= distance <= longest
    closest = min((distance for other in others for mine in own
                   if (distance := math.dist(other[0], mine[0])) <=
                   (METAL_CLASH_A if is_metal_donor_pair(other[1], mine[1]) else 2.0)
                   and not bonded(other, mine, distance)), default=None)
    if closest is not None:
        failed["clash"] = {"closest_A": round(closest, 3)}
    return {**record, "ok": not failed, "failed": failed}
