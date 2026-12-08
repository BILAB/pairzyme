"""Build SAM from a crystal SAH and check the sulfonium configuration of SAM.

SAH (S-adenosyl-L-homocysteine) lacks the S-methyl group (atom CE) of SAM
(S-adenosyl-L-methionine). Adding CE to the SD of SAH at a tetrahedral-like
position has two solutions that are mirror images through the C5'-SD-CG
plane; natural SAM is (S) at the sulfonium S.

Configuration rule used here (CIP priorities around S: C5' > CG > CE > lone
pair): the triple product ``(C5'-SD) . ((CG-SD) x (CE-SD))`` is positive for
natural (S)-SAM. Reference: PDB Chemical Component Dictionary entry SAM
(https://files.rcsb.org/ligands/download/SAM.cif, ``pdbx_stereo_config`` of SD
is S); the triple product is +5.66 A^3 for its ideal coordinates and +5.52 A^3
for its model coordinates (from PDB 1CMC).

The legacy RDKit label (``Chem.AssignStereochemistryFrom3D`` -> ``_CIPCode``)
can be inverted for this sulfonium; the new labeler
(``rdCIPLabeler.AssignCIPLabels``) agrees with the CCD. Only the new labeler is
used as a cross-check here.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from ..validation.qmmm_oracle import STANDARD_AMINO_ACIDS, Atom, parse_pdb

# Natural SAM (CCD SAM, sulfonium (S), L-Met, D-ribose, adenine).
SAM_SMILES = "C[S+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"

# Geometry of the S-methyl group from the CCD SAM ideal coordinates
# (https://files.rcsb.org/ligands/download/SAM.cif, pdbx_model_Cartn_*_ideal):
# SD-CE 1.814 A; CE-SD-CG 99.98 deg, CE-SD-C5' 100.00 deg.
SD_CE_BOND_A = 1.814
CE_SD_C_ANGLE_DEG = 100.0

# |triple product| below this (A^3) means CE is nearly in the C5'-SD-CG plane
# and the configuration is ill-defined. CCD SAM gives about 5.5.
_PLANAR_TRIPLE_A3 = 1.0

_SULFONIUM_ATOMS = ("SD", "C5'", "CG", "CE")


def sulfonium_triple_product(coords_by_name: dict) -> float:
    """Return ``(C5'-SD) . ((CG-SD) x (CE-SD))`` in A^3."""
    missing = [n for n in _SULFONIUM_ATOMS if n not in coords_by_name]
    if missing:
        raise ValueError(f"missing sulfonium atoms: {missing}")
    sd, c5, cg, ce = (np.asarray(coords_by_name[n], dtype=float)
                      for n in ("SD", "C5'", "CG", "CE"))
    return float(np.dot(c5 - sd, np.cross(cg - sd, ce - sd)))


def sulfonium_configuration(coords_by_name: dict) -> str:
    """Return "S" (natural SAM) or "R" for the sulfonium S of SAM.

    ``coords_by_name`` maps the atom names SD, C5', CG and CE to xyz.
    Positive triple product ``(C5'-SD) . ((CG-SD) x (CE-SD))`` = "S", as for
    the CCD SAM ideal and model coordinates.
    """
    return "S" if sulfonium_triple_product(coords_by_name) > 0 else "R"


def place_natural_ce(sd, cg, c5p, bond: float = SD_CE_BOND_A,
                     angle_deg: float = CE_SD_C_ANGLE_DEG) -> np.ndarray:
    """Return the CE position that makes the sulfonium (S).

    CE is ``bond`` A from SD with CE-SD-CG = CE-SD-C5' = ``angle_deg``. Of the
    two mirror solutions the one with a positive triple product is returned.
    """
    sd, cg, c5p = (np.asarray(v, dtype=float) for v in (sd, cg, c5p))
    u1 = (cg - sd) / np.linalg.norm(cg - sd)
    u2 = (c5p - sd) / np.linalg.norm(c5p - sd)
    n = np.cross(u1, u2)
    n /= np.linalg.norm(n)
    g = float(np.dot(u1, u2))
    a = np.cos(np.radians(angle_deg)) / (1.0 + g)
    in_plane = a * (u1 + u2)
    c2 = 1.0 - float(np.dot(in_plane, in_plane))
    if c2 <= 0:
        raise ValueError("C5'-SD-CG geometry admits no CE at the requested angle")
    for sign in (1.0, -1.0):
        ce = sd + bond * (in_plane + sign * np.sqrt(c2) * n)
        if sulfonium_configuration({"SD": sd, "C5'": c5p, "CG": cg, "CE": ce}) == "S":
            return ce
    raise RuntimeError("no (S) solution found")  # pragma: no cover


def rdkit_cip_label(atoms: list[Atom]) -> str | None:
    """CIP label of the sulfonium S from ``rdCIPLabeler`` (None if unavailable).

    Bond orders and charges come from :data:`SAM_SMILES`; heavy atoms only.
    """
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import AllChem, rdCIPLabeler
    except ImportError:  # pragma: no cover
        return None
    lines = []
    for i, a in enumerate(x for x in atoms if x.is_heavy):
        name = a.name if len(a.name) == 4 else f" {a.name:<3s}"
        lines.append(
            f"HETATM{i + 1:5d} {name} SAM A   1    "
            f"{a.x:8.3f}{a.y:8.3f}{a.z:8.3f}  1.00  0.00          {a.element.upper():>2s}"
        )
    try:
        with rdBase.BlockLogs():
            pdb = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", removeHs=False,
                                       sanitize=False, proximityBonding=True)
            mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(SAM_SMILES), pdb)
            Chem.AssignStereochemistryFrom3D(mol)
            rdCIPLabeler.AssignCIPLabels(mol)
    except Exception:
        return None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() == "S":
            return atom.GetPropsAsDict().get("_CIPCode")
    return None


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


def _cross_check(label_triple: str, label_rdkit: str | None, where: str) -> list[str]:
    if label_rdkit is None:
        return [f"{where}: rdCIPLabeler label unavailable"]
    if label_rdkit != label_triple:
        msg = (f"{where}: triple-product label {label_triple} disagrees with "
               f"rdCIPLabeler label {label_rdkit}")
        warnings.warn(msg, stacklevel=3)
        return [msg]
    return []


def sah_to_sam(pdb_path: Path | str, chain: str, resseq: int, out_pdb: Path | str,
               resname: str = "SAH") -> dict:
    """Write ``out_pdb`` with SAH ``chain``/``resseq`` turned into natural (S)-SAM.

    The residue is renamed SAM and a CE line is added after it (serial =
    largest serial + 1, so existing CONECT records stay valid). CE is placed
    by :func:`place_natural_ce`; it is not moved away from the protein. The
    closest protein heavy atom to CE is reported for review.
    """
    pdb_path = Path(pdb_path)
    atoms = parse_pdb(pdb_path).atoms
    res = _residue_atoms(atoms, chain, resseq, resname)
    by_name = {a.name: a for a in res}
    if "CE" in by_name:
        raise ValueError(f"{resname} {chain} {resseq} already has CE")
    for n in ("SD", "CG", "C5'"):
        if n not in by_name:
            raise ValueError(f"{resname} {chain} {resseq} lacks atom {n}")
    sd, cg, c5p = (by_name[n].coord for n in ("SD", "CG", "C5'"))
    ce = place_natural_ce(sd, cg, c5p)
    coords = {"SD": sd, "CG": cg, "C5'": c5p, "CE": ce}
    label = sulfonium_configuration(coords)
    if label != "S":  # pragma: no cover - guarded by place_natural_ce
        raise RuntimeError(f"placed CE gives sulfonium {label}, expected S")

    ce_atom = Atom(0, "CE", "SAM", chain, resseq, "C", *map(float, ce))
    sam_atoms = [Atom(a.serial, a.name, "SAM", a.chain, a.resseq, a.element, a.x, a.y, a.z)
                 for a in res] + [ce_atom]
    label_rdkit = rdkit_cip_label(sam_atoms)
    warn = _cross_check(label, label_rdkit, f"SAM {chain} {resseq}")

    lines = pdb_path.read_text().splitlines()
    max_serial = max((a.serial for a in atoms), default=0)
    out: list[str] = []
    last_idx = None
    for ln in lines:
        if (ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == resname
                and ln[21:22].strip() == chain and ln[22:26].strip() == str(resseq)):
            ln = ln[:17] + "SAM" + ln[20:]
            last_idx = len(out)
        out.append(ln)
    ref = out[last_idx]
    ce_line = (f"HETATM{max_serial + 1:5d}  CE  SAM {chain:1s}{ref[22:27]}   "
               f"{ce[0]:8.3f}{ce[1]:8.3f}{ce[2]:8.3f}  1.00  0.00           C")
    out.insert(last_idx + 1, ce_line)
    out_pdb = Path(out_pdb)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(out) + "\n")

    return {
        "out_pdb": str(out_pdb),
        "residue": f"SAM {chain} {resseq}",
        "ce_xyz": [round(float(v), 3) for v in ce],
        "sd_ce_A": round(float(np.linalg.norm(ce - sd)), 3),
        "configuration": label,
        "triple_product_A3": round(sulfonium_triple_product(coords), 3),
        "rdkit_cip": label_rdkit,
        "ce_closest_protein_heavy": _closest_protein_heavy(ce, atoms),
        "warnings": warn,
    }


def check_sam(pdb_path: Path | str, chain: str | None = None, resseq: int | None = None,
              resname: str = "SAM") -> list[dict]:
    """Check every SAM residue (optionally one chain/resseq) in a receptor PDB.

    Returns, per residue, the sulfonium label from the triple product, the
    rdCIPLabeler label and the closest protein heavy atom to CE.
    """
    atoms = parse_pdb(pdb_path).atoms
    keys = sorted({(a.chain, a.resseq) for a in atoms if a.resname == resname
                   and (chain is None or a.chain == chain)
                   and (resseq is None or a.resseq == resseq)})
    if not keys:
        raise ValueError(f"no {resname} residue found in {pdb_path}")
    results = []
    for ch, rs in keys:
        res = _residue_atoms(atoms, ch, rs, resname)
        by_name = {a.name: a.coord for a in res}
        missing = [n for n in _SULFONIUM_ATOMS if n not in by_name]
        if missing:
            raise ValueError(f"{resname} {ch} {rs} lacks atoms {missing}")
        triple = sulfonium_triple_product(by_name)
        label = "S" if triple > 0 else "R"
        label_rdkit = rdkit_cip_label(res)
        warn = _cross_check(label, label_rdkit, f"{resname} {ch} {rs}")
        if abs(triple) < _PLANAR_TRIPLE_A3:
            warn.append(f"{resname} {ch} {rs}: CE nearly coplanar with C5'-SD-CG "
                        f"(triple product {triple:.2f} A^3)")
        results.append({
            "residue": f"{resname} {ch} {rs}",
            "configuration": label,
            "natural": label == "S",
            "triple_product_A3": round(triple, 3),
            "rdkit_cip": label_rdkit,
            "ce_closest_protein_heavy": _closest_protein_heavy(by_name["CE"], atoms),
            "warnings": warn,
        })
    return results
