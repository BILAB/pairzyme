"""§1. SDF → canonical reference PDB.

For ligands that lack a CCD entry / QM-MM oracle PDB (cqsB family, custom
intermediates), build a reference PDB directly from the SDF using
per-element-indexed atom naming (C1, C2, ..., N1, O1, ...).

The resulting ref-PDB has identical RDKit Mol-level bond perception to
the source SDF, so `canonicalize_ligand_names`'s SubstructMatch on a
heavy-atom graph match succeeds without aromaticity / bond-order
mismatch issues.

Usage:
    python build_ref_pdb.py --sdf <input.sdf> --resname <RES> --out <out.pdb>
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path

from rdkit import Chem


def sdf_to_ref_pdb(sdf_path: Path, resname: str, out_pdb: Path,
                   chain: str = "A") -> int:
    m = Chem.MolFromMolFile(str(sdf_path), removeHs=False)
    if m is None:
        raise SystemExit(f"FAIL: SDF unparseable: {sdf_path}")
    # Assign per-element indexed atom names.
    elem_count: dict[str, int] = {}
    for a in m.GetAtoms():
        e = a.GetSymbol()
        elem_count[e] = elem_count.get(e, 0) + 1
        name = f"{e}{elem_count[e]}"
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f" {name[:3]:<3}"[:4])
        info.SetResidueName(resname[:3])
        info.SetResidueNumber(1)
        info.SetChainId(chain[:1])
        info.SetIsHeteroAtom(True)
        a.SetMonomerInfo(info)
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(Chem.MolToPDBBlock(m, flavor=0))
    n_heavy = sum(1 for a in m.GetAtoms() if a.GetSymbol() != "H")
    return n_heavy


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdf", required=True, type=Path)
    p.add_argument("--resname", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--chain", default="A")
    args = p.parse_args()
    n = sdf_to_ref_pdb(args.sdf, args.resname, args.out, args.chain)
    print(f"wrote {args.out} (resname={args.resname}, n_heavy={n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
