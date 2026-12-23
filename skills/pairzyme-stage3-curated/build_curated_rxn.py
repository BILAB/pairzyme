"""Write or check an atom-mapped reaction SMILES for ``pairzyme build-rp --curated-mapped-rxn``.

  --mode transfer   map a reaction in which one group moves from one molecule to another
  --mode oracle     list the bond changes between two QM/MM structures (R and P) as JSON
  --mode validate   check a hand-written mapped SMILES: same atoms and numbers on both sides

  python build_curated_rxn.py --mode transfer --r-sdfs sub.sdf cof.sdf --p-sdfs prod.sdf cof_product.sdf --out mapped.txt
  python build_curated_rxn.py --mode oracle --oracle-a R.pdb --oracle-b P.pdb --out changes.json
  python build_curated_rxn.py --mode validate --mapped-rxn-file mapped.txt
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path
from collections import Counter

from rdkit import Chem


def mode_transfer(r_sdfs: list[Path], p_sdfs: list[Path]) -> str | None:
    """The map of a reaction that moves one group, or None."""
    from pairzyme.aam.mcs_mapper import propose_group_transfer

    r_smis = []
    p_smis = []
    for s in r_sdfs:
        m = Chem.MolFromMolFile(str(s))
        if m is None:
            print(f"  FAIL parse {s}", file=sys.stderr); return None
        r_smis.append(Chem.MolToSmiles(m))
    for s in p_sdfs:
        m = Chem.MolFromMolFile(str(s))
        if m is None:
            print(f"  FAIL parse {s}", file=sys.stderr); return None
        p_smis.append(Chem.MolToSmiles(m))
    rxn = ".".join(r_smis) + ">>" + ".".join(p_smis)
    print(f"  input rxn ({len(rxn)} chars): {rxn[:120]}...")
    res = propose_group_transfer(rxn)
    if res is None:
        print("  refused: more than one group moves, or the leaving parts are not connected. "
              "Write the mapped SMILES by hand and check it with --mode validate.", file=sys.stderr)
        return None
    print(f"  migration_pairs={res.migration_pairs}")
    return res.mapped_rxn


def mode_oracle(oracle_a: Path, oracle_b: Path) -> str | None:
    """The bond changes between two QM/MM structures, as JSON for writing the mapped SMILES by hand."""
    import json
    from pairzyme.docking.aam_projection import moves_from_oracle
    moves, map_to_pdb, report = moves_from_oracle(oracle_a, oracle_b)
    spec = {
        "n_moves": report.get("n_moves", 0),
        "moves": [
            {
                "moved_map": mv.moved_map,
                "center_map": mv.center_map,
                "moved_elem": mv.moved_elem,
                "center_elem": mv.center_elem,
                "old_partner_maps": list(mv.old_partner_maps),
                "bond_length_aa": round(mv.bond_length, 3),
            }
            for mv in moves
        ],
        "report": report,
    }
    return json.dumps(spec, indent=2, default=str)


def mode_validate(mapped_rxn: str) -> bool:
    """Heavy-atom conservation + unique map numbers + RDKit parse-roundtrip."""
    if ">>" not in mapped_rxn:
        print("  FAIL: no '>>'"); return False
    r_smi, p_smi = mapped_rxn.split(">>", 1)
    r_mol = Chem.MolFromSmiles(r_smi)
    p_mol = Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None:
        print("  FAIL: R or P unparseable"); return False
    r_formula = Counter(a.GetSymbol() for a in r_mol.GetAtoms() if a.GetSymbol() != "H")
    p_formula = Counter(a.GetSymbol() for a in p_mol.GetAtoms() if a.GetSymbol() != "H")
    if r_formula != p_formula:
        print("  FAIL: heavy-atom multiset mismatch")
        print(f"    R: {dict(r_formula)}")
        print(f"    P: {dict(p_formula)}")
        return False
    r_atoms = [a for a in r_mol.GetAtoms() if a.GetSymbol() != "H"]
    p_atoms = [a for a in p_mol.GetAtoms() if a.GetSymbol() != "H"]
    r_maps = [a.GetAtomMapNum() for a in r_atoms]
    p_maps = [a.GetAtomMapNum() for a in p_atoms]
    for side, maps in (("R", r_maps), ("P", p_maps)):
        if any(n <= 0 for n in maps) or len(set(maps)) != len(maps):
            print(f"  FAIL: {side} requires a positive unique map for every heavy atom")
            return False
    if set(r_maps) != set(p_maps):
        print("  FAIL: atom map set mismatch")
        print(f"    R only: {set(r_maps) - set(p_maps)}")
        print(f"    P only: {set(p_maps) - set(r_maps)}")
        return False
    r_identity = {a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope()) for a in r_atoms}
    p_identity = {a.GetAtomMapNum(): (a.GetAtomicNum(), a.GetIsotope()) for a in p_atoms}
    if r_identity != p_identity:
        print("  FAIL: atom maps must preserve element and isotope")
        return False
    print(f"  OK: {len(set(r_maps))} unique map numbers, heavy formula balanced "
          f"({dict(r_formula)})")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["transfer", "oracle", "validate"], required=True)
    p.add_argument("--r-sdfs", nargs="+", type=Path)
    p.add_argument("--p-sdfs", nargs="+", type=Path)
    p.add_argument("--oracle-a", type=Path)
    p.add_argument("--oracle-b", type=Path)
    p.add_argument("--mapped-rxn-file", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if args.mode == "transfer":
        if not args.r_sdfs or not args.p_sdfs:
            print("  --r-sdfs and --p-sdfs required for transfer mode"); return 1
        out = mode_transfer(args.r_sdfs, args.p_sdfs)
        if out is None: return 1
        if args.out:
            args.out.write_text(out + "\n")
            print(f"  wrote {args.out}")
        else:
            print(out)
    elif args.mode == "oracle":
        if not args.oracle_a or not args.oracle_b:
            print("  --oracle-a / -b required for oracle mode"); return 1
        out = mode_oracle(args.oracle_a, args.oracle_b)
        if out is None: return 1
        if args.out:
            args.out.write_text(out + "\n")
            print(f"  wrote {args.out}")
        else:
            print(out)
    elif args.mode == "validate":
        if not args.mapped_rxn_file:
            print("  --mapped-rxn-file required"); return 1
        rxn = args.mapped_rxn_file.read_text().strip()
        return 0 if mode_validate(rxn) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
