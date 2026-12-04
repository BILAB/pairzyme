"""§3. Curated atom-mapped reaction SMILES generator.

Two paths:
  - `--mode dp3`: D-P3 propose_group_transfer auto-generation for clean
    single-group transfer reactions (cqsB4 prenyl, bezA methyl).
  - `--mode oracle`: derive mapping from a QM/MM oracle (1.R.pdb / 5.P.pdb).
    Uses `moves_from_oracle` to get the canonical bond changes, then
    emits an atom-mapped SMILES whose moves match the oracle.
  - `--mode manual`: just validate a hand-written mapped SMILES JSON
    (parses + heavy-atom conservation + unique map numbers).

Usage:
  # Auto via D-P3
  python build_curated_rxn.py --mode dp3 \\
    --r-sdfs sub.sdf cof.sdf --p-sdfs prod.sdf byproduct.sdf \\
    --out curated_rxn.txt

  # From QM/MM oracle (bezA-like)
  python build_curated_rxn.py --mode oracle \\
    --oracle-a 1.R.pdb --oracle-b 5.P.pdb --out curated_rxn.txt

  # Validate hand-written SMILES
  python build_curated_rxn.py --mode validate --mapped-rxn-file foo.txt
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path
from collections import Counter

from rdkit import Chem


def mode_dp3(r_sdfs: list[Path], p_sdfs: list[Path]) -> str | None:
    """Try D-P3 propose_group_transfer."""
    from enzyrxpair.aam.mcs_mapper import propose_group_transfer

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
        print("  D-P3 REFUSED — invariant violated (multi-bond / multi-byproduct / "
              "mixed donor-acceptor). Try `--mode manual` with hand-crafted SMILES.",
              file=sys.stderr)
        return None
    print(f"  D-P3 SUCCESS confidence={res.confidence}")
    print(f"  migration_pairs={res.migration_pairs}")
    return res.mapped_rxn


def mode_oracle(oracle_a: Path, oracle_b: Path) -> str | None:
    """Derive curated mapping from QM/MM oracle PDBs via moves_from_oracle.

    This produces a list of moves in oracle atom-name space. To emit an
    atom-mapped SMILES we need the per-side SMILES strings AND the
    oracle-derived atom-id mapping; that requires bridge_smiles_to_sdf
    via the substrate / cofactor SDFs of the system (separate dataset).
    For now, just dump the moves + bond changes as a JSON spec the
    caller can use to hand-craft the mapped SMILES.
    """
    import json
    from enzyrxpair.docking.aam_projection import moves_from_oracle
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
    return "# oracle-derived moves spec (NOT a SMILES — use to hand-craft):\n" + json.dumps(spec, indent=2, default=str)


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
    p.add_argument("--mode", choices=["dp3", "oracle", "validate"], required=True)
    p.add_argument("--r-sdfs", nargs="+", type=Path)
    p.add_argument("--p-sdfs", nargs="+", type=Path)
    p.add_argument("--oracle-a", type=Path)
    p.add_argument("--oracle-b", type=Path)
    p.add_argument("--mapped-rxn-file", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if args.mode == "dp3":
        if not args.r_sdfs or not args.p_sdfs:
            print("  --r-sdfs and --p-sdfs required for dp3 mode"); return 1
        out = mode_dp3(args.r_sdfs, args.p_sdfs)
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
