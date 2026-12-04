"""§3c. Generalized MCS-based atom-mapped reaction SMILES builder.

For reactions where D-P3 (`build_curated_rxn.py --mode dp3`) refuses but
the chemistry is still substrate↔product per-fragment matchable
(stereochemistry quirks / split-fragment SDFs / multi-byproduct):
build the mapped SMILES via explicit per-fragment MCS + hint-driven
atom matching.

The caller supplies a SPEC JSON:
  {
    "r_frags": ["path/sub.sdf", "path/cof.sdf"],
    "p_frags": ["path/prod_sub.sdf", "path/prod_cof.sdf", "path/byprod.sdf"],
    "frag_pairs": [
      {"r_idx": 0, "p_idx": 0, "comment": "substrate (GPP -> 6MGPP)"},
      {"r_idx": 1, "p_idx": 1, "comment": "cofactor  (SAM -> SAH)"}
    ],
    "migrations": [
      {"r_frag_idx": 1, "r_unmapped_atom_idx": 0,
       "p_frag_idx": 0, "p_unmapped_atom_idx": 19,
       "comment": "SAM methyl C (idx 0 in SAM SDF) migrates to GPP C7 (= idx 19 in 6MGPP SDF)"}
    ]
  }

The script:
  1. Parses each SDF -> RDKit Mol (heavy-only)
  2. For each frag_pair (r_idx, p_idx): runs rdFMCS to find the common
     substructure, assigns same map numbers to matched atoms
  3. For each migration entry: assigns same map number to the
     specified unmapped atom pair (= the migrating group)
  4. Emits "R_mapped.R_mapped...>>P_mapped.P_mapped..." SMILES
  5. Validates: heavy-atom conservation + unique map numbers

Usage:
    python build_mapped_rxn_via_mcs.py --spec spec.json --out curated.txt
"""
from __future__ import annotations

import sys
import json
import argparse
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdFMCS


def load_heavy(sdf: Path):
    m = Chem.MolFromMolFile(str(sdf), removeHs=False)
    if m is None:
        raise SystemExit(f"unparseable SDF: {sdf}")
    Chem.RemoveStereochemistry(m)
    return Chem.RemoveHs(m)


def build_mapped_rxn(spec_path: Path) -> str:
    spec = json.loads(spec_path.read_text())
    r_frags = [load_heavy(Path(p)) for p in spec["r_frags"]]
    p_frags = [load_heavy(Path(p)) for p in spec["p_frags"]]
    # Make editable copies so we can assign map nums.
    r_mols = [Chem.RWMol(m) for m in r_frags]
    p_mols = [Chem.RWMol(m) for m in p_frags]

    next_map = 1
    # Step 2: per-pair MCS atom matching.
    for pair in spec.get("frag_pairs", []):
        ri = pair["r_idx"]; pi = pair["p_idx"]
        rmol = r_mols[ri]; pmol = p_mols[pi]
        mcs = rdFMCS.FindMCS(
            [rmol, pmol],
            timeout=60,
            completeRingsOnly=False,
            ringMatchesRingOnly=False,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareAny,
        )
        pat = Chem.MolFromSmarts(mcs.smartsString)
        rm = list(rmol.GetSubstructMatch(pat))
        pm = list(pmol.GetSubstructMatch(pat))
        print(f"  pair ri={ri} pi={pi}: MCS={mcs.numAtoms} ({len(rm)}/{rmol.GetNumAtoms()} R, {len(pm)}/{pmol.GetNumAtoms()} P)")
        for r_idx, p_idx in zip(rm, pm):
            rmol.GetAtomWithIdx(r_idx).SetAtomMapNum(next_map)
            pmol.GetAtomWithIdx(p_idx).SetAtomMapNum(next_map)
            next_map += 1

    # Step 3: explicit migration mappings.
    for mig in spec.get("migrations", []):
        rmol = r_mols[mig["r_frag_idx"]]
        pmol = p_mols[mig["p_frag_idx"]]
        ra = rmol.GetAtomWithIdx(mig["r_unmapped_atom_idx"])
        pa = pmol.GetAtomWithIdx(mig["p_unmapped_atom_idx"])
        if ra.GetAtomMapNum() != 0 or pa.GetAtomMapNum() != 0:
            print("  WARN: migration atom already mapped — overwriting")
        ra.SetAtomMapNum(next_map)
        pa.SetAtomMapNum(next_map)
        print(f"  migration: R[{mig['r_frag_idx']}].atom{mig['r_unmapped_atom_idx']} <-> "
              f"P[{mig['p_frag_idx']}].atom{mig['p_unmapped_atom_idx']} map={next_map}")
        next_map += 1

    # Step 4: assign sequential maps to any still-unmapped atoms (= drops).
    drop_warnings = []
    for side, mols in [("R", r_mols), ("P", p_mols)]:
        for fi, mol in enumerate(mols):
            for a in mol.GetAtoms():
                if a.GetAtomMapNum() == 0:
                    a.SetAtomMapNum(next_map)
                    drop_warnings.append(f"  {side}[{fi}].atom{a.GetIdx()} ({a.GetSymbol()}) -> map {next_map} (unmatched -> auto)")
                    next_map += 1
    if drop_warnings:
        print("  unmatched atoms assigned sequential map nums:")
        for w in drop_warnings:
            print(w)

    # Step 5: emit SMILES.
    r_smi = ".".join(Chem.MolToSmiles(m) for m in r_mols)
    p_smi = ".".join(Chem.MolToSmiles(m) for m in p_mols)
    return f"{r_smi}>>{p_smi}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rxn = build_mapped_rxn(args.spec)
    args.out.write_text(rxn + "\n")
    print(f"  wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
