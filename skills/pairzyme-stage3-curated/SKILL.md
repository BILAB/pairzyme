---
name: pairzyme-stage3-curated
description: Project a docked reactant complex to a product geometry with `pairzyme build-rp` or `pairzyme project-curated` when the bond changes are known, for reactions that change several bonds or lose fragments. Covers a hand-written atom map, a reference PDB for the atom names, ligands missing from a collected prediction, and the JSON specification of project-curated. TRIGGER when build-rp stops with "auto-map distrusted", "oracle reconcile failed", "reference graph match failed" or "heavy-atom multiset NOT conserved". SKIP for building a pair for MD; `pairzyme build` with every molecule listed does that.
argument-hint: "[R complex PDB] [substrate, cofactor and product SDFs] [mechanism source]"
allowed-tools: Read Grep Glob Bash
---

# Projecting R to P with known bond changes

`build-rp` and `project-curated` move the reacting atoms of a docked R complex to their product positions and leave
everything else in place. The result is a diagnostic geometry, or a starting point for a path search. It is not relaxed
and does not go to MD.

For a pair that goes on to MD, use `pairzyme build` with every molecule listed under `states:` (`docs/docking.md`). It
handles several molecules, leaving groups and reacting residues, relaxes P and checks each molecule.

The mechanism comes from the user, a named paper or QM/MM structures. Write its source into the report.

## Which command

| Situation | Command |
|---|---|
| One substrate and one cofactor, a group moves from one to the other | `build-rp`; add `--curated-mapped-rxn` if it does not trust its own map |
| Several bonds change, or fragments leave the complex | `project-curated` with a JSON specification |

## `build-rp`

```bash
pairzyme build-rp --r-complex out/complex_R_top1.pdb \
    --substrate-sdf sub.sdf --cofactor-sdf cof.sdf \
    --product-substrate-sdf product.sdf --product-cofactor-sdf cof_product.sdf \
    --ref-pdb ref.pdb --substrate-resname SUB --cofactor-resname COF \
    --curated-mapped-rxn "$(cat mapped.txt)" --out rp
```

| Message | Meaning | What to do |
|---|---|---|
| `reference graph match failed` | `--ref-pdb` does not contain the ligand, or as another molecule | Write one from the SDF: `python build_ref_pdb.py --sdf sub.sdf --resname SUB --out ref.pdb` |
| `ZERO resolved to PDB atoms` | A molecule of the reaction is not in the R complex | Add it; see below |
| `auto-map distrusted`, `oracle reconcile failed` | The automatic map does not give the bonds of the mechanism | Give `--curated-mapped-rxn` |
| `heavy-atom multiset NOT conserved` | A molecule is missing on one side | Complete the SDF files or the mapped reaction |

### The mapped reaction

Every heavy atom has a number; the same atom has the same number on both sides. For a transfer of one group,

```bash
python build_curated_rxn.py --mode transfer --r-sdfs sub.sdf cof.sdf --p-sdfs product.sdf cof_product.sdf --out mapped.txt
```

writes it, or refuses if more than one group moves. For other reactions start from `pairzyme map --mapper mcs`, correct
the numbers by hand or pair the fragments with `build_mapped_rxn_via_mcs.py`, and check the result:

```bash
python build_curated_rxn.py --mode validate --mapped-rxn-file mapped.txt
```

### A ligand that the collected prediction does not have

`pairzyme predict --steps collect` keeps one ligand and the usual cofactors and metals. Another ligand is still in the
CIF of the prediction. Take it from there by its number of heavy atoms:

```bash
python extract_lig_from_cif.py --cif model.cif --target-heavy 14 --target-resname COS --chain D \
    --inject-into complex_R_top1.pdb --out complex_R_full.pdb
```

## `project-curated`

Atoms are named by residue and atom name as in the input structure. The residue is its name, if that is unique, or
`CHAIN:RESSEQ` with the insertion code, if any (`A:42B`).

```json
{
  "_source": "DOI or description of the mechanism",
  "form_bonds":  [["DON", "C3", "ACC", "C2", 1.52]],
  "break_bonds": [["DON", "C3", "DON", "S1"], ["ACC", "C2", "ACC", "C1"]],
  "drop_atoms":  [["DON", "S1"], ["ACC", "C1"], ["ACC", "O1"], ["ACC", "O2"]],
  "rename_atoms": [["DON", "C3", "PRD", "C10"]]
}
```

This is a Claisen-type condensation with decarboxylation: the acyl carbon C3 of the donor joins C2 of the acceptor, the
thiol leaves with S1 and the carboxylate leaves as CO2.

```bash
pairzyme project-curated --r-pdb complex_R.pdb --spec spec.json --out-pdb complex_P.pdb --report-json report.json
```

The donor residue is moved as a rigid body until the new bond has the given length, dropped atoms are removed, and atoms
are renamed. Connection records follow: those of renamed atoms are kept, those of dropped atoms and broken bonds are
removed. A ring closure inside one molecule is not supported.

## Afterwards

Write the bonds with `pairzyme add-ligand-conect`, check each molecule with `pairzyme validate`, and compare with QM/MM
structures of the same step, if there are any, with `pairzyme validate-oracle`.

`pairzyme-reaction-mapping` covers the choice of the map, `pairzyme-cli` all commands.
