# Receptor Source Modes

`pairzyme curate` turns any receptor PDB into `receptor.pdb` and `pocket.json`. Every mode gives the same output, so the later stages do not depend on the starting point.

| Mode | Input | Ligand action | Pocket source |
|---|---|---|---|
| `af3` | AF3 / Boltz / Chai output complex | drop | ligand centroid |
| `apo` | apo crystal / homology model | none | `--pocket-center` (or protein bbox) |
| `analogue` | crystal with substrate analogue | drop analogue | analogue centroid |
| `homologue` | superposed homologue with bound ligand | drop ligand | ligand centroid |
| `product` | product-only crystal | **keep** ligand | ligand centroid + stripped sibling |

Curation keeps the protein, the residues on the keep list and, with `--keep-waters`, the waters:

- Common metal ions and cofactors are on the keep list; add others with `--keep-resname`, and remove residues with `--drop-resname`. Every other residue that was removed is reported and listed in `pocket.json`.
- Disulfides, and the bonds inside kept residues, are carried over. Coordination bonds to metals are accepted. Any other bond between residues stops the curation, because the receptor would lose it.
- Of the alternate locations of a residue, the most complete one is kept, and of equally complete ones the one with the highest occupancy.
- A file with several models is refused; write the model to use to its own file.
- A modified amino acid stops the curation unless you keep or drop it by name, because removing it would cut the chain.

```bash
# Curate + verify atom order in one shot
pairzyme curate \
    --pdb existing_complex.pdb --mode product --ligand GPP \
    --verify-smiles 'CC(C)=CCCC(C)=CCOP(=O)(O)OP(=O)(O)O' \
    --out receptors/my_complex/
```

`--verify-smiles` compares the heavy atoms of the retained product ligand with the reference SMILES. If multiple copies remain, choose one with `--ligand-residue CHAIN:RESSEQ`. A mismatch gives exit code 1. The JSON output then adds a `verify_atom_order: {matched, n_atoms_pdb, n_atoms_smiles, map_pdb_to_smiles}` block.
