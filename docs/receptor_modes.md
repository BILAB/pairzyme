# Receptor Source Modes

`enzyrxpair curate` turns any receptor PDB into `receptor.pdb` and `pocket.json`. Every mode gives the same output, so the later stages do not depend on the starting point.

| Mode | Input | Ligand action | Pocket source |
|---|---|---|---|
| `af3` | AF3 / Boltz / Chai output complex | drop | ligand centroid |
| `apo` | apo crystal / homology model | none | `--pocket-center` (or protein bbox) |
| `analogue` | crystal with substrate analogue | drop analogue | analogue centroid |
| `homologue` | superposed homologue with bound ligand | drop ligand | ligand centroid |
| `product` | product-only crystal | **keep** ligand | ligand centroid + stripped sibling |

```bash
# Curate + verify atom order in one shot
enzyrxpair curate \
    --pdb existing_complex.pdb --mode product --ligand GPP \
    --verify-smiles 'CC(C)=CCCC(C)=CCOP(=O)(O)OP(=O)(O)O' \
    --out receptors/my_complex/
```

`--verify-smiles` runs an RDKit substructure match of the in-PDB ligand against the canonical SMILES. The JSON output then adds a `verify_atom_order: {matched, n_atoms_pdb, n_atoms_smiles, map_pdb_to_smiles}` block.
