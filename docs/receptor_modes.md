# Receptor Source Modes

<img src="figures/modes.svg" alt="Five receptor source modes of pairzyme curate: af3, analogue, and homologue drop the ligand and use its centroid; apo has no ligand and requires --pocket-center (20 Å box); product keeps the ligand in receptor.pdb and uses its centroid. All five write receptor.pdb, stripped.pdb, and pocket.json, keeping metals and cofactors and dropping waters unless --keep-waters is set." width="840">

`pairzyme curate` turns any receptor PDB into `receptor.pdb` and `pocket.json`. Every mode gives the same output, so the later stages do not depend on the starting point.

| Mode | Input | Ligand action | Pocket source |
|---|---|---|---|
| `af3` | AF3 / Boltz / Chai output complex | drop | ligand centroid |
| `apo` | apo crystal / homology model | none | `--pocket-center` (required), with a 20 Å box |
| `analogue` | crystal with substrate analogue | drop analogue | analogue centroid |
| `homologue` | superposed homologue with bound ligand | drop ligand | ligand centroid |
| `product` | product-only crystal | **keep** ligand | ligand centroid |

`receptor.pdb` holds the ligand only in `product` mode. `stripped.pdb` is the same structure without the ligand, so it is the receptor to dock into; metals and cofactors stay in both.

Curation keeps everything except the ligand (kept in `receptor.pdb` in `product` mode) and waters (`--keep-waters` keeps waters as well):

- **Ligand selection.** Name the ligand with `--ligand`. Outside `apo` mode, omitting `--ligand` requires a single candidate residue name after excluding protein, water, ions and `--keep-resname` entries (several copies of that name are allowed); curation also stops if that lone candidate is bonded to the protein or is a common additive or cofactor. Use `--keep-resname` to treat a molecule as part of the enzyme.
- **Metals, cofactors and additives.** Retained by default and listed in `pocket.json`. Remove unwanted molecules (such as glycerol in the pocket) with `--drop-resname`; `pocket.json` records what was removed and any bonds cut.
- **Bonds.** Disulfides, intra-residue bonds (with mmCIF component bond orders where available), and metal coordination bonds are carried over. Aromatic, delocalized and pi bonds are converted to single and double bonds using the component table's hydrogens and charges; if no Kekulé assignment fits, a warning is logged and that component's bonds are omitted. Any other inter-residue bond between retained residues stops curation.
- **Alternate locations, models and modified residues.** For alternate locations, the most complete conformer (then highest occupancy) is kept. Multi-model files are refused; extract one model first. Modified amino acids stop curation unless explicitly kept or dropped by name.

```bash
# Curate + verify atom order in one shot
pairzyme curate \
    --pdb existing_complex.pdb --mode product --ligand GPP \
    --verify-smiles 'CC(C)=CCCC(C)=CCOP(=O)(O)OP(=O)(O)O' \
    --out receptors/my_complex/
```

`--verify-smiles` compares the heavy atoms of the retained product ligand with the reference SMILES. If multiple copies remain, choose one with `--ligand-residue CHAIN:RESSEQ`. A mismatch gives exit code 1. The JSON output then adds a `verify_atom_order: {matched, n_atoms_pdb, n_atoms_smiles, map_pdb_to_smiles}` block.
