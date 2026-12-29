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

Curation keeps everything but the ligand and the waters (`--keep-waters` keeps these, too):

- Name the ligand with `--ligand`. Without it, the structure must hold one molecule besides protein, water and ions; if there are several, curation stops and lists them, because the name of a molecule does not tell a substrate from a cofactor or an additive. A single molecule is also not taken if it is bonded to the protein or is a common additive or cofactor. `--keep-resname` names a molecule as part of the enzyme, which leaves the others as candidates.
- Metals, cofactors and additives stay and are listed. Remove what is not part of the enzyme with `--drop-resname`, such as glycerol in the pocket; `pocket.json` lists what was removed and the bonds that this cut.
- Disulfides, and the bonds inside kept residues, are carried over, for mmCIF also the bond orders of its component table. Aromatic, delocalized and pi bonds become single and double bonds, for which the table should name the hydrogens and charges; if no arrangement fits, a warning says that the bonds are left out. Coordination bonds to metals are accepted. Any other bond between residues stops the curation, because the receptor would lose it.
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
