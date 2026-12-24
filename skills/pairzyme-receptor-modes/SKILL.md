---
name: pairzyme-receptor-modes
description: The five receptor source modes (af3 / apo / analogue / homologue / product), what each does to the ligand, how the pocket box is derived, and when to use each. TRIGGER when the user asks about source mode, AF3 skip, apo / analogue / homologue / product handling, or wants to verify atom order on an existing ligand pose. SKIP for the gnina docking step itself, AF3 cluster workflow, and overview — sibling skills.
---

# Receptor source modes

`pairzyme curate --mode <m>` accepts five inputs and converges on the
same downstream contract: `receptor.pdb` (protein, metals, cofactors),
`stripped.pdb` (the same without the ligand), `pocket.json` (centre + size + metadata).

## Mode matrix

| mode | input description | ligand action | pocket source | extra notes |
|---|---|---|---|---|
| `af3` | AF3 / Boltz / Chai-1 output complex | drop | ligand centroid | default; use after `predict --steps collect` |
| `apo` | apo crystal / homology model with no ligand | n/a (no drop) | `--pocket-center 'x,y,z'`, required; the box is 20 Å | curation stops without a centre; take the catalytic residues or the ligand of a superposed homologue |
| `analogue` | crystal with substrate analogue / inhibitor | drop the analogue | analogue centroid | analogue gives the box position; the actual substrate is docked separately |
| `homologue` | superposed homologue PDB with bound ligand | drop ligand | ligand centroid | similar to `af3`; the pre-aligned homologue gives a holo-like pocket |
| `product` | product-only crystal | **keep ligand** | ligand centroid | `stripped.pdb` is the receptor without the product, for redocking |

## What each mode emits

```
<out>/
  receptor.pdb         # everything but ligand and water (af3 / apo / analogue / homologue);
                       # the ligand stays in product mode
  stripped.pdb         # receptor without the ligand (always written); metals and cofactors stay, because
                       # the ligand must not be docked into their place
  pocket.json          # source_mode, ligand_resname, pocket_center [x,y,z],
                       # pocket_size [sx,sy,sz], static_entities_kept,
                       # n_ligand_atoms_dropped, n_ligand_atoms_kept
  receptor_meta.json   # full CuratedReceptor dataclass dump
```

`pocket_size` is derived from the ligand bounding box plus a 6 Å padding
on each axis (default; tunable via `pocket_padding=` in the Python API).

## When to pick each mode

| Scenario | Mode |
|---|---|
| You ran AF3 or Boltz with a state ligand attached | `af3` |
| The crystal has nothing in the active site | `apo` (supply `--pocket-center` from a known reference) |
| The crystal contains an inhibitor / non-reactive analogue | `analogue` |
| The relevant complex is a homologue you've already superposed | `homologue` |
| A crystal of the post-reaction product is available | `product` (pair with `--verify-smiles` to confirm the existing pose's atom order matches the canonical SMILES) |

## Atom-order verification (`product` mode companion)

Product mode keeps the in-PDB ligand pose as canonical. The atom ordering
in the PDB usually does not match RXNMapper's canonical SMILES ordering.
Pass `--verify-smiles 'CANONICAL_SMILES'` to `curate` to run an RDKit
match on the retained product ligand. If several copies remain, pass `--ligand-residue CHAIN:RESSEQ`. The JSON output appends a
`verify_atom_order:` block:

| field | meaning |
|---|---|
| `matched` | bool — whether every canonical SMILES heavy atom maps to one in-PDB atom |
| `n_atoms_pdb` | heavy atoms in the in-PDB ligand (sanitised) |
| `n_atoms_smiles` | heavy atoms in the canonical SMILES |
| `map_pdb_to_smiles` | dict of in-PDB index → canonical-SMILES index |

A mismatch exits with code 1. RDKit's bond perception can produce an
inconsistent skeleton. Common causes: missing CONECT records, charged or
stereo-mismatched ligand, atom names that confuse the PDB element guess.
Either re-prep the ligand from SMILES in `meeko_prep.smiles_to_3d_mol`
or supply CONECT records in the input PDB.

## Static-entity handling

No list of names decides what is kept. Ions, cofactors and additives all stay,
and `pocket.json:static_entities_kept` lists them. Compare this list with the
inventory of the source and remove additives with `--drop-resname`.
If the structure holds more than one molecule, name the ligand with `--ligand`;
curation stops otherwise. `--keep-resname` (`keep_static=[...]` in Python) names
a molecule that is part of the enzyme, or a modified amino acid.
