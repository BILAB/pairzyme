# Workflow

<img src="figures/enzyrxpair-overview.svg" alt="EnzyRxPair workflow" width="100%">

EnzyRxPair is a reaction-aware multistate initializer for enzyme complexes. It takes a protein source (AF3 / Boltz / Chai output, apo crystal, analogue-bound crystal, homologue, or product-only PDB) and a reaction SMILES (or one SMILES per state), and produces ranked R / IM / P complex PDBs. These are initial structures for MD in md-flow and for QM/MM, ML/MM, restrained scans, NEB, or GSM path searches. The path search itself, ΔG‡ prediction, and final protonation state assignment are outside its scope.

## Stages

| Stage | Command | What it does |
|---|---|---|
| 1. Atom map | `map` | Maps reactant atoms to product atoms and lists the bonds that break and form. |
| 2. Receptor + pocket | `predict` or `curate` | Predicts the complex with AF3 or Boltz, or curates an existing structure, and writes `receptor.pdb` and `pocket.json`. |
| 3. R/P pair | `build` | Docks the seed state R with gnina, then places P on the R pose by a rigid fit of the mapped atoms, then a UFF relaxation of the other atoms. |
| 4. Validate | `validate` | Compares the ligand with its SMILES and counts clashes. |
| 5. Handoff | `handoff` | Packages one complex with its atom mapping and sources as `candidate_for_review` or `rejected`. |

Stage pages: [Atom mapping](atom_mapping.md) · [Structure prediction](structure_prediction.md) · [Receptor source modes](receptor_modes.md) · [Docking](docking.md) · [Validation and handoff](validation_and_handoff.md).

## One-command pipeline: `run`

```bash
enzyrxpair run \
    -r 'CCO>>CC=O' --protein-fasta protein.fasta --build-yaml build.yaml \
    --reactive-dock multiseed --backend af3 \
    --out out_dir/
```

`run` writes `out_dir/{map/mapping.json, build/, validate/, SESSION_LOG.md, REPORT.md}`.

- Without `--build-yaml`, `run` performs mapping only.
- The coupled `build` path requires a prepared receptor and box in its YAML; use `predict` first when starting from a sequence.
- `run` replaces the `maps:` entries of the build YAML with its own `map/mapping.json`.
- `--reactive-dock` picks the NAC enforcement variant (`gauss`, `multiseed` [default], or `tether`; see [Docking](docking.md)); `--backend` selects `af3` (default) or `boltz`.
- Validate each candidate against its own state.
- Full-state acceptance also requires an authoritative mapping from each expected component to the final PDB residues/chains; `run` reports multicomponent states as unassessed when that mapping is unavailable.

## After `run`

Package each complex you accept with `enzyrxpair handoff` ([Validation and handoff](validation_and_handoff.md)). md-flow then runs MD on the `candidate_for_review` complex.
