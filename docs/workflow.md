# Workflow

<img src="figures/pairzyme-overview.svg" alt="PairZyme workflow" width="100%">

PairZyme is a reaction-aware multistate initializer for enzyme complexes. It takes a protein source (AF3 / Boltz / Chai output, apo crystal, analogue-bound crystal, homologue, or product-only PDB) and a reaction SMILES (or one SMILES per state), and produces ranked R / IM / P complex PDBs. These are initial structures for MD in mdflow and for QM/MM, ML/MM, restrained scans, NEB, or GSM path searches. The path search itself, ΔG‡ prediction, and final protonation state assignment are outside its scope.

## Stages

| Stage | Command | What it does |
|---|---|---|
| 1. Atom map | `map` | Maps reactant atoms to product atoms and lists the bonds that break and form. |
| 2. Receptor + pocket | `predict` or `curate` | Predicts the complex with AF3 or Boltz, or curates an existing structure, and writes `receptor.pdb` and `pocket.json`. |
| 3. R/P pair | `build` | Docks the seed state R with gnina, then places P from the R positions of the mapped atoms. |
| 2–3 from the sequence | `cofold`, then `build` | Predicts R with its cofactors by Boltz-2 and accepts it only if the reacting atoms are in place. `build` places P. |
| 2–3 for all states | `paths` | Builds R, intermediates and P separately with Boltz-2 and gnina, and chooses the combination along which the substrate moves least. |
| 4. Validate | `validate` | Compares the ligand with its SMILES and counts clashes. |
| 5. Handoff | `handoff` | Packages one complex with its atom mapping and sources as `candidate_for_review` or `rejected`. |

Stage pages: [Atom mapping](atom_mapping.md) · [Structure prediction](structure_prediction.md) · [Co-folding](cofold.md) · [Paths of least motion](paths.md) · [Receptor source modes](receptor_modes.md) · [Docking](docking.md) · [Validation and handoff](validation_and_handoff.md).

## One-command pipeline: `run`

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

`run` maps the reaction, builds the complexes and validates every molecule in them. It writes `out_dir/{map/mapping.json, build/, validate/validation.json, REPORT.md}` and exits with code 1 if a complex fails.

- The build YAML names the receptor and pocket. Prepare them first with `curate`, or with `predict` when starting from a sequence.
- The atom map of the run replaces the R/P entry of `maps:` in the YAML.
- `--reactive-dock` and `--relax` work as in `build` ([Docking](docking.md)).
- If the reaction has more molecules than the build places, the complex is reported as `incomplete`. List every molecule under `states:`.
- Without `--build-yaml`, only the atom map is written.

## After `run`

Package each complex you accept with `pairzyme handoff` ([Validation and handoff](validation_and_handoff.md)). mdflow then runs MD on the `candidate_for_review` complex.
