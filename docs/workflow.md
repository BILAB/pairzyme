# Workflow

<img src="figures/overview.svg" alt="PairZyme workflow" width="840">

PairZyme builds initial reactant (R), intermediate (IM), and product (P) enzyme complexes for MD in mdflow and downstream QM/MM or ML/MM reaction-path calculations. QM/MM or ML/MM reaction-path searches, ΔG‡ estimation, and final protonation decisions remain downstream.

## Route A: From sequence and reacting atoms

Use this route when you have the enzyme sequence and know which atoms react in each state. Both commands take one `reaction.yaml` definition.

| Command | Scope | Output | Guide |
|---|---|---|---|
| `paths` | All states (R, IM, P) built independently with restrained Boltz-2 and gnina; chooses the path of least substrate motion | `path1/` … `path8/` (`complex_<state>.pdb`, `components.json`), `paths.tsv`, `result.json` | [Paths of least motion](paths.md) |
| `cofold` | Reactant (R) only; free Boltz-2 first, restrained fallback if none fits; accepted when the chosen model's median pocket-aligned substrate RMSD to the other free models is ≤ 1.0 Å | `result.json` at output root plus `complex_R.pdb`, `components.json`, `pocket.json` (at root if accepted, in `uncertain/` if agreement fails) | [Co-folding](cofold.md) |

## Route B: From structure and reaction SMILES

Use this route when starting from an existing PDB/CIF structure (crystal, analogue, homologue, product complex) or an unrestrained AF3/Boltz prediction.

| Stage | Command | What it does | Guide |
|---|---|---|---|
| 1. Atom map | `map` | Maps reactant atoms to product atoms and lists broken and formed bonds (`--out mapping.json`). | [Atom mapping](atom_mapping.md) |
| 2. Receptor + pocket | `predict` or `curate` | Predicts the complex with AF3/Boltz or curates an existing structure into `receptor.pdb`, `stripped.pdb`, and `pocket.json`. | [Structure prediction](structure_prediction.md), [Receptor source modes](receptor_modes.md) |
| 3. Build R/P pair | `build` | Docks R with gnina, then places P from the mapped R atoms (single- or multi-molecule states). | [Docking](docking.md) |

### One-command pipeline: `run`

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

`run` chains `map` → `build` → `validate`, writes `out_dir/{map/mapping.json, build/, validate/validation.json, REPORT.md}`, and exits with code 1 if any complex fails.

- Prepare the receptor and pocket named in `build.yaml` first with `curate` or `predict`.
- The computed atom map replaces the R/P entry under `maps:` in the build YAML.
- `--reactive-dock` and `--relax` behave as in [`build`](docking.md).
- List every molecule of each state under `states:`; a built endpoint whose molecule count differs from its mapped reaction SMILES is flagged `incomplete`, and missing endpoints are reported separately.
- Without `--build-yaml`, `run` writes `map/mapping.json` and `REPORT.md` without building or validating complexes.

## Validation and handoff to mdflow

Complexes from either route pass through the same chemical checks and handoff steps:

| Step | Command | Role |
|---|---|---|
| 1. Validate | `validate` | Checks bond lengths and clashes (`≤ 2.0 Å`, or `≤ 1.7 Å` for metal–O/N/S) and compares one ligand's valence and 3D stereochemistry against its reference SMILES (use `handoff --components` for multi-molecule complexes). |
| 2. Handoff | `handoff` | Packages `candidate.pdb`, `validation.json`, `atom_mapping.json`, `handoff.json`, sources, and `REPORT.md` as `candidate_for_review` or `rejected`. |
| 3. MD input | `mdflow-input` | Assigns protonation and charges, writes `complex_md.pdb` and `system.yaml`, and generates component parameters with `--parameterize`. |
| 4. MD restraints | `mdflow-restraints` | When the spec requests restraints, resolves restraint atoms to topology residue numbers after `mdflow run --to prepare`. |

Details for all validation and handoff steps and helper commands (`add-ligand-conect`, `cofactor-state`, `check-stereo`): [Validation and handoff](validation_and_handoff.md).
