---
name: pairzyme-cli
description: Per-subcommand reference for pairzyme (paths / run / map / predict / build / curate / solo / validate / handoff / mdflow-input). 1-line input→output cheatsheet plus flag conventions. TRIGGER on questions about a specific subcommand, flag, or shell invocation. SKIP for install / AF3 workflow / receptor source-mode semantics — sibling skills cover those.
---

# pairzyme CLI

Top-level commands are flat; run `pairzyme --help` for the installed list.

## Cheatsheet (input → output)

| sub | role | minimal command | primary output |
|---|---|---|---|
| `paths` | Build all states (R, IM, P) with restrained Boltz-2 and gnina and select least-motion paths | `pairzyme paths --config reaction.yaml --out paths/ --boltz-python /path/to/boltz/python` | `path1/` … `path8/` (`complex_<state>.pdb`, `components.json`), `paths.tsv`, `<state>/candidates.tsv`, `result.json`; exit 1 on `no_path` (`large_motion: true` writes per-state `places_<state>/` with exit 0) |
| `solo` | Predict single-state reactant complex with free Boltz-2 (restrained only if none fits) and check geometry and 1.0 Å agreement | `pairzyme solo --config reaction.yaml --out solo/ --boltz-python /path/to/boltz/python` | `result.json` at output root plus `complex_R.pdb`, `components.json`, `pocket.json` (at root if accepted, in `uncertain/` if agreement fails); exit 1 if uncertain or no model fits |
| `preflight` | Import/path and executable checks | `pairzyme preflight --mode existing` | JSON checks; nonzero on missing prerequisites |
| `select-pose` | Measure every multiseed pose (reactive distance, attack angle, clearance) and write one as a complex | `pairzyme select-pose --docked docked --receptor rec.pdb --receptor-atom SAM:CE --angle-atom SAM:SD --ligand-smarts '[CH1]=[CX3]([CH3])[CH3]' --resname GPP --out sel` (angle at the substrate: `--angle-ligand-index k`; poses below `--min-angle` are dropped, by default 150°, a published criterion for in-line attack on phosphorus (Lee et al. 2008, doi:10.1021/ja076529e); methyl transfer is closer to linear, over 165°; the rest are ranked by affinity and distance) | `poses.json`, `complex.pdb` (H added, CONECT with SMILES bond orders), `selection.json`; exit 1 if no pose passes or the stereo differs |
| `handoff` | Validate and package a complex for review before mdflow | `pairzyme handoff --complex-pdb C.pdb --smiles 'CCO' --out bundle` (several molecules: `--components out/components.json --state R` instead of `--smiles`) | candidate PDB, validation/mapping/provenance JSON and report; exit 1 if rejected |
| `mdflow-input` | Turn a reviewed complex into mdflow input | `pairzyme mdflow-input --spec spec.yaml --out md_in [--parameterize --amber-bin DIR]` | `complex_md.pdb`, `components/RES.pdb` (+ prep/frcmod), `system.yaml`, `restraints.request.json`, `mdflow_input.json`; exit 1 on a stereo (R/S, E/Z) mismatch |
| `mdflow-restraints` | After `mdflow run --to prepare`, write restraints with mdflow residue numbers | `pairzyme mdflow-restraints --input md_in --prepared md_in/run/a_top/complex.pdb` | `restraints.distance` in `system.yaml` (atoms matched by coordinates) |
| `map` | Atom map and the bonds that form and break; `--mapper given` takes the numbers you wrote | `pairzyme map -r 'CC(=O)O.CO>>CC(=O)OC.O' --mapper auto -o map.json` | `map.json` (mapped_rxn, bond_changes, atom_flow) |
| `predict` | AF3 / Boltz structure prediction; `--steps {prepare,run,collect}` selects sub-phases | `pairzyme predict --config build.yaml --out out/ --run-config af3.yaml` | `out/{prepared/, runs/, receptors/}` |
| `build` | R/P complexes from a prepared receptor | `pairzyme build --config build.yaml --out out/` | `out/final_candidate_{R,P}_complex.pdb`, `summary.json`, `components.json` (atom names with map numbers) |
| `curate` | Source-mode-aware receptor curation + optional atom-order verify | `pairzyme curate --pdb COMPLEX.pdb --mode af3 --out OUT/` | `OUT/{receptor.pdb, stripped.pdb, pocket.json, receptor_meta.json}` |
| `curate` (selection) | Keep one chain, add or drop residues | add `--chain A --ligand FOL --drop-resname BME` | All components but the ligand and water stay. Disulfides are kept and metal coordination is accepted; other bonds between residues stop curation. Kept and removed residues and resolved alternate locations are listed in `pocket.json` |
| `curate` (+ verify) | Curate + RDKit substruct match against canonical SMILES | add `--verify-smiles 'CCO...'` (and `--ligand RES` if there are several molecules) | JSON output also carries `verify_atom_order: {matched, n_atoms_pdb, n_atoms_smiles, map_pdb_to_smiles}` |
| `validate` | Structural check against explicit ligand chemistry and 3D stereo | `pairzyme validate --complex-pdb C.pdb --smiles 'CCO' --ligand-chain X --cofactor-resname SAM --cofactor-atom-name CE` (a protein partner: add `--cofactor-resseq A:124`) | JSON checks + atom_mapping table; exit 1 on any defect; cofactor distances are informational |
| `run` | Map, build and validate | `pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out/` | `out/{map/mapping.json, build/, validate/validation.json, REPORT.md}`; exit 1 if a complex fails |
| `cofactor-state` | Turn a cofactor residue into the state given by SMILES (e.g. SAH -> SAM); MCS or `--map crystal_atom,target_index` CSV, matched atoms keep crystal coordinates, missing atoms placed with SMILES stereo | `pairzyme cofactor-state --pdb in.pdb --resseq A:402 --resname SAH --smiles 'C[S@@+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O' --out-resname SAM --new-atom-names CE --out sam.pdb` | PDB with target charges, bond orders and hydrogens; JSON with mapping, added atoms with their closest atom of the protein and of metals, ligands and waters, `clashes`, stereo check; exit 1 on a clash or stereo mismatch |
| `check-stereo` | 3D stereocentres and double bonds compared with the SMILES | `pairzyme check-stereo --pdb receptor.pdb --resname SAM --smiles '<SAM SMILES>'` | JSON with matches, differences and unspecified stereo. Exit 1 if specified stereo differs or cannot be assigned |

## Common flag conventions

| Flag | Meaning |
|---|---|
| `--reaction-smiles, -r` | Reaction SMILES (`R>>P` form) |
| `--config` | YAML of `predict` or `build`; paths in it are relative to the file |
| `--out, -o` | Output root |
| `--backend {af3,boltz}` | `predict`: overrides `backend:` of the YAML |
| `--steps prepare,run,collect` | `predict` only; comma-separated subset, runs in fixed order |
| `--run-config` | AF3 run config YAML (`af3_dir`, `db_dir`, `hmmer_bindir`, preflight). Needed for AF3 `predict --steps run` and for `--launcher` |
| `--launcher run.sh` | `predict` only, AF3 only: bake a hand-runnable bash script (per-job loop, baked AF3 paths) |
| `--mode` | `curate`: `af3` / `apo` / `analogue` / `homologue` / `product` |
| `--ligand` | 3-letter ligand resname; needed when the structure holds more than one molecule besides protein, water and ions |
| `--pocket-center 'x,y,z'` | pocket centre in Å; required for apo mode, ignored otherwise |
| `--verify-smiles 'SMILES'` | `curate` only: match the retained product ligand to this SMILES; append `verify_atom_order` block |
| `--reactive-dock` | `build` / `run`, states given as one SDF: `multiseed`, `gauss`, `tether` or `none`. Default: the search whose block is in the YAML |
| `--gauss-strength` | `build`: depth of the potential of `gauss` in kcal/mol, instead of the YAML value |
| `--relax / --no-relax` | `build` / `run`, states given as one SDF: UFF relaxation of the ligand and the side chains around it; off by default |
| `--mapper {rxnmapper,slap,mcs,auto,given}` | `map` / `run` |
| `--analyzer {off,atom-flow}` | `map`: list the atoms that stay, move, leave and arrive |

## Subcommand cross-cutting topics

| Sibling skill | Topic |
|---|---|
| `pairzyme-overview` | What the package does and when to use it |
| `pairzyme-receptor-modes` | Detail of `af3 / apo / analogue / homologue / product` semantics, ligand handling per mode, pocket source |
| `pairzyme-af3` | AF3 backend detail — YAML config schema, multi-seed collect |
| `pairzyme-install` | Conda env, `yhori991` channel, `setuptools<70` quirk, gnina + obabel + meeko |

## Resume semantics

`predict --steps` lets you split the prepare → run → collect chain across
hosts: prepare locally → ship the dir → run on a cluster → bring outputs
back → collect. Each step writes its own subdir under `--out`
(`prepared/`, `runs/`, `receptors/`) so reruns of a single step are
separable. The AF3 Python runner skips only matching successful run records
with a final model; partial output directories are refused. The shell
launcher refuses all populated per-job directories. Preserve failed outputs
and use a fresh output tree for retries.

`build` starts from the beginning each time. Results of an earlier build in the
same directory are moved to `previous_results/`; a build with several molecules
per state asks for another directory.
