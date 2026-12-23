---
name: enzyrxpair-cli
description: Per-subcommand reference for enzyrxpair (map / predict / build / curate / validate / run). 1-line input→output cheatsheet plus flag conventions. TRIGGER on questions about a specific subcommand, flag, or shell invocation. SKIP for install / AF3 workflow / receptor source-mode semantics — sibling skills cover those.
---

# enzyrxpair CLI

Top-level commands are flat; run `enzyrxpair --help` for the installed list.

## Cheatsheet (input → output)

| sub | role | minimal command | primary output |
|---|---|---|---|
| `preflight` | Import/path and executable checks | `enzyrxpair preflight --mode existing` | JSON checks; nonzero on missing prerequisites |
| `select-pose` | Measure every multiseed pose (reactive distance, attack angle, clearance) and write one as a complex | `enzyrxpair select-pose --docked docked --receptor rec.pdb --receptor-atom SAM:CE --angle-atom SAM:SD --ligand-smarts '[CH1]=[CX3]([CH3])[CH3]' --resname GPP --out sel` (angle at the substrate: `--angle-ligand-index k`) | `poses.json`, `complex.pdb` (H added, CONECT with SMILES bond orders), `selection.json`; exit 1 if no pose passes or the stereo differs |
| `handoff` | Validate and package a complex for review before md-flow | `enzyrxpair handoff --complex-pdb C.pdb --smiles 'CCO' --out bundle` (several molecules: `--components out/components.json --state R` instead of `--smiles`) | candidate PDB, validation/mapping/provenance JSON and report; exit 1 if rejected |
| `mdflow-input` | Turn a reviewed complex into md-flow input | `enzyrxpair mdflow-input --spec spec.yaml --out md_in [--parameterize --amber-bin DIR]` | `complex_md.pdb`, `components/RES.pdb` (+ prep/frcmod), `system.yaml`, `restraints.request.json`, `mdflow_input.json`; exit 1 on a stereo (R/S, E/Z) mismatch |
| `mdflow-restraints` | After `mdflow run --to prepare`, write restraints with md-flow residue numbers | `enzyrxpair mdflow-restraints --input md_in --prepared md_in/run/a_top/complex.pdb` | `restraints.distance` in `system.yaml` (atoms matched by coordinates) |
| `map` | RXNMapper / SLAP / MCS atom-map + forming/breaking pair extraction | `enzyrxpair map -r 'CC(=O)O.CO>>CC(=O)OC.O' --mapper auto -o map.json` | `map.json` (mapped_rxn, bond_changes, atom_flow) |
| `predict` | AF3 / Boltz structure prediction; `--steps {prepare,run,collect}` selects sub-phases | `enzyrxpair predict --config build.yaml --out out/ --run-config af3.yaml` | `out/{prepared/, runs/, receptors/}` |
| `build` | Coupled R/P docking and merging from prepared receptors and a coupled-mode YAML | `enzyrxpair build --config bezA.yaml --out out/` | `out/final_candidate_{R,P}_complex.pdb` (+ per-pose intermediates); with several molecules per state (`states: {R: [a.sdf, "receptor:B:7"], ...}`) also `components.json` |
| `curate` | Source-mode-aware receptor curation + optional atom-order verify | `enzyrxpair curate --pdb COMPLEX.pdb --mode af3 --out OUT/` | `OUT/{receptor.pdb, stripped.pdb, pocket.json, receptor_meta.json}` |
| `curate` (selection) | Keep one chain, add or drop residues | add `--chain A --keep-resname NAP --drop-resname BME` | Disulfides are kept and metal coordination is accepted; other bonds between residues stop curation. Removed residues and resolved alternate locations are listed in `pocket.json` |
| `curate` (+ verify) | Curate + RDKit substruct match against canonical SMILES | add `--verify-smiles 'CCO...'` (and `--ligand RES` if not auto-detected) | JSON output also carries `verify_atom_order: {matched, n_atoms_pdb, n_atoms_smiles, map_pdb_to_smiles}` |
| `validate` | Structural check against explicit ligand chemistry and 3D stereo | `enzyrxpair validate --complex-pdb C.pdb --smiles 'CCO' --ligand-chain X --cofactor-resname SAM --cofactor-atom-name CE` (a protein partner: add `--cofactor-resseq 124`) | JSON checks + atom_mapping table; exit 1 on any defect; cofactor distances are informational |
| `run` | Map, then build/validate only with `--build-yaml` | `enzyrxpair run -r 'CCO>>CC=O' --protein-fasta P.fa --build-yaml build.yaml --out out/` | `out/{map/mapping.json, build/, validate/, SESSION_LOG.md, REPORT.md}` |
| `cofactor-state` | Turn a cofactor residue into the state given by SMILES (e.g. SAH -> SAM); MCS or `--map crystal_atom,target_index` CSV, matched atoms keep crystal coordinates, missing atoms placed with SMILES stereo | `enzyrxpair cofactor-state --pdb in.pdb --chain A --resseq 402 --resname SAH --smiles 'C[S@@+](CC[C@H](N)C(=O)O)C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O' --out-resname SAM --new-atom-names CE --out sam.pdb` | PDB with the residue renamed; JSON with mapping, added atoms and their closest protein atom (not moved), stereo check; exit 1 on stereo mismatch |
| `check-stereo` | CIP label (rdCIPLabeler) of every SMILES stereocentre vs the 3D residue | `enzyrxpair check-stereo --pdb receptor.pdb --resname SAM --smiles '<SAM SMILES>'` | JSON per residue and centre; exit 1 on any mismatch or unassigned centre |

## Common flag conventions

| Flag | Meaning |
|---|---|
| `--reaction-smiles, -r` | Reaction SMILES (`R>>P` form) |
| `--protein-fasta` | FASTA with one or more sequences (first record is used) |
| `--config` | Backend-agnostic build YAML; `backend:` field selects `af3` / `boltz` unless `--backend` overrides |
| `--out, -o` | Output root |
| `--backend {af3,boltz}` | Override yaml's `backend:` field. `boltz_restr` removed 2026-05-13 |
| `--steps prepare,run,collect` | `predict` only; comma-separated subset, runs in fixed order |
| `--run-config` | AF3 run config YAML (`af3_dir`, `db_dir`, `hmmer_bindir`, preflight). Needed for AF3 `predict --steps run` and for `--launcher` |
| `--launcher run.sh` | `predict` only, AF3 only: bake a hand-runnable bash script (per-job loop, baked AF3 paths) |
| `--mode` | `curate`: `af3` / `apo` / `analogue` / `homologue` / `product` |
| `--ligand` | 3-letter ligand resname; auto-detected when omitted (largest non-protein, non-water, non-static residue) |
| `--pocket-center 'x,y,z'` | apo-mode pocket centre in Å; ignored otherwise |
| `--verify-smiles 'SMILES'` | `curate` only: substruct-match the in-PDB ligand against this canonical SMILES; append `verify_atom_order` block |
| `--reactive-dock` | `build` / `run`: `gauss` / `multiseed` (default) / `tether`. `tether` honors `coupled.bridge_dock.{R,P}` sub-blocks for R/P pair |
| `--gauss-strength` | Gaussian well depth (kcal/mol), `gauss` only. Default 0.5, sign forced negative |
| `--relax / --no-relax` | Post-dock UFF clash relax; default OFF (k=50000 NEB hardcoded in OBabel is destructive on bezA) |
| `--mapper {rxnmapper,slap,mcs,auto}` | `map` / `run`: AAM backend selection |
| `--analyzer {off,atom-flow}` | `map`: post-hoc atom-flow analysis (stationary / migrating / leaving / arriving) |

## Subcommand cross-cutting topics

| Sibling skill | Topic |
|---|---|
| `enzyrxpair-overview` | High-level architecture, dock variants, receptor pool selection |
| `enzyrxpair-receptor-modes` | Detail of `af3 / apo / analogue / homologue / product` semantics, ligand handling per mode, pocket source |
| `enzyrxpair-af3` | AF3 backend detail — YAML config schema, multi-seed collect |
| `enzyrxpair-install` | Conda env, `yhori991` channel, `setuptools<70` quirk, gnina + obabel + meeko |

## Resume semantics

`predict --steps` lets you split the prepare → run → collect chain across
hosts: prepare locally → ship the dir → run on a cluster → bring outputs
back → collect. Each step writes its own subdir under `--out`
(`prepared/`, `runs/`, `receptors/`) so reruns of a single step are
separable. The AF3 Python runner skips only matching successful run records
with a final model; partial output directories are refused. The shell
launcher refuses all populated per-job directories. Preserve failed outputs
and use a fresh output tree for retries.

`build` keys idempotency on `<out>/final_candidate_<state>_complex.pdb`
existence; if both R and P final candidates are present, it short-circuits.
