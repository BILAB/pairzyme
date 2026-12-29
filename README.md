# PairZyme

[![License](https://img.shields.io/github/license/BILAB/pairzyme)](https://github.com/BILAB/pairzyme/blob/main/LICENSE) [![Release](https://img.shields.io/github/v/release/BILAB/pairzyme)](https://github.com/BILAB/pairzyme/releases/latest) [![CI](https://img.shields.io/github/actions/workflow/status/BILAB/pairzyme/ci.yml?branch=main)](https://github.com/BILAB/pairzyme/actions/workflows/ci.yml)

English | [日本語](README.ja.md)

**PairZyme** (`pairzyme`) builds **reactant (R)**, **intermediate (IM)**, and **product (P)** enzyme-complex candidates from a protein sequence with per-state reacting atoms (`paths` / `cofold`) or from a structure and reaction SMILES (`run`), validates ligand chemistry, and prepares inputs for MD in [mdflow](https://github.com/BILAB/mdflow).

<img src="docs/figures/overview.svg" alt="PairZyme workflow. A (From sequence and reacting atoms): reaction.yaml feeds pairzyme paths (Boltz-2 and gnina per state, least-motion path selection, writing path1/ to path8/) or pairzyme cofold (free Boltz-2 first, restrained fallback if none fits, spread ≤ 1.0 Å, writing complex_R.pdb). B (From structure and reaction SMILES): predict or curate prepares receptor.pdb and pocket.json in 5 source modes, then pairzyme run chains map, build (dock R, place P from R), and validate. C (Validation and handoff): validate checks bonds, valence, stereo, and clashes (≤ 2.0 Å, metal–donor ≤ 1.7 Å; rejected exits 1), handoff marks passing complexes candidate_for_review, and mdflow-input writes system.yaml for mdflow." width="840">

## Quick start

### 1. Install

Requirements: Python 3.11 or newer with RDKit and, for docking, Open Babel (both from `conda-forge`). External executables (`gnina`, AF3, Boltz-2 / `boltz_restr`) and databases are installed separately; see [Installation](docs/installation.md).

```bash
conda create -n pairzyme -c conda-forge python=3.11 pip rdkit openbabel
conda activate pairzyme
pip install -e .                       # validation and MCS atom mapping
pip install -e '.[docking,mapping]'    # Meeko for gnina docking, RXNMapper for mapping
pairzyme preflight --mode existing                     # or --mode docking
pairzyme preflight --mode af3 --run-config af3.yaml    # AF3 runner, models, databases
```

### 2. Verify with atom mapping

Run a self-contained mapping check with no external binaries:

```bash
pairzyme map -r 'CCO>>CC=O' --mapper mcs
```

### 3. Choose your route

| Starting point | Command | Guide |
|---|---|---|
| Sequence + known reacting atoms (all states: R, IM, P) | `pairzyme paths` | [Paths of least motion](docs/paths.md) |
| Sequence + known reacting atoms (reactant R only) | `pairzyme cofold` | [Co-folding](docs/cofold.md) |
| Existing PDB/CIF (crystal, AF3, Boltz, homologue, product) | `curate` → `run` | [Receptor source modes](docs/receptor_modes.md), [Docking](docs/docking.md) |
| Sequence with AF3 or Boltz prediction before docking | `predict` → `run` | [Structure prediction](docs/structure_prediction.md), [Workflow](docs/workflow.md) |
| Validate a complex and prepare mdflow inputs | `validate` → `handoff` → `mdflow-input` | [Validation and handoff](docs/validation_and_handoff.md) |

With a prepared receptor and build YAML, `run` executes atom mapping, R docking, P placement from R, and validation in one command:

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

## Features

- Build complexes across all reaction states (R, intermediates, P) from restrained Boltz-2 models and gnina poses, choosing the path of least substrate motion with diverse runners-up ([Paths of least motion](docs/paths.md)).
- Predict the reactant complex from sequence with Boltz-2 and accept the chosen model only when reactive geometry holds and its median pocket-aligned substrate RMSD to the other free models is at most 1.0 Å ([Co-folding](docs/cofold.md)).
- Map reactant and product atoms with RXNMapper (default), SLAP, maximum common edge subgraph (`mcs`), or a multi-mapper vote (`auto`) ([Atom mapping](docs/atom_mapping.md)).
- Prepare receptors and pockets from AF3/Boltz predictions ([Structure prediction](docs/structure_prediction.md)) or from existing PDB/CIF files across five source modes ([Receptor source modes](docs/receptor_modes.md)).
- Dock R with gnina and place P on the mapped R atoms rather than re-docking P (`tether` docks states independently), supporting single- and multi-molecule states, cofactors, waters, and reacting protein residues ([Docking](docs/docking.md)).
- Check bond lengths and clashes, compare ligand valence and 3D stereochemistry against explicit SMILES, package candidates for review (`handoff`), and write `mdflow` inputs and restraints ([Validation and handoff](docs/validation_and_handoff.md)).
- Compare independently docked R/P poses, project R onto reaction coordinates, or compare against QM/MM references ([Pair diagnostics](docs/pair_diagnostics.md)).
- Drive the workflow from AI coding agents with the bundled skills ([Agent skills](docs/agent_skills.md)).

All documentation pages are listed in [docs/index.md](docs/index.md).

## CLI subcommands

| Subcommand | Role | Guide |
|---|---|---|
| `paths` | Build all states (R, IM, P) with Boltz-2 and gnina and select least-motion paths | [paths](docs/paths.md) |
| `cofold` | Predict the reactant complex with Boltz-2 and check reactive geometry and ensemble agreement | [co-folding](docs/cofold.md) |
| `run` | Run `map` → `build` → `validate` in one command | [workflow](docs/workflow.md) |
| `map` | Atom mapping and bond changes from a reaction SMILES | [atom mapping](docs/atom_mapping.md) |
| `predict` | AF3 / Boltz prediction (`prepare` → `run` → `collect`) | [structure prediction](docs/structure_prediction.md) |
| `curate` | Prepare `receptor.pdb`, `stripped.pdb`, and `pocket.json` (`af3 / apo / analogue / homologue / product`) | [receptor modes](docs/receptor_modes.md) |
| `build` | Dock R and place P from a build YAML (single- or multi-molecule states) | [docking](docs/docking.md) |
| `select-pose` | Filter multiseed poses by reactive distance and attack angle and write one complex | [docking](docs/docking.md) |
| `validate` | Check ligand bond lengths, valence, 3D stereo, and clashes (`CHAIN:RESSEQ`) | [validation and handoff](docs/validation_and_handoff.md) |
| `handoff` | Package a validated complex with mapping, hashes, and sources for review | [validation and handoff](docs/validation_and_handoff.md) |
| `mdflow-input` | Write `complex_md.pdb` and `system.yaml`, and generate component parameters with `--parameterize` | [validation and handoff](docs/validation_and_handoff.md) |
| `mdflow-restraints` | Map requested restraint atoms to topology residue numbers and update `restraints.distance` in `system.yaml` | [validation and handoff](docs/validation_and_handoff.md) |
| `add-ligand-conect` | Write explicit ligand CONECT bond orders and formal charges from SMILES | [validation and handoff](docs/validation_and_handoff.md) |
| `cofactor-state` / `check-stereo` | Convert a cofactor residue to a target SMILES state or verify 3D stereochemistry | [validation and handoff](docs/validation_and_handoff.md) |
| `preflight` | Check Python dependencies, external tools, and AF3 configuration | [installation](docs/installation.md) |
| `pair-prepare` / `pair-search` | Build pose pools and rank diagnostic R/P pairs | [pair diagnostics](docs/pair_diagnostics.md) |
| `build-rp` / `project-curated` | Generate a diagnostic P structure from R along a reaction coordinate | [pair diagnostics](docs/pair_diagnostics.md) |
| `validate-oracle` | Compare a candidate R/P pair with a QM/MM reference | [pair diagnostics](docs/pair_diagnostics.md) |

Run `pairzyme <subcommand> --help` for full option lists.

## Agent skills

`skills/` ships Agent Skills for running `pairzyme` from Claude Code or Codex, starting at [`skills/pairzyme/SKILL.md`](skills/pairzyme/SKILL.md). Copy the skill folders to `~/.claude/skills/` or `~/.agents/skills/`, or load the repository directly with `claude --plugin-dir .`. Details: [docs/agent_skills.md](docs/agent_skills.md).

## License

MIT.
