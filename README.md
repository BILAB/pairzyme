# PairZyme: Reactant and Product Enzyme Complexes from a Reaction SMILES

[Documentation](docs/index.md) | [日本語](README.ja.md)

<img src="docs/figures/overview.svg" alt="PairZyme workflow. A (From sequence and reacting atoms): reaction.yaml feeds pairzyme paths (Boltz-2 and gnina per state, least-motion path selection, writing path1/ to path8/) or pairzyme cofold (free then restrained Boltz-2, spread ≤ 1.0 Å, writing complex_R.pdb). B (From structure and reaction SMILES, pairzyme run): map maps reaction SMILES, predict or curate prepares receptor.pdb and pocket.json in 5 source modes, and build docks R and places P from R. C (Validation and handoff): validate checks bonds, valence, stereo, and clashes (no clash ≤ 2.0 Å; rejected exits 1), handoff writes candidate_for_review, and mdflow-input writes system.yaml for mdflow." width="840">

`pairzyme` is a Python CLI that builds the **reactant (R)** and **product (P)** complexes of an enzyme reaction from a **reaction SMILES** and a protein structure source, checks their chemistry, and hands the reviewed complexes to mdflow for MD.

You can build and check an R/P pair with a **single command**:

```bash
pairzyme run -r 'CCO>>CC=O' --build-yaml build.yaml --out out_dir/
```

Starting from the reaction SMILES and a build YAML that names the receptor, pocket and ligand SDF of each state, the command runs:

**Atom mapping → R docking in the pocket → P placement from R → Validation**

Results go to `out_dir/` (`map/mapping.json`, `build/`, `validate/`, `REPORT.md`). `pairzyme handoff` then packages a passing complex for review; MD itself runs in mdflow.

## Features

- Map the atoms of the reaction with RXNMapper (default), SLAP or a common-substructure search, or a vote across them, and list the bonds that break and form ([Atom mapping](docs/atom_mapping.md)).
- Get the receptor and pocket from an AF3 or Boltz prediction ([Structure prediction](docs/structure_prediction.md)) or from an existing structure in five source modes ([Receptor source modes](docs/receptor_modes.md)).
- Predict R from the sequence with Boltz-2 and accept it only if the reacting atoms are in place ([Co-folding](docs/cofold.md)).
- Build every state (R, intermediates, P) on its own and choose the combination along which the substrate moves least, with runners-up ([Paths of least motion](docs/paths.md)).
- Dock R with gnina, then place P from the R positions of the same atoms instead of docking it again ([Docking](docs/docking.md)).
- Build reactions of several molecules: co-substrates, cofactors, waters, leaving groups and reacting protein residues ([States with several molecules](docs/docking.md#states-with-several-molecules)).
- Check each complex against its SMILES and package it with its atom mapping and sources for review ([Validation and handoff](docs/validation_and_handoff.md)).
- Compare independently docked R and P poses, or project R onto a reaction coordinate, as diagnostics ([Pair diagnostics](docs/pair_diagnostics.md)).
- Let AI agents run the workflow with the bundled skills ([Agent skills](#agent-skills)).

## Installation

Requirements: Python 3.11 or newer with RDKit and, for docking, Open Babel (both from conda-forge). gnina, AF3 or Boltz, model parameters and databases are installed separately.

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit openbabel
conda activate <env_name>
pip install -e .                       # validation and common-substructure mapping
pip install -e '.[docking,mapping]'    # Meeko for docking, RXNMapper for mapping
pairzyme preflight --mode docking    # checks Meeko, gnina and Open Babel
```

Extras, preflight modes and the AF3 configuration: [docs/installation.md](docs/installation.md).

## CLI Subcommands

| Subcommand | Role | Doc |
|---|---|---|
| `run` | map → build → validate in one command | [workflow](docs/workflow.md) |
| `map` | Atom mapping and bond changes from a reaction SMILES | [atom mapping](docs/atom_mapping.md) |
| `predict` | AF3 / Boltz structure prediction: prepare → run → collect | [structure prediction](docs/structure_prediction.md) |
| `cofold` | Reactant complex from the sequence and the reacting atoms with Boltz-2, restrained only if no free model fits | [co-folding](docs/cofold.md) |
| `paths` | Complexes of all states from the sequence and the reacting atoms: Boltz-2 models and docked poses, chosen as the path of least motion | [paths](docs/paths.md) |
| `curate` | Receptor and pocket from an existing structure (`af3 / apo / analogue / homologue / product`) | [receptor modes](docs/receptor_modes.md) |
| `build` | R docking and P placement from a build YAML | [docking](docs/docking.md) |
| `validate` | Chemical and structural checks of one complex, with residue selection by `CHAIN:RESSEQ` | [validation and handoff](docs/validation_and_handoff.md) |
| `handoff` | Review package of one complex before mdflow | [validation and handoff](docs/validation_and_handoff.md) |
| `add-ligand-conect` | Ligand CONECT records written into a PDB | [validation and handoff](docs/validation_and_handoff.md) |
| `preflight` | Dependency checks, including the configured AF3 environment | [installation](docs/installation.md) |
| `pair-prepare` / `pair-search` | Pose pool and diagnostic R/P pairing | [pair diagnostics](docs/pair_diagnostics.md) |
| `build-rp` / `project-curated` | R → P projection onto a reaction coordinate | [pair diagnostics](docs/pair_diagnostics.md) |
| `validate-oracle` | Reaction-centre comparison with a QM/MM reference, including reacting water | [pair diagnostics](docs/pair_diagnostics.md) |

`pairzyme <subcommand> --help` lists every option.

## Documentation

[Documentation index](docs/index.md) · [Workflow](docs/workflow.md) · [Installation](docs/installation.md) · [Limitations](docs/limitations.md) · [Tests](docs/testing.md)

## Agent Skills

`skills/` holds Agent Skills that let an AI coding agent run the `pairzyme` workflow; the entry point is `skills/pairzyme/SKILL.md`. Copy the skill folders into `~/.claude/skills/` for Claude Code or `~/.agents/skills/` for Codex, or load the repository as a local Claude Code plugin with `claude --plugin-dir .`. Details: [docs/agent_skills.md](docs/agent_skills.md).

## Next Step: MD

A complex marked `candidate_for_review` is the input to mdflow, which runs MD and analyses the trajectories.

## License

MIT.
