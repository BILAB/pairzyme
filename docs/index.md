# PairZyme Documentation

[README](../README.md) | [日本語](index.ja.md)

<img src="figures/pairzyme-overview.svg" alt="PairZyme workflow" width="100%">

PairZyme builds the reactant (R) and product (P) complexes of an enzyme reaction from a reaction SMILES and a protein structure source, validates their chemistry, and packages reviewed complexes for MD in mdflow.

## Getting started

- [Installation](installation.md): Python package, extras, external tools and `preflight`.
- [Workflow](workflow.md): the five stages, the `run` command and its outputs.

## Stages

1. [Atom mapping](atom_mapping.md): `map`, the four mappers and the bond changes.
2. [Structure prediction](structure_prediction.md): `predict` with AF3 or Boltz.
   With known reacting atoms: [Co-folding](cofold.md), `cofold`, the reactant complex from the sequence;
   [Paths of least motion](paths.md), `paths`, the complexes of all states.
3. [Receptor source modes](receptor_modes.md): `curate` from an existing structure.
4. [Docking](docking.md): `build`, R docking, P placement from R, and the settings of the build YAML.
5. [Validation and handoff](validation_and_handoff.md): `validate`, `handoff`, `add-ligand-conect`, cofactor states, MD input and the report templates.

## Diagnostics and reference

- [Pair diagnostics](pair_diagnostics.md): `pair-prepare`, `pair-search`, `build-rp`, `project-curated`, `validate-oracle`.
- [Agent skills](agent_skills.md): installing the bundled skills and loading the repository as a plugin.
- [Limitations](limitations.md)
- [Tests](testing.md): test commands and smoke runs.
