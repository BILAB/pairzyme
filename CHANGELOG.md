# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `mdflow-input` keeps mdflow's restrained NPT (`rest_pr`) and stepwise release (`pre_pr`) when restraints are given.
  Both stages were switched off, so the restraints ended with the equilibration. `restrained_production: false` in the spec
  gives the former behaviour.

## [0.1.0] — 2026-12-24

First release.

- `map`: atom map of a reaction SMILES and the bonds that form and break, with RXNMapper, SLAPMapper, a
  common-subgraph search that needs no model, or map numbers that you give.
- `predict`: complex structures with AF3 or Boltz.
- `curate`: receptor and docking box from a prediction or a crystal structure (apo, with an analogue, a homologue or the
  product).
- `build`: the reactant is docked with gnina, and the product is placed from it through the atom map. Reactions of several
  molecules, with cofactors, waters, leaving groups, metals and reacting protein residues, are built molecule by molecule.
- `validate`: every molecule is compared with its SMILES and checked for clashes.
- `handoff`, `mdflow-input`, `mdflow-restraints`: reviewed complexes as input of [mdflow](https://github.com/BILAB/mdflow).
- `run`: map, build and validate in one command.
- `pair-prepare`, `pair-search`, `build-rp`, `project-curated`, `validate-oracle`: diagnostic comparisons of reactant and
  product geometries.
- Agent skills and plugin manifests for Claude Code and Codex.

[0.1.0]: https://github.com/BILAB/pairzyme/releases/tag/v0.1.0
