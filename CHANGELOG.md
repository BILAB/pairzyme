# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `mdflow-input` keeps mdflow's restrained NPT (`rest_pr`) and stepwise release (`pre_pr`) when restraints are given.
  Both stages were switched off, so the restraints ended with the equilibration. `restrained_production: false` in the spec
  gives the former behaviour. The production run itself is never restrained.
- `mdflow-input` with `charge_method: bcc` uses GAFF instead of GAFF2, and stops if components need both.
- `mdflow-input` no longer writes `replicas: 1`; mdflow's default of 3 independent runs applies.
- `mdflow-input` stops at unknown keys of the spec.
- `mdflow-input` writes `mmpbsa.ligand_mask` if the complex has one molecule besides ions and water, and otherwise says that
  it must be set.

### Fixed

- `mdflow-input` keeps the hydrogens of a component on their atoms. They could move to an equivalent atom, such as the other
  oxygen of an acid. If the structure does not show where a proton is, the command stops.
- `mdflow-input` accepts diphosphates in dictionary geometry and SMILES with a written hydrogen (`[H]/N=C`), and no longer
  reports a wrong phosphorus centre for correct crystal cofactors.
- `mdflow-input` gives hydrogens the names of a supplied prep file, and stops if the file describes another state.
- `mdflow-input` writes a TER at chain breaks, which became long bonds, and accepts complete chains whose numbers skip.
- `mdflow-input` accepts ACE and NME caps in HETATM records.
- `mdflow-input` takes the charge of an ion from its SMILES. The residue name decided before, so `[Fe+2]` could become Fe³⁺.
- `mdflow-input` keeps the protonation states that the hydrogens of the protein show, sets His and Cys on a metal, and lists
  the states.
- `mdflow-input` writes salt ions and water after the ligand; mdflow stopped after the minimisation otherwise.
- Lists under `mdflow:` are added to the generated ones, and `mdflow-restraints` keeps restraints that are already there.
- `mdflow-restraints` finds the right copy of a residue if several have the same names.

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
