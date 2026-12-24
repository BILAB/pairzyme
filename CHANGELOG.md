# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- `mdflow-input` keeps mdflow's restrained NPT (`rest_pr`) and stepwise release (`pre_pr`) when restraints are given.
  Both stages were switched off, so the restraints ended with the equilibration. `restrained_production: false` in the spec
  gives the former behaviour.
- `validate` and `handoff` take the limits of a bond length from the covalent radii of its two elements, instead of
  0.9–2.0 Å for all. S–S, C–I, C–Br, P–S and S–H bonds of normal length pass now, and a C–C bond of 1.8 Å fails.
- `select-pose` uses the attack angle as a limit (`--min-angle`, 165° by default when an angle is measured) and ranks the
  remaining poses by affinity and distance (`--rank score`, the new default). It ranked by the angle alone.
- `curate` keeps every component but the ligand and water, and lists them. It removed cofactors whose name was not on a
  list. If the structure holds several molecules, `--ligand` (`--ligand-resname` of `predict`) is required; the largest one
  was taken as the ligand. Additives leave with `--drop-resname`.
- `curate --mode apo` requires `--pocket-center`. Without it, a 20 Å box was put at the centre of mass of the protein.

### Fixed

- `select-pose` measures distance and angle for each equivalent atom of the ligand. It took the closest atom and reported a
  wrong angle when another one is in line.
- `add-ligand-conect` matches molecules with S–H, P–H, Se–H and silicon, and molecules with many equal end atoms such as
  inositol hexaphosphate, which stopped with a false hydrogen count.
- `validate` accepts a ring with N and NH, such as imidazole, for every order of its atoms.
- `cofactor-state` places new atoms where they have room among all other heavy atoms and reports the closest metal, ligand
  or water. It looked at the protein only and could put a phosphate on a metal ion. A clash gives exit code 1.
- `check-stereo`, `cofactor-state` and `add-ligand-conect` accept crystal cofactors whose SMILES names a configuration of a
  phosphodiester P. Atoms with the same connectivity are told apart by hydrogens and bond lengths; `check-stereo` could
  give either answer, depending on the order of the atoms.
- `curate` carries the bond orders of an mmCIF component table into the receptor, so `--verify-smiles` works for mmCIF.
- `curate`, `add-ligand-conect`, `validate`, `cofactor-state`, `check-stereo` and `select-pose` read and write atom serials
  above 99999 (hybrid-36).
- `handoff` compares the bond orders and charge of each mapped atom. Exchanged map numbers of C=O and C–OH passed before.
- The clash check of a reacting protein residue exempts only the atoms bonded to it, at the distance of a bond. An atom of
  a neighbouring residue at 0.2 Å passed before.
- `build-rp` finds C=O and C–OH, and other atoms with the same connectivity, for every order of the PDB rows. It took the
  first match. If the reference holds several copies of a ligand, a bond to the wrong copy is rejected.
- `map --mapper given` keeps the number of a proton when other atoms have none, and checks it like the other numbers.
- `map --mapper mcs` reports `[H+]` that becomes part of a molecule as hydrogen. It was reported as a missing heavy atom,
  with confidence 0.
- `build` with one receptor per state compares every chain that both files hold. A displaced subunit passed before if any
  other chain was in place.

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
