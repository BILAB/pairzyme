# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `solo` predicts a single-state reactant complex from the sequence and the reacting atoms with Boltz-2. A model fits if it has
  the reactive geometry, the stereochemistry of the SMILES and no clash. If no free model fits, Boltz-2 runs again with
  restraints from RGI-toolkit. The model is accepted if the free models agree with it on the place of the substrate.
- `paths` builds the complex of every state of a reaction from restrained Boltz-2 models and gnina poses, and chooses the
  combination with the smallest sum of substrate shifts, in which every docked pose adds 0.75 Å plus 0.5 Å per kcal/mol
  above the best docked score in that state. It also writes paths through other places. The substrate may be bonded
  to the protein in some of the states.

### Changed

- `mdflow-input` checks the windows of the restraints at the start. Before, a window that mdflow refuses, such as an angle above
  180°, stopped the run only after the charges and the topology were made.
- `mdflow-input` keeps mdflow's restrained NPT (`rest_pr`) and stepwise release (`pre_pr`) when restraints are given.
  Both stages were switched off, so the restraints ended with the equilibration. `restrained_production: false` in the spec
  gives the former behaviour. The production run itself is never restrained.
- `mdflow-input` with `charge_method: bcc` uses GAFF instead of GAFF2, and stops if components need both.
- `mdflow-input` no longer writes `replicas: 1`; mdflow's default of 3 independent runs applies.
- `mdflow-input` stops at unknown keys of the spec.
- `mdflow-input` writes `mmpbsa.ligand_mask` if the complex has one molecule besides ions and water, and otherwise says that
  it must be set.
- `validate` and `handoff` take the limits of a bond length from the covalent radii of its two elements, instead of
  0.9–2.0 Å for all. S–S, C–I, C–Br, P–S and S–H bonds of normal length pass now, and a C–C bond of 1.8 Å fails.
- `select-pose` uses the attack angle as a limit (`--min-angle`; 150° by default when an angle is measured, the widest
  published criterion for an in-line displacement) and ranks the remaining poses by affinity and distance (`--rank score`,
  the new default). It ranked by the angle alone.
- `curate` keeps every component but the ligand and water, and lists them. It removed cofactors whose name was not on a
  list. If the structure holds several molecules, `--ligand` (`--ligand-resname` of `predict`) is required; the largest one
  was taken as the ligand. Additives leave with `--drop-resname`.
- `curate --mode apo` requires `--pocket-center`. Without it, a 20 Å box was put at the centre of mass of the protein.

### Fixed

- The restrained stage of `solo` holds the `bonds` between a ligand and the protein at their length. The overlap term kept
  the two atoms 2.5 Å apart.
- The restrained stage of `solo` and `paths` holds the bond length of two-heavy-atom ligands and rejects models with bonds
  shorter than 0.7 Å. Two-heavy-atom ligands were skipped by conformer restraints and could collapse under distance restraints.
- `paths` resolves tied chain orders in homomultimers by numerical contact distances and the pocket shared across states,
  keeping all states aligned to the same subunit.
- `paths` factors independent local equivalent-atom groups (such as phosphate or carboxylate oxygens) during symmetry
  comparison, replacing the 5,000-permutation truncation with an exact minimum.
- Docking gives the receptor atoms their hydrogen-bond roles before gnina scores it. The receptor had no hydrogens, so the N–H
  groups of the backbone, Lys and Arg were scored as acceptors, not as donors. Standard residues now follow their names (Asp
  and Glu ionised, Lys and Arg protonated) or the hydrogens in the file. The acids of other molecules are ionised unless the
  file has their protons. The scores of 36 poses in nine test enzymes changed by up to 4.0 kcal/mol, and the ranking can
  change with them.
- Docking accepts ligands with a ring of seven or more atoms. Meeko opened the ring with an atom type that gnina cannot
  read, and gnina stopped. The ring now keeps its input conformation.
- `mdflow-input` keeps the hydrogens of a component on their atoms. They could move to an equivalent atom, such as the other
  oxygen of an acid. If the structure does not show where a proton is, the command stops.
- `mdflow-input` accepts diphosphates in dictionary geometry and SMILES with a written hydrogen (`[H]/N=C`), and no longer
  reports a wrong phosphorus centre for correct crystal cofactors.
- `mdflow-input` gives hydrogens the names of a supplied prep file, and stops if the file describes another state.
- `mdflow-input` writes a TER at chain breaks, which became long bonds, and accepts complete chains whose numbers skip.
- `mdflow-input` accepts ACE and NME caps in HETATM records.
- `mdflow-input` takes the charge of an ion from its SMILES. The residue name decided before, so `[Fe+2]` could become Fe³⁺.
- `mdflow-input` keeps the protonation states that the hydrogens of the protein show, sets His and Cys on a metal, and lists
  the states. If hydrogens are missing, the usual state is taken and listed as not shown. The limit of a metal bond
  follows the covalent radii of the elements.
- `mdflow-input` writes salt ions and water after the ligand; mdflow stopped after the minimisation otherwise.
- Lists under `mdflow:` are added to the generated ones, and `mdflow-restraints` keeps restraints that are already there.
- `mdflow-restraints` finds the right copy of a residue if several have the same names, and stops if the prepared PDB has
  other names at the same places.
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
  Aromatic, delocalized and pi bonds are written as single and double bonds.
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
- `run` fails if the build result has no complex or no molecules for the reactant or the product. It passed with one of them.
- `multipass` scores the deviation from `nac_target_aa` in both directions, as documented; the target had no effect on the
  ranking. `pass_rate` counts every pose that gnina returned, also those that are not the ligand.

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
