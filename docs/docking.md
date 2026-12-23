# Docking: R in the Pocket, P from R

`enzyrxpair build --config build.yaml --out out/` builds the R/P pair from a coupled-mode build YAML. The YAML names the receptor (one shared receptor, a pool of receptors, or one receptor per state), the pocket, the ligand SDF of each state, and the atom map.

1. **R is docked.** gnina docks the seed state R in the pocket box.
2. **P is placed from R.** For each top R pose, a P conformer is rigidly superposed (Kabsch) onto the R pose through the mapped common atoms, and the other atoms are relaxed with UFF while the mapped heavy atoms stay fixed. RDKit constrained embedding is used only when no atom pairs are available.
3. **P is scored, not docked again.** gnina scores the placed P pose with `--score_only`, so P stays in the same sub-pocket as R.
4. **Complexes are merged.** Each pose is written as `<out>/complex_<state>_top<i>.pdb`, and the selected pair as `<out>/final_candidate_<state>_complex.pdb`.

Validate every endpoint against its own chemical state before downstream use ([Validation and handoff](validation_and_handoff.md)).

A state given as one SDF is built this way. If the reaction has more than one molecule on either side, list them all, as below.

## States with several molecules

Give each state as a list that names every molecule of the mapped reaction SMILES. This prenyl transfer docks the acceptor next to a dimethylallyl diphosphate that is already in the receptor:

```yaml
case: prenyl_transfer
receptor: receptor.pdb
pocket_json: pocket.json
states:
  R: [acceptor.sdf, "receptor:L:339"]                       # chain L, residue 339 of the receptor
  P: [product.sdf, {residue: "L:339", resname: PPI}]        # the diphosphate keeps that residue
maps:
  - {sides: [R, P], path: mapping.json}
coupled:
  cpu: 8
  assembly: {n_seeds: 10, keep: 5}
```

An entry is an SDF file, `receptor:CHAIN:RESSEQ` for a molecule that is already in the receptor (add the insertion code, if any: `A:52A`), or a mapping with `sdf`, `residue` and `resname`. Copies of the same molecule are taken in the order of the mapped SMILES. The build stops if a molecule is missing or left over, if the reaction is not balanced, or if a molecule to dock is already in the receptor. Metal ions and cofactors that do not react stay in the receptor and are not listed.

The mapped SMILES sets the charge and hydrogens of every molecule. If the receptor file records others for a residue, `receptor_state_changes` in `summary.json` lists both. With one receptor per state (`receptors:`), superpose them first.

1. **R is assembled.** Molecules in the receptor keep their place. The others are docked in the order of the list, each next to those placed before it. A pose is kept if every pair of atoms that will be bonded between two molecules is within `nac_threshold_aa`; the build stops if molecules that are all in the receptor are farther apart. Poses are ranked by affinity plus the deviation of those distances from `nac_target_aa`.
2. **P is relaxed from R.** Conformers of the P molecules are fitted to the R positions of the same atoms and relaxed together (UFF without electrostatics). The new bonds close while the other atoms are held near their R positions, away from the pocket and at their metals.
3. **Every molecule is checked** against its SMILES and for clashes. Pairs with a failed check are listed in `summary.json` but not selected.

`components.json` lists the residue, SMILES and atom names of every molecule in both states, with the map number of each atom.

A protein residue can react as well. List it in both states and write its part of the mapped SMILES from N to C=O, e.g. `N[C@@H](CC(=O)[O-])C=O` for Asp. If two of its atoms are equivalent, such as the oxygens of a carboxylate, both are tried.

| `coupled.assembly` key | Default | Meaning |
|---|---|---|
| `n_seeds` | 10 | gnina runs per docked molecule and starting arrangement |
| `keep` | 5 | Arrangements kept after each docked molecule, and pairs written |
| `nac_threshold_aa` | 5.0 | Largest distance (Å) of two atoms that will be bonded |
| `nac_target_aa` | 3.0 | Distance (Å) without a penalty in the score |
| `nac_score_weight` | 1.0 | Penalty in kcal/mol per Å from the target |
| `n_conformers` | 30 | Starting conformers per P molecule |
| `contacts` | none | More pairs of map numbers to bring together, `[[9, 55]]`. Use it for hydride and proton transfer, where no bond between heavy atoms changes |
| `angles` | none | `[[attacking, central, leaving, minimum in degrees]]` by map number, e.g. for an in-line displacement |

The angle between each new bond and the bond that breaks at the same atom is reported for every pair, and it filters poses only when `angles` is set. A ring closure inside one molecule counts in the score but not in the distance limit. If a molecule in the receptor is closer than 2.0 Å to another atom, it is moved off before docking; `receptor_contact_relief` in `summary.json` gives the distance.

## NAC enforcement variants (`--reactive-dock`)

A near-attack conformation (NAC) puts the reactive atoms close enough to react. For states given as one SDF, `--reactive-dock` selects how docking favours it; exactly one variant is active.

| Variant | Mechanism |
|---|---|
| `multiseed` (default) | Multi-seed gnina + configured distance filter + rerank; validate candidates independently. |
| `gauss` | gnina `--user_grid` Gaussian potential bias on the reactive atom. |
| `tether` | Bridge-bond dummy-SMILES embed + stereo enum + split + post-dock bridge removal + RDKit UFF re-relax. R/P pair supported via `coupled.bridge_dock.{R,P}` sub-blocks (different cofactor SDF + bridge atom indices per state). |

`--gauss-strength` sets the Gaussian well depth for `gauss`. `--relax` turns on a UFF clash relax of the final complexes (off by default).
