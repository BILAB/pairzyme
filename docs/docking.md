# Docking: R in the Pocket, P from R

`enzyrxpair build --config build.yaml --out out/` builds the R/P pair from a coupled-mode build YAML. The YAML names the receptor (one shared receptor, a pool of receptors, or one receptor per state), the pocket, the ligand SDF of each state, and the atom map.

1. **R is docked.** gnina docks the seed state R in the pocket box.
2. **P is placed from R.** For each top R pose, a P conformer is rigidly superposed (Kabsch) onto the R pose through the mapped common atoms, and the other atoms are relaxed with UFF while the mapped heavy atoms stay fixed. RDKit constrained embedding is used only when no atom pairs are available.
3. **P is scored, not docked again.** gnina scores the placed P pose with `--score_only`, so P stays in the same sub-pocket as R.
4. **Complexes are merged.** Each pose is written as `<out>/complex_<state>_top<i>.pdb`, and the selected pair as `<out>/final_candidate_<state>_complex.pdb`.

Validate every endpoint against its own chemical state before downstream use ([Validation and handoff](validation_and_handoff.md)).

## NAC enforcement variants (`--reactive-dock`)

A near-attack conformation (NAC) puts the reactive atoms close enough to react. `--reactive-dock` selects how docking favours it; exactly one variant is active.

| Variant | Mechanism |
|---|---|
| `multiseed` (default) | Multi-seed gnina + configured distance filter + rerank; validate candidates independently. |
| `gauss` | gnina `--user_grid` Gaussian potential bias on the reactive atom. |
| `tether` | Bridge-bond dummy-SMILES embed + stereo enum + split + post-dock bridge removal + RDKit UFF re-relax. R/P pair supported via `coupled.bridge_dock.{R,P}` sub-blocks (different cofactor SDF + bridge atom indices per state). |

`--gauss-strength` sets the Gaussian well depth for `gauss`. `--relax` turns on a UFF clash relax of the final complexes (off by default).
