---
name: pairzyme
description: Prepare, compare, and chemically validate enzyme–substrate or reactant/product complex candidates from existing structures, AF3/Boltz predictions, or docking. Use for atom mapping, receptor curation, and a reviewed complex handoff to mdflow; MD execution and trajectory analysis belong to mdflow.
---

# Enzyme reaction complex candidates

Use the installed `pairzyme` CLI and Python package. Preserve the original
structures and expose alternative poses and chemical states for selection.

Before choosing settings or interpreting scores, read
[methods, primary references, and defaults](references/methods_and_defaults.md).

1. Identify the enzyme assembly, source structure/sequence, substrate and
   product SMILES, chemical states, cofactors, metals, waters, and supplied
   mechanism evidence. Keep unresolved chemistry explicit. Do not infer
   mechanism correctness from mapper agreement, confidence, or docking
   rank.
2. Reuse an existing complex when available. Run
   `pairzyme preflight --mode existing` and then read
   [existing structures and docking](references/structures.md). Curating a
   receptor removes ligands and waters under the default policy; inventory
   components before and after curation, and retain the original complex for
   validation.
3. For sequence-only input, read [prediction](references/prediction.md) and
   preflight the selected external backend. Prepare inputs separately from
   expensive execution. Collect only successful prediction outputs. AF3
   prediction, docking, and reaction calculations require their own resources
   and authorization; preparing files does not authorize execution.
   If the reacting atoms are known, `pairzyme paths` builds each state
   (R, intermediates, P) and chooses the combination with the smallest motion
   of the substrate (`docs/paths.md` in the repository). Show the runners-up
   together with path 1: a small motion does not prove the place. Report
   candidates marked `rebuilt`, and set `large_motion` if the mechanism turns
   the substrate around. When only a single-state reactant complex (R alone)
   is needed, `pairzyme solo` predicts it with its cofactors and checks the
   reactive geometry (`docs/solo.md`). Take the reacting atoms from cited
   mechanism evidence and report whether the restrained stage was used. Do not
   continue with a model from `uncertain/` unless the user decides so. An
   accepted model is no evidence for the mechanism.
4. Map the reaction with `pairzyme map`. Prefer a supplied curated
   mapping when supported by the mechanism; inspect forming/breaking bonds
   and symmetric atom identities. Existing specialist skills provide CLI,
   mapping, receptor, and backend details. `build-rp` and `project-curated`
   produce reaction-coordinate projections, not independently relaxed product
   poses.
   `pair-search` preserves native R/P components, identities and supplied
   connection records, transforming all P atoms into R's frame. Require
   complete, unique ligand heavy-atom correspondence before ranking, and
   uniquely resolved native names for reactive scoring (`bond_changes_named`
   or `--bond-atoms`); numeric atom-map indices alone are insufficient.
   A separate `R_diagnostic.pdb`/`P_diagnostic.pdb` common-R-topology projection
   is emitted only when every native atom corresponds uniquely. Otherwise
   omit only this diagnostic and record the reason. Keep native P as the
   product output. Every export remains chemically unassessed and is not
   accepted for MD.
5. Validate every candidate against its own chemical state. `validate` requires
   explicit PDB CONECT bond orders and a dedicated ligand chain; it rejects
   missing/extra atoms, mismatched bonds/charges/stereo, and severe clashes.
   Supply authoritative bond information from the source SDF/CCD when absent;
   never manufacture it by copying the desired graph onto an incompatible pose.
   Report failures without relaxing the criteria. The closest-distance probe
   is informational and does not establish a near-attack conformation (NAC).
   For a reaction with more than one molecule on either side, list every
   molecule of each state in the build YAML; `run` and `handoff --components`
   then check each one in its own residue. Do not accept a state whose
   molecules were not all checked.
6. Use [the handoff contract](references/handoff.md) to run `pairzyme handoff`.
   Review protein completeness, cofactors that do not react, protonation,
   metal/water placement, and atom identities, which the validator does not
   check. Show all candidates in the [HTML report template](assets/report-template.html),
   with its [editable Markdown outline](assets/report-template.md).
   Cite the primary papers for methods used. Record effective settings,
   overrides, and their reasons; cite a source for the chemical system when
   defining a catalytic/NAC criterion, or report it as unassessed.
   Deliver the chosen complex, mapping, and provenance to `mdflow` only
   after user selection, through `pairzyme mdflow-input` (charge state,
   hydrogens, cited metals/waters, `system.yaml`; see the handoff contract).
   Stop before MD or trajectory analysis.

Run `pairzyme --help` and the relevant subcommand's `--help` for installed
flags. Read only the reference needed for the chosen route. Missing external
tools block only the route that requires them, not the reuse of an existing
structure.
