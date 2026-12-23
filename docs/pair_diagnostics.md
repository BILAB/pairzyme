# Pair Diagnostics

These commands compare or generate R/P geometries for review. Their outputs are diagnostics, not MD inputs.

| Command | Use |
|---|---|
| `pair-prepare` | Runs `build` for every receptor of a pool and every search (`multiseed`, `tether`) and writes the poses that `pair-search` reads. |
| `pair-search` | Ranks pairs of independently docked R and P poses. |
| `build-rp` | Generates a P geometry from a docked R complex by a minimum-perturbation projection. |
| `project-curated` | Applies a curated mechanism spec (bonds to form, bonds to break, atoms to drop or rename) to project R to P. |
| `validate-oracle` | Compares an R/P candidate with a QM/MM reference for one elementary step (reactive-block RMSD and reaction-centre distance errors). |

## `pair-search`

`pair-search` preserves native R/P components, atom identities and supplied connection records, transforming every P atom into R's frame. Ranking requires a complete, one-to-one correspondence between ligand heavy atoms. Reactive scoring requires uniquely resolved PDB names through `bond_changes_named` or `--bond-atoms`; numeric atom-map indices alone do not establish a PDB correspondence.

When every native atom corresponds uniquely, the separate `R_diagnostic.pdb` and `P_diagnostic.pdb` files contain R records with corresponding endpoint coordinates. Otherwise only this diagnostic is omitted, with a recorded reason. Earlier diagnostic attempts are archived. The native P remains the product output; product chemistry is unassessed and `accepted_for_md` is false.

Pair scores compare pose geometry. Their default weights are RMSD 1.0, reactive deviation 1.0, and clash 0.0, with distance targets of 2.9 Å for R and 1.52 Å for P. These are generic diagnostic targets, not reaction-specific NAC criteria. Changes in ligand heavy-atom count, or atom names without an authoritative correspondence, cause an explicit failure. Hydrogen-only differences permit heavy-atom ranking but prevent the full-topology diagnostic.

## Projections: `build-rp` and `project-curated`

`build-rp` and `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use. `project-curated` is the manual path for reactions the automatic mapping refuses (multi-step reactions, multi-fragment byproducts); the caller is responsible for its chemical validity. The [`pairzyme-reaction-mapping`](../skills/pairzyme-reaction-mapping/SKILL.md) skill describes how an agent judges the mapping when no QM/MM reference exists.
