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

Pair scores compare pose geometry. Their default weights are RMSD 1.0, reactive deviation 1.0, and clash 0.0, with targets of 2.9 Å for the unbonded state and 1.52 Å for the bonded state. Set `kind` to `forming` or `breaking` in `bond_changes_named`. In `--bond-atoms`, use `breaking=RES/ATOM-RES/ATOM` for a breaking bond. Unlabelled pairs are forming. A nonzero `--w-clash` includes the ligand–receptor clash counts from both poses. These are generic diagnostic targets, not reaction-specific NAC criteria. Changes in ligand heavy-atom count, or atom names without an authoritative correspondence, cause an explicit failure. Hydrogen-only differences permit heavy-atom ranking but prevent the full-topology diagnostic.

## Projections: `build-rp` and `project-curated`

`build-rp` and `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use. `project-curated` is the manual path for reactions the automatic mapping refuses (multi-step reactions, multi-fragment byproducts); the caller is responsible for its chemical validity. The [`pairzyme-reaction-mapping`](../skills/pairzyme-reaction-mapping/SKILL.md) skill describes how an agent judges the mapping when no QM/MM reference exists.

`build-rp` checks that the reactant and product SDFs match the mapped molecules. It checks the distance of each projected forming bond within 0.1 Å. With `--metal-spec`, each metal is placed at the centroid of its listed donors.

`build-rp` finds the atoms of the map in the docked complex by connectivity. Atoms with the same connectivity but another role, such as the O of C=O and C–OH, are told apart by CONECT bond orders, hydrogens or bond lengths. If the file does not decide, the command stops and names the atoms; write the bond orders with `add-ligand-conect`. If the reference (`--oracle-a`) holds several residues with the name of the ligand, the docked ligand is compared with the one of the same chain, number and insertion code.

In a `project-curated` spec, use `CHAIN:RESSEQ` with the insertion code when present, for example `A:42B`. A unique residue name also works. The command updates retained connection records when atoms are renamed and removes connections to dropped atoms.

## QM/MM Reference Comparison

Repeat `--reactive-residue CHAIN:RESSEQ` for participating protein or water residues. A water oxygen that forms or breaks a bond to a non-water atom in the references is included automatically. If equivalent residues have different identifiers, use `--residue-map REFERENCE=CANDIDATE` with `CHAIN:RESSEQ` on each side. The command reports extra candidate heavy atoms and rejects incomplete comparisons.
