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

`pair-search` preserves native R/P components, atom identities and supplied connection records, transforming every P atom into R's frame.

- **Correspondence.** Ranking requires a complete one-to-one correspondence between ligand heavy atoms. Changes in heavy-atom count, or atom names without an authoritative correspondence, cause an explicit failure. Hydrogen-only differences allow heavy-atom ranking but prevent the full-topology diagnostic.
- **Reactive scoring.** Reactive terms require uniquely resolved PDB names through `bond_changes_named` or `--bond-atoms`; numeric atom-map indices alone do not establish a PDB correspondence. Set `kind` to `forming` or `breaking` in `bond_changes_named` (or `breaking=RES/ATOM-RES/ATOM` in `--bond-atoms`; unlabelled pairs are forming).
- **Weights and targets.** Default weights are RMSD `1.0`, reactive deviation `1.0`, and clash `0.0` (a nonzero `--w-clash` adds ligand–receptor clash counts from both poses). Default distance targets are `2.9 Å` (unbonded) and `1.52 Å` (bonded). These are generic diagnostic targets, not reaction-specific NAC criteria.
- **Diagnostic files.** When every native atom corresponds uniquely, `R_diagnostic.pdb` and `P_diagnostic.pdb` reuse R's atom and connectivity records with R and transformed P coordinates, respectively; otherwise this diagnostic is omitted with a recorded reason. Earlier diagnostic attempts are archived. The native P remains the product output, with product chemistry unassessed and `accepted_for_md` set to `false`.

## Projections: `build-rp` and `project-curated`

`build-rp` and `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use. `project-curated` is the manual path for reactions the automatic mapping refuses (multi-step reactions, multi-fragment byproducts); the caller is responsible for its chemical validity. The [`pairzyme-reaction-mapping`](../skills/pairzyme-reaction-mapping/SKILL.md) skill describes how an agent judges the mapping when no QM/MM reference exists.

- **`build-rp`** checks that the reactant and product SDFs match the mapped molecules and checks that each projected forming-bond distance is within `0.1 Å` of its target. With `--metal-spec`, each metal is placed at the centroid of its listed donors.
- **Atom resolution in `build-rp`.** Mapped atoms in the docked complex are located by connectivity; atoms with identical connectivity (such as C=O and C–OH oxygens) are distinguished by CONECT bond orders, hydrogens or bond lengths. If those data do not resolve the assignment, the command stops and names the ambiguous atoms (write bond orders with `add-ligand-conect`). When `--oracle-a` contains multiple residues with the ligand name, the docked ligand is compared with the one matching chain, number and insertion code.
- **`project-curated`** accepts `CHAIN:RESSEQ` (including insertion codes such as `A:42B`) or a unique residue name in its spec. It updates retained CONECT records when atoms are renamed and removes connections to dropped atoms.

## QM/MM reference comparison (`validate-oracle`)

- Repeat `--reactive-residue CHAIN:RESSEQ` for participating protein or water residues.
- A water oxygen that forms or breaks a bond to a non-water atom in the references is included automatically.
- Map differing identifiers with `--residue-map REFERENCE=CANDIDATE` (`CHAIN:RESSEQ` on each side).
- The command reports extra candidate heavy atoms and rejects incomplete comparisons.
