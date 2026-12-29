# Docking: R in the Pocket, P from R

<img src="figures/build.svg" alt="pairzyme build in two modes plus reactive-docking options. A (Single-molecule state): gnina docks R, P is placed rigidly on the mapped atoms with non-common atoms relaxed by UFF, and P is scored with gnina --score_only without re-docking. B (Multi-molecule assembly): molecules in the receptor start in place (overlapping molecules moved off contacts first) while remaining molecules dock sequentially (forming pairs ≤ 5.0 Å), P conformers relax together with UFF to close new bonds, and every molecule is checked against its SMILES and for clashes. C (Reactive docking, --reactive-dock): multiseed (30 seeds, NAC ≤ 5.0 Å), gauss (Gaussian attraction via --user_grid), or tether (temporary bond, cut and relax)." width="840">

Choose the mode that matches the reaction:

| Situation | Mode | Section |
|---|---|---|
| One reacting molecule per state | Single-molecule build (`states: {R: ..., P: ...}`) | [States with one molecule](#states-with-one-molecule) |
| Multiple reacting molecules, flexible substrate, or reacting protein residue | Multi-molecule assembly (`states: {R: [...], P: [...]}`) | [States with several molecules](#states-with-several-molecules) |
| Best-scored pose is not reactive | Reactive search (`multiseed` + `select-pose`, `gauss`, `tether`) | [Searches that bring the reacting atoms together](#searches-that-bring-the-reacting-atoms-together) |

`pairzyme build --config build.yaml --out out/` builds the R/P pair from a build YAML:

```yaml
case: methyl_transfer
receptor: receptor/receptor.pdb       # or receptors: {R: ..., P: ...}, or receptors_pool: [...]
pocket_json: receptor/pocket.json     # or pocket_center and pocket_size
states: {R: substrate.sdf, P: product.sdf}
maps:
  - {sides: [R, P], path: mapping.json}
coupled:
  cpu: 8
  multipass: {cofactor_resname: SAM, cofactor_atom_name: CE}
```

Paths are relative to the YAML file. The receptor and pocket come from [`curate`](receptor_modes.md) or [`predict`](structure_prediction.md), the atom map from [`map`](atom_mapping.md).

1. **R is docked.** gnina docks the seed state R in the pocket box.
2. **P is placed from R.** For each kept pose, P is superposed as a rigid body on the R pose through the mapped common atoms, and the other atoms are relaxed with UFF.
3. **P is scored, not docked again.** gnina scores the placed P with `--score_only`, so P stays in the same place as R.
4. **Complexes are written** as `complex_<state>_top<i>.pdb`, the selected pair as `final_candidate_<state>_complex.pdb`. `summary.json` lists the affinities, clashes and the RMSD of the common atoms of every candidate, and `components.json` the residue and atom names of the docked molecules with their map numbers.

Validate every complex against its own chemical state before use ([Validation and handoff](validation_and_handoff.md)).

A state given as one SDF is built this way. P keeps the conformation of its SDF. If the reaction has more than one molecule on either side, or if the molecule is flexible, write the states as lists, as below.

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

An entry is an SDF file, `receptor:CHAIN:RESSEQ` for a molecule that is already in the receptor (add the insertion code, if any: `A:52A`), or a mapping with `sdf`, `residue` and `resname`. Copies of the same molecule are taken in the order of the mapped SMILES. The build stops if a molecule is missing or left over, if the reaction is not balanced, or if a molecule to dock is already in the pocket (water excepted). Metal ions and cofactors that do not react stay in the receptor and are not listed. Coordination of a listed molecule to a metal, if the receptor records it, is written as LINK in both states.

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

## States with one molecule

### Receptor and docking

| `coupled` key | Default | Meaning |
|---|---|---|
| `seed_state` | first state | State that is docked |
| `top_seed` | 5 | Poses of the seed state that are kept; each gives one candidate |
| `num_modes`, `exhaustiveness`, `cpu`, `seed` | 50, 8, 4, 42 | gnina settings |
| `ligand_resname`, `ligand_chain` | `UNL`, `X` | Name of the ligand; another chain is taken if the receptor uses this one |
| `byproducts` | none | `{state: [file.sdf]}`: molecules that do not react and are not in the receptor file, at their positions |
| `cofactor_from_pdb` | none | `{state: {pdb, resname, smiles}}`: a cofactor taken from a crystal structure of the same protein, superposed on the receptor. It keeps its residue and atom names. `smiles` gives its bond orders and charges |
| `relax` | `false` | Same as `--relax`: UFF relaxation of the ligand and of the side chains within `relax_inner_radius_aa` (8 Å) of it. Backbone, cofactors and metals are fixed, and residues beyond `relax_outer_radius_aa` (12 Å) are left out. Each state is relaxed in its own receptor; P starts from the side chains of R |
| `pose_selector` | `default` | `default` ranks candidates by clashes, RMSD of the common atoms and affinity; `reactive_distance` puts the distances of the reacting atoms first if they differ by more than 1 Å |
| `pool_selector` | `default` | The same for the receptors of `receptors_pool`; `pool_reactive_d_guard` (1.5 Å) is the smallest difference that counts |
| `symmetry_strategy` | `auto` | Equivalent atoms between SMILES and SDF: `auto` picks the closest, `warn` also warns, `fail` stops |

With `receptors:`, one receptor per state, superpose them first.

### Searches that bring the reacting atoms together

The best-scored pose is not always one that can react. Three searches help; the one whose block is in the YAML is used, and `--reactive-dock` chooses if there are several. Without a block, or with `--reactive-dock none`, gnina runs once.

| `--reactive-dock` | Block | Method |
|---|---|---|
| `multiseed` | `multipass` | Several gnina runs. Poses are kept if the reacting atoms are close, and ranked by affinity and distance. |
| `gauss` | `bias_grid` | An attractive potential at the reacting atom of the receptor (gnina `--user_grid`). It acts on every atom of the ligand, so check which atom is close. |
| `tether` | `bridge_dock` | Ligand and cofactor are docked as one molecule, joined by a temporary bond between the reacting atoms. The bond is then removed and both molecules are relaxed in the fixed receptor. |

The atom of the receptor is named by residue name and atom name. If several residues match, for example in two subunits, the build stops; add the residue as `CHAIN:RESSEQ`.

**`multipass`**

| Key | Default | Meaning |
|---|---|---|
| `cofactor_resname`, `cofactor_atom_name` | required | Reacting atom of the receptor, of a cofactor (`SAM`, `CE`) or a protein residue (`ASP`, `OD2`) |
| `cofactor_residue` | none | Its residue, `CHAIN:RESSEQ` |
| `acceptor_smarts` | from the map | Reacting atom of the ligand: the first atom of this SMARTS. Without it, the atom whose bond forms in the atom map. Needed for hydride and proton transfer |
| `n_seeds`, `base_seed` | 30, 1 | Number of gnina runs and the first random seed |
| `nac_threshold_aa` | 5.0 | Largest distance (Å) of the reacting atoms |
| `nac_target_aa`, `nac_score_weight` | 3.0, 1.0 | Distance (Å) without a penalty, and the penalty in kcal/mol per Å |
| `return_top_k` | 3 | Poses kept |
| `cofactor_leaving_atom_name` | none | Leaving atom of the cofactor (`SD` of SAM); the angle leaving – reacting – ligand atom is then recorded |
| `acceptor_leaving_index` | none | The same with the leaving atom on the ligand: its index in `acceptor_smarts` |
| `nac_angle_min_deg` | none | Smallest angle. Distance and angle must hold for the same atom |

**`bias_grid`**

| Key | Default | Meaning |
|---|---|---|
| `target_resname`, `target_atom_name` | required | Atom at the centre of the potential |
| `target_residue` | none | Its residue, `CHAIN:RESSEQ` |
| `well_depth` | 0.5 | Depth in kcal/mol; `--gauss-strength` overrides it |
| `sigma_aa`, `spacing_aa` | 1.5, 0.5 | Width of the Gaussian and grid spacing (Å) |
| `user_grid_lambda` | 0.5 | Weight of the potential in gnina |

**`bridge_dock`** has one block per state. The receptor must not contain the cofactor, because it is docked:

```yaml
coupled:
  bridge_dock:
    R: {cofactor_sdf: SAM.sdf, sub_bridge_idx: 8, cof_bridge_idx: 14}
    P: {cofactor_sdf: SAH.sdf, sub_bridge_idx: 8, cof_bridge_idx: 13}
```

| Key | Default | Meaning |
|---|---|---|
| `cofactor_sdf` | required | The second molecule |
| `sub_bridge_idx`, `cof_bridge_idx` | required | Atoms to join, counted from 0 in the order of the SDF files, hydrogens included |
| `enumerate_stereo`, `max_stereoisomers` | `true`, 8 | The bond makes new stereocentres; every isomer is docked |
| `rank_by` | `nac_distance` | Distance of the reacting atoms after the relaxation, or `gnina_affinity` |
| `cofactor_resname`, `cofactor_chain` | `LGC`, `Y` | Name of the second molecule |
| `num_modes`, `exhaustiveness`, `cpu`, `seed` | as above | gnina settings of this state |

R and P are docked independently with `tether`; `mcs_rmsd_pocket` in `summary.json` tells how far apart their common atoms are.

### Selecting one multiseed pose (`select-pose`)

`pairzyme select-pose` measures every pose from a `multiseed` build (`_multipass/multipass_seed*.pdbqt`) and writes one pose as a receptor complex ready for `validate` and `handoff`:

```bash
pairzyme select-pose \
    --docked out/ --receptor receptor.pdb \
    --receptor-atom SAM:CE --angle-atom SAM:SD \
    --ligand-smarts '[CH1]=[CX3]([CH3])[CH3]' --resname LIG --out selected/
```

- Filters: `--max-distance` (default `5.0` Å), `--min-angle` (default `150`° when `--angle-atom` or `--angle-ligand-index` is given; for an in-line displacement), `--min-clearance` (default `> 2.0` Å for ordinary heavy atoms; metal–donor pairs use `validate`'s `1.7` Å cutoff), and `--max-affinity` (default `0.0` kcal/mol).
- Ranking: `--rank {score,angle,distance,affinity}` (default `score`: affinity + 1 kcal/mol per Å from `3.0` Å), or select an explicit pose with `--pose FILE:SEED:MODE` (`SEED:MODE` if unique; bypasses the filters).
- Outputs: `poses.json`, `selection.json`, and `complex.pdb` when a pose is selected (with hydrogens and SMILES-derived CONECT bond orders). Exits with code 1 if automatic selection finds no passing pose or the chosen pose's stereochemistry differs from the docked SMILES.
