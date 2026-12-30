# Paths of Least Motion

<img src="figures/paths.svg" alt="pairzyme paths in two phases. A (Per-state candidates and filtering): restrained Boltz-2 (5 seeds per state, RGI-toolkit and ±4% ideal bond restraints for two-heavy-atom ligands), gnina docking (unbiased and pulled, up to 1,000 poses per state), and geometry and clash filtering (inline ≥ 135°, Boltz-2 ligand bond ≥ 0.7 Å, substrate ≥ 2.3 Å, non-substrate ≥ 1.5 Å with warnings for 1.5–2.3 Å). B (Least-motion selection and outputs): shared-pocket chain order, exact factored local-group symmetry, step ≤ 3.0 Å, docked cost +0.75 + 0.5·ΔE (rebuilt fallback when viable candidates exist), and diverse path1/ to path8/ ≥ 2.0 Å apart." width="840">

`pairzyme paths` builds the complex of every state of a reaction, for example reactant (R), intermediate (IM) and product (P), and chooses the combination along which the substrate moves least. Use it if you have the sequence and know which atoms react in each state.

```bash
pairzyme paths --config reaction.yaml --out paths/ --boltz-python /<path>/envs/<boltz_env>/bin/python --threads 16
```

1. **Candidates.** Every state is built on its own. Boltz-2 predicts 5 models with restraints on the reacting atoms. gnina then docks the substrate into each of these models, from which the predicted substrate has been removed. It runs without and with an attraction between the reacting atoms. This gives up to 1,000 poses per state.
2. **Filter.** A candidate stays if its contacts and angles are within the [limits](solo.md#limits), the stereocentres and double bonds match the SMILES, no heavy atom of the substrate is closer than 2.3 Å to another molecule (non-substrate ligands reject below 1.5 Å and warn below 2.3 Å), and the bonds to the protein are formed.
3. **Choice.** All candidates are fitted onto one pocket. The shift of a step is the RMSD of the substrate atoms that both states have. The total of a path is the sum of its shifts plus 0.75 Å and 0.5 Å per kcal/mol above the best docked score in that state for every docked pose, so that Boltz-2 models and better-scoring poses are preferred. The path with the smallest total is chosen from all combinations.
4. **Runners-up.** Up to seven more paths are written. Each passes through a place 2 Å or more away from every better path in at least one state.

A small motion does not show that the substrate is in the right place. Two wrong poses can also lie close to each other, so compare the runners-up, for example by MD or a reaction path calculation. The success rate has not been measured.

## Definition of the reaction

The states share the proteins. Each state has its own ligands, contacts, angles and bonds, with the keys of [Single-state co-folding](solo.md#definition-of-the-reaction).

```yaml
case: feruloyl_esterase
proteins:
  - {key: A, sequence: MSKLVAGH..., first_residue: 1, msa: enzyme.a3m}
states:
  R:                                  # methyl ferulate, not bonded
    substrate: S
    ligands:
      - {key: S, smiles: "[CH3:11][O:14][C:9](=[O:13])/[CH:8]=[CH:7]/[c:1]1[cH:2][cH:3][c:4]([OH:12])[c:5]([O:15][CH3:10])[cH:6]1"}
    contacts:
      - {type: form, a: A:S119@OG, b: S@9}
    angles:
      - {type: carbonyl, a: A:S119@OG, b: S@9, c: S@13}
  IM:                                 # acyl-enzyme, bonded to Ser119
    substrate: S
    ligands:
      - {key: S, smiles: "[C:9](=[O:13])/[CH:8]=[CH:7]/[c:1]1[cH:2][cH:3][c:4]([OH:12])[c:5]([O:15][CH3:10])[cH:6]1"}
    bonds: [["S@9", "A:S119@OG"]]
  P:                                  # ferulate
    substrate: S
    ligands:
      - {key: S, smiles: "[O-:20][C:9](=[O:13])/[CH:8]=[CH:7]/[c:1]1[cH:2][cH:3][c:4]([OH:12])[c:5]([O:15][CH3:10])[cH:6]1"}
    contacts:
      - {type: form, a: A:S119@OG, b: S@9}
    angles:
      - {type: carbonyl, a: A:S119@OG, b: S@9, c: S@13}
```

- **Map numbers.** An atom keeps its number in all states, and every heavy atom of the substrate needs one. Take the numbers from the mapped reaction SMILES ([Atom mapping](atom_mapping.md)). A reaction may gain or lose atoms: only the numbers that two neighbouring states share are compared. A group that moves to another molecule is therefore left out.
- **Contacts of the product.** Give the reverse reaction. After a methyl transfer from SAM, the sulfur of SAH is close to the methyl carbon that is now in the product.
- **Bonds to the protein.** `bonds` may differ between the states. Write the bonded atom with an open valence and no hydrogen, such as `[C:9]` above. A state with bonds needs no contacts. gnina docks a bonded substrate with its bond held.
- **Large motions.** Set `large_motion: true` if the substrate has to turn around, as in some epimerases and mutases. The command then chooses no path and writes the best candidates of every state to `places_<state>/`.

## If no path is found

A step may shift the substrate by at most 3 Å (`--step-limit`). If no pair of candidates stays within it, or a state has no candidate, the command builds that state again: the shared atoms are put where the neighbouring state has them, and gnina minimizes the result in each receptor. Such candidates are marked `rebuilt`. Their small shift comes from the construction and is no evidence for the place. If this fails as well, `result.json` gives the reason, and the exit code is 1. A state whose substrate is bonded to the protein is not built again.

## Key options

| Option | Default | Meaning |
|---|---|---|
| `--seeds` | `0,1,2,3,4` | Comma-separated Boltz-2 seeds per state |
| `--dock-seeds` | `2` | gnina seeds per receptor (each run plain and pulled when an attraction is defined, or covalent docking for protein-bound substrates) |
| `--dock-modes` | `50` | Maximum gnina poses per run (twice this for protein-bound substrates; up to 1,000 poses per state across 5 receptors by default) |
| `--docked-cost` | `0.75` | Base cost (Å) added per docked or rebuilt pose in a path |
| `--dock-score-weight` | `0.5` | Extra cost (Å per kcal/mol) above the best docked score in that state |
| `--step-limit` | `3.0` | Largest substrate RMSD shift (Å) allowed in one step |
| `--keep` | `8` | Maximum number of paths written (`path1/` … `path8/`) |
| `--threads` | `8` | CPU threads for gnina |
| `--stop-after` | none | Stop after `prepare` (write Boltz-2 inputs, no GPU) or `predict` (dock later on CPU) |
| `--use-msa-server` | off | Send sequences without an `msa` entry to the ColabFold server (explicit `msa: empty` stays unaligned) |

## Output

| File | Content |
|---|---|
| `path1/` … `path8/` | `complex_<state>.pdb` for every state, in one coordinate frame and with the author's residue numbers, and `components.json` |
| `paths.tsv` | Total and shift per step of every path, the shift of the pocket side chains (for information), and the candidates used |
| `<state>/candidates.tsv` | Every candidate with its source (`boltz`, `docked`, `pulled` with the attraction, `rebuilt`), score and checks |
| `result.json` | Settings, counts, paths and warnings |
| `<state>/seed*/`, `<state>/dock*/` | Files of Boltz-2 and gnina |

The PDB files do not record bonds between a ligand and the protein.

## Installation and run time

`paths` needs the [Boltz-2 environment](solo.md#installation) with RGI-toolkit, plus gnina, Open Babel and Meeko for docking ([Installation](installation.md)). One state took about 4 minutes on a node with an RTX 4090 and 32 CPU threads, most of it for Boltz-2 (two enzymes of 242 and 320 residues).

- Finished models and docking runs are kept, so the same command continues a run that was stopped. Earlier paths are replaced.
- Another definition, or other arguments for Boltz-2 or gnina, needs a separate output directory.
