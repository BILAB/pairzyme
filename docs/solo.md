# Single-State Co-folding (`solo`)

<img src="figures/solo.svg" alt="pairzyme solo starts from reaction.yaml and runs free Boltz-2 (5 seeds × 5 models) filtered by reactive contacts, configured inline angles ≥ 135°, stereochemistry, substrate ≥ 2.3 Å, and non-substrate ≥ 1.5 Å. If none fits, restrained Boltz-2 runs with RGI-toolkit restraints, ±4% bond-length restraints for two-heavy-atom ligands, and ionic metal radii. The chosen model enters the agreement gate (median pocket-aligned substrate RMSD spread_A to other free models): ≤ 1.0 Å writes accepted complex_R.pdb, components.json, and pocket.json; > 1.0 Å or no comparison model writes them to uncertain/ with exit code 1 (result.json is written at the output root)." width="840">

`pairzyme solo` predicts a single-state reactant complex (protein with its substrate, cofactors and metals) by Boltz-2. It accepts a model only if the reacting atoms are in place and the predictions agree on where the substrate binds. For consistent multi-state complexes across R, intermediates, and P, use [`pairzyme paths`](paths.md) instead.

```bash
pairzyme solo --config reaction.yaml --out solo/ --boltz-python /<path>/envs/<boltz_env>/bin/python
```

1. **Free prediction.** Boltz-2 runs without restraints: 5 seeds with 5 models each.
2. **Check.** A model fits if every contact and angle of the definition is within its [limit](#limits), the molecules have the stereochemistry of their SMILES, and no heavy atom of the substrate is closer than 2.3 Å to another molecule (non-substrate ligands reject below 1.5 Å; metal ions excepted).
3. **Restrained prediction, only if no free model fits.** Boltz-2 runs again with restraints on the reacting atoms, on the shape of the ligands and against overlaps. The models are checked in the same way.
4. **Choice.** The model that fits and has the highest Boltz-2 confidence is chosen. If none fits, the command stops with exit code 1 and reports the closest model.
5. **Agreement.** The substrate of the chosen model is compared with that of every other free model, after a fit of the Cα atoms within 10 Å of the substrate. The chosen model is accepted if the median RMSD is at most 1.0 Å. Otherwise the place of the substrate is uncertain: the model goes to `uncertain/`, and the exit code is 1.

The limit of 1.0 Å was chosen with reactions of known structure. It removes most models with the substrate in the wrong place, and some right ones. The success rate on new reactions has not been measured.

A wrong reaction can also meet the restraints, so an accepted model is no evidence for the mechanism. Compare it with known structures and mutants.

## Definition of the reaction

```yaml
case: methyl_transfer
substrate: S                          # given to Boltz-2 as SMILES
proteins:
  - {key: A, sequence: MSKLVAGH..., first_residue: 1, msa: enzyme.a3m}
ligands:
  - {key: S, smiles: "[CH3:8][S:7][CH2:6][CH2:5][C@H:2]([NH3+:1])[C:3](=[O:4])[O-:9]"}
  - {key: D, ccd: SAM}
contacts:
  - {type: form, a: S@7, b: D@CE}
angles:
  - {type: inline, a: S@7, b: D@CE, c: D@SD}
```

An atom is written as `S@7` (map number 7 in the SMILES of ligand `S`), `D@CE` (atom name in the chemical component dictionary, CCD) or `A:H319@NE2` (NE2 of His319 in protein `A`).

| Key | Meaning |
|---|---|
| `proteins` | One entry per chain. `first_residue` is the author's number of the first residue. For a numbering with gaps, `numbering_offsets: [[1, 10], [35, 60]]` lists positions in the sequence with their author's number. `msa` is an a3m file, or `empty` for a less accurate prediction without an alignment |
| `ligands` | `smiles`, `ccd` or both. List each metal ion as a ligand. With both keys, Boltz-2 gets the CCD component (for the substrate, the SMILES), and the SMILES sets the charges and hydrogens in the output |
| `contacts` | Pairs of atoms that must be close, by type (see [Limits](#limits)). `a_any_of: [S@4, S@9]` asks for the closest of several atoms. In a `hydride` contact, `a` is the donor |
| `angles` | `inline`: attacking atom, centre, leaving atom. `carbonyl`: attacking atom, carbon, oxygen |
| `stereo` | `product_smiles`, the product with the map numbers of the reactant. The new bond must come to the face that gives this product. For a hydride transfer, write the moved hydrogen as `[2H]` |
| `equivalent_atoms` | Atoms that may take each other's place, e.g. `[[S@4, S@9]]` for a carboxylate |
| `equivalent_together` | Groups of pairs that change places together, e.g. `[[[S@1, S@2], [S@3, S@4]]]` |
| `bonds` | Bonds between a ligand and the protein, `[["P@3", "B:T502@N"]]`. They are predicted but not recorded in `complex_R.pdb` |

Take the map numbers from the mapped reaction SMILES ([Atom mapping](atom_mapping.md)). If two ligands share a number, all atoms get new numbers in `components.json`.

## Limits

| Type | Fits | Restraint |
|---|---|---|
| `form`: atoms that will be bonded | ≤ 4.0 Å | 2.8–3.6 Å |
| `hydride`: donor carbon to acceptor carbon | ≤ 4.0 Å and C–H···C ≥ 120° | 3.0–3.8 Å |
| `proton`: donor to acceptor | ≤ 3.5 Å | 2.6–3.4 Å |
| `metal`: ligand atom to metal | ≤ 2.6 Å | 1.9–2.4 Å |
| `hat`: atom that loses a hydrogen, to a metal centre, or to the lysine N that passes on HOCl or HOBr | ≤ 5.0 Å | 3.6–4.8 Å |
| `hat`: atom that loses a hydrogen, to a radical (C of a ligand; C, O or S of a residue) | ≤ 4.0 Å | 3.2–3.8 Å |
| `inline` | ≥ 135° | ≥ 160° |
| `carbonyl` | 75–120° | 85–115° |

## Key options

| Option | Default | Meaning |
|---|---|---|
| `--seeds` | `0,1,2,3,4` | Comma-separated random seeds |
| `--samples` | `5` | Models per seed (25 free models in total with the default seeds) |
| `--boltz-python` | next to `boltz` on `PATH` | Python executable of the Boltz-2 environment |
| `--cache` | `~/.boltz` | Boltz-2 weights and CCD molecule dictionary |
| `--use-msa-server` | off | Send sequences without an `msa` entry to the ColabFold server (explicit `msa: empty` stays unaligned) |
| `--prepare-only` | off | Check the reaction definition and write Boltz-2 inputs without a GPU |
| `--boltz-arg` | none | Extra argument forwarded to `boltz predict` (repeatable) |

## Output

| File | Content |
|---|---|
| `complex_R.pdb` | The accepted model with the author's residue numbers and the hydrogens of the ligands. Keys of one letter become the chain names |
| `components.json` | Residue, SMILES and atom names of every ligand, for `handoff --components` |
| `pocket.json` | Box around the substrate |
| `uncertain/` | The same three files for a model that fits but is not accepted |
| `result.json` | `status` (`accepted`, `uncertain` or `no_model`), the stage that gave the model, the median RMSD to the free models (`spread_A`), and the geometry, confidence and checks of every model |
| `free/`, `restrained/` | Boltz-2 inputs, models and logs |

The bonds of a molecule that contains a metal, such as haem, are not checked. `result.json` lists warnings for a ligand atom closer than 2.0 Å to a metal ion, which needs relaxation before MD, and for protein chains that overlap.

To build the product, name `complex_R.pdb` as the receptor of the build YAML and list its molecules as `receptor:S:1` ([States with several molecules](docking.md#states-with-several-molecules)). R stays as predicted, and P is placed from it.

## Installation

The restrained prediction needs [boltz_restr](https://github.com/cddlab/boltz_restr), a version of Boltz-2 that reads the restraints of [RGI-toolkit](https://github.com/cddlab/rgi_toolkit). Both stages are tested with its commit 93b07e7 and RGI-toolkit v1.0.0. The environment of Boltz-2 can be separate from that of PairZyme.

- RGI-toolkit gives metal ions their van der Waals radii, which pushes ligands off a metal. PairZyme sets ionic radii when it starts Boltz-2 and leaves the installed files unchanged.
- The atom names of a SMILES depend on the RDKit version. If the names in a model do not fit the molecule, the command stops.
- Finished seeds are kept, so the same command continues a run that was stopped.
- If a protein has no `msa` entry and `--use-msa-server` is not set, the command stops.
