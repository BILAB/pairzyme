# Validation and Handoff

## `validate`

```bash
pairzyme validate --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --out validation.json
```

`validate` checks one docked complex against the reference SMILES of its own state. Exit code 0 means every check passed; 1 means a structural defect was found.

| Check | Criterion |
|---|---|
| `bond_length` | Every bond within 0.75–1.15 times the sum of the covalent radii of its two elements (C–C 1.14–1.75 Å, S–S 1.58–2.42 Å, C–H 0.80–1.23 Å) |
| `valence` | Heavy-atom graph, charges, hydrogen counts and 3D stereochemistry match the SMILES |
| `ring_closure` | Every SMILES ring is closed in the PDB |
| `clash` | Count of receptor–ligand heavy-atom pairs at or below 2.0 Å (metal to O, N or S: 1.7 Å) |
| `nac_distance` | Closest ligand–cofactor distances; reported only, with `--cofactor-resname` / `--cofactor-atom-name` |

It also writes a SMILES↔complex atom-mapping table (`--atom-mapping-out`). The ligand needs explicit CONECT bond orders; missing bonds are not inferred from proximity. Select one ligand residue with `--ligand-resseq CHAIN:RESSEQ`. Use `--cofactor-resseq CHAIN:RESSEQ` for the distance probe when more than one partner atom matches. Include any insertion code, as in `A:124B`.

`pairzyme add-ligand-conect` writes the CONECT records and formal charges of named residues from their SMILES, for every residue of that name:

```bash
pairzyme add-ligand-conect --pdb-in complex.pdb --pdb-out complex_conect.pdb \
    --residue 'DMA:CC(C)=CCOP(=O)([O-])OP(=O)([O-])[O-]' --residue 'MG:[Mg+2]'
```

The default stops if a SMILES does not match its residue. `--distance-bonds` uses distances to write single bonds for display and leaves formal charges unchanged.

## `handoff`

```bash
pairzyme handoff --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --source mapping.json --out candidate_bundle
```

`handoff` validates one existing complex and packages coordinates, atom mapping, hashes, and sources for review before mdflow. It emits `candidate.pdb`, `validation.json`, `atom_mapping.json`, `handoff.json`, copied source files, and `REPORT.md`.

- A passed candidate is marked `candidate_for_review`.
- A failed candidate is retained with status `rejected` and exit code 1.
- It does not start MD.

For a build with several molecules, give the component table instead of a SMILES. Every molecule is checked, and `handoff.json` lists them under `mdflow_components` in the form that an `mdflow-input` spec takes:

```bash
pairzyme handoff --complex-pdb out/final_candidate_R_complex.pdb \
    --components out/components.json --state R --out candidate_R
```

When a component supplies a mapped SMILES, the atom table must match each atom's element, bonded neighbours, bond orders and charge, so exchanged map numbers (such as C=O and C–OH) are rejected.

- As in `validate`, explicit ligand CONECT bond orders are required; missing chemistry is not inferred from proximity.
- For a reacting residue of the protein chain, only the two atoms of a peptide bond or of a recorded bond are exempt from the clash check, and only at bonding distance.
- The optional closest-distance probe is informational.

## Cofactor state and stereochemistry

### `cofactor-state`

Converts a cofactor residue (for example SAH → SAM) to the charges, bond orders and hydrogens of a target SMILES while preserving coordinates of matched atoms and links to other residues:

```bash
pairzyme cofactor-state \
    --pdb in.pdb --resseq A:402 --resname SAH \
    --smiles '<target SMILES>' --out-resname SAM --new-atom-names CE --out sam.pdb
```

- Select the residue with `--resseq CHAIN:RESSEQ` (a plain residue number works when unique).
- Generated placements are ranked first by clearance from non-water heavy atoms, then by clearance including waters. The JSON report lists the closest protein atom and closest non-protein atom for each new atom.
- If a new atom lies within bonding distance of another residue, it is listed under `clashes` and the exit code is 1. Remove or move that residue (often a water), or supply an explicit mapping with `--map`.

### `check-stereo`

Compares 3D stereocentres and double bonds of a residue against a reference SMILES and exits with code 1 if stereochemistry specified in the reference SMILES differs or cannot be assigned:

```bash
pairzyme check-stereo --pdb receptor.pdb --resseq A:402 --resname SAM --smiles '<reference SMILES>'
```

- Atoms with identical connectivity (such as CHO and CH₂OH) are distinguished by hydrogens and bond lengths; if those do not decide, the command stops and asks for `--map`.
- For a phosphodiester, either P configuration is accepted because coordinates do not distinguish which oxygen is written as P=O; a P bonded to both S and O is checked.

## MD input (`mdflow-input` and `mdflow-restraints`)

```bash
pairzyme mdflow-input --spec spec.yaml --out md_in/ --parameterize
# If the spec requests restraints, after `mdflow run --to prepare` builds run/a_top/complex.pdb:
pairzyme mdflow-restraints --input md_in/ --prepared md_in/run/a_top/complex.pdb
```

`mdflow-input` prepares `complex_md.pdb`, component files (`prep`/`frcmod` with `--parameterize`), `system.yaml`, and `restraints.request.json`. When restraints are requested, `mdflow-restraints` maps the requested atoms by coordinates to the topology residue numbers in `a_top/complex.pdb` and updates `restraints.distance` in `system.yaml`.

### Structure checks that stop the build

The command derives the following states from the structure and stops if any remain ambiguous:

| Point | Source, in this order | Stops if |
|---|---|---|
| Hydrogens and charges of a component | hydrogens of the complex (or of the supplied prep file), stereochemistry of the SMILES, bond lengths | the proton could be on two atoms, such as the oxygens of an acid with equal bond lengths |
| Protonation of His, Asp, Glu, Lys, Cys | `protein.protonation`, hydrogens of the complex, a metal on the side chain | hydrogens contradict the residue name or a metal, or no state has them; a Cys is 0.40–0.45 Å farther from a metal than the sum of the covalent radii |
| Chain breaks (written as TER) | distance from C to N | the distance is between 2.5 and 3 Å |
| Ion parameters | element and charge of the SMILES, looked up in the ion library of AmberTools | the library has no such ion |

The JSON output records resolved states under `protonation_states`, `chain_breaks` and `ion_library`. Missing hydrogens in the input model do not stop the build: the usual state is taken and recorded as not shown.

### Spec conventions

- **Residue keys and numbering.** Use `CHAIN:RESSEQ` (including insertion codes) in `protein.protonation` and `components.from`. PDB hybrid-36 residue numbers above 9999 are preserved. Unknown keys in the spec stop the command.
- **Files and charges.** Supplied `prep` and `frcmod` files with different contents receive distinct names when their source names coincide. `charge_method: bcc` pairs with GAFF; `abcg2` (the default) pairs with GAFF2. Chain ends are charged unless capped with `ACE` or `NME`.
- **MM/PBSA and extra keys.** `mmpbsa.ligand_mask` is set automatically when the spec does not supply an MM/PBSA selection and the complex has one molecule besides ions and water with a unique nonnumeric residue name; otherwise set it explicitly, because mdflow otherwise takes the second chain as the ligand. Lists under `mdflow:` are appended to the generated ones.
- **Restraints.** Restraints act during equilibration, restrained NPT (`rest_pr`) and stepwise release (`pre_pr`); production (`pr`) is never restrained. `restrained_production` (default: `true`) controls only whether `rest_pr` and `pre_pr` run.
- **Nucleic acids.** The manifest counts protein, nucleic acid and other heavy atoms separately. To keep DNA or RNA chains, include them in `protein.chains` and set `mdflow.forcefield.general` to its leaprc name (`DNA.OL15` or `RNA.OL3`); for mixed DNA/RNA, prepare the topology separately with both force fields. List excluded nucleic acid residues in `omit`.

## Report templates

The bundled [`skills/pairzyme/assets/report-template.html`](../skills/pairzyme/assets/report-template.html) is a standalone report template with the shared report layout, typography, tables, and light/dark colors. Its adjacent [`report-template.md`](../skills/pairzyme/assets/report-template.md) is the editable outline for candidate comparison, validation, interpretation, and the selected handoff.
