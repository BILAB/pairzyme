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

When a component supplies a mapped SMILES, the atom table must match each atom's element, bonded neighbours, bond orders and charge, so exchanged map numbers of C=O and C–OH are rejected. Validation requires explicit ligand CONECT bond orders and compares the full heavy-atom graph, charge, hydrogen count, and stereochemistry; missing chemistry is not inferred from proximity. For a reacting residue of the protein chain, only the two atoms of a peptide bond or of a recorded bond are exempt from the clash check, and only at the distance of a bond. The optional closest-distance probe is informational.

## Cofactor state and stereochemistry

Select a residue for `cofactor-state` or `check-stereo` with `--resseq CHAIN:RESSEQ`. A plain residue number
is accepted if it selects one residue. `cofactor-state` writes the target SMILES charges, bond orders and
hydrogens and preserves links to other residues. New atoms are placed where they have the most room among all other
heavy atoms, metals and ligands included. The report gives the closest atom of the protein and of all else for each new
atom. If one lies within bonding distance of another residue, it is listed under `clashes` and the exit code is 1; remove
or move that residue, often a water, or choose another mapping with `--map`.

`check-stereo` reports matches, differences and unspecified stereochemistry for atom centres and double bonds. Atoms with
the same connectivity, such as CHO and CH₂OH, are told apart by hydrogens and bond lengths; if these do not decide, the
command stops and asks for `--map`. The coordinates of a phosphodiester do not show which O is written as P=O, so either
configuration of such a P is accepted. A P with S and O is checked.

## MD input

`mdflow-input` preserves PDB hybrid-36 residue numbers above 9999. Use `CHAIN:RESSEQ` keys in
`protein.protonation`, including insertion codes. Use the same form in `components.from` to select an exact residue.
Supplied prep and frcmod files with different contents
get distinct names when their source names coincide. An unknown key in the spec stops the command.

The command takes these points from the structure and stops if they are open:

| Point | Source, in this order | Stops if |
|---|---|---|
| Hydrogens and charges of a component | hydrogens of the complex (or of the supplied prep file), stereochemistry of the SMILES, bond lengths | the proton could be on two atoms, such as the oxygens of an acid with equal bond lengths |
| Protonation of His, Asp, Glu, Lys, Cys | `protein.protonation`, hydrogens of the complex, a metal on the side chain | hydrogens contradict the residue name or a metal, or no state has them; a Cys is 0.40–0.45 Å farther from a metal than the sum of the covalent radii |
| Chain breaks (written as TER) | distance from C to N | the distance is between 2.5 and 3 Å |
| Ion parameters | element and charge of the SMILES, looked up in the ion library of AmberTools | the library has no such ion |

The output lists the result under `protonation_states`, `chain_breaks` and `ion_library`. Hydrogens that are missing in
the model do not stop the command: the usual state is taken and listed as not shown. Chain ends are always
charged unless they are capped with ACE or NME.

`charge_method: bcc` is combined with GAFF, and `abcg2` (the default) with GAFF2. `mmpbsa.ligand_mask` is written if
the complex has one molecule besides ions and water; otherwise set it, because mdflow then takes the second chain as the
ligand. Lists under `mdflow:` are added to the generated ones.

Restraints act during the equilibration, the restrained NPT (`rest_pr`) and the stepwise release (`pre_pr`). The
production run is never restrained. The key `restrained_production` decides only whether `rest_pr` and `pre_pr` run
(default: true).

The manifest counts protein, nucleic acid and other heavy atoms separately. To retain a DNA or RNA chain,
include it in `protein.chains` and set `mdflow.forcefield.general` to its leaprc name, such as `DNA.OL15`
or `RNA.OL3`. For mixed DNA/RNA, prepare the topology with both force fields. List nucleic acid residues
in `omit` when they are intentionally excluded.

## Report templates

The bundled [`skills/pairzyme/assets/report-template.html`](../skills/pairzyme/assets/report-template.html) is a standalone report template with the shared report layout, typography, tables, and light/dark colors. Its adjacent [`report-template.md`](../skills/pairzyme/assets/report-template.md) is the editable outline for candidate comparison, validation, interpretation, and the selected handoff.
