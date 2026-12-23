# Validation and Handoff

## `validate`

```bash
enzyrxpair validate --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --out validation.json
```

`validate` checks one docked complex against the reference SMILES of its own state. Exit code 0 means every check passed; 1 means a structural defect was found.

| Check | Criterion |
|---|---|
| `bond_length` | Heavy–heavy bonds within 0.9–2.0 Å, heavy–H bonds within 0.7–1.3 Å |
| `valence` | Heavy-atom graph, charges, hydrogen counts and 3D stereochemistry match the SMILES |
| `ring_closure` | Every SMILES ring is closed in the PDB |
| `clash` | Count of receptor–ligand heavy-atom pairs closer than 2.0 Å (metal to O, N or S: 1.7 Å) |
| `nac_distance` | Closest ligand–cofactor distances; reported only, with `--cofactor-resname` / `--cofactor-atom-name` |

It also writes a SMILES↔complex atom-mapping table (`--atom-mapping-out`). The ligand needs explicit CONECT bond orders; missing bonds are not inferred from proximity. If the chain holds several molecules, select one with `--ligand-resseq`.

`enzyrxpair add-ligand-conect` writes the CONECT records and formal charges of named residues from their SMILES, for every residue of that name:

```bash
enzyrxpair add-ligand-conect --pdb-in complex.pdb --pdb-out complex_conect.pdb \
    --residue 'DMA:CC(C)=CCOP(=O)([O-])OP(=O)([O-])[O-]' --residue 'MG:[Mg+2]'
```

It stops if a SMILES does not match its residue. `--distance-bonds` writes single bonds from distances instead, for display only.

## `handoff`

```bash
enzyrxpair handoff --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --source mapping.json --out candidate_bundle
```

`handoff` validates one existing complex and packages coordinates, atom mapping, hashes, and sources for review before md-flow. It emits `candidate.pdb`, `validation.json`, `atom_mapping.json`, `handoff.json`, copied source files, and `REPORT.md`.

- A passed candidate is marked `candidate_for_review`.
- A failed candidate is retained with status `rejected` and exit code 1.
- It does not start MD.

For a build with several molecules, give the component table instead of a SMILES. Every molecule is checked, and `handoff.json` lists them under `mdflow_components` in the form that an `mdflow-input` spec takes:

```bash
enzyrxpair handoff --complex-pdb out/final_candidate_R_complex.pdb \
    --components out/components.json --state R --out candidate_R
```

Validation requires explicit ligand CONECT bond orders and compares the full heavy-atom graph, charge, hydrogen count, and stereochemistry; missing chemistry is not inferred from proximity. The optional closest-distance probe is informational.

## Report templates

The bundled [`skills/enzy-rx-pair/assets/report-template.html`](../skills/enzy-rx-pair/assets/report-template.html) is a standalone report template with the shared report layout, typography, tables, and light/dark colors. Its adjacent [`report-template.md`](../skills/enzy-rx-pair/assets/report-template.md) is the editable outline for candidate comparison, validation, interpretation, and the selected handoff.
