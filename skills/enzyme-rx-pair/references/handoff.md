# Candidate bundle for md-flow

Run on the original or final docked complex, with one ligand on a dedicated
chain. Include the atom-mapped reaction, input SDF/config and run log as
repeatable `--source` arguments. The helper never overwrites a populated
output directory and never launches MD.

```bash
enzyrxpair handoff --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --source mapping.json --source build.yaml --out candidate_bundle
```

Outputs:

| File | Meaning |
|---|---|
| `candidate.pdb` | Coordinate-preserving copy, including rejected candidates |
| `validation.json` | All pass/fail details, input SHA256, software versions and validation settings |
| `atom_mapping.json` | SMILES/map number → PDB serial, chain, residue number/insertion code, atom name and coordinates |
| `source_N.*` | Copied provenance inputs, with original paths and hashes |
| `handoff.json` | Schema version 1, local filenames, hashes and review status |
| `REPORT.md` | Generated check summary and outstanding human review |

Exit 1 and `status: rejected` mean structural validation failed. Exit 0
means `candidate_for_review`, not a confirmed mechanism or approved MD
input. Malformed input fails before packaging; retain the original and CLI
error. No accepted MD bundle is generated automatically. Missing/ambiguous
symmetry assignments must be resolved against the supplied atom provenance,
not the arbitrary first graph match. The validation mapping is one possible
symmetry-equivalent match, not an independent determination of atom fate.

Validate every separate ligand/cofactor chain against its own SMILES. The
helper checks one selected ligand; it does not establish protein topology,
metal coordination, water placement, biochemical protonation or force-field
readiness. Its 2 Å clash threshold and bond-length windows are coarse
structural checks inherited from the package, not universal NAC criteria.
The cofactor closest-distance option is informational.

Use the report template to show every candidate and failed control, then
record the user's selection and remaining chemical decisions. Pass the
selected original complex, mapping, full component inventory and provenance
to `md-flow`. That skill owns parameterization, MD setup/execution and
trajectory analyses. Keep atom correspondence across any downstream rename.
