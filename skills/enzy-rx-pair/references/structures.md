# Existing structures and docking

For an already bound substrate, validate the original complex directly. Use
`curate` only to prepare a receptor for docking or define a box; its output
is not the original holo complex. Select an unambiguous ligand chain first,
without changing coordinates or atom names. Keep the original mapping.

```bash
enzyrxpair preflight --mode existing
enzyrxpair validate --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --out validation.json --atom-mapping-out atom_mapping.json
enzyrxpair curate --pdb complex.pdb --mode analogue --ligand LIG --out receptor
enzyrxpair map -r 'CCO>>CC=O' --mapper mcs --out mapping.json
```

The SMILES are illustrative ethanol/acetaldehyde, not a mechanism assumption.
`--verify-smiles` on `curate` is an atom-order aid, not chemical acceptance.
`add-ligand-conect` is a distance-based rendering helper; its inferred
single bonds are not authoritative chemical evidence for validation.
`--mode product` keeps its ligand; do not redock into an occupied pocket.
`--mode homologue` assumes the source is already aligned to the target.
Default curation removes waters and records their removed atom count. Use
`curate --keep-waters` (Python: `keep_waters=True`) to retain ordered waters
for review. Explicitly retain other required catalytic components via `keep_static`
and check the output against the source inventory. Multiple identical
residue names require unambiguous source selection before curation.
Retained residues keep their explicit internal CONECT records, including
bond-order multiplicity. Connections to absent atoms fail before output.
Explicit SSBOND/LINK, inter-residue CONECT, or mmCIF disulfide/covalent connections stop curation
because this path cannot preserve their full topology. Use an independently
prepared, bond-validated receptor and keep the original connection evidence.

To turn a crystal cofactor into another state (e.g. SAH into SAM), give the
target as SMILES with explicit stereo to `enzyrxpair cofactor-state`. Matched
atoms (MCS, or a `--map` CSV) keep their crystal coordinates; only missing atoms
are placed, and the written residue is checked with `enzyrxpair check-stereo`
(rdCIPLabeler; the legacy RDKit `_CIPCode` can invert the SAM sulfonium).
Review the reported contacts of the added atoms.

For docking, install the separate `[docking]` extra and provide external
`gnina` and `obabel` executables, then run:

```bash
enzyrxpair preflight --mode docking
enzyrxpair build --config build.yaml --out docked --reactive-dock multiseed
```

Use the coupled build schema documented in `enzyrxpair-cli` and
`common/yaml_loader.py`: `receptor` (or per-state `receptors`),
`pocket_json` (or explicit center/size), `states` SDFs, `maps` and `coupled`.
Run `build --help`; a receptor is required by the coupled path, so do not
assume `build` predicts it automatically. The `run` wrapper is map-only
unless `--build-yaml` is supplied. Validate each resulting R/P independently.

Use the existing gnina CPU interface (`--cnn_scoring=none`, explicit `--cpu`
and `--seed`) for an inexpensive smoke test. Record the exact `gnina
--version` build/hash and `obabel -V`; distribution builds vary. A version
probe tests executability, not docking. Preserve docking YAML, mapping,
source SDFs, seeds, box and stdout/stderr as handoff sources. Check returned
pose counts and finite scores. Never replace a failed pose with a synthetic
success or interpret a stub subprocess test as docking evidence.

RXNMapper is optional (`[mapping]` extra); SLAPMapper and Boltz are separate
external installations. MCS mapping and existing-structure validation do
not require these. Mapping heuristics are candidates until judged against
the supplied mechanism. See `enzyrxpair-reaction-mapping` for that judgment.

Upstream gnina interface: [official README](https://github.com/gnina/gnina).
