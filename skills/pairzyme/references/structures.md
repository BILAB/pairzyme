# Existing structures and docking

For an already bound substrate, validate the original complex directly. Use
`curate` only to prepare a receptor for docking or define a box; its output
is not the original holo complex. Select an unambiguous ligand chain first,
without changing coordinates or atom names. Keep the original mapping.

```bash
pairzyme preflight --mode existing
pairzyme validate --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --out validation.json --atom-mapping-out atom_mapping.json
pairzyme curate --pdb complex.pdb --mode analogue --ligand LIG --out receptor
pairzyme map -r 'CCO>>CC=O' --mapper mcs --out mapping.json
```

The SMILES are illustrative ethanol/acetaldehyde, not a mechanism assumption.
`--verify-smiles` on `curate` is an atom-order aid, not chemical acceptance.
`add-ligand-conect` writes the bonds, bond orders and charges of the SMILES
you give; that SMILES must come from the source chemistry (SDF, CCD), not from
the state you hope for. Bonds written with `--distance-bonds` are for display
only and are not evidence for validation.
`--mode product` keeps its ligand; do not redock into an occupied pocket.
`--mode homologue` assumes the source is already aligned to the target.
Default curation removes waters and records their removed atom count. Use
`curate --keep-waters` (Python: `keep_waters=True`) to retain ordered waters
for review. All other components stay in the receptor and are listed; remove
additives with `--drop-resname` and check the output against the source
inventory. Name the ligand if there is more than one molecule. Multiple identical
residue names require unambiguous source selection before curation.
Retained residues keep their explicit internal CONECT records, including
bond-order multiplicity, and disulfides keep their SSBOND records. Connections
to absent atoms fail before output. Metal coordination (LINK or CONECT) is
accepted. Any other bond between residues stops curation because this path
cannot preserve its topology: drop a glycan or crosslinker by name, or use an
independently prepared, bond-validated receptor, and keep the original connection
evidence. Curation reports the residues it kept or removed and the alternate
locations it resolved; compare them with
the source inventory. A modified amino acid stops curation until you name it
with `--keep-resname` or `--drop-resname`.

To turn a crystal cofactor into another state (e.g. SAH into SAM), give the
target as SMILES with explicit stereo to `pairzyme cofactor-state`. Matched
atoms (MCS, or a `--map` CSV) keep their crystal coordinates. The output has
the target charges, bond orders and hydrogens. Check atom centres and double
bonds with `pairzyme check-stereo`
(rdCIPLabeler; the legacy RDKit `_CIPCode` can invert the SAM sulfonium).
Added atoms take the place with the most room among all other heavy atoms;
exit 1 with `clashes` means that another residue occupies it. Review the
reported contacts of the added atoms.

For docking, install the separate `[docking]` extra and provide external
`gnina` and `obabel` executables, then run:

```bash
pairzyme preflight --mode docking
pairzyme build --config build.yaml --out docked
```

The YAML names `receptor` (or per-state `receptors`),
`pocket_json` (or explicit center/size), `states`, `maps` and `coupled`.
If the reaction has more than one molecule on either side (co-substrate,
cofactor that reacts, water, leaving group, reacting protein residue), write
each state as a list of all of them: SDF files, `receptor:CHAIN:RESSEQ` for a
molecule already in the receptor, or `{sdf, residue, resname}`. Set
`coupled.assembly.contacts` for hydride or proton transfer, where no bond
between heavy atoms changes, and `coupled.assembly.angles` for a minimum attack
angle, both by map number. The keys and defaults are in `docs/docking.md`.
`build` and `run` need a prepared receptor; neither predicts it. Validate each
resulting R and P on its own.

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
the supplied mechanism. See `pairzyme-reaction-mapping` for that judgment.

Upstream gnina interface: [official README](https://github.com/gnina/gnina).
