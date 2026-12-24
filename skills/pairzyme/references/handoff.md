# Candidate bundle for mdflow

Run on the original or final docked complex, with one ligand on a dedicated
chain. Include the atom-mapped reaction, input SDF/config and run log as
repeatable `--source` arguments. The helper never overwrites a populated
output directory and never launches MD.

```bash
pairzyme handoff --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --source mapping.json --source build.yaml --out candidate_bundle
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

For a build with several molecules, pass `--components components.json --state R`
instead of `--smiles`: every molecule is checked in its own residue, and
`handoff.json` lists them under `mdflow_components`, ready for the spec below.
Otherwise validate every separate ligand/cofactor against its own SMILES
(`--ligand-chain`, and `--ligand-resseq` if the chain holds several molecules).
The checks do not establish protein topology,
metal coordination, water placement, biochemical protonation or force-field
readiness. Its 2 Å clash threshold and bond-length windows are coarse
structural checks inherited from the package, not universal NAC criteria.
The cofactor closest-distance option is informational.

Use the report template to show every candidate and failed control, then
record the user's selection and remaining chemical decisions. Pass the
selected original complex, mapping, full component inventory and provenance
to `mdflow`. That skill owns parameterization, MD setup/execution and
trajectory analyses. Keep atom correspondence across any downstream rename.

## From multiseed poses to one complex

`pairzyme select-pose` reads `_multipass/multipass_seed*.pdbqt` under the
build output, measures the reactive distance (`--receptor-atom` to the first
atom of `--ligand-smarts`), the attack angle (`--angle-atom`, vertex on the
receptor atom; or `--angle-ligand-index k`, vertex on the ligand atom, with
atom `k` of the same SMARTS match as the third atom, e.g. `--ligand-smarts
'[CX4]Cl' --angle-ligand-index 1` for Asp OD2···C–Cl) and the closest
ligand-protein distance for every pose, keeps poses within `--max-distance`
(5 Å), with an angle of at least `--min-angle` (165°, for an in-line displacement;
set the angle of the mechanism for any other attack) and with clearance above `--min-clearance` (2.0 Å). Metal–donor contacts use the same cutoff as `validate`. If several atoms match as the reactive ligand atom, distance and angle must hold for the same one; `poses.json` lists all of them under `acceptors`. The command ranks eligible poses by affinity + 1 kcal/mol per Å between the distance and 3.0 Å (or `--rank angle|distance|affinity`) and drops poses with affinity above `--max-affinity` (0). To write a specific model, use `--pose FILE:SEED:MODE`, or `SEED:MODE` if unique. The complex has RDKit hydrogens and CONECT records whose
bonds and bond orders come from the SMILES graph, so `validate` and `handoff`
read it directly. `add-ligand-conect` uses the same SMILES matching, so close
non-bonded pairs such as the two P of a diphosphate (about 2.8 Å) are not
written as bonds.

## From the reviewed bundle to mdflow input

`pairzyme mdflow-input` writes the mdflow input from the selected
`candidate.pdb` and a spec. Each component is given the SMILES of its
intended state (charges, protonation, stereo); bond orders and charges come
from that SMILES, hydrogens are added, heavy-atom names are kept and every
R/S centre and E/Z bond is compared with the 3D structure. A mismatch gives
`status: stereo_mismatch` and exit 1; fix the structure or the SMILES before
MD. Every residue of the complex must be a component or be listed under `omit`,
so that no metal or cofactor is lost unnoticed; a metal ion is a component with
a SMILES such as `[Mg+2]`, and a water (`O`) is passed on as a water of the
solvent model. Disulfides are passed on as SSBOND records. Metals
and waters absent from the structure are copied from a cited model by a local
backbone fit and can be moved to a target distance from named donors; an atom
that coordinates the metal but is not named stops the command. Protein residues can be given an AMBER protonation state
(`protein.protonation`, e.g. `{"A:345B": "LYN"}`), and tleap adds the hydrogens of that state. For DNA or RNA chains, set `mdflow.forcefield.general` to the matching leaprc name. Restraints are written in
the complex's own `CHAIN:RESSEQ@NAME` terms, or `CHAIN:RESSEQ@smarts:<SMARTS>`
for a component atom (the SMARTS's first atom, which must be unique) when the
ligand atom names are set only by docking; mdflow numbers residues only when
it builds the topology and puts ions before waters, so they are resolved
after `prepare`.

```yaml
complex: candidate.pdb
protein: {chains: [A]}           # optional protonation: {"A:40": ASH} and
                                 # modified: [{residue: "A:100", prep: X.prep, frcmod: frcmod.X}]
components:
  - from: {chain: A, resname: SAM}
    smiles: "C[S@@+](CC[C@H]([NH3+])C(=O)[O-])C[C@H]1O[C@@H](n2cnc3c(N)ncnc32)[C@H](O)[C@@H]1O"
    charge: 1
  - from: {chain: X}
    smiles: "CC(C)=CCC/C(C)=C/COP(=O)([O-])OP(=O)([O-])[O-]"   # GPP, E
    resname: GPP
    charge: -3
omit: [{resname: SO4}]         # optional: residues left out on purpose
placed:                        # optional
  source: 1.R.pdb
  citation: "Tsutsumi et al. 2022, doi:10.1002/anie.202111217"
  resseq_offset: 16            # source residue number = complex number + 16
  atoms:
    - select: {resname: MG}
      chain: M
      adjust: {donors: ["A:277@OG", "A:281@OD1", "X:1@O3", "X:1@O5"], target: 2.1, min_other: 2.8}
    - select: {resname: WAT, name: O, near: {resname: MG}, within: 2.6}
      chain: W
      adjust: {donors: ["M:1@MG"], target: 2.1, min_other: 2.6}
restraints:                    # optional; held up to production, which runs without them
  - {atoms: ["M:1@MG", "A:277@OG"], r2: 1.9, r3: 2.3, r4: 4.0, k: 20.0}
  - {atoms: ["M:1@MG", "X:1@smarts:[O-]P(=O)(OC)OP"], r2: 1.9, r3: 2.3, r4: 4.0, k: 20.0}
mdflow:                        # merged into system.yaml
  forcefield: {protein: ff19SB, water: opc, general: gaff2}
  mmpbsa: {ligand_mask: ":GPP"}   # the substrate; everything else is the receptor
```

```bash
pairzyme mdflow-input --spec spec.yaml --out md_in --parameterize --amber-bin "$AMBERHOME/bin"
cd md_in
mdflow run -c system.yaml -w run --to prepare
pairzyme mdflow-restraints --input . --prepared run/a_top/complex.pdb   # only with restraints
mdflow run -c system.yaml -w run --from minimize
```

`--parameterize` runs antechamber (GAFF2, ABCG2 unless `charge_method` is
set) and parmchk2, moves the rounding residual onto one atom so the net
charge is an integer, and reports ATTN lines and the largest penalty. The
parameters are not validated; follow mdflow's ligand-parameter guidance.
Without it, give `prep:` and `frcmod:` per component. With restraints, mdflow
also runs restrained NPT (`rest_pr`, 50 ns) and a stepwise release (`pre_pr`,
about 10 ns) before the unrestrained production. `restrained_production: false`
in the spec leaves both out: the restraints then end with the equilibration, and
the reactive pose can be lost at the start of production. To shorten the first
stage instead, set `md: {rest_pr: {total_steps: ...}}` under `mdflow:`.

## Before passing a docked complex to mdflow

- **Look up reactive atoms in `atom_mapping.json` or `components.json`, not by
  atom name.** Atom names in a docked complex follow the order of the atoms in
  the file (C1, C2, ...), not the chemical numbering: `C6` need not be carbon 6.
- **Check the charge state before parameterization.** The docked SMILES is the
  state that was docked, for example a neutral diphosphate. Set the intended
  state on the selected pose, then compare the summed partial charges with the
  intended net charge.
- **Place a metal that the structure lacks with its full coordination
  shell.** When the mechanism needs a metal absent from the source
  structure (7FBO has no Mg²⁺), take its position from a cited model or
  homologous structure and keep every donor it reports, including protein
  side chains. Do not move the metal away from a protein donor to make it
  fit the docked ligand alone. An example is the methyltransferase BezA
  (7FBO; Tsutsumi et al. 2022, doi:10.1002/anie.202111217), where Mg²⁺ is
  six-coordinate: Ser277 OG, Asn281 OD1, three diphosphate oxygens and
  one water, all at 2.0–2.2 Å. Record the source and check every
  metal–donor distance after minimization and during MD; `validate` does
  not test metal coordination.
