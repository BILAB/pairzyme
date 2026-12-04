# EnzyRxPair

Reaction-aware multistate enzyme R / IM / P complex initializer.

EnzyRxPair takes a protein source (AF3 / Boltz / Chai output, apo crystal,
analogue-bound crystal, homologue, or product-only PDB) plus a reaction
SMILES (or per-state SMILES) and produces ranked R / IM / P complex PDBs
suitable as initial structures for QM/MM, ML/MM, restrained scans, NEB,
or GSM path searches. The downstream path search itself, ΔG‡ prediction,
and final protonation state assignment are out of scope.

## Install

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit
conda activate <env_name>
pip install -e .
# Optional tools for new docking and transformer-based atom mapping:
pip install -e '.[docking,mapping]'
```

Existing-structure validation and MCS mapping do not require AF3, gnina,
Meeko, or RXNMapper. The `docking` extra adds Meeko; `mapping` adds RXNMapper
and its legacy `setuptools<70` requirement. AF3 / Boltz, gnina, Open Babel,
model parameters, and databases are supplied separately. Check the actual
installation with `enzyrxpair preflight --mode existing`, `--mode docking`,
or `--mode af3 --run-config af3.yaml`. These checks do not run prediction
or docking. See the `enzyme-rx-pair` skill for prerequisites and limits.

## Usage

```bash
enzyrxpair --help
```

| subcommand | purpose |
|---|---|
| `map` | RXNMapper / SLAPMapper / MCS atom mapping + forming / breaking bond extraction from a reaction SMILES |
| `predict` | Structure prediction `--steps prepare,run,collect` (single command, AF3 / Boltz backend; writes `<out>/{prepared,runs,receptors}/`) |
| `build` | Coupled R/P docking and merging from prepared receptors and a coupled-mode build YAML |
| `curate` | Source-mode-aware receptor curation: `af3 / apo / analogue / homologue / product`. Optional `--verify-smiles` runs an RDKit substructure match against the canonical SMILES |
| `validate` | Structural validation of a docked complex (bond_length / valence / ring_closure / clash / nac_distance) + SMILES↔complex atom mapping |
| `run` | Map, then build and validate when `--build-yaml` is supplied; writes SESSION_LOG + REPORT |
| `preflight` | Read-only dependency/path checks for existing structures, AF3, or docking |
| `handoff` | Validate one existing complex and package coordinates, atom mapping, hashes, and sources for review before `md-flow` |

## Quick start — one-command pipeline

```bash
enzyrxpair run \
    -r 'CCO>>CC=O' --protein-fasta protein.fasta --build-yaml build.yaml \
    --reactive-dock multiseed --backend af3 \
    --out out_dir/
```

Writes `out_dir/{map/mapping.json, build/, validate/, SESSION_LOG.md, REPORT.md}`.
Without `--build-yaml`, `run` performs mapping only. The coupled `build`
path requires a prepared receptor and box in its YAML; use `predict` first
when starting from a sequence. Validate each candidate against its own state.
`--reactive-dock` picks the NAC enforcement variant (`gauss`, `multiseed` [default],
or `tether`); `--backend` selects `af3` or `boltz`.

`pair-search` preserves native R/P components, atom identities and supplied
connection records, transforming every P atom into R's frame. Ranking requires
a complete, one-to-one correspondence between ligand heavy atoms. Reactive scoring requires
uniquely resolved PDB names through `bond_changes_named` or `--bond-atoms`;
numeric atom-map indices alone do not establish a PDB correspondence.
When every native atom corresponds uniquely, the separate `R_diagnostic.pdb`
and `P_diagnostic.pdb` files contain R records with corresponding endpoint
coordinates. Otherwise only this diagnostic is omitted, with a recorded reason.
Earlier diagnostic attempts are archived. The native P remains the product
output; product chemistry is unassessed and `accepted_for_md` is false.
Full-state acceptance also requires an authoritative mapping
from each expected component to the final PDB residues/chains; `run` reports
multicomponent states as unassessed when that mapping is unavailable.

Pair scores compare pose geometry. Their default weights are RMSD 1.0,
reactive deviation 1.0, and clash 0.0, with distance targets of 2.9 Å for R
and 1.52 Å for P. These are generic diagnostic targets, not reaction-specific
NAC criteria. Changes in ligand heavy-atom count, or atom names without an
authoritative correspondence, cause an explicit failure. Hydrogen-only
differences permit heavy-atom ranking but prevent the full-topology diagnostic.

## AF3 (or Boltz) workflow — three steps in one command

```bash
# All steps; --run-config carries AF3 install paths (af3_dir / db_dir / hmmer_bindir).
enzyrxpair predict --config build.yaml --out out/ \
    --backend af3 --run-config af3.yaml --steps prepare,run,collect

# Or split: prepare locally, run elsewhere, collect later.
enzyrxpair predict --config build.yaml --out out/ --backend af3 \
    --launcher run.sh --run-config af3.yaml --steps prepare
bash run.sh out/prepared out/runs           # or use an authorized scheduler wrapper
enzyrxpair predict --config build.yaml --out out/ --steps collect
```

`examples/af3/af3_config.example.yaml` provides a placeholder template;
fill in `af3_dir`, `db_dir`, `hmmer_bindir`, optional `model_dir` for external
weights, and any preflight commands (`module load` / `venv activate`) for your
environment.

## Receptor source modes

Same downstream contract for any starting point:

| mode | input | ligand action | pocket source |
|---|---|---|---|
| `af3` | AF3 / Boltz / Chai output complex | drop | ligand centroid |
| `apo` | apo crystal / homology model | none | `--pocket-center` (or protein bbox) |
| `analogue` | crystal with substrate analogue | drop analogue | analogue centroid |
| `homologue` | superposed homologue with bound ligand | drop ligand | ligand centroid |
| `product` | product-only crystal | **keep** ligand | ligand centroid + stripped sibling |

```bash
# Curate + verify atom order in one shot
enzyrxpair curate \
    --pdb existing_complex.pdb --mode product --ligand GPP \
    --verify-smiles 'CC(C)=CCCC(C)=CCOP(=O)(O)OP(=O)(O)O' \
    --out receptors/my_complex/
```

The JSON output adds a `verify_atom_order: {matched, n_atoms_pdb,
n_atoms_smiles, map_pdb_to_smiles}` block when `--verify-smiles` is set.

## NAC enforcement variants (`--reactive-dock`)

| variant | mechanism |
|---|---|
| `multiseed` (default) | Multi-seed gnina + configured distance filter + rerank; validate candidates independently. |
| `gauss` | gnina `--user_grid` Gaussian potential bias on the reactive atom. |
| `tether` | Bridge-bond dummy-SMILES embed + stereo enum + split + post-dock bridge removal + RDKit UFF re-relax. R/P pair supported via `coupled.bridge_dock.{R,P}` sub-blocks (different cofactor SDF + bridge atom indices per state). |

## Agent skills

See [methods, primary references, and default-value rationale](skills/enzyme-rx-pair/references/methods_and_defaults.md)
for the implemented settings and their limits. Reports should cite primary
papers for methods used and explain setting overrides and case-specific criteria.

The public entrypoint is `skills/enzyme-rx-pair/SKILL.md`. It prepares
enzyme complex candidates and a reviewed handoff to `md-flow`; MD and
trajectory analysis stay downstream. Existing specialist skills remain
available. The Python import and CLI remain `enzyrxpair`.

Copy the skill folders to Codex's user directory or Claude Code's user
directory, preserving their references and templates:

```bash
mkdir -p ~/.agents/skills
cp -R skills/*/ ~/.agents/skills/
mkdir -p ~/.claude/skills
cp -R skills/*/ ~/.claude/skills/
```

Alternatively, load the repository as a local Claude Code plugin with
`claude --plugin-dir .`. The root `plugin.json` supplies the portable Agent
Plugins manifest for current Codex/OpenAI hosts; `.claude-plugin/plugin.json`
supplies Claude Code metadata. The wheel includes the skill bundle under
`share/enzyrxpair`, and the sdist includes it under `skills/`. Copy from
`<environment-prefix>/share/enzyrxpair/skills` when using a wheel. These
are local review/install options; no marketplace publication is implied.
See [official Codex skill discovery](https://learn.chatgpt.com/docs/build-skills),
[OpenAI plugin packaging](https://developers.openai.com/plugins/build/plugins),
and [Claude Code plugin layout](https://code.claude.com/docs/en/plugins-reference).

```bash
enzyrxpair handoff --complex-pdb complex.pdb --smiles 'CCO' --ligand-chain X --source mapping.json --out candidate_bundle
```

`handoff` emits `candidate.pdb`, `validation.json`, `atom_mapping.json`,
`handoff.json`, copied source files, and `REPORT.md`. A passed candidate
is marked `candidate_for_review`; a failed candidate is retained with
status `rejected` and exit code 1. It does not start MD. Validation requires
explicit ligand CONECT bond orders and compares the full heavy-atom graph,
charge, hydrogen count, and stereochemistry; missing chemistry is not inferred
from proximity. The optional closest-distance probe is informational.

The bundled `skills/enzyme-rx-pair/assets/report-template.html` is a standalone
report template with the shared report layout, typography, tables, and light/dark
colors. Its adjacent `report-template.md` is the editable outline for candidate
comparison, validation, interpretation, and the selected handoff.

## Known limits

The helper validates one dedicated ligand chain, not protein completeness,
all cofactors, biochemical protonation, metal coordination, or force-field
readiness. Graph symmetry can leave atom-fate assignments ambiguous.
`build-rp`/`project-curated` generate reaction-coordinate projections, not
independently relaxed product structures; validate them before further use.
Real AF3 inference and full docking need external installations/resources;
stub tests establish orchestration only. No general docking benchmark or
NAC success rate is established by the unit suite.

## Tests

The CPU suite checks orchestration, atom correspondence, native endpoint
exports, and rejection of invalid chemistry. Optional curated-data tests
require their reference dataset. A real AF3 v3.0.4
inference-only smoke test completed input generation, execution, and structure
collection for a 310-residue enzyme and 1,2-dichloroethane. It used an empty MSA,
no templates, one seed, and one diffusion sample. This verifies the execution
path, not prediction accuracy or database search. A real 2DHC/DCE CPU gnina
smoke test also completed Meeko preparation, docking, chemical validation, and
handoff with provenance (one seed, one returned pose). The handoff remains a
candidate for review; binding accuracy, NAC, and MD readiness were not evaluated.
The companion md-flow benchmark completed three systems with three independent
10 ns replicas each, including analysis, native-frame sampling, and reports.
Parent interventions and provisional-model limitations are recorded in that
benchmark; it does not establish docking accuracy or automatic MD readiness.

```bash
pip install -e ".[dev]"
pytest -q tests/unit            # fast, no external binaries
ENZYRXPAIR_QMMM_DIR=/<path>/QMMM \
    pytest -q tests/integration -m integration   # gated on gnina + obabel + a curated dataset
ruff check src tests
```

## License

MIT.
