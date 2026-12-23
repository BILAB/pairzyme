---
name: pairzyme-af3
description: AF3 backend detail for pairzyme. The `predict` cmd with `--steps prepare,run,collect` drives `prepare → run → collect` for AF3 (or Boltz). AF3 install paths, hmmer / database / preflight live entirely in a user-supplied YAML config so the distribution stays site-agnostic. TRIGGER when the user mentions AF3 / `predict --steps` / config-driven AF3 launcher. SKIP for the receptor source modes — sibling skill `pairzyme-receptor-modes` has the matrix.
---

# AF3 backend workflow

`pairzyme predict` is a single command with `--steps prepare,run,collect`
(default = all three). AF3 is the default backend; `--backend boltz`
selects the alternative.

## Pipeline

```
pairzyme predict --config build.yaml --out out/ --backend af3 \
        --run-config af3.yaml --steps prepare,run,collect

  out/prepared/                   ← --steps prepare writes per-(state,seed) AF3 JSON
  out/runs/                       ← --steps run    invokes AF3 per JSON
  out/receptors/                  ← --steps collect curates per-job PDB/CIF → receptor.pdb + pocket.json
```

Three steps, all composable. Pass any subset to `--steps`:

```bash
# Local one-shot:
pairzyme predict --config build.yaml --out out/ \
    --backend af3 --run-config af3.yaml --steps prepare,run,collect

# Prepare locally, run on cluster, collect later:
pairzyme predict --config build.yaml --out out/ \
    --backend af3 --launcher run.sh --run-config af3.yaml --steps prepare
bash run.sh out/prepared out/runs
pairzyme predict --config build.yaml --out out/ --steps collect

# Curate an existing prediction set without re-running:
pairzyme predict --out out/ --steps collect <external_af3_output>/
```

`--launcher run.sh` (AF3 only) bakes a hand-runnable bash script with all
your paths inlined; it requires INPUT_DIR and OUTPUT_DIR arguments and
refuses populated per-job output directories. Any failed job makes its
exit code nonzero. Use a scheduler wrapper for resource allocation.

## YAML AF3 run config (`--run-config`)

Required: `af3_dir`, `db_dir`, `hmmer_bindir`. Optional: `python`, `model_dir`,
`preflight`, `extra_args`. `examples/af3/af3_config.example.yaml` ships
a placeholder template.

```yaml
af3:
  python: python3.11
  af3_dir: /<path>/alphafold3/v3.0.1     # contains run_alphafold.py
  model_dir: /<path>/alphafold3/models  # optional, defaults to af3_dir/models
  db_dir: /<path>/public_database
  hmmer_bindir: /<path>/hmmer/3.4/bin
  preflight: |
    module load cuda/<ver> python<ver> gcc/<ver>
    source /<path>/alphafold3/v3.0.1/.venv/bin/activate
  extra_args: []
```

`build_command` assembles the full AF3 invocation:

```
<python> <af3_dir>/run_alphafold.py \
  --jackhmmer_binary_path=<hmmer_bindir>/jackhmmer \
  --nhmmer_binary_path=<hmmer_bindir>/nhmmer \
  --hmmalign_binary_path=<hmmer_bindir>/hmmalign \
  --hmmsearch_binary_path=<hmmer_bindir>/hmmsearch \
  --hmmbuild_binary_path=<hmmer_bindir>/hmmbuild \
  --db_dir=<db_dir> \
  --model_dir=<af3_dir>/models \
  --json_path=<json> \
  --output_dir=<output_dir> \
  <extra_args>
```

`predict --steps run` wraps this in `bash -c '<preflight>\nexec <command>'`,
so `module load` / `conda activate` / venv source in the `preflight` block
take effect each invocation.

## `prepare` step output (per (state, seed) JSON)

```json
{
  "name": "<case>_<state>_seed<n>",
  "modelSeeds": [<n>],
  "sequences": [
    {"protein": {"id": "A", "sequence": "<FASTA>"}},
    {"ligand":  {"id": "B", "smiles": "<state SMILES>"}},
    {"ligand":  {"id": "C", "ccdCodes": ["MG"]}}
  ],
  "dialect": "alphafold3",
  "version": 1
}
```

The supported runner is AF3 v3.0.1; its official parser accepts this
version 1 subset. Chain IDs in this builder use successive uppercase
letters. State compositions from the YAML supply shared CCD entities,
each emitted as `{"ligand": {"id": "C", "ccdCodes": ["MG"]}}`
with a unique ID. There is no `ion` entity type in this dialect. Inspect the
curator-side keep-list via
`python -c "import pairzyme.defaults as d; print(d.DEFAULT_KEEP_STATIC_ENTITIES)"`.

## `collect` step — accepts directories *or* multiple structure files

When `--steps collect` runs alone (no prepare/run in the same call),
positional `INPUTS` may be passed:

```bash
# Collect every PDB / CIF inside an AF3 output tree
pairzyme predict --out out/ --steps collect af3_output/

# Hand-pick ColabFold ranked CIFs
pairzyme predict --out out/ --steps collect rank_001.cif rank_002.cif

# Mix directory + extra files
pairzyme predict --out out/ --steps collect af3_output/ extra_model.cif
```

When `collect` runs after `prepare,run` in the same invocation, it
defaults to consuming `<out>/runs/` (no positional arg needed).

CIF input is parsed via gemmi and re-emitted as PDB-format text so the
downstream gnina / obabel / meeko consumers can read it without further
conversion. The curated output layout (receptor.pdb / stripped.pdb /
pocket.json / receptor_meta.json) is the same as for any other receptor
source — see sibling skill `pairzyme-receptor-modes` for the full
contract.

## Python API

```python
from pairzyme.af3.config import AF3RunConfig
from pairzyme.af3.local_runner import run_af3_jobs, write_launcher

cfg = AF3RunConfig.from_yaml("af3.yaml")

# In-process subprocess loop
results = run_af3_jobs("af3_input/", "af3_output/", cfg, timeout=None)
for r in results:
    print(r.json_path.name, r.returncode)

# Bake a hand-runnable launcher (no scheduler-specific shebangs / lines)
write_launcher("run_af3.sh", cfg)
```

## Failure modes

| Symptom | Likely cause |
|---|---|
| `predict --steps prepare` rejects FASTA | invalid amino-acid characters, gaps or stop symbols; supply an ungapped sequence |
| `predict --steps run` raises "missing required field" | YAML run-config lacks `af3_dir` / `db_dir` / `hmmer_bindir` |
| AF3 immediately fails with "module not found" | `preflight` block missing the right `module load` / `conda activate`; check `bash -c "<preflight>; which python"` from a shell |
| `predict --steps collect` exits with code 1 after collecting zero models | input file had nothing in the protein / static-entity bucket — verify the AF3 sub-directory contains at least one `.pdb` or `.cif` |
| Curated `pocket_center` is far from expected pocket | ligand resname auto-detection picked a wrong residue; pass `--ligand-resname` explicitly |

Run `pairzyme preflight --mode af3 --run-config af3.yaml` before inference. The check runs the configured environment commands before checking Python.
The Python runner resumes only a matching successful run.json with a final
model; incomplete outputs are refused. Read the public `pairzyme`
skill's prediction reference for external prerequisites and provenance.
Official schema: https://github.com/google-deepmind/alphafold3/blob/v3.0.1/docs/input.md
