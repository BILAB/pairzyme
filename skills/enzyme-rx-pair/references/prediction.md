# Prediction prerequisites and supported AF3 interface

The supported AF3 runner interface is **AlphaFold 3 v3.0.1**, emitting
`dialect: alphafold3`, JSON `version: 1`. The current upstream main branch
documents newer optional schema versions; this builder uses the supported
v1 subset deliberately. Software v3.0.1 and input JSON version 1 are distinct.
See the [pinned official input documentation](https://github.com/google-deepmind/alphafold3/blob/v3.0.1/docs/input.md)
and [official parser](https://github.com/google-deepmind/alphafold3/blob/v3.0.1/src/alphafold3/common/folding_input.py).

The builder emits protein A, separate SMILES ligands B/C/…, then per-state
CCD cofactors and shared CCD entities. Magnesium is a `ligand` with
`ccdCodes: ["MG"]`; there is no `ion` entity in this dialect. A single protein
FASTA record is supported; only its first record is consumed. Supply an
ungapped sequence without a stop symbol; multi-chain enzyme preparation
needs an independently prepared AF3 input, not silent chain omission.
`protein_templates` in build YAML is supported by Boltz; the AF3 builder
rejects it because it cannot supply the required query/template residue mappings.
Prepare an official AF3 template JSON externally when templates are needed.

Prerequisites are separately supplied AF3 code/environment, officially
obtained model parameters and databases, HMMER binaries, and compatible
GPU/CUDA resources. Do not distribute parameters or assume repository MIT
licensing covers AF3, model weights or databases. Consult
[AF3 installation and access](https://github.com/google-deepmind/alphafold3/tree/v3.0.1).

Run in the activated prediction environment, or use an absolute AF3 Python
path. `preflight` in the config is a trusted shell activation block executed
by the runner; the diagnostic below does not execute it. Activate required
modules/environments first when checking prerequisites.

```bash
enzyrxpair preflight --mode af3 --run-config af3.yaml
enzyrxpair predict --config build.yaml --out prediction --backend af3 --run-config af3.yaml --launcher run_af3.sh --steps prepare
bash run_af3.sh prediction/prepared prediction/runs
enzyrxpair predict --out prediction --steps collect prediction/runs
```

The launcher requires both directory arguments and is not a scheduler
submission script. Submit it only through an authorized site wrapper.
`examples/af3/af3_config.example.yaml` specifies `af3_dir`, `db_dir`,
`hmmer_bindir`, optional `python`, `preflight`, and `extra_args`.
The runner expects weights beneath `<af3_dir>/models` by default. Set
`model_dir` in the run config when weights live elsewhere; preflight and
execution then check and use the same directory.

For a local invocation, `predict --steps run --config build.yaml --out
prediction --run-config af3.yaml` records the input hash, exact argv,
return code and full stdout/stderr per job. It resumes only matching
successful run records with a nonempty final model. Partial/populated
directories are refused; retain them and retry in a fresh output tree.
The shell launcher refuses any populated per-job output and returns
nonzero if any job fails or lacks a final model. Preserve launcher and
input hashes, code commit, weights/database release identifiers and logs
as provenance. A final model file establishes output presence only;
inspect chemistry and model confidence independently before acceptance.

Preflight checks imports, paths and executable version probes only. It
does not establish AF3 database completeness, parameter compatibility,
GPU fit, real prediction success or scientific accuracy. Perform a real
small prediction on the deployment host before a release claims that route.

Boltz prepare/run/collect remains available via `--backend boltz`; the
runner uses the [v2.2.1 CLI's `--seed` interface](https://github.com/jwohlwend/boltz/blob/v2.2.1/src/boltz/main.py)
and propagates each prepared filename's `_seedN` value. Do not override it
in `extra_args`; use the input `seeds` list. Check installed CLI help and
record the actual Boltz version and model/checkpoint. This optional backend
has no real-inference validation in the local unit suite.
