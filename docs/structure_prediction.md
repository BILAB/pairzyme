# Structure Prediction (AF3 or Boltz)

`enzyrxpair predict` runs three steps in one command: `prepare` (backend input files), `run` (AF3 or Boltz), and `collect` (curated receptors).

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

## Output

| Directory | Content |
|---|---|
| `<out>/prepared/` | Backend-specific input files (AF3 JSON / Boltz YAML) |
| `<out>/runs/` | Per-job backend output directories |
| `<out>/receptors/` | Curated `receptor.pdb` + `pocket.json` per model |

`--steps collect` with positional inputs (PDB / CIF files or directories) curates an existing prediction set without running the predictor again.

## AF3 run config

[`examples/af3/af3_config.example.yaml`](../examples/af3/af3_config.example.yaml) provides a placeholder template. Fill in `af3_dir`, `db_dir`, `hmmer_bindir`, optional `model_dir` for external weights, and any preflight commands (`module load` / `venv activate`) for your environment. Check it with `enzyrxpair preflight --mode af3 --run-config af3.yaml` ([Installation](installation.md#preflight)).
