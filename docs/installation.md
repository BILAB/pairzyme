# Installation

## Python package

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit openbabel
conda activate <env_name>
pip install -e .
# Optional tools for new docking and transformer-based atom mapping:
pip install -e '.[docking,mapping]'
```

| Extra | Adds | Needed for |
|---|---|---|
| (none) | RDKit, gemmi, NumPy and the CLI | Existing-structure validation, MCS mapping |
| `docking` | Meeko | New docking with gnina |
| `mapping` | RXNMapper and its legacy `setuptools<70` requirement | `map --mapper rxnmapper` (default) and `auto` |
| `dev` | pytest, pytest-cov, ruff | [Tests](testing.md) |

Existing-structure validation and MCS mapping do not require AF3, gnina, Meeko, or RXNMapper.

## External tools

gnina, AF3 / Boltz, model parameters, and databases are supplied separately:

- **AF3 (`predict`).** Put install paths in a run config YAML; [`examples/af3/af3_config.example.yaml`](../examples/af3/af3_config.example.yaml) is a placeholder template ([Structure prediction](structure_prediction.md)).
- **Restrained Boltz-2 (`paths` and `solo`).** Requires [boltz_restr](https://github.com/cddlab/boltz_restr) and [RGI-toolkit](https://github.com/cddlab/rgi_toolkit) in the Boltz-2 Python environment passed to `--boltz-python` ([Single-state co-folding](solo.md#installation)).

## Preflight

`preflight` checks the installation without running prediction or docking:

```bash
pairzyme preflight --mode existing                    # rdkit, numpy, gemmi
pairzyme preflight --mode docking                     # + Meeko, gnina, obabel
pairzyme preflight --mode af3 --run-config af3.yaml   # + AF3 runner, models, databases, HMMER binaries
```

In AF3 mode, it runs the `preflight` commands from the run config before checking the runner's Python and paths. It prints a JSON report and exits with code 1 when any check fails. The checks cover dependencies and paths only; AF3 GPU use, weights, database completeness and docking quality are not tested.

See the `pairzyme` skill ([`skills/pairzyme/SKILL.md`](../skills/pairzyme/SKILL.md)) for prerequisites and limits.
