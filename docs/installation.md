# Installation

## Python package

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit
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

AF3 / Boltz, gnina, Open Babel, model parameters, and databases are supplied separately. AF3 install paths go in a run config YAML; [`examples/af3/af3_config.example.yaml`](../examples/af3/af3_config.example.yaml) is a placeholder template (see [Structure prediction](structure_prediction.md)).

## Preflight

`preflight` checks the installation without running prediction or docking:

```bash
enzyrxpair preflight --mode existing                    # rdkit, numpy, gemmi
enzyrxpair preflight --mode docking                     # + Meeko, gnina, obabel
enzyrxpair preflight --mode af3 --run-config af3.yaml   # + AF3 runner, models, databases, HMMER binaries
```

It prints a JSON report and exits with code 1 when any check fails. The checks cover dependencies and paths only; AF3 GPU use, weights, database completeness and docking quality are not tested.

See the `enzy-rx-pair` skill ([`skills/enzy-rx-pair/SKILL.md`](../skills/enzy-rx-pair/SKILL.md)) for prerequisites and limits.
