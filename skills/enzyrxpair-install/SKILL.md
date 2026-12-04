---
name: enzyrxpair-install
description: Conda environment for enzyrxpair — Python 3.11 + gnina (yhori991 channel) + obabel + meeko + RDKit + RXNMapper, with the `setuptools<70` quirk required by RXNMapper. TRIGGER on install / dependency / environment / `Module pkg_resources not found` errors. SKIP for AF3 cluster setup (cluster-specific) and runtime defaults — sibling skills.
---

# Install

## Conda environment

Use an existing compatible environment when available. The package's core
supports existing-structure validation and MCS mapping. New docking needs
the `[docking]` extra plus external gnina and Open Babel binaries; transformer
mapping needs the `[mapping]` extra. AF3/Boltz are separate installations.
CPU docking uses `--cnn_scoring=none` (the package default). A CUDA driver
alone does not establish compatibility with a particular gnina build.

```bash
conda create -n <env_name> -c conda-forge python=3.11 pip rdkit
conda activate <env_name>
pip install -e .
pip install -e '.[docking,mapping]'
```

For docking, separately provision `gnina` and `obabel` binaries using their
upstream installation instructions and make them available on PATH.

The package does not download gnina. RXNMapper may fetch its model when
first instantiated; keep it optional for existing-structure workflows.

## Known quirk: `setuptools<70`

The optional RXNMapper dependency uses legacy `pkg_resources` imports.
The `[mapping]` extra retains the repository's `setuptools<70` compatibility
constraint. It is not imposed on existing-structure or MCS-only users.

Symptom (when the pin is missing):

```
ModuleNotFoundError: No module named 'pkg_resources'
```

Fix (one-shot recovery):

```bash
pip install 'setuptools<70'
```

## Dependency map

| Package | Used by | Notes |
|---|---|---|
| `gnina` | `docking/gnina.py` | subprocess; `gnina --version` to confirm |
| `openbabel` (`obabel`) | `docking/receptor_prep.py`, ligand-prep cascade | subprocess; `obabel -V` |
| `rdkit` | AAM, `docking/meeko_prep.py`, `aam/atom_order.py` | Python; conda-forge build |
| `meeko` | `docking/meeko_prep.py` | depends on `gemmi` |
| `gemmi` | meeko + `validation/structure_io` (mmCIF input) | conda-forge build |
| `rxnmapper` | `aam/rxnmapper_wrap.py` | requires `setuptools<70` (see above) |

## Verifying the install

```bash
enzyrxpair --version
enzyrxpair --help
enzyrxpair preflight --mode existing
enzyrxpair preflight --mode docking
enzyrxpair preflight --mode af3 --run-config af3.yaml
```

Preflight reports dependencies/paths only; it does not prove inference or
docking. See `enzyme-rx-pair` for Codex/Claude skill/plugin installation.

`pytest -q` (after `pip install -e ".[dev,docking]"`) runs the unit suite; the
integration suite is gated on `ENZYRXPAIR_QMMM_DIR` plus `gnina` /
`obabel` in `PATH`:

```bash
pytest -q                                     # unit only
ENZYRXPAIR_QMMM_DIR=/<path>/QMMM \
    pytest -q tests/integration -m integration
```
