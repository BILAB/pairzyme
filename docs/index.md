# Documentation

English | [日本語](index.ja.md)

Start with the [README](../README.md) for the workflow diagram, installation, and the first run.

| Page | Content |
|---|---|
| [Installation](installation.md) | Conda environment, optional extras (`docking`, `mapping`, `dev`), external tools, `preflight` |
| [Workflow](workflow.md) | Route A (`paths`), Route B (`predict`/`curate` then `run`: `map` → `build` → `validate`), and the handoff to mdflow |
| [Paths of least motion](paths.md) | `paths`: restrained Boltz-2 and gnina across all states (R, IM, P), filtering, factored symmetry, runners-up |
| [Atom mapping](atom_mapping.md) | `map`: `rxnmapper`, `slap`, `mcs`, `given`, `auto`, and bond-change analysis |
| [Structure prediction](structure_prediction.md) | `predict`: `prepare` → `run` → `collect` for AF3 or Boltz, launcher scripts, AF3 run config |
| [Receptor source modes](receptor_modes.md) | `curate`: five input modes (`af3`, `apo`, `analogue`, `homologue`, `product`), pocket boxes, `--verify-smiles` |
| [Docking](docking.md) | `build` and `select-pose`: single-molecule R/P placement, multi-molecule `assembly`, and reactive docking (`multiseed`, `gauss`, `tether`) |
| [Single-state co-folding](solo.md) | `solo`: single-state reactant prediction with free Boltz-2 first (restrained only if none fits), reactive limits, and the 1.0 Å agreement gate |
| [Validation and handoff](validation_and_handoff.md) | `validate`, `handoff`, `add-ligand-conect`, `cofactor-state`, `check-stereo`, `mdflow-input`, `mdflow-restraints`, and report templates |
| [Pair diagnostics](pair_diagnostics.md) | `pair-prepare`, `pair-search`, `build-rp`, `project-curated`, `validate-oracle` |
| [Agent skills](agent_skills.md) | Installing `skills/` for Claude Code or Codex, or loading the repository as a local Claude Code plugin |
| [Limitations](limitations.md) | Scope limits for prediction, docking, chemical validation, and MD handoff |
| [Tests](testing.md) | Unit and integration test commands, `ruff` lint, and recorded smoke runs |
