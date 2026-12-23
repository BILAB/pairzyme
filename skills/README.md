# Agent Skills for `pairzyme`

This folder contains skills that AI agent interfaces (Claude Code, Cursor,
etc.) recognise as orientation aids for using the `pairzyme` CLI and
Python API.

| Skill | Topic |
|---|---|
| `pairzyme` | Public entrypoint: existing structures, prediction/docking prerequisites, chemical validation and a reviewed handoff to md-flow |
| `pairzyme-overview` | What pairzyme is, when to use it, how it differs from gnina / AF3 alone |
| `pairzyme-cli` | Per-subcommand reference (map / predict / build / curate / validate / run) plus flag conventions |
| `pairzyme-receptor-modes` | The five source modes — `af3 / apo / analogue / homologue / product` — and their ligand / pocket semantics |
| `pairzyme-af3` | AF3 backend detail — `predict --steps prepare,run,collect` (single command, JSON schema, config-driven launcher, variadic collect of AF3 / ColabFold / Boltz / Chai PDB or mmCIF) |
| `pairzyme-install` | Conda environment, `yhori991` gnina channel, `setuptools<70` quirk |
| `pairzyme-reaction-mapping` | Agent-judged atom-mapping validation + R/P projection: enumerate every auto-mapper candidate, judge against a *supplied* mechanism (user reference or QM/MM oracle — literature retrieval out of scope), reconcile, project |

Copy each skill folder from `skills/` to `~/.agents/skills/` (Codex)
or `~/.claude/skills/` (Claude Code), preserving supporting files. The
repository also supplies portable/OpenAI and Claude plugin manifests;
see the root README for local loading and wheel locations. For
version-sensitive defaults (gnina parameters,
scoring weights, threshold cutoffs), agents should grep
`src/pairzyme/defaults.py` directly — that file is the single source
of truth.
