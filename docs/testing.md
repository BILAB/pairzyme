# Tests

```bash
pip install -e ".[dev]"
pytest -q tests/unit            # fast, no external binaries
PAIRZYME_QMMM_DIR=/<path>/QMMM \
    pytest -q tests/integration -m integration   # gated on gnina + obabel + a curated dataset
ruff check src tests skills
```

The CPU suite checks orchestration, atom correspondence, native endpoint exports, and rejection of invalid chemistry. Optional curated-data tests require their reference dataset.

## Smoke runs

- **AF3.** A real AF3 v3.0.4 inference-only smoke test completed input generation, execution, and structure collection for a 310-residue enzyme and 1,2-dichloroethane. It used an empty MSA, no templates, one seed, and one diffusion sample. This verifies the execution path, not prediction accuracy or database search.
- **gnina.** A real 2DHC/DCE CPU gnina smoke test completed Meeko preparation, docking, chemical validation, and handoff with provenance (one seed, one returned pose). The handoff remains a candidate for review; binding accuracy, NAC, and MD readiness were not evaluated.
- **mdflow.** The companion mdflow benchmark completed three systems with three independent 10 ns replicas each, including analysis, native-frame sampling, and reports. Parent interventions and provisional-model limitations are recorded in that benchmark; it does not establish docking accuracy or automatic MD readiness.
