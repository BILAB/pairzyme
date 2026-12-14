# Limitations

- The helper validates one dedicated ligand chain, not protein completeness, all cofactors, biochemical protonation, metal coordination, or force-field readiness.
- Graph symmetry can leave atom-fate assignments ambiguous.
- `build-rp` / `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use.
- Real AF3 inference and full docking need external installations/resources; stub tests establish orchestration only.
- No general docking benchmark or NAC success rate is established by the unit suite.

What the tests and smoke runs cover: [Tests](testing.md).
