# Limitations

- Validation covers the molecules of the reaction. It does not check protein completeness, cofactors that do not react, biochemical protonation, metal coordination, or force-field readiness.
- P is a geometric construction in the pocket of R: the protein does not move and the force field has no electrostatics. Its energy terms do not rank candidates or mechanisms.
- `cofold` needs the reacting atoms as input and does not find the mechanism. Wrong reacting atoms can pass its checks.
- `paths` prefers the smallest motion of the substrate, which can also occur between two wrong places. Reactions in which the substrate turns around break its assumption; set `large_motion`.
- A distance within the threshold does not make a pose reactive. Check the angles and the surrounding residues against the known mechanism.
- `mdflow-input` parameterizes free molecules only. A modified residue of the protein chain, such as a covalent intermediate, needs your own prep and frcmod files. So does a cofactor with several charged groups if the AM1 calculation of its charges does not converge; NADP⁺ is an example.
- Graph symmetry can leave atom-fate assignments ambiguous.
- `build-rp` / `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use.
- Real AF3 inference and full docking need external installations/resources; stub tests establish orchestration only.
- No general docking benchmark or NAC success rate is established by the unit suite.

What the tests and smoke runs cover: [Tests](testing.md).
