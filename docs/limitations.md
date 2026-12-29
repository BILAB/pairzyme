# Limitations

## Prediction and docking

- `cofold` needs the reacting atoms as input and does not find the mechanism. Wrong reacting atoms can pass its checks.
- `paths` prefers the smallest motion of the substrate, which can also occur between two wrong places. Reactions in which the substrate turns around break its assumption; set `large_motion: true`.
- In the default `build` mode, P is a geometric construction in the pocket of R: the protein does not move (`--relax` relaxes nearby side chains, and `tether` docks states independently) and the force field has no electrostatics. Its UFF energy terms do not rank candidates or mechanisms.
- A distance within the threshold does not make a pose reactive. Check the angles and the surrounding residues against the known mechanism.

## Validation and diagnostics

- Validation covers the molecules of the reaction. It does not check protein completeness, cofactors that do not react, biochemical protonation, metal coordination, or force-field readiness.
- Graph symmetry can leave atom-fate assignments ambiguous.
- `build-rp` and `project-curated` generate reaction-coordinate projections, not independently relaxed product structures; validate them before further use.

## MD handoff and testing

- `mdflow-input` parameterizes free molecules only. A modified residue of the protein chain, such as a covalent intermediate, needs your own `prep` and `frcmod` files. So does a cofactor with several charged groups if the AM1 calculation of its charges does not converge (NADP⁺ is an example).
- Real AF3 inference and full docking need external installations and resources; stub tests establish orchestration only.
- No general docking benchmark or NAC success rate is established by the unit suite.

What the tests and smoke runs cover: [Tests](testing.md).
