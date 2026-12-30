# Methods, primary references, and defaults

Source file names below are repository paths, not bundle-relative links. For an installed package, locate a module with `python -c "import inspect, pairzyme.defaults as m; print(inspect.getfile(m))"`; the corresponding modules ship in the package.

Distinguish three sources of settings:

- **Documented software defaults** apply to a particular program and version,
  within its evaluated conditions.
- **Implementation heuristics** control search, ranking, or structural screening.
  Historical mechanism-specific targets belong here; the papers below do not
  validate them for arbitrary enzymes.
- **Case-specific scientific criteria** need primary evidence for the reaction,
  chemical state, and named atoms being studied. Record that source and its
  applicable conditions before using a criterion for acceptance.

Code paths below are relative to the source repository. Preserve its revision
with a run; a separately installed skill may not contain the Python source.

## Primary references and scope

Physical pages count from the first PDF page, including unnumbered Methods
and Extended Data pages.

| Method | Primary source | Physical pages and figures |
|---|---|---|
| GNINA | McNutt et al. (2021), *GNINA 1.0: molecular docking with deep learning*, Journal of Cheminformatics 13, 43. [DOI: 10.1186/s13321-021-00522-2](https://doi.org/10.1186/s13321-021-00522-2) | pp. 3–8: pipeline, CNN modes and evaluation; Fig. 1 on p. 3. pp. 11–13: search settings, Figs. 7 and 9 on pp. 12 and 13. pp. 12–18: whole-protein, flexibility and confidence limitations. |
| AF3 | Abramson et al. (2024), *Accurate structure prediction of biomolecular interactions with AlphaFold 3*, Nature 630, 493–500. [DOI: 10.1038/s41586-024-07487-w](https://doi.org/10.1038/s41586-024-07487-w) | pp. 1–5: scope and evaluations; Fig. 1 on p. 2. pp. 5–7: confidence and limitations; Figs. 4 and 5 on pp. 6 and 7. pp. 9–10: inference/PoseBusters protocols. p. 18: Extended Data Fig. 7, MSA depth. |

GNINA 1.0 evaluates recovery of experimental poses, defining success by
RMSD < 2 Å (p. 6). Its default uses CNN rescoring; `cnn_scoring=none`
disables those models (pp. 4, 7). Exhaustiveness 8 balances runtime and pose
recovery for a defined pocket (pp. 11–12, Fig. 7); whole-protein searches
benefit from more sampling (pp. 12–14, Fig. 10). The paper's pose ranking
results do not establish catalytic geometry or biological substrate identity.

AF3 jointly predicts complexes containing proteins, nucleic acids, ligands,
ions and modifications. Its usual paper protocol ranks 25 predictions:
five model seeds with five diffusion samples each (pp. 2, 9–10). It does not
justify specific numerical seed IDs. Confidence tracks structural error
(Fig. 4), while chirality errors, clashes, hallucinated order and incomplete
conformational coverage remain (pp. 5–7, Fig. 5). Multiple seeds do not
represent a solution ensemble (p. 6). MSA depth affects accuracy (p. 18,
Extended Data Fig. 7). Confidence alone does not establish catalytic
competence, binding free energy or biological substrate identity.

## Prediction and docking defaults

Constants are defined in
`src/pairzyme/defaults.py`.
Consumers matter: a declared constant need not control every CLI route.

| Setting | Value and actual consumer | Rationale and limits |
|---|---|---|
| AF3 builder seeds | `DEFAULT_AF3_SEEDS = [1, 2, 3, 4, 5]`; `src/pairzyme/af3/json_builder.py`, `write_jobs(seeds=None)` | Reproducible implementation choice; one JSON per state and seed. The paper's multiple-prediction protocol does not calibrate these IDs. |
| Prediction CLI seeds | `src/pairzyme/common/yaml_loader.py`, `load_config`; `src/pairzyme/common/run_inputs.py`, `RunInputs`; `src/pairzyme/backends/af3.py`, `AF3Backend.prepare` | YAML must supply a nonempty `seeds` list. This route passes it explicitly and does not use the builder's fallback. |
| AF3 diffusion samples | `src/pairzyme/af3/config.py`, `AF3RunConfig.build_command` | The wrapper sets no sample count; the installed AF3 default applies unless overridden through `extra_args`. Record the effective count. |
| GNINA modes | `DEFAULT_GNINA_NUM_MODES = 50`; `src/pairzyme/docking/gnina.py`, `run_gnina`; `src/pairzyme/docking/coupled.py`, `CoupledRunSpec` | Package search-pool choice, not the paper's default. GNINA 1.0 uses `num_modes=9`; its `num_mc_saved=50` is a different setting (pp. 7–8, 11–13, 18). Returned counts can be smaller than requested. |
| GNINA exhaustiveness | `DEFAULT_GNINA_EXHAUSTIVENESS = 8`; the same consumers | Matches GNINA 1.0's documented defined-pocket default. Its benchmark rationale is conditional on the published protocol, not a validation of this entire workflow. |
| GNINA CNN mode | `DEFAULT_GNINA_CNN_SCORING = "none"`; `run_gnina` | CPU-oriented wrapper setting. The paper's CNN improvements cannot be claimed for this route. |
| GNINA seed and CPU | `run_gnina`: `seed=42`, `cpu=8`; `CoupledRunSpec`: `seed=42`, `cpu=4` | Reproducibility/resource choices, without a paper-derived accuracy guarantee. `score_only` takes precedence over `minimize`; these modes perform no global search. |
| Ligand preparation | `src/pairzyme/docking/meeko_prep.py`, `smiles_to_3d_mol` and `write_ligand_pdbqt`: `seed=42` | RDKit embedding then MMFF optimization initializes coordinates. `mol_to_pdbqt_string` calls `MoleculePreparation()` without overrides and writes its first setup with `PDBQTWriterLegacy`. Require a single fragment and explicit H. Record the [Meeko](https://github.com/forlilab/Meeko) version; PDBQT preparation does not derive MD parameters or validate catalytic geometry. |
| Poses kept | `DEFAULT_COUPLED_TOP_SEED = 5`; `CoupledRunSpec.top_seed`, `run_coupled` | Budget, without a published optimality claim. |
| Beam search | `DEFAULT_POSE_TOP_K = 10`, `DEFAULT_BEAM_SIZE = 30`; `src/pairzyme/scoring/beam_search.py`, `beam_search_paths` | Per-pool cap and beam width for this API, distinct from pair-search output count. |
| Pair-search output | `DEFAULT_PAIR_SEARCH_TOP_K = 5`; `src/pairzyme/cli.py`, `pair_search` | Output cap for diagnostic R/P comparisons, without a success-rate interpretation. |

`DEFAULT_PAIR_SEARCH_NUM_RECEPTORS = 5`,
`DEFAULT_PAIR_SEARCH_NUM_POSES = 100`, and
`DEFAULT_PAIR_SEARCH_REACTIVE_DOCK = ("multiseed",)` are declared but not
consumed by the current CLI. `pair-prepare` uses the supplied receptor pool,
optional `--max-receptors`, and YAML `coupled.top_seed` (5 if absent);
`--num-poses` overrides that retained count. Do not report the unused 100
constant as an effective GNINA mode count. `build` uses the search whose block
is in the YAML, or `--reactive-dock`.

The AF3 builder consumes only the first FASTA record and emits one protein
with separate SMILES/CCD ligands, JSON dialect `alphafold3`, version 1.
`AF3Backend.prepare` rejects `protein_templates` and does not enforce
distance restraints. The supported interface is documented against
[AF3 v3.0.1 input definitions](https://github.com/google-deepmind/alphafold3/blob/v3.0.1/docs/input.md).
Record input-schema, software, parameter and database versions separately.

## Mechanism-specific heuristics and ranking weights

Neither primary paper above calibrates these package settings.

| Setting | Value and source | Interpretation |
|---|---|---|
| Pair-search targets | `DEFAULT_PAIR_SEARCH_NAC_TARGET_A = 2.9 Å`, `DEFAULT_PAIR_SEARCH_BOND_TARGET_A = 1.52 Å`; `src/pairzyme/scoring/pair_reactive.py`, `compute_pair_reactive_deviation*` | Historical mechanism-specific targets: the source describes cofactor CE-to-target proximity and an sp3 C–C product bond. The implementation applies them to mapped bond changes using the forming or breaking label. They are not universal NAC or bond criteria for other elements, bond orders or proton transfers. |
| Pair-search weights | `DEFAULT_PAIR_SEARCH_W_RMSD = 1.0`, `DEFAULT_PAIR_SEARCH_W_REACT = 1.0`, `DEFAULT_PAIR_SEARCH_W_CLASH = 0.0`; `src/pairzyme/pair_selection/score.py`, `pair_score` | Lower is preferred: weighted ligand RMSD after receptor alignment + absolute reactive-distance deviations + clash counts. `pair-search` counts ligand–receptor clashes in both endpoints when `--w-clash` is nonzero. The sum is not a free energy. |
| Common-substructure mapping (`--mapper mcs`) | `src/pairzyme/aam/minimal_change.py`, `map_minimal_change` | The mapping with the fewest broken and formed bonds between heavy atoms (principle of minimum chemical distance, Jochum, Gasteiger and Ugi 1980, doi:10.1002/anie.198004953), found as a maximum common edge subgraph (RASCAL, Raymond, Gardiner and Willett 2002, doi:10.1093/comjnl/45.6.631; RDKit RascalMCES). Alternatives move at most one hydrogen more (`_COST_MARGIN`), an implementation choice. The fewest bonds are not proof of a mechanism. |
| Several molecules per state | `DEFAULT_ASSEMBLY_*` in `src/pairzyme/defaults.py`; `docking/assembly.py`, `run_assembly` | 10 gnina seeds, 5 arrangements kept; distances as multipass (≤ 5.0 Å, target 3.0 Å, 1 kcal/mol per Å). In the relaxation, heavy atoms repel below 0.85 × the sum of their vdW radii, which leaves hydrogen bonds free, and atoms within 3.0 Å of a metal keep that distance. These are implementation choices, not acceptance criteria. |
| Multipass search | `src/pairzyme/docking/multipass_seed.py`, `MultipassSpec`: 30 seeds starting at 1; the best 3 poses are kept | Search budget, distinct from the AF3 seeds and from the single-run seed 42. |
| Multipass distance | The same source: `nac_threshold_aa=5.0`, `nac_target_aa=3.0`, `nac_score_weight=1.0`; the reacting atom (`cofactor_resname`, `cofactor_atom_name`) has no default | Poses up to 5.0 Å are kept and ranked by affinity + weight × abs(distance − 3.0 Å). `pass_rate` in `multipass_histogram.json` counts every pose that gnina returned. Separate from pair-search's 2.9 Å target; not a definition of a near-attack conformation. |
| Multipass angle | The same source: `cofactor_leaving_atom_name`, `acceptor_leaving_index`, `nac_angle_min_deg`, all off | With a leaving atom, the angle leaving – reacting – ligand atom of every pose is written to `multipass_histogram.json`; `nac_angle_min_deg` filters by it, for the same ligand atom as the distance. No threshold is supplied: published examples are S–C–O > 165° for COMT (Lau & Bruice 1998) and 180° ± 15° for PRMT1 (Price 2021). |
| Pose selection | `DEFAULT_IN_LINE_ANGLE_MIN_DEG = 150°`; `src/pairzyme/pose_select.py`, `scan_poses`, `choose` | `select-pose` keeps poses within 5.0 Å and, if an angle is measured, at 150° or more, a published criterion for in-line attack on phosphorus (Lee et al. 2008, doi:10.1021/ja076529e); the two examples above are for methyl transfer, which is closer to linear. It ranks them by affinity + 1 kcal/mol × abs(distance − 3.0 Å). The limit is for an in-line displacement; set `--min-angle` for any other attack. |
| Multipass final choice | `src/pairzyme/docking/coupled.py`, `run_coupled` | Candidates keep the order above; only clashes move one down. `summary.json` records `candidate_order: multipass_combined_score`. |
| State weights | `DEFAULT_WEIGHTS["state"]`: docking 1.0, clash 5.0, AF3 locator 1.5, catalytic geometry 1.5, metal coordination 1.5; `src/pairzyme/scoring/state_score.py`, `score_state` | Heuristic ranking; metal proximity is subtracted as a bonus. `_catalytic_term` targets a 4.0 Å minimum distance and `_clash_term` counts distances < 1.7 Å. These are not mechanism acceptance criteria. |
| Edge weights | `DEFAULT_WEIGHTS["edge"]`: reaction geometry 3.0, pair consistency 2.0, mapping prior 0.5; `src/pairzyme/scoring/edge_score.py`, `score_edge` | Implementation weights, not probabilities or barriers. |
| Global weights | `DEFAULT_WEIGHTS["global_"]`: centroid spread 1.0, contact continuity 1.0, mapping path consistency 1.0; `src/pairzyme/scoring/path_score.py`, `score_path_global` | Implementation weights; report components without assigning energy units to the total. |
| Metal proximity | `DEFAULT_METAL_COORD_CUTOFF_A = 3.0 Å`; `state_score._metal_coordination_term` | Counts ligand-heavy-atom/metal pairs at distance < 3.0 Å, including atoms that may not be donors. No oxidation state, coordination number or angular geometry is tested. The distance/slack comment in `defaults.py` is not a cited metal-specific validation. |
| Consistency of the states | `DEFAULT_COUPLED_MCS_WARN_AA = 2.0 Å`; `coupled.status_from_rmsd_and_clash` | MCS RMSD in the pocket frame affects a consistency label; separate from structural validation and reference comparison. |

## Structural screening and reference comparison

| Check | Actual rule and code origin | Limits |
|---|---|---|
| Ligand bond lengths | `src/pairzyme/validation/structure_check.py`, `bond_length_range`: 0.75–1.15 × the sum of the covalent radii of the two elements (Cordero et al. 2008, doi:10.1039/b801115j, as in RDKit) | Screening window by element, without bond order or mechanism. Triple bonds lie at 0.77 or above; 1036 cofactor bonds measured in crystal structures lay between 0.79 and 1.10. |
| Receptor–ligand clashes | The same source, `_check_clash`: reject any heavy-atom pair at distance ≤ 2.0 Å, or ≤ 1.7 Å between a metal and O, N or S | Fixed-distance screen; different from state-score < 1.7 Å and coupled docking's radius-based heuristic (`DEFAULT_COUPLED_CLASH_VDW_FACTOR = 0.6`). Record the check actually used. |
| Chemical identity | The same source, `validate_complex`, `_match_reference`, `_check_valence`, `_check_ring_closure` | Finite coordinates, protein presence, successful sanitization, matching heavy-atom graph, charges, H counts, rings and 3D stereochemistry. Explicit ligand CONECT bond orders are required; desired chemistry is not assigned onto the pose. A pass covers one ligand chain. |
| Closest-distance probe | The same source, `_check_nac` | Reports the closest three ligand/cofactor heavy-atom distances. It has no distance acceptance threshold: valid probe inputs return `ok=True` regardless of distance. |
| Reaction-centre error | `DEFAULT_RXN_CENTER_RMSD_THRESH_A = 0.8 Å`; `src/pairzyme/validation/reaction_success.py`, `evaluate_level1`; CLI `validate-oracle` | Despite the constant's name, this is maximum absolute candidate/reference **distance error**, not RMSD. It is an implementation tolerance without general calibration in either paper. |
| Reactive-block RMSD | `DEFAULT_HEAVY_ATOM_RMSD_THRESH_A = 1.5 Å`; the same function | Both endpoint RMSDs must be ≤ 1.5 Å after separate optimal rigid superposition. This differs from receptor-frame R/P pairing RMSD. Review atom matching and reference provenance; unmatched atoms are reported. |

`evaluate_level1` combines distance-error and RMSD checks and reports their
individual outcomes. Inspect missing-reactive-block, no-endpoint-bond-change
and matching-gap statuses before interpreting a comparison. Agreement does
not establish that the reference mechanism is correct. The papers' pose
recovery metric RMSD < 2 Å does not justify these package tolerances or
their reactive-distance and metal-proximity targets.

## Single-state co-folding (`solo`) and paths of least motion defaults

Constants are defined in `src/pairzyme/defaults.py` and consumed in `src/pairzyme/cofold/` (backing `pairzyme solo`) and `src/pairzyme/paths/`.

| Setting | Value and actual consumer | Rationale and limits |
|---|---|---|
| Co-folding seeds and samples | `COFOLD_SEEDS = (0, 1, 2, 3, 4)`, `COFOLD_SAMPLES = 5`; `src/pairzyme/cofold/run.py`, `cofold` | 25 free Boltz-2 models per reaction; restrained stage runs only when no free model fits. |
| Reactive contact limits and restraint windows | `COFOLD_LIMIT_A` / `COFOLD_WINDOW_A`: `form` ≤ 4.0 Å (2.8–3.6), `hydride` ≤ 4.0 Å (3.0–3.8) and C–H···C ≥ 120° when computable (`COFOLD_HYDRIDE_MIN_DEG`), `proton` ≤ 3.5 Å (2.6–3.4), `metal` ≤ 2.6 Å (1.9–2.4), `hat_metal` ≤ 5.0 Å (3.6–4.8), `hat_radical` ≤ 4.0 Å (3.2–3.8); `src/pairzyme/cofold/reaction.py`, `inputs.py` | Flat-bottomed RGI-toolkit restraints lie inside the acceptance limits. Passing a contact check does not prove the reaction mechanism. |
| Attack angle limits | `COFOLD_IN_LINE_MIN_DEG = 135.0°` (restraint target `COFOLD_IN_LINE_TARGET_DEG = 160.0°`), `COFOLD_CARBONYL_DEG = (75.0°, 120.0°)` (restraint 85–115°); `src/pairzyme/cofold/reaction.py`, `inputs.py` | Ground-state complex threshold (`135°`, separate from `select-pose`'s `150°` in-line cutoff); crystal transferase complexes show 138–141°. |
| Covalent bond minimum and two-heavy-atom restraint | Internal ligand bond length `< 0.7 Å` in Boltz-2 models rejected (`src/pairzyme/cofold/reaction.py`, `Reaction.fit_names` / `_wrong_bonds`); two-heavy-atom ligands held to `±4%` of ideal length (`src/pairzyme/cofold/inputs.py`, `restraints`) | Prevents collapsed two-heavy-atom ligands when RGI-toolkit skips `conformer_restraints`. |
| Substrate and non-substrate clash screens | `COFOLD_CLASH_A = 2.3 Å` (substrate heavy atoms, metals excluded), `COFOLD_RECEPTOR_CLASH_A = 1.5 Å` (non-substrate ligands; `1.5 ≤ d < 2.3 Å` kept, with warnings emitted in `paths`); `src/pairzyme/cofold/reaction.py`, `src/pairzyme/paths/run.py` | Rejects interpenetrating ligands while allowing crystallographic tight contacts on non-substrate cofactors/waters. |
| Metal ionic radii | `IONIC_RADII_A` (11 common six-coordinate ions); `src/pairzyme/cofold/launch.py`, `set_radii` | Effective ionic radii (Shannon 1976, [doi:10.1107/S0567739476001551](https://doi.org/10.1107/S0567739476001551)) replace vdW radii in RGI-toolkit's overlap term at launch so ligands are not pushed off metals. |
| Ensemble agreement gate | `COFOLD_SPREAD_A = 1.0 Å`; `src/pairzyme/cofold/run.py`, `cofold` | Median pocket-aligned (Cα within 10 Å, or whole protein if `< 4` Cα) substrate RMSD to ≥ 1 other free model. Chosen on known-structure reactions; removes most misplaced poses and some valid ones. |
| Paths candidates | `PATHS_BOLTZ_SEEDS = (0, 1, 2, 3, 4)`, `PATHS_DOCK_SEEDS = 2`, `PATHS_DOCK_MODES = 50`; `src/pairzyme/paths/run.py`, `find_paths` | Five restrained Boltz-2 models per state (usable models serve as docking receptors); each seed docks plain and pulled when an attraction is defined, or uses covalent docking at `2×` modes for protein-bound substrates (up to 1,000 poses per state). |
| Paths scoring and selection | `PATHS_STEP_LIMIT_A = 3.0 Å`, `PATHS_DOCKED_COST_A = 0.75 Å`, `PATHS_DOCK_SCORE_WEIGHT = 0.5 Å/(kcal/mol)`, `PATHS_APART_A = 2.0 Å`, `PATHS_KEEP = 8`; `src/pairzyme/paths/run.py`, `select.py` | Least-motion total combines inter-state shared-atom RMSD (under exact factored local-group symmetry) with docked cost and score penalty. A small shift is not proof of the true binding mode. |

## Execution evidence and reporting

The recorded local docking smoke used GNINA `develop:8b86dbe` (build date
30 September 2025; conda package 1.3.2) and Meeko 0.8.0, distinct from the
paper's GNINA 1.0. It used seed 17, `num_modes=1`, `exhaustiveness=8`,
`cnn_scoring=none` and two CPU threads; one pose was returned. Preparation,
docking, validation and handoff succeeded. Binding accuracy and NAC were
not evaluated; this is execution evidence, not a benchmark.

The recorded AF3 v3.0.4 smoke used JSON version 1, a 310-residue enzyme,
one ligand, seed 17, one diffusion sample, empty MSAs and templates, and
`--norun_data_pipeline`. It exercised inference and structure collection,
without database search or accuracy evaluation. It does not reproduce the
paper's 25-sample protocol. Curation removes the predicted ligand by default;
inspect the original predicted complex as well as the receptor.

Cite primary papers for methods actually used, separating their evaluation
from the run's evidence. Record software/model/database versions, source
revision, effective seeds, search box, requested/returned pose counts, CNN
mode, ranking components and validation scope. For each override, give the
original value, chosen value, reason and supporting evidence or resource
constraint. Describe an uncalibrated heuristic as such.

For a catalytic or near-attack conformation (NAC) criterion, identify the
reaction, chemical state, atom pairs and required angles; cite a primary
source for that chemical system and its physical page/figure. A search
target or restraint is not an observed NAC criterion. Without a supported
criterion, report NAC as unassessed and retain candidates for selection.
Docking scores and AF3 confidence do not establish binding free energy,
catalytic competence or biological substrate identity. MD readiness needs
the separate component/protonation/parameter review in the handoff contract.
