# Methods, primary references, and defaults

Source file names below are repository paths, not bundle-relative links. For an installed package, locate a module with `python -c "import inspect, enzyrxpair.defaults as m; print(inspect.getfile(m))"`; the corresponding modules ship in the package.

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
`src/enzyrxpair/defaults.py`.
Consumers matter: a declared constant need not control every CLI route.

| Setting | Value and actual consumer | Rationale and limits |
|---|---|---|
| AF3 builder seeds | `DEFAULT_AF3_SEEDS = [1, 2, 3, 4, 5]`; `src/enzyrxpair/af3/json_builder.py`, `write_jobs(seeds=None)` | Reproducible implementation choice; one JSON per state and seed. The paper's multiple-prediction protocol does not calibrate these IDs. |
| Prediction CLI seeds | `src/enzyrxpair/common/yaml_loader.py`, `load_config`; `src/enzyrxpair/common/run_inputs.py`, `RunInputs`; `src/enzyrxpair/backends/af3.py`, `AF3Backend.prepare` | YAML must supply a nonempty `seeds` list. This route passes it explicitly and does not use the builder's fallback. |
| AF3 diffusion samples | `src/enzyrxpair/af3/config.py`, `AF3RunConfig.build_command` | The wrapper sets no sample count; the installed AF3 default applies unless overridden through `extra_args`. Record the effective count. |
| GNINA modes | `DEFAULT_GNINA_NUM_MODES = 50`; `src/enzyrxpair/docking/gnina.py`, `run_gnina`; `src/enzyrxpair/docking/coupled.py`, `CoupledRunSpec` | Package search-pool choice, not the paper's default. GNINA 1.0 uses `num_modes=9`; its `num_mc_saved=50` is a different setting (pp. 7–8, 11–13, 18). Returned counts can be smaller than requested. |
| GNINA exhaustiveness | `DEFAULT_GNINA_EXHAUSTIVENESS = 8`; the same consumers | Matches GNINA 1.0's documented defined-pocket default. Its benchmark rationale is conditional on the published protocol, not a validation of this entire workflow. |
| GNINA CNN mode | `DEFAULT_GNINA_CNN_SCORING = "none"`; `run_gnina` | CPU-oriented wrapper setting. The paper's CNN improvements cannot be claimed for this route. |
| GNINA seed and CPU | `run_gnina`: `seed=42`, `cpu=8`; `CoupledRunSpec`: `seed=42`, `cpu=4` | Reproducibility/resource choices, without a paper-derived accuracy guarantee. `score_only` takes precedence over `minimize`; these modes perform no global search. |
| Ligand preparation | `src/enzyrxpair/docking/meeko_prep.py`, `smiles_to_3d_mol` and `write_ligand_pdbqt`: `seed=42` | RDKit embedding then MMFF optimization initializes coordinates. `mol_to_pdbqt_string` calls `MoleculePreparation()` without overrides and writes its first setup with `PDBQTWriterLegacy`. Require a single fragment and explicit H. Record the [Meeko](https://github.com/forlilab/Meeko) version; PDBQT preparation does not derive MD parameters or validate catalytic geometry. |
| Coupled seed poses | `DEFAULT_COUPLED_TOP_SEED = 5`; `CoupledRunSpec.top_seed`, consumed by `run_coupled` | Retained-pose budget, without a published optimality claim. |
| Beam search | `DEFAULT_POSE_TOP_K = 10`, `DEFAULT_BEAM_SIZE = 30`; `src/enzyrxpair/scoring/beam_search.py`, `beam_search_paths` | Per-pool cap and beam width for this API, distinct from pair-search output count. |
| Pair-search output | `DEFAULT_PAIR_SEARCH_TOP_K = 5`; `src/enzyrxpair/cli.py`, `pair_search` | Output cap for diagnostic R/P comparisons, without a success-rate interpretation. |

`DEFAULT_PAIR_SEARCH_NUM_RECEPTORS = 5`,
`DEFAULT_PAIR_SEARCH_NUM_POSES = 100`, and
`DEFAULT_PAIR_SEARCH_REACTIVE_DOCK = ("multiseed",)` are declared but not
consumed by the current CLI. `pair-prepare` uses the supplied receptor pool,
optional `--max-receptors`, and YAML `coupled.top_seed` (5 if absent);
`--num-poses` overrides that retained count. Do not report the unused 100
constant as an effective GNINA mode count. The CLI's `--reactive-dock`
default is `multiseed`, but `build` falls back to the YAML's enabled flags
when the corresponding multipass block is absent.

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
| Pair-search targets | `DEFAULT_PAIR_SEARCH_NAC_TARGET_A = 2.9 Å`, `DEFAULT_PAIR_SEARCH_BOND_TARGET_A = 1.52 Å`; `src/enzyrxpair/scoring/pair_reactive.py`, `compute_pair_reactive_deviation*` | Historical mechanism-specific targets: the source describes cofactor CE-to-target proximity and an sp3 C–C product bond. The implementation applies them to mapped bond changes, swapping targets by endpoint distance. They are not universal NAC or bond criteria for other elements, bond orders or proton transfers. |
| Pair-search weights | `DEFAULT_PAIR_SEARCH_W_RMSD = 1.0`, `DEFAULT_PAIR_SEARCH_W_REACT = 1.0`, `DEFAULT_PAIR_SEARCH_W_CLASH = 0.0`; `src/enzyrxpair/pair_selection/score.py`, `pair_score` | Lower is preferred: weighted ligand RMSD after receptor alignment + absolute reactive-distance deviations + clash counts. The CLI supplies no clash counts; changing only `--w-clash` adds no screening. The sum is not a free energy. |
| Common-substructure mapping (`--mapper mcs`) | `src/enzyrxpair/aam/minimal_change.py`, `map_minimal_change` | The mapping with the fewest broken and formed bonds between heavy atoms (principle of minimum chemical distance, Jochum, Gasteiger and Ugi 1980, doi:10.1002/anie.198004953), found as a maximum common edge subgraph (RASCAL, Raymond, Gardiner and Willett 2002, doi:10.1093/comjnl/45.6.631; RDKit RascalMCES). Alternatives move at most one hydrogen more (`_COST_MARGIN`), an implementation choice. The fewest bonds are not proof of a mechanism. |
| Several molecules per state | `DEFAULT_ASSEMBLY_*` in `src/enzyrxpair/defaults.py`; `docking/assembly.py`, `run_assembly` | 10 gnina seeds, 5 arrangements kept; distances as multipass (≤ 5.0 Å, target 3.0 Å, 1 kcal/mol per Å). In the relaxation, heavy atoms repel below 0.85 × the sum of their vdW radii, which leaves hydrogen bonds free, and atoms within 3.0 Å of a metal keep that distance. These are implementation choices, not acceptance criteria. |
| Multipass search | `src/enzyrxpair/docking/multipass_seed.py`, `MultipassSpec` and `resolve_multipass_yaml`: disabled unless enabled; 30 seeds starting at 1; retain top 3 | When enabled without overrides, seeds are 1–30, distinct from AF3 seeds and single-call seed 42. These are search-budget choices. |
| Multipass distance settings | The same source: `cofactor_resname="SAM"`, `cofactor_atom_name="CE"`, `nac_threshold_aa=5.0`, `nac_target_aa=3.0`, `nac_score_weight=1.0` | Legacy cofactor-specific filter/reranking: retain distance ≤ 5.0 Å, then rank by affinity + weight × (distance − 3.0 Å). This is separate from pair-search's 2.9 Å target and is not a NAC definition. |
| Multipass angle settings | The same source: `cofactor_leaving_atom_name=None`, `acceptor_leaving_index=None`, `nac_angle_min_deg=None` (yaml `coupled.multipass`) | Off by default. With a leaving atom (e.g. `SD` for SAM), each pose records the in-line angle leaving atom–`cofactor_atom_name`···acceptor (the acceptor closest by distance) in `multipass_histogram.json`; for an SN2 at the substrate, `acceptor_leaving_index` (with `acceptor_smarts`) names the leaving atom as an index in the SMARTS match and the angle is `cofactor_atom_name`···acceptor–leaving atom (e.g. DhlA OD2···C1–Cl1); with `nac_angle_min_deg`, poses below it are dropped after the distance filter, and zero survivors fail with the best angle and distance. No package threshold: examples are S–C–O > 165° for COMT (Lau & Bruice 1998) and 180° ± 15° for PRMT1 (Price 2021). |
| Multipass reactive partner and acceptor | The same source: `cofactor_resseq=None`, `acceptor_smarts=None` | `cofactor_resseq` lets the reactive partner be a protein atom (ATOM record of that residue number, e.g. ASP 124 OD2). `acceptor_smarts` names the substrate acceptor directly (first atom of each match; the closest counts) instead of the forming-bond atom from map.json, for proton or hydride transfer and isomerization (no intermolecular forming heavy-atom bond) and for maps whose R side includes the cofactor. |
| Multipass final choice | `src/enzyrxpair/docking/coupled.py`, `run_coupled` step 4 | With multipass and `pose_selector: default`, candidates keep the multipass combined-score order (= MODEL order of the synthetic PDBQT) and are moved down only by clash count; MCS RMSD and affinity do not reorder them. `summary.json` records this as `candidate_order: multipass_combined_score`. `reactive_distance` is unchanged. |
| State weights | `DEFAULT_WEIGHTS["state"]`: docking 1.0, clash 5.0, AF3 locator 1.5, catalytic geometry 1.5, metal coordination 1.5; `src/enzyrxpair/scoring/state_score.py`, `score_state` | Heuristic ranking; metal proximity is subtracted as a bonus. `_catalytic_term` targets a 4.0 Å minimum distance and `_clash_term` counts distances < 1.7 Å. These are not mechanism acceptance criteria. |
| Edge weights | `DEFAULT_WEIGHTS["edge"]`: reaction geometry 3.0, pair consistency 2.0, mapping prior 0.5; `src/enzyrxpair/scoring/edge_score.py`, `score_edge` | Implementation weights, not probabilities or barriers. |
| Global weights | `DEFAULT_WEIGHTS["global_"]`: centroid spread 1.0, contact continuity 1.0, mapping path consistency 1.0; `src/enzyrxpair/scoring/path_score.py`, `score_path_global` | Implementation weights; report components without assigning energy units to the total. |
| Metal proximity | `DEFAULT_METAL_COORD_CUTOFF_A = 3.0 Å`; `state_score._metal_coordination_term` | Counts ligand-heavy-atom/metal pairs at distance < 3.0 Å, including atoms that may not be donors. No oxidation state, coordination number or angular geometry is tested. The distance/slack comment in `defaults.py` is not a cited metal-specific validation. |
| Coupled consistency | `DEFAULT_COUPLED_MCS_WARN_AA = 2.0 Å`; `coupled.status_from_rmsd_and_clash` | MCS RMSD in the pocket frame affects a consistency label; separate from structural validation and reference comparison. |

## Structural screening and reference comparison

| Check | Actual rule and code origin | Limits |
|---|---|---|
| Ligand bond lengths | `src/enzyrxpair/validation/structure_check.py`, `_check_bond_length`: heavy–heavy 0.9–2.0 Å inclusive; bonds involving H 0.7–1.3 Å inclusive | Broad implementation screening windows, without element-, bond-order- or mechanism-specific calibration. |
| Receptor–ligand clashes | The same source, `_check_clash`: reject any heavy-atom pair at distance ≤ 2.0 Å, or ≤ 1.7 Å between a metal and O, N or S | Fixed-distance screen; different from state-score < 1.7 Å and coupled docking's radius-based heuristic (`DEFAULT_COUPLED_CLASH_VDW_FACTOR = 0.6`). Record the check actually used. |
| Chemical identity | The same source, `validate_complex`, `_match_reference`, `_check_valence`, `_check_ring_closure` | Finite coordinates, protein presence, successful sanitization, matching heavy-atom graph, charges, H counts, rings and 3D stereochemistry. Explicit ligand CONECT bond orders are required; desired chemistry is not assigned onto the pose. A pass covers one ligand chain. |
| Closest-distance probe | The same source, `_check_nac` | Reports the closest three ligand/cofactor heavy-atom distances. It has no distance acceptance threshold: valid probe inputs return `ok=True` regardless of distance. |
| Reaction-centre error | `DEFAULT_RXN_CENTER_RMSD_THRESH_A = 0.8 Å`; `src/enzyrxpair/validation/reaction_success.py`, `evaluate_level1`; CLI `validate-oracle` | Despite the constant's name, this is maximum absolute candidate/reference **distance error**, not RMSD. It is an implementation tolerance without general calibration in either paper. |
| Reactive-block RMSD | `DEFAULT_HEAVY_ATOM_RMSD_THRESH_A = 1.5 Å`; the same function | Both endpoint RMSDs must be ≤ 1.5 Å after separate optimal rigid superposition. This differs from receptor-frame R/P pairing RMSD. Review atom matching and reference provenance; unmatched atoms are reported. |

`evaluate_level1` combines distance-error and RMSD checks and reports their
individual outcomes. Inspect missing-reactive-block, no-endpoint-bond-change
and matching-gap statuses before interpreting a comparison. Agreement does
not establish that the reference mechanism is correct. The papers' pose
recovery metric RMSD < 2 Å does not justify these package tolerances or
their reactive-distance and metal-proximity targets.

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
