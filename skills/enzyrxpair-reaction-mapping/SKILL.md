---
name: enzyrxpair-reaction-mapping
description: Full enzyme reaction docking-through pipeline — real gnina multiseed dock → verify → canonicalise UNL→proper names → enumerate every auto-mapper candidate → judge against a SUPPLIED mechanism (user reference or QM/MM oracle; literature retrieval out of scope) → oracle/mechanism reconcile → minimum-perturbation R/P projection → validate. TRIGGER when generating reaction-state complexes from per-state SDFs + a receptor/coupled-YAML, when "does docking really work / does this reproduce the reaction?" must be answered, or when a docked ligand is unnamed (UNL). SKIP for pure binding-pose docking, ΔG‡, or when a validated R/P pair is already in hand.
argument-hint: "[coupled-build YAML or per-state SDFs+receptor, mechanism source = user reference OR QMMM oracle]"
allowed-tools: Read Grep Glob Bash
---

# enzyrxpair reaction-mapping (agent-judged)

Public handoff: this specialist workflow constructs and checks reaction
mapping/projection candidates. An oracle-derived projection compared with
that same oracle is a consistency check, not independent pose validation.
Run `enzyrxpair validate` and review through `enzyme-rx-pair` before MD.
Distances and metal/water placements in the case examples below are not
general acceptance criteria; use the supplied mechanism's chemical system.

Goal: turn cofactor-inclusive reaction inputs into a **chemically validated**
atom mapping and minimum-perturbation R/P(/IM) complex PDBs. The atom-mapper
is a *proposer*; the agent + literature + (when present) a QM/MM oracle are
the *judges*. Never let the auto-mapper silently drive projection.

## Hard-won facts (do not relearn these)

| Fact | Consequence |
|---|---|
| `ensemble_status=="unanimous"` and `confidence` are NOT chemical-correctness signals (coarse atom-flow signature coincidence / one backend's internal score) | `n_backends_consistent` describes agreement only; judge chemical correctness against the supplied mechanism. bezA is 0/3 yet reports "unanimous conf 0.957" |
| Auto often contains ≤1 chemically-correct candidate (bezA: 1 of 6 backend×mode mappings even *contains* the true bond) | Must enumerate ALL candidates, not the chosen one |
| 3 backends can unanimously agree on a graph-edit-minimal but chemically wrong mapping (poly-methyl substrate ⇒ fabricated 1,2-shift) | Ensemble agreement ≠ chemistry; judge against mechanism |
| `reconcile_moves_with_oracle` (oracle heavy-atom forming set as truth) is the chemistry guard | Level1-vs-final-oracle is necessary but NOT sufficient: a spurious move that misses the reaction centre passes it |
| Minimum-perturbation keeps every non-reacting atom at R coords | Output is a GSM/NEB R-endpoint guess, NOT a QM-optimised product; state this in any report |
| Raw gnina output names the ligand resname `UNL` + element-only names; cofactor keeps chemistry names | `resolve_map_to_pdb` keys on (resname,name) ⇒ 0 resolved until `canonicalize_ligand_names` renames `UNL→GPP`(proper). This is THE docking-through bottleneck |
| Canonicalise name authority = a reference PDB (CCD/crystal/QM-MM oracle) via SDF graph transfer | No per-ligand hard-coded dict; deterministic `<elem><idx>` only as no-reference fallback |
| `receptors_no_metal` AF3 receptors have no Mg; Mg is a methyl-transfer spectator | `validate-oracle` notes `1/47` unmatched reactive-block atom (the Mg) — report it as spectator, not a geometry failure; insert Mg post-dock only if downstream needs it |
| Reported NAC "CE→nearest ligand C" before canonicalise+reconcile is a *proxy* | Near-attack distance ≠ correct regiochemistry; the acceptor identity is only confirmed after canonicalise + oracle reconcile |
| Oracle→ligand SMILES extraction MUST go through OpenBabel (`extract_ligand_from_pdb`), not rdkit `rdDetermineBonds` | The charge-sweep hangs (300s, zero output) on large charged cofactors (SAM/PLP). obabel 3D→SMILES is bounded + robust across 10 oracle systems |
| OpenBabel SMILES are RDKit-invalid (hypervalent neutral `[NH3]`/sulfonium-S, `.[HH]` salts) | `extract_ligand_from_pdb` runs `_obabel_smiles_to_rdkit_valid` (assign formal charge from over-valence, drop <2-heavy frags). Without it RXNMapper = "all backends failed" for every charged/SAM system (5/9) |
| RXNMapper has a 512-token cap; large cofactor-inclusive reactions exceed it | rxnmapper backend silently fails → mcs/slap give 0 moves → `auto_no_move`. auto-map does NOT generalize for big cofactors — the oracle/mechanism reconcile is the guard, never declare success on auto alone (RC3) |
| Hydrolases (VIM1 β-lactamase, GCPII peptidase) form a C–O bond to a nucleophilic water | `select_reactive_block` excludes ALL waters by resname → that forming bond is invisible (n_forming=0). Pass `catalytic_water_contact_aa=3.5` to retain active-site water (RC2; verified VIM1 0→1, bezA invariant) |
| H-aware vs heavy-only is mode-dependent | **oracle truth / reconcile**: use `include_hydrogen=True` + `select_reactive_block(include_h=True)` — strictly better, recovers real proton steps (VIM1 leaving-N protonation, SHMT PLP, TK ThDP, GS amide-H), never loses, no spurious noise (9-system check). **auto-map proposer**: keep heavy-only — RXNMapper +H is noisier and hits the 512-token cap. The reconcile is the guard, so H-aware belongs on the truth side, not the proposer |
| Not every oracle (R,P) brackets a heavy reaction | GCPII: substrate `NLN` is N-linked glyco-Asn 17.7 Å from the Zn-nucleophile WAM — no heavy change at the endpoints. n_forming=0 can be a *dataset* (wrong substrate / non-co-located / multi-step) issue, not a code bug. Verify by inspecting the active-site subset before "fixing"; never per-system threshold-tune |

## Deterministic tools (the proposer/projector layer)

`python -c` against `enzyrxpair.docking.aam_projection`:

| Function | Role |
|---|---|
| CLI `enzyrxpair build --config <yaml> --reactive-dock multiseed --no-relax --out <dir>` | the actual gnina multiseed dock → R complex (`complex_R_top1.pdb`, ligand resname `UNL`). `multiseed` LOCKED; `gauss` TRIED_REJECTED |
| `canonicalize_ligand_names(complex_pdb, sdf_mol, out_pdb, *, target_resname, src_resname="UNL", ref_pdb=, ref_resname=)` | rename raw `UNL`/element names → proper resname+names via reference-PDB SDF-graph transfer; run BEFORE resolve/reconcile |
| `full_reaction_smiles_from_sdfs(react_sdfs, prod_sdfs)` | cofactor-inclusive reaction SMILES (cofactor MUST be included) |
| `select_reaction_moves(reactant_sdfs=, product_sdfs=, curated_mapped_rxn=)` | auto-map + trust gate (`n_backends_consistent>=2`); returns `source` ∈ {auto, curated, auto-untrusted} + diagnostics |
| `derive_atom_moves(mapped_rxn, ignore_h=)` | migration moves (break∩form) from one mapped reaction; warns on unsupported non-migration |
| `resolve_map_to_pdb(ref_pdb, {resname:sdf}, side_smiles)` | AAM map-id → PDB atom (fragment-aware: SAM.GPP split per SDF) |
| `reconcile_moves_with_oracle(moves, map_to_pdb, oracle_a, oracle_b)` | keep only moves whose forming bond ∈ QM/MM oracle; drop artefacts; `uncovered_oracle_bonds` flags missed real steps |
| `moves_from_oracle(oracle_a_pdb, oracle_b_pdb, *, catalytic_water_contact_aa=3.5, include_h=False, bond_aa=1.8)` | oracle-direct: derive moves straight from QM/MM geometry (no auto-map / RXNMapper, no 512-token RC3 limit). PREFER over `derive_atom_moves`+`resolve`+`reconcile` when an oracle exists; returns `(moves, map_to_pdb, report)` ready to pass straight to `project_state`. Uses the oracle-measured forming bond length (clamped 0.9–2.2 Å) so the projected forming-bond rxn-centre error collapses to numerical noise |
| `project_state(ref_pdb, kept_moves, map_to_pdb, out_pdb)` | copy R verbatim, reposition only reaction-centre atoms (ideal bond length, vacant cone) |
| CLI `enzyrxpair add-ligand-conect --pdb-in X.pdb --pdb-out Y.pdb --residue 'RES:SMILES' [--cross-bond 'R1:A1-R2:A2']` | inject CONECT records for named ligand residues so PyMOL / Chimera / VMD render bonds based on chemistry rather than proximity guessing. Intra-residue bonds derived by covalent-radius heuristic (`(r_i+r_j)*1.30`); cross-residue bonds only from explicit `--cross-bond` (so docking-pose clashes don't materialise as fake covalent bonds). Use as the last step of any visual-verification workflow on a `build-rp` / `project-curated` / hand-built complex |
| CLI `enzyrxpair validate-oracle --candidate-a/-b --oracle-a/-b [--heavy-atom-thresh]` | Level1 reaction-centre + Kabsch RMSD gate (exit 0/1) |

## Mechanism source (the truth the agent judges against)

**Literature retrieval is OUT OF SCOPE for this skill.** The mechanism truth
must be *supplied*; this skill does not fetch papers from web/DB.

1. **User-specified reference** — if the user supplied a paper / DOI / explicit mechanism, use it verbatim; do not override or second-guess it.
2. **QM/MM oracle** — if `QMMM/<enzyme>/model/*.pdb` exists, its heavy-atom forming/breaking set is ground truth (`reconcile_moves_with_oracle`); read the co-located `QMMM/<enzyme>/README.md` for the prose mechanism if present.
3. **Neither available** — STOP and ask the user to supply the mechanism / reference (or an oracle). Do not self-fetch literature and do not guess; an unjudged auto mapping must never drive projection. Literature acquisition is a separate concern outside this skill.

## Procedure (full docking-through pipeline)

0. **Assemble inputs.** Per-state SDFs (R/P, opt IM) for substrate **and cofactor**; an AF3/Boltz coupled-build YAML (`receptors:` with the cofactor present, `pocket_json`, `states:`, `maps:`). Confirm the receptor contains the cofactor residue (`grep ' SAM '`); a substrate-only reaction hides cofactor-transferred groups.
1. **Dock (real gnina, not a reused artefact).** `enzyrxpair build --config <yaml> --reactive-dock multiseed --no-relax --out <dir>` → `<dir>/complex_R_top1.pdb`. Never substitute a prior phase16/oracle complex for this step when the task is "does docking work".
2. **Verify the dock (4-stage check-list, mandatory before any "works" claim).** Read the PDB; compute: (a) intra-ligand nearest-neighbour distances ∈ ~[1.1,2.6] Å (intact, non-collapsed graph); (b) unique-coords ≈ n_atoms (no token-parse collapse); (c) ligand centroid inside the protein 95% radius; (d) NAC = cofactor reactive atom → nearest ligand C in ~2.8–3.5 Å, ligand-vs-(protein+cofactor) heavy clash (<2.0 Å) = 0. Any failure ⇒ PDCA, do not proceed.
3. **Canonicalise names.** `canonicalize_ligand_names(complex_R_top1.pdb, substrate_sdf, out, target_resname="GPP", src_resname="UNL", ref_pdb=<CCD/crystal/oracle>, ref_resname="GPP")`. Assert `unmapped==0` and the emitted heavy-name set equals the reference's. Without this every downstream resolve returns 0.
4. **Build + enumerate mappings.** `full_reaction_smiles_from_sdfs`; auto-map; collect **every** candidate: `r.mapped_rxn`, each `r.mappings[i]`, each `per_backend` `multi_mapped_rxn`/`per_frag_mapped_rxn`. Dedup.
5. **Summarise each candidate chemically.** `derive_atom_moves` per candidate; `resolve_map_to_pdb(<canon complex>, {resname:sdf}, side_smiles)` so moves read `RESNAME/ATOM → RESNAME/ATOM` (intermolecular cofactor transfer vs intramolecular shift; heavy-change count).
6. **Establish the mechanism truth** from a *supplied* source only (user reference or QM/MM oracle/README — see Mechanism source). If neither, STOP and ask. State expected heavy-atom bond formations/cleavages + reaction coordinate.
7. **Agent judgement.** Compare each candidate to the mechanism at **specific donor/acceptor atom identity**, not residue-pair (bezA: SAM methyl must go to GPP `C6`=RCSB `C7`, NOT `C2` — a residue-pair check green-lights the wrong one). Select the mechanism-consistent move set; flag graph-edit artefacts (e.g. a 1,2-shift absent from the mechanism).
8. **Close the loop (mandatory).** Oracle present → **prefer `moves_from_oracle` → `project_state`** (RC3-free, identity-preserved; the oracle is the metric's own reference so the projected forming-bond error collapses to numerical noise). Use `derive_atom_moves` + `reconcile_moves_with_oracle` only for the auto-map-proposer audit or when no oracle exists. In either branch require `kept` non-empty AND `uncovered_oracle_bonds == []` (deterministic close). No oracle → justify each kept move against the supplied mechanism step-by-step; never "done" on `source=="auto"`/`"auto-untrusted"` alone.

8b. **Curated multi-bond / byproduct path** (when single-group auto-map / D-P3 refuses). Reactions outside the single-group-transfer invariant — KASIII Claisen + decarboxylation, multi-step carbazole cyclisation (B2-1 through B2-6 in Kobayashi 2019 Fig.S16), Friedel-Crafts when the migrating group spans >1 fragment-crossing event — require agent-curated mechanism specs. The canonical path:

   1. Read the literature mechanism (no self-fetch — supplied by user / oracle / bookshelf).
   2. Identify per elementary step: (a) new bonds (`form_bonds`: `[res1, atom1, res2, atom2, length_aa]`), (b) cleaved bonds (`break_bonds`: `[res1, atom1, res2, atom2]`, informational), (c) atoms that leave the complex as small-molecule byproducts (`drop_atoms`: `[[res, atom], ...]` — CO2 / thiol / H2O / PPi heavy atoms), (d) optional resname rewrites (`rename_atoms`).
   3. Encode as JSON; run `enzyrxpair project-curated --r-pdb R_complex.pdb --spec spec.json --out-pdb P_complex.pdb --report-json report.json`.
   4. The CLI rigid-translates each donor residue so its `form_bonds[i].atom1` lands `length_aa` Å from the acceptor's atom2 (internal donor geometry preserved — minimum-perturbation), drops byproduct atoms, renames as specified. No CONECT, no Hs added (downstream pre-opt's job). The chemical validity is the agent's responsibility -- this intentionally bypasses the auto / oracle / D-P3 chemistry gate, so document the mechanism source in the spec's `_source` field.

   Example (CqsB1 KASIII Claisen + decarb, `_cqsb_verification/structures/_sdf/cqsB1_curated_spec.json`):
   ```json
   {
     "_source": "Kobayashi 2019 Angew Chem 58:13349 p.13484 (KASIII canonical 2-step)",
     "form_bonds": [["HBS","C3S","IN2","CA",1.50]],
     "break_bonds": [["HBS","C4S","HBS","S5S"],["IN2","CA","IN2","C1A"]],
     "drop_atoms": [["HBS","S5S"],["HBS","C6S"],["HBS","C7S"],["HBS","N8S"],
                    ["HBS","C9S"],["HBS","O9S"],["HBS","CMS"],
                    ["IN2","C1A"],["IN2","O1A"],["IN2","O2A"]]
   }
   ```
   → emits cqsB1_P.pdb with HBS reduced to 6 heavy atoms (3-hydroxybutyryl), IN2 reduced to 15 heavy atoms (COOH dropped), new C-C bond HBS.C3S ↔ IN2.CA = 1.500 Å, byproducts (SACS thiol + CO2) physically absent from the complex.
9. **Project + validate.** `project_state` with kept moves only → P. `enzyrxpair validate-oracle`; report per reaction-centre distance errors + Kabsch RMSD vs the threshold. Separate, explicitly: (i) the minimum-perturbation leaving-group under-shoot, (ii) a `1/47`-type spectator (Mg) name-miss from notes, (iii) the 1.5 Å cross-method RMSD calibration — none of these is a wrong reaction. Never equate "machinery ran" with "reaction reproduced".

## Verified bezA baseline (diff future runs against this)

Real multiseed dock → canonicalise → reconcile → project, vs QM/MM oracle `1.R`/`5.P`:

| stage | expected |
|---|---|
| dock verify | UNL nn-dist med ~1.5 Å, clash 0, NAC(CE→nearest C) ~2.9 Å, ligand in pocket |
| canonicalise | `UNL 19/19 → GPP`, `unmapped==0`, name set == oracle GPP heavy |
| resolve | ~46 map ids (0 if canonicalise skipped) |
| reconcile | `KEPT=[SAM/CE→GPP/C7]`, `dropped≈1` (the fabricated GPP intramolecular shift), `uncovered=[]` |
| project | 1 move, `SAM/CE→GPP/C7`, displacement ~2 Å |
| validate-oracle | rxn-centre errors all < 0.8 (e.g. `[0.01,0.02,0.10,0.36]`); `success=False` only from the 1.5 Å RMSD calibration + Mg `1/47` spectator note — NOT a reaction error |

## Catalytic metal-ion placement (post-dock, opt-in)

Inventory each actual receptor before placing metals: curation can retain
existing metals. Do not duplicate them or assume every prediction is
metal-free. The example enzymes below are
metal-dependent (bezA/COMT/LgtC Mg, VIM1 2×Zn, GCPII Zn+Ca, GS 3×Mg,
TK Ca; SHMT/NAT none). The metal must go back before downstream QM/MM.

Method (`place_metals`; `build-rp --metal-source <pdb>` or
`--metal-spec <json>`):
- **Source = SUPPLIED** — one of:
  (a) a metal-bound PDB (holo crystal / homologue / analogue / QM-MM
  oracle): `--metal-source`; or
  (b) **literature**: the agent READS the user-SUPPLIED reference
  (PDF/DOI — `pdf` skill / Read; never self-fetch, same rule as the
  mechanism source) and extracts the coordination identity into a JSON
  spec, then `--metal-spec spec.json`. Spec form:
  `[{"element":"MG","resname":"MG","name":"MG","donor_atoms":[["GPP",
  "O1B"],["GPP","O2A"],["GPP","O2B"],["ASP","OD1"]]}]` — substrate atom
  names follow the canonicalised ligand naming; one spec entry per metal
  (multi-nuclear). If the reference is ambiguous, mark `(要確認)` and ask.
  The source provides only the *coordination identity* — which donor
  atoms, how many metals, which element — NOT coordinates.
- **Position = the docked complex's own chemistry.** Anchor on the
  substrate/cofactor coordinating atoms (unique resname, already
  correctly docked → frame-correct): metal = centroid of those atoms,
  e.g. bezA Mg = centroid of GPP `O1B/O2A/O2B` (the diphosphate), ~1.3 Å
  from the true site (downstream-refinable). Protein side-chain donors
  are added only as a *spatial* refine within 3.5 Å of that seed.
- Multi-nuclear: one donor set per metal (VIM1 2×Zn each on MER + its
  His shell). Placed in R; the minimum-perturbation P inherits it
  verbatim (metal is not a reaction-centre atom).
- **No relax here** — first-shell relaxation is the downstream pre-opt's
  job (EnzyRxPair scope = initial structure only).

Two failure modes already paid for (do not repeat):
- Cross-structure **CA superposition transfer** of metal coordinates:
  sequential-CA pairing between an AF3 model and a QM/MM/crystal source
  is unreliable — mis-placed bezA Mg by **20 Å**. Anchor on the docked
  substrate, never transfer coordinates by superposition.
- **Global protein-residue identity match** (`(resname, atom)`): Ser/Asn/
  Asp/His are non-unique; matching them globally grabbed a random copy
  and dragged bezA Mg **18 Å** off. Protein donors are spatial-only,
  seeded from the unique substrate anchor.

## Report contract

State, with evidence: the mechanism source used; per-candidate implied reaction; which moves were kept/dropped and why (mechanism citation or oracle); the projected reaction-centre numbers vs threshold; and the explicit caveat that the output is a path-search endpoint guess, not a QM-optimised product. Mark any unverified mechanism step `(要確認)`.

## Anti-patterns (these are how this task fails)

- Trusting `unanimous` / `confidence` / "machinery passed" as reaction correctness.
- Reporting success before an oracle/mechanism close.
- Projecting all auto moves without per-move mechanism justification.
- Dropping the cofactor from the reaction (re-introduces hand-injected geometry).
- Calling the projected product a reproduced product (it is a minimum-perturbation endpoint guess).
- Fetching literature inside this skill — out of scope; the mechanism is supplied (user reference or oracle) or you STOP and ask.
- Judging a candidate "correct" by residue-pair only (must match the specific acceptor/donor atom to the mechanism — bezA: C6/RCSB-C7, not C2).
- Placing a metal by superposing/transferring source coordinates, or by global protein-residue identity match — anchor on the docked substrate's coordinating atoms (bezA 20 Å and 18 Å lessons).
- Relaxing the metal first shell inside EnzyRxPair — that is the downstream pre-opt's job (scope = initial structure only).
- Reporting a strict-threshold FAIL as a wrong reaction without separating the minimum-perturbation leaving-group under-shoot (e.g. bezA CE–SD ≈ 0.85 Å > 0.8) from a genuine geometry error.
- Substituting a reused phase16/oracle complex for the real `enzyrxpair build` dock when the question is "does docking work" — run the actual dock (Step 1).
- Claiming the dock "works" before the 4-stage Step-2 verify (bond/collapse/pocket/NAC+clash) on the actual output PDB.
- Running resolve/reconcile before `canonicalize_ligand_names` — it returns 0 on raw `UNL` and the failure looks like a mapping bug.
- Treating the Mg `1/47` spectator note or the 1.5 Å RMSD calibration as a docking/reaction failure.
- Extracting oracle ligands with rdkit `rdDetermineBonds` (hangs on charged cofactors) — use `extract_ligand_from_pdb` (OpenBabel).
- Feeding raw OpenBabel SMILES to RXNMapper/RDKit (RDKit-invalid) — must pass through the charge-repair in `extract_ligand_from_pdb`.
- Declaring auto-map "works" on a large cofactor reaction (RXNMapper 512-token cap silently truncates) — reconcile/mechanism is the guard.
- Running a hydrolase through `select_reactive_block` without `catalytic_water_contact_aa` — the water-nucleophile C–O forming bond is then invisible (n_forming=0).
