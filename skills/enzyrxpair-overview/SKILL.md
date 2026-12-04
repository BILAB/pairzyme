---
name: enzyrxpair-overview
description: Orientation for enzyrxpair — an AF3-guided, reaction-aware multistate initializer that emits R / IM / P enzyme complex PDBs from reaction SMILES and a protein source. TRIGGER on first-touch / "what is enzyrxpair" / "should I use it" / scope questions. SKIP when the user already named a subcommand, install issue, AF3 workflow, or receptor mode — sibling skills cover those.
---

# enzyrxpair Overview

## What it is

`enzyrxpair` is a CLI that takes a protein source (AF3 / Boltz / Chai
output, apo crystal, analogue-bound crystal, homologue, or product-only
PDB) plus a reaction SMILES (or per-state SMILES) and produces ranked
R / IM / P enzyme complex PDBs. The output is intended as initial
structures for downstream QM/MM, ML/MM, restrained scans, NEB, or GSM.
The downstream path search itself, ΔG‡ prediction, and protonation
finalisation are out of scope.

The five protein-source modes (`af3 / apo / analogue / homologue /
product`) are detailed in sibling skill `enzyrxpair-receptor-modes`;
this overview just sketches the elevator pitch.

Three things make it different from gluing together AF3 + gnina manually:

1. **Reaction-state aware.** Inputs span multiple states (R, optional IM,
   P) sharing one curated receptor; scoring penalises receptor /
   reaction-center inconsistency across the path, not just per-state pose
   quality.
2. **Source-mode aware.** The same downstream pipeline accepts AF3 output,
   apo crystal (no ligand), analogue-bound crystal, homologue, or
   product-only PDB. Mode is a single CLI flag.
3. **AAM-driven scoring.** RXNMapper-derived bond changes seed a
   reaction-center geometry term that ranks gnina poses by how well they
   reproduce forming / breaking bond distances between consecutive states.

## When to use it

| Goal | Fit |
|---|---|
| Generate R / IM / P complex PDBs for an enzyme reaction | Primary use case |
| Pose a substrate analogue or homologue ligand into an apo crystal | Use `--mode apo` / `--mode homologue` (on `curate`) |
| Map a reaction, then build and validate with a prepared receptor | `enzyrxpair run -r 'CCO>>CC=O' --protein-fasta P.fa --build-yaml build.yaml --out out/` |
| AF3 holo-guided receptor → strip → redock | Default `--mode af3` on `curate` |
| Validate an external docked complex against a SMILES | `enzyrxpair validate --complex-pdb C.pdb --smiles 'CCO...'` |

## When *not* to use it

- Pure binding-pose docking with no reaction context — use gnina /
  AutoDock Vina directly.
- ΔG‡ or thermochemistry — pass the output PDB to a path-search tool and
  let that do the energetics.
- Free-energy simulations — out of scope.
- Strict ground-state binding affinity ranking — the reaction-aware score
  trades off binding affinity against reaction-center geometry; for
  pure-affinity ranking, use the `gnina_only` ablation.

## Quick check

```bash
enzyrxpair --version             # confirm install
enzyrxpair --help
enzyrxpair run --help            # one-command pipeline flags
```

Use the public `enzyme-rx-pair` skill for chemical checks, provenance and
review before handing a complex to `md-flow`. Without `--build-yaml`,
`run` maps only; `build` requires a prepared receptor and pocket.
