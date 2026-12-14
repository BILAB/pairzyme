# Atom Mapping

`enzyrxpair map` assigns each reactant atom to a product atom and lists the bonds that break and form. Later stages use this map to place P on the R pose and to name the reactive atoms.

```bash
enzyrxpair map -r 'CCO>>CC=O' --mapper rxnmapper -o mapping.json
```

## Mappers (`--mapper`)

| Mapper | Method |
|---|---|
| `rxnmapper` (default) | Transformer model (RXNMapper, Schwaller 2021). Needs the `mapping` extra. |
| `slap` | Deterministic graph matching (SLAPMapper, Koda 2025). |
| `mcs` | Deterministic MCS-based per-fragment mapping with heuristic matching of migrating groups. Recommended for group-transfer reactions, where RXNMapper or SLAP can misread a cofactor methyl or prenyl migration. |
| `auto` | Runs the three mappers in two modes, checks their consistency, and votes. When they disagree, every distinct mapping is reported with a warning. |

## Output

The JSON holds the mapped reaction, the mapped SMILES of each side (`R`, `P`), a confidence, and `bond_changes` (pairs of map numbers with their change). With `--analyzer atom-flow` (default), each atom is also classified as stationary, migrating, leaving, arriving or untracked. With `--mapper auto`, the JSON adds the ensemble status and the list of distinct mappings.

Methods, primary references and default-value rationale: [`skills/enzy-rx-pair/references/methods_and_defaults.md`](../skills/enzy-rx-pair/references/methods_and_defaults.md).
