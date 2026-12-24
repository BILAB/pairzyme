# Atom Mapping

`pairzyme map` assigns each reactant atom to a product atom and lists the bonds that break and form. Later stages use this map to place P on the R pose and to name the reactive atoms.

```bash
pairzyme map -r 'CCO>>CC=O' --mapper rxnmapper -o mapping.json
```

## Mappers (`--mapper`)

| Mapper | Method |
|---|---|
| `rxnmapper` (default) | Transformer model (RXNMapper, Schwaller 2021). Needs the `mapping` extra. |
| `slap` | Deterministic graph matching (SLAPMapper, Koda 2025). |
| `mcs` | Deterministic. Compares the two sides of the reaction as a whole and takes the mapping that breaks and forms the fewest bonds between heavy atoms (maximum common edge subgraph, RDKit RascalMCES); ties are decided by the change in hydrogens, bond orders and charges. |
| `given` | Takes the map numbers written in the reaction SMILES. |
| `auto` | Runs the three mappers on the full reaction and on pairs of molecules. Each mapper has one vote. Mappings that differ only by an exchange of equivalent atoms are the same. Every distinct mapping is listed, with a warning if the mappers disagree. |

Write a balanced reaction, with leaving groups and waters. `mcs` reports heavy atoms that have no partner; such atoms get a map number that only one side has. It does not follow protons and reports `[H+]` separately. To follow a proton, write it with a map number on both sides, as in `[CH3:1][O:2][H:3].[NH3:4]>>[CH3:1][O-:2].[NH3+:4][H:3]`, and use `--mapper given`.

The fewest bonds do not always decide the mechanism: in an ester hydrolysis, the water oxygen can end in the acid or in the alcohol. `mcs` then lists the other mappings under `alternatives`, and its confidence is 1 divided by their number. Compare `bond_changes` with the known mechanism whichever mapper you use. To use another mapping, pass its `mapped_rxn`:

```bash
pairzyme map -r '<mapped reaction SMILES>' --mapper given -o mapping.json
```

## Output

The JSON holds the mapped reaction, the mapped SMILES of each side (`R`, `P`), a confidence, and `bond_changes` (pairs of map numbers with their change). With `--analyzer atom-flow` (default), each atom is also classified as stationary, migrating, leaving, arriving or untracked. With `--mapper auto`, `mappings` lists distinct results from both modes, including MCS alternatives. MCS alternatives do not cast votes.

Methods, primary references and default-value rationale: [`skills/pairzyme/references/methods_and_defaults.md`](../skills/pairzyme/references/methods_and_defaults.md).
