---
name: pairzyme-reaction-mapping
description: Judge an atom map of an enzyme reaction against a supplied mechanism before pairzyme builds the reactant and product complexes from it. Covers the mappers, choosing between alternative mappings, naming the reacting atoms for docking, and metals that take part. TRIGGER when a map has to be checked, when mappers disagree, when `alternatives` are listed, or when a build brings the wrong atoms together. SKIP for docking without a reaction, for reaction energies, or when the map is already settled.
argument-hint: "[reaction SMILES] [mechanism: paper, user statement or QM/MM structures]"
allowed-tools: Read Grep Glob Bash
---

# Judging the atom map

The build places the product from the reactant through the atom map. A wrong map gives a clean-looking pair of
complexes for another reaction. A mapper proposes; the mechanism decides.

## The mechanism is an input

Take it from the user, from a paper the user names, or from QM/MM structures of the reaction. Do not invent it. If
nothing is supplied, show the candidate mappings with the bonds each one breaks and forms, and ask.

Write down, before looking at the maps:

- the bonds between heavy atoms that break and form, atom by atom ("the methyl carbon of SAM to the catechol oxygen
  that is deprotonated", not "SAM to catechol");
- which molecule the oxygen of water, or of a phosphate, ends in;
- hydrides and protons that move, because no bond between heavy atoms shows them;
- protein residues that form a covalent bond, and metals that hold the substrate.

## Get the candidates

```bash
pairzyme map -r '<R1.R2>><P1.P2>' --mapper mcs  -o map_mcs.json     # no model; lists ties under `alternatives`
pairzyme map -r '<R1.R2>><P1.P2>' --mapper auto -o map_auto.json    # all mappers; lists distinct `mappings`
```

Write every molecule: co-substrate, cofactor that reacts, water, leaving group. An atom without a partner means that
a molecule is missing.

What the output does not tell:

- `confidence`, `unanimous` and the number of agreeing mappers measure agreement, not chemistry. Several mappers can
  agree on a map that breaks the fewest bonds and is still wrong.
- `mcs` returns the map with the fewest broken and formed bonds. Ester hydrolysis, phosphate transfer, rearrangements
  and cycloadditions often have several with the same number, or a mechanism that breaks more.
- RXNMapper reads at most 512 tokens. Reactions with large cofactors can exceed that; use `mcs`.

## Choose

Compare `bond_changes` of each candidate with the list from the mechanism, by atom and not by molecule. Methylation of
C2 and of C6 of the same substrate are both "methyl from SAM to the substrate". Then write the chosen map:

```bash
pairzyme map -r '<mapped_rxn of the candidate, or your own>' --mapper given -o mapping.json
```

## Use it in the build

- Name `mapping.json` under `maps:`. `pairzyme build` stops if a molecule of the map is missing or the reaction is not balanced.
- Give every state as a list of all its molecules. A molecule that is already in the receptor is
  `receptor:CHAIN:RESSEQ`, also a protein residue that reacts.
- For a hydride or proton transfer, name the two heavy atoms under `coupled.assembly.contacts` by map number.
- For an in-line displacement, set `coupled.assembly.angles`.
- Metals stay in the receptor. If the source structure lacks one that the mechanism needs, take its position from a
  structure of the same or a homologous protein, with every ligand that structure reports, before the build.
  `pairzyme curate` keeps metals and says so in `pocket.json`.

`docs/docking.md` lists the keys.

## Check the result

1. `summary.json`: `bond_changes` is the list from the mechanism, and `seed_geometry` gives the distances of the bonds
   to form and the attack angles in R.
2. `components.json`: look up reacting atoms by map number. Atom names in a docked molecule follow the order of its
   file, not the chemical numbering.
3. `pairzyme validate` for every molecule, and a look at both complexes.
4. With QM/MM structures of the same step: `pairzyme validate-oracle` compares the reaction centre
   (`docs/pair_diagnostics.md`). A comparison with the structure from which the pair was made shows consistency, not accuracy.

## Report

State the source of the mechanism, the bonds that break and form with atom names, the mappings that were rejected and
why, and any step that the source does not support. The product complex is a starting geometry; it is not an optimized
structure.
