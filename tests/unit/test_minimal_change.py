"""Atom mapping with the fewest broken and formed bonds."""
from __future__ import annotations

import json

import pytest
from click.testing import CliRunner
from rdkit import Chem

from pairzyme.aam.bond_changes import extract_bond_changes
from pairzyme.aam.minimal_change import map_minimal_change
from pairzyme.cli import cli

PP = "OP(=O)([O-])OP(=O)([O-])[O-]"


def _elements(mapped):
    """Changed bonds as (kind, elements), and a check that every atom is mapped once per side."""
    r, p = (Chem.MolFromSmiles(s) for s in mapped.split(">>"))
    symbol = {a.GetAtomMapNum(): a.GetSymbol() for a in r.GetAtoms()}
    assert 0 not in symbol and symbol == {a.GetAtomMapNum(): a.GetSymbol() for a in p.GetAtoms()}
    return sorted((c.kind, "".join(sorted((symbol[c.map_i], symbol[c.map_j]))))
                  for c in extract_bond_changes(mapped))


@pytest.mark.parametrize("rxn, expected", [
    # methyl transfer between two molecules
    ("C[S+](C)CCN.Oc1ccccc1>>CSCCN.COc1ccccc1", [("breaking", "CS"), ("forming", "CO")]),
    # substitution at carbon, with a protein-like acid
    ("ClCCCl.CC(=O)[O-]>>[Cl-].CC(=O)OCCCl", [("breaking", "CCl"), ("forming", "CO")]),
    # two substrates with the same skeleton join
    (f"CC(C)=CC{PP}.CC(=C)CC{PP}>>CC(C)=CCC/C(C)=C/C{PP}.[O-]P(=O)([O-])OP(=O)([O-])[O-]",
     [("breaking", "CO"), ("forming", "CC")]),
    # dehydration, and the reverse
    ("OCC(O)C(=O)[O-]>>C=C(O)C(=O)[O-].O", [("breaking", "CO")]),
    ("C=C(O)C(=O)[O-].O>>OCC(O)C(=O)[O-]", [("forming", "CO")]),
    # a double bond moves and a hydride is transferred: no bond between heavy atoms changes
    ("CC1CCC(=O)CC1=C>>CC1=C(C)CC(=O)CC1", []),
    ("CCO.NC(=O)C1=C[N+](C)=CC=C1>>CC=O.NC(=O)C1=CN(C)C=CC1", []),
    # Claisen condensation with loss of CO2
    ("CC(=O)SC.[O-]C(=O)CC(=O)N>>CC(=O)CC(=O)N.C[S-].O=C=O",
     [("breaking", "CC"), ("breaking", "CS"), ("forming", "CC")]),
])
def test_known_reactions(rxn, expected):
    """The bonds that change, for the molecules in the given and in the reverse order."""
    sides = [side.split(".") for side in rxn.split(">>")]
    centres = []
    for order in (1, -1):
        res = map_minimal_change(">>".join(".".join(side[::order]) for side in sides))
        assert _elements(res.mapped_rxn) == expected
        assert res.n_bonds_changed == len(expected) and res.n_unmapped == 0
        centres.append(_broken_carbons(res.mapped_rxn))
    assert centres[0] == centres[1]


def _broken_carbons(mapped):
    """The carbons of the bonds that break: SMILES of their molecule, written from this atom."""
    mol = Chem.MolFromSmiles(mapped.split(">>")[0])
    index = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms()}
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    ends = {index[m] for c in extract_bond_changes(mapped) if c.kind == "breaking" for m in (c.map_i, c.map_j)}
    return sorted(Chem.MolToSmiles(molecule, rootedAtAtom=rows.index(i))
                  for rows, molecule in zip(Chem.GetMolFrags(mol), Chem.GetMolFrags(mol, asMols=True))
                  for i in rows if i in ends and mol.GetAtomWithIdx(i).GetSymbol() == "C")


@pytest.mark.parametrize("substrates", [f"CC(C)=CC{PP}.CC(=C)CC{PP}", f"CC(=C)CC{PP}.CC(C)=CC{PP}"])
def test_right_substrate_loses_the_diphosphate(substrates):
    """Both substrates of prenyl transfer have the same skeleton; the allylic one is the donor, in either order."""
    r = map_minimal_change(f"{substrates}>>CC(C)=CCC/C(C)=C/C{PP}.[O-]P(=O)([O-])OP(=O)([O-])[O-]")
    mol = Chem.MolFromSmiles(r.mapped_rxn.split(">>")[0])
    (broken,) = [c for c in extract_bond_changes(r.mapped_rxn) if c.kind == "breaking"]
    carbon = next(a for a in mol.GetAtoms() if a.GetAtomMapNum() in (broken.map_i, broken.map_j)
                  and a.GetSymbol() == "C")
    assert any(n.GetIsAromatic() or any(b.GetBondTypeAsDouble() == 2 for b in n.GetBonds())
               for n in carbon.GetNeighbors() if n.GetSymbol() == "C")


def test_undecided_mechanism_is_not_reported_as_certain():
    res = map_minimal_change("C[S+](C)C.Oc1cccc(CO)c1>>CSC.COc1cccc(CO)c1")
    assert res.n_equivalent == 1
    # ester hydrolysis: the water oxygen may end in the acid (acyl cleavage) or in the alcohol
    res = map_minimal_change("CC(=O)OCC.O>>CC(=O)O.OCC")
    assert res.confidence < 1

    def broken_carbon(mapped):
        """Heavy neighbours of the carbon whose bond to oxygen breaks: 3 in the acyl group, 2 in ethyl."""
        mol = Chem.MolFromSmiles(mapped.split(">>")[0])
        (bond,) = [c for c in extract_bond_changes(mapped) if c.kind == "breaking"]
        return next(a.GetDegree() for a in mol.GetAtoms()
                    if a.GetAtomMapNum() in (bond.map_i, bond.map_j) and a.GetSymbol() == "C")
    assert {broken_carbon(m) for m in [res.mapped_rxn, *res.alternatives][:2]} == {2, 3}


def test_missing_molecule_is_reported(tmp_path):
    out = tmp_path / "map.json"
    r = CliRunner().invoke(cli, ["map", "-r", "CC(=O)OC>>CC(=O)[O-]", "--mapper", "mcs", "--out", str(out)])
    assert r.exit_code == 0 and "heavy atoms have no partner" in r.output
    assert json.loads(out.read_text())["confidence"] == 0


def _hydrogen_partners(mapped):
    """{map number of a hydrogen: element of the atom it is bonded to} for each side, from RDKit."""
    params = Chem.SmilesParserParams()
    params.removeHs = False
    sides = []
    for side in mapped.split(">>"):
        mol = Chem.MolFromSmiles(side, params)
        sides.append({a.GetAtomMapNum(): [n.GetSymbol() for n in a.GetNeighbors()]
                      for a in mol.GetAtoms() if a.GetAtomicNum() == 1 and a.GetAtomMapNum()})
    return sides


@pytest.mark.parametrize("reaction, partners", [
    ("[CH3:1][O:2][H:3].N>>[CH3:1][O-:2].[NH3+][H:3]", [{3: ["O"]}, {3: ["N"]}]),
    ("CC(=O)[S:1][H:9].[OH2:3]>>CC(=O)[S-:1].[OH2+:3][H:9]", [{9: ["S"]}, {9: ["O"]}]),
    ("C[C:1]([H:7])([OH:2])C.[NH2+:4]=C>>C[C:1](=[OH+:2])C.[NH2+:4]C[H:7]", [{7: ["C"]}, {7: ["C"]}]),     # hydride
])
def test_given_proton_keeps_its_number(reaction, partners):
    result = CliRunner().invoke(cli, ["map", "-r", reaction, "--mapper", "given"])
    assert result.exit_code == 0, result.output
    mapped = json.loads(result.stdout)["mapped_rxn"]
    assert _hydrogen_partners(mapped) == partners
    for side in mapped.split(">>"):         # every heavy atom has a number of its own
        numbers = [a.GetAtomMapNum() for a in Chem.MolFromSmiles(side).GetAtoms()]
        assert 0 not in numbers and len(set(numbers)) == len(numbers) and not set(numbers) & set(partners[0])


@pytest.mark.parametrize("reaction, message", [
    ("[CH3:1][O:2][H:3].N>>[CH3:1][O-:2].[NH3+:3]", "different elements"),
    ("[CH3:1][O:2][H:3].N[H:3]>>[CH3:1][O-:2].[NH3+][H:3]", "occurs twice on the reactant side")])
def test_given_proton_numbers_are_checked(reaction, message):
    result = CliRunner().invoke(cli, ["map", "-r", reaction, "--mapper", "given"])
    assert result.exit_code == 1 and message in result.output


@pytest.mark.parametrize("reaction, heavy, hydrogens", [
    ("O=C=O.O([H])[H]>>O=C([O-])O[H].[H+]", 0, 1),              # carbonic anhydrase
    ("[O][O-].[O][O-].[H+].[H+]>>O=O.O([H])O[H]", 0, 2),        # superoxide dismutase
    ("CC(=O)OC>>CC(=O)[O-].[H+]", 1, 1),                        # the methyl group is missing
    ("CC(=O)O.CO>>CC(=O)OC.O", 0, 0)])
def test_missing_protons_are_no_heavy_atoms(reaction, heavy, hydrogens):
    result = CliRunner().invoke(cli, ["map", "-r", reaction, "--mapper", "mcs"])
    assert result.exit_code == 0
    counts = [sum(a.GetAtomicNum() > 1 for a in Chem.MolFromSmiles(s).GetAtoms()) for s in reaction.split(">>")]
    assert abs(counts[0] - counts[1]) == heavy
    assert (f"{heavy} heavy atoms have no partner" in result.stderr) == (heavy > 0)
    assert ("heavy atoms have no partner" in result.stderr) == (heavy > 0)
    assert (f"{hydrogens} hydrogen(s)" in result.stderr) == (hydrogens > 0)
    assert (json.loads(result.stdout)["confidence"] == 0) == (heavy > 0)
