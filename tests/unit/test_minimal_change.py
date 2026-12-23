"""Atom mapping with the fewest broken and formed bonds."""
from __future__ import annotations

import json

import pytest
from click.testing import CliRunner
from rdkit import Chem

from enzyrxpair.aam.bond_changes import extract_bond_changes
from enzyrxpair.aam.minimal_change import map_minimal_change
from enzyrxpair.cli import cli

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
    res = map_minimal_change(rxn)
    assert _elements(res.mapped_rxn) == expected
    assert res.n_bonds_changed == len(expected) and res.n_unmapped == 0


def test_right_substrate_loses_the_diphosphate():
    """Both substrates of prenyl transfer have the same skeleton; the allylic one is the donor."""
    r = map_minimal_change(f"CC(C)=CC{PP}.CC(=C)CC{PP}>>CC(C)=CCC/C(C)=C/C{PP}.[O-]P(=O)([O-])OP(=O)([O-])[O-]")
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
