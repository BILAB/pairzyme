"""Unit tests for aam/bond_changes.py — no rxnmapper dependency.

Uses a hand-mapped esterification reaction SMILES. The forming bond is the
new C-O ester; the breaking bond is the C-O of the carboxylic acid OH.
"""

from __future__ import annotations

import pytest

from enzyrxpair.aam.bond_changes import extract_bond_changes


def test_extract_bond_changes_esterification() -> None:
    # CH3-OH + HO-C(=O)-CH3 -> CH3-O-C(=O)-CH3 + H2O
    # We give a hand-mapped SMILES with explicit mapping numbers.
    # Methanol: [CH3:1][OH:2]
    # Acetic acid: [OH:6][C:3](=[O:5])[CH3:4]
    # Ester: [CH3:1][O:2][C:3](=[O:5])[CH3:4]
    # Water: [OH:6] (lost from product side, mapped to nothing in product)
    rxn = "[CH3:1][OH:2].[OH:6][C:3](=[O:5])[CH3:4]>>[CH3:1][O:2][C:3](=[O:5])[CH3:4]"
    bcs = extract_bond_changes(rxn)
    pairs = [(min(b.map_i, b.map_j), max(b.map_i, b.map_j), b.kind) for b in bcs]
    # forming: 2-3 (alcohol O to acid C)
    # breaking: 3-6 (acid C to leaving OH oxygen)
    assert (2, 3, "forming") in pairs
    assert (3, 6, "breaking") in pairs


def test_extract_bond_changes_no_change_returns_empty() -> None:
    rxn = "[CH3:1][CH3:2]>>[CH3:1][CH3:2]"
    bcs = extract_bond_changes(rxn)
    assert bcs == []


def test_extract_bond_changes_invalid_input_raises() -> None:
    with pytest.raises(ValueError, match=">>"):
        extract_bond_changes("CC.CCO")
