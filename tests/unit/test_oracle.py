"""Synthetic-fixture unit tests for validation/qmmm_oracle.py.

A 4-atom cartoon: A B C D with a "ligand" residue LIG. Between state_a and
state_b, the bond A--B breaks and B--C forms. No protein scaffold needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyrxpair.validation.qmmm_oracle import (
    infer_reaction_center,
    parse_pdb,
    select_reactive_block,
)


PDB_A = """\
HEADER    SYNTHETIC TEST A
ATOM      1  A   LIG     1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  B   LIG     1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   LIG     1       4.500   0.000   0.000  1.00  0.00           C
ATOM      4  D   LIG     1       6.000   0.000   0.000  1.00  0.00           C
END
"""

PDB_B = """\
HEADER    SYNTHETIC TEST B
ATOM      1  A   LIG     1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  B   LIG     1       3.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   LIG     1       5.000   0.000   0.000  1.00  0.00           C
ATOM      4  D   LIG     1       6.500   0.000   0.000  1.00  0.00           C
END
"""


@pytest.fixture
def synth_pair(tmp_path: Path) -> tuple[Path, Path]:
    a = tmp_path / "a.pdb"
    b = tmp_path / "b.pdb"
    a.write_text(PDB_A)
    b.write_text(PDB_B)
    return a, b


def test_parse_pdb_atom_count(synth_pair: tuple[Path, Path]) -> None:
    structure = parse_pdb(synth_pair[0])
    assert len(structure.atoms) == 4
    assert {a.name for a in structure.atoms} == {"A", "B", "C", "D"}


def test_select_reactive_block_excludes_protein(synth_pair: tuple[Path, Path]) -> None:
    structure = parse_pdb(synth_pair[0])
    indices = select_reactive_block(structure)
    assert len(indices) == 4
    assert {structure.atoms[i].name for i in indices} == {"A", "B", "C", "D"}


def test_infer_reaction_center_breaks_AB_forms_BC(synth_pair: tuple[Path, Path]) -> None:
    a = parse_pdb(synth_pair[0])
    b = parse_pdb(synth_pair[1])
    bonds = infer_reaction_center(a, b)
    kinds = {(min(bc.atom_i, bc.atom_j), max(bc.atom_i, bc.atom_j)): bc.kind for bc in bonds}
    # B--C forms (indices 1, 2): B at 1.5 → 3.0 (was bonded to A); C at 4.0 → 4.5 (close to B in B)
    # A--B breaks (indices 0, 1)
    assert (0, 1) in kinds and kinds[(0, 1)] == "breaking"
    assert (1, 2) in kinds and kinds[(1, 2)] == "forming"


def test_infer_reaction_center_atom_count_mismatch(synth_pair: tuple[Path, Path], tmp_path: Path) -> None:
    a = parse_pdb(synth_pair[0])
    short = tmp_path / "short.pdb"
    short.write_text(
        "ATOM      1  A   LIG     1       0.000   0.000   0.000  1.00  0.00           C\nEND\n"
    )
    short_struct = parse_pdb(short)
    with pytest.raises(ValueError, match="atom counts"):
        infer_reaction_center(a, short_struct)
