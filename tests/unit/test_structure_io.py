"""Format-aware structure I/O tests (PDB + mmCIF)."""

from __future__ import annotations

from pathlib import Path

import pytest

from enzyrxpair.validation.qmmm_oracle import parse_pdb
from enzyrxpair.validation.structure_io import (
    detect_format,
    read_as_pdb_text,
    write_as_pdb,
)


PDB_TEXT = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.500   1.000   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       2.500   2.000   0.000  1.00  0.00           O
END
"""


def test_detect_format_by_extension(tmp_path: Path) -> None:
    a = tmp_path / "x.pdb"
    a.write_text(PDB_TEXT)
    b = tmp_path / "x.cif"
    b.write_text("data_x\n")
    assert detect_format(a) == "pdb"
    assert detect_format(b) == "cif"


def test_detect_format_by_content_when_extension_missing(tmp_path: Path) -> None:
    p = tmp_path / "noext"
    p.write_text(PDB_TEXT)
    assert detect_format(p) == "pdb"
    q = tmp_path / "another"
    q.write_text("data_anything\nloop_\n_atom_site.type_symbol\n")
    assert detect_format(q) == "cif"


def test_detect_format_unknown_raises(tmp_path: Path) -> None:
    p = tmp_path / "weird.xyz"
    p.write_text("not a structure\n")
    with pytest.raises(ValueError, match="unknown structure format"):
        detect_format(p)


def test_read_as_pdb_text_roundtrip_pdb(tmp_path: Path) -> None:
    p = tmp_path / "x.pdb"
    p.write_text(PDB_TEXT)
    text = read_as_pdb_text(p)
    assert text == PDB_TEXT


def test_parse_pdb_handles_cif_input(tmp_path: Path) -> None:
    """gemmi reads CIF and we re-emit PDB lines parse_pdb can consume."""
    pytest.importorskip("gemmi")
    import gemmi

    src_pdb = tmp_path / "x.pdb"
    src_pdb.write_text(PDB_TEXT)
    structure = gemmi.read_structure(str(src_pdb))
    cif_path = tmp_path / "x.cif"
    structure.make_mmcif_document().write_file(str(cif_path))

    structure_obj = parse_pdb(cif_path)
    assert len(structure_obj.atoms) == 4
    assert {a.name for a in structure_obj.atoms} == {"N", "CA", "C", "O"}
    assert {a.resname for a in structure_obj.atoms} == {"ALA"}


def test_write_as_pdb_converts_cif_to_pdb(tmp_path: Path) -> None:
    pytest.importorskip("gemmi")
    import gemmi

    src_pdb = tmp_path / "x.pdb"
    src_pdb.write_text(PDB_TEXT)
    structure = gemmi.read_structure(str(src_pdb))
    cif_path = tmp_path / "x.cif"
    structure.make_mmcif_document().write_file(str(cif_path))

    out_pdb = tmp_path / "round.pdb"
    write_as_pdb(cif_path, out_pdb)
    text = out_pdb.read_text()
    assert "ATOM" in text
    assert "ALA" in text
