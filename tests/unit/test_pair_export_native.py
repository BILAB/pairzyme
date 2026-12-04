"""Native endpoint export must retain state chemistry and named coordinates."""

from dataclasses import replace
import json
from types import SimpleNamespace

from click.testing import CliRunner
import numpy as np
import pytest

from enzyrxpair.cli import cli
from enzyrxpair.pair_selection.emit import write_pair
from enzyrxpair.pair_selection.enumerate import PoseRecord


ROTATION = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
TRANSLATION = np.array([10., -3., 5.])


def atom(serial, name, resname, chain, resseq, xyz, element="C", charge="", record="HETATM"):
    x, y, z = xyz
    return (f"{record:6}{serial:5d} {name:>4} {resname:3} {chain}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  0.75 12.34          {element:>2}{charge:2}\n")


def pose(path, state):
    return PoseRecord(path, path, state, "af3", 0, "multiseed", 1, np.empty((0, 3)))


@pytest.fixture
def native_pair(tmp_path):
    r_file, p_file = tmp_path / "source_R.pdb", tmp_path / "source_P.pdb"
    r_file.write_text(
        "HEADER    NATIVE REACTANT\n"
        + atom(1, "CA", "ALA", "A", 1, (-2, 0, 1), record="ATOM")
        + atom(10, "C1", "LIG", "X", 1, (1, 0, 0))
        + atom(12, "C2", "LIG", "X", 1, (2, 0, 0))
        + atom(20, "SD", "SAM", "Y", 9, (8, 0, 0), "S")
        + "CONECT   10   12\nEND\n")
    p_file.write_text(
        "HEADER    NATIVE PRODUCT\n"
        + atom(1, "CA", "ALA", "B", 2, (9, 8, 7), record="ATOM")
        + atom(12, "C2", "PRD", "X", 4, (7, 8, 9))
        + atom(11, "H1", "PRD", "X", 4, (4, 5, 6), "H")
        + atom(10, "C1", "PRD", "X", 4, (1, 2, 3))
        + atom(20, "SD", "SAH", "Y", 9, (4, 1, 2), "S")
        + atom(30, "NA", "NA", "Z", 3, (0, 0, 0), "Na", "1+")
        + atom(40, "O", "DOD", "W", 5, (2, 0, 0), "O")
        + atom(41, "D1", "DOD", "W", 5, (2.95, 0, 0), "D")
        + atom(42, "D2", "DOD", "W", 5, (1.7, .9, 0), "D")
        + "CONECT   10   11   12\nCONECT   40   41   42\nEND\n")
    return pose(r_file, "R"), pose(p_file, "P")


def export(r, p, out_dir, **kwargs):
    return write_pair(r, p, rotation=ROTATION, translation=TRANSLATION,
                      out_dir=out_dir, **kwargs)


def atoms_by_serial(pdb):
    return {int(line[6:11]): line for line in pdb.read_text().splitlines()
            if line.startswith(("ATOM  ", "HETATM"))}


def test_equal_ligand_counts_do_not_copy_r_cofactor_or_zip_coordinates(native_pair, tmp_path):
    r, p = native_pair
    text = p.complex_pdb.read_text()
    text = "\n".join(line for line in text.splitlines()
                     if not (line.startswith("HETATM") and int(line[6:11]) == 11)) + "\n"
    p.complex_pdb.write_text(text.replace("CONECT   10   11   12", "CONECT   10   12"))
    _, p_out = export(r, p, tmp_path / "out")
    rows = atoms_by_serial(p_out)
    assert rows[20][17:20] == "SAH"
    assert rows[10][12:16].strip() == "C1"
    assert [float(rows[10][i:i + 8]) for i in (30, 38, 46)] == [8., -2., 8.]
    assert [float(rows[12][i:i + 8]) for i in (30, 38, 46)] == [2., 4., 14.]


@pytest.mark.parametrize("ligand_chain", ["X", "Q"])
def test_native_product_names_and_coordinates_survive_permutation_and_hydrogens(
    native_pair, tmp_path, ligand_chain,
):
    r, p = native_pair
    originals = {record.complex_pdb: record.complex_pdb.read_bytes() for record in (r, p)}
    r_out, p_out = export(r, p, tmp_path / "out", ligand_chain=ligand_chain)
    assert r_out.read_bytes() == originals[r.complex_pdb]
    rows = atoms_by_serial(p_out)
    # Independent expected values for a 90-degree z rotation plus translation.
    expected = {1: (2, 6, 12), 10: (8, -2, 8), 11: (5, 1, 11),
                12: (2, 4, 14), 20: (9, 1, 7), 30: (10, -3, 5),
                40: (10, -1, 5), 41: (10, -.05, 5), 42: (9.1, -1.3, 5)}
    assert rows[20][17:20] == "SAH"
    assert rows[10][12:16].strip() == "C1"
    assert rows[12][12:16].strip() == "C2"
    assert rows[1][21:27] == "B   2 "
    assert set(rows) == set(expected)
    for serial, xyz in expected.items():
        np.testing.assert_allclose([float(rows[serial][i:i + 8]) for i in (30, 38, 46)], xyz)
    assert all(path.read_bytes() == contents for path, contents in originals.items())


def test_native_charge_isotope_and_connection_records_are_preserved(native_pair, tmp_path):
    r, p = native_pair
    # Valid PDB linkage records are metadata, not a graph inferred by this exporter.
    linkage = ("SSBOND   1 CYS B    6    CYS B    7                          1555   1555  2.03\n"
               "LINK         SG  CYS B   6                 ZN    ZN Z   8     1555   1555  2.30\n")
    source = p.complex_pdb.read_text()
    source = source.replace("CONECT   10", atom(50, "SG", "CYS", "B", 6, (0, 1, 0), "S", record="ATOM")
                            + atom(51, "SG", "CYS", "B", 7, (0, 3.03, 0), "S", record="ATOM")
                            + atom(52, "ZN", "ZN", "Z", 8, (2.3, 1, 0), "Zn", "2+")
                            + "CONECT   10")
    p.complex_pdb.write_text(linkage + source)
    _, p_out = export(r, p, tmp_path / "out")
    assert p_out.read_text().startswith(linkage)
    rows = atoms_by_serial(p_out)
    assert rows[30][76:80] == "Na1+"
    assert rows[41][76:78] == " D"
    assert rows[42][76:78] == " D"
    assert rows[52][76:80] == "Zn2+"
    source_connections = [line for line in p.complex_pdb.read_text().splitlines()
                          if line.startswith(("CONECT", "LINK", "SSBOND"))]
    assert [line for line in p_out.read_text().splitlines()
            if line.startswith(("CONECT", "LINK", "SSBOND"))] == source_connections


@pytest.mark.parametrize("change", ["fewer_atoms", "more_atoms", "duplicate_identity", "missing_identity"])
def test_native_export_requires_no_r_product_atom_correspondence(native_pair, tmp_path, change):
    r, p = native_pair
    text = p.complex_pdb.read_text()
    if change == "fewer_atoms":
        # The product may lose ligand atoms or whole components.
        text = "\n".join(line for line in text.splitlines()
                         if not (line.startswith("HETATM") and int(line[6:11]) in {11, 12, 20})) + "\n"
        text = text.replace("CONECT   10   11   12\n", "")
    elif change == "more_atoms":
        text = text.replace("END\n", atom(99, "O1", "BYO", "V", 8, (1, 1, 1), "O") + "END\n")
    elif change == "duplicate_identity":
        text = text.replace("END\n", atom(99, "C1", "PRD", "X", 4, (9, 9, 9)) + "END\n")
    else:
        text = text.replace("  C1 PRD", "     PRD")
        assert "  C1 PRD" not in text
    p.complex_pdb.write_text(text)
    r_out, p_out = export(r, p, tmp_path / "out")
    source_rows = atoms_by_serial(p.complex_pdb)
    output_rows = atoms_by_serial(p_out)
    assert set(source_rows) == set(output_rows)
    assert all(source_rows[s][:30] == output_rows[s][:30] for s in source_rows)
    assert sorted(path.name for path in p_out.parent.iterdir()) == ["P.pdb", "R.pdb", "common_topology_diagnostic.json"]
    diagnostic = json.loads((p_out.parent / "common_topology_diagnostic.json").read_text())
    assert diagnostic["status"] == "not_emitted"
    assert diagnostic["reason"]
    assert r_out.read_bytes() == r.complex_pdb.read_bytes()


def test_native_text_outside_coordinates_and_line_endings_is_unchanged(native_pair, tmp_path):
    r, p = native_pair
    r.complex_pdb.write_bytes(r.complex_pdb.read_bytes().replace(b"\n", b"\r\n").rstrip(b"\r\n"))
    source = p.complex_pdb.read_bytes().replace(b"\n", b"\r\n").rstrip(b"\r\n")
    p.complex_pdb.write_bytes(source)
    r_out, p_out = export(r, p, tmp_path / "out")
    assert r_out.read_bytes() == r.complex_pdb.read_bytes()
    before = source.splitlines(keepends=True)
    after = p_out.read_bytes().splitlines(keepends=True)
    assert len(before) == len(after)
    for original, emitted in zip(before, after):
        if original.startswith((b"ATOM  ", b"HETATM")):
            assert original[:30] + original[54:] == emitted[:30] + emitted[54:]
        else:
            assert original == emitted


@pytest.mark.parametrize("defect", ["malformed", "nonfinite", "overflow"])
def test_unrepresentable_product_coordinates_fail_before_outputs(native_pair, tmp_path, defect):
    r, p = native_pair
    text = p.complex_pdb.read_text()
    if defect == "overflow":
        p.complex_pdb.write_text(text.replace("   7.000", "9999.999", 1))
        translation = np.array([10000., 0., 0.])
    else:
        p.complex_pdb.write_text(text.replace("   7.000", " corrupt" if defect == "malformed" else "     nan", 1))
        translation = TRANSLATION
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="pair emit"):
        write_pair(r, p, rotation=ROTATION, translation=translation, out_dir=out)
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.parametrize("rotation,translation", [
    (np.eye(2), TRANSLATION), (ROTATION, np.array([1., 2.])),
    (ROTATION * np.nan, TRANSLATION), (ROTATION, np.array([np.inf, 0., 0.])),
])
def test_invalid_transform_does_not_write(native_pair, tmp_path, rotation, translation):
    r, p = native_pair
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="pair emit"):
        write_pair(r, p, rotation=rotation, translation=translation, out_dir=out)
    assert not out.exists() or not list(out.iterdir())


def test_export_refuses_to_overwrite_either_source(native_pair, tmp_path):
    r, p = native_pair
    p_source = tmp_path / "P.pdb"
    p_source.write_bytes(p.complex_pdb.read_bytes())
    p = replace(p, complex_pdb=p_source)
    before = p_source.read_bytes()
    with pytest.raises(ValueError, match="source"):
        export(r, p, tmp_path)
    assert p_source.read_bytes() == before
    assert not (tmp_path / "R.pdb").exists()


def test_pair_search_calls_native_export_and_labels_unassessed_chemistry(native_pair, tmp_path, monkeypatch):
    import enzyrxpair.pair_selection as selection

    r, p = native_pair
    docked = tmp_path / "docked"
    for record in (r, p):
        directory = docked / "af3" / "recv00" / record.state / "multiseed"
        directory.mkdir(parents=True)
        (directory / "complex_top1.pdb").write_bytes(record.complex_pdb.read_bytes())
        (directory / "receptor.pdb").write_bytes(record.complex_pdb.read_bytes())
    monkeypatch.setattr(selection, "pair_score", lambda *args, **kwargs: SimpleNamespace(
        total=1., rmsd=1., react_deviation=0., clash=0.,
        rotation=ROTATION, translation=TRANSLATION))
    mapping = tmp_path / "map.json"
    mapping.write_text('{}')
    out = tmp_path / "pairs"
    result = CliRunner().invoke(cli, ["pair-search", "--docked-dir", str(docked),
                                      "--map-json", str(mapping), "--out", str(out)])
    assert result.exit_code == 0, result.output
    pair_dir = out / "pairs_top01"
    assert (pair_dir / "R.pdb").read_bytes() == r.complex_pdb.read_bytes()
    assert atoms_by_serial(pair_dir / "P.pdb")[20][17:20] == "SAH"
    meta = json.loads((pair_dir / "meta.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert summary["pairs"] == [meta]
    assert meta["export"]["kind"] == "native_state_endpoints"
    assert meta["export"]["product_chemistry"]["status"] == "unassessed"
    assert meta["export"]["product_chemistry"]["accepted_for_md"] is False
    assert meta["export"]["common_topology_diagnostic"]["status"] == "not_emitted"
    assert meta["export"]["common_topology_diagnostic"]["reason"]
    np.testing.assert_array_equal(meta["export"]["p_to_r_transform"]["rotation"], ROTATION)
    np.testing.assert_array_equal(meta["export"]["p_to_r_transform"]["translation"], TRANSLATION)


def test_pair_search_help_describes_native_unassessed_exports():
    result = CliRunner().invoke(cli, ["pair-search", "--help"])
    assert result.exit_code == 0
    assert "native" in result.output
    assert "unassessed" in result.output
    assert "identical R/P topology" not in result.output
    assert "ready for Growing String" not in result.output
