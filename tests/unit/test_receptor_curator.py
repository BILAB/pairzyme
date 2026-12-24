"""Unit tests for the general-purpose receptor curator (5 source modes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pairzyme.receptor.curator import curate_receptor


PDB_HOLO = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       2.000   0.000   0.000  1.00  0.00           C
HETATM    3 MG    MG A 100      10.000  10.000  10.000  1.00  0.00          MG
HETATM    4  C1  GPP A 200      15.000  15.000  15.000  1.00  0.00           C
HETATM    5  C2  GPP A 200      16.000  15.000  15.000  1.00  0.00           C
HETATM    6  O   WAT A 300      50.000  50.000  50.000  1.00  0.00           O
END
"""

PDB_APO = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       2.000   0.000   0.000  1.00  0.00           C
HETATM    3 MG    MG A 100      10.000  10.000  10.000  1.00  0.00          MG
HETATM    4  O   WAT A 300      50.000  50.000  50.000  1.00  0.00           O
END
"""


@pytest.fixture
def holo(tmp_path: Path) -> Path:
    p = tmp_path / "holo.pdb"
    p.write_text(PDB_HOLO)
    return p


@pytest.fixture
def apo(tmp_path: Path) -> Path:
    p = tmp_path / "apo.pdb"
    p.write_text(PDB_APO)
    return p


def test_af3_mode_drops_ligand(holo: Path, tmp_path: Path) -> None:
    res = curate_receptor(holo, tmp_path / "out", source_mode="af3")
    text = res.receptor_pdb.read_text()
    assert "GPP" not in text
    assert "MG" in text
    assert "WAT" not in text
    pocket = json.loads((tmp_path / "out" / "pocket.json").read_text())
    assert pocket["source_mode"] == "af3"
    assert pocket["n_ligand_atoms_dropped"] == 2
    assert pocket["n_ligand_atoms_kept"] == 0


def test_keep_ordered_water_is_explicit_and_counted(holo, tmp_path):
    result = curate_receptor(holo, tmp_path / 'wet', source_mode='af3', keep_waters=True)
    assert 'WAT' in result.receptor_pdb.read_text()
    record = json.loads((tmp_path / 'wet/pocket.json').read_text())
    assert record['water_atoms_kept'] == 1 and record['water_atoms_dropped'] == 0
    curate_receptor(holo, tmp_path / 'dry', source_mode='af3')
    record = json.loads((tmp_path / 'dry/pocket.json').read_text())
    assert record['water_atoms_kept'] == 0 and record['water_atoms_dropped'] == 1


@pytest.mark.parametrize('record', ['SSBOND', 'LINK  '])
def test_explicit_connections_stop_before_curation(holo, tmp_path, record):
    original = holo.read_text()
    holo.write_text(record + '\n' + original)
    with pytest.raises(ValueError, match='names no residue'):
        curate_receptor(holo, tmp_path / 'out', source_mode='af3')
    assert not (tmp_path / 'out/receptor.pdb').exists()


def test_merge_preserves_receptor_connection_evidence(tmp_path):
    from pairzyme.docking.merge import merge_receptor_and_top_pose

    receptor = tmp_path / 'receptor.pdb'
    receptor.write_text('SSBOND   1 CYS A   1    CYS A   2\n' + PDB_APO.replace('END\n', '')
                        + 'CONECT    1    2\nEND\n')
    ligand = tmp_path / 'ligand.pdb'
    ligand.write_text('HETATM    1  C1  LIG X   1      20.000  20.000  20.000  1.00  0.00           C\nEND\n')
    output = tmp_path / 'complex.pdb'
    merge_receptor_and_top_pose(receptor, ligand, output, 'LIG')
    text = output.read_text()
    assert 'SSBOND   1 CYS A   1    CYS A   2' in text
    assert 'CONECT    1    2' in text


def test_apo_mode_no_ligand_present(apo: Path, tmp_path: Path) -> None:
    res = curate_receptor(
        apo, tmp_path / "out", source_mode="apo", pocket_center=(5.0, 5.0, 5.0)
    )
    text = res.receptor_pdb.read_text()
    assert "GPP" not in text
    assert "MG" in text
    pocket = json.loads((tmp_path / "out" / "pocket.json").read_text())
    assert pocket["source_mode"] == "apo"
    assert pocket["pocket_center"][0] == pytest.approx(5.0)
    assert pocket["n_ligand_atoms_dropped"] == 0
    assert pocket["n_ligand_atoms_kept"] == 0


def test_curation_preserves_retained_cofactor_graph(tmp_path):
    source = tmp_path / 'cofactor.pdb'
    text = PDB_HOLO.replace('END\n', '')
    text += ('HETATM99998  C1  NAD A 400      25.000  25.000  25.000  1.00  0.00           C\n'
             'HETATM99999  C2  NAD A 400      26.000  25.000  25.000  1.00  0.00           C\n'
             'CONECT999989999999999\nCONECT    4    5\nEND\n')
    source.write_text(text)
    result = curate_receptor(source, tmp_path / 'product', source_mode='product',
                             ligand_resnames=['GPP'], keep_static=['NAD'])
    assert 'CONECT999989999999999' in result.receptor_pdb.read_text()
    assert 'CONECT999989999999999' in result.stripped_pdb.read_text()
    assert 'CONECT    4    5' in result.receptor_pdb.read_text()
    assert 'CONECT    4    5' not in result.stripped_pdb.read_text()


def test_curation_rejects_dangling_bonds(holo, tmp_path):
    holo.write_text(holo.read_text().replace('END\n', 'CONECT    4 9999\nEND\n'))
    with pytest.raises(ValueError, match='Invalid CONECT'):
        curate_receptor(holo, tmp_path / 'out', source_mode='af3')
    assert not (tmp_path / 'out/receptor.pdb').exists()


def test_apo_mode_without_a_centre_stops(apo: Path, tmp_path: Path) -> None:
    """It did, with a 20 A box at the centre of mass. Without a centre there is no pocket, so curation stops."""
    from click.testing import CliRunner

    from pairzyme.cli import cli

    result = CliRunner().invoke(cli, ["curate", "--pdb", str(apo), "--mode", "apo", "--out", str(tmp_path / "out")])
    assert result.exit_code != 0 and "--pocket-center" in result.output
    assert not (tmp_path / "out" / "pocket.json").exists()


def test_analogue_mode_drops_named_analogue(holo: Path, tmp_path: Path) -> None:
    res = curate_receptor(
        holo, tmp_path / "out", source_mode="analogue", ligand_resnames=["GPP"]
    )
    text = res.receptor_pdb.read_text()
    assert "GPP" not in text
    pocket = json.loads((tmp_path / "out" / "pocket.json").read_text())
    assert pocket["source_mode"] == "analogue"
    # Box centred on dropped GPP centroid (15.5, 15, 15)
    assert pocket["pocket_center"][0] == pytest.approx(15.5)


def test_homologue_mode_drops_ligand(holo: Path, tmp_path: Path) -> None:
    res = curate_receptor(holo, tmp_path / "out", source_mode="homologue")
    text = res.receptor_pdb.read_text()
    assert "GPP" not in text
    pocket = json.loads((tmp_path / "out" / "pocket.json").read_text())
    assert pocket["source_mode"] == "homologue"


def test_product_mode_keeps_ligand_emits_stripped_copy(holo: Path, tmp_path: Path) -> None:
    res = curate_receptor(
        holo, tmp_path / "out", source_mode="product", ligand_resnames=["GPP"]
    )
    receptor_text = res.receptor_pdb.read_text()
    stripped_text = res.stripped_pdb.read_text()
    assert "GPP" in receptor_text  # kept
    assert "GPP" not in stripped_text  # stripped sibling exists too
    pocket = json.loads((tmp_path / "out" / "pocket.json").read_text())
    assert pocket["source_mode"] == "product"
    assert pocket["n_ligand_atoms_dropped"] == 0
    assert pocket["n_ligand_atoms_kept"] == 2


def test_apo_mode_with_named_ligand_resname_raises_nothing(apo: Path, tmp_path: Path) -> None:
    # apo mode allows ligand_resnames=[] / None
    res = curate_receptor(
        apo, tmp_path / "out", source_mode="apo", ligand_resnames=[], pocket_center=(1.0, 2.0, 3.0)
    )
    assert res.source_mode == "apo" and res.pocket_center == (1.0, 2.0, 3.0)
