"""Unit tests for docking helpers — no gnina / meeko execution."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from pairzyme.docking.gnina import parse_gnina_pdbqt
from pairzyme.docking.receptor_prep import estimate_box_from_ligand, strip_to_protein


PDB_WITH_LIGAND = """\
ATOM      1  CA  ALA A  10      10.000  10.000  10.000  1.00  0.00           C
ATOM      2  CA  GLY A  11      11.000  10.000  10.000  1.00  0.00           C
HETATM    3  C1  LIG A 200      20.000  20.000  20.000  1.00  0.00           C
HETATM    4  C2  LIG A 200      21.000  20.000  20.000  1.00  0.00           C
HETATM    5  O   WAT A 300      50.000  50.000  50.000  1.00  0.00           O
END
"""


def test_strip_to_protein_keeps_only_amino_acids(tmp_path: Path) -> None:
    src = tmp_path / "src.pdb"
    out = tmp_path / "out.pdb"
    src.write_text(PDB_WITH_LIGAND)
    strip_to_protein(src, out)
    text = out.read_text()
    assert "ALA" in text and "GLY" in text
    assert "LIG" not in text and "WAT" not in text


def test_strip_to_protein_keep_extra(tmp_path: Path) -> None:
    src = tmp_path / "src.pdb"
    out = tmp_path / "out.pdb"
    src.write_text(PDB_WITH_LIGAND)
    strip_to_protein(src, out, keep_extra=["LIG"])
    text = out.read_text()
    assert "LIG" in text
    assert "WAT" not in text


def test_estimate_box_from_ligand(tmp_path: Path) -> None:
    src = tmp_path / "src.pdb"
    src.write_text(PDB_WITH_LIGAND)
    center, size = estimate_box_from_ligand(src, "LIG", padding=5.0)
    assert center == pytest.approx((20.5, 20.0, 20.0))
    # x-extent is 1.0, plus 2 * 5.0 padding
    assert size[0] == pytest.approx(11.0)
    assert size[1] == pytest.approx(10.0)
    assert size[2] == pytest.approx(10.0)


GNINA_FAKE_PDBQT = """\
MODEL 1
REMARK VINA RESULT:    -8.345      0.000      0.000
REMARK CNNscore:       0.6543
REMARK CNNaffinity:    7.1234
ATOM      1  C   UNL     1       0.000   0.000   0.000  1.00  0.00     0.00 C
ENDMDL
MODEL 2
REMARK VINA RESULT:    -7.012      0.500      1.200
ATOM      1  C   UNL     1       0.500   0.000   0.000  1.00  0.00     0.00 C
ENDMDL
"""


def test_parse_gnina_pdbqt_two_poses(tmp_path: Path) -> None:
    p = tmp_path / "out.pdbqt"
    p.write_text(GNINA_FAKE_PDBQT)
    poses = parse_gnina_pdbqt(p)
    assert len(poses) == 2
    assert poses[0].rank == 1
    assert poses[0].affinity == pytest.approx(-8.345)
    assert poses[0].cnn_score == pytest.approx(0.6543)
    assert poses[0].cnn_affinity == pytest.approx(7.1234)
    assert poses[1].cnn_score is None
    assert poses[1].affinity == pytest.approx(-7.012)


# --- gnina arguments, meeko file writer,
#     receptor_pdb_to_pdbqt strip-by-default.

class _FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_run_gnina_passes_minimize_and_iters(monkeypatch, tmp_path: Path) -> None:
    """run_gnina(minimize=True, minimize_iters=20) appends both flags to argv."""
    from pairzyme.docking import gnina

    captured: dict[str, list[str]] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        # Touch the output path so the existence check passes.
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text("MODEL 1\nENDMDL\n")
        return _FakeProc(returncode=0)

    monkeypatch.setattr(gnina.subprocess, "run", fake_run)
    monkeypatch.setattr(gnina.shutil, "which", lambda name: "/usr/bin/gnina")

    out = tmp_path / "out.pdbqt"
    gnina.run_gnina(
        tmp_path / "rec.pdbqt",
        tmp_path / "lig.pdbqt",
        out,
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        minimize=True,
        minimize_iters=20,
    )
    cmd = captured["cmd"]
    assert "--minimize" in cmd
    assert "--minimize_iters=20" in cmd
    assert "--score_only" not in cmd


def test_run_gnina_score_only_takes_precedence_over_minimize(monkeypatch, tmp_path: Path) -> None:
    """When both score_only and minimize are True, --score_only wins (no --minimize)."""
    from pairzyme.docking import gnina

    captured: dict[str, list[str]] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_text("MODEL 1\nENDMDL\n")
        return _FakeProc(returncode=0)

    monkeypatch.setattr(gnina.subprocess, "run", fake_run)
    monkeypatch.setattr(gnina.shutil, "which", lambda name: "/usr/bin/gnina")

    gnina.run_gnina(
        tmp_path / "rec.pdbqt",
        tmp_path / "lig.pdbqt",
        tmp_path / "out.pdbqt",
        center=(0.0, 0.0, 0.0),
        size=(20.0, 20.0, 20.0),
        minimize=True,
        score_only=True,
    )
    cmd = captured["cmd"]
    assert "--score_only" in cmd
    assert "--minimize" not in cmd


def test_write_mol_pdbqt_file_matches_string(tmp_path: Path) -> None:
    """write_mol_pdbqt(mol, path) writes exactly mol_to_pdbqt_string(mol) content."""
    pytest.importorskip("meeko", reason="install pairzyme[docking] for PDBQT writer test")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from pairzyme.docking.meeko_prep import mol_to_pdbqt_string, write_mol_pdbqt

    mol = Chem.MolFromSmiles("CCO")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=7)
    expected = mol_to_pdbqt_string(mol)
    out = tmp_path / "ethanol.pdbqt"
    write_mol_pdbqt(mol, out)
    assert out.read_text() == expected


def test_mol_to_pdbqt_string_rejects_multi_fragment() -> None:
    """meeko's multi-fragment ValueError is mirrored at the PairZyme boundary."""
    from rdkit import Chem

    from pairzyme.docking.meeko_prep import mol_to_pdbqt_string

    mol = Chem.MolFromSmiles("CCC.O")
    mol = Chem.AddHs(mol)
    with pytest.raises(ValueError, match="single-fragment"):
        mol_to_pdbqt_string(mol)


def test_mol_to_pdbqt_string_rejects_implicit_hs() -> None:
    """meeko's implicit-H ValueError is mirrored at the PairZyme boundary."""
    from rdkit import Chem

    from pairzyme.docking.meeko_prep import mol_to_pdbqt_string

    mol = Chem.MolFromSmiles("CCO")  # no AddHs → implicit Hs only
    with pytest.raises(ValueError, match="explicit Hs"):
        mol_to_pdbqt_string(mol)


def test_receptor_pdb_to_pdbqt_strip_default(tmp_path: Path, monkeypatch) -> None:
    """receptor_pdb_to_pdbqt(strip=True) routes through strip_to_protein before obabel."""
    monkeypatch.setattr("pairzyme.docking.gnina.shutil.which", lambda name: name)
    from pairzyme.docking import receptor_prep

    src = tmp_path / "raw.pdb"
    src.write_text(PDB_WITH_LIGAND)

    captured: dict[str, str] = {}

    def fake_run(cmd, **kwargs):
        # cmd = ["obabel", in_pdb, "-O", out_pdbqt, "-xr", "-h"]
        captured["in_pdb"] = cmd[1]
        # Touch the out path with a fake PDBQT payload.
        out_idx = cmd.index("-O") + 1
        Path(cmd[out_idx]).write_text("REMARK fake pdbqt\n")
        return _FakeProc(returncode=0)

    monkeypatch.setattr(receptor_prep.subprocess, "run", fake_run)
    monkeypatch.setattr(receptor_prep, "set_hydrogen_bond_roles", lambda pdb, pdbqt, roles: pdbqt)

    out = tmp_path / "rec.pdbqt"
    receptor_prep.receptor_pdb_to_pdbqt(src, out)  # strip=True default
    assert out.exists()
    # The PDB passed to obabel is a stripped copy in the same dir as out_pdbqt,
    # NOT the original source — that is the protein-only path the plan calls for.
    assert captured["in_pdb"] != str(src)
    # And the temp file is cleaned up after success.
    assert all(not p.name.endswith(".pdb") or p == src for p in tmp_path.iterdir())


LYS_WITHOUT_HYDROGENS = """\
ATOM      1  N   LYS A   5     -32.036  54.148  37.964  1.00  0.00           N
ATOM      2  CA  LYS A   5     -31.913  55.300  38.850  1.00  0.00           C
ATOM      3  C   LYS A   5     -30.790  56.220  38.390  1.00  0.00           C
ATOM      4  O   LYS A   5     -29.840  56.450  39.130  1.00  0.00           O
ATOM      5  CB  LYS A   5     -31.660  54.860  40.290  1.00  0.00           C
ATOM      6  CG  LYS A   5     -31.530  56.010  41.280  1.00  0.00           C
ATOM      7  CD  LYS A   5     -31.270  55.510  42.690  1.00  0.00           C
ATOM      8  CE  LYS A   5     -31.140  56.660  43.670  1.00  0.00           C
ATOM      9  NZ  LYS A   5     -30.880  56.180  45.050  1.00  0.00           N
END
"""


@pytest.mark.skipif(shutil.which("obabel") is None, reason="needs Open Babel")
def test_receptor_pdbqt_marks_the_lysine_nitrogen_as_a_donor(tmp_path: Path) -> None:
    """gnina reads a donor from the polar hydrogens of the PDBQT; without them NZ is an acceptor."""
    from pairzyme.docking.receptor_prep import receptor_pdb_to_pdbqt

    src = tmp_path / "lys.pdb"
    src.write_text(LYS_WITHOUT_HYDROGENS)
    out = receptor_pdb_to_pdbqt(src, tmp_path / "lys.pdbqt", strip=False)
    atoms = [ln for ln in out.read_text().splitlines() if ln.startswith(("ATOM", "HETATM"))]

    def xyz(ln):
        return [float(ln[k : k + 8]) for k in (30, 38, 46)]

    nz = next(xyz(ln) for ln in atoms if ln[12:16].strip() == "NZ")
    near = [ln for ln in atoms if ln[77:].strip() == "HD"
            and sum((a - b) ** 2 for a, b in zip(xyz(ln), nz, strict=True)) < 1.25**2]
    assert near, "no polar hydrogen on NZ"


def test_receptor_pdb_to_pdbqt_no_strip_passes_through(tmp_path: Path, monkeypatch) -> None:
    """receptor_pdb_to_pdbqt(strip=False) forwards the input PDB directly to obabel."""
    monkeypatch.setattr("pairzyme.docking.gnina.shutil.which", lambda name: name)
    from pairzyme.docking import receptor_prep

    src = tmp_path / "raw.pdb"
    src.write_text(PDB_WITH_LIGAND)

    captured: dict[str, str] = {}

    def fake_run(cmd, **kwargs):
        captured["in_pdb"] = cmd[1]
        out_idx = cmd.index("-O") + 1
        Path(cmd[out_idx]).write_text("REMARK fake pdbqt\n")
        return _FakeProc(returncode=0)

    monkeypatch.setattr(receptor_prep.subprocess, "run", fake_run)
    monkeypatch.setattr(receptor_prep, "set_hydrogen_bond_roles", lambda pdb, pdbqt, roles: pdbqt)

    receptor_prep.receptor_pdb_to_pdbqt(src, tmp_path / "rec.pdbqt", strip=False)
    assert captured["in_pdb"] == str(src)


def test_empty_gnina_output_reports_the_message_of_gnina(tmp_path, monkeypatch):
    """gnina exits 0 without writing a pose if Open Babel does not find its plugins."""
    from pairzyme.docking import gnina

    tool = tmp_path / "gnina"
    tool.write_text('#!/bin/sh\nfor a; do case "$p" in -o) : > "$a";; esac; p="$a"; done\n'
                    'echo "Unable to find OpenBabel plugins" >&2\n')
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    with pytest.raises(RuntimeError, match="Unable to find OpenBabel plugins"):
        gnina.run_gnina("r.pdbqt", "l.pdbqt", tmp_path / "out.pdbqt", center=(0, 0, 0), size=(10, 10, 10))


def test_macrocycles_keep_atom_types_that_gnina_reads():
    pytest.importorskip("meeko")
    from pairzyme.docking.meeko_prep import mol_to_pdbqt_string, smiles_to_3d_mol

    text = mol_to_pdbqt_string(smiles_to_3d_mol("O=C1CCCCCCCCCCCCCCO1"))
    types = {ln.split()[-1] for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))}
    assert types <= {"C", "OA", "O", "HD", "H"}, types
