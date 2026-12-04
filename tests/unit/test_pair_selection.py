"""Unit tests for pair_selection: Kabsch + RMSD + top-K + emit invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from enzyrxpair.pair_selection.emit import write_pair
from enzyrxpair.pair_selection.enumerate import PoseRecord
from enzyrxpair.pair_selection.score import _kabsch_transform, _rmsd, pair_score
from enzyrxpair.pair_selection.select import select_top_k
from enzyrxpair.scoring.pair_reactive import (
    compute_pair_reactive_deviation_by_atom_pairs,
    load_atom_pairs_from_map,
    parse_atom_pairs_arg,
)


def _write_synthetic_complex(
    path: Path,
    *,
    protein_xyz: np.ndarray,
    ligand_xyz: np.ndarray,
    ligand_resname: str = "LIG",
) -> None:
    """Write a tiny PDB: 30 CA on chain A, ligand on chain X.

    Kabsch requires ≥ 30 CA atoms (defaults.py), so we always emit 30 CA at
    the protein xyz, repeating the last row to pad.
    """
    rows: list[str] = []
    protein = protein_xyz.copy()
    if protein.shape[0] < 30:
        pad = np.tile(protein[-1:], (30 - protein.shape[0], 1))
        protein = np.concatenate([protein, pad], axis=0)
    for i, (x, y, z) in enumerate(protein[:30], start=1):
        rows.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    for j, (x, y, z) in enumerate(ligand_xyz, start=1):
        atom_name = f"C{j}".ljust(4)
        rows.append(
            f"HETATM{(j+100):5d} {atom_name} {ligand_resname} X{j:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C"
        )
    rows.append("END")
    path.write_text("\n".join(rows) + "\n")


@pytest.fixture
def synth_pose_pair(tmp_path: Path) -> tuple[PoseRecord, PoseRecord, Path]:
    rng = np.random.default_rng(42)
    protein = rng.uniform(-5, 5, size=(30, 3))
    ligand = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

    r_complex = tmp_path / "r_complex.pdb"
    r_receptor = tmp_path / "r_receptor.pdb"
    _write_synthetic_complex(r_complex, protein_xyz=protein, ligand_xyz=ligand)
    _write_synthetic_complex(r_receptor, protein_xyz=protein, ligand_xyz=np.empty((0, 3)))

    # P pose: rotate the entire system by 30° around z, then put coords in PDB.
    theta = np.deg2rad(30)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    protein_p = protein @ rot.T
    ligand_p = ligand @ rot.T

    p_complex = tmp_path / "p_complex.pdb"
    p_receptor = tmp_path / "p_receptor.pdb"
    _write_synthetic_complex(p_complex, protein_xyz=protein_p, ligand_xyz=ligand_p)
    _write_synthetic_complex(p_receptor, protein_xyz=protein_p, ligand_xyz=np.empty((0, 3)))

    r = PoseRecord(
        complex_pdb=r_complex,
        receptor_pdb=r_receptor,
        state="R",
        predictor="af3",
        receptor_idx=0,
        strategy="multiseed",
        pose_idx=1,
        ligand_xyz=ligand.copy(),
    )
    p = PoseRecord(
        complex_pdb=p_complex,
        receptor_pdb=p_receptor,
        state="P",
        predictor="af3",
        receptor_idx=0,
        strategy="multiseed",
        pose_idx=1,
        ligand_xyz=ligand_p.copy(),
    )
    return r, p, tmp_path


def test_kabsch_recovers_rotation(synth_pose_pair):
    r, p, _ = synth_pose_pair
    rot, trans = _kabsch_transform(r.receptor_pdb, p.receptor_pdb)
    p_lig_in_r_frame = p.ligand_xyz @ rot.T + trans
    rmsd = _rmsd(r.ligand_xyz, p_lig_in_r_frame)
    assert rmsd < 1e-3, f"Kabsch should align identical-shape proteins exactly, got RMSD={rmsd}"


def test_pair_score_low_for_matching_geometry(synth_pose_pair, tmp_path):
    r, p, _ = synth_pose_pair
    # Minimal AAM map.json with no bond_changes so reactive deviation is NaN.
    # In that case pair_score replaces NaN with a large penalty (1e6) — we
    # disable the reactive term via w_react=0 to test the RMSD path cleanly.
    map_json = tmp_path / "map.json"
    map_json.write_text(json.dumps({"mapped_smiles": {"R": "C", "P": "C"}, "bond_changes": []}))
    ps = pair_score(r, p, map_json, w_rmsd=1.0, w_react=0.0, w_clash=0.0)
    assert ps.rmsd < 1e-3
    assert ps.total < 1e-3


def test_select_top_k_returns_sorted_smallest():
    items = [10.0, 1.0, 5.0, 2.0, 7.0]
    top3 = select_top_k(items, k=3, score_fn=float)
    assert top3 == [1.0, 2.0, 5.0]


def test_select_top_k_skips_nan():
    items = [1.0, float("nan"), 2.0, float("nan"), 3.0]
    top3 = select_top_k(items, k=3, score_fn=float)
    assert top3 == [1.0, 2.0, 3.0]


def test_parse_atom_pairs_arg_round_trip():
    spec = "SAM/CE-GPP/C7,GPP/C4-GPP/C2"
    pairs = parse_atom_pairs_arg(spec)
    assert pairs == [(("SAM", "CE"), ("GPP", "C7")), (("GPP", "C4"), ("GPP", "C2"))]


def test_parse_atom_pairs_arg_rejects_bad_format():
    with pytest.raises(ValueError):
        parse_atom_pairs_arg("missing-separator")


def test_load_atom_pairs_from_map_named_block(tmp_path):
    map_json = tmp_path / "map.json"
    map_json.write_text(
        json.dumps(
            {
                "bond_changes_named": [
                    {
                        "atoms": [
                            {"resname": "SAM", "name": "CE"},
                            {"resname": "GPP", "name": "C7"},
                        ],
                        "kind": "forming",
                    }
                ]
            }
        )
    )
    assert load_atom_pairs_from_map(map_json) == [(("SAM", "CE"), ("GPP", "C7"))]


def test_load_atom_pairs_from_map_missing(tmp_path):
    map_json = tmp_path / "map.json"
    map_json.write_text(json.dumps({"mapped_smiles": {"R": "C", "P": "C"}}))
    assert load_atom_pairs_from_map(map_json) is None


def test_atom_pair_deviation_multi_chain(tmp_path):
    """Two-chain ligand: SAM on chain Y, GPP on chain X. Distance lookup must
    span chains via (resname, atom_name) and yield NAC-like d_r ~3 Å, bond-like
    d_p ~1.5 Å, so the deviation should be near zero against the defaults."""
    # R: CE on chain Y at (3, 0, 0); C7 on chain X at (0, 0, 0) → CE-C7 = 3.0 Å (NAC)
    # P: CE moved to (1.52, 0, 0) → CE-C7 = 1.52 Å (bonded)
    r_pdb = tmp_path / "r.pdb"
    p_pdb = tmp_path / "p.pdb"
    r_pdb.write_text(
        "HETATM    1  C7  GPP X   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  CE  SAM Y   1       3.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    p_pdb.write_text(
        "HETATM    1  C7  GPP X   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  CE  SAM Y   1       1.520   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    res = compute_pair_reactive_deviation_by_atom_pairs(
        r_pdb,
        p_pdb,
        [(("SAM", "CE"), ("GPP", "C7"))],
        nac_target_a=2.9,
        bond_target_a=1.52,
    )
    assert res["n_pairs"] == 1
    assert res["r_per_pair"][0] == pytest.approx(3.0)
    assert res["p_per_pair"][0] == pytest.approx(1.52)
    assert res["deviation"] == pytest.approx(0.1, abs=0.01)


def test_write_pair_preserves_native_endpoints(synth_pose_pair):
    r, p, tmp = synth_pose_pair
    rot, trans = _kabsch_transform(r.receptor_pdb, p.receptor_pdb)
    out_dir = tmp / "pair_out"
    r_path, p_path = write_pair(r, p, rotation=rot, translation=trans, out_dir=out_dir)
    assert r_path.read_bytes() == r.complex_pdb.read_bytes()
    source_p = p.complex_pdb.read_text().splitlines()
    p_lines = p_path.read_text().splitlines()
    assert len(source_p) == len(p_lines)
    for original, emitted in zip(source_p, p_lines):
        if original.startswith(("ATOM  ", "HETATM")):
            assert original[:30] == emitted[:30]
            assert original[54:] == emitted[54:]
            xyz = np.array([float(original[i:i + 8]) for i in (30, 38, 46)])
            actual = [float(emitted[i:i + 8]) for i in (30, 38, 46)]
            np.testing.assert_allclose(actual, rot @ xyz + trans, atol=0.00051)
        else:
            assert original == emitted


def test_pair_search_native_export_with_real_enumeration_alignment_and_scoring(synth_pose_pair):
    from click.testing import CliRunner
    from enzyrxpair.cli import cli

    r, p, tmp = synth_pose_pair
    docked = tmp / "docked"
    for record, cofactor in ((r, "SAM"), (p, "SAH")):
        directory = docked / "af3" / "recv00" / record.state / "multiseed"
        directory.mkdir(parents=True)
        native = record.complex_pdb.read_text().replace(
            "END\n", f"HETATM  200  SD  {cofactor} Y   9       4.000   1.000   2.000  1.00  0.00           S\nEND\n")
        (directory / "complex_top1.pdb").write_text(native)
        (directory / "receptor.pdb").write_bytes(record.receptor_pdb.read_bytes())
    mapping = tmp / "map.json"
    mapping.write_text(json.dumps({"mapped_smiles": {"R": "CCC", "P": "CCC"}, "bond_changes": []}))
    out = tmp / "pairs"
    result = CliRunner().invoke(cli, ["pair-search", "--docked-dir", str(docked),
                                      "--map-json", str(mapping), "--out", str(out)])
    assert result.exit_code == 0, result.output
    pair_dir = out / "pairs_top01"
    assert (pair_dir / "R.pdb").read_bytes() == (
        docked / "af3/recv00/R/multiseed/complex_top1.pdb").read_bytes()
    product = (pair_dir / "P.pdb").read_text()
    cofactor = next(line for line in product.splitlines() if line.startswith("HETATM  200"))
    assert cofactor[17:20] == "SAH"
    rot, trans = _kabsch_transform(r.receptor_pdb, p.receptor_pdb)
    np.testing.assert_allclose([float(cofactor[i:i + 8]) for i in (30, 38, 46)],
                               rot @ [4., 1., 2.] + trans, atol=0.00051)
    assert json.loads((out / "summary.json").read_text())["n_pairs_scored"] == 1
