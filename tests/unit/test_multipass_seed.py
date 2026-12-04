"""Unit tests for variant L5 — multipass_seed module (PHASE 11).

Covers pure helpers (cofactor xyz extractor, pdbqt heavy atom parser,
bin histogram, MODEL-header rewriter, yaml resolver) and a smoke for the
``run_multipass_seed_dock`` driver with a mocked ``run_gnina_fn``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from enzyrxpair.docking.multipass_seed import (
    MultipassSpec,
    _bin_distances,
    _distance,
    _pdbqt_heavy_xyz,
    _rewrite_model_header,
    cofactor_reactive_xyz,
    resolve_multipass_yaml,
    run_multipass_seed_dock,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_cofactor_reactive_xyz_finds_SAM_CE(tmp_path: Path) -> None:
    """First HETATM matching resname+atom name is returned. Other resnames
    and atom names are skipped.
    """
    pdb = tmp_path / "r.pdb"
    pdb.write_text(
        "HETATM 2235  CB  SAM C   1      -1.179   2.622   5.221  1.00 98.61           C  \n"
        "HETATM 2238  CE  SAM C   1      -3.813  -0.479   4.819  1.00 98.62           C  \n"
        "HETATM 2239  CE  SAH C   2      99.000  99.000  99.000  1.00 98.00           C  \n"
        "END\n"
    )
    xyz = cofactor_reactive_xyz(pdb, "SAM", "CE")
    assert xyz is not None
    assert xyz == pytest.approx((-3.813, -0.479, 4.819))


def test_cofactor_reactive_xyz_returns_none_when_absent(tmp_path: Path) -> None:
    pdb = tmp_path / "r.pdb"
    pdb.write_text(
        "HETATM 2235  CB  XXX C   1      -1.179   2.622   5.221  1.00 98.61           C  \nEND\n"
    )
    assert cofactor_reactive_xyz(pdb, "SAM", "CE") is None


def test_pdbqt_heavy_xyz_skips_hydrogens() -> None:
    """Heavy-atom xyz extraction must skip element-H rows (PDBQT col 76:78)."""
    block = (
        "MODEL 1\n"
        "REMARK VINA RESULT: -7.0\n"
        "ATOM      1  C   UNL X   1       1.000   0.000   0.000  1.00  0.00     0.000 C  \n"
        "ATOM      2  H   UNL X   1       1.000   1.000   0.000  1.00  0.00     0.000 H  \n"
        "ATOM      3  O   UNL X   1       0.000   0.000   2.000  1.00  0.00     0.000 O  \n"
        "ENDMDL\n"
    )
    xs = _pdbqt_heavy_xyz(block)
    assert len(xs) == 2
    assert xs[0] == pytest.approx((1.0, 0.0, 0.0))
    assert xs[1] == pytest.approx((0.0, 0.0, 2.0))


def test_distance_basic() -> None:
    assert _distance((0.0, 0.0, 0.0), (3.0, 4.0, 0.0)) == pytest.approx(5.0)


def test_bin_distances_partitions_correctly() -> None:
    bins = (0.0, 2.0, 5.0, math.inf)
    out = _bin_distances([1.0, 1.5, 3.0, 4.9, 5.0, 100.0], bins)
    # bins -> [0-2), [2-5), [5-inf)
    assert out["counts"] == [2, 2, 2]
    assert out["bin_edges"][0] == 0.0


def test_rewrite_model_header_replaces_first_only() -> None:
    block = "MODEL 7\nATOM\nMODEL 99\nENDMDL\n"
    out = _rewrite_model_header(block, new_rank=1)
    # The first MODEL line is rewritten; the literal "MODEL 99" line in the
    # body is left alone (gnina never emits nested MODEL but defensive).
    assert out.startswith("MODEL 1\n")
    assert "MODEL 99" in out


def test_resolve_multipass_yaml_defaults() -> None:
    block = {"enabled": True}
    spec = resolve_multipass_yaml(block)
    assert spec.enabled is True
    assert spec.n_seeds == 30
    assert spec.nac_threshold_aa == pytest.approx(5.0)
    assert spec.return_top_k == 3
    assert spec.cofactor_resname == "SAM"
    assert spec.cofactor_atom_name == "CE"


def test_resolve_multipass_yaml_overrides() -> None:
    spec = resolve_multipass_yaml({
        "enabled": True,
        "n_seeds": 10,
        "nac_threshold_aa": 4.0,
        "return_top_k": 2,
        "cofactor_resname": "COA",
        "cofactor_atom_name": "S1P",
        "base_seed": 100,
    })
    assert spec.n_seeds == 10
    assert spec.nac_threshold_aa == pytest.approx(4.0)
    assert spec.cofactor_resname == "COA"
    assert spec.base_seed == 100


def test_resolve_multipass_yaml_empty_returns_disabled() -> None:
    assert resolve_multipass_yaml({}).enabled is False
    assert resolve_multipass_yaml(None).enabled is False


# ---------------------------------------------------------------------------
# Driver smoke — fake run_gnina_fn injecting deterministic poses
# ---------------------------------------------------------------------------


def _bezA_map_json() -> dict:
    """Minimal bezA-shaped map.json — substrate-side reactive C is map_num 9
    (the GPP C9 that gains the new methyl from SAM CE; intermolecular forming
    bond (9, 10) where atom 10 is the SAM-derived methyl).

    Note (Phase D, 2026-05-13): the Phase D acceptor-resolution prefers
    intermolecular forming bonds over intramolecular (the bezA mapping also
    has an intramolecular (4, 5) allylic methyl shift, which is now skipped
    because its endpoint atoms are already constrained by the substrate SDF).
    """
    return {
        "sides": ["R", "P"],
        "mapped_smiles": {
            "R": "[CH3:1][C:2]([CH3:3])=[CH:4][CH2:6][CH2:7]/[C:8]([CH3:5])=[CH:9]\\[CH2:11][O:12][P@:13](=[O:14])([OH:15])[O:16][P:17](=[O:18])([OH:19])[OH:20]",
            "P": "[CH3:1][C:2]([CH3:3])=[C:4]([CH3:5])[CH2:6][CH2:7]/[CH:8]=[C:9](/[CH3:10])[CH2:11][O:12][P@:13](=[O:14])([OH:15])[O:16][P:17](=[O:18])([OH:19])[OH:20]",
        },
    }


def _multipass_ligand(tmp_path):
    """Prepare a real mapped ligand; mock only the external docking engine."""
    pytest.importorskip("meeko")
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from enzyrxpair.docking.meeko_prep import mol_to_pdbqt_string

    mol = Chem.AddHs(Chem.MolFromSmiles(_bezA_map_json()["mapped_smiles"]["R"]))
    acceptor = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 9)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    block = mol_to_pdbqt_string(mol)
    ligand_path = tmp_path / "lig.pdbqt"
    ligand_path.write_text(block)
    origin = tuple(round(v, 3) for v in mol.GetConformer().GetAtomPosition(acceptor))
    return ligand_path, mol, block, origin


def _translated_pose(block, affinity, origin, target):
    """Rigidly translate a real PDBQT, preserving atom identities and stereo."""
    delta = [b - a for a, b in zip(origin, target)]
    lines = ["MODEL 1", f"REMARK VINA RESULT: {affinity:.3f} 0.000 0.000"]
    for line in block.splitlines():
        if line.startswith(("ATOM", "HETATM")):
            xyz = [float(line[a:b]) + d for a, b, d in
                   zip((30, 38, 46), (38, 46, 54), delta)]
            line = line[:30] + "".join(f"{v:8.3f}" for v in xyz) + line[54:]
        lines.append(line)
    return "\n".join([*lines, "ENDMDL", ""])


def test_run_multipass_seed_dock_smoke(tmp_path: Path) -> None:
    """End-to-end smoke with a fake gnina that emits one pose per seed.

    seed=1 -> NAC 1.5 Å, affinity -8.0  (good — kept top1)
    seed=2 -> NAC 7.0 Å, affinity -9.5  (REJECTED, exceeds threshold 5.0)
    seed=3 -> NAC 3.5 Å, affinity -7.0  (kept, mid-pack)
    seed=4 -> NAC 2.0 Å, affinity -6.0  (kept)
    """
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(_bezA_map_json()))
    ligand_path, ligand_mol, ligand_block, origin = _multipass_ligand(tmp_path)

    receptor_pdb = tmp_path / "receptor.pdb"
    receptor_pdb.write_text(
        "HETATM 1000  CE  SAM C   1       0.000   0.000   0.000  1.00 50.0           C  \nEND\n"
    )

    # Per-seed pose definitions (acceptor xyz placed at distance d from origin
    # cofactor; we set acceptor at (d, 0, 0) so NAC == d exactly).
    seed_to_pose = {
        1: (-8.0, (1.5, 0.0, 0.0)),
        2: (-9.5, (7.0, 0.0, 0.0)),
        3: (-7.0, (3.5, 0.0, 0.0)),
        4: (-6.0, (2.0, 0.0, 0.0)),
    }

    def fake_gnina(receptor, ligand, out, *, center, size, num_modes,
                   exhaustiveness, cpu, seed, **kwargs):
        affinity, acceptor_xyz = seed_to_pose[seed]
        Path(out).write_text(_translated_pose(ligand_block, affinity, origin, acceptor_xyz))
        return Path(out)

    spec = MultipassSpec(
        enabled=True,
        n_seeds=4,
        nac_threshold_aa=5.0,
        return_top_k=3,
        cofactor_resname="SAM",
        cofactor_atom_name="CE",
        base_seed=1,
    )
    out_pdbqt = tmp_path / "seed_dock.pdbqt"
    summary = run_multipass_seed_dock(
        receptor_pdbqt=tmp_path / "fake.pdbqt",  # unused (mocked)
        receptor_pdb=receptor_pdb,
        ligand_pdbqt=ligand_path,
        ligand_mol=ligand_mol,
        out_pdbqt=out_pdbqt,
        spec=spec,
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(20.0, 20.0, 20.0),
        map_json_path=map_path,
        num_modes=1,
        exhaustiveness=1,
        cpu=1,
        run_gnina_fn=fake_gnina,
    )

    # 4 poses generated, 3 passed (seed=2 NAC=7.0 rejected).
    assert summary["n_total_poses"] == 4
    assert summary["n_passed"] == 3
    assert summary["pass_rate"] == pytest.approx(0.75)
    assert summary["nac_min"] == pytest.approx(1.5)
    assert summary["nac_max"] == pytest.approx(7.0)

    # Top-K reranked by combined = affinity + 1.0*(nac - 3.0).
    # seed=1: -8.0 + (1.5-3.0) = -9.5
    # seed=3: -7.0 + (3.5-3.0) = -6.5
    # seed=4: -6.0 + (2.0-3.0) = -7.0
    # → rank 1 = seed=1 (-9.5), rank 2 = seed=4 (-7.0), rank 3 = seed=3 (-6.5)
    top = summary["top_k"]
    assert len(top) == 3
    assert top[0]["seed"] == 1
    assert top[0]["nac_distance_aa"] == pytest.approx(1.5)
    assert top[1]["seed"] == 4
    assert top[2]["seed"] == 3

    # PDBQT contains 3 contiguous MODEL blocks (rank 1..3).
    out_text = out_pdbqt.read_text()
    assert out_text.count("MODEL 1") >= 1
    assert "MODEL 2" in out_text
    assert "MODEL 3" in out_text


def test_run_multipass_seed_dock_all_rejected_raises(tmp_path: Path) -> None:
    """If no pose passes the NAC threshold, raise RuntimeError with diagnostic."""
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(_bezA_map_json()))
    ligand_path, ligand_mol, ligand_block, origin = _multipass_ligand(tmp_path)

    receptor_pdb = tmp_path / "receptor.pdb"
    receptor_pdb.write_text(
        "HETATM 1000  CE  SAM C   1       0.000   0.000   0.000  1.00 50.0           C  \nEND\n"
    )

    def fake_gnina(receptor, ligand, out, *, seed, **kwargs):
        # Every pose is far away (NAC 20 Å > threshold 5.0).
        Path(out).write_text(_translated_pose(ligand_block, -5.0, origin, (20.0, 0.0, 0.0)))
        return Path(out)

    spec = MultipassSpec(
        enabled=True,
        n_seeds=2,
        nac_threshold_aa=5.0,
        return_top_k=1,
    )
    with pytest.raises(RuntimeError, match="0 of .* poses passed NAC threshold"):
        run_multipass_seed_dock(
            receptor_pdbqt=tmp_path / "fake.pdbqt",
            receptor_pdb=receptor_pdb,
            ligand_pdbqt=ligand_path,
            ligand_mol=ligand_mol,
            out_pdbqt=tmp_path / "out.pdbqt",
            spec=spec,
            pocket_center=(0.0, 0.0, 0.0),
            pocket_size=(20.0, 20.0, 20.0),
            map_json_path=map_path,
            num_modes=1,
            exhaustiveness=1,
            cpu=1,
            run_gnina_fn=fake_gnina,
        )
