"""Several gnina runs with a filter on the reacting atoms (docking/multipass_seed.py); gnina is mocked."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from pairzyme.docking.reactive_distance import receptor_atom
from pairzyme.docking.multipass_seed import (
    MultipassSpec,
    _bin_distances,
    _distance,
    _pdbqt_heavy_xyz,
    _rewrite_model_header,
    resolve_multipass_yaml,
    run_multipass_seed_dock,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


RECEPTOR = (
    "HETATM 2235  CB  SAM C   1      -1.179   2.622   5.221  1.00 98.61           C  \n"
    "HETATM 2238  CE  SAM C   1      -3.813  -0.479   4.819  1.00 98.62           C  \n"
    "HETATM 2239  CE  SAH C   2      99.000  99.000  99.000  1.00 98.00           C  \n"
    "HETATM 2240  CE  SAM D   1A     20.000   0.000   0.000  1.00 98.00           C  \n"
    "ATOM   2241  OD2 ASP A 124       1.500   2.500   3.500  1.00  0.00           O  \n"
    "END\n")


ATOM = {"cofactor_resname": "SAM", "cofactor_atom_name": "CE"}


def test_receptor_atom_is_one_atom(tmp_path: Path) -> None:
    """Two subunits have the same cofactor: the atom is not taken from the first one without a word."""
    pdb = tmp_path / "r.pdb"
    pdb.write_text(RECEPTOR)
    with pytest.raises(ValueError, match=r"several residues \(C:1, D:1A\); name one"):
        receptor_atom(pdb, "SAM", "CE")
    assert receptor_atom(pdb, "SAM", "CE", "C:1")[1] == pytest.approx((-3.813, -0.479, 4.819))
    assert receptor_atom(pdb, "SAM", "CE", "D:1A")[1] == pytest.approx((20.0, 0.0, 0.0))
    assert receptor_atom(pdb, "ASP", "OD2", 124)[1] == pytest.approx((1.5, 2.5, 3.5))
    for args in (("SAH", "C99"), ("SAM", "CE", "E:1")):
        with pytest.raises(ValueError, match="is not in r.pdb"):
            receptor_atom(pdb, *args)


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
    spec = resolve_multipass_yaml({"cofactor_resname": "SAM", "cofactor_atom_name": "CE"})
    assert spec.enabled is True
    assert spec.n_seeds == 30
    assert spec.nac_threshold_aa == pytest.approx(5.0)
    assert spec.return_top_k == 3
    assert spec.cofactor_residue is None


def test_resolve_multipass_yaml_needs_the_reacting_atom() -> None:
    """No cofactor is assumed, and a misspelled key is not ignored."""
    with pytest.raises(ValueError, match="cofactor_resname"):
        resolve_multipass_yaml({"n_seeds": 3})
    with pytest.raises(ValueError, match="unknown coupled.multipass keys: \\['n_seed'\\]"):
        resolve_multipass_yaml({**ATOM, "n_seed": 3})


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


# ---------------------------------------------------------------------------
# Driver smoke — fake run_gnina_fn injecting deterministic poses
# ---------------------------------------------------------------------------


def _methyl_transfer_map_json() -> dict:
    """Methylation of geranyl diphosphate at C6: atom 9 of the substrate takes the methyl group of SAM.

    The map also has a bond that forms inside the substrate (4-5), which is not the one to the cofactor.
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
    from pairzyme.docking.meeko_prep import mol_to_pdbqt_string

    mol = Chem.AddHs(Chem.MolFromSmiles(_methyl_transfer_map_json()["mapped_smiles"]["R"]))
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

    seed=1 -> NAC 1.5 Å, affinity -8.4  (good — kept top1)
    seed=2 -> NAC 7.0 Å, affinity -9.5  (REJECTED, exceeds threshold 5.0)
    seed=3 -> NAC 3.5 Å, affinity -7.0  (kept, mid-pack)
    seed=4 -> NAC 2.0 Å, affinity -6.0  (kept)
    """
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(_methyl_transfer_map_json()))
    ligand_path, ligand_mol, ligand_block, origin = _multipass_ligand(tmp_path)

    receptor_pdb = tmp_path / "receptor.pdb"
    receptor_pdb.write_text(
        "HETATM 1000  CE  SAM C   1       0.000   0.000   0.000  1.00 50.0           C  \nEND\n"
    )

    # Per-seed pose definitions (acceptor xyz placed at distance d from origin
    # cofactor; we set acceptor at (d, 0, 0) so NAC == d exactly).
    seed_to_pose = {
        1: (-8.4, (1.5, 0.0, 0.0)),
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

    # Top-K reranked by combined = affinity + 1.0*|nac - 3.0|.
    # seed=1: -8.4 + 1.5 = -6.9, seed=3: -7.0 + 0.5 = -6.5, seed=4: -6.0 + 1.0 = -5.0
    top = summary["top_k"]
    assert [(r["seed"], round(r["combined_score"], 3)) for r in top] == [(1, -6.9), (3, -6.5), (4, -5.0)]
    assert top[0]["nac_distance_aa"] == pytest.approx(1.5)

    # PDBQT contains 3 contiguous MODEL blocks (rank 1..3).
    out_text = out_pdbqt.read_text()
    assert out_text.count("MODEL 1") >= 1
    assert "MODEL 2" in out_text
    assert "MODEL 3" in out_text
    # The angle is off by default: not measured, not filtered.
    assert summary["nac_angle_min"] is None
    assert summary["angle_histogram_counts"] is None
    assert all(r["nac_angle_deg"] is None for r in top)


def test_run_multipass_seed_dock_all_rejected_raises(tmp_path: Path) -> None:
    """If no pose passes the NAC threshold, raise RuntimeError with diagnostic."""
    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(_methyl_transfer_map_json()))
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
        **ATOM,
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


# ---------------------------------------------------------------------------
# In-line angle (leaving atom – cofactor reactive atom ··· acceptor)
# ---------------------------------------------------------------------------


def test_resolve_multipass_yaml_angle_keys() -> None:
    spec = resolve_multipass_yaml(ATOM)
    assert spec.cofactor_leaving_atom_name is None
    assert spec.nac_angle_min_deg is None
    spec = resolve_multipass_yaml(
        {**ATOM, "cofactor_leaving_atom_name": "SD", "nac_angle_min_deg": 150}
    )
    assert spec.cofactor_leaving_atom_name == "SD"
    assert spec.nac_angle_min_deg == pytest.approx(150.0)


def test_multipass_angle_threshold_requires_leaving_atom() -> None:
    with pytest.raises(ValueError, match="cofactor_leaving_atom_name"):
        MultipassSpec(**ATOM, nac_angle_min_deg=150.0)


def _sam_receptor(tmp_path: Path) -> Path:
    """SAM CE at the origin, SD on -x: acceptor on +x is in-line (180°)."""
    receptor_pdb = tmp_path / "receptor.pdb"
    receptor_pdb.write_text(
        "HETATM 1000  SD  SAM C   1      -1.800   0.000   0.000  1.00 50.0           S  \n"
        "HETATM 1001  CE  SAM C   1       0.000   0.000   0.000  1.00 50.0           C  \n"
        "END\n"
    )
    return receptor_pdb


_ACCEPTOR_ROW = 8   # heavy-atom index of map 9 in the SMILES of R
_N_HEAVY = 19


def _heavy_pose(affinity: float, acceptor_xyz) -> str:
    """PDBQT MODEL with the acceptor row at ``acceptor_xyz``, others far away."""
    lines = ["MODEL 1", f"REMARK VINA RESULT: {affinity:.3f} 0.000 0.000"]
    for i in range(_N_HEAVY):
        x, y, z = acceptor_xyz if i == _ACCEPTOR_ROW else (30.0 + i, 30.0, 30.0)
        lines.append(f"HETATM{i + 1:5d}  C   UNL X   1    {x:8.3f}{y:8.3f}{z:8.3f}"
                     f"  1.00  0.00     0.000 C ")
    return "\n".join([*lines, "ENDMDL", ""])


def _run_angle_case(tmp_path, monkeypatch, seed_to_pose, **spec_kwargs):
    """Driver run with the external engine and the Meeko identity layer mocked.

    Atom identity is covered by the Meeko-backed tests; here the pose rows
    are the heavy atoms in file order so the angle logic runs without Meeko.
    """
    from pairzyme.aam import mapping
    from pairzyme.docking import coupled

    monkeypatch.setattr(coupled, "_pdbqt_smiles_map", lambda block: (None, {}))
    monkeypatch.setattr(coupled, "_pdbqt_coordinates_by_source",
                        lambda source, ref, block: _pdbqt_heavy_xyz(block))
    monkeypatch.setattr(mapping, "bridge_smiles_to_sdf",
                        lambda mol, source: {i: i for i in range(mol.GetNumAtoms())})

    map_path = tmp_path / "map.json"
    map_path.write_text(json.dumps(_methyl_transfer_map_json()))
    ligand_path = tmp_path / "lig.pdbqt"
    ligand_path.write_text(_heavy_pose(0.0, (0.0, 0.0, 0.0)))

    def fake_gnina(receptor, ligand, out, *, seed, **kwargs):
        affinity, acceptor_xyz = seed_to_pose[seed]
        Path(out).write_text(_heavy_pose(affinity, acceptor_xyz))
        return Path(out)

    spec = MultipassSpec(
        **ATOM, n_seeds=len(seed_to_pose), nac_threshold_aa=5.0,
        return_top_k=3, cofactor_leaving_atom_name="SD", **spec_kwargs,
    )
    return run_multipass_seed_dock(
        receptor_pdbqt=tmp_path / "fake.pdbqt",
        receptor_pdb=_sam_receptor(tmp_path),
        ligand_pdbqt=ligand_path,
        ligand_mol=object(),   # skips the SMILES-only ambiguity check
        out_pdbqt=tmp_path / "seed_dock.pdbqt",
        spec=spec,
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(20.0, 20.0, 20.0),
        map_json_path=map_path,
        num_modes=1,
        exhaustiveness=1,
        cpu=1,
        run_gnina_fn=fake_gnina,
    )


def test_run_multipass_records_angle_without_filter(tmp_path: Path, monkeypatch) -> None:
    """Leaving atom set, no threshold: angles are recorded, nothing is dropped."""
    summary = _run_angle_case(tmp_path, monkeypatch, {
        1: (-9.0, (0.0, 3.0, 0.0)),   # 3.0 Å, side-on (90°)
        2: (-6.0, (3.5, 0.0, 0.0)),   # 3.5 Å, in-line (180°)
    })
    assert summary["n_passed"] == 2
    top = summary["top_k"]
    assert [r["seed"] for r in top] == [1, 2]      # combined-score order kept
    assert top[0]["nac_angle_deg"] == pytest.approx(90.0, abs=0.1)
    assert top[1]["nac_angle_deg"] == pytest.approx(180.0, abs=0.1)
    assert summary["nac_angle_min"] == pytest.approx(90.0, abs=0.1)
    assert summary["nac_angle_max"] == pytest.approx(180.0, abs=0.1)
    assert sum(summary["angle_histogram_counts"]) == 2
    assert summary["spec"]["cofactor_leaving_atom_name"] == "SD"
    assert summary["spec"]["nac_angle_min_deg"] is None


def test_run_multipass_angle_filter_drops_side_on_pose(tmp_path: Path, monkeypatch) -> None:
    """The better-scoring 90° pose is removed by nac_angle_min_deg=150."""
    summary = _run_angle_case(tmp_path, monkeypatch, {
        1: (-9.0, (0.0, 3.0, 0.0)),   # 90°  -> rejected
        2: (-6.0, (3.5, 0.0, 0.0)),   # 180° -> kept
        3: (-8.0, (2.5, 2.5, 0.0)),   # 135° -> rejected
    }, nac_angle_min_deg=150.0)
    assert summary["n_passed_distance"] == 3
    assert summary["n_passed"] == 1
    assert [r["seed"] for r in summary["top_k"]] == [2]
    out_text = (tmp_path / "seed_dock.pdbqt").read_text()
    assert out_text.count("MODEL") == 1


def test_run_multipass_angle_filter_all_rejected_raises(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(RuntimeError, match=r"passed NAC angle >= 150\.0°.*best angle found: 135\.0°"):
        _run_angle_case(tmp_path, monkeypatch, {
            1: (-9.0, (0.0, 3.0, 0.0)),
            2: (-8.0, (2.5, 2.5, 0.0)),
        }, nac_angle_min_deg=150.0)


def test_multipass_substrate_side_angle(tmp_path: Path, monkeypatch) -> None:
    """acceptor_leaving_index: angle CE···C–Cl with the vertex on the substrate (SN2 at the substrate)."""
    from rdkit import Chem

    from pairzyme.docking import coupled

    with pytest.raises(ValueError, match="requires acceptor_smarts"):
        MultipassSpec(**ATOM, acceptor_leaving_index=1)
    assert resolve_multipass_yaml({**ATOM, "acceptor_smarts": "[CX4]Cl",
                                   "acceptor_leaving_index": 1}).acceptor_leaving_index == 1
    lig = Chem.MolFromSmiles("ClCCCl")  # rows 0 Cl, 1 C, 2 C, 3 Cl

    def pose(affinity, rows):
        lines = ["MODEL 1", f"REMARK VINA RESULT: {affinity:.3f} 0.000 0.000"]
        for i, (x, y, z) in enumerate(rows):
            lines.append(f"HETATM{i + 1:5d}  C   UNL X   1    {x:8.3f}{y:8.3f}{z:8.3f}"
                         f"  1.00  0.00     0.000 C ")
        return "\n".join([*lines, "ENDMDL", ""])

    far = (30.0, 30.0, 30.0)
    poses = {1: pose(-9.0, [(3.0, 1.8, 0.0), (3.0, 0.0, 0.0), far, (31.0, 30.0, 30.0)]),  # 90°
             2: pose(-6.0, [(4.8, 0.0, 0.0), (3.0, 0.0, 0.0), far, (31.0, 30.0, 30.0)])}  # 180°
    monkeypatch.setattr(coupled, "_pdbqt_smiles_map", lambda block: (None, {}))
    monkeypatch.setattr(coupled, "_pdbqt_coordinates_by_source",
                        lambda source, ref, block: _pdbqt_heavy_xyz(block))
    ligand_path = tmp_path / "lig.pdbqt"
    ligand_path.write_text(poses[1])

    def fake_gnina(receptor, ligand, out, *, seed, **kwargs):
        Path(out).write_text(poses[seed])
        return Path(out)

    spec = MultipassSpec(**ATOM, n_seeds=2, nac_threshold_aa=5.0, return_top_k=3,
                         acceptor_smarts="[CX4]Cl", acceptor_leaving_index=1,
                         nac_angle_min_deg=150.0)
    summary = run_multipass_seed_dock(
        receptor_pdbqt=tmp_path / "fake.pdbqt", receptor_pdb=_sam_receptor(tmp_path),
        ligand_pdbqt=ligand_path, ligand_mol=lig, out_pdbqt=tmp_path / "seed_dock.pdbqt",
        spec=spec, pocket_center=(0.0, 0.0, 0.0), pocket_size=(20.0, 20.0, 20.0),
        map_json_path=tmp_path / "unused.json", num_modes=1, exhaustiveness=1, cpu=1,
        run_gnina_fn=fake_gnina,
    )
    assert summary["n_passed_distance"] == 2 and summary["n_passed"] == 1
    (top,) = summary["top_k"]
    assert top["seed"] == 2 and top["nac_angle_deg"] == pytest.approx(180.0, abs=0.1)
    assert summary["spec"]["acceptor_leaving_index"] == 1

    strict = MultipassSpec(**ATOM, n_seeds=2, nac_threshold_aa=5.0, return_top_k=3,
                           acceptor_smarts="[CX4]Cl", acceptor_leaving_index=1,
                           nac_angle_min_deg=181.0)
    with pytest.raises(RuntimeError, match=r"acceptor-ligand\[1\]"):
        run_multipass_seed_dock(
            receptor_pdbqt=tmp_path / "fake.pdbqt", receptor_pdb=_sam_receptor(tmp_path),
            ligand_pdbqt=ligand_path, ligand_mol=lig, out_pdbqt=tmp_path / "seed_dock2.pdbqt",
            spec=strict, pocket_center=(0.0, 0.0, 0.0), pocket_size=(20.0, 20.0, 20.0),
            map_json_path=tmp_path / "unused.json", num_modes=1, exhaustiveness=1, cpu=1,
            run_gnina_fn=fake_gnina,
        )


def test_distance_and_angle_belong_to_one_atom(tmp_path: Path, monkeypatch) -> None:
    """N is closer but side-on; O meets both conditions, so the pose is kept with the values of O."""
    from rdkit import Chem

    from pairzyme.docking import coupled

    monkeypatch.setattr(coupled, "_pdbqt_smiles_map", lambda block: (None, {}))
    monkeypatch.setattr(coupled, "_pdbqt_coordinates_by_source", lambda source, ref, block: _pdbqt_heavy_xyz(block))
    rows = [(0.0, 2.0, 0.0), (1.5, 1.5, 0.0), (3.0, 0.0, 0.0)]          # N, C, O around CE at the origin
    block = "\n".join(["MODEL 1", "REMARK VINA RESULT: -5.000 0.000 0.000", *(
        f"HETATM{i + 1:5d}  C   UNL X   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00     0.000 C "
        for i, (x, y, z) in enumerate(rows)), "ENDMDL", ""])
    ligand = tmp_path / "lig.pdbqt"
    ligand.write_text(block)
    summary = run_multipass_seed_dock(
        tmp_path / "r.pdbqt", _sam_receptor(tmp_path), ligand, tmp_path / "out.pdbqt",
        spec=MultipassSpec(**ATOM, n_seeds=1, nac_threshold_aa=4.0, acceptor_smarts="[N,O]",
                           cofactor_leaving_atom_name="SD", nac_angle_min_deg=150.0),
        pocket_center=(0, 0, 0), pocket_size=(20, 20, 20), map_json_path=tmp_path / "m.json", num_modes=1,
        exhaustiveness=1, cpu=1, ligand_mol=Chem.MolFromSmiles("NCO"),
        run_gnina_fn=lambda rec, lig, out, **kw: Path(out).write_text(block))
    (top,) = summary["top_k"]
    assert top["nac_distance_aa"] == pytest.approx(3.0) and top["nac_angle_deg"] == pytest.approx(180.0)


def test_reacting_atom_of_either_state() -> None:
    """Also with the cofactor in the SMILES, and for docking the product, where the broken bond is the one to form."""
    from pairzyme.docking.multipass_seed import reacting_map_numbers

    alone = {"R": "[OH:3][CH2:4][CH3:5]", "P": "[CH3:1][O:3][CH2:4][CH3:5]"}
    assert reacting_map_numbers(alone, "R", {3, 4, 5}) == [3]
    both = {"R": "[OH:3][CH2:4][CH3:5].[CH3:1][Cl:2]", "P": "[CH3:1][O:3][CH2:4][CH3:5].[ClH:2]"}
    assert reacting_map_numbers(both, "R", {3, 4, 5}) == [3]
    assert reacting_map_numbers(both, "R", {1, 2}) == [1]
    assert reacting_map_numbers(both, "P", {1, 3, 4, 5}) == [1]
    ring = {"R": "[CH2:1]=[CH:2][CH2:3][CH2:4][OH:5]", "P": "[CH3:1][CH:2]1[CH2:3][CH2:4][O:5]1"}
    assert reacting_map_numbers(ring, "R", {1, 2, 3, 4, 5}) == [2]


# ---------------------------------------------------------------------------
# Score and pass rate
# ---------------------------------------------------------------------------


def _run_poses(tmp_path, poses, **settings):
    """One gnina run that returns ``poses``: (affinity, distance of the acceptor from CE, whether it is another molecule)."""
    (tmp_path / "map.json").write_text(json.dumps(_methyl_transfer_map_json()))
    ligand, mol, block, origin = _multipass_ligand(tmp_path)

    def fake_gnina(receptor, _, out, **kwargs):
        models = []
        for k, (affinity, distance, strange) in enumerate(poses, start=1):
            model = _translated_pose(block, affinity, origin, (distance, 0.0, 0.0)).replace("MODEL 1", f"MODEL {k}", 1)
            if strange:         # the first atom is missing
                rows = model.splitlines(keepends=True)
                rows.remove(next(ln for ln in rows if ln.startswith(("ATOM", "HETATM"))))
                model = "".join(rows)
            models.append(model)
        Path(out).write_text("".join(models))
    return run_multipass_seed_dock(
        tmp_path / "fake.pdbqt", _sam_receptor(tmp_path), ligand, tmp_path / "out.pdbqt", ligand_mol=mol,
        spec=MultipassSpec(**ATOM, n_seeds=1, return_top_k=9, **settings), pocket_center=(0, 0, 0),
        pocket_size=(20, 20, 20), map_json_path=tmp_path / "map.json", num_modes=9, exhaustiveness=1, cpu=1,
        run_gnina_fn=fake_gnina)


@pytest.mark.parametrize("target, order", [(3.1, [2, 1, 3]), (2.0, [1, 2, 3]), (4.5, [3, 2, 1])])
def test_the_target_distance_changes_the_ranking(tmp_path, target, order):
    """Poses of equal affinity at 2.0, 3.0 and 4.5 A: the closest to the target is first."""
    distances = {1: 2.0, 2: 3.0, 3: 4.5}
    summary = _run_poses(tmp_path, [(-5.0, d, False) for d in distances.values()], nac_target_aa=target)
    assert [r["mode"] for r in summary["top_k"]] == order
    assert [r["combined_score"] for r in summary["top_k"]] == pytest.approx(
        [-5.0 + abs(distances[k] - target) for k in order], abs=2e-3)


def test_pass_rate_counts_every_pose_that_gnina_returned(tmp_path):
    """One of four poses is close enough, one is too far, and two are not the ligand."""
    summary = _run_poses(tmp_path, [(-6.0, 3.2, False), (-5.0, 8.0, False), (-7.0, 3.1, True), (-7.0, 3.3, True)])
    assert (summary["n_total_poses"], summary["n_skipped_oob"], summary["n_passed"]) == (4, 2, 1)
    assert summary["pass_rate"] == pytest.approx(0.25)
