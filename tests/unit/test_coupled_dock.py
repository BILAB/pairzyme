"""Unit tests for docking.coupled — pure helpers + run_coupled with mocked gnina.

The MVP (plan/coupled_dock_v3.md §1) is gated by these tests; the
end-to-end smoke against the 4 bezA/CqsB systems is in
``tests/integration/`` and runs the real gnina binary.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enzyrxpair.docking.coupled import (
    aam_map_to_atom_pairs,
    constrained_embed,
    count_clashes,
    mcs_rmsd_intrinsic,
    mcs_rmsd_pocket_frame,
    merge_static_byproducts,
    score_total,
    status_from_rmsd_and_clash,
)


# ----- Geometry primitives -------------------------------------------------


def test_mcs_rmsd_pocket_frame_identity() -> None:
    """Identical xyz lists -> RMSD == 0."""
    xs = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
    assert mcs_rmsd_pocket_frame(xs, xs) == pytest.approx(0.0)


def test_mcs_rmsd_pocket_frame_shift() -> None:
    """A uniform 1.0 Å translation gives RMSD == 1.0 (unaligned)."""
    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    b = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    assert mcs_rmsd_pocket_frame(a, b) == pytest.approx(1.0)


def test_mcs_rmsd_intrinsic_shift_kabsch_aligned() -> None:
    """A pure translation between two 3+ point sets gives Kabsch RMSD ~ 0."""
    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    b = [(10.0, 5.0, 0.0), (11.0, 5.0, 0.0), (10.0, 6.0, 0.0)]
    assert mcs_rmsd_intrinsic(a, b) == pytest.approx(0.0, abs=1e-7)


def test_mcs_rmsd_intrinsic_small_n_falls_back() -> None:
    """For n < 3 we fall back to pocket-frame (Kabsch ill-defined)."""
    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    b = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    # Pocket-frame is 1.0 Å; intrinsic should match (fallback).
    assert mcs_rmsd_intrinsic(a, b) == pytest.approx(1.0)


def test_count_clashes_zero_when_far_apart(tmp_path: Path) -> None:
    """A ligand atom 10 Å from the receptor cannot clash."""
    pdb = tmp_path / "far.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  LIG X 200      10.000  10.000  10.000  1.00  0.00           C\n"
        "END\n"
    )
    assert count_clashes(pdb) == 0


def test_count_clashes_detects_ligand_receptor_pair(tmp_path: Path) -> None:
    """A ligand C 1 Å from a receptor C (cutoff 0.6 × 3.4 = 2.04 Å) clashes."""
    pdb = tmp_path / "close.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  LIG X 200       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    assert count_clashes(pdb) == 1


def test_count_clashes_ignores_intra_receptor_peptide_bond(tmp_path: Path) -> None:
    """Two receptor atoms across a peptide bond (~1.3 Å) must NOT clash.

    Regression for the bezA smoke run where receptor-internal pairs were
    flagged 300+ times because the C-N peptide bond is below
    sum_vdw * 0.6. The fix scopes count_clashes to the ligand chain only.
    """
    pdb = tmp_path / "peptide.pdb"
    pdb.write_text(
        "ATOM      1  C   ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  N   GLY A   2       1.320   0.000   0.000  1.00  0.00           N\n"
        "END\n"
    )
    assert count_clashes(pdb) == 0


def test_count_clashes_ligand_chain_id_kwarg(tmp_path: Path) -> None:
    """A non-default ligand_chain_id picks a different chain as the ligand."""
    pdb = tmp_path / "alt_chain.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  LIG L 200       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    # Default 'X' -> 0 clashes (both atoms treated as receptor since neither
    # is on chain X). Switching to ligand_chain_id='L' -> 1 clash.
    assert count_clashes(pdb) == 0
    assert count_clashes(pdb, ligand_chain_id="L") == 1


def test_status_from_rmsd_and_clash() -> None:
    """Status enum: clash > 0 -> clash_warn; rmsd > threshold -> diverge; else consensus."""
    assert status_from_rmsd_and_clash(0.5, 0) == "consensus"
    assert status_from_rmsd_and_clash(3.0, 0) == "diverge"
    assert status_from_rmsd_and_clash(0.5, 5) == "clash_warn"
    assert status_from_rmsd_and_clash(3.0, 5) == "clash_warn"  # clash precedence


def test_score_total_is_sum_of_affinity() -> None:
    """v3 score = Σ affinity (no λ · mcs_rmsd term, plan §1.8)."""
    assert score_total({"R": -7.5, "P": -6.2}) == pytest.approx(-13.7)


# ----- AAM <-> SDF bridges -------------------------------------------------


def _aam_smiles_mol(smi: str):
    """Build a 3D AAM-tagged Mol from a mapped SMILES."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


def _sdf_mol(tmp_path: Path, smi: str, name: str):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=11)
    out = tmp_path / f"{name}.sdf"
    w = Chem.SDWriter(str(out))
    w.write(mol)
    w.close()
    return Chem.SDMolSupplier(str(out), removeHs=False)[0]


def test_aam_map_to_atom_pairs_two_state(tmp_path: Path) -> None:
    """Mapped SMILES + matching SDFs produce SDF-row pairs for each shared map_num."""
    # R = CH3-CH2-OH with map nums on C atoms; P = CH3-CHO with same map nums.
    smi_r = _aam_smiles_mol("[CH3:1][CH2:2]O")
    smi_p = _aam_smiles_mol("[CH3:1][CH:2]=O")
    sdf_r = _sdf_mol(tmp_path, "CCO", "R")
    sdf_p = _sdf_mol(tmp_path, "CC=O", "P")
    pairs = aam_map_to_atom_pairs(smi_r, smi_p, sdf_r, sdf_p)
    # Two map nums shared (1 and 2), so two pairs expected.
    assert len(pairs) == 2
    for sdf_a_row, sdf_b_row in pairs:
        assert isinstance(sdf_a_row, int) and isinstance(sdf_b_row, int)


def test_aam_map_to_atom_pairs_no_common_raises(tmp_path: Path) -> None:
    """Disjoint map numbers raise ValueError (RXNMapper output bug)."""
    smi_a = _aam_smiles_mol("[CH3:1][CH3:2]")
    smi_b = _aam_smiles_mol("[CH3:3][CH3:4]")
    sdf_a = _sdf_mol(tmp_path, "CC", "AA")
    sdf_b = _sdf_mol(tmp_path, "CC", "BB")
    with pytest.raises(ValueError, match="no AAM map numbers are common"):
        aam_map_to_atom_pairs(smi_a, smi_b, sdf_a, sdf_b)


# ----- ConstrainedEmbed --------------------------------------------------


def test_constrained_embed_requires_single_fragment() -> None:
    """Multi-fragment state_mol raises (static-merge policy gate)."""
    from rdkit import Chem

    state_mol = Chem.MolFromSmiles("CCC.O")
    state_mol = Chem.AddHs(state_mol)
    core = Chem.MolFromSmiles("CC")
    with pytest.raises(ValueError, match="multi-fragment"):
        constrained_embed(state_mol, core)


def test_constrained_embed_requires_explicit_h() -> None:
    """state_mol without explicit Hs raises (meeko / openbabel downstream gate)."""
    from rdkit import Chem

    state_mol = Chem.MolFromSmiles("CCO")  # no AddHs
    core = Chem.MolFromSmiles("CC")
    with pytest.raises(ValueError, match="explicit Hs"):
        constrained_embed(state_mol, core)


# ----- merge_static_byproducts ------------------------------------------


def test_merge_static_byproducts_appends_hetatm(tmp_path: Path) -> None:
    """Byproduct SDF atoms appear as HETATM with chain Y in the output PDB."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    receptor = tmp_path / "rec.pdb"
    receptor.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "TER\n"
    )

    # Tiny H2O byproduct SDF.
    h2o = Chem.MolFromSmiles("O")
    h2o = Chem.AddHs(h2o)
    AllChem.EmbedMolecule(h2o, randomSeed=1)
    sdf_path = tmp_path / "h2o.sdf"
    w = Chem.SDWriter(str(sdf_path))
    w.write(h2o)
    w.close()

    out = tmp_path / "merged.pdb"
    merge_static_byproducts(receptor, [sdf_path], out)
    text = out.read_text()
    # The heavy O of the H2O byproduct appears as HETATM on chain Y.
    assert "HETATM" in text
    assert " Y" in text  # chain id
    # And the receptor's protein line is preserved.
    assert "ALA A" in text


# ----- run_coupled (end-to-end with mocked gnina) -----------------------


def _make_minimal_run_spec(tmp_path: Path):
    """Build a CoupledRunSpec that exercises run_coupled with mocked gnina.

    Uses ethanol (R) and acetaldehyde (P) — non-trivial AAM but small enough
    to keep test fixture work tiny.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from enzyrxpair.docking.coupled import CoupledRunSpec

    def _emit_sdf(smi: str, name: str) -> Path:
        mol = Chem.MolFromSmiles(smi)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=7)
        out = tmp_path / f"{name}.sdf"
        w = Chem.SDWriter(str(out))
        w.write(mol)
        w.close()
        return out

    sdf_r = _emit_sdf("CCO", "lig_R")
    sdf_p = _emit_sdf("CC=O", "lig_P")
    aam_r = _aam_smiles_mol("[CH3:1][CH2:2]O")
    aam_p = _aam_smiles_mol("[CH3:1][CH:2]=O")

    # Trivial receptor stub: one CA residue.
    rec = tmp_path / "receptor.pdb"
    rec.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "TER\nEND\n"
    )

    return CoupledRunSpec(
        case="testcase",
        states=["R", "P"],
        seed_state="R",
        state_sdf={"R": sdf_r, "P": sdf_p},
        state_aam_smiles_mol={"R": aam_r, "P": aam_p},
        receptor_pdb=rec,
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(20.0, 20.0, 20.0),
        out_dir=tmp_path / "run_out",
        top_seed=1,
        # The fixture receptor is a single-CA stub; both UFF paths require a
        # real protein, so disable them in the e2e mock test.
        pocket_uff_relax=False,
        neb_uff_relax=False,
    )


def test_run_coupled_full_pipeline_with_mocked_gnina(tmp_path: Path, monkeypatch) -> None:
    """End-to-end: run_coupled completes with a mocked gnina returning one pose per state.

    The source-aware writer uses Meeko atom identities and the native graph.
    """
    pytest.importorskip("meeko", reason="install enzyrxpair[docking] for full coupled writer test")
    from enzyrxpair.docking import coupled, receptor_prep

    spec = _make_minimal_run_spec(tmp_path)

    # Mock receptor_pdb_to_pdbqt — we cannot run obabel in unit tests because
    # the test receptor is a single-CA stub; just touch a fake PDBQT.
    def fake_receptor_to_pdbqt(in_pdb, out_pdbqt, *, strip=True, keep_resnames=None):
        Path(out_pdbqt).write_text("REMARK fake receptor pdbqt\n")
        return Path(out_pdbqt)

    monkeypatch.setattr(
        receptor_prep, "receptor_pdb_to_pdbqt", fake_receptor_to_pdbqt
    )

    call_count = {"n": 0}

    def fake_run_gnina(receptor_pdbqt, ligand_pdbqt, out_pdbqt, **kw):
        call_count["n"] += 1
        # Preserve Meeko serial/name/type identity, topology and coordinates.
        # Affinity is deterministic (R seed: -7.5, P refine: -6.2).
        affinity = -7.5 if call_count["n"] == 1 else -6.2
        Path(out_pdbqt).write_text(
            f"MODEL        1\n"
            f"REMARK VINA RESULT:    {affinity:.4f}    0.000    0.000\n"
            + Path(ligand_pdbqt).read_text()
            + "\n"
            "ENDMDL\n"
        )
        return Path(out_pdbqt)

    result = coupled.run_coupled(spec, run_gnina_fn=fake_run_gnina)
    assert result.case == "testcase"
    assert result.final_candidate is not None
    # Summary.json was written and the final-candidate sentinel shortcuts too.
    assert result.summary_json.exists()
    assert (spec.out_dir / "final_candidate_R_complex.pdb").exists()
    assert (spec.out_dir / "final_candidate_P_complex.pdb").exists()

    data = json.loads(result.summary_json.read_text())
    assert data["case"] == "testcase"
    assert data["final_candidate"]["affinity_by_state"]["R"] == pytest.approx(-7.5)
    assert data["final_candidate"]["affinity_by_state"]["P"] == pytest.approx(-6.2)
    assert data["final_candidate"]["status"] in ("consensus", "diverge", "clash_warn")


def test_receptor_align_implemented(tmp_path: Path) -> None:
    """align_protein_backbone returns (rot, trans, rmsd) via Kabsch on CA atoms.

    Implemented 2026-05-12 for state-specific receptor pool (user proposal).
    """
    from enzyrxpair.docking import receptor_align

    # Build two tiny PDBs with 30 CA atoms each, one rotated by a known angle.
    import numpy as np

    n = 50
    rng = np.random.default_rng(0)
    coords = rng.standard_normal((n, 3)) * 5
    theta = 0.3
    rot = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta),  np.cos(theta), 0],
        [0, 0, 1],
    ])
    trans = np.array([1.0, 2.0, 3.0])
    rotated = coords @ rot.T + trans

    def _write(path, xyzs):
        lines = []
        for i, (x, y, z) in enumerate(xyzs):
            lines.append(
                f"ATOM  {i+1:>5d}  CA  ALA A{i+1:>4d}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           C\n"
            )
        path.write_text("".join(lines) + "END\n")

    anchor = tmp_path / "anchor.pdb"
    mobile = tmp_path / "mobile.pdb"
    _write(anchor, coords)
    _write(mobile, rotated)

    r, t, rms = receptor_align.align_protein_backbone(mobile, anchor)
    # After alignment, residual should be ~0 because mobile is just a rigid
    # transform of anchor.
    assert rms < 1e-3
    # apply_transform brings mobile onto anchor frame
    transformed = tmp_path / "transformed.pdb"
    receptor_align.apply_transform_to_pdb(mobile, r, t, transformed)
    assert transformed.exists()
    # Recovered coords should match anchor within float precision
    moved = receptor_align._chains(transformed)["A"][1]
    # PDB %8.3f format gives 1e-3 precision, so allow that
    for i, p in enumerate(moved):
        for j in range(3):
            assert abs(p[j] - coords[i][j]) < 5e-3
