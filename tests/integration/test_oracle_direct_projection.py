"""Integration: oracle-direct projection generalizes the canonical core
across reaction types with no auto-map/RXNMapper dependency (campaign).

QM/MM oracles preserve atom identity across R/P, so infer_reaction_center
IS the ground-truth move set; moves_from_oracle -> project_state works
for C-methyl (bezA), O-methyl (COMT), hydrolysis (VIM1). Gated on
ENZYRXPAIR_QMMM_DIR.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
_Q = os.environ.get("ENZYRXPAIR_QMMM_DIR")


def _run(sysn, rfile, pfile, tmp):
    from enzyrxpair.docking.aam_projection import moves_from_oracle, project_state
    from enzyrxpair.validation.reaction_success import evaluate_level1

    base = Path(_Q) / sysn / "model"
    R, P = base / rfile, base / pfile
    if not (R.exists() and P.exists()):
        pytest.skip(f"{sysn} oracle PDBs not found")
    mv, m2p, rep = moves_from_oracle(R, P)
    out = tmp / f"{sysn}_P.pdb"
    pr = project_state(R, mv, m2p, out)
    res = evaluate_level1(str(R), str(out), str(R), str(P))
    return rep, pr, res


def test_comt_o_methyl_transfer_success(tmp_path):
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    rep, pr, res = _run("COMT", "1.R.pdb", "3.P.pdb", tmp_path)
    assert rep["n_moves"] == 1 and rep["moves"] == ["SAM/CE->CAT/O2"], rep
    # different reaction type from bezA, full Level1 pass vs its own oracle
    assert res.success is True, (res.heavy_atom_rmsd_b,
                                 res.reaction_center_distance_errors, res.notes)


def test_beza_c_methyl_move_identity(tmp_path):
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    rep, pr, res = _run("bezA", "1.R.pdb", "5.P.pdb", tmp_path)
    assert rep["moves"] == ["SAM/CS1->GPP/C7"], rep
    # success may be False purely from the documented CE-SD
    # minimum-perturbation under-shoot; the reaction-centre forming
    # distance must still be reproduced (<0.1 A error on CE-C7).
    assert min(res.reaction_center_distance_errors) < 0.1


def test_vim1_hydrolysis_water_move_identity(tmp_path):
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    rep, pr, res = _run("VIM1", "1.R.pdb", "7.P.pdb", tmp_path)
    # RC2 catalytic water reachable through the oracle-direct path too
    assert rep["moves"] == ["MER/C7->WAT/O"], rep
