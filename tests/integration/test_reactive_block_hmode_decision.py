"""Integration: locks the H-aware reconcile-default decision (campaign Wave 4).

Decision (evidence, 9 QM/MM oracle systems): the reconcile / Level1 gate
MUST stay heavy-atom default. H-aware oracle inference adds proton (H-
endpoint) forming bonds in hydrolase / PLP / ThDP systems (GS/SHMT/TK/
VIM1) that the heavy auto-map proposer (ignore_h=True) can structurally
never emit -> an H-aware default would orphan them as permanently
`uncovered` and reject correct structures. H-aware therefore stays an
opt-in characterisation knob, not the gate basis.

Gated on ENZYRXPAIR_QMMM_DIR (no personal path).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration
_Q = os.environ.get("ENZYRXPAIR_QMMM_DIR")


def _forming(R, P, **kw):
    from enzyrxpair.validation.qmmm_oracle import (
        infer_reaction_center,
        select_reactive_block,
    )
    blk = select_reactive_block(R, catalytic_water_contact_aa=3.5,
                                include_h=kw.get("include_h", False))
    return [b for b in infer_reaction_center(
        R, P, indices=blk, include_hydrogen=kw.get("include_h", False))
        if b.kind == "forming"]


def test_haware_orphans_proton_bonds_so_heavy_stays_default():
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.validation.qmmm_oracle import parse_pdb

    base = Path(_Q)
    # VIM1: hydrolase with a proton-transfer step (leaving-N protonation).
    vR = base / "VIM1" / "model" / "1.R.pdb"
    vP = base / "VIM1" / "model" / "7.P.pdb"
    if not (vR.exists() and vP.exists()):
        pytest.skip("VIM1 oracle PDBs not found")
    R, P = parse_pdb(vR), parse_pdb(vP)

    heavy = _forming(R, P, include_h=False)
    haware = _forming(R, P, include_h=True)
    # H-aware sees strictly more (recovers the proton step).
    assert len(haware) > len(heavy), (len(heavy), len(haware))
    # At least one H-aware forming bond has an H endpoint -> a heavy
    # proposer can never emit it; defaulting reconcile to H-aware would
    # orphan it. This is exactly why heavy stays the gate default.
    proton = [
        b for b in haware
        if R.atoms[b.atom_i].element.strip().upper() == "H"
        or R.atoms[b.atom_j].element.strip().upper() == "H"
    ]
    assert proton, "expected >=1 proton-endpoint forming bond in VIM1 H-aware"

    # bezA (no proton step at endpoints) must be invariant either way —
    # so the heavy default never loses bezA's correct single move.
    bR = base / "bezA" / "model" / "1.R.pdb"
    bP = base / "bezA" / "model" / "5.P.pdb"
    if bR.exists() and bP.exists():
        Rb, Pb = parse_pdb(bR), parse_pdb(bP)
        assert len(_forming(Rb, Pb, include_h=False)) == \
            len(_forming(Rb, Pb, include_h=True)) == 1


@pytest.mark.parametrize("sysn,Rf,Pf", [
    ("bezA", "1.R.pdb", "5.P.pdb"),
    ("COMT", "1.R.pdb", "3.P.pdb"),
    ("VIM1", "1.R.pdb", "7.P.pdb"),
    ("SHMT", "1.R.pdb", "24.P.pdb"),  # collision case (was rmsd 17 A)
    ("GCPII", "1.R.pdb", "5.P.pdb"),  # collision case (was rmsd 32 A)
])
def test_oracle_selfcompare_rmsd_zero(sysn, Rf, Pf):
    """C-P1 regression: a perfect-candidate self-compare must give
    rmsd_a/b ~ 0 across all systems, including the multi-copy
    substrate/glycopeptide ones (SHMT/GCPII) that the bare 2-tuple key
    silently first-wins-collapsed (SHMT 17 A, GCPII 32 A pre-fix)."""
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.validation.reaction_success import evaluate_level1
    base = Path(_Q) / sysn / "model"
    R, P = base / Rf, base / Pf
    if not (R.exists() and P.exists()):
        pytest.skip(f"{sysn} oracle PDBs not found")
    res = evaluate_level1(str(R), str(P), str(R), str(P))
    # rmsd may be None if oracle has <3 reactive-block atoms; otherwise ~0
    if res.heavy_atom_rmsd_a is not None:
        assert res.heavy_atom_rmsd_a < 1e-3, (sysn, res.heavy_atom_rmsd_a)
    if res.heavy_atom_rmsd_b is not None:
        assert res.heavy_atom_rmsd_b < 1e-3, (sysn, res.heavy_atom_rmsd_b)


@pytest.mark.parametrize("sysn,Rf,Pf,expected_status", [
    ("bezA", "1.R.pdb", "5.P.pdb", "scored"),
    ("COMT", "1.R.pdb", "3.P.pdb", "scored"),
    ("VIM1", "1.R.pdb", "7.P.pdb", "scored"),
    # GCPII: dataset condition (NLN glyco-Asn 17.7 A from nucleophile, no
    # heavy reaction at endpoints). Locked honest-exclude — typed status
    # is what the pipeline classifies on, NOT silent 0 / wrong-structure.
    ("GCPII", "1.R.pdb", "5.P.pdb", "no_reaction_at_endpoints"),
])
def test_level1_status_typed_enum(sysn, Rf, Pf, expected_status):
    """C-P3 regression: machine-readable status enum (`scored` vs
    `no_reaction_at_endpoints` vs `matching_gap` vs
    `oracle_no_reactive_block`). bezA/COMT/VIM1 keep `scored` (no
    success/threshold drift); GCPII gets the typed dataset flag instead
    of being indistinguishable-from-failure on a free-text note."""
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.validation.reaction_success import evaluate_level1
    base = Path(_Q) / sysn / "model"
    R, P = base / Rf, base / Pf
    if not (R.exists() and P.exists()):
        pytest.skip(f"{sysn} oracle PDBs not found")
    res = evaluate_level1(str(R), str(P), str(R), str(P))
    assert res.status == expected_status, (sysn, res.status, res.notes)


@pytest.mark.parametrize("sysn,Rf,Pf", [
    ("bezA", "1.R.pdb", "5.P.pdb"),
    ("COMT", "1.R.pdb", "3.P.pdb"),
])
def test_oracle_direct_forming_err_near_zero(sysn, Rf, Pf, tmp_path):
    """A-P3 regression: on the oracle-direct path the projected forming-
    bond distance error must collapse to numerical noise (~1e-3 A) on
    the anchors, because moves_from_oracle now feeds the
    oracle-measured bond_length to place_atom instead of the covalent-
    radius ideal. Before A-P3: bezA 0.0149 A, COMT 0.0454 A; after:
    both ~3e-4 A."""
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.docking.aam_projection import (
        moves_from_oracle, project_state,
    )
    from enzyrxpair.validation.reaction_success import evaluate_level1
    base = Path(_Q) / sysn / "model"
    R, P = base / Rf, base / Pf
    if not (R.exists() and P.exists()):
        pytest.skip(f"{sysn} oracle PDBs not found")
    moves, m2p, _ = moves_from_oracle(R, P)
    proj = tmp_path / "P_proj.pdb"
    project_state(R, moves, m2p, proj)
    res = evaluate_level1(str(R), str(proj), str(R), str(P))
    errs = res.reaction_center_distance_errors
    forming_b_errs = [
        errs[2 * i + 1]
        for i, bc in enumerate(res.bond_changes_used)
        if bc.kind == "forming"
    ]
    assert forming_b_errs, f"{sysn} has no forming bond in evaluate_level1"
    assert max(forming_b_errs) < 5e-3, (sysn, forming_b_errs)


def test_level1_distinct_pass_fields_conjunction(tmp_path):
    """C-P2: `success` == (reaction_center_pass AND rmsd_pass) when both
    non-None. The split lets a consumer tell "chemistry reproduced but
    cross-method conformer differs" from "reaction centre wrong" —
    currently expressible only in prose. Locked: byte-identical
    `success` value on every system."""
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.validation.reaction_success import evaluate_level1
    base = Path(_Q)
    # Self-compare each anchor: rxn-centre + rmsd both pass -> success.
    for sysn, Rf, Pf in [("bezA", "1.R.pdb", "5.P.pdb"),
                          ("COMT", "1.R.pdb", "3.P.pdb"),
                          ("VIM1", "1.R.pdb", "7.P.pdb")]:
        R, P = base/sysn/"model"/Rf, base/sysn/"model"/Pf
        if not (R.exists() and P.exists()):
            continue
        res = evaluate_level1(str(R), str(P), str(R), str(P))
        # Both gates evaluable on self-compare.
        assert res.reaction_center_pass is not None, sysn
        assert res.rmsd_pass is not None, sysn
        # Conjunction invariant: success ↔ both gates pass.
        assert res.success == (
            res.reaction_center_pass and res.rmsd_pass
        ), (sysn, res.success, res.reaction_center_pass, res.rmsd_pass)
    # GCPII: no_reaction_at_endpoints -> rxn-centre gate not evaluable.
    R = base/"GCPII"/"model"/"1.R.pdb"; P = base/"GCPII"/"model"/"5.P.pdb"
    if R.exists() and P.exists():
        res = evaluate_level1(str(R), str(P), str(R), str(P))
        assert res.reaction_center_pass is None
        assert res.success is False  # no bonds -> geom_ok False -> success False
