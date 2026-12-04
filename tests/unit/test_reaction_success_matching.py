"""Unit tests for the Level1 oracle-matching fixes (task #7).

Locks in: (a) cross-source atom-name canonicalisation so a correct structure
is not scored success=False because the cofactor methyl is `CS1` vs `CE`;
(b) frame-invariant Kabsch RMSD so two unrelated coordinate frames do not
produce a ~15 A artifact.
"""

from __future__ import annotations

import numpy as np
import pytest

from enzyrxpair.validation.reaction_success import _canon_name, _kabsch_rmsd


def test_canon_name_cofactor_methyl_alias():
    # SAM/SAH transferred-methyl carbon: oracle CS1 == candidate CE == CM.
    assert _canon_name("CS1") == _canon_name("CE") == _canon_name("CM") == "CE"


def test_canon_name_prime_star_fold():
    assert _canon_name("C5*") == "C5'"
    assert _canon_name("O3*") == "O3'"


def test_canon_name_passthrough():
    assert _canon_name(" C7 ") == "C7"
    assert _canon_name("PA") == "PA"


def test_kabsch_rmsd_frame_invariant():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(20, 3))
    # Arbitrary rigid transform of q -> p; Kabsch must recover RMSD ~ 0.
    theta = 0.9
    rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                    [np.sin(theta), np.cos(theta), 0],
                    [0, 0, 1.0]])
    p = q @ rot.T + np.array([12.0, -7.0, 3.0])
    assert _kabsch_rmsd(p, q) == pytest.approx(0.0, abs=1e-9)


def test_kabsch_rmsd_detects_real_deformation():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(15, 3))
    p = q.copy()
    p[0] += np.array([1.0, 0.0, 0.0])  # one atom off by 1 A
    rmsd = _kabsch_rmsd(p, q)
    # A genuine shape change cannot be removed by rigid superposition, so the
    # RMSD is strictly positive; the optimal fit redistributes the single-atom
    # error, so it stays below the no-fit value sqrt(1^2 / 15).
    no_fit = float(np.sqrt(1.0 / 15))
    assert 0.0 < rmsd <= no_fit + 1e-9
    # Rotation/translation of the deformed copy must not change the result.
    moved = p @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]).T + 5.0
    assert _kabsch_rmsd(moved, q) == pytest.approx(rmsd, abs=1e-9)
