"""Integration: the Level1 oracle gate is usable cross-source (task #5/#7).

Gated on ``ENZYRXPAIR_QMMM_DIR`` only (no personal working-dir paths). The
"candidate" is synthesised from the bezA QM/MM oracle itself by applying a
rigid transform and reproducing the exact cross-source mismatches we fixed
(SAM methyl ``CS1`` -> ``CE``; different resseq/chain). A geometrically
identical structure in a different frame and naming must now score
``success=True`` — the regression that motivated the #7 fix.

    ENZYRXPAIR_QMMM_DIR=/path/to/EnzyRxPair/QMMM \\
        pytest -q tests/integration -m integration -k oracle_gate
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from enzyrxpair.validation.reaction_success import evaluate_level1

_QMMM = os.environ.get("ENZYRXPAIR_QMMM_DIR")
pytestmark = pytest.mark.integration


def _rigid_rename_pdb(src: Path, dst: Path, rot: np.ndarray, trans: np.ndarray) -> None:
    out = []
    for line in src.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
            v = rot @ np.array([x, y, z]) + trans
            name = line[12:16]
            resname = line[17:20].strip()
            # Reproduce the real cross-source name gap: SAM methyl CS1 -> CE.
            if resname in ("SAM", "SAH") and name.strip() == "CS1":
                name = " CE "
            # Different chain + shifted residue numbering (MD snapshot vs build).
            line = (line[:12] + name + line[16:21] + "Z"
                    + f"{(int(line[22:26]) + 500) % 10000:>4}"
                    + line[26:30]
                    + f"{v[0]:8.3f}{v[1]:8.3f}{v[2]:8.3f}" + line[54:])
        out.append(line)
    dst.write_text("\n".join(out) + "\n")


@pytest.fixture(scope="module")
def bezA_oracle() -> tuple[Path, Path]:
    if not _QMMM:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    base = Path(_QMMM) / "bezA" / "model"
    R, P = base / "1.R.pdb", base / "5.P.pdb"
    if not (R.exists() and P.exists()):
        pytest.skip("bezA oracle PDBs not found")
    return R, P


def test_oracle_gate_frame_and_name_invariant(bezA_oracle, tmp_path) -> None:
    R, P = bezA_oracle
    theta = 1.1
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0],
                    [np.sin(theta), np.cos(theta), 0.0],
                    [0.0, 0.0, 1.0]])
    trans = np.array([25.0, -13.0, 8.0])
    cand_R = tmp_path / "cand_R.pdb"
    cand_P = tmp_path / "cand_P.pdb"
    _rigid_rename_pdb(R, cand_R, rot, trans)
    _rigid_rename_pdb(P, cand_P, rot, trans)

    res = evaluate_level1(cand_R, cand_P, R, P)

    # Reaction centre must be located despite CS1->CE and resseq/chain change.
    assert res.bond_changes_used, res.notes
    assert res.notes == [], res.notes
    # Rigid transform => frame-invariant Kabsch RMSD ~ 0 and success.
    assert res.heavy_atom_rmsd_a == pytest.approx(0.0, abs=1e-3)
    assert res.heavy_atom_rmsd_b == pytest.approx(0.0, abs=1e-3)
    assert max(res.reaction_center_distance_errors) == pytest.approx(0.0, abs=1e-3)
    assert res.success is True
