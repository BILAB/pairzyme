"""M4 integration: metal / cofactor preservation in receptor curation +
metal-coordination scoring on real QM/MM PDBs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from enzyrxpair.docking.receptor_prep import strip_to_protein
from enzyrxpair.scoring.state_score import score_state
from enzyrxpair.validation.qmmm_oracle import parse_pdb


_QMMM = os.environ.get("ENZYRXPAIR_QMMM_DIR")
pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "system,metal_resname,ligand_resname",
    [
        ("bezA", "MG", "GPP"),
        ("GS", "MG2", "GPI"),
        ("VIM1", "ZN1", "MER"),
        ("LgtC", "MG", "AGA"),
    ],
)
def test_strip_to_protein_keep_metal(
    tmp_path: Path, system: str, metal_resname: str, ligand_resname: str
) -> None:
    if not _QMMM:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    src = Path(_QMMM) / system / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip(f"{system} R PDB missing")
    out = tmp_path / "rec.pdb"
    strip_to_protein(src, out, keep_extra=[metal_resname], drop_hydrogens=True)
    text = out.read_text()
    assert metal_resname in text, f"metal {metal_resname} stripped from {system}"
    assert ligand_resname not in text, f"ligand {ligand_resname} not stripped from {system}"


@pytest.mark.parametrize(
    "system,state_pdb,ligand_resnames,metals",
    [
        # bezA R: GPP-Mg coordination is direct via pyrophosphate.
        ("bezA", "1.R.pdb", ["GPP", "SAM"], ["MG"]),
        # GS R: phosphate-Mg coordination is direct.
        ("GS", "1.R.pdb", ["GPI", "ADP"], ["MG2"]),
        # VIM1 IM2 (after first hydrolysis): the opened β-lactam coordinates
        # Zn directly. The R state has water-mediated coordination that
        # exceeds 3 Å, so we test the IM state.
        ("VIM1", "5.IM2.pdb", ["MER"], ["ZN1", "ZN2"]),
    ],
)
def test_metal_coord_score_picks_up_real_metal(
    system: str, state_pdb: str, ligand_resnames: list[str], metals: list[str]
) -> None:
    if not _QMMM:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    src = Path(_QMMM) / system / "model" / state_pdb
    if not src.exists():
        pytest.skip(f"{system} {state_pdb} missing")
    structure = parse_pdb(src)
    breakdown = score_state(
        structure, ligand_resnames=ligand_resnames, metal_resnames=metals
    )
    assert breakdown.metal_coordination > 0, (
        f"expected non-zero metal_coordination for {system}/{state_pdb}, got {breakdown}"
    )
