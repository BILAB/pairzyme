"""End-to-end docking smoke on bezA: strip protein → obabel PDBQT →
meeko ligand prep → gnina dock → pose parse.

Skipped unless `ENZYRXPAIR_QMMM_DIR` is set and `gnina` / `obabel` are in
PATH. Runs in ~5–10 s on a 4-CPU host with --num_modes 5 --exhaustiveness 4.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from enzyrxpair.docking.gnina import parse_gnina_pdbqt, run_gnina
from enzyrxpair.docking.meeko_prep import write_ligand_pdbqt
from enzyrxpair.docking.receptor_prep import (
    estimate_box_from_ligand,
    receptor_pdb_to_pdbqt,
    strip_to_protein,
)


_QMMM = os.environ.get("ENZYRXPAIR_QMMM_DIR")
pytestmark = pytest.mark.integration

GPP_SMILES = "CC(=CCC/C(=C\\COP(=O)(O)OP(=O)(O)O)/C)C"


@pytest.fixture(scope="module")
def bezA_inputs(tmp_path_factory) -> tuple[Path, Path, tuple, tuple]:
    if not _QMMM:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    if shutil.which("gnina") is None or shutil.which("obabel") is None:
        pytest.skip("gnina or obabel not in PATH")
    src = Path(_QMMM) / "bezA" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("bezA PDB missing")
    work = tmp_path_factory.mktemp("dock")
    stripped = strip_to_protein(src, work / "receptor.pdb", drop_hydrogens=True)
    receptor_pdbqt = receptor_pdb_to_pdbqt(stripped, work / "receptor.pdbqt")
    ligand_pdbqt = write_ligand_pdbqt(GPP_SMILES, work / "lig.pdbqt", seed=42)
    center, size = estimate_box_from_ligand(src, "GPP", padding=4.0)
    return receptor_pdbqt, ligand_pdbqt, center, size


def test_bezA_dock_smoke(
    bezA_inputs: tuple[Path, Path, tuple, tuple], tmp_path: Path
) -> None:
    receptor_pdbqt, ligand_pdbqt, center, size = bezA_inputs
    out = tmp_path / "docked.pdbqt"
    run_gnina(
        receptor_pdbqt,
        ligand_pdbqt,
        out,
        center=center,
        size=size,
        num_modes=3,
        exhaustiveness=2,
        cnn_scoring="none",
        cpu=4,
        seed=42,
        timeout=300,
    )
    poses = parse_gnina_pdbqt(out)
    assert poses, "gnina returned no poses"
    assert poses[0].affinity < 0.0, f"top affinity not negative: {poses[0].affinity}"
