"""Integration: raw gnina UNL ligand -> proper GPP names via reference graph
transfer (task: docking-through). Gated on QMMM + LIG dirs (no personal path).
"""
from __future__ import annotations
import os
from pathlib import Path
import pytest

pytestmark = pytest.mark.integration
_Q = os.environ.get("ENZYRXPAIR_QMMM_DIR")
_L = os.environ.get("ENZYRXPAIR_LIG_DIR")
_D = os.environ.get("ENZYRXPAIR_DOCK_PDB")  # a real gnina complex with resname UNL


def test_canonicalize_unl_to_gpp_matches_oracle(tmp_path):
    if not (_Q and _L and _D):
        pytest.skip("ENZYRXPAIR_QMMM_DIR / _LIG_DIR / _DOCK_PDB not set")
    from rdkit import Chem

    from enzyrxpair.docking.aam_projection import canonicalize_ligand_names
    gpp = Chem.SDMolSupplier(str(Path(_L) / "GPP_R.sdf"), removeHs=False)[0]
    oa = Path(_Q) / "bezA" / "model" / "1.R.pdb"
    if not (oa.exists() and Path(_D).exists()):
        pytest.skip("inputs missing")
    out = tmp_path / "canon.pdb"
    rep = canonicalize_ligand_names(
        Path(_D), gpp, out, target_resname="GPP", src_resname="UNL",
        ref_pdb=oa, ref_resname="GPP",
    )
    assert rep["unmapped"] == 0 and rep["renamed"] == rep["n_src_heavy"]
    assert rep["name_source"] == "reference"
    canon = {ln[12:16].strip() for ln in out.read_text().splitlines()
             if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == "GPP"
             and (ln[76:78].strip() or ln[12])[0] != "H"}
    orc = {ln[12:16].strip() for ln in oa.read_text().splitlines()
           if ln.startswith(("ATOM", "HETATM")) and ln[17:20].strip() == "GPP"
           and (ln[76:78].strip() or ln[12:16].strip()[0]) != "H"}
    assert canon == orc, (sorted(canon), sorted(orc))
