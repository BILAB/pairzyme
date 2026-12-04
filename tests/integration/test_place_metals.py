"""Integration: post-dock metal placement is substrate-anchored &
frame-correct (campaign). Gated on ENZYRXPAIR_QMMM_DIR.

Locks the two paid-for failure modes out: NOT cross-structure CA
transfer (bezA 20 A), NOT global protein-residue identity (bezA 18 A).
Position = centroid of the docked substrate's coordinating atoms.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration
_Q = os.environ.get("ENZYRXPAIR_QMMM_DIR")


def _parse(p):
    from enzyrxpair.docking.aam_projection import _parse_pdb
    return _parse_pdb(Path(p))[0]


def test_bezA_mg_anchored_on_gpp_diphosphate(tmp_path):
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.docking.aam_projection import place_metals

    src = Path(_Q) / "bezA" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("bezA oracle not found")
    out = tmp_path / "bezA_mg.pdb"
    rep = place_metals(src, src, out)  # self: docked-frame == source frame
    assert rep["placed"] == 1
    m = rep["metals"][0]
    assert m["status"] == "ok"
    # anchored on the GPP diphosphate oxygens (the user-specified site)
    assert all(a.startswith("GPP/O") for a in m["anchored"]), m["anchored"]
    pa = _parse(out)
    mg = [np.array(a.xyz) for a in pa if a.elem.strip().upper() == "MG"]
    # placed Mg sits within 2 A of the true Mg (downstream-refinable)
    omg = [np.array(a.xyz) for a in _parse(src)
           if a.elem.strip().upper() == "MG"]
    assert np.linalg.norm(mg[0] - omg[0]) < 2.0


def test_vim1_binuclear_zinc_recovered(tmp_path):
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.docking.aam_projection import place_metals

    src = Path(_Q) / "VIM1" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("VIM1 oracle not found")
    raw = src.read_text().splitlines()
    stripped = [
        ln for ln in raw
        if not (ln.startswith(("ATOM", "HETATM"))
                and (ln[76:78].strip().upper() == "ZN"
                     or ln[17:20].strip().upper().startswith("ZN")))
    ]
    noZn = tmp_path / "vim1_noZn.pdb"
    noZn.write_text("\n".join(stripped) + "\n")
    out = tmp_path / "vim1_Zn.pdb"
    rep = place_metals(noZn, src, out)
    assert rep["placed"] == 2
    assert all(mm["status"] == "ok" for mm in rep["metals"])
    ozn = [np.array(a.xyz) for a in _parse(src)
           if a.elem.strip().upper() == "ZN"
           or a.resname.strip().upper().startswith("ZN")]
    pzn = [np.array(a.xyz) for a in _parse(out)
           if a.elem.strip().upper() == "ZN"
           or a.resname.strip().upper().startswith("ZN")]
    assert len(pzn) == 2
    for z in pzn:
        assert min(np.linalg.norm(z - o) for o in ozn) < 1.5


def test_spec_mode_matches_source_mode(tmp_path):
    """Literature-derived spec (no structure file) places the metal at the
    same docked-substrate-anchored centroid as the metal-bound PDB source."""
    if not _Q:
        pytest.skip("ENZYRXPAIR_QMMM_DIR not set")
    from enzyrxpair.docking.aam_projection import place_metals

    src = Path(_Q) / "bezA" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("bezA oracle not found")
    spec = [{"element": "MG", "resname": "MG", "name": "MG",
             "donor_atoms": [["GPP", "O1B"], ["GPP", "O2A"], ["GPP", "O2B"],
                             ["SER", "OG"], ["ASN", "OD1"]]}]
    a = place_metals(src, None, tmp_path / "a.pdb", spec=spec)
    b = place_metals(src, src, tmp_path / "b.pdb")
    assert a["placed"] == b["placed"] == 1
    pa = [np.array(x.xyz) for x in _parse(tmp_path / "a.pdb")
          if x.elem.strip().upper() == "MG"][0]
    pb = [np.array(x.xyz) for x in _parse(tmp_path / "b.pdb")
          if x.elem.strip().upper() == "MG"][0]
    assert np.linalg.norm(pa - pb) < 0.01  # same substrate anchor
