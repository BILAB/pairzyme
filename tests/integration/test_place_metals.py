"""Integration: post-dock metal placement is substrate-anchored &
frame-correct (campaign). Gated on PAIRZYME_QMMM_DIR.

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
_Q = os.environ.get("PAIRZYME_QMMM_DIR")


def _parse(p):
    from pairzyme.docking.aam_projection import _parse_pdb
    return _parse_pdb(Path(p))[0]


def _without_metal(source: Path, element: str, path: Path) -> Path:
    """The structure without its ions, so that an ion found in the result was placed there."""
    path.write_text("\n".join(ln for ln in source.read_text().splitlines() if not (
        ln.startswith(("ATOM", "HETATM")) and (ln[76:78].strip() or ln[12:16].strip()).upper().startswith(element))) + "\n")
    assert not _ions(path, element)
    return path


def _ions(path: Path, element: str) -> list[np.ndarray]:
    return [np.array(a.xyz) for a in _parse(path) if a.elem.strip().upper() == element]


def test_bezA_mg_anchored_on_gpp_diphosphate(tmp_path):
    if not _Q:
        pytest.skip("PAIRZYME_QMMM_DIR not set")
    from pairzyme.docking.aam_projection import place_metals

    src = Path(_Q) / "bezA" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("bezA oracle not found")
    out = tmp_path / "bezA_mg.pdb"
    rep = place_metals(_without_metal(src, "MG", tmp_path / "no_mg.pdb"), src, out)  # docked frame == source frame
    assert rep["placed"] == 1
    m = rep["metals"][0]
    assert m["status"] == "ok"
    # anchored on the GPP diphosphate oxygens (the user-specified site)
    assert all(a.startswith("GPP/O") for a in m["anchored"]), m["anchored"]
    # placed Mg sits within 2 A of the true Mg (downstream-refinable)
    (placed,), (true,) = _ions(out, "MG"), _ions(src, "MG")
    assert np.linalg.norm(placed - true) < 2.0


def test_vim1_binuclear_zinc_recovered(tmp_path):
    if not _Q:
        pytest.skip("PAIRZYME_QMMM_DIR not set")
    from pairzyme.docking.aam_projection import place_metals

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
    """Naming the donors gives the place that the donors found in the source structure give."""
    if not _Q:
        pytest.skip("PAIRZYME_QMMM_DIR not set")
    from pairzyme.docking.aam_projection import place_metals
    from pairzyme.validation.qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES

    src = Path(_Q) / "bezA" / "model" / "1.R.pdb"
    if not src.exists():
        pytest.skip("bezA oracle not found")
    empty = _without_metal(src, "MG", tmp_path / "no_mg.pdb")
    # the donors, from the coordinates: O, N and S of the substrate around the true ion, and those
    # of the protein around the centre of these
    (true,) = _ions(src, "MG")
    donors = [a for a in _parse(empty) if a.elem in {"O", "N", "S"} and a.resname not in WATER_RESNAMES]
    substrate = [a for a in donors if a.resname not in STANDARD_AMINO_ACIDS and np.linalg.norm(a.xyz - true) <= 2.8]
    centre = np.mean([a.xyz for a in substrate], axis=0)
    protein = [a for a in donors if a.resname in STANDARD_AMINO_ACIDS and np.linalg.norm(a.xyz - centre) <= 3.5]
    assert len(substrate) > 1 and protein
    spec = [{"element": "MG", "donor_atoms": [
        [f"{a.chain.strip()}:{a.resseq}{a.icode}", a.name] for a in (*substrate, *protein)]}]
    assert place_metals(empty, None, tmp_path / "a.pdb", spec=spec)["placed"] == 1
    assert place_metals(empty, src, tmp_path / "b.pdb")["placed"] == 1
    (named,), (found,) = _ions(tmp_path / "a.pdb", "MG"), _ions(tmp_path / "b.pdb", "MG")
    assert np.linalg.norm(named - found) < 0.01
    assert np.linalg.norm(named - np.mean([a.xyz for a in (*substrate, *protein)], axis=0)) < 0.01
