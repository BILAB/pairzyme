"""select-pose helpers and SMILES-based CONECT (add-ligand-conect)."""
from __future__ import annotations

import numpy as np
import pytest
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.pose_select import BondAssignError, choose, conect_lines, smiles_bonds

GPP = "CC(C)=CCC/C(C)=C/COP(=O)(O)OP(=O)(O)O"


def _embedded(smiles: str):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=7)
    return m, [a.GetSymbol() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def _pp_index(elems):
    return [i for i, e in enumerate(elems) if e == "P"]


def test_smiles_bonds_skips_close_nonbonded_pair():
    m, elems, xyz = _embedded(GPP)
    p1, p2 = _pp_index(elems)
    # a generous cutoff makes P...P a distance candidate; the SMILES must still win
    assert np.linalg.norm(xyz[p1] - xyz[p2]) < (1.07 + 1.07) * 1.6
    bonds = smiles_bonds(elems, xyz, GPP, multiplier=1.6)
    pairs = {(i, j) for i, j, _ in bonds}
    assert (min(p1, p2), max(p1, p2)) not in pairs
    assert len(bonds) == m.GetNumBonds()
    assert sum(o for *_, o in bonds) == sum(int(b.GetBondTypeAsDouble()) for b in m.GetBonds())


def test_smiles_bonds_rejects_wrong_atom_count():
    _, elems, xyz = _embedded(GPP)
    with pytest.raises(BondAssignError):
        smiles_bonds(elems, xyz, "CCO")


def test_conect_lines_repeat_partner_for_bond_order():
    lines = conect_lines([(0, 1, 2), (1, 2, 1)], [10, 11, 12])
    assert lines == ["CONECT   10   11   11", "CONECT   11   12"]


def test_choose_ranks_and_filters():
    rows = [
        {"seed": 1, "mode": 1, "affinity": -9.0, "distance": 6.0, "angle": 170.0, "clearance": 3.0},
        {"seed": 1, "mode": 2, "affinity": -7.0, "distance": 4.0, "angle": 120.0, "clearance": 3.0},
        {"seed": 2, "mode": 1, "affinity": -8.0, "distance": 3.5, "angle": 90.0, "clearance": 3.0},
        {"seed": 2, "mode": 2, "affinity": -8.5, "distance": 3.0, "angle": 160.0, "clearance": 1.5},
    ]
    assert choose(rows, 5.0, 2.0, "angle")["mode"] == 2 and choose(rows, 5.0, 2.0, "angle")["seed"] == 1
    assert choose(rows, 5.0, 2.0, "distance")["seed"] == 2
    assert choose(rows, 5.0, 2.0, "affinity")["seed"] == 2
    assert choose(rows, 2.0, 2.0, "angle") is None
    rows.append({"seed": 3, "mode": 1, "affinity": 2.0, "distance": 2.5, "angle": 175.0, "clearance": 2.5})
    assert choose(rows, 5.0, 2.0, "angle")["seed"] == 1  # repulsive pose (affinity > 0) dropped
    assert choose(rows, 5.0, 2.0, "angle", max_affinity=5.0)["seed"] == 3


def test_add_ligand_conect_uses_smiles_orders(tmp_path):
    m, elems, xyz = _embedded(GPP)
    lines, count = [], {}
    for i, (e, q) in enumerate(zip(elems, xyz), start=1):
        count[e] = count.get(e, 0) + 1
        lines.append(f"HETATM{i:5d} {e + str(count[e]):<4s} GPP X   1    "
                     f"{q[0]:8.3f}{q[1]:8.3f}{q[2]:8.3f}  1.00  0.00          {e:>2s}")
    src = tmp_path / "in.pdb"
    src.write_text("\n".join(lines) + "\nEND\n")
    out = tmp_path / "out.pdb"
    res = CliRunner().invoke(cli, ["add-ligand-conect", "--pdb-in", str(src), "--pdb-out", str(out),
                                   "--residue", f"GPP:{GPP}", "--bond-multiplier", "1.6"])
    assert res.exit_code == 0, res.output
    p1, p2 = (i + 1 for i in _pp_index(elems))
    seen = {}
    for ln in out.read_text().splitlines():
        if ln.startswith("CONECT"):
            t = [int(ln[k:k + 5]) for k in range(6, len(ln), 5)]
            for j in t[1:]:
                key = tuple(sorted((t[0], j)))
                seen[key] = seen.get(key, 0) + 1
    assert (min(p1, p2), max(p1, p2)) not in seen
    assert sum(seen.values()) == sum(int(b.GetBondTypeAsDouble()) for b in m.GetBonds())


def test_multipass_acceptor_smarts_is_read():
    from pairzyme.docking.multipass_seed import resolve_multipass_yaml

    atom = {"cofactor_resname": "ASP", "cofactor_atom_name": "OD2", "cofactor_resseq": 124}
    spec = resolve_multipass_yaml({**atom, "acceptor_smarts": "[CH2](Cl)[CH2]Cl"})
    assert spec.acceptor_smarts == "[CH2](Cl)[CH2]Cl" and spec.cofactor_residue == "124"
    assert resolve_multipass_yaml(atom).acceptor_smarts is None


def test_curate_selects_chain_drops_residues_and_accepts_metal_links(tmp_path):
    from pairzyme.receptor.curator import _is_metal_link, _link_atoms, _select_pdb
    link_mg = "LINK         OD1 ASP A 141                MG    MG A 300     1555   1555  2.10  "
    link_cov = "LINK         SG  CYS A 152                S2  BME A 401     1555   1555  2.03  "
    atoms = {key: f"{element:>78s}" for link, elements in ((link_mg, ("O", "MG")), (link_cov, ("S", "S")))
             for key, element in zip(_link_atoms(link), elements)}
    assert _is_metal_link(link_mg, atoms) and not _is_metal_link(link_cov, atoms)
    src = tmp_path / "in.pdb"
    src.write_text("\n".join([
        link_mg, link_cov,
        "ATOM      1  CA  ASP A 141       0.000   0.000   0.000  1.00  0.00           C",
        "ATOM      2  SG  CYS A 152       1.000   0.000   0.000  1.00  0.00           S",
        "HETATM    3 MG    MG A 300       2.000   0.000   0.000  1.00  0.00          MG",
        "HETATM    4  S2  BME A 401       3.000   0.000   0.000  1.00  0.00           S",
        "ATOM      5  CA  ASP B 141       9.000   0.000   0.000  1.00  0.00           C",
        "END",
    ]) + "\n")
    out = _select_pdb(src, tmp_path / "sel.pdb", "A", {"BME"})
    text = out.read_text()
    assert " B 141" not in text and "BME" not in text
    assert link_mg.rstrip() in text and link_cov.rstrip() not in text


def test_write_complex_keeps_formal_charges(tmp_path):
    from pairzyme.pose_select import Pose, write_complex
    smi = "OC[C@@H](OP(=O)([O-])[O-])C(=O)[O-]"
    mol = Chem.MolFromSmiles(smi)
    mh = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mh, randomSeed=3)
    heavy = Chem.RemoveHs(mh)
    rec = tmp_path / "rec.pdb"
    rec.write_text("ATOM      1  CA  ALA A   1      30.000  30.000  30.000  1.00  0.00           C\n")
    pose = Pose("x", 1, 1, -5.0, smi, heavy, list(range(heavy.GetNumAtoms())))
    info = write_complex(pose, rec, tmp_path / "c.pdb", resname="PG2")
    lines = [ln for ln in (tmp_path / "c.pdb").read_text().splitlines() if ln.startswith("HETATM")]
    assert sum(1 for ln in lines if ln[78:80] == "1-") == 3
    assert info["stereo_ok"]
    # charges and CONECT bond orders must describe the same molecule
    back = Chem.MolFromPDBFile(str(tmp_path / "c.pdb"), removeHs=False, proximityBonding=False)
    assert back is not None
    lig = Chem.RWMol(back)
    for a in reversed([a.GetIdx() for a in lig.GetAtoms()
                       if a.GetPDBResidueInfo().GetResidueName() != "PG2"]):
        lig.RemoveAtom(a)
    assert Chem.MolToSmiles(Chem.RemoveHs(lig.GetMol())) == Chem.MolToSmiles(Chem.MolFromSmiles(smi))


def test_scan_poses_substrate_side_angle(tmp_path):
    """--angle-ligand-index: Asp OD2 ... C-Cl with the vertex on the substrate."""
    from pairzyme.pose_select import scan_poses

    rec = tmp_path / "rec.pdb"
    rec.write_text("ATOM      1  OD2 ASP A 124       0.000   0.000   0.000  1.00  0.00           O\n")

    def model(k, rows):
        out = [f"MODEL {k}", "REMARK minimizedAffinity -5.0", "REMARK SMILES ClCCCl",
               "REMARK SMILES IDX 1 1 2 2 3 3 4 4"]
        for i, (el, (x, y, z)) in enumerate(zip(("Cl", "C", "C", "Cl"), rows), start=1):
            out.append(f"HETATM{i:5d} {el:>2}{i:<2} UNL X   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00"
                       f"     0.000 {el}")
        return "\n".join([*out, "ENDMDL"])

    pdbqt = tmp_path / "multipass_seed7.pdbqt"
    pdbqt.write_text(model(1, [(4.8, 0, 0), (3.0, 0, 0), (3.0, 0, 1.5), (3.0, 0, 3.3)]) + "\n"
                     + model(2, [(3.0, 1.8, 0), (3.0, 0, 0), (3.0, 0, 1.5), (3.0, 0, 3.3)]) + "\n")
    rows, _ = scan_poses([str(pdbqt)], rec, "ASP:OD2", "[CX4]Cl", angle_ligand_index=1)
    assert [round(r["angle"]) for r in rows] == [180, 90]
    assert rows[0]["distance"] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="outside"):
        scan_poses([str(pdbqt)], rec, "ASP:OD2", "[CX4]Cl", angle_ligand_index=2)


def _write_poses(folder, smiles, poses):
    """Models as gnina writes them: `poses` holds (affinity, coordinates of the heavy atoms in SMILES order)."""
    symbols = [a.GetSymbol() for a in Chem.MolFromSmiles(smiles).GetAtoms()]
    rows = " ".join(f"{i} {i}" for i in range(1, len(symbols) + 1))
    text = []
    for k, (affinity, xyz) in enumerate(poses, start=1):
        text += [f"MODEL {k}", f"REMARK minimizedAffinity {affinity}", f"REMARK SMILES {smiles}",
                 f"REMARK SMILES IDX {rows}"]
        text += [f"HETATM{i:5d} {el:>2}{i:<2} UNL X   1    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00     0.000 {el}"
                 for i, (el, (x, y, z)) in enumerate(zip(symbols, xyz), start=1)]
        text.append("ENDMDL")
    (folder / "_multipass").mkdir(parents=True)
    path = folder / "_multipass" / "multipass_seed1.pdbqt"
    path.write_text("\n".join(text) + "\n")
    return path


def _measure(points, i, j, k=None):
    """Distance i-j, or the angle i-j-k, from RDKit."""
    from rdkit.Chem import rdMolTransforms
    from rdkit.Geometry import Point3D

    conf = Chem.Conformer(len(points))
    for n, p in enumerate(points):
        conf.SetAtomPosition(n, Point3D(*map(float, p)))
    return (rdMolTransforms.GetBondLength(conf, i, j) if k is None else rdMolTransforms.GetAngleDeg(conf, i, j, k))


def _select(tmp_path, receptor, *args):
    import json

    (tmp_path / "rec.pdb").write_text(receptor)
    out = tmp_path / "sel"
    result = CliRunner().invoke(cli, ["select-pose", "--docked", str(tmp_path), "--receptor", str(tmp_path / "rec.pdb"),
                                      "--out", str(out), *args])
    return result, json.loads((out / "poses.json").read_text()), json.loads((out / "selection.json").read_text())


ASP = ("ATOM      1  CG  ASP A 124      -0.620   1.080   0.000  1.00  0.00           C\n"
       "ATOM      2  OD2 ASP A 124       0.000   0.000   0.000  1.00  0.00           O\nEND\n")
SN2 = ("--receptor-atom", "ASP:OD2", "--ligand-smarts", "[CX4]Cl", "--angle-ligand-index", "1")


def test_distance_and_angle_belong_to_the_atom_that_can_react(tmp_path):
    """1,2-Dichloroethane: C2 (3.40 A) is attacked in line, C3 is closer (3.36 A) but attacked from the side."""
    in_line = [(5.172, 0.186, 0.0), (3.4, 0.0, 0.0), (3.025, -1.468, -0.05), (1.254, -1.655, -0.05)]
    side = [(4.891, 1.543, 0.0), (4.0, 0.0, 0.0), (4.92, -1.139, -0.394), (4.03, -2.682, -0.394)]
    points = [(0, 0, 0), *in_line]
    expected = {1: (_measure(points, 0, 2), _measure(points, 0, 2, 1)), 2: (_measure(points, 0, 3), _measure(points, 0, 3, 4))}
    assert expected[2][0] < expected[1][0] and expected[1][1] > 170 and expected[2][1] < 40
    _write_poses(tmp_path, "ClCCCl", [(-3.0, side), (-5.2, in_line)])
    result, rows, chosen = _select(tmp_path, ASP, *SN2)
    assert result.exit_code == 0, result.output
    assert chosen["chosen"]["mode"] == 2 and chosen["n_kept"] == 1
    assert (rows[1]["distance"], rows[1]["angle"]) == pytest.approx(expected[1], abs=0.05)
    assert {a["smiles_atom"]: (a["distance"], a["angle"]) for a in rows[1]["acceptors"]} == {
        i: pytest.approx(v, abs=0.05) for i, v in expected.items()}


def test_equivalent_acceptors_with_the_angle_at_the_receptor(tmp_path):
    """Methyl transfer from SAM to a carboxylate: the O closer to CE is not the one in line with SD-CE."""
    sam = ("HETATM    1  SD  SAM A 300      -1.800   0.000   0.000  1.00  0.00           S\n"
           "HETATM    2  CE  SAM A 300       0.000   0.000   0.000  1.00  0.00           C\nEND\n")
    acetate = [(3.9, 2.9, 0.3), (2.85, 1.9, 0.1), (1.72, 2.4, -0.1), (3.05, 0.6, 0.1)]     # CH3, C, O, O-
    points = [(-1.8, 0, 0), (0, 0, 0), *acetate]
    near, far = ((_measure(points, 1, k), _measure(points, 0, 1, k)) for k in (4, 5))
    assert near[0] < far[0] < 5 and near[1] < 130 and far[1] > 165
    _write_poses(tmp_path, "CC(=O)[O-]", [(-5.0, acetate)])
    result, rows, _ = _select(tmp_path, sam, "--receptor-atom", "SAM:CE", "--angle-atom", "SAM:SD",
                              "--ligand-smarts", "[OX1,OX1-]~C~[OX1,OX1-]")
    assert result.exit_code == 0, result.output
    assert (rows[0]["distance"], rows[0]["angle"]) == pytest.approx(far, abs=0.05)


def _dichloromethane(distance, angle):
    """C at ``distance`` on x from OD2, with Cl2 at ``angle`` (OD2...C-Cl)."""
    t = np.radians(180 - angle)
    c = np.array([distance, 0.0, 0.0])
    leaving = np.array([np.cos(t), np.sin(t), 0])
    other = np.cos(1.95) * leaving + np.sin(1.95) * np.array([0, 0, 1])      # Cl-C-Cl 112 degrees
    return [tuple(c + 1.77 * leaving), tuple(c), tuple(c + 1.77 * other)]


def test_the_angle_filters_and_the_score_ranks(tmp_path):
    poses = [(-0.4, _dichloromethane(4.95, 174)), (-7.5, _dichloromethane(3.2, 168)),
             (-9.0, _dichloromethane(3.1, 150)), (-7.4, _dichloromethane(4.6, 170)), (-7.9, _dichloromethane(2.3, 172))]
    _write_poses(tmp_path, "ClCCl", poses)
    result, rows, chosen = _select(tmp_path, ASP, *SN2)
    assert result.exit_code == 0, result.output
    # affinity + |d - 3.0|: 1.55, -7.3, (150 deg), -5.8, -7.2
    assert [r["score"] for r in rows] == pytest.approx([1.55, -7.3, -8.9, -5.8, -7.2], abs=0.01)
    assert chosen["chosen"]["mode"] == 2 and chosen["n_kept"] == 4 and chosen["min_angle"] == 165


def test_no_pose_in_line_stops_and_names_the_largest_angle(tmp_path):
    _write_poses(tmp_path, "ClCCl", [(-7.5, _dichloromethane(3.2, 110)), (-7.0, _dichloromethane(3.2, 140))])
    result, _, chosen = _select(tmp_path, ASP, *SN2)
    assert result.exit_code == 1 and chosen["chosen"] is None and "140.0 deg" in result.output
    assert not (tmp_path / "sel" / "complex.pdb").exists()
    result, _, chosen = _select(tmp_path, ASP, *SN2, "--min-angle", "100")
    assert result.exit_code == 0 and chosen["chosen"]["mode"] == 1
