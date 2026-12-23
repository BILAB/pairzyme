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


def test_multipass_reactive_atom_can_be_a_protein_atom(tmp_path):
    from pairzyme.docking.multipass_seed import (
        cofactor_atom_xyz_in_residue,
        cofactor_reactive_xyz,
        resolve_multipass_yaml,
    )
    pdb = tmp_path / "rec.pdb"
    pdb.write_text(
        "ATOM      1  CG  ASP A 124       1.000   2.000   3.000  1.00  0.00           C\n"
        "ATOM      2  OD2 ASP A 124       1.500   2.500   3.500  1.00  0.00           O\n"
        "ATOM      3  OD2 ASP A 260       9.000   9.000   9.000  1.00  0.00           O\n"
    )
    assert cofactor_reactive_xyz(pdb, "ASP", "OD2") is None  # HETATM only by default
    assert cofactor_reactive_xyz(pdb, "ASP", "OD2", 124) == (1.5, 2.5, 3.5)
    assert cofactor_atom_xyz_in_residue(pdb, "ASP", "OD2", "CG", 124) == (1.0, 2.0, 3.0)
    spec = resolve_multipass_yaml({"enabled": True, "cofactor_resname": "ASP",
                                 "cofactor_atom_name": "OD2", "cofactor_resseq": 124})
    assert spec.cofactor_resseq == 124


def test_multipass_acceptor_smarts_is_read():
    from pairzyme.docking.multipass_seed import resolve_multipass_yaml
    spec = resolve_multipass_yaml({"enabled": True, "acceptor_smarts": "[CH2](Cl)[CH2]Cl"})
    assert spec.acceptor_smarts == "[CH2](Cl)[CH2]Cl"
    assert resolve_multipass_yaml({"enabled": True}).acceptor_smarts is None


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
