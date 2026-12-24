"""Known chemical/coordinate controls, without docking or inference."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.validation.structure_check import validate_complex


def complex_pdb(tmp_path, *, elements=("C", "C", "O"),
                xyz=((0., 0., 0.), (1.5, 0., 0.), (2.9, 0., 0.)),
                bonds=((1, 2), (2, 3)), charge=None, receptor=True):
    lines = []
    if receptor:
        lines.append("ATOM    100  CA  ALA A   1      20.000  20.000  20.000  1.00  0.00           C  ")
    for i, (e, (x, y, z)) in enumerate(zip(elements, xyz), start=1):
        q = (charge or {}).get(i, "  ")
        lines.append(f"HETATM{i:5d} {e + str(i):>4} LIG X   2    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {e:>2}{q}")
    lines.extend(f"CONECT{i:5d}{j:5d}" for i, j in bonds)
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def test_ethanol_exact_mapping_and_hash(tmp_path):
    pdb = complex_pdb(tmp_path)
    result = validate_complex(pdb, "[CH3:7][CH2:8][OH:9]")
    assert result.overall_ok
    assert [a["smiles_atom_map_num"] for a in result.atom_mapping] == [7, 8, 9]
    assert [a["pose_serial"] for a in result.atom_mapping] == [1, 2, 3]
    assert result.atom_mapping[2]["pose_xyz"] == [2.9, 0., 0.]
    assert result.atom_mapping[2]["pose_resseq"] == 2
    assert result.provenance["input_sha256"] == hashlib.sha256(pdb.read_bytes()).hexdigest()


@pytest.mark.parametrize("smiles", ["CC", "CCN", "C=CO", "[CH3][CH2][O-]", "C1CO1"])
def test_wrong_chemical_state_rejected(tmp_path, smiles):
    assert not validate_complex(complex_pdb(tmp_path), smiles).overall_ok


def test_extra_disconnected_carbon_rejected(tmp_path):
    pdb = complex_pdb(tmp_path, elements=("C", "C", "O", "C"),
                      xyz=((0, 0, 0), (1.5, 0, 0), (2.9, 0, 0), (10, 0, 0)))
    assert not validate_complex(pdb, "CCO").overall_ok


def test_missing_conect_not_inferred_from_coordinates(tmp_path):
    pdb = complex_pdb(tmp_path, bonds=())
    result = validate_complex(pdb, "CCO")
    assert not result.overall_ok
    assert not result.atom_mapping


def test_stretched_and_clashing_coordinates_rejected(tmp_path):
    stretched = complex_pdb(tmp_path, xyz=((0, 0, 0), (4, 0, 0), (5.4, 0, 0)))
    result = validate_complex(stretched, "CCO")
    assert not result.overall_ok
    assert next(c for c in result.checks if c.name == "bond_length").details["defects"][0]["distance_aa"] == 4.
    clash = complex_pdb(tmp_path, xyz=((20, 20, 20), (21.5, 20, 20), (22.9, 20, 20)))
    assert not validate_complex(clash, "CCO").overall_ok


def test_overvalent_carbon_not_tolerated(tmp_path):
    pdb = complex_pdb(tmp_path, elements=("C",) * 6,
                      xyz=((0,0,0), (1.5,0,0), (-1.5,0,0), (0,1.5,0), (0,-1.5,0), (0,0,1.5)),
                      bonds=((1,2), (1,3), (1,4), (1,5), (1,6)))
    result = validate_complex(pdb, "CC(C)(C)C")
    assert not result.overall_ok
    assert next(c for c in result.checks if c.name == "chemistry").ok is False


def test_charge_and_no_receptor_controls(tmp_path):
    charged = complex_pdb(tmp_path, elements=("N",), xyz=((0,0,0),), bonds=(), charge={1: "1+"})
    assert validate_complex(charged, "[NH4+]").overall_ok
    assert not validate_complex(charged, "N").overall_ok
    assert not validate_complex(complex_pdb(tmp_path, receptor=False), "CCO").overall_ok


def test_3d_chirality_control(tmp_path):
    # Unique substituents on a tetrahedral center; reflection reverses its
    # handedness while preserving every bond length and connectivity.
    corners = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    lengths = (1.36, 1.77, 1.94, 1.47)      # C-F, C-Cl, C-Br, C-N
    xyz = ((0, 0, 0), *(tuple(c * d / 3 ** .5 for c in corner) for corner, d in zip(corners, lengths)))
    pdb = complex_pdb(tmp_path, elements=("C", "F", "Cl", "Br", "N"),
                      xyz=xyz, bonds=((1,2), (1,3), (1,4), (1,5)))
    a = validate_complex(pdb, "N[C@](F)(Cl)Br")
    b = validate_complex(pdb, "N[C@@](F)(Cl)Br")
    assert a.overall_ok != b.overall_ok
    reflected = complex_pdb(tmp_path, elements=("C", "F", "Cl", "Br", "N"),
                            xyz=tuple((-x,y,z) for x,y,z in xyz),
                            bonds=((1,2), (1,3), (1,4), (1,5)))
    assert validate_complex(reflected, "N[C@](F)(Cl)Br").overall_ok == b.overall_ok


def test_double_bond_and_ring_positive_controls(tmp_path):
    ethene = complex_pdb(tmp_path, elements=("C", "C"), xyz=((0,0,0), (1.34,0,0)),
                         bonds=((1,2), (1,2)))
    assert validate_complex(ethene, "C=C").overall_ok
    assert not validate_complex(ethene, "CC").overall_ok
    # Regular hexagon, side length 1.4 A; exact alternating double bonds.
    benzene = complex_pdb(tmp_path, elements=("C",)*6,
                          xyz=((1.4,0,0), (.7,1.212,0), (-.7,1.212,0),
                               (-1.4,0,0), (-.7,-1.212,0), (.7,-1.212,0)),
                          bonds=((1,2),(1,2),(2,3),(3,4),(3,4),(4,5),(5,6),(5,6),(6,1)))
    assert validate_complex(benzene, "c1ccccc1").overall_ok


def test_duplicate_model_and_altloc_fail_explicitly(tmp_path):
    pdb = complex_pdb(tmp_path)
    original = pdb.read_text()
    pdb.write_text("MODEL        1\n" + original + "MODEL        2\n" + original)
    with pytest.raises(ValueError, match="single model"):
        validate_complex(pdb, "CCO")
    lines = original.splitlines()
    lines[1] = lines[1][:16] + "A" + lines[1][17:]
    pdb.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="alternate"):
        validate_complex(pdb, "CCO")


def test_cli_handoff_rejected_and_preserves_source(tmp_path):
    pdb = complex_pdb(tmp_path)
    raw = pdb.read_bytes()
    runner = CliRunner()
    out = tmp_path / "bundle"
    result = runner.invoke(cli, ["handoff", "--complex-pdb", str(pdb), "--smiles", "CC",
                                 "--source", str(pdb), "--out", str(out)])
    assert result.exit_code == 1, result.output
    manifest = json.loads((out / "handoff.json").read_text())
    assert manifest["status"] == "rejected"
    assert (out / "candidate.pdb").read_bytes() == raw == pdb.read_bytes()
    again = runner.invoke(cli, ["handoff", "--complex-pdb", str(pdb), "--smiles", "CCO", "--out", str(out)])
    assert again.exit_code == 1
    assert "refusing populated" in again.output


def test_handoff_positive_hashes(tmp_path):
    from pairzyme.handoff import prepare_handoff

    out = tmp_path / "bundle"
    result = prepare_handoff(complex_pdb(tmp_path), "CCO", out)
    assert result["status"] == "candidate_for_review"
    for name, expected in result["files_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == expected
    assert len(json.loads((out / "atom_mapping.json").read_text())) == 3


def test_nac_partner_can_be_a_protein_residue(tmp_path):
    pdb = complex_pdb(tmp_path)
    lines = pdb.read_text().splitlines()
    lines[1:1] = [
        "ATOM    101  OD2 ASP A 124       3.900   3.000   0.000  1.00  0.00           O  ",
        "ATOM    102  OD2 ASP A 260      20.000  25.000  20.000  1.00  0.00           O  ",
    ]
    pdb.write_text("\n".join(lines) + "\n")
    nac = lambda r: next(c for c in r.checks if c.name == "nac_distance")  # noqa: E731
    ambiguous = validate_complex(pdb, "CCO", cofactor_resname="ASP", cofactor_atom_name="OD2")
    assert not nac(ambiguous).ok and nac(ambiguous).details["n_matches"] == 2
    res = validate_complex(pdb, "CCO", cofactor_resname="ASP", cofactor_atom_name="OD2",
                           cofactor_resseq=124, cofactor_chain="A")
    assert nac(res).ok and nac(res).details["closest_3_aa"][0] == pytest.approx(3.162, abs=1e-3)
    assert nac(res).details["cofactor"] == "ASP A:124@OD2"
    assert res.provenance["cofactor_resseq"] == 124


def _hydrogenated(smiles, order=None):
    """A conformer from RDKit as PDB text without bonds; `order` shuffles the atoms."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=5) == 0
    AllChem.UFFOptimizeMolecule(mol)
    if order is not None:
        mol = Chem.RenumberAtoms(mol, np.random.default_rng(order).permutation(mol.GetNumAtoms()).tolist())
    lines, count = ["ATOM      1  CA  ALA A   1      30.000  30.000  30.000  1.00  0.00           C"], {}
    for i, (atom, p) in enumerate(zip(mol.GetAtoms(), mol.GetConformer().GetPositions()), start=2):
        el = atom.GetSymbol().upper()
        count[el] = count.get(el, 0) + 1
        lines.append(f"HETATM{i:5d} {el + str(count[el]):<4s} LIG X   1    {p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                     f"  1.00  0.00          {el:>2s}")
    return "\n".join([*lines, "END"]) + "\n"


def _with_smiles_bonds(tmp_path, smiles, order=None):
    from pairzyme.ligand_conect import add_ligand_conect

    source, out = tmp_path / "plain.pdb", tmp_path / "bonds.pdb"
    source.write_text(_hydrogenated(smiles, order))
    add_ligand_conect(source, out, [f"LIG:{smiles}"])
    return out


@pytest.mark.parametrize("smiles", ["CCS", "CSSC", "CCI", "COP(=O)([O-])SC", "[SiH3]c1ccccc1", "C[SeH]", "CP", "CB(O)O"])
def test_long_bonds_of_heavier_elements_are_accepted(tmp_path, smiles):
    """The geometry is the UFF minimum of RDKit."""
    result = validate_complex(_with_smiles_bonds(tmp_path, smiles), smiles)
    assert result.overall_ok, [c for c in result.checks if not c.ok]


@pytest.mark.parametrize("smiles, moved, distance", [
    ("CSSC", "S2", 2.6), ("CCI", "I1", 2.7), ("CCS", "S1", 2.2), ("CC", "C2", 1.95), ("CO", "O1", 1.0)])
def test_stretched_and_compressed_bonds_are_rejected_for_every_element(tmp_path, smiles, moved, distance):
    """The atom and all atoms behind it are moved along the bond, so that one bond has a wrong length."""
    path = _with_smiles_bonds(tmp_path, smiles)
    lines = path.read_text().splitlines()
    rows = {ln[12:16].strip(): i for i, ln in enumerate(lines) if ln.startswith("HETATM")}
    xyz = {n: np.array([float(lines[i][k:k + 8]) for k in (30, 38, 46)]) for n, i in rows.items()}
    partner = min((n for n in xyz if n != moved and not n.startswith("H")),
                  key=lambda n: np.linalg.norm(xyz[n] - xyz[moved]))
    axis = (xyz[moved] - xyz[partner]) / np.linalg.norm(xyz[moved] - xyz[partner])
    shift = axis * (distance - np.linalg.norm(xyz[moved] - xyz[partner]))
    for name, i in rows.items():
        if np.linalg.norm(xyz[name] - xyz[moved]) < np.linalg.norm(xyz[name] - xyz[partner]):
            lines[i] = lines[i][:30] + "".join(f"{v:8.3f}" for v in xyz[name] + shift) + lines[i][54:]
    path.write_text("\n".join(lines) + "\n")
    result = validate_complex(path, smiles)
    (check,) = [c for c in result.checks if c.name == "bond_length"]
    assert not check.ok and [d["distance_aa"] for d in check.details["defects"]] == [pytest.approx(distance, abs=0.002)]


@pytest.mark.parametrize("smiles", ["c1c[nH]cn1", "c1ccc2[nH]cnc2c1", "c1cn[nH]c1"])
def test_ring_with_n_and_nh_passes_in_any_atom_order(tmp_path, smiles):
    for order in range(1, 7):
        result = validate_complex(_with_smiles_bonds(tmp_path, smiles, order), smiles)
        assert result.overall_ok, (order, [c for c in result.checks if not c.ok])
        lines = {int(ln[6:11]): ln for ln in (tmp_path / "bonds.pdb").read_text().splitlines() if ln.startswith("HETATM")}
        hydrogens = [ln for ln in lines.values() if ln[76:78] == " H"]
        for row in result.atom_mapping:      # H within bonding distance of the atom, from the coordinates
            near = sum(math.dist(row["pose_xyz"], [float(h[k:k + 8]) for k in (30, 38, 46)]) < 1.25 for h in hydrogens)
            assert near == Chem.MolFromSmiles(smiles).GetAtomWithIdx(row["smiles_atom_idx"]).GetTotalNumHs()
