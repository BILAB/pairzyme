"""Exact atom correspondence for diagnostic geometry and pose-pool ranking."""

import json
from pathlib import Path

from click.testing import CliRunner
import numpy as np
import pytest

from enzyrxpair.cli import cli
from enzyrxpair.pair_selection.emit import write_pair
from enzyrxpair.pair_selection.enumerate import PoseRecord, _read_heavy_ligand_xyz, iter_pose_pool
from enzyrxpair.pair_selection.score import pair_score, _kabsch_transform

ROT = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
TRANS = np.array([10., -3., 5.])


def atom(serial, name, resname, chain, resseq, xyz, element="C", charge="", alt=" ", ins=" ", record="HETATM"):
    x, y, z = xyz
    return (f"{record:6}{serial:5d} {name:>4}{alt}{resname:3} {chain}{resseq:4d}{ins}   "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {element:>2}{charge:2}\n")


def pose(path, state, chain="X"):
    # Deliberately stale, incorrect cached arrays must never decide identities.
    return PoseRecord(path, path, state, "af3", 0, "multiseed", 1,
                      np.full((3, 3), -999. if state == "R" else 999.), chain)


def atom_lines(path):
    return [line for line in path.read_text().splitlines(keepends=True) if line.startswith(("ATOM  ", "HETATM"))]


def skeleton(path):
    return [line[:30] + line[54:] if line.startswith(("ATOM  ", "HETATM")) else line
            for line in path.read_bytes().decode().splitlines(keepends=True)]


@pytest.fixture
def identity_pair(tmp_path):
    rng = np.random.default_rng(47)
    atoms = [(i, "CA", "ALA", "A", i, xyz, "C", "", " ", " ", "ATOM")
             for i, xyz in enumerate(rng.normal(size=(30, 3)), 1)]
    atoms += [
        (101, "C1", "LIG", "X", 7, (1, 2, 3), "C", "", " ", " ", "HETATM"),
        (102, "O1", "LIG", "X", 7, (3, 2, 3), "O", "", " ", " ", "HETATM"),
        (103, "N1", "LIG", "X", 7, (1, 4, 3), "N", "", " ", " ", "HETATM"),
        (104, "H1", "LIG", "X", 7, (1, 2, 4), "H", "", " ", " ", "HETATM"),
        (105, "D1", "LIG", "X", 7, (1, 2, 5), "D", "", " ", " ", "HETATM"),
        (106, "T1", "LIG", "X", 7, (1, 2, 6), "T", "", " ", " ", "HETATM"),
        (201, "SD", "SAM", "Y", 9, (6, 7, 8), "S", "1+", " ", " ", "HETATM"),
    ]
    rpath, ppath = tmp_path / "r.pdb", tmp_path / "p.pdb"
    rpath.write_text("HEADER    R\n" + "".join(atom(*a) for a in atoms)
                     + "CONECT  101  104\nEND\n")
    p_rows = []
    for a in atoms:
        vals = list(a)
        # Deliberate ligand displacement survives alignment and gives nonzero RMSD.
        target = np.asarray(a[5]) + (np.array([.4, 0., 0.]) if a[0] == 101 else 0.)
        vals[5] = (target - TRANS) @ ROT
        if a[0] == 201:
            vals[2], vals[7] = "SAH", ""
        p_rows.append(atom(*vals))
    # Permute ligand rows and intersperse isotopic hydrogens; retain protein order.
    p_rows[30:36] = [p_rows[i] for i in (35, 32, 34, 30, 33, 31)]
    ppath.write_text("HEADER    P\n" + "".join(p_rows) + "CONECT  101  102  104\nEND\n")
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"bond_changes": [], "mapped_smiles": {"R": "CNO", "P": "CNO"}}))
    return pose(rpath, "R"), pose(ppath, "P"), mapping


def export(r, p, out):
    return write_pair(r, p, rotation=ROT, translation=TRANS, out_dir=out)


def test_identity_mapped_diagnostic_is_separate_and_keeps_native_product(identity_pair, tmp_path):
    r, p, _ = identity_pair
    sources = {path: path.read_bytes() for path in (r.complex_pdb, p.complex_pdb)}
    out = tmp_path / "out"
    r_out, p_out = export(r, p, out)
    diag_r, diag_p = out / "R_diagnostic.pdb", out / "P_diagnostic.pdb"
    assert r_out.read_bytes() == diag_r.read_bytes() == sources[r.complex_pdb]
    assert skeleton(p_out) == skeleton(p.complex_pdb)
    assert skeleton(diag_p) == skeleton(r.complex_pdb)
    assert "SAH" in p_out.read_text() and "SAM" in diag_p.read_text()
    assert "CONECT  101  102  104" in p_out.read_text()
    assert "CONECT  101  104" in diag_p.read_text()
    native_p = {line[6:11]: line for line in atom_lines(p.complex_pdb)}
    for row in atom_lines(diag_p):
        # Independent serial lookup in the fixture, never the implementation's key helper.
        source = native_p[row[6:11]]
        expected = ROT @ [float(source[i:i + 8]) for i in (30, 38, 46)] + TRANS
        np.testing.assert_allclose([float(row[i:i + 8]) for i in (30, 38, 46)], expected, atol=.00051)
    meta = json.loads((out / "common_topology_diagnostic.json").read_text())
    assert meta["status"] == "emitted" and meta["n_atoms"] == 37
    assert meta["accepted_for_md"] is False
    assert meta["product_chemistry"] == {"status": "unassessed", "accepted_for_md": False}
    assert all(path.read_bytes() == content for path, content in sources.items())


def test_ranking_invariant_to_ligand_protein_row_permutation_and_interspersed_h(identity_pair):
    r, p, mapping = identity_pair
    # A name-based reactive score, with nonzero default weights and unchanged targets.
    data = json.loads(mapping.read_text())
    data["bond_changes_named"] = [{"atoms": [{"resname": "LIG", "name": "C1"},
                                              {"resname": "LIG", "name": "O1"}], "kind": "forming"}]
    mapping.write_text(json.dumps(data))
    before = pair_score(r, p, mapping)
    rows = p.complex_pdb.read_text().splitlines(keepends=True)
    p.complex_pdb.write_text("".join([rows[0]] + list(reversed(rows[1:-2])) + rows[-2:]))
    after = pair_score(r, p, mapping)
    assert before.rmsd == pytest.approx(.4 / np.sqrt(3), abs=.001)
    assert after.rmsd == pytest.approx(before.rmsd, abs=1e-12)
    assert after.react_deviation == pytest.approx(before.react_deviation, abs=1e-12)
    assert after.total == pytest.approx(before.total, abs=1e-12)
    np.testing.assert_allclose(after.rotation, before.rotation, atol=1e-12)
    assert _read_heavy_ligand_xyz(p.complex_pdb).shape == (3, 3)


def test_identity_kabsch_matches_existing_numerical_method(identity_pair):
    from enzyrxpair.docking.receptor_align import align_protein_backbone

    r, p, _ = identity_pair
    expected_rotation, expected_translation, _rmsd = align_protein_backbone(p.receptor_pdb, r.receptor_pdb)
    rotation, translation = _kabsch_transform(r.receptor_pdb, p.receptor_pdb)
    np.testing.assert_allclose(rotation, expected_rotation, atol=1e-12)
    np.testing.assert_allclose(translation, expected_translation, atol=1e-12)


def test_diagnostic_distinguishes_altloc_insertion_and_isotope(identity_pair, tmp_path):
    r, p, _ = identity_pair
    additions = [
        atom(301, "C1", "LIG", "X", 7, (8, 1, 2), alt="A"),
        atom(302, "C1", "LIG", "X", 7, (9, 2, 3), ins="A"),
        atom(303, "C1", "LIG", "Q", 7, (10, 3, 4)),
    ]
    r.complex_pdb.write_text(r.complex_pdb.read_text().replace("END\n", "".join(additions) + "END\n"))
    product_rows = []
    for line in reversed(additions):
        xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
        px, py, pz = (np.array(xyz) - TRANS) @ ROT
        product_rows.append(line[:30] + f"{px:8.3f}{py:8.3f}{pz:8.3f}" + line[54:])
    p.complex_pdb.write_text(p.complex_pdb.read_text().replace("END\n", "".join(product_rows) + "END\n"))
    out = tmp_path / "out"
    export(r, p, out)
    rows = {int(line[6:11]): line for line in atom_lines(out / "P_diagnostic.pdb")}
    for source in additions:
        actual = rows[int(source[6:11])]
        assert actual[12:30] == source[12:30]
        np.testing.assert_allclose([float(actual[i:i + 8]) for i in (30, 38, 46)],
                                   [float(source[i:i + 8]) for i in (30, 38, 46)])


@pytest.mark.parametrize("defect,reason", [
    ("duplicate", "duplicated/ambiguous"), ("blank_name", "missing/invalid"),
    ("blank_element", "missing/invalid"), ("missing", "atom-count mismatch"),
    ("additional", "atom-count mismatch"), ("renamed", "missing or element/isotope"),
    ("element", "element/isotope"), ("isotope", "element/isotope"),
    ("chain", "missing or element/isotope"), ("residue", "missing or element/isotope"),
    ("insertion", "missing or element/isotope"), ("altloc", "missing or element/isotope"),
])
def test_diagnostic_omission_preserves_native_and_archives_stale(identity_pair, tmp_path, defect, reason):
    r, p, _ = identity_pair
    out = tmp_path / "out"
    export(r, p, out)
    old = {n: (out / n).read_bytes() for n in ("R_diagnostic.pdb", "P_diagnostic.pdb", "common_topology_diagnostic.json")}
    text = p.complex_pdb.read_text()
    rows = text.splitlines(keepends=True)
    target = next(i for i, line in enumerate(rows) if line.startswith("HETATM  101"))
    line = rows[target]
    if defect == "duplicate":
        rows.insert(target, line[:6] + "  999" + line[11:])
    elif defect == "missing":
        rows.pop(target)
    elif defect == "additional":
        rows.insert(target, atom(999, "O2", "BYO", "Z", 8, (2, 3, 4), "O"))
    else:
        start, stop, value = {
            "blank_name": (12, 16, "    "), "blank_element": (76, 78, "  "),
            "renamed": (12, 16, "  C9"), "element": (76, 78, " O"),
            "isotope": (76, 78, " D"), "chain": (21, 22, "Q"),
            "residue": (22, 26, "   8"), "insertion": (26, 27, "A"),
            "altloc": (16, 17, "B"),
        }[defect]
        if defect == "isotope":
            target = next(i for i, row in enumerate(rows) if row.startswith("HETATM  104"))
            line = rows[target]
        rows[target] = line[:start] + value + line[stop:]
    p.complex_pdb.write_text("".join(rows))
    source = p.complex_pdb.read_bytes()
    r_out, p_out = export(r, p, out)
    assert p.complex_pdb.read_bytes() == source
    assert r_out.read_bytes() == r.complex_pdb.read_bytes()
    assert skeleton(p_out) == skeleton(p.complex_pdb)
    assert not (out / "R_diagnostic.pdb").exists()
    assert not (out / "P_diagnostic.pdb").exists()
    current = json.loads((out / "common_topology_diagnostic.json").read_text())
    assert current["status"] == "not_emitted" and reason in current["reason"]
    archives = list(out.glob("diagnostic_previous_*"))
    assert len(archives) == 1
    assert {n: (archives[0] / n).read_bytes() for n in old} == old


@pytest.mark.parametrize("defect,reason", [
    ("duplicate", "duplicated/ambiguous"), ("missing", "atom-count mismatch"),
    ("renamed", "missing or element/isotope"), ("element", "element/isotope"),
    ("blank_element", "missing/invalid"),
])
def test_ranking_fails_explicitly_for_unverified_full_ligand_correspondence(identity_pair, defect, reason):
    r, p, mapping = identity_pair
    rows = p.complex_pdb.read_text().splitlines(keepends=True)
    idx = next(i for i, line in enumerate(rows) if line.startswith("HETATM  101"))
    line = rows[idx]
    if defect == "duplicate":
        rows.insert(idx, line[:6] + "  999" + line[11:])
    elif defect == "missing":
        rows.pop(idx)
    elif defect == "renamed":
        rows[idx] = line[:12] + "  C9" + line[16:]
    else:
        rows[idx] = line[:76] + (" O" if defect == "element" else "  ") + line[78:]
    p.complex_pdb.write_text("".join(rows))
    with pytest.raises(ValueError, match=reason):
        pair_score(r, p, mapping)


def test_numeric_aam_does_not_establish_pdb_row_correspondence(identity_pair):
    r, p, mapping = identity_pair
    mapping.write_text(json.dumps({"mapped_smiles": {"R": "[CH3:1][OH:2]", "P": "[CH3:1][OH:2]"},
                                  "bond_changes": [{"map_i": 1, "map_j": 2, "kind": "forming"}]}))
    with pytest.raises(ValueError, match="AAM reactive indices lack authoritative PDB atom-name bindings"):
        pair_score(r, p, mapping)


@pytest.mark.parametrize("duplicate", [False, True])
def test_named_reactive_selectors_require_unique_complete_identity(identity_pair, duplicate):
    r, p, mapping = identity_pair
    if duplicate:
        p.complex_pdb.write_text(p.complex_pdb.read_text().replace(
            "END\n", atom(999, "C1", "LIG", "Q", 9, (3, 4, 5)) + "END\n"))
    pairs = [(("LIG", "C1" if duplicate else "absent"), ("LIG", "O1"))]
    with pytest.raises(ValueError, match="reactive atom .* matches; require one unique"):
        pair_score(r, p, mapping, atom_pairs=pairs)


def test_custom_ligand_chain_is_preserved_in_enumeration_and_scoring(identity_pair, tmp_path):
    r, p, mapping = identity_pair
    docked = tmp_path / "docked"
    for record in (r, p):
        directory = docked / "af3" / "recv00" / record.state / "multiseed"
        directory.mkdir(parents=True)
        text = "".join(line[:21] + "Q" + line[22:] if line.startswith("HETATM") and line[21:22] == "X" else line
                       for line in record.complex_pdb.read_text().splitlines(keepends=True))
        (directory / "complex_top1.pdb").write_text(text)
        (directory / "receptor.pdb").write_text(text)
    rr = list(iter_pose_pool(docked, "R", ligand_chain="Q"))[0]
    pp = list(iter_pose_pool(docked, "P", ligand_chain="Q"))[0]
    assert rr.ligand_chain == pp.ligand_chain == "Q"
    assert pair_score(rr, pp, mapping).rmsd == pytest.approx(.4 / np.sqrt(3), abs=.001)


def test_hydrogen_count_change_only_omits_full_diagnostic(identity_pair, tmp_path):
    r, p, mapping = identity_pair
    before = pair_score(r, p, mapping)
    p.complex_pdb.write_text("".join(line for line in p.complex_pdb.read_text().splitlines(keepends=True)
                                   if not line.startswith("HETATM  104")))
    after = pair_score(r, p, mapping)
    assert before.rmsd == after.rmsd
    export(r, p, tmp_path / "out")
    meta = json.loads((tmp_path / "out/common_topology_diagnostic.json").read_text())
    assert meta["status"] == "not_emitted" and "atom-count mismatch" in meta["reason"]


def test_pair_search_real_ranking_and_diagnostic_metadata(identity_pair, tmp_path):
    r, p, mapping = identity_pair
    docked, out = tmp_path / "docked", tmp_path / "pairs"
    for record in (r, p):
        directory = docked / "af3" / "recv00" / record.state / "multiseed"
        directory.mkdir(parents=True)
        (directory / "complex_top1.pdb").write_bytes(record.complex_pdb.read_bytes())
        (directory / "receptor.pdb").write_bytes(record.complex_pdb.read_bytes())
        if record.state == "P":
            # Worse second candidate: shift all heavy ligand atoms by 2 A in x.
            rows = []
            for line in record.complex_pdb.read_text().splitlines(keepends=True):
                if line.startswith("HETATM") and line[21:22] == "X":
                    line = line[:30] + f"{float(line[30:38]) + 2.:8.3f}" + line[38:]
                rows.append(line)
            (directory / "complex_top2.pdb").write_text("".join(rows))
    args = ["pair-search", "--docked-dir", str(docked), "--map-json", str(mapping), "--out", str(out)]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    first = json.loads((out / "summary.json").read_text())
    assert first["n_pairs_scored"] == 2
    assert [m["p"]["pose_idx"] for m in first["pairs"]] == [1, 2]
    meta = first["pairs"][0]["export"]["common_topology_diagnostic"]
    assert meta["status"] == "emitted" and meta["accepted_for_md"] is False
    assert Path(meta["p_pdb"]).name == "P_diagnostic.pdb"
    assert first["pairs"][0]["export"]["product_chemistry"]["accepted_for_md"] is False
    for path in docked.glob("**/P/*/complex_top*.pdb"):
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join([lines[0]] + list(reversed(lines[1:-2])) + lines[-2:]))
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    second = json.loads((out / "summary.json").read_text())
    assert [m["score_total"] for m in second["pairs"]] == [m["score_total"] for m in first["pairs"]]
    assert [m["p"]["pose_idx"] for m in second["pairs"]] == [1, 2]
    assert second["weights"] == first["weights"] and second["targets"] == first["targets"]


def test_affected_help_removes_private_anecdote_and_validation_claim():
    for command in ("build", "pair-search"):
        result = CliRunner().invoke(cli, [command, "--help"])
        assert result.exit_code == 0
        assert "4-7" not in result.output and "reaction-validated" not in result.output
    help_text = CliRunner().invoke(cli, ["pair-search", "--help"]).output
    assert "diagnostic" in help_text and "native P" in help_text
