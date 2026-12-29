"""Paths of least motion: the states, the exact choice, and the run from candidates to files."""
import itertools
import json
from pathlib import Path

import gemmi
import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from rdkit import Chem
from rdkit.Chem import AllChem

from pairzyme.cli import cli
from pairzyme.cofold.reaction import DefinitionError, Reaction, read_model
from pairzyme.docking import pull
from pairzyme.paths.definition import ReactionPath
from pairzyme.paths.run import _same_hand, _State, find_paths, summary
from pairzyme.paths.select import Layer, least_motion

from .test_cofold import ALA, MECL, cache  # noqa: F401  (a fixture)

PRODUCT = "[CH3:11][NH2+:1][C@@H:2]([CH3:3])[C:4](=[O:5])[O-:6]"
R = {"substrate": "S", "ligands": [{"key": "S", "smiles": ALA}, {"key": "D", "smiles": MECL}],
     "contacts": [{"type": "form", "a": "S@1", "b": "D@11"}],
     "angles": [{"type": "inline", "a": "S@1", "b": "D@11", "c": "D@12"}]}
P = {"substrate": "S", "ligands": [{"key": "S", "smiles": PRODUCT}, {"key": "D", "smiles": "[Cl-:12]"}],
     "contacts": [{"type": "form", "a": "D@12", "b": "S@11"}],
     "angles": [{"type": "inline", "a": "D@12", "b": "S@11", "c": "S@1"}]}


def definition(**changes):
    data = {"case": "sn2", "proteins": [{"key": "A", "sequence": "GASH", "first_residue": 101, "msa": "empty"}],
            "states": {"R": R, "P": P}}
    data.update(changes)
    return data


def alanine():
    """Alanine with N at the origin and the rest on the side of -x."""
    m = Chem.AddHs(Chem.MolFromSmiles(ALA))
    AllChem.EmbedMolecule(m, randomSeed=3)
    xyz = m.GetConformer().GetPositions()[:6]
    xyz = xyz - xyz[0]
    axis = -xyz.mean(0) / np.linalg.norm(xyz.mean(0))
    turn = np.linalg.svd(np.vstack([axis, np.zeros((2, 3))]))[2]
    turn[0] *= np.sign(turn[0] @ axis)
    turn[2] *= np.sign(np.linalg.det(turn))
    return {str(k + 1): x for k, x in enumerate(xyz @ turn.T)}


def places(state, at=(0.0, 0.0, 0.0), reach=3.2):
    """Atoms by map number, ready to react, with the nitrogen at ``at``."""
    x = alanine()
    x["11"] = np.array([reach if state == "R" else 1.47, 0, 0])
    x["12"] = x["11"] + [1.78 if state == "R" else reach, 0, 0]
    return {k: v + np.array(at) for k, v in x.items()}


def write(rx, path, atoms, turn=np.eye(3), shift=0.0, confidence=0.5):
    """An mmCIF file as Boltz-2 writes it, in a frame of its own."""
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))

    def add(chain, resname, number, rows):
        if chain not in [c.name for c in st[0]]:
            st[0].add_chain(gemmi.Chain(chain))
        r = gemmi.Residue()
        r.name, r.seqid = resname, gemmi.SeqId(number, " ")
        for name, element, x in rows:
            a = gemmi.Atom()
            a.name, a.element, a.pos = name, gemmi.Element(element), gemmi.Position(*(turn @ np.asarray(x, float) + shift))
            r.add_atom(a)
        st[0][chain].add_residue(r)
    for k, (key, p) in enumerate(rx.proteins.items()):
        for i, one in enumerate(p["sequence"], 1):
            o = np.array([4.0 * i - 9.0, 12.0 + 30.0 * k, 2.0 * ((i - 1) % 2) + 0.7 * i])
            add(rx.protein_chain[key], gemmi.expand_one_letter(one, gemmi.ResidueKind.AA), i,
                [("N", "N", o), ("CA", "C", o + [1.45, 0, 0]), ("C", "C", o + [2.0, 1.4, 0]), ("O", "O", o + [1.3, 2.4, 0])])
    for key, lig in rx.ligands.items():
        add(rx.ligand_chain[key], f"LIG{key}", 1,
            [(name, lig.mol.GetAtomWithIdx(lig.names.index(name)).GetSymbol(), atoms[n]) for n, name in lig.numbers.items()])
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    path.with_name(f"confidence_{path.stem}.json").write_text(json.dumps({"confidence_score": confidence}))
    return path


TILT = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])


def runs(cache, tmp_path, boltz, docked, data=None, **kwargs):  # noqa: F811
    """`find_paths` with given places of the nitrogen instead of Boltz-2 and gnina. States differ in their frames.

    A pair of places is that of the substrate and that of the other molecule."""
    (tmp_path / "definition.yaml").write_text(yaml.safe_dump(data or definition(), sort_keys=False))
    calls = []

    def state(rx):
        return rx.case.rsplit("-", 1)[1]

    def predict(document, folder, seed, samples, *, restrained, **_):
        assert restrained and samples == 1
        name = document.parent.name
        rx = ReactionPath(data or definition(), cache / "mols").states[name]
        turn, shift = (TILT, 7.0) if name == "P" else (np.eye(3), 0.0)
        at = boltz[name][seed]
        one, other = at if isinstance(at[0], tuple) else (at, at)
        atoms = {n: places(name, one if n in rx.ligands["S"].numbers else other)[n] for n in places(name)}
        return [write(rx, folder / "m_model_0.cif", atoms, turn, shift, 0.9 - 0.1 * seed)]

    def dock(rx, model, folder, *, seeds, **_):
        name, lig = state(rx), rx.ligands["S"]
        calls.append((name, folder.name, tuple(seeds)))
        turn, shift = (TILT, 7.0) if name == "P" else (np.eye(3), 0.0)
        return [{"xyz": {lig.numbers[n]: turn @ x + shift for n, x in places(name, at).items() if n in lig.numbers},
                 "score": -5.0, "pull": False, "seed": seeds[0]} for at in docked[name]] if folder.name == "dock0" else []
    kwargs.setdefault("seeds", tuple(range(len(boltz["R"]))))
    result = find_paths(tmp_path / "definition.yaml", tmp_path / "out", python="python", cache=cache, predict_fn=predict,
                        dock_fn=dock, **kwargs)
    return result, calls


# ---- definition


@pytest.mark.parametrize("changes, text", [
    ({"wrong": 1}, "unknown key"),
    ({"states": {"R": R}}, "at least two states"),
    ({"states": {"R": R, "P 1": P}}, "letters and digits"),
    ({"states": {"R": R, "P": {**P, "case": "x"}}}, "common to all states"),
    ({"states": {"R": R, "P": {**P, "contacts": [{"type": "form", "a": "D@12", "b": "S@99"}]}}}, "state P: .*no atom 99"),
    ({"states": {"R": R, "P": {**P, "ligands": [{"key": "S", "smiles": PRODUCT.replace("[CH3:3]", "C")}, P["ligands"][1]]}}},
     "needs a map number"),
    ({"states": {"R": R, "P": {**P, "ligands": [{"key": "S", "smiles": "[CH3:11][NH2+:1][C@@H:2]([CH3:5])[C:4](=[O:3])[O-:6]"},
                                               P["ligands"][1]]}}}, "map number 3 is C in R and O in P"),
    ({"steps": [{"from": "P", "to": "R"}]}, "order of the states"),
    ({"states": {1: R, "1": P}}, "two states are called 1"),
    ({"states": {"R": R, "P": None}}, "state P is not a mapping"),
    ({"states": {"R": R, "P": {**P, "bonds": [["S@1", "D@12"]]}}}, "an atom of a ligand and one of a protein"),
    ({"states": {"R": R, "P": {**R, "ligands": [{"key": "S", "smiles": "[CH3:21][NH3+:22]"}, R["ligands"][1]],
                               "contacts": [{"type": "form", "a": "S@22", "b": "D@11"}], "angles": []}}}, "share no map number"),
])
def test_a_wrong_definition_is_refused(cache, changes, text):  # noqa: F811
    with pytest.raises(DefinitionError, match=text):
        ReactionPath(definition(**changes), cache / "mols")


def test_a_group_that_moves_to_the_substrate_is_not_compared(cache):  # noqa: F811
    path = ReactionPath(definition(), cache / "mols")
    assert sorted(path.shared("R", "P")) == ["1", "2", "3", "4", "5", "6"] and path.steps == [("R", "P")]
    assert not path.warnings


def test_a_centre_that_changes_without_reacting_is_reported(cache):  # noqa: F811
    states = {"R": R, "P": R | {"ligands": [{"key": "S", "smiles": ALA.replace("@@", "@")}, R["ligands"][1]]}}
    path = ReactionPath(definition(states=states), cache / "mols")
    assert "configuration of atom(s) 2 differs between R and P" in path.warnings[0]


def test_the_example_of_the_docs_is_valid(cache):  # noqa: F811
    text = (Path(__file__).parents[2] / "docs" / "paths.md").read_text()
    data = yaml.safe_load(text.split("```yaml")[1].split("```")[0])
    data["proteins"][0].update(sequence="S" * 120)
    path = ReactionPath(data, cache / "mols")
    assert list(path.states) == ["R", "IM", "P"] and path.warnings == []
    assert len(path.shared("R", "IM")) == len(path.shared("IM", "P")) == 13
    assert pull.substrate_bond(path.states["IM"]) and not pull.substrate_bond(path.states["R"])


# ---- choice


def _brute(layers, limit, apart, keep):
    """All combinations of candidates and of ways to read their equal atoms."""
    def shift(a, b, i, j, p, q):
        there = {n: k for k, n in enumerate(b.numbers)}
        return np.sqrt(np.mean([((a.xyz[i][p[k]] - b.xyz[j][q[there[n]]]) ** 2).sum() for k, n in enumerate(a.numbers) if n in there]))

    def near(k, i, j):
        x = layers[k]
        return min(np.sqrt(((x.xyz[i] - x.xyz[j][list(q)]) ** 2).sum(1).mean()) for q in x.same) < apart
    rows = []
    for c in itertools.product(*(range(len(x.xyz)) for x in layers)):
        totals = []
        for r in itertools.product(*(x.same for x in layers)):
            s = [shift(layers[k], layers[k + 1], c[k], c[k + 1], r[k], r[k + 1]) for k in range(len(layers) - 1)]
            if max(s) <= limit:
                totals.append(sum(s) + sum(x.cost[i] for x, i in zip(layers, c)))
        if totals:
            rows.append((min(totals), c))
    out = []
    for total, c in sorted(rows):
        if all(any(not near(k, o[k], c[k]) for k in range(len(layers))) for _, o in out):
            out.append((total, c))
    return out[:keep]


@pytest.mark.parametrize("states, candidates", [(2, 12), (3, 5), (4, 4)])
@pytest.mark.parametrize("seed", range(5))
def test_the_choice_is_that_of_all_combinations(seed, states, candidates):
    """Also the runners-up, each of which has to differ from every better one."""
    rng, layers = np.random.default_rng(seed), []
    for k in range(states):
        base = rng.normal(0, 1.0, (3, 5, 3))
        xyz = np.array([base[rng.integers(3)] + rng.normal(0, 0.5, (5, 3)) for _ in range(candidates)])
        same = [(0, 1, 2, 3, 4), (0, 1, 2, 4, 3) if k < 2 else (0, 2, 1, 3, 4)]
        layers.append(Layer([str(i) for i in range(k, k + 5)], xyz, same, rng.choice([0, 0.25], candidates)))
    got = [(round(p.total, 6), tuple(p.members)) for p in least_motion(layers, limit=3.0, apart=1.2, keep=8)]
    assert got == [(round(t, 6), c) for t, c in _brute(layers, 3.0, 1.2, 8)] and got


def test_a_middle_state_is_read_in_one_way():
    """The two ends of the middle state cannot change places between the steps."""
    ends = np.array([[[0.0, 0, 0], [2, 0, 0]]])
    turned = ends[:, ::-1]
    free = [(0, 1), (1, 0)]
    layers = [Layer(["1", "2"], ends, [(0, 1)], np.zeros(1)), Layer(["1", "2"], ends, free, np.zeros(1)),
              Layer(["1", "2"], turned, [(0, 1)], np.zeros(1))]
    assert least_motion(layers, limit=3.0, apart=1.0, keep=1)[0].total == pytest.approx(2.0)


def test_steps_beyond_the_limit_give_no_path():
    x = np.zeros((1, 3, 3))
    layers = [Layer(list("123"), x, [(0, 1, 2)], np.zeros(1)), Layer(list("123"), x + 2.0, [(0, 1, 2)], np.zeros(1))]
    assert least_motion(layers, limit=3.0, apart=1.0, keep=3) == []
    assert least_motion([layers[0], Layer(list("123"), x[:0], [(0, 1, 2)], np.zeros(0))], limit=3.0, apart=1.0, keep=3) == []


# ---- run


def test_the_pair_that_fits_wins_over_the_most_confident_models(cache, tmp_path):  # noqa: F811
    """Boltz-2 puts the substrate of P into another place; a docked pose of P lies where R is."""
    result, calls = runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [((0, -6, 0), (0, 0, 0))]}, {"R": [], "P": [(0.1, 0, 0)]})
    assert result["status"] == "found" and calls == [("R", "dock0", (42, 43)), ("P", "dock0", (42, 43))]
    best = result["paths"][0]
    assert best["states"]["R"]["source"] == "boltz" and best["states"]["P"]["source"] == "docked"
    assert best["shifts_A"]["R-P"] == pytest.approx(0.1, abs=0.01) and best["total_A"] == pytest.approx(0.85, abs=0.01)
    r, p = (gemmi.read_structure(best["states"][n]["pdb"])[0] for n in "RP")          # both in the frame of R
    assert max(a.pos.dist(b.pos) for a, b in zip((x["CA"][0] for x in r["A"]), (x["CA"][0] for x in p["A"]))) < 0.02
    assert [x.seqid.num for x in r["A"]] == [101, 102, 103, 104]
    table = json.loads((tmp_path / "out/path1/components.json").read_text())
    assert set(table) == {"R", "P"} and "path 1: total 0.85 A" in summary(result)


def test_a_model_of_boltz_is_preferred_to_a_pose_that_is_hardly_closer(cache, tmp_path):  # noqa: F811
    places = {"R": [(0, 0, 0)], "P": [(0.2, 0, 0)]}
    result, _ = runs(cache, tmp_path, places, {"R": [], "P": [(0, 0, 0)]})
    assert result["paths"][0]["states"]["P"]["source"] == "boltz"
    result, _ = runs(cache, tmp_path, places, {"R": [], "P": [(0, 0, 0)]}, docked_cost=0.0)
    assert result["paths"][0]["states"]["P"]["source"] == "docked"


def test_the_next_path_passes_through_another_place(cache, tmp_path):  # noqa: F811
    result, _ = runs(cache, tmp_path, {"R": [(0, 0, 0), (0, -6, 0)], "P": [(0, 0.1, 0), (0, -6.3, 0)]},
                     {"R": [(0, 0.3, 0)], "P": []})
    assert [p["states"]["R"]["id"] for p in result["paths"]] == [0, 1]          # the pose near the first model is no new place
    assert (tmp_path / "out/path2/complex_P.pdb").exists() and not (tmp_path / "out/path3").exists()
    again, _ = runs(cache, tmp_path, {"R": [(0, 0, 0), (0, -6, 0)], "P": [(0, 0.1, 0), (0, -6.3, 0)]}, {"R": [], "P": []}, keep=1)
    assert len(again["paths"]) == 1 and not (tmp_path / "out/path2").exists()


def test_candidates_that_cannot_react_are_not_used(cache, tmp_path):  # noqa: F811
    """The pose of P without a shift overlaps the protein, whose first atom is 12 A up."""
    result, _ = runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [(0, -6, 0)]}, {"R": [], "P": [(0, 11.9, 0.7)]},
                     rebuild_fn=lambda *_: {})
    assert result["status"] == "no_path" and "moves at least 6.0 A between R and P" in result["reason"]
    rows = (tmp_path / "out/P/candidates.tsv").read_text().splitlines()
    assert len(rows) == 3 and rows[2].split("\t")[4] == "0"


def test_a_missing_link_is_built_like_the_neighbour_and_marked(cache, tmp_path, monkeypatch):  # noqa: F811
    """No candidate of P is near R. The substrate of P is put where R has it, and gnina (here a stand-in) settles it."""
    given = []

    def settle(rx, folder, mol):
        lig, x = rx.ligands["S"], mol.GetConformer().GetPositions()
        given.append(folder.name)
        ideal = {n: TILT @ v + 7.0 for n, v in places("P").items()}
        shared = [lig.state_names.index(lig.numbers[n]) for n in "123456"]
        assert np.sqrt(((x[shared] - [ideal[n] for n in "123456"]) ** 2).sum(1).mean()) < 0.3      # in the frame of P
        return {lig.numbers[n]: v for n, v in ideal.items() if n in lig.numbers}, -7.0
    monkeypatch.setattr(pull, "settle", settle)
    result, _ = runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [((0, -6, 0), (0, 0, 0))]}, {"R": [], "P": []})
    assert result["status"] == "found" and set(given) == {"dock0"}
    assert result["paths"][0]["states"]["P"]["source"] == "rebuilt" and result["states"]["P"]["ready"]["rebuilt"] == len(given)
    assert "no evidence" in result["warnings"][-1] and "rebuilt" in summary(result)
    assert "rebuilt" in (tmp_path / "out/P/candidates.tsv").read_text()


def test_a_distorted_model_is_left_out(cache, tmp_path, monkeypatch):  # noqa: F811
    """The most confident model of R has torn bonds. It is no candidate, no receptor and not the common frame."""
    fit = Reaction.fit_names

    def torn(rx, models):
        if rx.case.endswith("-R"):
            for x in models[0][rx.ligand_chain["S"]][0][1].values():
                x *= 4.0
        return fit(rx, models)
    monkeypatch.setattr(Reaction, "fit_names", torn)
    result, calls = runs(cache, tmp_path, {"R": [(0, 0, 0), (0, 0.1, 0)], "P": [(0, 0, 0), (0, -6, 0)]}, {"R": [(0, 0, 0)], "P": []})
    assert [c[:2] for c in calls] == [("R", "dock1"), ("P", "dock0"), ("P", "dock1")]
    assert result["paths"][0]["states"]["R"]["id"] == 1 and result["states"]["R"]["ready"]["boltz"] == 1
    assert "R: the model of seed 0 has a distorted ligand and was not used" in result["warnings"]
    assert (tmp_path / "out/R/candidates.tsv").read_text().splitlines()[1].split("\t")[4] == "0"


def test_a_large_motion_leaves_the_choice_open(cache, tmp_path):  # noqa: F811
    result, _ = runs(cache, tmp_path, {"R": [(0, 0, 0), (0, -6, 0)], "P": [(0, -6, 0), (0, -6, 0)]},
                     {"R": [(0, 0.5, 0)], "P": []}, definition(large_motion=True))
    assert result["status"] == "candidates" and result["paths"] == []
    assert [x["id"] for x in result["states"]["R"]["written"]] == [0, 1]        # the pose is near the first model
    assert (tmp_path / "out/places_R/complex_R_2.pdb").exists()


def test_files_of_the_user_stay_and_those_of_an_earlier_run_go(cache, tmp_path):  # noqa: F811
    two = {"R": [(0, 0, 0), (0, -6, 0)], "P": [(0, 0, 0), (0, -6, 0)]}, {"R": [], "P": []}
    mine = [tmp_path / "out" / n for n in ("path7/notes.txt", "path2-old/complex_R.pdb", "path1/my.txt")]
    for f in mine:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    runs(cache, tmp_path, *two, definition(large_motion=True))
    assert (tmp_path / "out/places_R/complex_R_2.pdb").exists()
    runs(cache, tmp_path, *two, definition(large_motion=True), keep=1)
    assert not (tmp_path / "out/places_R/complex_R_2.pdb").exists()
    runs(cache, tmp_path, *two)
    assert (tmp_path / "out/path2/complex_R.pdb").exists() and not (tmp_path / "out/places_R").exists()
    runs(cache, tmp_path, *two, stop_after="prepare")
    assert not (tmp_path / "out/path2").exists() and not (tmp_path / "out/paths.tsv").exists()
    assert all(f.read_text() == "x" for f in mine)


def test_other_arguments_for_boltz_need_another_directory(cache, tmp_path):  # noqa: F811
    one = {"R": [(0, 0, 0)], "P": [(0, 0, 0)]}, {"R": [], "P": []}
    runs(cache, tmp_path, *one)
    with pytest.raises(ValueError, match="other settings"):
        runs(cache, tmp_path, *one, extra=("--recycling_steps", "5"))


def test_a_candidate_with_wrong_molecules_leaves_the_table(cache, tmp_path):  # noqa: F811
    """A bond of 3 A in methyl chloride passes the geometry, not the check of the written molecules."""
    original = globals()["places"]
    globals()["places"] = lambda name, at=(0.0, 0.0, 0.0), reach=3.2: {k: v + np.array(at) for k, v in (
        {**original(name), "12": np.array([6.2, 0, 0])} if name == "R" else original(name)).items()}
    try:
        for data in (None, definition(large_motion=True)):
            result, _ = runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [(0, 0, 0)]}, {"R": [], "P": []}, data,
                             rebuild_fn=lambda *_: {})
            assert result["states"]["R"]["ready"]["boltz"] == 0 and result["states"]["R"]["candidates"]["boltz"] == 1
            assert (tmp_path / "out/R/candidates.tsv").read_text().splitlines()[1].split("\t")[4] == "0"
        assert result["states"]["R"]["written"] == []
    finally:
        globals()["places"] = original


def test_an_output_directory_belongs_to_one_definition(cache, tmp_path):  # noqa: F811
    runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [(0, 0, 0)]}, {"R": [], "P": []})
    other = definition(proteins=[{"key": "A", "sequence": "GASG", "first_residue": 101, "msa": "empty"}])
    with pytest.raises(ValueError, match="another definition"):
        runs(cache, tmp_path, {"R": [(0, 0, 0)], "P": [(0, 0, 0)]}, {"R": [], "P": []}, other)


def test_equal_chains_are_read_so_that_the_substrate_is_in_one_site(cache, tmp_path):  # noqa: F811
    """A dimer: Boltz-2 puts the product into the other copy of the site."""
    proteins = [{"key": k, "sequence": "GASH", "first_residue": 101, "msa": "empty"} for k in "AB"]
    data = definition(proteins=proteins)
    result, _ = runs(cache, tmp_path, {"R": [(3, 5, 0)], "P": [(3, 35, 0)]}, {"R": [], "P": []}, data)
    assert result["status"] == "found" and result["paths"][0]["shifts_A"]["R-P"] < 0.05


def test_mirror_images_do_not_change_places():
    """The two sides of tropinone are mirror images; those of piperidine and the oxygens of a phosphate are equal."""
    def count(smiles):
        m = Chem.MolFromSmiles(smiles)
        plain = Chem.MolFromSmiles(Chem.MolToSmiles(m, isomericSmiles=False))
        m = Chem.RenumberAtoms(m, list(m.GetSubstructMatch(plain)))
        return sum(_same_hand(m, list(x)) for x in m.GetSubstructMatches(plain, uniquify=False))
    assert count("C[NH+]1[C@@H]2CC[C@H]1CC(=O)C2") == 1 and count("C1CCNCC1") == 2 and count("C[C@H](O)C(=O)O") == 1
    assert count("C/C=C/CC/C=C\\C") == 1 and count("C/C=C/CC/C=C/C") == 2 and count("[13CH3]CC") == 1


# ---- a substrate that is bonded to the protein


def bonded():
    """Acetyl on Ser103."""
    return {"substrate": "S", "ligands": [{"key": "S", "smiles": "[CH3:1][C:2]=[O:3]"}], "bonds": [["S@2", "A:S103@OG"]]}


def test_a_bonded_state_needs_no_contact_and_is_docked_with_its_bond(cache):  # noqa: F811
    rx = Reaction({"case": "x", "proteins": definition()["proteins"], **bonded()}, cache / "mols")
    assert pull.substrate_bond(rx) == (("B", 1, rx.ligands["S"].numbers["2"]), ("A", 3, "OG")) and pull.pulled_pairs(rx) == []
    with pytest.raises(DefinitionError, match="contacts, or bonds"):
        Reaction({"case": "x", "proteins": definition()["proteins"], "ligands": bonded()["ligands"]}, cache / "mols")


def test_poses_of_a_bonded_substrate_get_their_names_back(cache, tmp_path):  # noqa: F811
    """gnina writes the atoms in another order; the stereochemistry tells the equal-looking arms apart."""
    smiles = "[CH3:1][C@H:2]([OH:3])[C:4]=[O:5]"
    rx = Reaction({"case": "x", "proteins": definition()["proteins"], "ligands": [{"key": "S", "smiles": smiles}],
                   "bonds": [["S@4", "A:S103@OG"]]}, cache / "mols")
    mol = pull.conformers(rx.ligands["S"].state, 1)[0]
    lig = pull._Tethered(rx, mol, tmp_path / "s.sdf", mol.GetConformer().GetPositions()[3] + [1.4, 0, 0])
    order = list(np.random.default_rng(0).permutation(5))
    turned = Chem.RenumberAtoms(Chem.RemoveHs(mol), [int(i) for i in order])
    turned.SetProp("minimizedAffinity", "-4.5")
    with Chem.SDWriter(str(tmp_path / "out.sdf")) as f:
        f.write(turned)
    pose = lig.read(tmp_path / "out.sdf")[0]
    assert np.allclose(pose["coordinates"], mol.GetConformer().GetPositions()[:5], atol=2e-3) and pose["score"] == -4.5
    assert Chem.MolFromSmarts(lig.pattern).GetAtomWithIdx(0).GetAtomicNum() == 6


def test_a_bonded_substrate_may_not_overlap_its_residue(cache, tmp_path):  # noqa: F811
    data = definition(proteins=[{"key": "A", "sequence": "S", "first_residue": 103, "msa": "empty"}],
                      states={"R": bonded(), "P": bonded()})
    rx = ReactionPath(data, cache / "mols").states["R"]
    lig = rx.ligands["S"].numbers
    serine = {"N": (-1.2, 2.4, 0), "CA": (-1.2, 1.9, 1.3), "C": (-2.5, 2.4, 1.9), "O": (-3.4, 1.7, 2.3), "CB": (-1.0, 0.95, 0.3), "OG": (0, 0, 0)}
    residue = [("SER", {n: np.array(x, float) for n, x in serine.items()}, {n: n[0] for n in serine})]
    state = _State.__new__(_State)
    state.rx, state.own, state.lig = rx, "B", rx.ligands["S"]

    def ok(methyl):
        xyz = {lig["2"]: np.array([1.4, 0, 0]), lig["3"]: np.array([2.0, 1.05, 0]), lig["1"]: np.array(methyl, float)}
        return state._bonds({"A": residue, "B": [("LIG", xyz, {n: n[0] for n in xyz})]})
    assert ok((2.2, -1.3, 0)) and not ok((-1.0, 0.95, 0.3))


# ---- attraction


def test_what_is_pulled_together(cache):  # noqa: F811
    path = ReactionPath(definition(), cache / "mols")
    rx = path.states["R"]
    n, c, cl = rx.ligands["S"].numbers["1"], rx.ligands["D"].numbers["11"], rx.ligands["D"].numbers["12"]
    pairs = pull.pulled_pairs(rx)
    assert [(a, b) for a, b, _ in pairs] == [(("B", 1, (n,)), ("C", 1, (c,))), (("B", 1, (n,)), ("C", 1, (cl,)))]
    assert pairs[0][2] == 3.2 and 4.9 < pairs[1][2] < 5.0


def test_an_atom_carries_one_tag():
    a, both, b, c = ("S", 1, ("O1",)), ("S", 1, ("O1", "O2")), ("A", 5, ("NZ",)), ("A", 9, ("OG",))
    assert pull._joined([(a, b, 3.0), (both, c, 3.2)]) == [(both, b, 3.0), (both, c, 3.2)]


def test_poses_are_used_again_for_the_same_receptor_only(cache, tmp_path, monkeypatch):  # noqa: F811
    rx = ReactionPath(definition(), cache / "mols").states["R"]
    model = read_model(write(rx, tmp_path / "m_model_0.cif", places("R")))
    made = []

    class Stand:
        def __init__(self, rx, model, folder, *, shapes):
            folder.mkdir()
            made.append(folder)
            self.pull, self.bond, self.box, self.bent = None, None, {}, []
            self.free = [(folder / "free0.pdbqt", [], {})]

        def run(self, seed, turn, **_):
            return [{"coordinates": [], "score": -1.0, "pull": False, "seed": seed, "shape": "free0"}]
    monkeypatch.setattr(pull, "Docking", Stand)
    settings = {"seeds": [1], "modes": 1, "exhaustiveness": 1, "threads": 1}
    assert len(pull.dock(rx, model, tmp_path / "d", **settings)) == len(pull.dock(rx, model, tmp_path / "d", **settings)) == 1
    moved = {**model, "A": [(n, {k: x + 1 for k, x in xyz.items()}, e) for n, xyz, e in model["A"]]}
    with pytest.raises(ValueError, match="another receptor"):
        pull.dock(rx, moved, tmp_path / "d", **settings)
    assert len(made) == 1


def test_only_flexible_rings_get_several_shapes():
    count = {s: len(pull.conformers(Chem.MolFromSmiles(s), 4)) for s in ("c1ccccc1CC", "CC1CCCCC1", "CCCC")}
    assert count["c1ccccc1CC"] == count["CCCC"] == 1 and count["CC1CCCCC1"] > 1


def test_the_substrate_keeps_its_names_in_the_pdbqt(cache, tmp_path):  # noqa: F811
    pytest.importorskip("meeko")
    lig = ReactionPath(definition(), cache / "mols").states["R"].ligands["S"]
    mol = pull.conformers(lig.state, 1)[0]
    names = pull.write_ligand(mol, lig.state_names, tmp_path / "s.pdbqt")
    x = mol.GetConformer().GetPositions()
    for line in (tmp_path / "s.pdbqt").read_text().splitlines():
        if pull._is_atom(line) and int(line[6:11]) in names:
            i = lig.state_names.index(names[int(line[6:11])])
            assert np.linalg.norm(x[i] - pull._xyz(line)) < 0.01 and lig.state.GetAtomWithIdx(i).GetSymbol() == line[12:16].strip()[0]


# ---- command


def test_cli_checks_the_definition_without_a_gpu(cache, tmp_path):  # noqa: F811
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(definition(), sort_keys=False))
    arguments = ["paths", "--config", str(tmp_path / "d.yaml"), "--out", str(tmp_path / "o"), "--cache", str(cache)]
    done = CliRunner().invoke(cli, [*arguments, "--stop-after", "prepare"])
    assert done.exit_code == 0 and "sn2: prepared" in done.output and (tmp_path / "o/P/sn2-P.yaml").exists()
    assert "restraints_config" in yaml.safe_load((tmp_path / "o/R/sn2-R.yaml").read_text())
    assert CliRunner().invoke(cli, [*arguments, "--seeds", "a"]).exit_code == 2


def test_models_of_the_fixture_can_react(cache, tmp_path):  # noqa: F811
    for name, rx in ReactionPath(definition(), cache / "mols").states.items():
        assert rx.check(read_model(write(rx, tmp_path / f"{name}_model_0.cif", places(name))))["ok"]


def test_docking_score_breaks_near_ties_in_favor_of_better_score(cache, tmp_path):  # noqa: F811
    """Among two docked poses of P, a slightly larger shift with a much better docking score wins when weighted."""
    (tmp_path / "definition.yaml").write_text(yaml.safe_dump(definition(), sort_keys=False))

    def predict(document, folder, seed, samples, *, restrained, **_):
        name = document.parent.name
        rx = ReactionPath(definition(), cache / "mols").states[name]
        turn, shift = (TILT, 7.0) if name == "P" else (np.eye(3), 0.0)
        at = (0, 0, 0) if name == "R" else ((0, -6, 0), (0, 0, 0))
        one, other = at if isinstance(at[0], tuple) else (at, at)
        atoms = {n: places(name, one if n in rx.ligands["S"].numbers else other)[n] for n in places(name)}
        return [write(rx, folder / "m_model_0.cif", atoms, turn, shift, 0.9)]

    def dock(rx, model, folder, *, seeds, **_):
        name, lig = rx.case.rsplit("-", 1)[1], rx.ligands["S"]
        if name != "P":
            return []
        turn, shift = TILT, 7.0
        # Pose 1: shift 0.1 A, poor score -4.0; Pose 2: shift 0.4 A, good score -8.0
        cands = [((0.1, 0, 0), -4.0), ((0.4, 0, 0), -8.0)]
        return [{"xyz": {lig.numbers[n]: turn @ x + shift for n, x in places(name, at).items() if n in lig.numbers},
                 "score": sc, "pull": False, "seed": seeds[0]} for at, sc in cands]

    weighted = find_paths(tmp_path / "definition.yaml", tmp_path / "out_w", python="python", cache=cache,
                          seeds=(0,), dock_score_weight=0.5, predict_fn=predict, dock_fn=dock)
    assert weighted["paths"][0]["states"]["P"]["score"] == pytest.approx(-8.0)

    unweighted = find_paths(tmp_path / "definition.yaml", tmp_path / "out_u", python="python", cache=cache,
                            seeds=(0,), dock_score_weight=0.0, predict_fn=predict, dock_fn=dock)
    assert unweighted["paths"][0]["states"]["P"]["score"] == pytest.approx(-4.0)


def test_rebuilt_score_does_not_skew_docked_score_baseline(cache):  # noqa: F811
    rx = ReactionPath(definition(), cache / "mols").states["R"]
    state = _State.__new__(_State)
    state.rx, state.own, state.lig = rx, rx.ligand_chain["S"], rx.ligands["S"]
    state.notes = []
    p0 = np.zeros((len(state.numbers()), 3))
    rows = [
        {"source": "boltz", "score": 0.9, "place": p0},
        {"source": "docked", "score": -8.0, "place": p0},
        {"source": "pulled", "score": -6.0, "place": p0},
        {"source": "rebuilt", "score": -14.0, "place": p0},
    ]
    lay = state.layer(rows, docked_cost=0.75, dock_score_weight=0.5)
    assert lay.cost.tolist() == pytest.approx([0.0, 0.75, 1.75, 0.75])


def test_non_substrate_near_contact_warns_without_dropping_path(cache, tmp_path):  # noqa: F811
    """A receptor model whose cofactor sits 2.0 A from the protein stays valid and emits a warning."""
    data = definition(states={
        "R": {**R, "ligands": [*R["ligands"], {"key": "W", "smiles": "O"}]},
        "P": {**P, "ligands": [*P["ligands"], {"key": "W", "smiles": "O"}]},
    })
    (tmp_path / "definition.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    def predict(document, folder, seed, samples, *, restrained, **_):
        name = document.parent.name
        rx = ReactionPath(data, cache / "mols").states[name]
        turn, shift = (TILT, 7.0) if name == "P" else (np.eye(3), 0.0)
        atoms = places(name, (0, 0, 0))
        # Build with W placed 2.0 A from protein residue 1 N (which is at [-5, 12, 0.7])
        st = gemmi.Structure()
        st.add_model(gemmi.Model("1"))

        def add(chain, resname, number, rows_at):
            if chain not in [c.name for c in st[0]]:
                st[0].add_chain(gemmi.Chain(chain))
            r = gemmi.Residue()
            r.name, r.seqid = resname, gemmi.SeqId(number, " ")
            for aname, el, x in rows_at:
                a = gemmi.Atom()
                a.name, a.element, a.pos = aname, gemmi.Element(el), gemmi.Position(*(turn @ np.asarray(x, float) + shift))
                r.add_atom(a)
            st[0][chain].add_residue(r)
        for i, one in enumerate(data["proteins"][0]["sequence"], 1):
            o = np.array([4.0 * i - 9.0, 12.0, 2.0 * ((i - 1) % 2) + 0.7 * i])
            add(rx.protein_chain["A"], gemmi.expand_one_letter(one, gemmi.ResidueKind.AA), i,
                [("N", "N", o), ("CA", "C", o + [1.45, 0, 0]), ("C", "C", o + [2.0, 1.4, 0]), ("O", "O", o + [1.3, 2.4, 0])])
        for key in ("S", "D"):
            lig = rx.ligands[key]
            add(rx.ligand_chain[key], f"LIG{key}", 1,
                [(an, lig.mol.GetAtomWithIdx(lig.names.index(an)).GetSymbol(), atoms[n]) for n, an in lig.numbers.items()])
        w_lig = rx.ligands["W"]
        # 2.0 A from residue 1 N ([-5, 12, 0.7]) in the -y direction, away from C/O at +y
        add(rx.ligand_chain["W"], "HOH", 1, [(w_lig.names[0], "O", np.array([-5.0, 10.0, 0.7]))])
        out_cif = folder / "m_model_0.cif"
        out_cif.parent.mkdir(parents=True, exist_ok=True)
        st.make_mmcif_document().write_file(str(out_cif))
        out_cif.with_name("confidence_m_model_0.json").write_text(json.dumps({"confidence_score": 0.9}))
        return [out_cif]

    result = find_paths(tmp_path / "definition.yaml", tmp_path / "out", python="python", cache=cache,
                        seeds=(0,), predict_fn=predict, dock_fn=lambda *a, **kw: [])
    assert result["status"] == "found"
    assert any("non-substrate ligand in seed 0" in w for w in result["warnings"])


@pytest.mark.parametrize("states, broken_middle", [(2, False), (3, False), (3, True)])
def test_factored_local_groups_match_brute_force(states, broken_middle):
    """Disjoint local equivalent groups in Layer match exhaustive expansion exactly for 2- and 3-state paths."""
    rng = np.random.default_rng(17 + states + int(broken_middle))
    # 6 atoms: backbone (0,1), group1 (2,3), group2 (4,5)
    nums = [str(i) for i in range(6)]
    full_same = [(0, 1, 2, 3, 4, 5), (1, 0, 4, 5, 2, 3)]
    layers_factored, layers_expanded = [], []
    for k in range(states):
        base = rng.normal(0, 1.0, (2, 6, 3))
        xyz = np.array([base[rng.integers(2)] + rng.normal(0, 0.5, (6, 3)) for _ in range(5)])
        cost = rng.choice([0.0, 0.5], 5)
        if broken_middle and k == 2:
            # Break group2 symmetry in the last state so middle state must stay consistent across steps
            groups = [(2, 3)]
            same = [(0, 1, 2, 3, 4, 5)]
        else:
            groups = [(2, 3), (4, 5)]
            same = full_same
        layers_factored.append(Layer(nums, xyz, same, cost, groups))
        expanded = []
        for m in same:
            for perm in itertools.product(*(itertools.permutations(g) for g in groups)):
                q = list(m)
                for g, t in zip(groups, perm):
                    for i, j in zip(g, t):
                        q[i] = m[j]
                expanded.append(tuple(q))
        layers_expanded.append(Layer(nums, xyz, list(dict.fromkeys(expanded)), cost))
    got = [(round(p.total, 6), tuple(p.members)) for p in least_motion(layers_factored, limit=4.0, apart=1.2, keep=8)]
    ref = [(round(t, 6), c) for t, c in _brute(layers_expanded, 4.0, 1.2, 8)]
    assert got == ref and got


def test_polyphosphate_symmetry_is_exact_without_5000_cap(cache):  # noqa: F811
    """IP6 (559,872 symmetries) produces exact factored layers with no 5000-exchange warning."""
    six = Chem.MolFromSmiles("OC1C(O)C(O)C(O)C(O)C1O")
    six = Chem.ReplaceSubstructs(six, Chem.MolFromSmarts("[OX2H]"), Chem.MolFromSmiles("OP(=O)([O-])[O-]"), replaceAll=True)[0]
    for k, a in enumerate(six.GetAtoms(), 1):
        a.SetAtomMapNum(k)
    ip6 = Chem.MolToSmiles(six)
    data = definition(states={
        "R": {"substrate": "S", "ligands": [{"key": "S", "smiles": ip6}, {"key": "D", "smiles": MECL}],
              "contacts": [{"type": "form", "a": "S@1", "b": "D@11"}], "angles": []},
        "P": {"substrate": "S", "ligands": [{"key": "S", "smiles": ip6}, {"key": "D", "smiles": "[Cl-:12]"}],
              "contacts": [{"type": "form", "a": "S@1", "b": "D@12"}], "angles": []},
    })
    rx = ReactionPath(data, cache / "mols").states["R"]
    state = _State.__new__(_State)
    state.name, state.rx, state.own, state.lig, state.notes = "R", rx, rx.ligand_chain["S"], rx.ligands["S"], []
    rng = np.random.default_rng(0)
    n = len(state.numbers())
    xyz0 = rng.normal(0, 2.0, (n, 3))
    rows = [{"source": "boltz", "score": 0.9, "place": xyz0}, {"source": "boltz", "score": 0.8, "place": xyz0 + 0.2}]
    lay = state.layer(rows, docked_cost=0.75)
    assert len(lay.same) <= 12 and [len(g) for g in lay.groups] == [3] * 6
    assert state.notes == []
    out = least_motion([lay, lay], limit=3.0, apart=2.0, keep=4)
    assert out and out[0].total == pytest.approx(0.0, abs=1e-6)


def test_frame_picks_chain_order_consistent_across_states(cache, tmp_path):  # noqa: F811
    """When R's most confident model ties on both equal-chain orders, _Frame chooses the order matching P."""
    proteins = [{"key": k, "sequence": "GASH", "first_residue": 101, "msa": "empty"} for k in "AB"]
    r_state = {**R, "contacts": [{"type": "form", "a": "S@1", "b": "D@11"}], "angles": []}
    p_state = {**P, "contacts": [{"type": "form", "a": "D@12", "b": "S@11"}, {"type": "proton", "a": "S@1", "b": "A:G101@N"}],
               "angles": []}
    data = definition(proteins=proteins, states={"R": r_state, "P": p_state})
    # Chain A residue 1 N is at [-5, 12, 0.7], chain B residue 1 N is at [-5, 42, 0.7].
    # Place both R and P substrates at the chain-B site [-5, 39, 0.7]. R ties both chain orders ({A:A,B:B} first),
    # while P only satisfies A:G101@N under {A:B,B:A}. Without cross-state frame selection, R and P split by 30 A.
    pos = (-5.0, 39.0, 0.7)
    result, _ = runs(cache, tmp_path, {"R": [pos], "P": [pos]}, {"R": [], "P": []}, data, rebuild_fn=lambda *_: {})
    assert result["status"] == "found" and result["paths"][0]["shifts_A"]["R-P"] < 0.05
