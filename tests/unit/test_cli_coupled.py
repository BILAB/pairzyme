"""Errors of ``pairzyme build`` that stop before any docking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from pairzyme.cli import cli

PREDICT = {"backend": "af3", "case": "testcase", "protein_fasta": "p.fasta", "ligand_entities": {"S1": {"sdf": "s1.sdf"}},
           "state_composition": {"R": ["S1"], "P": ["S1"]}, "seeds": [1]}
BUILD = {"case": "testcase", "receptor": "rec.pdb", "pocket_center": [0, 0, 0], "pocket_size": [20, 20, 20],
         "states": {"R": "lig_R.sdf", "P": "lig_P.sdf"}, "maps": [{"sides": ["R", "P"], "path": "m.json"}],
         "coupled": {"seed_state": "R"}}


def build(tmp_path: Path, body: dict, *args: str):
    (tmp_path / "p.fasta").write_text(">x\nMK\n")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump({k: v for k, v in body.items() if v is not None}))
    return CliRunner().invoke(cli, ["build", "--config", str(tmp_path / "cfg.yaml"), "--out", str(tmp_path / "out"), *args])


@pytest.mark.parametrize("body,message", [
    (PREDICT, "has no build section"),
    ({**BUILD, "receptor": None, "backend": "af3", **PREDICT}, "needs `receptor:`"),
    ({**BUILD, "maps": None}, "needs `maps:`"),
    ({**BUILD, "pocket_size": None}, "pocket_json, or both"),
    ({**BUILD, "coupled": {"seed_state": "Q"}}, "'Q' is not one of the states"),
    (BUILD, "m.json"),
])
def test_incomplete_yaml(tmp_path, body, message):
    result = build(tmp_path, body)
    assert result.exit_code == 1 and message in result.output, result.output


def test_options_of_the_single_path_with_a_list_of_molecules(tmp_path):
    body = {**BUILD, "states": {"R": ["a.sdf"], "P": ["b.sdf"]}}
    result = build(tmp_path, body, "--relax")
    assert result.exit_code == 1 and "are for states given as one SDF" in result.output


def test_build_and_run_offer_the_same_searches():
    for command in ("build", "run"):
        text = CliRunner().invoke(cli, [command, "--help"]).output
        assert "[gauss|multiseed|tether|none]" in text


def test_map_takes_the_given_numbers():
    """The mapping chosen from `alternatives` can be written as the map of the build."""
    chosen = "[CH3:1][C:2](=[O:3])[O:4][CH3:5].[OH2:6]>>[CH3:1][C:2](=[O:3])[OH:6].[OH:4][CH3:5]"
    result = CliRunner().invoke(cli, ["map", "-r", chosen, "--mapper", "given"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert {(b["map_i"], b["map_j"], b["kind"]) for b in data["bond_changes"]} == {(2, 4, "breaking"), (2, 6, "forming")}
    for wrong, message in (("CCO>>CC=O", "has no map numbers"), ("[CH3:1][OH:2]>>[CH3:2][OH:1]", "different elements"),
                           ("[CH3:1][CH3:1]>>[CH3:1][CH3:2]", "occurs twice on the reactant side")):
        result = CliRunner().invoke(cli, ["map", "-r", wrong, "--mapper", "given"])
        assert result.exit_code == 1 and message in result.output
