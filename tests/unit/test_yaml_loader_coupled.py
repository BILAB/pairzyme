"""Unit tests for the coupled-dock extension of common.yaml_loader.

Covers the 6 new top-level keys (`receptor / receptors / pocket_json /
pocket_center / pocket_size / states / maps / coupled`), the receptor / receptors
mutual exclusion, and the unknown-key warning.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from enzyrxpair.common.yaml_loader import load_config


def _base_yaml_dict(case_dir: Path) -> dict:
    """Minimum fields required by load_config without the coupled extension."""
    return {
        "backend": "af3",
        "case": "bezA",
        "protein_fasta": "p.fasta",
        "ligand_entities": {
            "S1": {"sdf": "s1.sdf"},
        },
        "state_composition": {"R": ["S1"], "P": ["S1"]},
        "seeds": [1],
    }


def _write_yaml(tmp_path: Path, body: dict) -> Path:
    import yaml as pyyaml

    (tmp_path / "p.fasta").write_text(">x\nMK\n")
    (tmp_path / "s1.sdf").write_text("dummy")  # not parsed by load_config
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(pyyaml.safe_dump(body))
    return cfg_path


def test_coupled_block_none_when_no_keys(tmp_path: Path) -> None:
    body = _base_yaml_dict(tmp_path)
    cfg = load_config(_write_yaml(tmp_path, body))
    assert cfg["coupled"] is None


def test_coupled_block_collects_shared_receptor(tmp_path: Path) -> None:
    (tmp_path / "rec.pdb").write_text("ATOM\n")
    body = _base_yaml_dict(tmp_path) | {
        "receptor": "rec.pdb",
        "pocket_json": "rec.json",
        "states": {"R": "lig_R.sdf", "P": "lig_P.sdf"},
        "maps": [{"sides": ["R", "P"], "path": "map.json"}],
        "coupled": {"seed_state": "R", "bidirectional": False, "top_seed": 5},
    }
    cfg = load_config(_write_yaml(tmp_path, body))
    coupled = cfg["coupled"]
    assert coupled is not None
    assert coupled["receptor"] == tmp_path / "rec.pdb"
    assert coupled["states"] == {"R": tmp_path / "lig_R.sdf", "P": tmp_path / "lig_P.sdf"}
    assert coupled["maps"][0]["sides"] == ["R", "P"]
    assert coupled["maps"][0]["path"] == tmp_path / "map.json"
    assert coupled["options"]["seed_state"] == "R"
    assert coupled["options"]["bidirectional"] is False


def test_coupled_block_collects_state_specific_receptors(tmp_path: Path) -> None:
    body = _base_yaml_dict(tmp_path) | {
        "receptors": {"R": "rec_R.pdb", "P": "rec_P.pdb"},
        "pocket_center": [1.0, 2.0, 3.0],
        "pocket_size": [22, 22, 22],
    }
    cfg = load_config(_write_yaml(tmp_path, body))
    coupled = cfg["coupled"]
    assert coupled is not None
    assert coupled["receptors"]["R"] == tmp_path / "rec_R.pdb"
    assert coupled["receptors"]["P"] == tmp_path / "rec_P.pdb"
    assert coupled["pocket_center"] == [1.0, 2.0, 3.0]
    assert coupled["pocket_size"] == [22.0, 22.0, 22.0]


def test_receptor_and_receptors_mutually_exclusive(tmp_path: Path) -> None:
    body = _base_yaml_dict(tmp_path) | {
        "receptor": "rec.pdb",
        "receptors": {"R": "rec_R.pdb"},
    }
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_config(_write_yaml(tmp_path, body))


def test_unknown_top_level_key_warns(tmp_path: Path, caplog) -> None:
    body = _base_yaml_dict(tmp_path) | {
        "coupled": {"bidirectinal": True},  # legitimate `coupled:` is known
        "ranking_score_threshold": 0.5,  # but THIS key is unknown
    }
    with caplog.at_level(logging.WARNING, logger="enzyrxpair.common.yaml_loader"):
        load_config(_write_yaml(tmp_path, body))
    assert any("unknown top-level key" in r.getMessage() for r in caplog.records)


def test_maps_entry_requires_path(tmp_path: Path) -> None:
    body = _base_yaml_dict(tmp_path) | {
        "maps": [{"sides": ["R", "P"]}],  # missing path
    }
    with pytest.raises(ValueError, match="needs a `path:`"):
        load_config(_write_yaml(tmp_path, body))


def test_coupled_options_must_be_mapping(tmp_path: Path) -> None:
    body = _base_yaml_dict(tmp_path) | {
        "coupled": "seed_state=R",  # scalar instead of dict
    }
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config(_write_yaml(tmp_path, body))
