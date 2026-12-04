"""Unit tests for backends.boltz (M4)."""

from __future__ import annotations

from pathlib import Path

import yaml as pyyaml
from rdkit import Chem

from enzyrxpair.backends.boltz import BoltzBackend, build_boltz_yaml
from enzyrxpair.common.run_inputs import LigandEntity, RunInputs, TemplateSpec


def _sdf(tmp_path: Path, name: str, smi: str) -> Path:
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    out = tmp_path / f"{name}.sdf"
    w = Chem.SDWriter(str(out))
    w.write(mol)
    w.close()
    return out


def _make_inputs(tmp_path: Path, with_template: bool = False) -> RunInputs:
    fasta = tmp_path / "p.fasta"
    fasta.write_text(">x\nMKVL\n")
    gpp = _sdf(tmp_path, "gpp", "CC(=CCO)C")
    mgpp = _sdf(tmp_path, "mgpp", "CCC(=CCO)C")
    templates: list[TemplateSpec] = []
    if with_template:
        cif = tmp_path / "tpl.cif"
        cif.write_text("data_x\n")
        templates.append(
            TemplateSpec(path=cif, chain_id=["A"], template_id=["A"], boltz_extra={"force": True, "threshold": 6.0})
        )
    return RunInputs(
        case="t",
        protein_fasta=fasta,
        ligand_entities={
            "GPP": LigandEntity(name="GPP", sdf=gpp),
            "MGPP": LigandEntity(name="MGPP", sdf=mgpp),
            "SAM": LigandEntity(name="SAM", ccd="SAM"),
            "SAH": LigandEntity(name="SAH", ccd="SAH"),
            "MG": LigandEntity(name="MG", ccd="MG"),
        },
        state_composition={"R": ["GPP", "SAM", "MG"], "P": ["MGPP", "SAH", "MG"]},
        seeds=[1, 2],
        protein_templates=templates,
    )


def test_boltz_prepare_writes_yaml_files(tmp_path: Path) -> None:
    inputs = _make_inputs(tmp_path)
    out = tmp_path / "boltz_input"
    paths = BoltzBackend().prepare(inputs, out)
    assert len(paths) == 4  # 2 states x 2 seeds
    doc = pyyaml.safe_load(paths[0].read_text())
    assert doc["version"] == 1
    seq_kinds = [next(iter(s)) for s in doc["sequences"]]
    assert seq_kinds[0] == "protein"
    # 3 ligand entities per state -> 3 ligand entries
    assert seq_kinds.count("ligand") == 3
    # Per-ligand block has either smiles or ccd
    for s in doc["sequences"][1:]:
        body = s["ligand"]
        assert "smiles" in body or "ccd" in body


def test_boltz_yaml_carries_templates(tmp_path: Path) -> None:
    inputs = _make_inputs(tmp_path, with_template=True)
    doc = build_boltz_yaml(
        inputs=inputs,
        state="R",
        seed=1,
        entity_names=inputs.state_composition["R"],
        include_restraints=False,
    )
    assert "templates" in doc
    t = doc["templates"][0]
    assert "cif" in t
    assert t["force"] is True
    assert t["threshold"] == 6.0




