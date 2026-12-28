"""Predict, check and choose: free models first, reaction restraints only if none of them fits."""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ..defaults import COFOLD_SAMPLES, COFOLD_SEEDS, COFOLD_SPREAD_A, IONIC_RADII_A
from .inputs import boltz_input
from .reaction import DefinitionError, Reaction, load_definition, read_model

log = logging.getLogger(__name__)

STAGES = (("free", False), ("restrained", True))
COMPLEX_FILES = ("complex_R.pdb", "components.json", "pocket.json")
_AMINO_ACIDS = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
NOTE = ("The restraints can also be met by a wrong reaction. Meeting them is no evidence for the mechanism, "
        "and an accepted model can still have the substrate in the wrong place.")


def boltz_python(given: Path | None = None) -> Path:
    """The Python of the environment that has Boltz-2: ``given``, or the one next to ``boltz`` on PATH."""
    if given is not None:
        return Path(given).absolute()
    found = shutil.which("boltz")
    if not found:
        raise RuntimeError("boltz is not on PATH; give the Python of its environment with --boltz-python")
    return Path(found).resolve().parent / "python"


def _models(folder: Path, name: str) -> list[Path]:
    return sorted((folder / f"boltz_results_{name}" / "predictions" / name).glob(f"{name}_model_*.cif"),
                  key=lambda p: int(re.search(r"_model_(\d+)$", p.stem)[1]))


def predict(document: Path, folder: Path, seed: int, samples: int, *, python: Path, cache: Path,
            restrained: bool, extra: tuple[str, ...] = ()) -> list[Path]:
    """Models of one seed. A finished seed is not computed again."""
    done = _models(folder, document.stem)
    if len(done) == samples:
        return done
    folder.mkdir(parents=True, exist_ok=True)
    radii = IONIC_RADII_A if restrained else {}
    command = [str(python), str(Path(__file__).with_name("launch.py")), json.dumps(radii), "predict", str(document),
               "--out_dir", str(folder), "--cache", str(cache), "--model", "boltz2", "--seed", str(seed),
               "--diffusion_samples", str(samples), "--output_format", "mmcif", "--override", *extra]
    log.info("seed %d: %s", seed, " ".join(command))
    output = folder / "boltz.log"
    with output.open("w") as handle:
        code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    done = _models(folder, document.stem)
    if len(done) != samples:            # Boltz-2 also ends with 0 when the GPU memory was too small
        text = output.read_text(errors="replace")
        reason = "the GPU memory is too small" if "out of memory" in text.lower() else f"exit code {code}"
        raise RuntimeError(f"Boltz-2 wrote {len(done)} of {samples} models for seed {seed} ({reason}); see {output}")
    return done


def _confidence(model: Path) -> float:
    data = json.loads(model.with_name(f"confidence_{model.stem}.json").read_text())
    return float(data["confidence_score"])


def choose(rows: list[dict], write) -> tuple[dict, dict] | None:
    """The most confident model that is ``ok`` and whose complex, made by ``write``, holds the right molecules."""
    for row in sorted((r for r in rows if r["ok"]), key=lambda r: -r["confidence"]):
        made = write(row)
        wrong = {c["residue"]: sorted(c["failed"]) for c in made["checks"] if set(c["failed"]) - {"clash"}}
        if not wrong:
            return row, made
        row.update(ok=False, wrong_molecules=wrong)
    return None


def cofold(config: Path, out_dir: Path, *, python: Path | None = None, cache: Path = Path("~/.boltz"),
           seeds: tuple[int, ...] = COFOLD_SEEDS, samples: int = COFOLD_SAMPLES, msa_server: bool = False,
           prepare_only: bool = False, extra: tuple[str, ...] = (), predict_fn=predict) -> dict:
    """Run the stages until a model fits, and accept it if the free models agree on its place.

    Writes ``result.json`` and the complex: into ``out_dir`` if it is accepted, else into
    ``out_dir/uncertain``."""
    import yaml

    if not seeds or len(set(seeds)) != len(seeds) or samples < 1:
        raise ValueError("give at least one seed, each of them once, and at least one sample")
    cache = Path(cache).expanduser()
    out_dir = Path(out_dir).absolute()
    if not (cache / "mols").is_dir():
        raise RuntimeError(f"{cache}/mols, the molecule dictionary of Boltz-2, is missing; run boltz once or set --cache")
    rx = Reaction(load_definition(config), cache / "mols")
    warnings = []
    if rx.face_undecided:
        warnings.append("no face could be derived from stereo.product_smiles, so the side of the attack is not checked")
    out_dir.mkdir(parents=True, exist_ok=True)
    documents = {}
    for stage, restrained in STAGES:
        path = out_dir / stage / f"{re.sub(r'[^A-Za-z0-9-]+', '-', rx.case)}.yaml"
        text = yaml.safe_dump(boltz_input(rx, restrained=restrained, msa_server=msa_server), sort_keys=False)
        if path.exists() and path.read_text() != text:
            raise ValueError(f"{path} belongs to another definition; use another output directory")
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        documents[stage] = path
    settings = {"case": rx.case, "samples": samples, "boltz_arguments": list(extra)}
    kept = out_dir / "settings.json"
    if kept.exists() and json.loads(kept.read_text()) != settings:
        raise ValueError(f"{kept} has other settings for the models in this directory; use another output directory")
    kept.write_text(json.dumps(settings) + "\n")
    result = {"case": rx.case, "status": "prepared", "stage": None, "seeds": list(seeds), "samples": samples,
              "inputs": {k: str(v) for k, v in documents.items()}, "warnings": warnings, "stages": {}, "note": NOTE}
    chosen = None
    spare = out_dir / "uncertain"
    for old in [out_dir / "result.json", *(d / name for d in (out_dir, spare) for name in COMPLEX_FILES)]:
        old.unlink(missing_ok=True)                # of an earlier run
    if not prepare_only:
        python = boltz_python(python)
        extra = (*(("--use_msa_server",) if msa_server else ()), *extra)
        for stage, restrained in STAGES:
            made = [(seed, model, read_model(model)) for seed in seeds
                    for model in predict_fn(documents[stage], out_dir / stage / f"seed{seed}", seed, samples, python=python,
                                            cache=cache, restrained=restrained, extra=extra)]
            rows = [{"model": str(model), "seed": seed, "confidence": _confidence(model), **rx.check(atoms)}
                    for seed, model, atoms in made]
            for row, whole in zip(rows, rx.fit_names([atoms for *_, atoms in made])):
                if not whole:
                    row["ok"] = False
                    warnings.append(f"the {stage} model of seed {row['seed']} has a distorted ligand and was not used: {row['model']}")
            found = choose(rows, lambda row: write_complex(rx, row, spare))
            result["stages"][stage] = {"models": len(rows), "fit": sum(r["ok"] for r in rows), "rows": rows}
            if found:
                chosen, result["complex"] = found
                break
        result.update(status="no_model", stage=stage if chosen else None, chosen=chosen)
        if chosen:
            free = [r["model"] for r in result["stages"]["free"]["rows"] if r["model"] != chosen["model"]]
            spread = rx.placement_distances(read_model(Path(chosen["model"])), [read_model(Path(f)) for f in free])
            chosen["spread_A"] = round(float(np.median(spread)), 2) if spread else None
            result["status"] = "accepted" if spread and chosen["spread_A"] <= COFOLD_SPREAD_A else "uncertain"
            n, usual = len(result["stages"]["free"]["rows"]), len(COFOLD_SEEDS) * COFOLD_SAMPLES
            if n < usual:
                warnings.append(f"the place of the substrate was compared in {n} free model(s); the limit was chosen "
                                f"with {usual}")
        for name in COMPLEX_FILES:
            if result["status"] == "accepted":
                (spare / name).replace(out_dir / name)
            elif not chosen:                       # of a model that did not pass
                (spare / name).unlink(missing_ok=True)
        if result["status"] == "accepted":
            result["complex"] = {k: v.replace(str(spare), str(out_dir)) if isinstance(v, str) else v
                                 for k, v in result["complex"].items()}
        if spare.is_dir() and not any(spare.iterdir()):
            spare.rmdir()
    if chosen:
        if rx.bonds:
            warnings.append("complex_R.pdb does not record the bond(s) to the protein: "
                            + ", ".join("-".join(b) for b in rx.bonds))
        for c in result["complex"]["checks"]:
            if c["failed"]:                       # other molecules are 2.3 A away, so this is a metal ion
                near = min(x["d_aa"] for x in c["failed"]["clash"]["sample"])
                warnings.append(f"residue {c['residue']} is {near:.2f} A from a metal ion; relax the contact before MD")
        overlap = rx.chain_contacts(read_model(Path(chosen["model"])))
        if overlap:
            warnings.append(f"protein chains overlap: {overlap} pair(s) of atoms are closer than 2 A")
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


# --------------------------------------------------------------------------- the complex


def _output_chains(rx: Reaction) -> dict[str, str]:
    """Keys of one letter are used as chain names, so that the definition and the PDB file agree."""
    keys = [*rx.proteins, *rx.ligands]
    if all(re.fullmatch(r"[A-Za-z0-9]", k) for k in keys):
        return {k: k for k in keys}
    return {**rx.protein_chain, **rx.ligand_chain}


def _molecule(lig, residue: dict[str, np.ndarray]):
    """The ligand in the state of the definition, with the coordinates of the model and its hydrogens."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    names, mol = lig.state_names, lig.state
    if mol is None or None in names or len(names) != len(lig.names):
        names, mol = lig.names, lig.mol
    mol = Chem.Mol(mol)
    conformer = Chem.Conformer(mol.GetNumAtoms())
    for i, n in enumerate(names):
        conformer.SetAtomPosition(i, Point3D(*(float(v) for v in residue[n])))
    mol.RemoveAllConformers()
    mol.AddConformer(conformer, assignId=True)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.AddHs(mol, addCoords=True), list(names)


def write_model(rx: Reaction, model: dict, chains: dict[str, str], pdb: Path, label: str) -> dict:
    """A model as a PDB file with the author's residue numbers and the hydrogens of the ligands.

    Returns the chain names, the table of its molecules, their checks, and the atoms of the substrate."""
    from rdkit import Chem

    from ..docking.assembly import Component, _component_table, _names, _pdb_name, write_state
    from ..validation.structure_check import validate_component

    chain = _output_chains(rx)
    lines, serial = [], 0
    for key, p in rx.proteins.items():
        modified = {x["index"] for x in p.get("modifications") or []}
        for i, (resname, xyz, elements) in enumerate(model[chains[key]], 1):
            if len(resname) > 3:
                raise RuntimeError(f"residue name {resname} does not fit a PDB file")
            record = "HETATM" if i in modified else "ATOM  "
            for name, x in xyz.items():
                serial += 1
                lines.append(f"{record}{serial:5d} {_pdb_name(name, elements[name])} {resname:>3s} {chain[key]}"
                             f"{rx.author_number(key, i):4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00"
                             f"          {elements[name]:>2s}")
        lines.append("TER")
    if serial > 99999:
        raise RuntimeError("the complex has too many atoms for a PDB file")
    numbers = [int(n) for lig in rx.ligands.values() for n in lig.numbers if n.isdigit()]
    unique = len(set(numbers)) == len(numbers)       # map numbers of one reaction SMILES stay as they are
    fresh = iter(range(max(numbers, default=0) + 1, 100000))
    parts, taken = [], set(_AMINO_ACIDS)
    for key, lig in rx.ligands.items():
        residue = model[rx.ligand_chain[key]][0][1]
        mol, names = _molecule(lig, residue)
        by_name = {v: int(k) for k, v in lig.numbers.items() if k.isdigit()} if unique else {}
        maps = {by_name[n] if n in by_name else next(fresh): i for i, n in enumerate(names)}
        resname = lig.value if lig.kind == "ccd" and len(lig.value) <= 3 else "LIG"
        k = 1
        while lig.kind != "ccd" and resname in taken:
            k += 1
            resname = f"LG{k}"
        taken.add(resname)
        atom_names = _names(mol, {i: n for i, n in enumerate(names)} if lig.kind == "ccd" else None)
        parts.append((Component(mol, Chem.MolToSmiles(Chem.RemoveHs(mol)), maps, resname, chain[key], 1, atom_names,
                                in_receptor=True, label=f"{key}, {label}"),
                      mol.GetConformer().GetPositions()))
    out = write_state("\n".join(lines) + "\n", parts, pdb)
    components = [c for c, _ in parts]
    # not checked: a group of the enzyme written as a ligand, whose bond to the protein would count as a clash, and a
    # molecule with a metal, whose bonds a PDB file cannot express
    joined = {chain[a.split("@")[0]] for a, _ in rx.bonds}
    checks = []
    for c in components:
        if c.chain in joined or any(a.GetAtomicNum() in IONIC_RADII_A for a in c.mol.GetAtoms()):
            checks.append({"residue": c.residue, "smiles": c.smiles, "ok": None, "failed": {}})
        else:
            checks.append(validate_component(out, c.smiles, c.residue))
    return {"pdb": str(out), "chains": chain, "checks": checks, "components": _component_table(components),
            "substrate": parts[list(rx.ligands).index(rx.substrate)][1]}


def write_complex(rx: Reaction, chosen: dict, out_dir: Path) -> dict:
    """``complex_R.pdb`` with the author's residue numbers, ``components.json`` and ``pocket.json``."""
    out_dir.mkdir(exist_ok=True)
    made = write_model(rx, read_model(Path(chosen["model"])), chosen["chains"], out_dir / "complex_R.pdb", chosen["model"])
    (out_dir / "components.json").write_text(json.dumps({"R": made["components"]}, indent=2) + "\n")
    size = np.maximum(np.ptp(made["substrate"], axis=0) + 12.0, 20.0)
    (out_dir / "pocket.json").write_text(json.dumps(
        {"pocket_center": [round(float(v), 3) for v in made["substrate"].mean(0)],
         "pocket_size": [round(float(v), 3) for v in size]}, indent=2) + "\n")
    return {"pdb": made["pdb"], "components_json": str(out_dir / "components.json"),
            "pocket_json": str(out_dir / "pocket.json"), "chains": made["chains"], "checks": made["checks"]}


def summary(result: dict) -> str:
    """A few lines for the terminal."""
    out = [f"{name}: {s['fit']} of {s['models']} models have the reactive geometry, the right stereochemistry and no clash"
           for name, s in result["stages"].items()]
    if result["status"] == "prepared":
        out.append("inputs written: " + ", ".join(result["inputs"].values()))
    elif result.get("chosen"):
        c = result["chosen"]
        out.append(f"chosen: {c['model']} (confidence {c['confidence']:.3f}; {c['geometry']})")
        if result["status"] == "uncertain":
            out.append(f"NOT accepted: the free models do not agree on the place of the substrate (median distance "
                       f"{c['spread_A']} A, limit {COFOLD_SPREAD_A} A). The model is only a candidate")
        else:
            out.append(f"the free models agree on the place of the substrate (median distance {c['spread_A']} A)")
        out.append(f"complex: {result['complex']['pdb']}")
        if result["stage"] == "restrained":
            out.append(result["note"])
    else:
        best = min((r for s in result["stages"].values() for r in s["rows"]),
                   key=lambda r: (r["missed"], r["clashes"], len(r["wrong_stereo"]), -r["confidence"]))
        out.append(f"no model fits; the closest misses {best['missed']} condition(s) and has {best['clashes']} "
                   f"clash(es) and {len(best['wrong_stereo'])} wrong stereocentre(s): {best['geometry']} "
                   f"({best['model']}). The limits are in docs/cofold.md")
    return "\n".join(out + [f"warning: {w}" for w in result["warnings"]])


__all__ = ["DefinitionError", "boltz_python", "choose", "cofold", "predict", "summary", "write_complex", "write_model"]
