"""Validate and package one existing complex for human review before MD."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .validation.qmmm_oracle import parse_residue_id
from .validation.structure_check import validate_complex, validate_component


def _check_atom_table(complex_pdb: Path, components: list[dict], checks: list[dict]) -> None:
    """Compare the atom table with the residue and the mapped SMILES: elements, neighbours, bond orders, charges."""
    from collections import Counter

    from rdkit import Chem

    from .validation.structure_check import _filter_by_chain, _load_mol_from_pdb

    def roles(mol, number):
        """{map number: (charge, bond orders to the heavy neighbours by map number)}; aromatic bonds are 1.5."""
        return {number[a.GetIdx()]: (a.GetFormalCharge(), {
            number[b.GetOtherAtomIdx(a.GetIdx())]: b.GetBondTypeAsDouble() for b in a.GetBonds()
            if b.GetOtherAtomIdx(a.GetIdx()) in number}) for a in mol.GetAtoms() if a.GetIdx() in number}

    mol = _load_mol_from_pdb(complex_pdb, proximityBonding=False)
    present: dict[str, dict] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        info = atom.GetPDBResidueInfo()
        key = f"{info.GetChainId().strip()}:{info.GetResidueNumber()}{info.GetInsertionCode().strip()}"
        present.setdefault(key, {})[info.GetName().strip()] = atom
    numbers = Counter(a["map"] for c in components for a in c["atoms"])
    for c, check in zip(components, checks):
        names = {a["name"]: a["map"] for a in c["atoms"]}
        heavy = present.get(residue_id_text(c["residue"]), {})
        ref = Chem.MolFromSmiles(c.get("mapped_smiles", c["smiles"]))
        ref_numbers = [a.GetAtomMapNum() for a in ref.GetAtoms() if a.GetAtomicNum() > 1] if ref else []
        by_index = {a.GetIdx(): names[name] for name, a in heavy.items() if name in names}
        expected = {}
        if ref:
            for a in ref.GetAtoms():
                if a.GetAtomicNum() > 1:
                    expected[a.GetAtomMapNum()] = (a.GetAtomicNum(), {
                        n.GetAtomMapNum() for n in a.GetNeighbors() if n.GetAtomicNum() > 1
                    })
        problem = {}
        if names.keys() != heavy.keys() or len(names) != len(c["atoms"]):
            problem["names"] = sorted(names.keys() ^ heavy.keys()) or "repeated"
        if (any(not isinstance(n, int) or n < 1 or numbers[n] != 1 for n in names.values())
                or (any(ref_numbers) and set(names.values()) != set(ref_numbers))):
            problem["map_numbers"] = "use each heavy-atom map in the SMILES once"
        mismatched = []
        for name, atom in heavy.items():
            if name not in names:
                continue
            actual = (atom.GetAtomicNum(), {
                by_index[n.GetIdx()] for n in atom.GetNeighbors() if n.GetIdx() in by_index
            })
            if any(ref_numbers) and actual != expected.get(names[name]):
                mismatched.append(name)
        if mismatched:
            problem["element_or_neighbours"] = sorted(mismatched)
        elif any(ref_numbers) and not problem:
            chain, number, icode = parse_residue_id(c["residue"])
            residue = _filter_by_chain(mol, chain, f"{number}{icode}")
            try:
                Chem.SanitizeMol(residue)
            except ValueError:
                pass            # reported by the checks of the residue
            else:
                written = roles(residue, {a.GetIdx(): names[a.GetPDBResidueInfo().GetName().strip()]
                                          for a in residue.GetAtoms() if a.GetAtomicNum() > 1})
                wanted = roles(ref, {a.GetIdx(): a.GetAtomMapNum() for a in ref.GetAtoms() if a.GetAtomicNum() > 1})
                wrong = sorted(name for name, m in names.items() if written[m] != wanted[m])
                if wrong:
                    problem["bond_orders_or_charges"] = wrong
        check["mapped_graph_checked"] = any(ref_numbers)
        if problem:
            check["ok"] = False
            check["failed"]["atom_table"] = {"error": "the atom table does not match the mapped SMILES", **problem}


def residue_id_text(value: str) -> str:
    chain, number, icode = parse_residue_id(value)
    return f"{chain}:{number}{icode}"


def prepare_handoff(complex_pdb: Path, smiles: str | None, out_dir: Path, *,
                    ligand_chain: str = "X", ligand_resseq: int | str | None = None,
                    components: list[dict] | None = None,
                    sources: tuple[Path, ...] = ()) -> dict:
    """Write a new, self-contained candidate bundle, retaining rejected evidence."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing populated output directory: {out_dir}")
    inputs = [complex_pdb, *sources]
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"input file missing: {path}")
    if components is not None:
        checks = [validate_component(complex_pdb, c["smiles"], c["residue"], linked=c["part_of_protein"])
                  for c in components]
        _check_atom_table(complex_pdb, components, checks)
        ok = bool(checks) and all(c["ok"] for c in checks)
        validation = {"overall_ok": ok, "components": checks}
        mapping, provenance = components, {}
        ligands = "; ".join(f"{c['resname']} {c['residue']} `{c['smiles']}`" for c in components)
        n_mapped = sum(len(c["atoms"]) for c in components)
    else:
        result = validate_complex(complex_pdb, smiles, ligand_chain=ligand_chain, ligand_resseq=ligand_resseq)
        ok, validation = result.overall_ok, result.to_json()
        mapping, provenance = result.atom_mapping, result.provenance
        where = f"chain {ligand_chain}" + ("" if ligand_resseq is None else f" residue {ligand_resseq}")
        ligands, n_mapped = f"{where}; SMILES `{smiles}`", len(mapping)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(complex_pdb, out_dir / "candidate.pdb")
    source_records = []
    for i, path in enumerate(sources, start=1):
        target = out_dir / f"source_{i}{path.suffix}"
        shutil.copyfile(path, target)
        source_records.append({"original_path": str(path.resolve()), "file": target.name,
                               "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    (out_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    (out_dir / "atom_mapping.json").write_text(json.dumps(mapping, indent=2) + "\n")
    manifest = {
        "schema_version": 1,
        "status": "candidate_for_review" if ok else "rejected",
        "complex": "candidate.pdb", "ligand_chain": ligand_chain if components is None else None,
        "ligand_resseq": ligand_resseq,
        # ready to paste under `components:` of an mdflow-input spec
        "mdflow_components": None if components is None else [
            {"from": {k: v for k, v in zip(("chain", "resseq", "icode"), parse_residue_id(c["residue"]))
                      if k != "icode" or v},
             "smiles": c["smiles"], "resname": c["resname"]}
            for c in components if not c["part_of_protein"]],
        "smiles": smiles, "validation": "validation.json",
        "atom_mapping": "atom_mapping.json", "sources": source_records,
        "provenance": provenance,
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(out_dir.iterdir()) if p.is_file()},
        "next": "human review of chemistry, missing components, waters/metals and atom identity; then mdflow",
    }
    (out_dir / "REPORT.md").write_text(
        "# Enzyme complex candidate\n\n"
        f"Status: {manifest['status']}\n\n"
        f"Ligand: {ligands}\n\n"
        f"Structural checks: {'passed' if ok else 'failed'}; "
        f"mapped heavy atoms: {n_mapped}.\n\n"
        "See validation.json for every check and handoff.json for hashes and sources. "
        "NAC distances are informational, not proof of a reactive pose.\n\n"
        "Review required: chemical state and mechanism; full component inventory; "
        "cofactor/water/metal placement; symmetric atom identities; alternatives and selection. "
        "No MD or reaction calculation has been authorized by this bundle.\n"
    )
    manifest["files_sha256"]["REPORT.md"] = hashlib.sha256((out_dir / "REPORT.md").read_bytes()).hexdigest()
    (out_dir / "handoff.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
