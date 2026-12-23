"""CONECT records and formal charges of ligand residues, taken from SMILES."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from rdkit import Chem

from .pose_select import COV_R, BondAssignError, conect_lines, smiles_graph
from .validation.qmmm_oracle import parse_residue_id, residue_id
from .validation.structure_io import pdb_element, read_as_pdb_text, require_single_model


def _residues(lines: list[str]) -> dict[str, dict[str, list[dict]]]:
    """{residue name: {columns 18-27: atoms}}"""
    out: dict[str, dict[str, list[dict]]] = {}
    for k, line in enumerate(lines):
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        name = line[12:16].strip()
        out.setdefault(line[17:20].strip(), {}).setdefault(line[17:27], []).append({
            "line": k, "serial": int(line[6:11]), "name": name,
            "elem": pdb_element(line), "residue": residue_id(line),
            "xyz": np.array([float(line[i:i + 8]) for i in (30, 38, 46)]),
        })
    return out


def _by_distance(atoms: list[dict], multiplier: float) -> list[tuple[int, int, int]]:
    bonds = []
    periodic = Chem.GetPeriodicTable()
    radii = [COV_R[a["elem"]] if a["elem"] in COV_R else periodic.GetRcovalent(a["elem"].capitalize())
             for a in atoms]
    for i, a in enumerate(atoms):
        for j in range(i + 1, len(atoms)):
            b = atoms[j]
            if a["elem"] == b["elem"] == "H":
                continue
            d = float(np.linalg.norm(a["xyz"] - b["xyz"]))
            if 0.4 < d < (radii[i] + radii[j]) * multiplier:
                bonds.append((i, j, 1))
    return bonds


_ATOM = r"(?:[^:-]?:-?\d+[A-Za-z]?:[^:-]+|[^:-]+:[^:-]+)"      # the residue number may be negative
_CROSS_BOND = re.compile(rf"({_ATOM})-({_ATOM})")


def _find_atom(residues: dict, spec: str) -> dict:
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) == 2:
        hits = [a for atoms in residues.get(parts[0], {}).values()
                for a in atoms if a["name"] == parts[1]]
    elif len(parts) == 3:
        chain, number, icode = parse_residue_id(":".join(parts[:2]))
        label = f"{chain}:{number}{icode}"
        hits = [a for group in residues.values() for atoms in group.values() for a in atoms
                if a["residue"] == label and a["name"] == parts[2]]
    else:
        raise ValueError(f"cross-bond atom must be RES:ATOM or CHAIN:RESSEQ:ATOM, got {spec!r}")
    if len(hits) != 1:
        raise ValueError(f"cross-bond atom {spec!r} matches {len(hits)} atoms, need 1")
    return hits[0]


def _with_charge(line: str, element: str, charge: int) -> str:
    """The atom line with its element and formal charge columns (77-80) set."""
    text = f"{abs(charge)}{'+' if charge > 0 else '-'}" if charge else ""
    return (line[:76].ljust(76) + f"{element:>2s}" + text).rstrip()


def add_ligand_conect(pdb_in: Path, pdb_out: Path, residues, cross_bonds=(), *,
                      bond_multiplier: float = 1.30, distance_bonds: bool = False) -> dict:
    """Write ``pdb_out`` with the bonds, bond orders and charges of each ``RESNAME:SMILES``.

    Every residue of the name is matched on its own. CONECT records that are
    not inside a named residue are kept.
    """
    from .receptor.curator import _resolve_altlocs

    text = read_as_pdb_text(pdb_in)
    require_single_model(text, Path(pdb_in).name)
    lines = _resolve_altlocs(text)[0].splitlines()
    found = _residues(lines)
    messages: list[str] = []
    named: dict[int, str] = {}       # serial -> residue
    new_lines: list[str] = []
    n_bonds = 0
    for spec in residues:
        resname, sep, smiles = spec.partition(":")
        resname, smiles = resname.strip(), smiles.strip()
        if not sep or not smiles:
            raise ValueError(f"--residue must be 'RESNAME:SMILES', got {spec!r}")
        if resname not in found:
            raise ValueError(f"no residue {resname!r} in {pdb_in}")
        for key, atoms in found[resname].items():
            label = f"{resname} {key[4:].strip()}"
            if distance_bonds:
                bonds = _by_distance(atoms, bond_multiplier)
                source = "distances, single bonds only"
            else:
                try:
                    bonds, charges = smiles_graph(
                        [a["elem"] for a in atoms], np.array([a["xyz"] for a in atoms]), smiles,
                        multiplier=bond_multiplier)
                except BondAssignError as exc:
                    raise ValueError(f"{label}: the SMILES does not match ({exc})") from exc
                source = "SMILES"
                for i, atom in enumerate(atoms):
                    lines[atom["line"]] = _with_charge(lines[atom["line"]], atom["elem"],
                                                       charges.get(i, 0))
            named.update({a["serial"]: key for a in atoms})
            new_lines += conect_lines(bonds, [a["serial"] for a in atoms])
            n_bonds += len(bonds)
            messages.append(f"{label}: {len(bonds)} bonds from {source}")
    for spec in cross_bonds:
        ends = _CROSS_BOND.fullmatch(spec.strip())
        if ends is None:
            raise ValueError(f"--cross-bond must be two atoms, RES:ATOM or CHAIN:RESSEQ:ATOM, joined by '-', "
                             f"got {spec!r}")
        a, b = _find_atom(found, ends.group(1)), _find_atom(found, ends.group(2))
        new_lines.append(f"CONECT{a['serial']:5d}{b['serial']:5d}")
        n_bonds += 1
        messages.append(f"{spec}: bond between residues")
    present = {a["serial"] for group in found.values() for atoms in group.values() for a in atoms}
    kept = []
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        serials = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5) if line[i:i + 5].strip()]
        # bonds inside the named residues are replaced and references to absent
        # atoms are dropped; everything else stays
        partners = [s for s in serials[1:]
                    if s in present and not (serials[0] in named and named[serials[0]] == named.get(s))]
        if partners and serials[0] in present:
            kept.append("CONECT" + "".join(f"{s:5d}" for s in (serials[0], *partners)))
    body = [ln for ln in lines if not ln.startswith("CONECT")]
    end = next((i for i, ln in enumerate(body) if ln.strip() == "END"), len(body))
    out = body[:end] + kept + new_lines + (body[end:] or ["END"])
    Path(pdb_out).write_text("\n".join(out) + "\n")
    return {"n_bonds": n_bonds, "messages": messages}
