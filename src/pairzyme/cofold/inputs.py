"""Input files of Boltz-2 for a reaction, with and without the restraints of RGI-toolkit."""
from __future__ import annotations

import math

from ..defaults import COFOLD_IN_LINE_TARGET_DEG, COFOLD_WINDOW_A
from .reaction import DefinitionError, Reaction


def _select(rx: Reaction, t: str) -> str:
    chain, i, name = rx.atom(t)
    residue = f" and resid {i}" if ":" in t.split("@")[0] else ""
    return f"chain {chain}{residue} and name {name}"


def restraints(rx: Reaction) -> dict:
    """Flat-bottomed restraints for the reacting atoms, plus the overlap and conformer terms."""
    out = {
        "verbose": True, "gpu": True, "max_iter": 100, "method": "CG",
        "conformer_restraints_config": {
            "start_sigma": 1.0, "relax_force_field": {"ligand": "uff"},
            "vdw": {"weight": 1, "mode": "intermolecular", "scale": 0.775}},
    }
    distances, angles, custom = [], [], []
    for n, c in enumerate(rx.contacts):
        low, high = COFOLD_WINDOW_A[rx.contact_kind(c)]
        if c.get("a_any_of"):            # the closest of several atoms: a smooth minimum of their distances
            atoms = {f"A{i}": _select(rx, t) for i, t in enumerate(c["a_any_of"])}
            closest = "(" + " + ".join(f"distance({k},B)**-12" for k in atoms) + ")**(-1/12)"
            custom.append({"name": f"any{n}", "selections": {**atoms, "B": _select(rx, c["b"])},
                           "energy": f"flat_bottomed({closest},{low},{high})"})
        else:
            distances.append({"atom_selection1": _select(rx, c["a"]), "atom_selection2": _select(rx, c["b"]),
                              "flat-bottomed": {"target_distance1": low, "target_distance2": high}})
    for a in rx.angles:
        entry: dict = {f"atom_selection{i}": _select(rx, a[k]) for i, k in enumerate("abc", 1)}
        if a["type"] == "inline":
            entry["flat-bottomed1"] = {"target_angle1": COFOLD_IN_LINE_TARGET_DEG}
        else:
            entry["flat-bottomed"] = {"target_angle1": 85.0, "target_angle2": 115.0}
        angles.append(entry)
    for a, b in rx.bonds:                # Boltz-2 gets the bond as well, but does not hold its length
        length = rx.bond_length(a, b)
        distances.append({"atom_selection1": _select(rx, a), "atom_selection2": _select(rx, b),
                          "flat-bottomed": {"target_distance1": round(0.96 * length, 3), "target_distance2": round(1.04 * length, 3)}})
    diatomic = [(key, lig) for key, lig in rx.ligands.items()
                if lig.mol.GetNumAtoms() == 2 and lig.mol.GetNumBonds() == 1]
    if diatomic:                         # 2-heavy-atom ligands skip conformer_restraints, so hold their single bond
        from rdkit.Chem import rdDistGeom
        for key, lig in diatomic:
            bm = rdDistGeom.GetMoleculeBoundsMatrix(lig.mol)
            mid = 0.5 * (float(bm[1, 0]) + float(bm[0, 1]))
            ch = rx.ligand_chain[key]
            distances.append({
                "atom_selection1": f"chain {ch} and name {lig.names[0]}",
                "atom_selection2": f"chain {ch} and name {lig.names[1]}",
                "flat-bottomed": {"target_distance1": round(0.96 * mid, 3), "target_distance2": round(1.04 * mid, 3)},
            })
    for n, (centre, source, x, y, sign) in enumerate(rx.faces()):
        custom.append({
            "name": f"face{n}",
            "selections": {"S": _select(rx, source), "C": _select(rx, centre), "X": _select(rx, x), "Y": _select(rx, y)},
            "energy": f"flat_bottomed(wrap(dihedral(S,C,X,Y) - ({sign * math.pi / 2:.6f})),-0.610865,0.610865)"})
    for key, rows in (("distance_restraints_config", distances), ("angle_restraints_config", angles),
                      ("custom_restraints_config", custom)):
        if rows:
            out[key] = rows
    return out


def boltz_input(rx: Reaction, *, restrained: bool, msa_server: bool = False) -> dict:
    """The YAML document for ``boltz predict``."""
    sequences = []
    for key, p in rx.proteins.items():
        entry = {"id": rx.protein_chain[key], "sequence": p["sequence"]}
        if p.get("msa"):
            entry["msa"] = str(p["msa"])
        elif not msa_server:
            raise DefinitionError(f"protein {key} has no msa: give the path of an a3m file, `empty` for none (less "
                                  "accurate), or --use-msa-server, which sends the sequence to the ColabFold server")
        if p.get("modifications"):
            entry["modifications"] = [{"position": x["index"], "ccd": x["ccd"]} for x in p["modifications"]]
        sequences.append({"protein": entry})
    for key, lig in rx.ligands.items():
        entry = {"id": rx.ligand_chain[key], lig.kind: lig.value}
        if restrained and lig.mol.GetNumAtoms() > 2:
            entry["conformer_restraints"] = True
        sequences.append({"ligand": entry})
    doc: dict = {"version": 1, "sequences": sequences}
    if rx.bonds:
        doc["constraints"] = [{"bond": {f"atom{n}": list(rx.atom(t)) for n, t in enumerate(b, 1)}} for b in rx.bonds]
    if restrained:
        doc["restraints_config"] = restraints(rx)
    return doc
