"""Turn a reviewed complex into mdflow input: charge state, placed metals/waters, system.yaml.

`build_mdflow_input` reads a spec (YAML) that names, for one docked or curated
complex, the protein chains to keep, every non-protein component with the SMILES
of its intended charge/protonation state, and optional atoms (metal ions,
coordinating waters) copied from a cited structure. It writes:

  complex_md.pdb          protein heavy atoms + components with H + placed atoms
  components/RES.pdb      each component with H and unique atom names
  components/RES.prep, frcmod.RES   only with ``parameterize`` (antechamber; GAFF2, or GAFF with ``bcc``)
  system.yaml             mdflow config skeleton (input, custom parameters, overrides)
  restraints.request.json restraint atoms with their coordinates in complex_md.pdb
  mdflow_input.json       charges, stereo check, placement report, hashes, next steps

Every residue of the complex must be a component or listed under ``omit``;
disulfides are carried over as SSBOND records.

mdflow numbers residues of its tleap topology sequentially and places ions
before solvent, so a water's residue number is known only after ``mdflow run
--to prepare``. ``resolve_restraints`` therefore matches every requested atom
by coordinates in the prepared PDB and writes the restraints into system.yaml.

Nothing here validates force-field parameters or the chemistry of the chosen
state; those remain review items (see the md-ligand-parameters guidance).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import shutil
import string
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import gemmi
import numpy as np
import yaml

from .validation.qmmm_oracle import parse_residue_id
from .validation.structure_io import decode_pdb_number, encode_pdb_number, pdb_element, read_as_pdb_text

METALS = {"LI", "NA", "K", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD"}
COORDINATION_A = 2.6  # as the default of `within` for atoms near a metal
WATER_NAMES = {"WAT", "HOH", "H2O", "TIP3", "SOL"}
# AMBER residue names for protonation states that tleap builds from heavy atoms
PROTONATION_STATES = {
    "ASP": {"ASP", "ASH"}, "GLU": {"GLU", "GLH"}, "LYS": {"LYS", "LYN"},
    "HIS": {"HIS", "HID", "HIE", "HIP"}, "CYS": {"CYS", "CYM"},
}
for _k, _v in list(PROTONATION_STATES.items()):
    for _n in _v:
        PROTONATION_STATES.setdefault(_n, _v)


# --------------------------------------------------------------------------- PDB


@dataclass
class Atom:
    record: str
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    altloc: str
    xyz: np.ndarray
    element: str
    reskey: str = ""  # PDB columns 18-27
    charge: int = 0

    @property
    def is_h(self) -> bool:
        return self.element.upper() in ("H", "D")


def read_pdb(path: Path, *, text: str | None = None) -> list[Atom]:
    atoms: list[Atom] = []
    for line in (read_as_pdb_text(path) if text is None else text).splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atoms.append(Atom(
            record=line[:6].strip(), name=line[12:16].strip(), resname=line[17:20].strip(),
            chain=line[21:22].strip(), resseq=decode_pdb_number(line[22:26]), icode=line[26:27].strip(),
            altloc=line[16:17].strip(),
            xyz=np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]),
            element=pdb_element(line).capitalize(), reskey=line[17:27]))
    return atoms


def _fmt_name(name: str, element: str) -> str:
    if len(name) >= 4 or len(element) == 2:
        return f"{name:<4s}"[:4]
    return f" {name:<3s}"


def pdb_line(serial: int, a: Atom) -> str:
    charge = f"{abs(a.charge)}{'+' if a.charge > 0 else '-'}" if a.charge else ""
    return (f"{a.record:<6s}{serial % 100000:5d} {_fmt_name(a.name, a.element)} {a.resname:>3s} "
            f"{a.chain or ' '}{encode_pdb_number(a.resseq, 4)}{a.icode or ' '}   "
            f"{a.xyz[0]:8.3f}{a.xyz[1]:8.3f}{a.xyz[2]:8.3f}  1.00  0.00          {a.element:>2s}{charge}\n")


def _select(atoms: list[Atom], sel: dict) -> list[Atom]:
    out = []
    for a in atoms:
        if "chain" in sel and a.chain != str(sel["chain"]):
            continue
        if "resname" in sel and a.resname != str(sel["resname"]):
            continue
        if "resseq" in sel and a.resseq != int(sel["resseq"]):
            continue
        if "icode" in sel and a.icode != str(sel["icode"]):
            continue
        if "name" in sel and a.name != str(sel["name"]):
            continue
        out.append(a)
    return out


def _place(a: Atom) -> str:
    """CHAIN:RESSEQ, with the insertion code: how a residue is named in the selectors."""
    return f"{a.chain}:{a.resseq}{a.icode}"


def parse_selector(sel: str) -> tuple[str, int, str]:
    """`A:277@OG` -> ('A', 277, 'OG')."""
    if ":" not in sel or "@" not in sel:
        raise ValueError(f"atom selector must look like CHAIN:RESSEQ@NAME: {sel!r}")
    chain, rest = sel.split(":", 1)
    resseq, name = rest.split("@", 1)
    return chain.strip(), int(resseq), name.strip()


# --------------------------------------------------------------------------- components


def build_component(atoms: list[Atom], smiles: str, resname: str, chain: str, resseq: int):
    """Heavy atoms of one residue + intended SMILES -> atoms with H and names, bonds, charge, stereo check."""
    return _build_component(atoms, smiles, resname, chain, resseq)[:4]


def _resolve_smarts_selector(sel: str, comp_mols: dict) -> str:
    """``X:1@smarts:<SMARTS>`` -> ``X:1@<name>`` of the SMARTS's first atom in that component.

    Ligand atom names are set by docking, so restraints on ligand atoms can be
    written before docking by SMARTS. The first atom must be unique.
    """
    if "@smarts:" not in sel:
        return sel
    from rdkit import Chem

    head, smarts = sel.split("@smarts:", 1)
    chain, _, resseq = head.partition(":")
    key = f"{chain.strip()}:{resseq.strip()}"
    if key not in comp_mols:
        raise ValueError(f"restraint selector {sel!r}: {head} is not a component")
    patt = Chem.MolFromSmarts(smarts)
    if patt is None:
        raise ValueError(f"restraint selector {sel!r}: invalid SMARTS")
    molh, c_atoms = comp_mols[key]
    firsts = sorted({m[0] for m in molh.GetSubstructMatches(patt, uniquify=False)})
    if len(firsts) != 1:
        raise ValueError(f"restraint selector {sel!r}: the SMARTS's first atom matches "
                         f"{len(firsts)} atoms (need 1)")
    return f"{key}@{c_atoms[firsts[0]].name}"


def _build_component(atoms: list[Atom], smiles: str, resname: str, chain: str, resseq: int):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    heavy = [a for a in atoms if not a.is_h]
    if not heavy:
        raise ValueError(f"component {resname}: no heavy atoms selected")
    names = [a.name for a in heavy]
    if len(set(names)) != len(names):
        raise ValueError(f"component {resname}: duplicate heavy-atom names {names}")
    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None:
        raise ValueError(f"component {resname}: invalid SMILES {smiles!r}")
    tmpl_heavy = Chem.RemoveHs(tmpl)
    if tmpl_heavy.GetNumAtoms() != len(heavy):
        raise ValueError(f"component {resname}: {len(heavy)} heavy atoms in the structure, "
                         f"{tmpl_heavy.GetNumAtoms()} in the SMILES")
    if len(heavy) == 1:
        element = tmpl_heavy.GetAtomWithIdx(0).GetSymbol()
        if heavy[0].element.upper() != element.upper():
            raise ValueError(f"component {resname}: structure has {heavy[0].element}, SMILES has {element}")
        mol = Chem.Mol(tmpl_heavy)
        conf = Chem.Conformer(1)
        conf.SetAtomPosition(0, tuple(heavy[0].xyz))
        mol.AddConformer(conf)
    else:
        block = "".join(pdb_line(i + 1, replace(a, record="HETATM", resname="LIG", chain="X",
                                                resseq=1, icode=""))
                        for i, a in enumerate(heavy)) + "END\n"
        mol = Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False, proximityBonding=True)
        if mol is None:
            raise ValueError(f"component {resname}: RDKit could not read the residue")
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(tmpl_heavy, mol)
        except ValueError as exc:
            raise ValueError(f"component {resname}: structure does not match the SMILES graph ({exc})") from exc
    Chem.SanitizeMol(mol)  # bond orders, formal charges and H counts come from the template
    match = mol.GetSubstructMatch(tmpl_heavy)
    molh = Chem.AddHs(mol, addCoords=True)
    want_h = sum(a.GetTotalNumHs() for a in tmpl_heavy.GetAtoms())
    got_h = molh.GetNumAtoms() - mol.GetNumAtoms()
    if want_h != got_h:
        raise ValueError(f"component {resname}: {got_h} H added, the SMILES has {want_h}")
    # stereo: CIP labels (new labeler) from 3D vs SMILES
    from rdkit.Chem import rdCIPLabeler
    Chem.AssignStereochemistryFrom3D(molh)
    rdCIPLabeler.AssignCIPLabels(molh)
    rdCIPLabeler.AssignCIPLabels(tmpl_heavy)
    stereo = []
    for t_idx, m_idx in enumerate(match):
        t_atom = tmpl_heavy.GetAtomWithIdx(t_idx)
        want = t_atom.GetProp("_CIPCode") if t_atom.HasProp("_CIPCode") else None
        if want is None:
            continue
        m_atom = molh.GetAtomWithIdx(m_idx)
        got = m_atom.GetProp("_CIPCode") if m_atom.HasProp("_CIPCode") else None
        stereo.append({"atom": names[m_idx], "smiles": want, "structure": got, "ok": want == got})
    for bond in tmpl_heavy.GetBonds():
        if not bond.HasProp("_CIPCode"):
            continue
        i, j = match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()]
        mb = molh.GetBondBetweenAtoms(i, j)
        got = mb.GetProp("_CIPCode") if mb.HasProp("_CIPCode") else None
        want = bond.GetProp("_CIPCode")
        stereo.append({"atom": f"{names[i]}={names[j]}", "smiles": want, "structure": got, "ok": want == got})
    # names: heavy keep the input names, H become H1..Hn
    out: list[Atom] = []
    conf = molh.GetConformer()
    n_h = 0
    for atom in molh.GetAtoms():
        i = atom.GetIdx()
        if i < len(heavy):
            nm, el = names[i], heavy[i].element
        else:
            n_h += 1
            nm, el = f"H{n_h}", "H"
        p = conf.GetAtomPosition(i)
        out.append(Atom("HETATM", nm, resname, chain, resseq, "", "", np.array([p.x, p.y, p.z]), el,
                        charge=atom.GetFormalCharge()))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molh.GetBonds()]
    return out, bonds, Chem.GetFormalCharge(molh), stereo, molh


def write_component_pdb(path: Path, atoms: list[Atom], bonds) -> None:
    lines = [pdb_line(i + 1, a) for i, a in enumerate(atoms)]
    neigh: dict[int, list[int]] = {}
    for i, j in bonds:
        neigh.setdefault(i, []).append(j)
        neigh.setdefault(j, []).append(i)
    for i in sorted(neigh):
        partners = sorted(neigh[i])
        for k in range(0, len(partners), 4):
            lines.append("CONECT" + f"{i + 1:5d}" + "".join(f"{j + 1:5d}" for j in partners[k:k + 4]) + "\n")
    Path(path).write_text("".join(lines) + "END\n")


# --------------------------------------------------------------------------- placed atoms


def _kabsch(P: np.ndarray, Q: np.ndarray):
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    rmsd = float(np.sqrt((((P - pc) @ R.T + qc - Q) ** 2).sum(1).mean()))
    return (lambda x: R @ (np.asarray(x) - pc) + qc), rmsd


def place_atoms(spec: dict, base: Path, complex_atoms: list[Atom], out_atoms: list[Atom]) -> tuple[list[Atom], dict]:
    """Copy atoms from a cited structure by a local backbone fit, then optionally adjust them."""
    from scipy.optimize import minimize

    src_path = (base / spec["source"]).resolve()
    if not spec.get("citation"):
        raise ValueError("placed.citation is required: name the model or structure the atoms come from")
    src = read_pdb(src_path)
    offset = int(spec.get("resseq_offset", 0))
    chain_map = {str(k): str(v) for k, v in (spec.get("chain_map") or {}).items()}
    radius = float(spec.get("fit_radius", 10.0))
    picked = []
    for entry in spec["atoms"]:
        sel = dict(entry["select"])
        near = sel.pop("near", None)
        within = float(sel.pop("within", 2.6))
        cand = _select(src, sel)
        if near is not None:
            anchors = [a.xyz for a in _select(src, dict(near))]
            if not anchors:
                raise ValueError(f"placed atom {entry}: 'near' selects nothing in the source")
            cand = [a for a in cand if min(np.linalg.norm(a.xyz - x) for x in anchors) <= within]
        if len(cand) != 1:
            raise ValueError(f"placed atom {entry['select']}: {len(cand)} atoms selected in the source, need 1")
        picked.append((entry, cand[0]))
    centre = np.mean([a.xyz for _, a in picked], axis=0)
    prot = {(a.chain, a.resseq, a.icode, a.name): a.xyz for a in complex_atoms if a.record == "ATOM"}
    prot_chains = sorted({a.chain for a in complex_atoms if a.record == "ATOM"})
    amino = {(a.chain, a.resseq) for a in src if a.name == "CA" and a.resname not in WATER_NAMES}
    pairs = []
    for a in src:
        if (a.chain, a.resseq) not in amino or a.name not in ("N", "CA", "C", "O"):
            continue
        if np.linalg.norm(a.xyz - centre) > radius:
            continue
        chain = chain_map.get(a.chain, a.chain)
        if not chain and len(prot_chains) == 1:
            chain = prot_chains[0]  # source without chain IDs, complex with one protein chain
        key = (chain, a.resseq - offset, a.icode, a.name)
        if key in prot:
            pairs.append((a.xyz, prot[key]))
    if len(pairs) < 12:
        raise ValueError(f"local fit: only {len(pairs)} backbone atoms matched within {radius} A; "
                         "check resseq_offset / chain_map")
    tf, rmsd = _kabsch(np.array([p for p, _ in pairs]), np.array([q for _, q in pairs]))
    report = {"source": str(src_path), "citation": spec["citation"], "resseq_offset": offset,
              "fit_backbone_atoms": len(pairs), "fit_rmsd_A": round(rmsd, 3), "atoms": []}
    used = {(a.chain, a.resseq) for a in out_atoms}
    free = [c for c in string.ascii_uppercase if c not in {a.chain for a in out_atoms}]
    placed: list[Atom] = []
    for entry, a in picked:
        out_chain = str(entry.get("chain") or free.pop(0))
        resseq = int(entry.get("resseq", 1))
        if (out_chain, resseq) in used:
            raise ValueError(f"placed atom {entry['select']}: chain {out_chain} residue {resseq} already used")
        used.add((out_chain, resseq))
        element = str(entry.get("element") or a.element)
        placed.append(Atom("HETATM", str(entry.get("name", a.name)), str(entry.get("resname", a.resname)),
                           out_chain, resseq, "", "", tf(a.xyz), element))
    # optional adjustment: target distance to listed donors, clearance from every other heavy atom
    by_sel = {f"{_place(a)}@{a.name}": a for a in out_atoms + placed}
    moved = []
    for (entry, _), atom in zip(picked, placed):
        adj = entry.get("adjust")
        fitted = atom.xyz.copy()
        if adj:
            # `min_other` would push a metal away from a donor that is not listed
            listed = set(adj["donors"])
            forgotten = [f"{b.chain}:{b.resseq}@{b.name} ({np.linalg.norm(b.xyz - fitted):.2f} A)" for b in out_atoms
                         if atom.element.upper() in METALS and b.element.upper() in {"O", "N", "S"}
                         and f"{b.chain}:{b.resseq}@{b.name}" not in listed
                         and np.linalg.norm(b.xyz - fitted) <= COORDINATION_A]
            if forgotten:
                raise ValueError(f"placed atom {entry['select']}: {', '.join(forgotten)} also coordinates the metal "
                                 "in the fitted position; add it to adjust.donors")
            donors = [by_sel[d].xyz for d in adj["donors"] if d in by_sel]
            missing = [d for d in adj["donors"] if d not in by_sel]
            if missing:
                raise ValueError(f"adjust donors not found in the output complex: {missing}")
            target = float(adj.get("target", 2.1))
            clear = float(adj.get("min_other", 2.8))
            # clearance from the complex only; distances between placed atoms are set by donors
            others = np.array([b.xyz for b in out_atoms
                               if not b.is_h
                               and not any(np.allclose(b.xyz, d) for d in donors)])

            def energy(x, donors=donors, target=target, clear=clear, others=others, x0=fitted):
                e = sum((np.linalg.norm(x - d) - target) ** 2 for d in donors)
                if len(others):
                    dd = np.linalg.norm(others - x, axis=1)
                    e += 10.0 * float(np.sum(np.clip(clear - dd, 0, None) ** 2))
                return e + 0.01 * float(np.sum((x - x0) ** 2))
            atom.xyz = minimize(energy, fitted).x
        moved.append((atom, fitted, adj))
    for atom, fitted, adj in moved:
        heavy = [b for b in out_atoms + placed if b is not atom and not b.is_h]
        near = sorted((float(np.linalg.norm(b.xyz - atom.xyz)), f"{b.chain}:{b.resseq}@{b.name}", b.resname)
                      for b in heavy)[:6]
        report["atoms"].append({
            "atom": f"{atom.chain}:{atom.resseq}@{atom.name}", "resname": atom.resname,
            "moved_from_fit_A": round(float(np.linalg.norm(atom.xyz - fitted)), 3),
            "adjust": adj or None,
            "nearest_heavy_atoms": [{"atom": s, "resname": r, "distance_A": round(d, 2)} for d, s, r in near]})
    return placed, report


# --------------------------------------------------------------------------- parameters


def parameterize(comp_pdb: Path, resname: str, charge: int, amber_bin: Path | None,
                 charge_method: str = "abcg2") -> dict:
    """antechamber (given charge method) + parmchk2 next to comp_pdb; integer net charge."""
    def tool(name: str) -> str:
        if amber_bin is not None:
            return str(Path(amber_bin) / name)
        found = shutil.which(name)
        if not found:
            raise ValueError(f"{name} not found on PATH; pass --amber-bin")
        return found
    work = comp_pdb.parent
    prep = work / f"{resname}.prep"
    frcmod = work / f"frcmod.{resname}"
    types = _atom_types(charge_method)
    cmd = [tool("antechamber"), "-i", comp_pdb.name, "-fi", "pdb", "-o", prep.name, "-fo", "prepi",
           "-c", charge_method, "-nc", str(charge), "-at", types, "-rn", resname, "-pf", "y"]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    (work / f"antechamber_{resname}.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not prep.is_file():
        sqm = work / "sqm.out"
        if sqm.is_file() and "No convergence in SCF" in sqm.read_text(errors="replace"):
            raise ValueError(
                f"{resname} (charge {charge}): the AM1 calculation for its charges did not converge, which is "
                "common for molecules with several charged groups in vacuum (NADP, CoA, nucleotides). Give prep "
                "and frcmod files for this component: published cofactor parameters, or charges from a QM "
                "calculation. The output is in components/sqm.out")
        raise ValueError(f"antechamber failed for {resname} (exit {r.returncode}); see antechamber_{resname}.log")
    _restore_names(prep, comp_pdb)
    residual = _fix_prepi_charge(prep, charge)
    r2 = subprocess.run([tool("parmchk2"), "-i", prep.name, "-f", "prepi", "-o", frcmod.name, "-s", types],
                        cwd=work, capture_output=True, text=True)
    if r2.returncode != 0 or not frcmod.is_file():
        raise ValueError(f"parmchk2 failed for {resname} (exit {r2.returncode})")
    text = frcmod.read_text()
    penalties = [float(x) for x in re.findall(r"penalty score=\s*([0-9.]+)", text)]
    return {"prep": prep.name, "frcmod": frcmod.name, "charge_method": charge_method, "atom_types": types,
            "rounding_moved_e": round(residual, 4), "frcmod_attn": text.upper().count("ATTN"),
            "max_penalty": max(penalties) if penalties else 0.0,
            "validated": False}


def _atom_types(charge_method: str) -> str:
    """The force field that a charge method belongs to: AM1-BCC was fitted with GAFF, ABCG2 with GAFF2."""
    return "gaff" if charge_method == "bcc" else "gaff2"


def _restore_names(prep: Path, comp_pdb: Path) -> None:
    """Give the atoms of ``prep`` the names of the structure.

    antechamber writes CL1 as Cl1; tleap tells the case, and an atom without a
    template atom has no parameters.
    """
    names = [line[12:16].strip() for line in comp_pdb.read_text().splitlines() if line.startswith(("ATOM", "HETATM"))]
    by_upper = {n.upper(): n for n in names}
    if len(by_upper) != len(names):
        raise ValueError(f"{comp_pdb.name}: atom names that differ only in case")
    text = prep.read_text()
    written = [ln.split()[1] for ln in text.splitlines()
               if len(ln.split()) >= 11 and ln.split()[0].isdigit() and ln.split()[1] != "DUMM"]
    unknown = [n for n in written if n.upper() not in by_upper]
    if unknown:
        raise ValueError(f"{prep.name}: atoms {unknown[:6]} are not atoms of {comp_pdb.name}")
    for n in written:
        want = by_upper[n.upper()]
        if n != want:
            text = re.sub(rf"(?<!\S){re.escape(n)}(?!\S)", want, text)
    prep.write_text(text)


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _fix_prepi_charge(prep: Path, charge: int) -> float:
    """Move the rounding residual of the prepi charges onto the atom with the largest |q|."""
    lines = prep.read_text().splitlines(keepends=True)
    rows = []
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) >= 11 and parts[0].isdigit() and parts[1] != "DUMM" and _is_float(parts[-1]):
            rows.append((i, float(parts[-1])))
    if not rows:
        raise ValueError(f"no atom charges read from {prep}")
    total = sum(q for _, q in rows)
    residual = charge - total
    if abs(residual) > 0.02:
        raise ValueError(f"{prep.name}: charges sum to {total:.4f}, expected {charge}")
    if abs(residual) >= 5e-7:
        i, q = max(rows, key=lambda r: abs(r[1]))
        line = lines[i]
        old = line.rstrip("\n").split()[-1]
        pos = line.rstrip("\n").rfind(old)
        lines[i] = line[:pos] + f"{q + residual:.6f}".rjust(len(old)) + "\n"
        prep.write_text("".join(lines))
    return residual


# --------------------------------------------------------------------------- inventory


def _sel_text(atom: Atom) -> str:
    return f"{atom.resname} {atom.chain or '-'}:{atom.resseq}{atom.icode}"


def _disulfides(text: str, protein: list[Atom]) -> list[tuple[Atom, Atom]]:
    """Cys pairs to bond: SSBOND records of the complex whose residues are both kept.

    Two sulfurs at bonding distance without a record would reach tleap as two
    reduced cysteines, so they stop the build.
    """
    from .receptor.curator import _pair_records, _ssbond_residues

    sulfur = {(a.chain, f"{a.resseq}{a.icode}"): a for a in protein
              if a.name == "SG" and a.resname in {"CYS", "CYX"}}
    pairs = []
    for line in [*text.splitlines(), *_pair_records(text)[0]]:       # also those that only CONECT names
        if line.startswith("SSBOND"):
            ends = _ssbond_residues(line)
            if ends is None:
                raise ValueError(f"SSBOND record does not join two Cys: {line.strip()}")
            found = [sulfur.get((c.strip(), f"{decode_pdb_number(line[i:i+4])}{line[i+4:i+5].strip()}"))
                     for (c, _), i in zip(ends, (17, 31))]
            if all(found):
                pairs.append((found[0], found[1]))
            elif any(found):
                raise ValueError(f"only one Cys of a disulfide is in protein.chains: {line.strip()}")
    declared = {frozenset(id(a) for a in p) for p in pairs}
    atoms = list(sulfur.values())
    for i, a in enumerate(atoms):
        for b in atoms[i + 1:]:
            if frozenset((id(a), id(b))) not in declared and np.linalg.norm(a.xyz - b.xyz) < 2.5:
                raise ValueError(f"{_sel_text(a)} and {_sel_text(b)} SG are at bonding distance without "
                                 "an SSBOND record; add the record or separate them")
    return pairs


def _ssbond_line(k: int, a: Atom, b: Atom) -> str:
    return (f"SSBOND {k:3d} CYS {a.chain or ' '} {encode_pdb_number(a.resseq, 4)}{a.icode or ' '}   "
            f"CYS {b.chain or ' '} {encode_pdb_number(b.resseq, 4)}{b.icode or ' '}\n")


def _in_chain(residue: list[Atom], atoms: list[Atom]) -> bool:
    """True if a peptide bond joins the residue to another one."""
    from .validation.qmmm_oracle import PEPTIDE_BOND_A

    own = {(a.chain, a.resseq, a.icode) for a in residue}
    return any({a.name, b.name} == {"N", "C"} and np.linalg.norm(a.xyz - b.xyz) < PEPTIDE_BOND_A
               for a in residue if a.name in {"N", "C"}
               for b in atoms if b.name in {"N", "C"} and b.chain == a.chain and (b.chain, b.resseq, b.icode) not in own)


def _modified_residues(spec: dict, atoms: list[Atom], chains: list[str]) -> list[dict]:
    """``protein.modified`` entries with their atoms: residues of the chain with their own parameters."""
    out = []
    for entry in (spec.get("protein") or {}).get("modified") or []:
        chain, resseq, icode = parse_residue_id(entry.get("residue", ""))
        hits = [a for a in atoms if (a.chain, a.resseq, a.icode) == (chain, resseq, icode)]
        if not hits or chain not in chains:
            raise ValueError(f"protein.modified: no residue {entry.get('residue')!r} in protein.chains")
        if not _in_chain(hits, atoms):
            raise ValueError(f"protein.modified: {entry['residue']} is not part of the protein chain")
        if not (entry.get("prep") and entry.get("frcmod")):
            raise ValueError(f"protein.modified: give prep and frcmod for {entry['residue']}; a residue of "
                             "the chain cannot be parameterized as a free molecule")
        out.append({**entry, "atoms": hits, "resname": hits[0].resname})
    return out


def _check_inventory(atoms: list[Atom], chains: list[str], used: set, spec: dict) -> dict:
    """Every residue of the complex is a component, listed under ``omit``, or an omitted chain."""
    from .validation.qmmm_oracle import STANDARD_AMINO_ACIDS

    omit = [dict(s) for s in spec.get("omit") or []]
    omitted: set[str] = set()
    left: dict = {}
    other_chains: set[str] = set()
    hits = [0] * len(omit)
    for a in atoms:
        key = (a.chain, a.resseq, a.icode, a.resname)
        if key in used:
            continue
        if a.record == "ATOM" and a.resname in STANDARD_AMINO_ACIDS and a.chain not in chains:
            other_chains.add(a.chain)
            continue
        matched = [i for i, sel in enumerate(omit) if _select([a], sel)]
        for i in matched:
            hits[i] += 1
        if matched:
            omitted.add(_sel_text(a))
        else:
            left[key] = a
    if left:
        names = sorted({_sel_text(a) for a in left.values()})
        shown = ", ".join(names[:8]) + (f" and {len(names) - 8} more" if len(names) > 8 else "")
        raise ValueError(f"residues of the complex are neither in components nor in omit: {shown}. "
                         "List each one, so that nothing is lost without notice")
    unused = [omit[i] for i, n in enumerate(hits) if not n]
    if unused:
        raise ValueError(f"omit entries match nothing: {unused}")
    return {"omitted_residues": sorted(omitted), "omitted_protein_chains": sorted(other_chains)}


# --------------------------------------------------------------------------- main build


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _copy_parameters(entry: dict, base: Path, output: Path, shared: dict) -> dict:
    names = {}
    for kind in ("prep", "frcmod"):
        source = base / entry[kind]
        if not source.is_file():
            raise ValueError(f"{kind}: {source.name} was not found. Give an existing parameter file.")
        key = kind, _sha(source)
        if key not in shared:
            name = f"supplied_{source.name}"
            suffix = 2
            while (output / name).exists():
                name = f"supplied_{suffix}_{source.name}"
                suffix += 1
            shutil.copyfile(source, output / name)
            shared[key] = name
        names[kind] = shared[key]
    return names


def apply_protonation(protein: list[Atom], states: dict) -> list[dict]:
    """Rename protein residues to AMBER protonation-state names, e.g. ``{"A:345": "LYN"}``.

    Only heavy atoms are written, so tleap adds the hydrogens of the named state.
    """
    out = []
    for key, new in states.items():
        try:
            chain, resseq, icode = parse_residue_id(key)
        except ValueError as exc:
            raise ValueError(f"protein.protonation: {exc}") from exc
        res = [a for a in protein if (a.chain, a.resseq, a.icode) == (chain, resseq, icode)]
        if len({a.resname for a in res}) != 1:
            raise ValueError(f"protein.protonation: {key} must match one protein residue. Use CHAIN:RESSEQ.")
        old = res[0].resname
        new = str(new).upper()
        if new not in PROTONATION_STATES.get(old, set()):
            raise ValueError(f"protonation: {key} is {old}; allowed states "
                             f"{sorted(PROTONATION_STATES.get(old, {old}))}, got {new}")
        for a in res:
            a.resname = new
        out.append({"residue": key, "from": old, "to": new})
    return out


def _residues(atoms: list[Atom]) -> list[list[Atom]]:
    """Consecutive atoms of the same residue."""
    out: list[list[Atom]] = []
    for a in atoms:
        if out and (a.chain, a.resseq, a.icode) == (out[-1][0].chain, out[-1][0].resseq, out[-1][0].icode):
            out[-1].append(a)
        else:
            out.append([a])
    return out


# keys of the spec; a list holds entries of the same form, and None is any value
_SELECTOR = dict.fromkeys(("chain", "resname", "resseq", "icode", "name"))
_SPEC = {
    "complex": None,
    "protein": {"chains": None, "protonation": None, "modified": [dict.fromkeys(("residue", "prep", "frcmod"))]},
    "components": [{"from": _SELECTOR, **dict.fromkeys(("smiles", "resname", "chain", "resseq", "charge", "prep",
                                                        "frcmod", "charge_method"))}],
    "omit": [_SELECTOR],
    "placed": {"source": None, "citation": None, "resseq_offset": None, "chain_map": None, "fit_radius": None,
               "atoms": [{"select": {**_SELECTOR, "near": _SELECTOR, "within": None},
                          "adjust": dict.fromkeys(("donors", "target", "min_other")),
                          **dict.fromkeys(("chain", "resseq", "name", "resname", "element"))}]},
    "restraints": None,        # passed to mdflow, which checks the keys
    "restrained_production": None,
    "mdflow": None,            # merged into system.yaml; mdflow checks the keys
}


def _check_keys(value, known, where: str = "") -> None:
    """Stop at a key that nothing reads: a misspelled option would be ignored."""
    if isinstance(known, list):
        for i, item in enumerate(value or []):
            _check_keys(item, known[0], f"{where}[{i}]")
    elif isinstance(known, dict) and isinstance(value, dict):
        for key, item in value.items():
            here = f"{where}.{key}" if where else str(key)
            if key not in known:
                near = difflib.get_close_matches(str(key), known, n=1)
                raise ValueError(f"unknown key {here} in the spec"
                                 + (f"; did you mean {near[0]}?" if near else f"; known keys: {', '.join(known)}"))
            _check_keys(item, known[key], here)


def build_mdflow_input(spec_path: Path, out_dir: Path, *, parameterize_components: bool = False,
                       amber_bin: Path | None = None) -> dict:
    spec_path = Path(spec_path)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"refusing populated output directory: {out_dir}")
    spec = yaml.safe_load(spec_path.read_text())
    _check_keys(spec, _SPEC)
    held = spec.get("restrained_production", True)
    if not isinstance(held, bool):
        raise ValueError(f"restrained_production must be true or false, not {held!r}: whether the stages rest_pr and "
                         "pre_pr run before the production run, which is not restrained")
    base = spec_path.parent
    complex_path = (base / spec["complex"]).resolve()
    from .receptor.curator import _resolve_altlocs
    from .validation.structure_io import require_single_model

    text = read_as_pdb_text(complex_path)
    require_single_model(text, str(complex_path))
    text, altlocs = _resolve_altlocs(text)
    atoms = read_pdb(complex_path, text=text)
    chains = [str(c) for c in spec.get("protein", {}).get("chains", [])]
    if not chains:
        raise ValueError("protein.chains is required")
    modified = _modified_residues(spec, atoms, chains)
    custom_atoms = {id(a) for m in modified for a in m["atoms"]}
    residue_info = {a.resname: gemmi.find_tabulated_residue(a.resname) for a in atoms}
    protein = [a for a in atoms if id(a) in custom_atoms or
               (a.chain in chains and a.record == "ATOM" and not a.is_h
                and (residue_info[a.resname].is_amino_acid() or a.resname in PROTONATION_STATES
                     or a.resname in {"CYX", "ACE", "NME", "NHE"}))]
    if not protein:
        raise ValueError(f"no protein atoms in protein.chains {chains}. Select a protein chain.")
    omit = spec.get("omit") or []
    nucleic = [a for a in atoms if a.chain in chains and not a.is_h
               and residue_info[a.resname].is_nucleic_acid()
               and not any(_select([a], sel) for sel in omit)]
    nucleic_types = {residue_info[a.resname].kind.name for a in nucleic}
    forcefield = (spec.get("mdflow") or {}).get("forcefield") or {}
    general = str(forcefield.get("general", ""))
    if nucleic_types and not (len(nucleic_types) == 1 and general.startswith(next(iter(nucleic_types)) + ".")):
        types = " and ".join(sorted(nucleic_types))
        raise ValueError(f"protein.chains keeps {types} residues. Set mdflow.forcefield.general to a matching "
                         "leaprc name (e.g. DNA.OL15 or RNA.OL3). For mixed DNA/RNA, prepare the topology "
                         "with both force fields. Use omit for nucleic acids you intend to remove.")
    disulfides = _disulfides(text, protein)
    protonation = apply_protonation(protein, spec.get("protein", {}).get("protonation") or {})
    keep_ids = {id(a) for a in protein + nucleic}
    polymer = [a for a in atoms if id(a) in keep_ids]
    used = {(a.chain, a.resseq, a.icode, a.resname) for a in polymer}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "components").mkdir()
    out_atoms: list[Atom] = list(polymer)
    blocks: list[list[Atom]] = [polymer]
    comps = []
    comp_mols: dict = {}
    by_resname: dict[str, dict] = {}
    supplied: dict[tuple[str, str], str] = {}
    aliases: dict[str, str] = {}        # atoms renamed for the force field: selector -> selector
    atom_types: set[str] = set()        # gaff or gaff2, from the charge methods
    molecules: list[str] = []           # residue names of the components with more than one heavy atom
    for entry in spec.get("components") or []:
        sel = entry["from"]
        if isinstance(sel, str):
            try:
                chain, number, icode = parse_residue_id(sel)
            except ValueError as exc:
                raise ValueError(f"components.from: {exc}") from exc
            sel = {"chain": chain, "resseq": number, "icode": icode}
        res_atoms = [a for a in _select(atoms, sel) if a.record in ("ATOM", "HETATM")]
        if _in_chain(res_atoms, protein):
            raise ValueError(f"component selection {sel} is a residue of the protein chain; list it under "
                             "protein.modified with its prep and frcmod")
        keys = {(a.chain, a.resseq, a.icode, a.resname) for a in res_atoms}
        if len(keys) != 1:
            raise ValueError(f"components.from {sel} matches {len(keys)} residues. Use CHAIN:RESSEQ for one residue.")
        whole = [a for a in atoms if (a.chain, a.resseq, a.icode, a.resname)
                 == (res_atoms[0].chain, res_atoms[0].resseq, res_atoms[0].icode, res_atoms[0].resname)]
        if len(whole) != len(res_atoms):
            raise ValueError(f"component selection {sel} takes {len(res_atoms)} of the {len(whole)} atoms of "
                             f"{_sel_text(res_atoms[0])}; select whole residues")
        resname = str(entry.get("resname") or res_atoms[0].resname)
        water = _is_water(str(entry.get("smiles", "")))
        if water:
            # a water of the reaction is a water of the solvent model, which adds its hydrogens
            resname = "WAT"
        if len(resname) > 3:
            raise ValueError(f"resname {resname!r} longer than 3 characters")
        chain = str(entry.get("chain") or res_atoms[0].chain)
        resseq = int(entry.get("resseq", res_atoms[0].resseq))
        icode = "" if "resseq" in entry else res_atoms[0].icode
        c_atoms, bonds, charge, stereo, molh = _build_component(res_atoms, entry["smiles"], resname, chain, resseq)
        for a in c_atoms:
            a.icode = icode
        place = f"{chain}:{resseq}{icode}"
        source = {(a.chain, a.resseq, a.icode, a.resname) for a in res_atoms}
        if source & used:
            raise ValueError(f"component selection {sel} repeats a residue that is already in use")
        used |= source
        if water:
            c_atoms, bonds = [a for a in c_atoms if not a.is_h], []
            aliases[f"{place}@{c_atoms[0].name}"] = f"{place}@O"
            c_atoms[0].name = "O"
        if place in comp_mols:
            raise ValueError(f"two components are written as {place}; give one another chain or resseq")
        comp_mols[place] = (molh, c_atoms)
        if "charge" in entry and int(entry["charge"]) != charge:
            raise ValueError(f"component {resname}: SMILES charge {charge}, spec charge {entry['charge']}")
        # one residue name is one residue template in tleap: copies must be the same molecule
        same = by_resname.get(resname)
        signature = (charge, sorted((a.name, a.element.upper()) for a in c_atoms),
                     sorted(tuple(sorted((c_atoms[i].name, c_atoms[j].name))) for i, j in bonds))
        if same is not None and same["signature"] != signature:
            raise ValueError(f"components {same['place']} and {place} share the "
                             f"residue name {resname} but differ in charge, atoms or bonds; rename one")
        stem = resname if same is None else f"{resname}_{chain}{resseq}{icode}"
        comp_pdb = out_dir / "components" / f"{stem}.pdb"
        write_component_pdb(comp_pdb, [replace(a, icode="") for a in c_atoms], bonds)
        rec = {"resname": resname, "chain": chain, "resseq": resseq, "from": sel, "smiles": entry["smiles"],
               "net_charge": charge, "n_atoms": len(c_atoms), "n_h_added": sum(a.is_h for a in c_atoms),
               "stereo": stereo, "stereo_ok": all(s["ok"] for s in stereo), "pdb": f"components/{comp_pdb.name}"}
        if same is not None:
            parameters = same["record"].get("parameters", {})
            if entry.get("prep") and entry.get("frcmod") and not parameterize_components:
                for kind in ("prep", "frcmod"):
                    source = base / entry[kind]
                    if (kind not in parameters or not source.is_file()
                            or _sha(source) != _sha(out_dir / "components" / parameters[kind])):
                        raise ValueError(f"components for {resname} need one shared {kind} file. "
                                         "Give the same files on the first copy or rename one residue.")
            if parameters:
                rec["parameters"] = {**parameters, "shared_with": same["record"]["pdb"]}
        elif len(c_atoms) == 1:
            # monatomic ion or water: the residue and its parameters come with the mdflow force field
            rec["parameters"] = {"force_field_water" if water else "force_field_ion": True}
        elif parameterize_components:
            method = str(entry.get("charge_method", "abcg2"))
            atom_types.add(_atom_types(method))
            if len(atom_types | ({general} if general.startswith("gaff") else set())) > 1:
                raise ValueError(f"component {resname}: charge_method {method} needs mdflow.forcefield.general: "
                                 f"{_atom_types(method)}, but the other components or the spec use another one. mdflow "
                                 "loads one of them: use bcc (gaff) or abcg2 (gaff2) for every component")
            rec["parameters"] = parameterize(comp_pdb, resname, charge, amber_bin, method)
        elif entry.get("prep") and entry.get("frcmod"):
            rec["parameters"] = {
                **_copy_parameters(entry, base, out_dir / "components", supplied),
                "supplied": True,
            }
        if icode:
            rec["icode"] = icode
        by_resname.setdefault(resname, {"signature": signature, "place": place, "record": rec})
        comps.append(rec)
        out_atoms += c_atoms
        blocks.append(c_atoms)
        if molh.GetNumHeavyAtoms() > 1:
            molecules.append(resname)
    inventory = _check_inventory(atoms, chains, used, spec)
    placement = None
    if spec.get("placed"):
        placed, placement = place_atoms(spec["placed"], base, atoms, out_atoms)
        for a in placed:
            out_atoms.append(a)
            blocks.append([a])
    # complex_md.pdb
    lines, serial = [], 0
    for block in blocks:
        for a in block:
            serial += 1
            lines.append(pdb_line(serial, a))
        lines.append("TER\n")
    ssbond = "".join(_ssbond_line(k, a, b) for k, (a, b) in enumerate(disulfides, start=1))
    (out_dir / "complex_md.pdb").write_text(ssbond + "".join(lines) + "END\n")
    stereo_bad = [c["resname"] for c in comps if not c["stereo_ok"]]
    # restraints request
    restraints = spec.get("restraints") or []
    by_sel = {f"{_place(a)}@{a.name}": a for a in out_atoms}
    req = []
    for r in restraints:
        sels = [_resolve_smarts_selector(s_, comp_mols) for s_ in r["atoms"]]
        sels = [aliases.get(s_, s_) for s_ in sels]
        missing = [s for s in sels if s not in by_sel]
        if missing:
            raise ValueError(f"restraint atoms not in complex_md.pdb: {missing}")
        item = {k: v for k, v in r.items() if k != "atoms"}
        item["atoms"] = [{"selector": s, "resname": by_sel[s].resname, "name": by_sel[s].name,
                          "xyz": [round(float(x), 3) for x in by_sel[s].xyz]} for s in sels]
        for a_, given in zip(item["atoms"], r["atoms"]):
            if given != a_["selector"]:
                a_["given"] = given
        item["distance_A_now"] = (round(float(np.linalg.norm(by_sel[sels[0]].xyz - by_sel[sels[1]].xyz)), 2)
                                  if len(sels) == 2 else None)
        req.append(item)
    (out_dir / "restraints.request.json").write_text(json.dumps(req, indent=2) + "\n")
    # system.yaml skeleton
    cfg: dict = {"input": {"pdb": "complex_md.pdb"}}
    own = [c["parameters"] for c in comps if "prep" in (c.get("parameters") or {})]
    for m in modified:
        own.append(_copy_parameters(m, base, out_dir / "components", supplied))
    preps = list(dict.fromkeys(f"components/{p['prep']}" for p in own))
    frcmods = list(dict.fromkeys(f"components/{p['frcmod']}" for p in own))
    if preps:
        cfg["forcefield"] = {"custom_prep": preps, "custom_frcmod": frcmods}
    if atom_types == {"gaff"}:
        cfg["forcefield"]["general"] = "gaff"       # mdflow's default is gaff2
    # Without a mask, mdflow takes the second chain of the file as the ligand of MM/PBSA
    mmpbsa = (spec.get("mdflow") or {}).get("mmpbsa") or {}
    names = [res[0].resname for res in _residues(out_atoms)]
    ligand_mask = None
    if (len(molecules) == 1 and names.count(molecules[0]) == 1 and not molecules[0].isdigit()
            and not any(mmpbsa.get(k) for k in ("ligand_mask", "ligand_chains", "receptor_chains", "receptor_extra"))):
        ligand_mask = f":{molecules[0]}"
        cfg["mmpbsa"] = {"ligand_mask": ligand_mask}
    no_ligand = not (ligand_mask or mmpbsa.get("ligand_mask") or mmpbsa.get("ligand_chains"))
    if req and not held:
        # Without these two stages the restraints end with the equilibration, and production starts
        # from a pose that was never released stepwise.
        cfg["md"] = {"rest_pr": {"enabled": False}, "pre_pr": {"enabled": False}}
    cfg = _merge(cfg, spec.get("mdflow") or {})
    stages = {"rest_pr": "rest_pr (50 ns by default)", "pre_pr": "pre_pr (stepwise release, about 10 ns)"}
    on = [text for key, text in stages.items() if ((cfg.get("md") or {}).get(key) or {}).get("enabled", True)]
    acting = (f"Restraints act in {', '.join(['equilibrate', *on])}{'' if on else ' only'}. "
              "The production run is not restrained.")
    set_ligand = ("set mmpbsa.ligand_mask in system.yaml to the substrate (AMBER mask) before MM/PBSA; without it "
                  "mdflow takes the second chain of complex_md.pdb as the ligand. Molecules: "
                  + (", ".join(f":{m}" for m in sorted(set(molecules))) or "none"))
    header = ("# mdflow config written by `pairzyme mdflow-input`.\n"
              + ("# Restraints are added by `pairzyme mdflow-restraints` after `mdflow run --to prepare`.\n"
                 f"# {acting}\n" if req else "")
              + (f"# To do: {set_ligand}\n" if no_ligand else ""))
    (out_dir / "system.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    missing_params = sorted({c["resname"] for c in comps if not c.get("parameters")})
    steps = []
    if missing_params:
        steps.append(f"supply prep/frcmod for {missing_params} (or rerun with --parameterize) and list them "
                     "under forcefield.custom_prep / custom_frcmod")
    if no_ligand:
        steps.append(set_ligand)
    steps.append("mdflow run -c system.yaml -w run --to prepare")
    if req:
        steps.append("pairzyme mdflow-restraints --input . --prepared run/a_top/complex.pdb")
        steps.append("mdflow run -c system.yaml -w run --from minimize")
    else:
        steps.append("mdflow run -c system.yaml -w run --from minimize")
    manifest = {
        "schema_version": 1, "spec": str(spec_path.resolve()), "complex": str(complex_path),
        "complex_sha256": _sha(complex_path), "protein_chains": chains,
        "protein_heavy_atoms": sum(not a.is_h for a in protein),
        "nucleic_acid_heavy_atoms": len(nucleic),
        "other_heavy_atoms": sum(not a.is_h for a in out_atoms) - sum(not a.is_h for a in polymer),
        "protonation": protonation,
        "modified_residues": [{"residue": m["residue"], "resname": m["resname"]} for m in modified],
        "disulfides": [[_sel_text(a), _sel_text(b)] for a, b in disulfides],
        "altloc_residues_resolved": altlocs, **inventory,
        "components": comps, "placement": placement,
        "mmpbsa_ligand_mask": ligand_mask or mmpbsa.get("ligand_mask"),
        "restraints": len(req), **({"restraint_stages": acting} if req else {}),
        "net_charge_ligands": sum(c["net_charge"] for c in comps),
        "status": "stereo_mismatch" if stereo_bad else "ready_for_mdflow_prepare",
        "review": ["chemical state of each component", "placed atoms against their citation",
                   "ligand parameters (not validated here)"],
        "next": steps,
    }
    manifest["files_sha256"] = {str(p.relative_to(out_dir)): _sha(p) for p in sorted(out_dir.rglob("*"))
                                if p.is_file()}
    (out_dir / "mdflow_input.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _is_water(smiles: str) -> bool:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return (mol is not None and mol.GetNumHeavyAtoms() == 1 and Chem.GetFormalCharge(mol) == 0
            and Chem.MolToSmiles(Chem.RemoveHs(mol)) == "O")


def _merge(a: dict, b: dict) -> dict:
    """``b`` over ``a``. Lists are joined, with ``b`` last: a file of ``b`` is loaded after those of ``a``."""
    out = dict(a)
    for k, v in b.items():
        old = out.get(k)
        if isinstance(v, dict) and isinstance(old, dict):
            v = _merge(old, v)
        elif isinstance(v, list) and isinstance(old, list):
            v = old + [x for x in v if x not in old]
        out[k] = v
    return out


# --------------------------------------------------------------------------- restraints after prepare


def _translation(orig: list[Atom], prep: list[Atom], tol: float) -> np.ndarray:
    """The shift from complex_md.pdb to the prepared PDB that puts every solute atom on an atom of the same name.

    One matched atom does not give it: another copy of the residue has the same names.
    """
    from scipy.spatial import cKDTree

    heavy = [a for a in orig if not a.is_h and a.resname not in WATER_NAMES]
    xyz, target = np.array([a.xyz for a in heavy]), np.array([a.xyz for a in prep])
    tree = cKDTree(target)
    where: dict[str, list[int]] = {}
    for i, a in enumerate(prep):
        where.setdefault(a.name, []).append(i)
    anchors = [k for k, a in enumerate(heavy) if a.name in where]
    if not anchors:
        raise ValueError("the prepared PDB has none of the atom names of complex_md.pdb; is it of this input?")
    k = min(anchors, key=lambda k: len(where[heavy[k].name]))
    fits: list[np.ndarray] = []
    most = 0
    for i in where[heavy[k].name]:
        shift = target[i] - xyz[k]
        found = int((tree.query(xyz + shift)[0] <= tol).sum())
        most = max(most, found)
        if found == len(heavy) and all(np.linalg.norm(shift - f) > tol for f in fits):
            fits.append(shift)
    if len(fits) != 1:
        raise ValueError(f"{len(fits)} translations put all {len(heavy)} heavy solute atoms of complex_md.pdb on atoms "
                         f"of the prepared PDB, need 1 (best: {most} atoms within {tol} A). Give the "
                         "a_top/complex.pdb that mdflow prepared from this complex_md.pdb, before any MD")
    return fits[0]


def resolve_restraints(input_dir: Path, prepared_pdb: Path, config: Path | None = None,
                       tol: float = 0.05) -> dict:
    """Find each requested atom in mdflow's prepared PDB and write `restraints.distance` into system.yaml."""
    input_dir = Path(input_dir)
    req = json.loads((input_dir / "restraints.request.json").read_text())
    if not req:
        raise ValueError("restraints.request.json is empty")
    config = Path(config) if config else input_dir / "system.yaml"
    prep = read_pdb(prepared_pdb)
    resid, prev, idx = [], None, 0
    for a in prep:
        key = a.reskey
        if key != prev:
            idx += 1
            prev = key
        resid.append(idx)
    shift = _translation(read_pdb(input_dir / "complex_md.pdb"), prep, tol)
    coords = np.array([a.xyz for a in prep])
    out = []
    for r in req:
        iat = []
        for at in r["atoms"]:
            target = np.array(at["xyz"]) + shift
            d = np.linalg.norm(coords - target, axis=1)
            j = int(np.argmin(d))
            if d[j] > tol or prep[j].name != at["name"]:
                raise ValueError(f"{at['selector']}: no atom {at['name']} within {tol} A in the prepared PDB "
                                 f"(nearest {prep[j].name} at {d[j]:.3f} A)")
            iat.append(f"{resid[j]}@{prep[j].name}")
        item = {"atoms": iat}
        item.update({k: v for k, v in r.items() if k not in ("atoms", "distance_A_now")})
        out.append(item)
    text = config.read_text()
    cfg = yaml.safe_load(text) or {}
    # keep the restraints of the user; those of an earlier run of this command are written anew
    done = input_dir / "restraints.resolved.json"
    earlier = [r["atoms"] for r in json.loads(done.read_text())] if done.is_file() else []
    section = cfg.get("restraints") or {}
    kept = [r for r in section.get("distance") or [] if r.get("atoms") not in earlier]
    twice = [r["atoms"] for r in out if any(set(r["atoms"]) == set(k.get("atoms") or []) for k in kept)]
    if twice:
        raise ValueError(f"{config.name} already restrains {twice}; remove those entries or the ones of the spec")
    cfg["restraints"] = {**section, "distance": kept + out}
    done.write_text(json.dumps(out, indent=2) + "\n")
    header = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#"))
    config.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return {"config": str(config), "prepared": str(prepared_pdb), "kept_restraints": kept,
            "translation_A": [round(float(x), 3) for x in shift],
            "restraints": [{"from": [a["selector"] for a in r["atoms"]], "to": o["atoms"]} for r, o in zip(req, out)]}
