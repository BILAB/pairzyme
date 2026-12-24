"""Format-aware structure I/O.

PairZyme pipelines emit and consume PDB by default. AF3 / Boltz / Chai
write mmCIF, so the receptor curator and benchmark need to accept both
without forcing the user to convert manually. We delegate CIF parsing to
gemmi and re-emit a PDB-format string the rest of the pipeline can consume.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

_CIF_EXTS = frozenset({".cif", ".mmcif", ".bcif"})
_PDB_EXTS = frozenset({".pdb", ".ent", ".pdb1"})


def detect_format(path: Path | str) -> str:
    """Return 'cif' or 'pdb' from the file extension. Raises on unknown."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in _CIF_EXTS:
        return "cif"
    if suffix in _PDB_EXTS:
        return "pdb"
    # Try sniffing the content as a final fallback
    try:
        head = p.read_text(errors="ignore")[:512]
    except Exception:
        raise ValueError(f"unknown structure format for {p}") from None
    if head.startswith("data_") or "loop_" in head[:512]:
        return "cif"
    if head.startswith(("HEADER", "ATOM", "HETATM", "REMARK", "TITLE", "MODEL")):
        return "pdb"
    raise ValueError(f"unknown structure format for {p}")


def read_as_pdb_text(path: Path | str) -> str:
    """Return PDB-format text for `path` regardless of input format.

    For PDB inputs this is a verbatim re-read. For CIF inputs we hand the
    file to gemmi and ask it to write a PDB block.
    """
    return read_with_chain_names(path)[0]


def read_with_chain_names(path: Path | str) -> tuple[str, dict[str, str]]:
    """`read_as_pdb_text`, and the chains that got another name: {name in the file: name in the text}."""
    fmt = detect_format(path)
    p = Path(path)
    if fmt == "pdb":
        return p.read_text(), {}

    import gemmi

    structure = gemmi.read_structure(str(p))
    structure.setup_entities()
    renamed: dict[str, str] = {}
    before = [[chain.name for chain in model] for model in structure]
    if any(len(name) > 1 for names in before for name in names):
        # the PDB format has one column for the chain
        structure.shorten_chain_names()
        renamed = {a: c.name for names, model in zip(before, structure) for a, c in zip(names, model) if a != c.name}
        if any(len(chain.name) > 1 for model in structure for chain in model):
            raise ValueError(f"{p} has more chains than the PDB format can name; select chains first")
        log.warning("%s: chains renamed for the PDB format: %s", p.name, renamed)
    return structure.make_pdb_string(), renamed


def read_with_component_bonds(path: Path | str) -> tuple[str, dict[str, str]]:
    """`read_with_chain_names`, with the bond tables of the components of an mmCIF file as CONECT records.

    Residues of the protein chain and water have none. A double bond repeats the partner. Charges of the
    component table are written if the atoms have none.
    """
    text, renamed = read_with_chain_names(path)
    if detect_format(path) == "pdb":
        return text, renamed
    import gemmi

    from .qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES, chain_residues

    block = gemmi.cif.read(str(path))[0]
    tables: dict[str, list[tuple[str, str, str]]] = {}
    for row in block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"]):
        name, a, b = (gemmi.cif.as_string(row[i]) for i in range(3))
        if name not in WATER_RESNAMES:
            # "." is the default of the dictionary, sing
            order = "SING" if row[3] == "." else gemmi.cif.as_string(row[3])[:4].upper()
            tables.setdefault(name, []).append((a, b, order))
    elements: dict[str, dict[str, str]] = {name: {} for name in tables}
    charges: dict[str, dict[str, int]] = {name: {} for name in tables}
    for row in block.find("_chem_comp_atom.", ["comp_id", "atom_id", "type_symbol", "?charge"]):
        name, atom = (gemmi.cif.as_string(row[i]) for i in range(2))
        if name in tables:
            elements[name][atom] = gemmi.cif.as_string(row[2]).upper()
            if row.has(3) and gemmi.cif.as_string(row[3]):
                charges[name][atom] = int(row[3])
    lines = text.splitlines()
    residues: dict[str, list[int]] = {}
    in_chain = {key for key in chain_residues([ln for ln in lines if ln.startswith(("ATOM  ", "HETATM"))])
                if key[:3].strip() in STANDARD_AMINO_ACIDS}
    for i, line in enumerate(lines):
        if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() in tables and line[17:27] not in in_chain:
            residues.setdefault(line[17:27], []).append(i)
    records: dict[tuple[int, int], int] = {}
    for key, rows in residues.items():
        name = key[:3].strip()
        for alt in {lines[i][16] for i in rows} - {" "} or {" "}:
            copy = {lines[i][12:16].strip(): i for i in rows if lines[i][16] in {" ", alt}}
            element = {a: elements[name].get(a) or ("H" if a not in copy and a[:1] == "H" else "")
                       for bond in tables[name] for a in bond[:2]}
            element.update((a, pdb_element(lines[i])) for a, i in copy.items())
            charge = dict(charges[name])
            for a, i in copy.items():
                written = lines[i][78:80].strip()
                if written:
                    charge[a] = int(written[::-1])      # "1+"
            position = {a: [float(lines[i][k:k + 8]) for k in (30, 38, 46)] for a, i in copy.items()}
            try:
                orders = _whole_orders(tables[name], element, charge, position)
            except ValueError as exc:
                log.warning("%s: the bonds of the mmCIF file are left out, because their orders cannot be written as "
                            "single, double and triple bonds (%s)", key.strip(), exc)
                continue
            for a, i in copy.items():
                if charge.get(a) and not lines[i][78:80].strip():
                    lines[i] = f"{lines[i][:78]:<78s}{abs(charge[a])}{'+' if charge[a] > 0 else '-'}"
            records.update({(atom_serial(lines[copy[a]]), atom_serial(lines[copy[b]])): order
                            for (a, b), order in orders.items() if a in copy and b in copy})
    conect = [conect_line((a, *[b] * order)) for (a, b), order in records.items()]
    end = next((i for i, line in enumerate(lines) if line.strip() == "END"), len(lines))
    return "\n".join([*lines[:end], *conect, *(lines[end:] or ["END"])]) + "\n", renamed


# values of _chem_comp_bond.value_order in the wwPDB dictionary
_ORDERS = {"SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4, "POLY": 1}      # poly: the bond of a polymer to the next unit
_DELOCALIZED = {"AROM", "DELO", "PI"}


def _whole_orders(bonds: list[tuple[str, str, str]], element: dict[str, str], charge: dict[str, int],
                  position: dict[str, list[float]]) -> dict[tuple[str, str], int]:
    """Bond orders of a component as numbers. Aromatic, delocalized and pi bonds become single and double ones.

    The double bonds are placed so that every carbon among them has one, and S and P reach their
    higher valence; the other atoms take what is left. Hydrogens and charges in the table
    limit the choice, and shorter bonds are preferred. ValueError if no placement fits.
    """
    import math

    import gemmi
    import numpy as np
    from rdkit import Chem
    from scipy.optimize import Bounds, LinearConstraint, milp

    unknown = {order for *_, order in bonds} - _ORDERS.keys() - _DELOCALIZED
    if unknown:
        raise ValueError(f"value_order {', '.join(sorted(o or '?' for o in unknown))}")
    metal = {a for a, el in element.items() if gemmi.Element(el).is_metal}
    orders = {(a, b): _ORDERS.get(order, 1) for a, b, order in bonds}
    shared = [(a, b) for a, b, order in bonds if order in _DELOCALIZED and not {a, b} & metal]
    if not shared:
        return orders
    partners: dict[str, dict[str, int]] = {}
    for (a, b), order in orders.items():
        if not {a, b} & metal:
            partners.setdefault(a, {})[b] = partners.setdefault(b, {})[a] = order
    atoms = list(dict.fromkeys(a for bond in shared for a in bond))
    ends = {a for a in atoms if sum(element[n] not in {"H", "D"} for n in partners[a]) == 1}
    raised = {a for a in atoms if element[a] not in {"B", "C", "N", "O", "F"} and a not in ends
              and any(a in bond and set(bond) & ends for bond in shared)}      # sulfonate, phosphate
    room = {}
    for a in atoms:
        q = charge.get(a, 0)
        q = -abs(q) if element[a] in {"C", "SI"} else -q if element[a] == "B" else q
        used = sum(partners[a].values())
        valences = [v + q for v in Chem.GetPeriodicTable().GetValenceList(element[a].capitalize()) if v > 0]
        wanted = next((v for v in valences if (v > used if a in raised else v >= used)), used)
        if a in raised and used == 4 and 6 in valences:
            wanted = 6
        room[a] = wanted - used if a in raised else min(1, wanted - used)
    worth = {a: 100.0 if a in raised or element[a] == "C" else 10.0 if element[a] == "N" else 1.0 for a in atoms}
    length = [math.dist(position[a], position[b]) if a in position and b in position else 0.0 for a, b in shared]
    incidence = np.array([[a in bond for bond in shared] for a in atoms], dtype=float)
    found = milp([0.01 * d - worth[a] - worth[b] for d, (a, b) in zip(length, shared)], integrality=np.ones(len(shared)),
                 bounds=Bounds(0, 1), constraints=LinearConstraint(incidence, ub=[room[a] for a in atoms]))
    double = np.round(found.x).astype(int)
    given = dict(zip(atoms, (incidence @ double).astype(int)))
    short = sorted(a for a in atoms if given[a] < room[a] and (a in raised or element[a] == "C"))
    # nitro without charges: neither N nor O of a delocalized bond has a double bond
    short += sorted(a for a, b in shared if not given[a] and not given[b])
    if short:
        raise ValueError(f"no arrangement of double bonds fits {', '.join(dict.fromkeys(short))}; "
                         "charges or hydrogens may be missing")
    return {**orders, **{bond: 1 + int(x) for bond, x in zip(shared, double)}}


def require_single_model(text: str, name: str) -> None:
    """Several models would be read as one structure with every atom repeated."""
    n = sum(line.startswith("MODEL ") for line in text.splitlines())
    if n > 1:
        raise ValueError(f"{name} holds {n} models; write the one to use to its own file")


def write_as_pdb(path: Path | str, out_path: Path | str) -> Path:
    """Convenience: read a PDB or CIF and emit a PDB at `out_path`."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(read_as_pdb_text(path))
    return out_path


def decode_pdb_number(field: str) -> int:
    """Read a serial or residue number, decimal or hybrid-36 (``A000`` is 10000)."""
    try:
        if field[:1].isalpha():
            if not (field.isupper() or field.islower()):
                raise ValueError
            width = len(field)
            value = int(field, 36) - 10 * 36 ** (width - 1) + 10 ** width
            return value + (26 * 36 ** (width - 1) if field[0].islower() else 0)
        return int(field)
    except ValueError:
        raise ValueError(f"{field!r} is not a decimal or hybrid-36 PDB number") from None


def encode_pdb_number(number: int, width: int) -> str:
    """Write a decimal or hybrid-36 PDB identifier."""
    if -(10 ** (width - 1)) < number < 10 ** width:
        return f"{number:>{width}}"
    value = number - 10 ** width
    block = 26 * 36 ** (width - 1)
    if not 0 <= value < 2 * block:
        raise ValueError("identifier is outside the PDB range; use mmCIF")
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if value >= block:
        value -= block
        alphabet = alphabet.lower()
    value += 10 * 36 ** (width - 1)
    digits = []
    for _ in range(width):
        value, digit = divmod(value, 36)
        digits.append(alphabet[digit])
    return "".join(reversed(digits))


def atom_serial(line: str) -> int:
    """Serial number of an atom or TER line."""
    return decode_pdb_number(line[6:11])


def conect_line(serials) -> str:
    """CONECT record of an atom and its partners."""
    return "CONECT" + "".join(encode_pdb_number(s, 5) for s in serials)


def with_decimal_serials(lines: list[str]) -> list[str]:
    """The lines with serials that RDKit reads, which refuses hybrid-36 ones.

    The atoms of CONECT records get the first numbers. If there are more atoms than
    five digits can count, the others share the last number, which no record names.
    """
    atoms = [ln[6:11] for ln in lines if ln.startswith(("ATOM  ", "HETATM"))]
    if not any(serial[:1].isalpha() for serial in atoms):
        return lines
    named = [ln[i:i + 5] for ln in lines if ln.startswith("CONECT")
             for i in range(6, len(ln.rstrip()), 5) if ln[i:i + 5].strip()]
    number = {serial: n for n, serial in enumerate(dict.fromkeys([*named, *atoms]), start=1)}
    if len(set(named)) >= 99999:
        raise ValueError("more than 99998 atoms have CONECT records; select the chains to check")
    out = []
    for ln in lines:
        if ln.startswith(("ATOM  ", "HETATM")):
            ln = f"{ln[:6]}{min(number[ln[6:11]], 99999):5d}{ln[11:]}"
        elif ln.startswith("CONECT"):
            ln = "CONECT" + "".join(f"{number[ln[i:i + 5]]:5d}" for i in range(6, len(ln.rstrip()), 5) if ln[i:i + 5].strip())
        elif ln.startswith(("TER", "ANISOU")):
            continue
        out.append(ln)
    return out


def pdb_element(line: str) -> str:
    """Read the element, using PDB atom name alignment when the field is empty."""
    import gemmi

    element = line[76:78].strip()
    if element:
        return element.upper()
    name = line[12:16]
    if name[:1].isalpha() and name[1:2].isalpha():
        element = gemmi.Element(name[:2])
        if element.atomic_number:
            return element.name.upper()
    return name.strip().lstrip("0123456789")[:1].upper()
