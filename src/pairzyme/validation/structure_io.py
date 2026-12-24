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

    Protein residues and water have none. A double bond repeats the partner.
    """
    text, renamed = read_with_chain_names(path)
    if detect_format(path) == "pdb":
        return text, renamed
    import gemmi

    from .qmmm_oracle import STANDARD_AMINO_ACIDS, WATER_RESNAMES

    tables: dict[str, list[tuple[str, str, str]]] = {}
    block = gemmi.cif.read(str(path))[0]
    for row in block.find("_chem_comp_bond.", ["comp_id", "atom_id_1", "atom_id_2", "value_order"]):
        name, a, b, order = map(gemmi.cif.as_string, row)
        if name not in STANDARD_AMINO_ACIDS and name not in WATER_RESNAMES:
            tables.setdefault(name, []).append((a, b, order[:4].upper()))
    lines = text.splitlines()
    residues: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith(("ATOM  ", "HETATM")) and line[17:20].strip() in tables:
            residues.setdefault(line[17:27], []).append(line)
    records: dict[tuple[int, int], int] = {}
    for key, atoms in residues.items():
        for alt in {ln[16] for ln in atoms} - {" "} or {" "}:
            copy = {ln[12:16].strip(): ln for ln in atoms if ln[16] in {" ", alt}}
            bonds = [(copy[a], copy[b], order) for a, b, order in tables[key[:3].strip()] if a in copy and b in copy]
            try:
                orders = _whole_orders(bonds)
            except ValueError as exc:
                log.warning("%s: the bonds of the mmCIF file are left out, because their orders cannot be written as "
                            "single, double and triple bonds (%s)", key.strip(), exc)
                continue
            records.update({(atom_serial(a), atom_serial(b)): order for a, b, order in orders})
    conect = [conect_line((a, *[b] * order)) for (a, b), order in records.items()]
    end = next((i for i, line in enumerate(lines) if line.strip() == "END"), len(lines))
    return "\n".join([*lines[:end], *conect, *(lines[end:] or ["END"])]) + "\n", renamed


def _whole_orders(bonds: list[tuple[str, str, str]]) -> list[tuple[str, str, int]]:
    """Bond orders as numbers; aromatic bonds become single and double ones."""
    orders = {"SING": 1, "DOUB": 2, "TRIP": 3, "AROM": 0}
    unknown = {order for *_, order in bonds} - orders.keys()
    if unknown:
        raise ValueError(f"value_order {', '.join(sorted(unknown))}")
    if any(order == "AROM" for *_, order in bonds):
        from rdkit import Chem

        atoms = list(dict.fromkeys(line for bond in bonds for line in bond[:2]))
        types = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE,
                 "AROM": Chem.BondType.AROMATIC}
        mol = Chem.RWMol()
        for line in atoms:
            atom = Chem.Atom(pdb_element(line).capitalize())
            charge = line[78:80].strip()
            atom.SetFormalCharge(int(charge[::-1]) if charge else 0)      # "1+"
            mol.AddAtom(atom)
        for a, b, order in bonds:
            mol.AddBond(atoms.index(a), atoms.index(b), types[order])
            if order == "AROM":
                for line in (a, b):
                    mol.GetAtomWithIdx(atoms.index(line)).SetIsAromatic(True)
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return [(atoms[b.GetBeginAtomIdx()], atoms[b.GetEndAtomIdx()], int(b.GetBondTypeAsDouble())) for b in mol.GetBonds()]
    return [(a, b, orders[order]) for a, b, order in bonds]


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
