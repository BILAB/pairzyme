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
