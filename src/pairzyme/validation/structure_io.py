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


def decode_resseq(field: str) -> int:
    """Read a four-column decimal or hybrid-36 PDB residue number."""
    if len(field) == 4 and field[0].isalpha():
        if field.isascii() and field.isalnum() and (field.isupper() or field.islower()):
            offset = 10000 if field.isupper() else 10000 + 26 * 36**3
            return int(field, 36) - 10 * 36**3 + offset
    else:
        try:
            return int(field)
        except ValueError:
            pass
    raise ValueError(f"Invalid PDB residue number {field!r}. Use decimal or hybrid-36 numbering.")


def encode_resseq(number: int) -> str:
    """Write a four-column PDB residue number, using hybrid-36 above 9999."""
    if -999 <= number <= 9999:
        return f"{number:4d}"
    if 10000 <= number < 10000 + 52 * 36**3:
        block, value = divmod(number - 10000, 26 * 36**3)
        digits = "0123456789" + ("ABCDEFGHIJKLMNOPQRSTUVWXYZ" if block == 0 else "abcdefghijklmnopqrstuvwxyz")
        value += 10 * 36**3
        return "".join(digits[value // 36**i % 36] for i in (3, 2, 1, 0))
    raise ValueError(f"Residue number {number} cannot be written in PDB. Renumber the structure.")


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
