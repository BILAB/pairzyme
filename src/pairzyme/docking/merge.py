"""Build a true complex PDB by appending a docked ligand pose to a receptor.

Top pose = the first ``MODEL`` block in gnina's multi-pose PDB. We parse the
ligand pose by whitespace (gnina does not pad PDB columns strictly) and
re-emit each atom as a properly column-aligned ``HETATM`` line in the
standard PDB format::

    col  1- 6  HETATM
    col  7-11  serial
    col 13-16  atom name (left-justified)
    col 17     altLoc (blank)
    col 18-20  resname
    col 22     chainID (``X`` unless the receptor has a chain X)
    col 23-26  resSeq  (single value, one ligand = one residue)
    col 31-38  x
    col 39-46  y
    col 47-54  z
    col 55-60  occupancy (1.00)
    col 61-66  tempFactor (0.00)
    col 77-78  element

This module is the single source of truth for the merge logic; ``cli.py`` and
``docking.coupled`` both re-import :func:`merge_receptor_and_top_pose` so the
two entry points cannot drift.
"""

from __future__ import annotations

from pathlib import Path


_RECORDS = ("ATOM", "HETATM", "TER", "SSBOND", "LINK", "CONECT")


def receptor_records(text: str) -> list[str]:
    """The atom and connection lines of a receptor."""
    return [ln + "\n" for ln in text.splitlines() if ln.startswith(_RECORDS)]


def last_serial(lines: list[str]) -> int:
    """The largest serial number in use; TER records have one as well."""
    return max((int(ln[6:11]) for ln in lines if ln.startswith(("ATOM", "HETATM", "TER")) and ln[6:11].strip().isdigit()),
               default=0)


def free_chain(texts: list[str], prefer: str = "X", avoid: str = "") -> str:
    """``prefer``, or the first chain ID that none of the structures uses."""
    used = {ln[21:22] for t in texts for ln in t.splitlines() if ln.startswith(("ATOM", "HETATM"))} | set(avoid)
    for c in prefer + "XYZABCDEFGHIJKLMNOPQRSTUVWabcdefghijklmnopqrstuvwxyz0123456789":
        if c not in used:
            return c
    raise ValueError("no free chain ID is left for the ligand")


def merge_receptor_and_top_pose(
    receptor_pdb: Path,
    docked_pdb: Path,
    out_pdb: Path,
    ligand_resname: str,
    ligand_chain: str = "X",
) -> None:
    """Write a complex PDB = receptor.pdb + top MODEL of docked.pdb (with CONECT).

    The ligand PDB carries column-aligned HETATM lines and CONECT records. The
    receptor's lines are copied unchanged; the ligand becomes one residue of
    ``ligand_chain``, which should be free in the receptor (see `free_chain`),
    and its serial numbers, also in the CONECT lines, follow the receptor's.
    """
    receptor_lines = receptor_records(Path(receptor_pdb).read_text())
    taken = [int(ln[22:26]) for ln in receptor_lines
             if ln.startswith(("ATOM", "HETATM")) and ln[21:22] == ligand_chain and ln[22:26].strip().lstrip("-").isdigit()]
    ligand_resseq = max(taken, default=0) + 1
    serial_offset = last_serial(receptor_lines)

    ligand_hetatm: list[str] = []
    conect_lines: list[str] = []
    in_first_model = False
    saw_model = False
    with open(docked_pdb) as df:
        for line in df:
            if line.startswith("MODEL"):
                if saw_model:
                    break
                saw_model = True
                in_first_model = True
                continue
            if line.startswith("ENDMDL"):
                if in_first_model:
                    in_first_model = False
                continue
            if line.startswith(("ATOM", "HETATM")):
                if saw_model and not in_first_model:
                    continue
                try:
                    old_serial = int(line[6:11])
                except ValueError:
                    continue
                new_serial = old_serial + serial_offset
                if new_serial > 99999 or ligand_resseq > 9999:
                    raise ValueError("PDB serial/residue field overflow; renumber the receptor first")
                padded = line.ljust(80).rstrip("\n").ljust(80)
                rewritten = (
                    "HETATM"
                    + f"{new_serial:>5d}"
                    + padded[11:17]
                    + f"{ligand_resname[:3]:<3s}"
                    + padded[20:21]
                    + ligand_chain
                    + f"{ligand_resseq:>4d}"
                    + padded[26:]
                )
                ligand_hetatm.append(rewritten.rstrip() + "\n")
            elif line.startswith("CONECT"):
                # PDB CONECT format: cols 1-6 "CONECT", then 5-wide fields
                # (they touch from serial 10000 on, so never split on spaces).
                shifted = [int(line[i:i + 5]) + serial_offset
                           for i in range(6, len(line.rstrip()), 5) if line[i:i + 5].strip()]
                if max(shifted, default=0) > 99999:
                    raise ValueError("PDB atom serial overflow; renumber the receptor first")
                fields = "".join(f"{s:5d}" for s in shifted[:5])
                conect_lines.append(f"CONECT{fields}\n")

    with open(out_pdb, "w") as wf:
        wf.writelines(receptor_lines)
        if not receptor_lines or not receptor_lines[-1].startswith("TER"):
            wf.write("TER\n")
        wf.writelines(ligand_hetatm)
        wf.writelines(conect_lines)
        wf.write("END\n")
