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
    col 22     chainID (we use ``X`` so it never clashes with receptor)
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


def merge_receptor_and_top_pose(
    receptor_pdb: Path,
    docked_pdb: Path,
    out_pdb: Path,
    ligand_resname: str,
) -> None:
    """Write a complex PDB = receptor.pdb + top MODEL of docked.pdb (with CONECT).

    The ligand PDB is expected to come from ``docking.coupled._gnina_pose_block_to_pdb``
    (or any other obabel-emitted pose), i.e. it already carries correct
    column-aligned HETATM lines plus CONECT records for the ligand bond
    graph. We:

    1. Copy receptor ATOM/HETATM/TER lines through unchanged, recording the
       largest atom serial and resSeq seen.
    2. Renumber every ligand HETATM serial to (receptor max serial + 1, +2,
       ...) and force its resSeq to (receptor max resSeq + 1) so there is
       no overlap with the receptor's numbering.
    3. Re-emit CONECT lines with the same serial shift applied to every
       atom reference so the bond graph survives intact.
    """
    receptor_lines: list[str] = []
    max_receptor_resseq = 0
    max_receptor_serial = 0
    with open(receptor_pdb) as rf:
        for line in rf:
            if line.startswith(("ATOM", "HETATM", "TER", "SSBOND", "LINK", "CONECT")):
                receptor_lines.append(line)
            if line.startswith(("ATOM", "HETATM")):
                try:
                    max_receptor_resseq = max(
                        max_receptor_resseq, int(line[22:26])
                    )
                except ValueError:
                    pass
                try:
                    max_receptor_serial = max(
                        max_receptor_serial, int(line[6:11])
                    )
                except ValueError:
                    pass

    ligand_resseq = max_receptor_resseq + 1
    serial_offset = max_receptor_serial  # ligand serials = old_serial + offset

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
                    + "X"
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
