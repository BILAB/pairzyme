"""General-purpose receptor curation, source-agnostic.

Supports five input modes:

| mode      | description                                | ligand action  | pocket source                    |
| --------- | ------------------------------------------ | -------------- | -------------------------------- |
| af3       | AF3 / Boltz / Chai output complex          | drop           | ligand centroid                  |
| apo       | apo crystal / homology model, no ligand    | n/a (no drop)  | user-supplied or protein bbox    |
| analogue  | crystal with substrate analogue            | drop analogue  | analogue centroid                |
| homologue | superposed homologue PDB with ligand       | drop ligand    | ligand centroid                  |
| product   | product-only crystal, ligand kept as-is    | KEEP ligand    | ligand centroid                  |

`product` mode is the only one that retains ligand atoms in the curated PDB,
because the user wants to use the existing pose as a reference (atom ordering
must be reconciled separately via `aam.atom_order_check`).

All five modes flow through `curate_receptor` directly; there is no
mode-specific wrapper module.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from ..defaults import DEFAULT_KEEP_STATIC_ENTITIES
from ..validation.qmmm_oracle import (
    STANDARD_AMINO_ACIDS,
    WATER_RESNAMES,
    parse_pdb,
)


SourceMode = Literal["af3", "apo", "analogue", "homologue", "product"]


@dataclass
class CuratedReceptor:
    receptor_pdb: Path
    stripped_pdb: Path
    pocket_center: tuple[float, float, float]
    pocket_size: tuple[float, float, float]
    static_entities_kept: list[str]
    ligand_resname: str | None
    source_mode: str


def _is_protein(resname: str) -> bool:
    return resname in STANDARD_AMINO_ACIDS


def _is_water(resname: str) -> bool:
    return resname in WATER_RESNAMES


def _is_static_entity(resname: str, keep: list[str]) -> bool:
    return resname in keep


def _auto_detect_ligand(structure, keep_static: list[str]) -> str | None:
    bucket: dict[str, int] = {}
    for atom in structure.atoms:
        if _is_protein(atom.resname) or _is_water(atom.resname):
            continue
        if atom.resname in keep_static:
            continue
        bucket[atom.resname] = bucket.get(atom.resname, 0) + 1
    return max(bucket, key=bucket.get) if bucket else None


def _connection_records(text: str) -> list[tuple[int, ...]]:
    residues = {int(line[6:11]): line[17:27] for line in text.splitlines()
                if line.startswith(('ATOM  ', 'HETATM'))}
    records = []
    for line in text.splitlines():
        if not line.startswith('CONECT'):
            continue
        serials = tuple(int(line[i:i + 5]) for i in range(6, len(line), 5)
                        if line[i:i + 5].strip())
        if len(serials) < 2 or any(serial not in residues for serial in serials):
            raise ValueError('Invalid CONECT atom references; resolve the source structure first')
        if any(residues[serial] != residues[serials[0]] for serial in serials[1:]):
            raise ValueError('Curation cannot preserve explicit inter-residue bonds; '
                             'provide an independently prepared and bond-validated receptor. '
                             'Do not delete connection records to bypass this check.')
        records.append(serials)
    return records


def _with_connections(lines: list[str], records: list[tuple[int, ...]]) -> str:
    serials = {int(line[6:11]) for line in lines}
    connections = ['CONECT' + ''.join(f'{serial:5d}' for serial in record) + '\n'
                   for record in records if all(serial in serials for serial in record)]
    return ''.join(lines + connections) + 'END\n'


_METAL_RES = {"MG", "ZN", "MN", "FE", "FE2", "CA", "CO", "CU", "NI", "K", "NA", "CD"}


def _is_metal_link(line: str) -> bool:
    """LINK between a metal ion and another atom (coordination)."""
    return line[17:20].strip().upper() in _METAL_RES or line[47:50].strip().upper() in _METAL_RES


def _select_pdb(src: Path, dst: Path, chain: str | None, drop: set[str]) -> Path:
    """Write ``src`` restricted to ``chain`` and without residues in ``drop``.

    A LINK record is kept only when both of its residues are kept.
    """
    kept: set[tuple[str, str, str]] = set()
    out = []
    lines = src.read_text().splitlines()
    for ln in lines:
        if ln.startswith(("ATOM", "HETATM", "ANISOU", "TER")):
            if ln.startswith("TER") and len(ln) < 22:
                continue
            if chain and ln[21] != chain:
                continue
            if ln[17:20].strip().upper() in drop:
                continue
            if ln.startswith(("ATOM", "HETATM")):
                kept.add((ln[17:20].strip(), ln[21], ln[22:27].strip()))
        elif ln.startswith("LINK"):
            continue
        elif ln.startswith(("SSBOND", "CONECT", "MODEL", "ENDMDL", "MASTER")):
            continue
        out.append(ln)
    links = [ln for ln in lines if ln.startswith("LINK")
             and (ln[17:20].strip(), ln[21], ln[22:27].strip()) in kept
             and (ln[47:50].strip(), ln[51], ln[52:57].strip()) in kept]
    ssbonds = [ln for ln in lines if ln.startswith("SSBOND")
               and (not chain or (ln[15] == chain and ln[29] == chain))]
    dst.write_text("\n".join(ssbonds + links + out) + "\n")
    return dst


def curate_receptor(
    in_pdb: Path | str,
    out_dir: Path | str,
    *,
    source_mode: SourceMode = "af3",
    ligand_resnames: list[str] | None = None,
    keep_static: list[str] | None = None,
    keep_waters: bool = False,
    pocket_padding: float = 6.0,
    pocket_center: tuple[float, float, float] | None = None,
    ranking_score: float | None = None,
    ranking_score_source: str | None = None,
    ranking_score_direction: str | None = None,
    chain: str | None = None,
    drop_resnames: list[str] | None = None,
) -> CuratedReceptor:
    """Curate any receptor PDB (AF3, apo, analogue, homologue, product) into
    EnzyRxPair's downstream conventions.

    `pocket_center` is honored only for `apo` mode. For other modes the box is
    derived from the (kept-or-dropped) ligand position.

    `chain` keeps only that chain; `drop_resnames` removes residues (e.g.
    crystallization additives) before anything else, together with their
    LINK records. LINK records to metal ions are coordination, not bonds, and
    are accepted, as `metalc` is for mmCIF.
    """
    in_pdb = Path(in_pdb)
    out_dir = Path(out_dir)
    if chain or drop_resnames:
        if in_pdb.suffix.lower() in {".cif", ".mmcif"}:
            raise ValueError("chain / drop_resnames selection needs a PDB-format input")
        out_dir.mkdir(parents=True, exist_ok=True)
        in_pdb = _select_pdb(in_pdb, out_dir / "selected_input.pdb", chain,
                             {r.upper() for r in (drop_resnames or [])})
    if in_pdb.suffix.lower() in {".cif", ".mmcif"}:
        import gemmi

        block = gemmi.cif.read_file(str(in_pdb)).sole_block()
        unsupported = [value for value in block.find_values('_struct_conn.conn_type_id')
                       if value.lower() in {'disulf', 'covale'}]
    else:
        unsupported = [line[:6].strip() for line in in_pdb.read_text().splitlines()
                       if line.startswith('SSBOND')
                       or (line.startswith('LINK') and not _is_metal_link(line))]
    if unsupported:
        raise ValueError('Curation cannot preserve explicit inter-residue bonds; '
                         'provide an independently prepared and bond-validated receptor. '
                         'Do not delete connection records to bypass this check.')
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_static = list(keep_static or DEFAULT_KEEP_STATIC_ENTITIES)

    structure = parse_pdb(in_pdb)

    # Mode → ligand resnames resolution
    if source_mode == "apo":
        ligand_resnames = ligand_resnames or []
    else:
        if not ligand_resnames:
            primary = _auto_detect_ligand(structure, keep_static)
            ligand_resnames = [primary] if primary else []
        if not ligand_resnames and source_mode != "apo":
            raise ValueError(
                f"source_mode={source_mode!r} requires a ligand, none detected"
            )

    keep_ligand_in_receptor = source_mode == "product"

    kept_lines: list[str] = []
    ligand_coords: list[np.ndarray] = []
    static_kept: set[str] = set()
    n_ligand_dropped = 0
    n_ligand_kept = 0
    water_atoms_kept = 0
    water_atoms_dropped = 0
    # Accept PDB or CIF; CIF goes through gemmi → PDB-format text in the
    # `validation.structure_io.read_as_pdb_text` helper.
    from ..validation.structure_io import read_as_pdb_text

    text = read_as_pdb_text(in_pdb)
    connections = _connection_records(text)
    for raw_line in text.splitlines():
        line = raw_line + "\n"
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        resname = line[17:20].strip()
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        if resname in ligand_resnames:
            ligand_coords.append(np.array([x, y, z]))
            if keep_ligand_in_receptor:
                kept_lines.append(line)
                n_ligand_kept += 1
            else:
                n_ligand_dropped += 1
            continue
        if _is_water(resname):
            if keep_waters:
                kept_lines.append(line)
                water_atoms_kept += 1
            else:
                water_atoms_dropped += 1
            continue
        if _is_protein(resname) or _is_static_entity(resname, keep_static):
            kept_lines.append(line)
            if _is_static_entity(resname, keep_static):
                static_kept.add(resname)
            continue
    if not kept_lines:
        raise ValueError(f"no atoms kept from {in_pdb}")

    receptor_pdb = out_dir / "receptor.pdb"
    receptor_pdb.write_text(_with_connections(kept_lines, connections))
    stripped_pdb = out_dir / "stripped.pdb"
    if keep_ligand_in_receptor:
        # For `product` mode, also emit a ligand-stripped copy so caller can
        # use it as a docking receptor if desired.
        stripped_lines = [
            ln for ln in kept_lines if ln[17:20].strip() not in ligand_resnames
        ]
        stripped_pdb.write_text(_with_connections(stripped_lines, connections))
    else:
        stripped_pdb.write_text(receptor_pdb.read_text())

    # Box derivation
    if ligand_coords:
        coords = np.array(ligand_coords)
        center = tuple(float(v) for v in coords.mean(axis=0))
        size = tuple(
            float(coords[:, i].max() - coords[:, i].min() + 2 * pocket_padding)
            for i in range(3)
        )
    elif pocket_center is not None:
        center = tuple(float(v) for v in pocket_center)
        size = (20.0, 20.0, 20.0)
    else:
        kept = parse_pdb(receptor_pdb)
        if kept.atoms:
            coords = np.array([a.coord for a in kept.atoms])
            center = tuple(float(v) for v in coords.mean(axis=0))
        else:
            center = (0.0, 0.0, 0.0)
        size = (20.0, 20.0, 20.0)

    primary_lig = ligand_resnames[0] if ligand_resnames else None
    pocket_meta = out_dir / "pocket.json"
    pocket_dict: dict[str, object] = {
        "source_mode": source_mode,
        "ligand_resname": primary_lig,
        "pocket_center": center,
        "pocket_size": size,
        "static_entities_kept": sorted(static_kept),
        "n_ligand_atoms_dropped": n_ligand_dropped,
        "n_ligand_atoms_kept": n_ligand_kept,
        "water_atoms_kept": water_atoms_kept,
        "water_atoms_dropped": water_atoms_dropped,
        "keep_waters": keep_waters,
    }
    if ranking_score is not None:
        pocket_dict["ranking_score"] = float(ranking_score)
        if ranking_score_source:
            pocket_dict["ranking_score_source"] = ranking_score_source
        if ranking_score_direction:
            pocket_dict["ranking_score_direction"] = ranking_score_direction
    pocket_meta.write_text(json.dumps(pocket_dict, indent=2))
    res = CuratedReceptor(
        receptor_pdb=receptor_pdb,
        stripped_pdb=stripped_pdb,
        pocket_center=center,
        pocket_size=size,
        static_entities_kept=sorted(static_kept),
        ligand_resname=primary_lig,
        source_mode=source_mode,
    )
    (out_dir / "receptor_meta.json").write_text(
        json.dumps(asdict(res), indent=2, default=str)
    )
    return res
