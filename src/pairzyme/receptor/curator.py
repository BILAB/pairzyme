"""General-purpose receptor curation, source-agnostic.

Supports five input modes:

| mode      | description                                | ligand action  | pocket source                    |
| --------- | ------------------------------------------ | -------------- | -------------------------------- |
| af3       | AF3 / Boltz / Chai output complex          | drop           | ligand centroid                  |
| apo       | apo crystal / homology model, no ligand    | n/a (no drop)  | user-supplied                    |
| analogue  | crystal with substrate analogue            | drop analogue  | analogue centroid                |
| homologue | superposed homologue PDB with ligand       | drop ligand    | ligand centroid                  |
| product   | product-only crystal, ligand kept as-is    | KEEP ligand    | ligand centroid                  |

`product` mode is the only one that retains ligand atoms in the curated PDB,
because the user wants to use the existing pose as a reference (atom ordering
must be reconciled separately via `aam.atom_order_check`).

Everything else in the file but water stays: whether a molecule is a cofactor or an
additive of the crystal cannot be read from its name, so it is reported and
removed only by `drop_resnames`.

All five modes flow through `curate_receptor` directly; there is no
mode-specific wrapper module.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import gemmi
import numpy as np

from ..validation.qmmm_oracle import (
    STANDARD_AMINO_ACIDS,
    WATER_RESNAMES,
    chain_residues,
)

from ..validation.structure_io import (
    atom_serial,
    conect_line,
    decode_pdb_number,
    detect_format,
    pdb_element,
    read_with_component_bonds,
)

log = logging.getLogger(__name__)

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


def _residue_label(key: str) -> str:
    """``CHAIN:RESSEQ`` with the insertion code, from columns 18-27 of an atom line."""
    return f"{key[4].strip()}:{decode_pdb_number(key[5:9])}{key[9:].strip()}"


# Common additives of crystals, glycans and cofactors. The list only makes curation ask: a molecule on it
# marks the pocket if the user names it, and is never removed for being on it.
_ASK_FIRST = {
    "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "P6G", "MPD", "DMS", "SO4", "PO4", "ACT", "ACY", "FMT", "CIT",
    "TRS", "MES", "EPE", "IMD", "BME", "DTT", "NO3", "NAG", "NDG", "BMA", "MAN", "FUC", "GAL", "SIA", "UNX", "UNL",
    "FAD", "FMN", "NAD", "NAP", "NAI", "NDP", "SAM", "SAH", "PLP", "HEM", "COA", "TPP", "SF4", "FES",
}


def _only_molecule(text: str, in_chain: set[str], enzyme: list[str], between: list) -> str | None:
    """The residue name of the one molecule that can be the ligand; several stop the curation.

    Ions (one atom of a metal or halogen), protein, water and residues named in ``enzyme`` are none.
    A molecule that is bonded to the protein (``between``: the bonds between residues) or usually is an
    additive or a cofactor is not taken either.
    """
    sizes: dict[str, dict[str, int]] = {}
    ions = set()
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and line[17:27] not in in_chain:
            name = line[17:20].strip()
            if not (_is_protein(name) or _is_water(name) or name in enzyme or pdb_element(line) in {"H", "D"}):
                copies = sizes.setdefault(name, {})
                copies[line[17:27]] = copies.get(line[17:27], 0) + 1
                if _is_metal_atom(line) or pdb_element(line) in {"F", "CL", "BR", "I"}:
                    ions.add(name)
    found = {name: copies for name, copies in sizes.items() if max(copies.values()) > 1 or name not in ions}
    if len(found) > 1:
        listed = ", ".join(f"{name} {_residue_label(next(iter(copies)))} ({max(copies.values())} heavy atoms)"
                           for name, copies in found.items())
        raise ValueError(f"several molecules can be the ligand that marks the pocket: {listed}. Name it with --ligand "
                         "(predict: --ligand-resname); the others stay in the receptor, unless --drop-resname removes them")
    for name, copies in found.items():
        bonded = any({a, b} & copies.keys() and any(_is_protein(r[:3].strip()) for r in (a, b))
                     for (a, _), (b, _) in between)
        if bonded or name in _ASK_FIRST:
            raise ValueError(f"the only molecule is {name} {_residue_label(next(iter(copies)))}, which "
                             + ("is bonded to the protein" if bonded else "usually is an additive or a cofactor")
                             + ". If it marks the pocket, name it with --ligand (predict: --ligand-resname)")
    return next(iter(found), None)


_BOND_ERROR = ('Curation cannot preserve the bond(s) between residues {bonds}. Remove one of the residues with '
               '--drop-resname if it is not part of the enzyme (a glycan, a crosslinker), or provide an '
               'independently prepared and bond-validated receptor. Do not delete connection records to bypass '
               'this check.')


def _link_atoms(line: str) -> tuple[tuple[str, str], tuple[str, str]]:
    return ((line[12:16].strip(), line[17:27]), (line[42:46].strip(), line[47:57]))


def _is_metal_link(line: str, atoms: dict) -> bool:
    return any(_is_metal_atom(atoms[end]) for end in _link_atoms(line) if end in atoms)


def _is_metal_atom(line: str) -> bool:
    return gemmi.Element(pdb_element(line)).is_metal


def _is_cys_sulfur(line: str) -> bool:
    return line[17:20].strip() in {"CYS", "CYX"} and line[12:16].strip() == "SG"


def _ssbond_residues(line: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """(chain, resseq+icode) of both cysteines, or None if the record is not Cys-Cys."""
    if line[11:14].strip() not in {"CYS", "CYX"} or line[25:28].strip() not in {"CYS", "CYX"}:
        return None
    return (line[15:16], line[17:22].strip()), (line[29:30], line[31:36].strip())


def _link_residues(line: str) -> tuple[tuple[str, str], tuple[str, str]]:
    return (line[21:22], line[22:27].strip()), (line[51:52], line[52:57].strip())


def _conect_serials(line: str) -> tuple[int, ...]:
    line = line.rstrip()
    return tuple(decode_pdb_number(line[i:i + 5]) for i in range(6, len(line), 5) if line[i:i + 5].strip())


def _connection_records(text: str) -> list[tuple[int, ...]]:
    """CONECT records that curation can carry over: bonds inside a residue and Cys-Cys disulfides.

    Metal coordination is not a bond and is left to the LINK records; other
    bonds between residues are judged by `_bonds_between_residues`.
    """
    atoms = {atom_serial(line): line for line in text.splitlines()
             if line.startswith(('ATOM  ', 'HETATM'))}
    records = []
    for line in text.splitlines():
        if not line.startswith('CONECT'):
            continue
        serials = _conect_serials(line)
        if len(serials) < 2 or any(serial not in atoms for serial in serials):
            raise ValueError('Invalid CONECT atom references; resolve the source structure first')
        first = atoms[serials[0]]
        partners = [serial for serial in serials[1:] if atoms[serial][17:27] == first[17:27]
                    or (_is_cys_sulfur(first) and _is_cys_sulfur(atoms[serial]))]
        if partners:
            records.append((serials[0], *partners))
    return records


def _bonds_between_residues(text: str) -> list[tuple[tuple[str, str], tuple[str, str]]]:
    """Bonds named by LINK, SSBOND or CONECT that are neither a disulfide, a metal contact nor a
    peptide bond: ((residue columns 18-27, atom), (residue, atom))."""
    lines = text.splitlines()
    atoms = {atom_serial(ln): ln for ln in lines if ln.startswith(('ATOM  ', 'HETATM'))}
    by_atom = {(ln[12:16].strip(), ln[17:27]): ln for ln in atoms.values()}
    order = {key: n for n, key in enumerate(dict.fromkeys(ln[17:27] for ln in atoms.values()))}

    def peptide(a, b):
        """C of a residue and N of the next one: modified residues have these bonds recorded."""
        (ra, na), (rb, nb) = (a, b) if a[1] == 'C' else (b, a)
        return (na, nb) == ('C', 'N') and ra[4] == rb[4] and order.get(rb, -9) - order.get(ra, -1) == 1
    pairs = []
    for ln in lines:
        if ln.startswith('LINK') and not _is_metal_link(ln, by_atom):
            ln = ln.ljust(80)
            pairs.append(((ln[17:27], ln[12:16].strip()), (ln[47:57], ln[42:46].strip())))
        elif ln.startswith('SSBOND') and _ssbond_residues(ln) is None:
            ln = ln.ljust(80)
            pairs.append(((f'{ln[11:14]} {ln[15]}{ln[17:22]}', 'SG'), (f'{ln[25:28]} {ln[29]}{ln[31:36]}', 'SG')))
        elif ln.startswith('CONECT'):
            serials = _conect_serials(ln)
            for other in serials[1:]:
                a, b = atoms[serials[0]], atoms[other]
                if a[17:27] != b[17:27] and not (_is_cys_sulfur(a) and _is_cys_sulfur(b)) \
                        and not (_is_metal_atom(a) or _is_metal_atom(b)):
                    pairs.append(((a[17:27], a[12:16].strip()), (b[17:27], b[12:16].strip())))
    if any(not res[3:].strip() for pair in pairs for res, _ in pair):
        raise ValueError('Invalid LINK or SSBOND record: it names no residue')
    seen, out = set(), []
    for a, b in pairs:
        if frozenset((a, b)) not in seen and not peptide(a, b):
            seen.add(frozenset((a, b)))
            out.append((a, b))
    return out


def _bond_text(bond) -> str:
    return ' - '.join(f"{res[:3].strip()} {res[4].strip()}:{res[5:].strip()} {atom}" for res, atom in bond)


def _selenomethionine_to_methionine(text: str) -> tuple[str, list[str]]:
    """MSE, which replaces MET for phasing, back to MET (as pdb4amber does): SE becomes SD."""
    out, found = [], {}
    for ln in text.splitlines():
        if ln.startswith(('ATOM  ', 'HETATM', 'ANISOU')) and ln[17:20] == 'MSE':
            found[ln[20:27]] = None
            ln = (ln if ln.startswith('ANISOU') else 'ATOM  ' + ln[6:]).ljust(80)
            ln = ln[:17] + 'MET' + ln[20:]
            if ln[12:16].strip().upper() == 'SE':
                ln = ln[:12] + ' SD ' + ln[16:76] + ' S' + ln[78:]
        elif ln.startswith('LINK'):
            ln = ln.replace('MSE', 'MET')
        out.append(ln.rstrip())
    return '\n'.join(out) + '\n', [k.strip() for k in found]


def _ligand_site(atoms: dict[str, list], names: list[str], chosen: str | None) -> tuple[list[str], list[str]]:
    """Residues of one binding site, and the other copies of the ligand.

    A homo-oligomer or a crystal with several molecules holds the ligand more
    than once, and a box around all copies is no pocket. The site is the first
    copy (or ``chosen``) and the other listed ligands that touch it.
    """
    from ..validation.qmmm_oracle import parse_residue_id

    label = _residue_label
    if chosen is not None:
        chain, number, icode = parse_residue_id(chosen)
        start = next((k for k in atoms if label(k) == f"{chain}:{number}{icode}"), None)
        if start is None:
            raise ValueError(f"--ligand-residue {chosen} is not one of the ligand residues: "
                             f"{', '.join(map(label, atoms))}")
    else:
        start = min(atoms, key=lambda k: names.index(k[:3].strip()))
    site, taken = [start], {start[:3]}
    while True:
        near = [(min(float(np.linalg.norm(np.array(atoms[k])[:, None] - np.array(atoms[s])[None], axis=2).min())
                     for s in site), k) for k in atoms if k not in site and k[:3] not in taken]
        near = [x for x in near if x[0] < 6.0]
        if not near:
            break
        k = min(near)[1]
        site.append(k)
        taken.add(k[:3])
    return site, [label(k) for k in atoms if k not in site]


def _pair_records(text: str) -> tuple[list[str], list[str]]:
    """SSBOND and LINK lines for the disulfides and metal contacts that only CONECT records name."""
    lines = text.splitlines()
    atoms = {atom_serial(ln): ln for ln in lines if ln.startswith(("ATOM  ", "HETATM"))}
    said = set()
    for ln in lines:
        if ln.startswith("SSBOND") and _ssbond_residues(ln):
            said.add(frozenset(_ssbond_residues(ln)))
        elif ln.startswith("LINK"):
            # a residue can hold a metal by several atoms
            said.add(frozenset((ln[k:k + 4].strip(), *end) for k, end in zip((12, 42), _link_residues(ln))))
    bridges, links = [], []
    for ln in lines:
        if not ln.startswith("CONECT"):
            continue
        serials = _conect_serials(ln)
        for other in serials[1:]:
            a, b = atoms.get(serials[0]), atoms.get(other)
            if a is None or b is None or a[17:27] == b[17:27]:
                continue
            ends = frozenset((x[21:22], x[22:27].strip()) for x in (a, b))
            contact = frozenset((x[12:16].strip(), x[21:22], x[22:27].strip()) for x in (a, b))
            if ends in said or contact in said:
                continue
            d = sum((float(a[i:i + 8]) - float(b[i:i + 8])) ** 2 for i in (30, 38, 46)) ** 0.5
            if _is_cys_sulfur(a) and _is_cys_sulfur(b):
                said.add(ends)
                bridges.append(f"SSBOND {len(bridges) + 1:3d} CYS {a[21]} {a[22:27]}   CYS {b[21]} {b[22:27]}"
                               f"{'':23s}{'1555':>6s} {'1555':>6s} {d:5.2f}")
            elif _is_metal_atom(a) or _is_metal_atom(b):
                said.add(contact)
                links.append(f"LINK        {a[12:16]} {a[17:20]} {a[21]}{a[22:27]}{'':15s}{b[12:16]} {b[17:20]} "
                             f"{b[21]}{b[22:27]}  {'1555':>6s} {'1555':>6s} {d:5.2f}")
    return bridges, links


def _with_connections(lines: list[str], records: list[tuple[int, ...]],
                      header: list[str] = ()) -> str:
    """Atom lines plus the connection records whose atoms are all present."""
    serials = {atom_serial(line) for line in lines}
    residues = {(line[21:22], line[22:27].strip()) for line in lines}
    atoms = {(line[12:16].strip(), line[17:27]) for line in lines}
    kept_header = []
    for line in header:
        if line.startswith("SSBOND"):
            ends = _ssbond_residues(line)
            keep = ends and all(end in residues for end in ends)
        else:
            keep = all(end in atoms for end in _link_atoms(line))
        if keep:
            kept_header.append(line.rstrip() + '\n')
    connections = []
    for record in records:
        partners = [serial for serial in record[1:] if serial in serials]
        if record[0] in serials and partners:
            connections.append(conect_line((record[0], *partners)) + '\n')
    return ''.join(kept_header + lines + connections) + 'END\n'


def _resolve_altlocs(text: str) -> tuple[str, list[str]]:
    """Keep one alternate location per residue: of those that name the most heavy
    atoms, the one with the highest occupancy, first on ties.

    Returns the text with the altLoc column cleared and the residues resolved.
    """
    occ: dict[str, dict[str, float]] = {}
    heavy: dict[tuple[str, str], set[str]] = {}
    for line in text.splitlines():
        if line.startswith(('ATOM  ', 'HETATM')) and line[16:17].strip():
            value = float(line[54:60]) if line[54:60].strip() else 0.0
            by_alt = occ.setdefault(line[17:27], {})
            by_alt[line[16]] = max(by_alt.get(line[16], 0.0), value)
            names = heavy.setdefault((line[17:27], line[16]), set())
            if (line[76:78].strip() or line[12:16].strip().lstrip('0123456789')[:1]).upper() not in {'H', 'D'}:
                names.add(line[12:16])
    if not occ:
        return text, []
    # microheterogeneity: two residue names at one position are alternatives too; they differ in
    # size, so occupancy alone decides between them
    best: dict[str, tuple[str, str]] = {}
    for reskey, by_alt in occ.items():
        alt = min(by_alt, key=lambda x: (-len(heavy[reskey, x]), -by_alt[x], x))
        old = best.get(reskey[3:])
        if old is None or (-by_alt[alt], alt) < (-occ[old[0]][old[1]], old[1]):
            best[reskey[3:]] = (reskey, alt)
    out, dropped, chosen_atoms = [], set(), set()
    for line in text.splitlines():
        if line.startswith(('ATOM  ', 'HETATM', 'ANISOU')) and line[16:17].strip():
            if best.get(line[20:27]) != (line[17:27], line[16]):
                if not line.startswith('ANISOU'):
                    dropped.add(atom_serial(line))
                continue
            if not line.startswith('ANISOU'):
                chosen_atoms.add((line[12:16].strip(), line[17:27], line[16]))
            line = line[:16] + ' ' + line[17:]
        out.append(line)
    final = []
    for line in out:
        if line.startswith('CONECT'):
            serials = _conect_serials(line)
            partners = [s for s in serials[1:] if s not in dropped]
            if serials[0] in dropped or not partners:
                continue
            line = conect_line((serials[0], *partners))
        elif line.startswith('LINK'):
            ends = _link_atoms(line)
            if any(line[i:i + 1].strip() and (*end, line[i]) not in chosen_atoms
                   for i, end in zip((16, 46), ends)):
                continue
            line = line[:16] + ' ' + line[17:46] + ' ' + line[47:]
        final.append(line)
    return '\n'.join(final) + '\n', sorted(f"{k[0].strip()} ({k[1]})" for k in best.values())


def _select_pdb(src: Path, dst: Path, chain: str | None, drop: set[str]) -> Path:
    """Write ``src`` restricted to ``chain`` and without residues in ``drop``.

    Connection records (SSBOND, LINK, CONECT) are kept when the atoms they
    join are kept.
    """
    kept: set[tuple[str, str, str]] = set()
    serials: set[int] = set()
    known: set[int] = set()
    out = []
    lines = src.read_text().splitlines()
    from ..validation.structure_io import require_single_model

    require_single_model("\n".join(lines), str(src))
    present = {ln[17:20].strip().upper() for ln in lines if ln.startswith(("ATOM", "HETATM"))}
    if chain and not any(ln.startswith(("ATOM", "HETATM")) and ln[21:22] == chain for ln in lines):
        raise ValueError(f"no atoms on chain {chain!r} in {src}")
    missing = sorted(drop - present)
    if missing:
        raise ValueError(f"residues to drop are not in {src}: {', '.join(missing)}")
    for ln in lines:
        if ln.startswith(("ATOM", "HETATM")):
            known.add(atom_serial(ln))
        if ln.startswith(("ATOM", "HETATM", "ANISOU", "TER")):
            if ln.startswith("TER") and len(ln) < 22:
                continue
            if chain and ln[21] != chain:
                continue
            if ln[17:20].strip().upper() in drop:
                continue
            if ln.startswith(("ATOM", "HETATM")):
                kept.add((ln[17:20].strip(), ln[21], ln[22:27].strip()))
                serials.add(atom_serial(ln))
        elif ln.startswith(("LINK", "SSBOND", "CONECT", "MODEL", "ENDMDL", "MASTER", "END")):
            continue
        out.append(ln)
    links = [ln for ln in lines if ln.startswith("LINK")
             and (ln[17:20].strip(), ln[21], ln[22:27].strip()) in kept
             and (ln[47:50].strip(), ln[51], ln[52:57].strip()) in kept]
    ssbonds = [ln for ln in lines if ln.startswith("SSBOND")
               and (not chain or (ln[15] == chain and ln[29] == chain))]
    conect = []
    for ln in lines:
        if ln.startswith("CONECT"):
            record = _conect_serials(ln)
            if any(s not in known for s in record):
                raise ValueError('Invalid CONECT atom references; resolve the source structure first')
            partners = [s for s in record[1:] if s in serials]
            if record[0] in serials and partners:
                conect.append(conect_line((record[0], *partners)))
    dst.write_text("\n".join(ssbonds + links + out + conect + ["END"]) + "\n")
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
    ligand_residue: str | None = None,
    drop_resnames: list[str] | None = None,
) -> CuratedReceptor:
    """Curate any receptor PDB (AF3, apo, analogue, homologue, product) into
    PairZyme's downstream conventions.

    `pocket_center` is required for `apo` mode, and only used there. For other
    modes the box is derived from the (kept-or-dropped) ligand position. The
    ligand has to be named if the structure holds more than one molecule.

    `chain` keeps only that chain; `drop_resnames` removes residues (e.g.
    crystallization additives) before anything else, together with their
    LINK records; bonds that this cuts are listed in `pocket.json`. LINK records
    to metal ions are coordination, not bonds, and are accepted, as `metalc` is
    for mmCIF. Disulfides are kept; any other bond
    between residues stops the curation. One alternate location is kept per
    residue (the most complete, then the highest occupancy). All other residues
    stay and are listed as `static_entities_kept`; a modified amino acid stops the
    curation unless `keep_static` names it. `keep_static` also names molecules that
    are part of the enzyme and not the ligand.
    """
    if source_mode == "apo" and pocket_center is None and not ligand_resnames:
        raise ValueError("--mode apo needs --pocket-center x,y,z: without a ligand nothing marks the pocket. Take the "
                         "centre of the catalytic residues, or of the ligand of a superposed homologue")
    in_pdb = Path(in_pdb)
    out_dir = Path(out_dir)
    removed: dict[str, int] = {}
    cut: list[str] = []
    if chain or drop_resnames:
        out_dir.mkdir(parents=True, exist_ok=True)
        if detect_format(in_pdb) == "cif":
            # covalent and coordination records become LINK, which is checked below
            text, renamed = read_with_component_bonds(in_pdb)
            chain = renamed.get(chain, chain)        # the name in the file, or the one written instead
            in_pdb = out_dir / "converted_input.pdb"
            in_pdb.write_text(text)
        source = in_pdb.read_text()
        drop = {r.upper() for r in (drop_resnames or [])}
        in_pdb = _select_pdb(in_pdb, out_dir / "selected_input.pdb", chain, drop)
        gone = [ln for ln in source.splitlines() if ln.startswith(("ATOM", "HETATM"))
                and ln[17:20].strip().upper() in drop and (not chain or ln[21] == chain)]
        for ln in gone:
            removed[ln[17:20].strip()] = removed.get(ln[17:20].strip(), 0) + 1
        dropped = {ln[17:27] for ln in gone}
        cut = [_bond_text(b) for b in _bonds_between_residues(source)
               if sum(res in dropped for res, _ in b) == 1 and all(not chain or res[4] == chain for res, _ in b)]
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_static = list(keep_static or [])

    from ..validation.structure_io import require_single_model

    text = read_with_component_bonds(in_pdb)[0]
    require_single_model(text, str(in_pdb))
    text, altlocs = _resolve_altlocs(text)
    selenium: list[str] = []
    if "MSE" not in keep_static:
        text, selenium = _selenomethionine_to_methionine(text)
        if selenium:
            log.warning("%d selenomethionine residue(s) written as methionine: %s", len(selenium), ", ".join(selenium))
    in_chain = chain_residues([ln for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))])

    connections = _connection_records(text)
    between = _bonds_between_residues(text)

    # Mode → ligand resnames resolution
    if source_mode == "apo":
        ligand_resnames = ligand_resnames or []
    else:
        if not ligand_resnames:
            primary = _only_molecule(text, in_chain, keep_static, between)
            if primary:
                log.warning("no ligand was named; %s, the only molecule, marks the pocket", primary)
            ligand_resnames = [primary] if primary else []
        if not ligand_resnames and source_mode != "apo":
            raise ValueError(
                f"source_mode={source_mode!r} requires a ligand, none detected"
            )

    keep_ligand_in_receptor = source_mode == "product"

    kept_lines: list[str] = []
    ligand_coords: dict[str, list[tuple[float, float, float]]] = {}
    static_kept: set[str] = set()
    n_ligand_dropped = 0
    n_ligand_kept = 0
    water_atoms_kept = 0
    water_atoms_dropped = 0
    bridges, links = _pair_records(text)
    header = [*(ln for ln in text.splitlines() if ln.startswith("SSBOND")), *bridges,
              *(ln for ln in text.splitlines() if ln.startswith("LINK")), *links]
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
            ligand_coords.setdefault(line[17:27], []).append((x, y, z))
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
        if not _is_protein(resname):
            if line[17:27] in in_chain and resname not in keep_static:
                raise ValueError(
                    f"residue {line[17:27].strip()} is a modified amino acid of the chain; "
                    "pass --keep-resname to keep it or --drop-resname to remove it")
            static_kept.add(resname)
        kept_lines.append(line)
    if source_mode != "apo" and not ligand_coords:
        raise ValueError("No ligand atoms remain. Select a ligand present in the output chains with --ligand.")
    if not kept_lines:
        raise ValueError(f"no atoms kept from {in_pdb}")
    kept_residues = {ln[17:27] for ln in kept_lines}
    lost = [b for b in between if all(res in kept_residues for res, _ in b)]
    if lost:
        raise ValueError(_BOND_ERROR.format(bonds="; ".join(map(_bond_text, lost))))
    by_atom = {(ln[12:16].strip(), ln[17:27]): ln for ln in kept_lines}
    header = [ln for ln in header if not ln.startswith("LINK") or _is_metal_link(ln, by_atom)]
    cut += [_bond_text(b) for b in between if sum(res in kept_residues for res, _ in b) == 1]
    if cut:
        log.warning("bonds to removed residues are gone, and the residue that stays is taken as free: %s", "; ".join(cut))

    receptor_pdb = out_dir / "receptor.pdb"
    receptor_pdb.write_text(_with_connections(kept_lines, connections, header))
    stripped_pdb = out_dir / "stripped.pdb"
    if keep_ligand_in_receptor:
        # For `product` mode, also emit a ligand-stripped copy so caller can
        # use it as a docking receptor if desired.
        stripped_lines = [
            ln for ln in kept_lines if ln[17:20].strip() not in ligand_resnames
        ]
        stripped_pdb.write_text(_with_connections(stripped_lines, connections, header))
    else:
        stripped_pdb.write_text(receptor_pdb.read_text())

    # Box derivation
    other_sites: list[str] = []
    if ligand_coords:
        site, other_sites = _ligand_site(ligand_coords, ligand_resnames, ligand_residue)
        if other_sites:
            log.warning("the pocket is the site of %s; other copies of the ligand: %s (choose with "
                        "--ligand-residue CHAIN:RESSEQ)", " + ".join(k.strip() for k in site), ", ".join(other_sites))
        coords = np.array([xyz for k in site for xyz in ligand_coords[k]])
        center = tuple(float(v) for v in coords.mean(axis=0))
        size = tuple(
            float(coords[:, i].max() - coords[:, i].min() + 2 * pocket_padding)
            for i in range(3)
        )
    elif pocket_center is not None:
        center = tuple(float(v) for v in pocket_center)
        size = (20.0, 20.0, 20.0)
    else:
        raise ValueError("No ligand atoms mark the pocket. Give --pocket-center x,y,z.")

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
        "other_residues_removed": dict(sorted(removed.items())),
        "altloc_residues_resolved": altlocs,
        "selenomethionine_to_methionine": selenium,
        "bonds_to_removed_residues": cut,
        "other_copies_of_ligand": other_sites,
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
