"""Score named or mapped reaction bonds against the targets for their direction."""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..defaults import (
    DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
    DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
)
from ..docking.reactive_distance import compute_reactive_distance
from ..validation.qmmm_oracle import parse_pdb, parse_residue_id

AtomKey = tuple[str, str]
AtomPair = tuple[AtomKey, AtomKey] | tuple[AtomKey, AtomKey, str]


def _coordinates(structure, key: AtomKey):
    selector, name = key
    if ":" in selector:
        try:
            residue = parse_residue_id(selector)
        except ValueError as exc:
            raise ValueError("--bond-atoms or bond_changes_named: use CHAIN:RESSEQ for the residue") from exc
        matches = [a for a in structure.atoms if a.residue_key == residue and a.name == name]
    else:
        matches = [a for a in structure.atoms if a.resname == selector and a.name == name]
    if len(matches) != 1:
        raise ValueError(f"reactive atom {selector}/{name} has {len(matches)} matches; require one unique native identity; use an existing CHAIN:RESSEQ/ATOM")
    return matches[0].coord


def _bond_kind(kind, option: str) -> str:
    if kind not in {"forming", "breaking"}:
        raise ValueError(f"{option} kind must be forming or breaking")
    return kind


def parse_atom_pairs_arg(spec: str) -> list[AtomPair]:
    """Read comma-separated RES/ATOM-RES/ATOM pairs, optionally with a kind prefix."""
    pairs: list[AtomPair] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        kind, sep, pair = chunk.partition("=")
        if sep:
            _bond_kind(kind, "--bond-atoms")
        else:
            pair = chunk
        try:
            ra, rest = pair.split("/", 1)
            na, second = rest.split("-", 1)
            rb, nb = second.split("/", 1)
            a, b = (ra.strip(), na.strip()), (rb.strip(), nb.strip())
            if not all((*a, *b)):
                raise ValueError
        except ValueError as exc:
            raise ValueError("--bond-atoms requires [forming=|breaking=]RES/ATOM-RES/ATOM") from exc
        pairs.append((a, b, kind) if sep else (a, b))
    return pairs


def load_atom_pairs_from_map(map_json_path: Path) -> list[AtomPair] | None:
    """Read named pairs with their forming or breaking direction."""
    data = json.loads(Path(map_json_path).read_text())
    block = data.get("bond_changes_named")
    if not block:
        return None
    pairs: list[AtomPair] = []
    for entry in block:
        atoms = entry.get("atoms") or []
        if len(atoms) != 2:
            raise ValueError("bond_changes_named entries require two atoms")
        a, b = ((str(atom.get("residue") or atom.get("resname") or "").strip(),
                 str(atom.get("name") or "").strip()) for atom in atoms)
        if not all((*a, *b)):
            raise ValueError("bond_changes_named atoms require a residue identifier and an atom name")
        pairs.append((a, b, _bond_kind(entry.get("kind"), "bond_changes_named")))
    return pairs


def compute_pair_reactive_deviation_by_atom_pairs(
    r_complex_pdb: Path,
    p_complex_pdb: Path,
    atom_pairs: list[AtomPair],
    *,
    nac_target_a: float = DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
    bond_target_a: float = DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
) -> dict[str, float | list[float]]:
    """Score named pairs. A pair with no kind denotes a forming bond."""
    r, p = parse_pdb(r_complex_pdb), parse_pdb(p_complex_pdb)
    r_dist, p_dist, kinds = [], [], []
    for a, b, *kind in atom_pairs:
        kinds.append(_bond_kind(kind[0], "atom_pairs") if kind else "forming")
        r_dist.append(float(math.dist(_coordinates(r, a), _coordinates(r, b))))
        p_dist.append(float(math.dist(_coordinates(p, a), _coordinates(p, b))))
    return _deviation(r_dist, p_dist, kinds, nac_target_a, bond_target_a)


def _deviation(r_dist, p_dist, kinds, nac, bond):
    r_targets, p_targets = [], []
    for kind in kinds:
        tr, tp = (nac, bond) if kind == "forming" else (bond, nac)
        r_targets.append(tr)
        p_targets.append(tp)
    error = sum(abs(r - tr) + abs(p - tp)
                for r, p, tr, tp in zip(r_dist, p_dist, r_targets, p_targets))
    return {"deviation": error if kinds else float("nan"),
            "r_per_pair": r_dist, "p_per_pair": p_dist,
            "r_targets": r_targets, "p_targets": p_targets, "n_pairs": len(kinds)}


def compute_pair_reactive_deviation(
    r_complex_pdb: Path,
    p_complex_pdb: Path,
    map_json_path: Path,
    *,
    ligand_chain: str = "X",
    nac_target_a: float = DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
    bond_target_a: float = DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
    atom_pairs: list[AtomPair] | None = None,
) -> dict[str, float | list[float]]:
    """Pair-level reactive-atom deviation.

    If ``atom_pairs`` is given (or ``map_json_path`` has ``bond_changes_named``),
    distances are resolved by ``(resname, atom_name)`` lookup across all chains.
    Otherwise the mapped-SMILES single-chain path is used.

    Returns
    -------
    dict with keys:
        ``deviation`` — scalar Σ|d - target| over forming/breaking bonds, R + P.
        ``r_per_pair`` / ``p_per_pair`` — per-bond distances.
        ``r_targets`` / ``p_targets`` — applied target per bond.
        ``n_pairs`` — number of bond changes successfully scored.
    """
    if atom_pairs is None:
        atom_pairs = load_atom_pairs_from_map(map_json_path)
    if atom_pairs is not None:
        return compute_pair_reactive_deviation_by_atom_pairs(
            r_complex_pdb,
            p_complex_pdb,
            atom_pairs,
            nac_target_a=nac_target_a,
            bond_target_a=bond_target_a,
        )
    r_dist, p_dist, kinds = [], [], []
    for kind in ("forming", "breaking"):
        options = {"ligand_chain": ligand_chain, "include_forming": kind == "forming",
                   "include_breaking": kind == "breaking"}
        r = compute_reactive_distance(r_complex_pdb, map_json_path, side="R", **options)
        p = compute_reactive_distance(p_complex_pdb, map_json_path, side="P", **options)
        left, right = r.get("per_pair", []), p.get("per_pair", [])
        if len(left) != len(right):
            raise ValueError(f"map JSON: supply bond_changes_named for {kind} atoms in both states")
        r_dist.extend(left)
        p_dist.extend(right)
        kinds.extend([kind] * len(left))
    return _deviation(r_dist, p_dist, kinds, nac_target_a, bond_target_a)
