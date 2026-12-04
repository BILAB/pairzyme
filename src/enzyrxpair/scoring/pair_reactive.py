"""Pair-level reactive-atom deviation for cross-product R/P pair selection.

For each forming bond identified by the AAM bond_changes:
- In the R complex, the two atoms should sit at a near-attack distance (~ NAC_TARGET, default 2.9 Å)
- In the P complex, the same atoms should be bonded (~ BOND_TARGET, default 1.52 Å)

Breaking bonds are symmetric (R bonded → P broken) and are scored the same way
with the targets reversed. The pair deviation is the sum over all bond changes
of |observed - target| in both R and P.

Two atom-resolution paths are supported:

- **mapped-SMILES path** (default): pulls bond_changes from the AAM map.json and
  resolves atom indices via :func:`enzyrxpair.docking.reactive_distance.compute_reactive_distance`.
  Single-chain ligand only (atom order = PDB file order on ``ligand_chain``).
- **atom-name path** (multi-chain): the caller provides ``atom_pairs`` of the form
  ``[((resname_a, name_a), (resname_b, name_b)), ...]``. Resolves distances by
  looking up each pair member by ``(resname, atom_name)`` across **all chains**.
  Use this when reactive atoms span the substrate and a cofactor on different
  chains (e.g. bezA: SAM-CE × GPP-C7).

Defaults pulled from :mod:`enzyrxpair.defaults` (CLAUDE.md feedback_threshold_grep_source).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..defaults import (
    DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
    DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
)
from ..docking.reactive_distance import compute_reactive_distance

AtomKey = tuple[str, str]
AtomPair = tuple[AtomKey, AtomKey]


def _atom_xyz_by_resname_name(
    pdb_path: Path,
) -> dict[AtomKey, tuple[float, float, float]]:
    """Return ``{(resname, atom_name): (x, y, z)}`` for every ATOM/HETATM record.

    On duplicates (e.g. two ARG residues both reporting "N") the **first**
    occurrence wins. Reactive atoms are normally unique by (resname, name) at
    the ligand level (e.g. SAM-CE, GPP-C7), so duplicate clashes are rare.
    """
    out: dict[AtomKey, tuple[float, float, float]] = {}
    for line in pdb_path.read_text().splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        key = (line[17:20].strip(), line[12:16].strip())
        if key in out:
            continue
        out[key] = (x, y, z)
    return out


def _euclid(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def parse_atom_pairs_arg(spec: str) -> list[AtomPair]:
    """Parse a CLI ``--bond-atoms`` spec into atom pairs.

    Format: pairs separated by ``,``, each pair = ``RES1/NAME1-RES2/NAME2``.

    Example::

        SAM/CE-GPP/C7,GPP/C4-GPP/C2

    Returns ``[(("SAM", "CE"), ("GPP", "C7")), (("GPP", "C4"), ("GPP", "C2"))]``.
    """
    pairs: list[AtomPair] = []
    if not spec:
        return pairs
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            a, b = chunk.split("-", 1)
            ra, na = a.split("/", 1)
            rb, nb = b.split("/", 1)
        except ValueError as exc:
            raise ValueError(
                f"--bond-atoms entry {chunk!r} must look like RES1/NAME1-RES2/NAME2"
            ) from exc
        pairs.append(((ra.strip(), na.strip()), (rb.strip(), nb.strip())))
    return pairs


def load_atom_pairs_from_map(map_json_path: Path) -> list[AtomPair] | None:
    """Read ``bond_changes_named`` from an AAM map.json, if present.

    Schema::

        {
          "bond_changes_named": [
            {"atoms": [{"resname": "SAM", "name": "CE"}, {"resname": "GPP", "name": "C7"}],
             "kind": "forming"},
            ...
          ]
        }

    Returns ``None`` if the key is absent — the caller should fall back to
    the mapped_smiles path.
    """
    data = json.loads(Path(map_json_path).read_text())
    block = data.get("bond_changes_named")
    if not block:
        return None
    pairs: list[AtomPair] = []
    for entry in block:
        atoms = entry.get("atoms") or []
        if len(atoms) != 2:
            continue
        a, b = atoms
        ra = (a.get("resname", "").strip(), a.get("name", "").strip())
        rb = (b.get("resname", "").strip(), b.get("name", "").strip())
        if "" in ra or "" in rb:
            continue
        pairs.append((ra, rb))
    return pairs or None


def compute_pair_reactive_deviation_by_atom_pairs(
    r_complex_pdb: Path,
    p_complex_pdb: Path,
    atom_pairs: list[AtomPair],
    *,
    nac_target_a: float = DEFAULT_PAIR_SEARCH_NAC_TARGET_A,
    bond_target_a: float = DEFAULT_PAIR_SEARCH_BOND_TARGET_A,
) -> dict[str, float | list[float]]:
    """Atom-name based deviation; multi-chain friendly.

    Each pair entry yields one distance per state. Forming/breaking direction
    is auto-detected (R larger → R target = NAC, else swap), so callers do not
    have to label each pair.
    """
    if not atom_pairs:
        return {
            "deviation": float("nan"),
            "r_per_pair": [],
            "p_per_pair": [],
            "r_targets": [],
            "p_targets": [],
            "n_pairs": 0,
        }
    r_xyz = _atom_xyz_by_resname_name(r_complex_pdb)
    p_xyz = _atom_xyz_by_resname_name(p_complex_pdb)
    r_pp: list[float] = []
    p_pp: list[float] = []
    r_targets: list[float] = []
    p_targets: list[float] = []
    deviation = 0.0
    for a, b in atom_pairs:
        if a not in r_xyz or b not in r_xyz or a not in p_xyz or b not in p_xyz:
            continue
        d_r = _euclid(r_xyz[a], r_xyz[b])
        d_p = _euclid(p_xyz[a], p_xyz[b])
        r_pp.append(d_r)
        p_pp.append(d_p)
        if d_r >= d_p:
            tr, tp = nac_target_a, bond_target_a
        else:
            tr, tp = bond_target_a, nac_target_a
        r_targets.append(tr)
        p_targets.append(tp)
        deviation += abs(d_r - tr) + abs(d_p - tp)
    if not r_pp:
        return {
            "deviation": float("nan"),
            "r_per_pair": [],
            "p_per_pair": [],
            "r_targets": [],
            "p_targets": [],
            "n_pairs": 0,
        }
    return {
        "deviation": deviation,
        "r_per_pair": r_pp,
        "p_per_pair": p_pp,
        "r_targets": r_targets,
        "p_targets": p_targets,
        "n_pairs": len(r_pp),
    }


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
    r = compute_reactive_distance(
        r_complex_pdb, map_json_path, side="R", ligand_chain=ligand_chain
    )
    p = compute_reactive_distance(
        p_complex_pdb, map_json_path, side="P", ligand_chain=ligand_chain
    )
    r_pp = r.get("per_pair") or []
    p_pp = p.get("per_pair") or []
    n = min(len(r_pp), len(p_pp))
    if n == 0:
        return {
            "deviation": float("nan"),
            "r_per_pair": list(r_pp),
            "p_per_pair": list(p_pp),
            "r_targets": [],
            "p_targets": [],
            "n_pairs": 0,
        }
    # All bond changes share NAC target on the "not-yet-bonded" side and
    # bond-length target on the "bonded" side. We assume forming bonds (R far,
    # P short); for a breaking bond the same arithmetic holds with the same
    # targets if we treat |d - target| symmetrically (R short ~1.5, P far ~2.9).
    # Use min(d_r, d_p) heuristic — if d_r > d_p the bond is forming, else breaking.
    deviation = 0.0
    r_targets: list[float] = []
    p_targets: list[float] = []
    for i in range(n):
        d_r = float(r_pp[i])
        d_p = float(p_pp[i])
        if math.isnan(d_r) or math.isnan(d_p):
            continue
        if d_r >= d_p:
            tr, tp = nac_target_a, bond_target_a
        else:
            tr, tp = bond_target_a, nac_target_a
        r_targets.append(tr)
        p_targets.append(tp)
        deviation += abs(d_r - tr) + abs(d_p - tp)
    return {
        "deviation": deviation,
        "r_per_pair": list(r_pp),
        "p_per_pair": list(p_pp),
        "r_targets": r_targets,
        "p_targets": p_targets,
        "n_pairs": len(r_targets),
    }
