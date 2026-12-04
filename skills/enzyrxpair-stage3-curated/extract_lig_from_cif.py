"""§2. AF3 CIF からの cofactor 復元.

`enzyrxpair build` の collect step は coupled.yaml の state_composition
から substrate 1 つを UNL として置き、第 2 entity を static として保持。
**3 つ目以上の non-protein entity は drop される** (cqsB4 で DMA 消失、
cqsB1 で HBS 消失の真因)。

AF3 raw CIF (`predict_af3/runs/<case>_<state>_seed<n>/<lc>/seed-<n>_sample-0/model.cif`)
には全 entity が LIG_B / LIG_C / MG 等として placed されている。target heavy
count で同定して PDB HETATM 行を抽出し、docked complex に inject する。

Usage:
    python extract_lig_from_cif.py \\
        --cif <AF3-CIF> \\
        --target-heavy 14 \\
        --target-resname DMA \\
        --chain D \\
        --inject-into <docked-R-complex.pdb> \\
        --out <out.pdb>
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path


def extract_lig_atoms(cif_path: Path, target_heavy: int) -> list[tuple[str, list[str]]] | None:
    """Find LIG_* component with target heavy-atom count.
    Returns list of (elem, parsed_tokens) for matching ligand atoms."""
    text = cif_path.read_text()
    comps: dict[str, list[tuple[str, list[str]]]] = {}
    for ln in text.splitlines():
        if not (ln.startswith("ATOM") or ln.startswith("HETATM")):
            continue
        tok = ln.split()
        if len(tok) < 13:
            continue
        comp, elem = tok[5], tok[2]
        if comp.startswith("LIG"):
            comps.setdefault(comp, []).append((elem, tok))
    # Prefer matching by exact heavy count
    candidates = []
    for c, atoms in comps.items():
        heavy = [a for a in atoms if a[0] != "H"]
        if len(heavy) == target_heavy:
            candidates.append((c, heavy))
    if not candidates:
        sizes = {c: len([a for a in atoms if a[0] != "H"])
                 for c, atoms in comps.items()}
        print(f"  NOTE: no LIG_* matches heavy={target_heavy}; "
              f"available: {sizes}", file=sys.stderr)
        return None
    if len(candidates) > 1:
        print(f"  NOTE: multiple LIG_* match heavy={target_heavy}; "
              f"picking first ({candidates[0][0]})", file=sys.stderr)
    return candidates[0][1]


def atoms_to_pdb_lines(
    atoms: list[tuple[str, list[str]]],
    resname: str, chain: str = "D",
    resid: int = 999,
    start_serial: int = 1,
) -> list[str]:
    """Convert CIF atom tokens to PDB HETATM lines with per-element names."""
    if not 1 <= start_serial <= 99999 or start_serial + len(atoms) - 1 > 99999:
        raise ValueError("PDB atom serial range exceeds 1..99999")
    elem_count: dict[str, int] = {}
    lines = []
    for i, (elem, tok) in enumerate(atoms):
        elem_count[elem] = elem_count.get(elem, 0) + 1
        name = f"{elem}{elem_count[elem]}"
        try:
            x, y, z = float(tok[10]), float(tok[11]), float(tok[12])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"invalid CIF coordinates for atom {i + 1}") from exc
        ser = start_serial + i
        lines.append(
            f"HETATM{ser:>5}  {name:<3} {resname[:3]:<3} {chain[:1]}{resid:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2}"
        )
    return lines


def inject_into_pdb(orig_pdb: Path, new_lines: list[str], out_pdb: Path) -> int:
    """Append HETATM lines before END (or at EOF), renumbering serials
    to avoid collisions with the existing complex."""
    orig = orig_pdb.read_text().splitlines()
    max_ser = 0
    for ln in orig:
        if ln.startswith(("ATOM", "HETATM")):
            try:
                max_ser = max(max_ser, int(ln[6:11]))
            except (ValueError, IndexError):
                pass
    renumbered = []
    if max_ser + len(new_lines) > 99999:
        raise ValueError("destination PDB atom serial range exceeds 99999")
    for i, ln in enumerate(new_lines):
        ser = max_ser + 1 + i
        renumbered.append(ln[:6] + f"{ser:>5}" + ln[11:])
    end_idx = next(
        (i for i, ln in enumerate(orig) if ln.strip() == "END"),
        len(orig),
    )
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text(
        "\n".join(orig[:end_idx] + renumbered + orig[end_idx:]) + "\n"
    )
    return len(renumbered)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cif", required=True, type=Path)
    p.add_argument("--target-heavy", required=True, type=int)
    p.add_argument("--target-resname", required=True)
    p.add_argument("--chain", default="D")
    p.add_argument("--resid", default=999, type=int)
    p.add_argument("--inject-into", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()

    atoms = extract_lig_atoms(args.cif, args.target_heavy)
    if atoms is None:
        return 1
    print(f"  matched {len(atoms)} heavy atoms in CIF")
    new_lines = atoms_to_pdb_lines(
        atoms, args.target_resname, args.chain, args.resid,
    )
    if args.inject_into:
        n = inject_into_pdb(args.inject_into, new_lines, args.out)
        print(f"  injected {n} HETATM into {args.out}")
    else:
        args.out.write_text("\n".join(new_lines) + "\nEND\n")
        print(f"  wrote {args.out} (standalone)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
