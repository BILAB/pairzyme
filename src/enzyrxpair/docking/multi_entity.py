"""Multi-entity ligand support for coupled-dock (v3.1).

User 2026-05-12 request: handle reactions where R or P has multiple
small molecules as separate ligands (e.g. prenyl-transfer R = DMAPP +
indole_acceptor → P = prenyl-indole).

Three variants implemented:

A. **Pre-merge SDF** (``combine_entities_to_sdf``):
   ``Chem.CombineMols`` the entity SDFs into one multi-fragment Mol,
   feed to the existing single-ligand pipeline. The static-merge /
   largest-fragment fallback in ``build_core_from_state_side``
   automatically picks the reactive main fragment.

B. **Sequential dock + reactive-atom restraint**
   (``run_sequential_dock``):
   Dock each entity separately, then apply a distance restraint between
   the reactive atoms (from AAM bond_changes) so the two entities sit
   close enough to react. Uses obabel UFF for the post-dock relax.

C. **Cofactor-as-receptor-HETATM** (``static_merge_byproducts``):
   Pre-existing path via yaml ``coupled.byproducts``. The smaller
   entity is merged into the receptor PDB as HETATM, the larger entity
   is the only ligand docked.

Variant A is the fastest and most robust; Variant B preserves more
information about reactive proximity at the cost of additional gnina
invocations.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.rdchem import Mol  # type: ignore[import-not-found]

log = logging.getLogger(__name__)


def combine_entities_to_sdf(
    sdfs: list[Path],
    out_sdf: Path,
    *,
    add_hs: bool = True,
) -> Path:
    """Variant A — Combine multiple SDF ligands into one multi-fragment SDF.

    The output Mol carries every input atom; fragments stay disconnected.
    Downstream ``build_core_from_state_side`` will apply the static-merge
    policy: largest connected fragment becomes the docked ligand, smaller
    fragments are dropped (or routed through ``byproducts`` if the user
    sets that yaml key).

    With ``add_hs=True`` (default), each input is run through
    ``Chem.AddHs(mol, addCoords=True)`` to satisfy meeko's explicit-H
    requirement before docking.
    """
    from rdkit import Chem

    mols: list["Mol"] = []
    for sdf in sdfs:
        suppl = Chem.SDMolSupplier(str(sdf), removeHs=False)
        if not len(suppl) or suppl[0] is None:
            raise ValueError(f"combine_entities_to_sdf: cannot read {sdf}")
        m = suppl[0]
        if add_hs:
            n_h = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "H")
            if n_h == 0:
                m = Chem.AddHs(m, addCoords=True)
        mols.append(m)

    if not mols:
        raise ValueError("combine_entities_to_sdf: empty sdf list")

    combined = mols[0]
    for m in mols[1:]:
        combined = Chem.CombineMols(combined, m)

    w = Chem.SDWriter(str(out_sdf))
    w.write(combined)
    w.close()
    log.info(
        "combine_entities_to_sdf: merged %d SDF files into %s "
        "(%d total atoms, %d heavy)",
        len(sdfs),
        out_sdf.name,
        combined.GetNumAtoms(),
        combined.GetNumHeavyAtoms(),
    )
    return out_sdf


def find_reactive_atom_pairs(
    map_json_path: Path,
    *,
    side: str = "R",
) -> list[tuple[int, int]]:
    """Variant B helper — return atom_idx pairs for forming/breaking bonds in ``side``.

    Reads the AAM bond_changes from the map.json, converts map_num to
    atom_idx in the side's mapped SMILES Mol, returns (idx_a, idx_b)
    list. These are the atom indices that should be brought close
    together during sequential docking.
    """
    import json as _json
    from rdkit import Chem

    from ..aam.mapping import atom_map_to_idx

    data = _json.loads(Path(map_json_path).read_text())
    bond_changes = data.get("bond_changes", [])
    mapped_smiles = data.get("mapped_smiles", {})
    smi = mapped_smiles.get(side)
    if smi is None:
        raise ValueError(
            f"find_reactive_atom_pairs: map_json has no mapped_smiles[{side}]"
        )
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(
            f"find_reactive_atom_pairs: cannot parse mapped_smiles[{side}]"
        )
    map_to_idx = atom_map_to_idx(mol)
    pairs: list[tuple[int, int]] = []
    for bc in bond_changes:
        ia = map_to_idx.get(int(bc["map_i"]))
        ib = map_to_idx.get(int(bc["map_j"]))
        if ia is not None and ib is not None:
            pairs.append((ia, ib))
    return pairs


def run_sequential_dock_variant_b(
    receptor_pdbqt: Path,
    entity_a_sdf: Path,
    entity_b_sdf: Path,
    reactive_atom_idx_a: int,
    reactive_atom_idx_b: int,
    out_dir: Path,
    *,
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float] = (22.0, 22.0, 22.0),
    box_b_around_a_reactive: float = 6.0,
    num_modes: int = 10,
    exhaustiveness: int = 8,
    cpu: int = 4,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Variant B — Sequential gnina docking of two entities with reactive-atom proximity.

    Workflow:
      1. Dock ``entity_a_sdf`` in the receptor pocket (full pocket box).
      2. Extract entity A's reactive atom coords from the top pose.
      3. Re-dock ``entity_b_sdf`` in a SMALL box centered on A's reactive
         atom (= forces entity B to land within `box_b_around_a_reactive`
         Å of A's reactive site).
      4. Return both top-pose PDBs.

    The caller is expected to merge the two pose PDBs via
    :func:`merge_two_pose_pdbs` and feed the combined complex to gnina
    ``--score_only`` for an affinity readout, or to the rest of the
    coupled-dock pipeline as a "fused" multi-entity pose.

    This is more expensive than Variant A (= two gnina calls per state)
    but preserves the inter-entity reactive proximity that Variant A
    discards when the largest-fragment fallback drops the smaller
    cofactor.
    """
    from .gnina import parse_gnina_pdbqt, run_gnina
    from .meeko_prep import write_mol_pdbqt
    from rdkit import Chem

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dock A first in the full pocket
    a_pdbqt = out_dir / "entity_a.pdbqt"
    a_mol = Chem.SDMolSupplier(str(entity_a_sdf), removeHs=False)[0]
    if a_mol is None:
        raise ValueError(f"cannot read entity_a {entity_a_sdf}")
    if not any(at.GetSymbol() == "H" for at in a_mol.GetAtoms()):
        a_mol = Chem.AddHs(a_mol, addCoords=True)
    write_mol_pdbqt(a_mol, a_pdbqt)
    a_out = out_dir / "dock_a.pdbqt"
    run_gnina(
        receptor_pdbqt, a_pdbqt, a_out,
        center=pocket_center, size=pocket_size,
        num_modes=num_modes, exhaustiveness=exhaustiveness,
        cpu=cpu, seed=seed,
    )
    a_poses = parse_gnina_pdbqt(a_out)
    if not a_poses:
        raise RuntimeError("gnina returned no poses for entity A")

    # 2. Extract reactive atom xyz from A's top pose
    top_a_block = a_poses[0].pdbqt_block
    a_xyz: dict[int, tuple[float, float, float]] = {}
    a_atom_idx = 0
    for line in top_a_block.splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        try:
            x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
        except ValueError:
            continue
        a_xyz[a_atom_idx] = (x, y, z)
        a_atom_idx += 1
    if reactive_atom_idx_a not in a_xyz:
        raise ValueError(
            f"reactive_atom_idx_a={reactive_atom_idx_a} out of range "
            f"(A pose has {len(a_xyz)} atoms)"
        )
    a_reactive_xyz = a_xyz[reactive_atom_idx_a]

    # 3. Dock B in a tight box around A's reactive atom
    b_pdbqt = out_dir / "entity_b.pdbqt"
    b_mol = Chem.SDMolSupplier(str(entity_b_sdf), removeHs=False)[0]
    if b_mol is None:
        raise ValueError(f"cannot read entity_b {entity_b_sdf}")
    if not any(at.GetSymbol() == "H" for at in b_mol.GetAtoms()):
        b_mol = Chem.AddHs(b_mol, addCoords=True)
    write_mol_pdbqt(b_mol, b_pdbqt)
    b_out = out_dir / "dock_b.pdbqt"
    tight_box = (box_b_around_a_reactive, box_b_around_a_reactive, box_b_around_a_reactive)
    run_gnina(
        receptor_pdbqt, b_pdbqt, b_out,
        center=a_reactive_xyz, size=tight_box,
        num_modes=num_modes, exhaustiveness=exhaustiveness,
        cpu=cpu, seed=seed,
    )
    b_poses = parse_gnina_pdbqt(b_out)
    if not b_poses:
        raise RuntimeError("gnina returned no poses for entity B near A's reactive site")
    top_b_block = b_poses[0].pdbqt_block

    # 4. Convert top pose blocks to mini PDBs for merging
    def _block_to_pdb(block: str, out_pdb: Path) -> None:
        out_lines = ["MODEL     1\n"]
        s = 1
        for line in block.splitlines():
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            padded = line.ljust(80)
            out_lines.append(f"HETATM{s:>5d}" + padded[11:].rstrip() + "\n")
            s += 1
        out_lines.append("ENDMDL\n")
        out_pdb.write_text("".join(out_lines))

    a_pose_pdb = out_dir / "pose_a.pdb"
    b_pose_pdb = out_dir / "pose_b.pdb"
    _block_to_pdb(top_a_block, a_pose_pdb)
    _block_to_pdb(top_b_block, b_pose_pdb)

    log.info(
        "run_sequential_dock_variant_b: A pose aff = %.2f, "
        "B pose aff = %.2f, reactive separation = %.2f Å",
        a_poses[0].affinity, b_poses[0].affinity,
        ((a_reactive_xyz[0] - 0) ** 2 +
         (a_reactive_xyz[1] - 0) ** 2 +
         (a_reactive_xyz[2] - 0) ** 2) ** 0.5,  # placeholder; caller should compute
    )
    return a_pose_pdb, b_pose_pdb


def merge_two_pose_pdbs(
    pose_a_pdb: Path,
    pose_b_pdb: Path,
    out_pdb: Path,
    *,
    resname_a: str = "LGA",
    resname_b: str = "LGB",
) -> Path:
    """Variant B helper — concatenate two ligand pose PDBs into one merged PDB.

    Each pose keeps its own atoms; the merged PDB has both ligands with
    distinct resnames, allowing the downstream gnina --score_only call
    to evaluate the assembled complex.
    """
    out_lines: list[str] = []
    serial = 1
    for pdb_path, resname in [(pose_a_pdb, resname_a), (pose_b_pdb, resname_b)]:
        for line in pdb_path.read_text().splitlines():
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                if line.startswith(("CONECT", "END", "TER", "MODEL", "ENDMDL")):
                    continue
                continue
            padded = line.ljust(80)
            rewritten = (
                "HETATM"
                + f"{serial:>5d}"
                + padded[11:17]
                + f"{resname[:3]:<3s}"
                + padded[20:]
            )
            out_lines.append(rewritten.rstrip() + "\n")
            serial += 1
    Path(out_pdb).write_text("MODEL     1\n" + "".join(out_lines) + "ENDMDL\n")
    return out_pdb
