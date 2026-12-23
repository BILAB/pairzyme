"""Docking with a temporary bond between the reacting atoms (``--reactive-dock tether``).

Substrate and cofactor are joined by a single bond between the two atoms that
react, and docked as one ligand, so that these atoms cannot be far apart. The
new stereocentres of the joined molecule are enumerated and each isomer is
docked. Then the bond is removed, the two molecules get back their own bonds,
charges and hydrogens, and they are relaxed in the fixed receptor until the
two atoms are at contact distance. Every state is docked on its own.

The receptor must not contain the cofactor, because it is docked.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.rdchem import Mol  # type: ignore[import-not-found]

log = logging.getLogger(__name__)

CONTACT_A = 3.0     # start distance of the reacting atoms after the temporary bond is removed


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeSpec:
    """Inputs of the docking of one state.

    ``sub_bridge_idx`` and ``cof_bridge_idx`` are the atoms to join, counted
    from 0 in the order of the SDF files, hydrogens included: the two atoms
    between which a bond forms (or, in the product, has broken).
    """

    substrate_sdf: Path
    cofactor_sdf: Path
    sub_bridge_idx: int          # 0-based, in substrate SDF atom order (heavy+H)
    cof_bridge_idx: int          # 0-based, in cofactor SDF atom order (heavy+H)
    out_dir: Path
    receptor_pdb: Path           # protein PDB; converted to PDBQT internally
    pocket_center: tuple[float, float, float]
    pocket_size: tuple[float, float, float] = (22.0, 22.0, 22.0)
    enumerate_stereo: bool = True
    max_stereoisomers: int = 8
    rank_by: str = "nac_distance"      # or "gnina_affinity"
    num_modes: int = 15
    exhaustiveness: int = 8
    cpu: int = 4
    seed: int = 42
    substrate_chain: str = "X"
    cofactor_chain: str = "Y"
    substrate_resname: str = "LGS"
    cofactor_resname: str = "LGC"


@dataclass
class BridgeStereoCandidate:
    """Result of one stereoisomer of the joined molecule."""

    stereo_index: int
    smiles: str                  # canonical SMILES with stereo annotations
    bridged_sdf: Path
    dock_pdbqt: Path             # top-pose gnina output
    sub_pdb: Path                # split substrate chain PDB
    cof_pdb: Path                # split cofactor chain PDB
    affinity: float              # gnina top-pose affinity (kcal/mol)
    nac_distance: float          # bridge-atom-pair distance after gnina (Å)
    n_sub_heavy: int
    n_cof_heavy: int


@dataclass
class BridgeDockResult:
    """Full ``run_bridge_dock`` return value."""

    spec: BridgeSpec
    candidates: list[BridgeStereoCandidate] = field(default_factory=list)
    best: BridgeStereoCandidate | None = None
    rank_by: str = "nac_distance"


# ---------------------------------------------------------------------------
# Bridge construction
# ---------------------------------------------------------------------------


def _read_sdf(path: Path) -> "Mol":
    from rdkit import Chem

    suppl = Chem.SDMolSupplier(str(path), removeHs=False)
    if not len(suppl) or suppl[0] is None:
        raise ValueError(f"_read_sdf: cannot read {path}")
    return suppl[0]


def build_bridged_mol(
    substrate_mol: "Mol",
    cofactor_mol: "Mol",
    sub_bridge_idx: int,
    cof_bridge_idx: int,
) -> tuple["Mol", int, int]:
    """Combine substrate + cofactor and stitch them with a single bond.

    Returns ``(bridged_mol, n_sub_atoms_total, n_cof_atoms_total)`` where
    the totals include Hs (= as in the input SDFs). The bridged Mol has
    cofactor atoms shifted to ``substrate_mol.GetNumAtoms() + i``.

    The bridge atom pair must currently have at least one removable
    valence — i.e. at least one bonded H to drop so the new sigma bond
    can take its place. We drop one H from each bridge atom (if any
    exist) if the valence would be exceeded otherwise. A double bond at a
    bridge atom becomes a single bond.
    """
    from rdkit import Chem
    from rdkit.Chem import BondType, rdMolDescriptors

    combined = Chem.CombineMols(substrate_mol, cofactor_mol)
    n_sub = substrate_mol.GetNumAtoms()
    rw = Chem.RWMol(combined)
    a_idx = sub_bridge_idx
    b_idx = n_sub + cof_bridge_idx
    # Validate bridge atoms are not H themselves.
    if rw.GetAtomWithIdx(a_idx).GetSymbol() == "H":
        raise ValueError(
            f"build_bridged_mol: substrate bridge atom #{a_idx} is H; "
            "pick the heavy-atom neighbor instead."
        )
    if rw.GetAtomWithIdx(b_idx).GetSymbol() == "H":
        raise ValueError(
            f"build_bridged_mol: cofactor bridge atom #{cof_bridge_idx} is H; "
            "pick the heavy-atom neighbor instead."
        )
    if rw.GetBondBetweenAtoms(a_idx, b_idx) is not None:
        raise ValueError(
            "build_bridged_mol: a bond already exists between bridge atoms"
        )

    # For each bridge atom that has a double bond, demote one of its double
    # bonds to single — the new sigma bond will consume that freed valence.
    # This handles the methyl-transfer case (sp2 alkene C gains a CH3 and
    # becomes sp3) without leaving an over-valent atom. We demote at most
    # ONE double bond per bridge atom and only if the atom currently has
    # one — single-bonded bridge atoms (e.g. a methyl group) are unaffected.
    def _demote_one_double(atom_idx: int) -> tuple[int, int] | None:
        atom = rw.GetAtomWithIdx(atom_idx)
        for bond in atom.GetBonds():
            if bond.GetBondType() == BondType.DOUBLE:
                bond.SetBondType(BondType.SINGLE)
                # Clear bond stereo flags that no longer apply.
                bond.SetStereo(Chem.BondStereo.STEREONONE)
                bond.SetBondDir(Chem.BondDir.NONE)
                other = (
                    bond.GetEndAtomIdx() if bond.GetBeginAtomIdx() == atom_idx
                    else bond.GetBeginAtomIdx()
                )
                return atom_idx, other
        return None

    sub_demoted = _demote_one_double(a_idx)
    cof_demoted = _demote_one_double(b_idx)

    rw.AddBond(a_idx, b_idx, BondType.SINGLE)

    # Sanitize. On failure (e.g. valence still off because the bridge atom
    # was an sp3 carbon with no removable H), strip one H from each bridge
    # atom and retry.
    def _strip_one_h(atom_idx: int) -> bool:
        atom = rw.GetAtomWithIdx(atom_idx)
        h_neighbors = [
            n.GetIdx() for n in atom.GetNeighbors() if n.GetSymbol() == "H"
        ]
        if not h_neighbors:
            return False
        rw.RemoveAtom(max(h_neighbors))
        return True

    # Pre-tag bridge atoms so we can re-locate after any H removal in the
    # retry path (RemoveAtom shifts indices of atoms with higher idx down by 1).
    rw.GetAtomWithIdx(a_idx).SetIntProp("_bridge_tag", 1)
    rw.GetAtomWithIdx(b_idx).SetIntProp("_bridge_tag", 2)
    for atom in rw.GetAtoms():
        atom.SetBoolProp("_of_substrate", atom.GetIdx() < n_sub)

    def _find_tagged(rwmol, tag: int) -> int | None:
        for a in rwmol.GetAtoms():
            if a.HasProp("_bridge_tag") and a.GetIntProp("_bridge_tag") == tag:
                return a.GetIdx()
        return None

    mol_obj = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_obj)
    except Chem.KekulizeException:
        # charged aromatic systems (e.g. a sulfonium next to an adenine) can fail here
        Chem.SanitizeMol(
            mol_obj,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception:
        # Strip one H from each bridge atom. After each strip the other
        # bridge atom's idx may shift, so we re-resolve via tag.
        a_now = _find_tagged(rw, 1)
        if a_now is not None:
            _strip_one_h(a_now)
        b_now = _find_tagged(rw, 2)
        if b_now is None:
            raise RuntimeError(
                "build_bridged_mol: lost cofactor bridge atom after H strip"
            )
        _strip_one_h(b_now)
        mol_obj = rw.GetMol()
        try:
            Chem.SanitizeMol(mol_obj)
        except Chem.KekulizeException:
            Chem.SanitizeMol(
                mol_obj,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )

    # Clear scratch tags so they don't leak into downstream serialization.
    for a in mol_obj.GetAtoms():
        if a.HasProp("_bridge_tag"):
            a.ClearProp("_bridge_tag")
    n_sub_total = sum(atom.GetBoolProp("_of_substrate") for atom in mol_obj.GetAtoms())
    for atom in mol_obj.GetAtoms():
        atom.ClearProp("_of_substrate")
    n_cof_total = mol_obj.GetNumAtoms() - n_sub_total
    log.info(
        "build_bridged_mol: bridge sub#%d + cof#%d (total %d atoms, "
        "%d heavy, formula=%s, sub_double_demoted=%s, cof_double_demoted=%s)",
        sub_bridge_idx, cof_bridge_idx,
        mol_obj.GetNumAtoms(),
        mol_obj.GetNumHeavyAtoms(),
        rdMolDescriptors.CalcMolFormula(mol_obj),
        sub_demoted, cof_demoted,
    )
    return mol_obj, n_sub_total, n_cof_total


# ---------------------------------------------------------------------------
# Stereoisomer enumeration
# ---------------------------------------------------------------------------


def enumerate_bridge_stereoisomers(
    bridged_mol: "Mol",
    *,
    max_isomers: int = 8,
    only_unassigned: bool = True,
) -> list["Mol"]:
    """Enumerate stereoisomers of the bridged Mol.

    Uses ``EnumerateStereoisomers(onlyUnassigned=True)`` so that already-
    defined chirality and double-bond geometry on the substrate / cofactor
    halves are preserved; only the *new* centers created by the bridge are
    enumerated. Returns at most ``max_isomers`` Mol objects.

    Falls back to ``[bridged_mol]`` when the bridge introduces zero new
    stereocenters (= no enumeration needed). Always returns a non-empty
    list.
    """
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers,
        StereoEnumerationOptions,
    )

    opts = StereoEnumerationOptions(
        onlyUnassigned=only_unassigned,
        maxIsomers=max_isomers,
        tryEmbedding=False,   # we embed downstream
        unique=True,
    )
    isomers = list(EnumerateStereoisomers(bridged_mol, options=opts))
    if not isomers:
        log.warning(
            "enumerate_bridge_stereoisomers: enumerator returned empty list; "
            "falling back to input Mol."
        )
        return [bridged_mol]
    if len(isomers) > max_isomers:
        isomers = isomers[:max_isomers]
    log.info(
        "enumerate_bridge_stereoisomers: %d stereoisomer(s) (max requested %d)",
        len(isomers), max_isomers,
    )
    return isomers


# ---------------------------------------------------------------------------
# 3D embedding for each stereoisomer
# ---------------------------------------------------------------------------


def embed_bridged_mol(
    mol: "Mol",
    *,
    seed: int = 42,
    mmff_steps: int = 500,
) -> "Mol":
    """Generate a 3D conformer for the bridged Mol.

    Adds explicit Hs only if absent (matching the rest of the codebase's
    "do not re-protonate already-protonated input" convention), embeds via
    ETKDG, then MMFF-optimizes. Returns the Mol with one conformer set.
    Raises if embedding or optimization fails.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # Strip remaining explicit Hs (some were removed during bridge construction
    # so the proton count is no longer self-consistent), then re-add ALL Hs
    # in one pass so the explicit-H representation matches RDKit's valence
    # model. meeko's write path requires zero implicit Hs.
    mol = Chem.RemoveHs(mol)
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.useSmallRingTorsions = True
    rc = AllChem.EmbedMolecule(mol, params)
    if rc != 0:
        # Fallback: random coords
        params.useRandomCoords = True
        rc = AllChem.EmbedMolecule(mol, params)
        if rc != 0:
            raise RuntimeError("embed_bridged_mol: EmbedMolecule failed (rc != 0)")

    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=int(mmff_steps))
    except Exception as exc:
        log.warning("embed_bridged_mol: MMFFOptimize raised %s, continuing", exc)
    return mol


# ---------------------------------------------------------------------------
# Post-dock pose splitter
# ---------------------------------------------------------------------------


def release_bridge(substrate: "Mol", cofactor: "Mol", bridged: "Mol", positions: dict[int, tuple]) -> "Mol":
    """The two molecules with their own bonds, charges and hydrogens at the docked positions.

    ``positions`` gives the heavy atoms of ``bridged`` by row; they are in the
    order substrate, cofactor.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    both = Chem.CombineMols(Chem.RemoveHs(substrate), Chem.RemoveHs(cofactor))
    rows = [a.GetIdx() for a in bridged.GetAtoms() if a.GetAtomicNum() != 1]
    if [a.GetAtomicNum() for a in both.GetAtoms()] != [bridged.GetAtomWithIdx(i).GetAtomicNum() for i in rows]:
        raise ValueError("the docked molecule does not have the atoms of substrate and cofactor")
    conf = Chem.Conformer(both.GetNumAtoms())
    for i, row in enumerate(rows):
        conf.SetAtomPosition(i, Point3D(*map(float, positions[row])))
    both.RemoveAllConformers()
    both.AddConformer(conf, assignId=True)
    Chem.SanitizeMol(both)
    both = Chem.AddHs(both, addCoords=True)
    Chem.GetSSSR(both)
    return both


def _relax_in_fixed_receptor(ligands: "Mol", reacting: tuple[int, int], receptor_pdb: Path, *, reach_aa: float = 12.0, max_iters: int = 500) -> None:
    """Relax the two released molecules (UFF) between the fixed atoms of the receptor.

    ``ligands`` holds both molecules without the temporary bond. They are first
    moved apart along it, so that no hydrogen starts inside the other molecule.
    The coordinates are changed in place.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    conf = ligands.GetConformer()
    centre = conf.GetPositions()
    apart = centre[reacting[0]] - centre[reacting[1]]
    distance = float(np.linalg.norm(apart))
    if distance < CONTACT_A:
        step = apart / distance * (CONTACT_A - distance) / 2
        for sign, rows in zip((1, -1), Chem.GetMolFrags(ligands)):
            centre[list(rows)] += sign * step
        conf.SetPositions(centre)
    residues: dict[str, list[str]] = {}
    for line in receptor_pdb.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            residues.setdefault(line[17:27], []).append(line)
    near = [line for lines in residues.values() for line in lines
            if min(float(np.linalg.norm(centre - np.array([float(x[i:i + 8]) for i in (30, 38, 46)]), axis=1).min())
                   for x in lines) <= reach_aa]
    both = Chem.Mol(ligands)
    if near:
        block = "\n".join([*near, "END"]) + "\n"
        both = Chem.CombineMols(both, Chem.MolFromPDBBlock(block, removeHs=False, sanitize=False))
    both.UpdatePropertyCache(strict=False)
    Chem.GetSSSR(both)
    Chem.SetHybridization(both)
    field = AllChem.UFFGetMoleculeForceField(both, ignoreInterfragInteractions=False)
    if field is None:
        log.warning("UFF has no parameters for this pocket; the molecules keep their docked positions")
        return
    for i in range(ligands.GetNumAtoms(), both.GetNumAtoms()):
        field.AddFixedPoint(i)
    field.Initialize()
    # the start, two molecules at the distance of a bond, is far from a minimum
    if all(field.Minimize(maxIts=max_iters) for _ in range(10)):
        log.warning("the relaxation after the release of the temporary bond did not converge")
    moved = both.GetConformer()
    for i in range(ligands.GetNumAtoms()):
        conf.SetAtomPosition(i, moved.GetAtomPosition(i))


def write_molecule(both: "Mol", which: int, native: "Mol", out_pdb: Path, *, resname: str, chain: str) -> Path:
    """Write substrate (0) or cofactor (1) as a PDB with CONECT records, after a check of its stereochemistry."""
    from rdkit import Chem

    from .coupled import _rdkit_mol_to_pdb

    fragment = Chem.GetMolFrags(both, asMols=True)[which]
    check = Chem.RemoveHs(fragment)
    Chem.AssignStereochemistryFrom3D(check)
    if not check.HasSubstructMatch(Chem.RemoveHs(native), useChirality=True):
        raise ValueError(f"{resname}: the stereochemistry changed during docking")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    _rdkit_mol_to_pdb(fragment, out_pdb, resname=resname, chainid=chain, resseq=1)
    return out_pdb


# ---------------------------------------------------------------------------
# Heavy-idx remap helper
# ---------------------------------------------------------------------------


def _to_heavy_idx(mol: "Mol", atom_idx: int) -> int:
    """Return the heavy-atom index (0-based, H-skipping) corresponding to ``atom_idx``."""
    if mol.GetAtomWithIdx(atom_idx).GetSymbol() == "H":
        raise ValueError(
            f"_to_heavy_idx: atom #{atom_idx} is H, cannot be a bridge atom"
        )
    heavy_pos = 0
    for i in range(atom_idx):
        if mol.GetAtomWithIdx(i).GetSymbol() != "H":
            heavy_pos += 1
    return heavy_pos


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------


def run_bridge_dock(spec: BridgeSpec, *, run_gnina_fn=None) -> BridgeDockResult:
    """Dock one state with the temporary bond; the best isomer first."""
    from rdkit import Chem

    from .coupled import _pdbqt_coordinates_by_source, set_aside_previous_results
    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .meeko_prep import write_mol_pdbqt
    from .receptor_prep import receptor_pdb_to_pdbqt

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    spec.out_dir.mkdir(parents=True, exist_ok=True)
    set_aside_previous_results(spec.out_dir, ("isomer*", "tether_summary.json"))
    receptor_pdbqt = spec.out_dir / "receptor.pdbqt"
    receptor_pdb_to_pdbqt(spec.receptor_pdb, receptor_pdbqt, strip=False)
    substrate, cofactor = _read_sdf(spec.substrate_sdf), _read_sdf(spec.cofactor_sdf)
    bridged, _, _ = build_bridged_mol(substrate, cofactor, spec.sub_bridge_idx, spec.cof_bridge_idx)
    n_sub = substrate.GetNumHeavyAtoms()
    reacting = (_to_heavy_idx(substrate, spec.sub_bridge_idx),
                n_sub + _to_heavy_idx(cofactor, spec.cof_bridge_idx))
    isomers = (enumerate_bridge_stereoisomers(bridged, max_isomers=spec.max_stereoisomers)
               if spec.enumerate_stereo else [bridged])

    candidates: list[BridgeStereoCandidate] = []
    failed: list[str] = []
    for k, isomer in enumerate(isomers):
        work = spec.out_dir / f"isomer{k + 1}"
        work.mkdir()
        try:
            embedded = embed_bridged_mol(isomer, seed=spec.seed + k)
            with Chem.SDWriter(str(work / "joined.sdf")) as writer:
                writer.write(embedded)
            ligand = work / "joined.pdbqt"
            write_mol_pdbqt(embedded, ligand)
            docked = work / "dock.pdbqt"
            run_gnina_fn(receptor_pdbqt, ligand, docked, center=spec.pocket_center, size=spec.pocket_size,
                         num_modes=spec.num_modes, exhaustiveness=spec.exhaustiveness, cpu=spec.cpu,
                         seed=spec.seed + k)
            poses = parse_gnina_pdbqt(docked)
            if not poses:
                raise RuntimeError("gnina returned no pose")
            positions = _pdbqt_coordinates_by_source(embedded, ligand.read_text(), poses[0].pdbqt_block)
            both = release_bridge(substrate, cofactor, embedded, positions)
            _relax_in_fixed_receptor(both, reacting, spec.receptor_pdb)
            sub_pdb = write_molecule(both, 0, substrate, work / "substrate.pdb",
                                     resname=spec.substrate_resname, chain=spec.substrate_chain)
            cof_pdb = write_molecule(both, 1, cofactor, work / "cofactor.pdb",
                                     resname=spec.cofactor_resname, chain=spec.cofactor_chain)
        except (ValueError, RuntimeError) as exc:
            log.warning("tether, isomer %d: %s", k + 1, exc)
            failed.append(f"isomer {k + 1}: {exc}")
            continue
        a, b = (both.GetConformer().GetAtomPosition(i) for i in reacting)
        candidates.append(BridgeStereoCandidate(
            stereo_index=k,
            smiles=Chem.MolToSmiles(Chem.RemoveHs(isomer)),
            bridged_sdf=work / "joined.sdf",
            dock_pdbqt=docked,
            sub_pdb=sub_pdb,
            cof_pdb=cof_pdb,
            affinity=float(poses[0].affinity),
            nac_distance=a.Distance(b),
            n_sub_heavy=n_sub,
            n_cof_heavy=cofactor.GetNumHeavyAtoms(),
        ))
    if not candidates:
        raise RuntimeError("tether: no isomer could be docked (" + "; ".join(failed) + ")")

    if spec.rank_by == "gnina_affinity":
        ranker = lambda c: (c.affinity, c.nac_distance)
    elif spec.rank_by == "nac_distance":
        ranker = lambda c: (c.nac_distance, c.affinity)
    else:
        raise ValueError(f"bridge_dock: rank_by is nac_distance or gnina_affinity, not {spec.rank_by!r}")
    candidates_sorted = sorted(candidates, key=ranker)
    best = candidates_sorted[0]
    summary = {
        "rank_by": spec.rank_by,
        "n_candidates": len(candidates_sorted),
        "candidates": [
            {
                "stereo_index": c.stereo_index,
                "smiles": c.smiles,
                "affinity": c.affinity,
                "nac_distance": c.nac_distance,
                "substrate_pdb": str(c.sub_pdb.relative_to(spec.out_dir)),
                "cofactor_pdb": str(c.cof_pdb.relative_to(spec.out_dir)),
            }
            for c in candidates_sorted
        ],
        "best_stereo_index": best.stereo_index,
        "failed": failed,
    }
    (spec.out_dir / "tether_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    return BridgeDockResult(
        spec=spec,
        candidates=candidates_sorted,
        best=best,
        rank_by=spec.rank_by,
    )


# ---------------------------------------------------------------------------
# yaml resolver
# ---------------------------------------------------------------------------


def _build_bridge_spec_for_state(
    sub: dict,
    state: str,
    *,
    out_dir: Path,
    receptor_pdb_by_state: dict[str, Path],
    state_sdf: dict[str, Path],
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float],
    default_num_modes: int,
    default_exhaustiveness: int,
    default_cpu: int,
    default_seed: int,
) -> BridgeSpec:
    """Resolve one state's sub-block (``sub``) into a ``BridgeSpec``."""
    known = {"state", "enabled", "cofactor_sdf", "sub_bridge_idx", "cof_bridge_idx", "enumerate_stereo",
             "max_stereoisomers", "rank_by", "num_modes", "exhaustiveness", "cpu", "seed",
             "substrate_chain", "cofactor_chain", "substrate_resname", "cofactor_resname"}
    if set(sub) - known:
        raise ValueError(f"unknown coupled.bridge_dock keys: {sorted(set(sub) - known)}")
    if state not in state_sdf:
        raise ValueError(
            f"bridge_dock[{state}]: state not in state_sdf ({list(state_sdf)})"
        )
    if state not in receptor_pdb_by_state:
        raise ValueError(
            f"bridge_dock[{state}]: state not in receptor_pdb_by_state "
            f"({list(receptor_pdb_by_state)})"
        )
    cofactor_sdf = sub.get("cofactor_sdf")
    if not cofactor_sdf:
        raise ValueError(f"bridge_dock[{state}]: needs `cofactor_sdf:`")
    if "sub_bridge_idx" not in sub or "cof_bridge_idx" not in sub:
        raise ValueError(
            f"bridge_dock[{state}]: needs both `sub_bridge_idx:` and "
            "`cof_bridge_idx:` (0-based atom indices in their respective SDFs)"
        )
    return BridgeSpec(
        substrate_sdf=Path(state_sdf[state]),
        cofactor_sdf=Path(cofactor_sdf),
        sub_bridge_idx=int(sub["sub_bridge_idx"]),
        cof_bridge_idx=int(sub["cof_bridge_idx"]),
        out_dir=Path(out_dir) / f"tether_{state}",
        receptor_pdb=Path(receptor_pdb_by_state[state]),
        pocket_center=pocket_center,
        pocket_size=pocket_size,
        enumerate_stereo=bool(sub.get("enumerate_stereo", True)),
        max_stereoisomers=int(sub.get("max_stereoisomers", 8)),
        rank_by=str(sub.get("rank_by", "nac_distance")),
        num_modes=int(sub.get("num_modes", default_num_modes)),
        exhaustiveness=int(sub.get("exhaustiveness", default_exhaustiveness)),
        cpu=int(sub.get("cpu", default_cpu)),
        seed=int(sub.get("seed", default_seed)),
        substrate_chain=str(sub.get("substrate_chain", "X")),
        cofactor_chain=str(sub.get("cofactor_chain", "Y")),
        substrate_resname=str(sub.get("substrate_resname", "LGS")),
        cofactor_resname=str(sub.get("cofactor_resname", "LGC")),
    )


def resolve_bridge_dock_yaml(
    block: dict,
    *,
    out_dir: Path,
    receptor_pdb_by_state: dict[str, Path],
    state_sdf: dict[str, Path],
    pocket_center: tuple[float, float, float],
    pocket_size: tuple[float, float, float],
    seed_state: str,
    default_num_modes: int,
    default_exhaustiveness: int,
    default_cpu: int,
    default_seed: int,
) -> dict[str, BridgeSpec]:
    """Convert a ``coupled.bridge_dock`` yaml block to ``{state: BridgeSpec, ...}``.

    Two yaml schemas are supported:

    1. **Multi-state** (preferred, R/P pair): sub-blocks under each state name.

       .. code-block:: yaml

           bridge_dock:
             R:
               cofactor_sdf: SAM.sdf
               sub_bridge_idx: 8
               cof_bridge_idx: 14
             P:
               cofactor_sdf: SAH.sdf
               sub_bridge_idx: 8
               cof_bridge_idx: 13

    2. **Single-state** (legacy): flat block with ``state:`` (defaults to
       ``seed_state``).

       .. code-block:: yaml

           bridge_dock:
             state: R
             cofactor_sdf: SAM.sdf
             sub_bridge_idx: 8
             cof_bridge_idx: 14

    Per-state keys (required): ``cofactor_sdf``, ``sub_bridge_idx``,
    ``cof_bridge_idx``. Optional: ``enumerate_stereo``, ``max_stereoisomers``,
    ``rank_by``, ``num_modes`` / ``exhaustiveness`` / ``cpu`` / ``seed``,
    ``substrate_chain`` / ``cofactor_chain`` / ``substrate_resname`` /
    ``cofactor_resname``. Returns ``{state_name: BridgeSpec}``.
    """
    kw = dict(
        out_dir=out_dir,
        receptor_pdb_by_state=receptor_pdb_by_state,
        state_sdf=state_sdf,
        pocket_center=pocket_center,
        pocket_size=pocket_size,
        default_num_modes=default_num_modes,
        default_exhaustiveness=default_exhaustiveness,
        default_cpu=default_cpu,
        default_seed=default_seed,
    )
    state_keys = [k for k in block.keys() if k in state_sdf]
    if state_keys:
        # multi-state schema
        out: dict[str, BridgeSpec] = {}
        for st in state_keys:
            sub = block[st]
            if not isinstance(sub, dict):
                raise ValueError(
                    f"bridge_dock[{st}]: sub-block must be a mapping, got {type(sub).__name__}"
                )
            out[st] = _build_bridge_spec_for_state(sub, st, **kw)
        return out
    # legacy single-state schema
    state = str(block.get("state") or seed_state)
    return {state: _build_bridge_spec_for_state(block, state, **kw)}
