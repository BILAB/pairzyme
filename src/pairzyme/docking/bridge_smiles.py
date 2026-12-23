"""Variant L6c — bridge-atom dummy-SMILES dock + stereo enumeration (2026-05-12).

Single-fragment docking of (substrate + cofactor) connected by a *dummy
single bond* placed between the reactive atom on each side. The bridge
keeps the two halves at covalent distance (~1.5 Å) throughout gnina's
rotamer search, so the resulting pose ships with a near-attack
conformation by construction. After docking, the dummy bond is split
back out and the two halves are re-emitted with distinct chain IDs.

Stereo enumeration is applied because joining the two halves can
introduce new chiral centers (and undefined double-bond geometry) at the
bridge atom; the user request (2026-05-12) is to enumerate every viable
combination and dock each, then pick best by NAC distance or affinity.

Pipeline:
  1. Read substrate and cofactor SDFs (RDKit Mols, explicit Hs preserved).
  2. ``Chem.CombineMols`` then ``Chem.RWMol.AddBond`` between the two
     reactive atoms (single bond).
  3. ``Chem.SanitizeMol`` (skips properties to keep heavy-only valence).
  4. ``EnumerateStereoisomers(onlyUnassigned=True, maxIsomers=N)``.
  5. For each stereoisomer: AddHs (no-op when already explicit),
     EmbedMolecule + MMFFOptimize.
  6. Write to PDBQT via meeko (single fragment, large but valid).
  7. ``run_gnina`` — single-ligand dock in pocket box.
  8. Post-process best pose: split atoms into substrate-chain / cofactor-
     chain PDBs by atom index ranges; compute reactive-atom (bridge atom
     pair) NAC distance.
  9. Rank stereoisomers by configurable key (``nac_distance`` or
     ``gnina_affinity``) and return the best.

This module is intentionally self-contained — it does NOT plug into
``run_coupled``'s ConstrainedEmbed loop, because the bridge bond would
fight the AAM-based template / MCS code. Instead it is wired in
parallel: cli (``_run_build_coupled``) checks
``coupled.bridge_dock.enabled`` and, when true, runs this module as a
standalone path before falling through to the usual flow (or in lieu of
it). The output PDBs land alongside the rest of the coupled-dock
artifacts under the same ``out_dir``.

References (lit-review 2026-05-12):
- Bianco et al. JCIM 2023 (reactive docking).
- Schaller et al. WIREs 2020 (covalent docking review): dummy-bond bridging
  is an established trick for keeping reactive distance during search.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.rdchem import Mol  # type: ignore[import-not-found]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BridgeSpec:
    """Inputs for one bridge-dock run.

    ``substrate_sdf`` / ``cofactor_sdf`` are the two ligand SDF paths;
    ``sub_bridge_idx`` and ``cof_bridge_idx`` are the 0-based atom indices
    (in the respective SDF's atom order, *including* explicit Hs) that
    should be linked by the dummy bond. The bridge atom indices are
    typically the migrating-atom pair surfaced by the AAM auto-mapper
    (``cross_fragment_migration``) — i.e. SAM_CE ↔ GPP_C30 for bezA.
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
    """One stereoisomer's bench result."""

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
    exist) to keep RDKit sanitization happy with the standard valences.
    For SAM_CE (CH3 → bonded to S + 3H) we drop one H to leave CH2 + S
    + new bond = 4 bonds. For GPP_C30 (sp2 =CH → 2 bonds + 1H + 1
    sp2 partner) the new C-C bond turns it into sp3 with the H still
    present; we may or may not need to drop an H depending on valence
    model. We attempt the bond first, sanitize, and fall back to
    H-deletion only if sanitize fails.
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
    # one — single-bonded bridge atoms (e.g. SAM CE methyl) are unaffected.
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

    def _find_tagged(rwmol, tag: int) -> int | None:
        for a in rwmol.GetAtoms():
            if a.HasProp("_bridge_tag") and a.GetIntProp("_bridge_tag") == tag:
                return a.GetIdx()
        return None

    mol_obj = rw.GetMol()
    try:
        Chem.SanitizeMol(mol_obj)
    except Chem.KekulizeException:
        # Charged aromatic systems (e.g. SAM sulfonium + aromatic adenine after
        # CombineMols) sometimes fail kekulize; fall back to partial sanitize
        # that skips kekulization. Bond orders stay as RDKit's perception.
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
    # Tether construction may demote a native bond or remove H. Keep the
    # original graphs so splitting restores chemistry rather than guessing it.
    mol_obj.SetProp("pairzyme_native_substrate", substrate_mol.ToBinary().hex())
    mol_obj.SetProp("pairzyme_native_cofactor", cofactor_mol.ToBinary().hex())

    n_sub_total = sum(
        1 for atom in mol_obj.GetAtoms() if atom.GetIdx() < n_sub
    )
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


def _pdbqt_to_pdb_via_obabel(pdbqt_in: Path, pdb_out: Path) -> Path:
    """Convert a gnina-output PDBQT to a PDB with CONECT records.

    obabel writes CONECT for every covalent bond when going from PDBQT,
    so the resulting PDB can be read by RDKit's MolFromPDBFile with the
    correct connectivity (which is what we need to identify and break
    the bridge bond downstream).
    """
    import subprocess

    from .gnina import obabel

    pdb_out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [obabel(), "-ipdbqt", str(pdbqt_in), "-opdb", "-O", str(pdb_out)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"obabel pdbqt->pdb failed: {proc.stderr[-300:]}"
        )
    if not pdb_out.exists():
        raise RuntimeError(f"obabel produced no output at {pdb_out}")
    return pdb_out


def _match_input_to_docked(
    input_bridged_mol: "Mol",
    docked_mol: "Mol",
) -> list[int]:
    """Return ``[docked_atom_idx for each input heavy atom]`` (heavy-only).

    Uses ``Chem.RemoveHs`` on both Mols so the heavy-atom graphs are
    compared. The input Mol carries the canonical "substrate-first /
    cofactor-second" heavy-atom ordering (= ``CombineMols`` order). The
    docked Mol comes from RDKit reading a PDB written by obabel after
    meeko's reordering; the SubstructMatch recovers the docked atom idx
    for each input atom.

    Raises if no match is found (= sanity check that the bridged
    connectivity survived gnina + obabel; bond breaking by gnina would
    invalidate this assumption).
    """
    from rdkit import Chem

    input_heavy = Chem.RemoveHs(input_bridged_mol)
    docked_heavy = Chem.RemoveHs(docked_mol)
    Chem.AssignStereochemistryFrom3D(docked_heavy)
    for mol in (input_heavy, docked_heavy):
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    if (input_heavy.GetNumAtoms() != docked_heavy.GetNumAtoms()
            or input_heavy.GetNumBonds() != docked_heavy.GetNumBonds()):
        raise RuntimeError("_match_input_to_docked: incompatible heavy-atom graph")
    graph_in, graph_out = Chem.Mol(input_heavy), Chem.Mol(docked_heavy)
    for mol in (graph_in, graph_out):
        Chem.RemoveStereochemistry(mol)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
    if Chem.MolToSmiles(graph_in) != Chem.MolToSmiles(graph_out):
        raise RuntimeError("_match_input_to_docked: incompatible chemical identity")
    matches = docked_heavy.GetSubstructMatches(input_heavy, uniquify=False, useChirality=True)
    if not matches:
        raise RuntimeError("_match_input_to_docked: incompatible chemical identity")
    # Legacy graph matching can leave symmetry-equivalent atoms ambiguous.
    # The orchestrator uses verified PDBQT source correspondence instead.
    return list(matches[0])


def _restore_native_fragments(input_mol, n_sub_heavy, docked_mol, heavy_match):
    """Restore native graphs at explicitly matched docked heavy coordinates."""
    from rdkit import Chem

    source = Chem.RemoveHs(input_mol)
    cross = [b for b in source.GetBonds()
             if (b.GetBeginAtomIdx() < n_sub_heavy) != (b.GetEndAtomIdx() < n_sub_heavy)]
    if len(cross) != 1:
        raise ValueError("split_bridged_pose_to_chains: expected exactly one artificial bridge")
    native = []
    for side, prop in (("sub", "pairzyme_native_substrate"), ("cof", "pairzyme_native_cofactor")):
        if input_mol.HasProp(prop):
            fragment = Chem.RemoveHs(Chem.Mol(bytes.fromhex(input_mol.GetProp(prop))))
        else:
            rw = Chem.RWMol(source)
            keep_sub = side == "sub"
            for i in reversed(range(source.GetNumAtoms())):
                if (i < n_sub_heavy) != keep_sub:
                    rw.RemoveAtom(i)
            fragment = rw.GetMol()
            Chem.SanitizeMol(fragment)
        for atom in fragment.GetAtoms():
            atom.SetProp("_fragment_side", side)
        native.append(fragment)
    restored = Chem.CombineMols(*native)
    if (native[0].GetNumAtoms() != n_sub_heavy
            or restored.GetNumAtoms() != source.GetNumAtoms()
            or len(heavy_match) != source.GetNumAtoms()
            or sorted(heavy_match) != list(range(source.GetNumAtoms()))):
        raise ValueError("split_bridged_pose_to_chains: incomplete native atom correspondence")
    docked_heavy = Chem.RemoveHs(docked_mol)
    conf = Chem.Conformer(restored.GetNumAtoms())
    for i, j in enumerate(heavy_match):
        if (restored.GetAtomWithIdx(i).GetAtomicNum() != source.GetAtomWithIdx(i).GetAtomicNum()
                or source.GetAtomWithIdx(i).GetAtomicNum() != docked_heavy.GetAtomWithIdx(j).GetAtomicNum()):
            raise ValueError("split_bridged_pose_to_chains: native/docked element mismatch")
        conf.SetAtomPosition(i, docked_heavy.GetConformer().GetAtomPosition(j))
    restored.RemoveAllConformers()
    restored.AddConformer(conf)
    # Keep the intermediate heavy order used by the returned heavy_match.
    inverse = [heavy_match.index(i) for i in range(len(heavy_match))]
    restored = Chem.AddHs(Chem.RenumberAtoms(restored, inverse), addCoords=True)
    sides = {}
    for atom in restored.GetAtoms():
        parent = atom if atom.GetAtomicNum() != 1 else atom.GetNeighbors()[0]
        sides[atom.GetIdx()] = parent.GetProp("_fragment_side")
    return restored, sides, native


_BRIDGE_BACKBONE_NAMES = frozenset({"N", "CA", "C", "O", "OXT", "H", "HA", "H1", "H2", "H3"})


def _post_dock_remove_bridge_and_relax(
    intermediate_pdb: Path,
    full_idx_to_side: dict[int, str],
    sub_bridge_heavy_idx: int,
    cof_bridge_heavy_idx: int,
    n_sub_heavy: int,
    heavy_match: list[int],
    *,
    receptor_pdb: "Path | None" = None,
    substrate_chain: str = "X",
    cofactor_chain: str = "Y",
    max_iters: int = 300,
) -> int:
    """Remove the bridge bond and RDKit UFF re-relax with proper protein Mol.

    Design (PHASE 12 Phase A, 2026-05-13 user option A):
    receptor is loaded as a proper RDKit Mol via ``MolFromPDBFile`` with
    ``proximityBonding=True`` so side-chain bond / angle / dihedral terms
    exist in UFF (= side-chains can rotate to release ligand clashes).
    Only backbone atoms (N / CA / C / O / OXT plus their Hs) get
    ``ff.AddFixedPoint`` — side-chains and the docked ligand are fully free.

    The substrate / cofactor reactive-atom bond (= the dummy bridge bond)
    is explicitly removed in the ligand Mol before combining with the
    receptor, so UFF sees the two atoms as non-bonded and LJ repulsion
    pushes them apart from covalent ~1.5 Å to vdW contact ~3-4 Å.

    Mutates ``intermediate_pdb`` in place. Returns UFF Minimize rc
    (0 = converged, 1 = not converged, -1 = setup failed and file
    left untouched).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if receptor_pdb is None or not receptor_pdb.exists():
        log.warning(
            "post_dock_relax: receptor_pdb not provided / missing; "
            "skipping (Phase A backbone-fix requires real protein Mol)"
        )
        return -1


    # The intermediate carries the restored native graphs explicitly.
    ligand = Chem.MolFromPDBFile(
        str(intermediate_pdb), removeHs=False, sanitize=False,
        proximityBonding=False,
    )
    if ligand is None:
        log.warning("post_dock_relax: could not parse %s", intermediate_pdb)
        return -1
    try:
        Chem.SanitizeMol(
            ligand,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception as exc:
        log.warning("post_dock_relax: ligand sanitize fail %s", exc)

    # Heavy-only idx → full idx (incl. Hs) map (ligand).
    heavy_to_full_lig: list[int] = []
    for i in range(ligand.GetNumAtoms()):
        if ligand.GetAtomWithIdx(i).GetSymbol() != "H":
            heavy_to_full_lig.append(i)

    # Locate the bridge atoms in ligand via heavy_match (= input-heavy →
    # docked-heavy permutation). gnina dock may re-order ligand atoms, so
    # we cannot assume input-heavy idx == docked-heavy idx; must consult
    # the SubstructMatch-derived heavy_match.
    sub_docked_heavy = heavy_match[sub_bridge_heavy_idx]
    cof_docked_heavy = heavy_match[n_sub_heavy + cof_bridge_heavy_idx]
    if (sub_docked_heavy is None or cof_docked_heavy is None
            or sub_docked_heavy >= len(heavy_to_full_lig)
            or cof_docked_heavy >= len(heavy_to_full_lig)):
        log.warning(
            "post_dock_relax: bridge heavy idx out of range "
            "(sub=%s, cof=%s, n_heavy=%d); skipping",
            sub_docked_heavy, cof_docked_heavy, len(heavy_to_full_lig),
        )
        return -1
    sub_full = heavy_to_full_lig[sub_docked_heavy]
    cof_full = heavy_to_full_lig[cof_docked_heavy]

    rw_lig = Chem.RWMol(ligand)
    if rw_lig.GetBondBetweenAtoms(sub_full, cof_full) is not None:
        rw_lig.RemoveBond(sub_full, cof_full)
        log.info(
            "post_dock_relax: removed bridge bond between ligand atoms %d/%d",
            sub_full, cof_full,
        )
    ligand = rw_lig.GetMol()

    # --- Step 2. Load receptor as proper Mol with proximityBonding=True so
    # side-chain bonds / angles / dihedrals exist in UFF. Skip non-standard
    # element atoms (metals) that RDKit cannot parse.
    receptor = Chem.MolFromPDBFile(
        str(receptor_pdb), removeHs=False, sanitize=False,
        proximityBonding=True,
    )
    if receptor is None:
        log.warning("post_dock_relax: could not parse receptor %s", receptor_pdb)
        return -1
    try:
        Chem.SanitizeMol(
            receptor,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception as exc:
        log.warning("post_dock_relax: receptor sanitize fail %s", exc)

    n_recep = receptor.GetNumAtoms()
    n_lig = ligand.GetNumAtoms()

    # --- Step 3. CombineMols (receptor first, ligand after). GetSSSR to
    # avoid C-level "RingInfo not initialized" (= memory/bugfix_uff_
    # ringinfo_after_combinemols.md).
    combined = Chem.CombineMols(receptor, ligand)
    combined.UpdatePropertyCache(strict=False)
    Chem.GetSSSR(combined)

    # Ligand heavy-atom coords from combined conformer (used as reference for
    # pocket extraction: inner residues < 8 Å of any ligand heavy atom keep
    # side-chains free and only backbone fixed; residues beyond fix all heavy
    # atoms). This replaces the old "fix all backbone everywhere" pattern that
    # lets distal side-chains drift in UFF.
    pocket_radius_aa = 8.0
    conf0 = combined.GetConformer()
    lig_xyz: list[tuple[float, float, float]] = []
    for j in range(n_lig):
        atom = ligand.GetAtomWithIdx(j)
        if atom.GetSymbol() == "H":
            continue
        p = conf0.GetAtomPosition(n_recep + j)
        lig_xyz.append((p.x, p.y, p.z))
    inner_resids: set[tuple[str, int]] = set()
    if lig_xyz:
        inner_r2 = pocket_radius_aa * pocket_radius_aa
        for i in range(n_recep):
            atom = receptor.GetAtomWithIdx(i)
            if atom.GetSymbol() == "H":
                continue
            info = atom.GetPDBResidueInfo()
            if info is None:
                continue
            p = conf0.GetAtomPosition(i)
            best = float("inf")
            for (lx, ly, lz) in lig_xyz:
                d2 = (p.x - lx) ** 2 + (p.y - ly) ** 2 + (p.z - lz) ** 2
                if d2 < best:
                    best = d2
                    if d2 < inner_r2:
                        break
            if best < inner_r2:
                inner_resids.add((info.GetChainId(), info.GetResidueNumber()))

    # Build fixed-atom list per pocket rules:
    #   - inner residue + backbone → fixed
    #   - inner residue + side-chain → free
    #   - shell / outer residue (everything not inner) → all heavy atoms fixed
    #   - ligand atoms (idx n_recep..) → free
    fixed_idxs: list[int] = []
    for i in range(n_recep):
        atom = receptor.GetAtomWithIdx(i)
        info = atom.GetPDBResidueInfo()
        if info is None:
            fixed_idxs.append(i)
            continue
        key = (info.GetChainId(), info.GetResidueNumber())
        name = info.GetName().strip()
        if key in inner_resids:
            if name in _BRIDGE_BACKBONE_NAMES:
                fixed_idxs.append(i)
            # else: side-chain in inner residue stays free
        else:
            fixed_idxs.append(i)

    # --- Step 4. UFF setup with pocket-aware fixed list.
    ff = AllChem.UFFGetMoleculeForceField(combined, ignoreInterfragInteractions=False)
    if ff is None:
        log.warning("post_dock_relax: UFF setup failed; try MMFF94 fallback")
        try:
            mp = AllChem.MMFFGetMoleculeProperties(combined, mmffVariant="MMFF94")
            if mp is not None:
                ff = AllChem.MMFFGetMoleculeForceField(
                    combined, mp, ignoreInterfragInteractions=False
                )
        except Exception:
            ff = None
    if ff is None:
        log.warning("post_dock_relax: UFF/MMFF setup failed completely; skipping")
        return -1

    for idx in fixed_idxs:
        ff.AddFixedPoint(idx)
    log.info(
        "post_dock_relax: pocket = %d inner residues (ligand-atom basis, < %.1f Å), "
        "%d/%d receptor atoms fixed; ligand free",
        len(inner_resids), pocket_radius_aa, len(fixed_idxs), n_recep,
    )

    try:
        ff.Initialize()
        rc = int(ff.Minimize(maxIts=int(max_iters)))
    except Exception as exc:
        log.warning("post_dock_relax: UFF Minimize failed (%s); skipping", exc)
        return -1

    # --- Step 5. Extract relaxed ligand xyz (combined atom idx n_recep..)
    # and write back to intermediate_pdb (matching original atom order).
    conf = combined.GetConformer()
    # Probe post-relax bridge distance.
    import math as _m
    p_sub = conf.GetAtomPosition(n_recep + sub_full)
    p_cof = conf.GetAtomPosition(n_recep + cof_full)
    _d_post = _m.sqrt(
        (p_sub.x - p_cof.x) ** 2 + (p_sub.y - p_cof.y) ** 2 + (p_sub.z - p_cof.z) ** 2
    )
    log.info(
        "post_dock_relax: %d backbone fixed (n_recep=%d, n_lig=%d), "
        "UFF Minimize rc=%d, bridge removed (post-relax bridge d=%.3f Å)",
        len(fixed_idxs), n_recep, n_lig, rc, _d_post,
    )
    relaxed_lig_xyz: list[tuple[float, float, float]] = []
    for i in range(n_recep, n_recep + n_lig):
        p = conf.GetAtomPosition(i)
        relaxed_lig_xyz.append((p.x, p.y, p.z))

    out_lines: list[str] = []
    atom_count = 0
    for line in intermediate_pdb.read_text().splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            out_lines.append(line)
            continue
        if atom_count < len(relaxed_lig_xyz):
            x, y, z = relaxed_lig_xyz[atom_count]
            new = line[:30] + f"{x:8.3f}{y:8.3f}{z:8.3f}" + line[54:]
        else:
            new = line
        out_lines.append(new)
        atom_count += 1
    intermediate_pdb.write_text("\n".join(out_lines) + "\n")
    return rc


def split_bridged_pose_to_chains(
    pdbqt_block: str,
    pdbqt_path: Path,
    input_bridged_mol: "Mol",
    n_sub_heavy: int,
    out_sub_pdb: Path,
    out_cof_pdb: Path,
    *,
    substrate_chain: str = "X",
    cofactor_chain: str = "Y",
    substrate_resname: str = "LGS",
    cofactor_resname: str = "LGC",
    relax_after_bridge_removal: bool = False,
    sub_bridge_heavy_idx: int | None = None,
    cof_bridge_heavy_idx: int | None = None,
    receptor_pdb: "Path | None" = None,
    pocket_radius_aa: float = 6.0,
    relax_max_iters: int = 300,
    reference_pdbqt: Path | None = None,
) -> tuple[Path, Path, list[int]]:
    """Split a docked bridged-ligand PDBQT pose into substrate / cofactor PDBs.

    Verify source PDBQT correspondence when supplied; otherwise match the
    complete obabel-converted graph. Restore the native fragment graphs
    saved by ``build_bridged_mol`` before optional relaxation. Emit each
    fragment with native bonds, formal charges and defined stereochemistry.

    Returns ``(sub_pdb, cof_pdb, heavy_match)`` where ``heavy_match[k]`` is
    the docked-Mol heavy-atom idx corresponding to input heavy idx ``k``.
    Caller uses ``heavy_match`` plus the docked heavy-atom xyz list to
    compute the bridge-atom NAC distance.
    """
    from rdkit import Chem

    intermediate_pdb = pdbqt_path.with_suffix(".pdb.tmp")
    if reference_pdbqt is not None:
        from .coupled import _pdbqt_coordinates_by_source
        coords = _pdbqt_coordinates_by_source(
            input_bridged_mol, reference_pdbqt.read_text(), pdbqt_block,
        )
        docked_mol = Chem.Mol(input_bridged_mol)
        for atom in docked_mol.GetAtoms():
            atom.SetIntProp("_source_row", atom.GetIdx())
        docked_mol = Chem.RemoveHs(docked_mol)
        for atom in docked_mol.GetAtoms():
            docked_mol.GetConformer().SetAtomPosition(
                atom.GetIdx(), coords[atom.GetIntProp("_source_row")],
            )
        intermediate_pdb.write_text(Chem.MolToPDBBlock(docked_mol, flavor=4))
    else:
        _pdbqt_to_pdb_via_obabel(pdbqt_path, intermediate_pdb)

    docked_mol = Chem.MolFromPDBFile(
        str(intermediate_pdb), removeHs=False, sanitize=False,
        proximityBonding=False,
    )
    if docked_mol is None:
        raise RuntimeError(
            f"split_bridged_pose_to_chains: RDKit could not parse {intermediate_pdb}"
        )
    try:
        Chem.SanitizeMol(
            docked_mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
        )
    except Exception:
        pass

    heavy_match = _match_input_to_docked(input_bridged_mol, docked_mol)
    if reference_pdbqt is not None:
        # This intermediate was written in source order after explicit serial
        # verification; do not replace that identity with a symmetry match.
        heavy_match = list(range(input_bridged_mol.GetNumHeavyAtoms()))

    restored, full_idx_to_side, native = _restore_native_fragments(
        input_bridged_mol, n_sub_heavy, docked_mol, heavy_match,
    )
    # Write the authoritative native graph before relaxation. No proximity
    # bonding or bridge-induced bond demotion is carried into native fragments.
    for atom in restored.GetAtoms():
        side = full_idx_to_side[atom.GetIdx()]
        info = Chem.AtomPDBResidueInfo()
        info.SetName(f"{atom.GetSymbol()}{atom.GetIdx() + 1}".rjust(4))
        info.SetResidueName(substrate_resname[:3] if side == "sub" else cofactor_resname[:3])
        info.SetChainId(substrate_chain if side == "sub" else cofactor_chain)
        info.SetResidueNumber(1)
        info.SetIsHeteroAtom(True)
        atom.SetMonomerInfo(info)
    intermediate_pdb.write_text(Chem.MolToPDBBlock(restored, flavor=4))

    if relax_after_bridge_removal:
        if sub_bridge_heavy_idx is None or cof_bridge_heavy_idx is None:
            raise ValueError(
                "relax_after_bridge_removal requires sub_bridge_heavy_idx + cof_bridge_heavy_idx"
            )
        relax_rc = _post_dock_remove_bridge_and_relax(
            intermediate_pdb,
            full_idx_to_side,
            sub_bridge_heavy_idx,
            cof_bridge_heavy_idx,
            n_sub_heavy,
            heavy_match,
            receptor_pdb=receptor_pdb,
            substrate_chain=substrate_chain,
            cofactor_chain=cofactor_chain,
            max_iters=relax_max_iters,
        )
        if relax_rc >= 0:
            log.info("split_bridged_pose_to_chains: post-dock UFF relax rc=%d", relax_rc)

    # The relaxer changes coordinates only; verify its atom identities before
    # copying them back onto the preserved graph.
    final_lines = [ln for ln in intermediate_pdb.read_text().splitlines()
                   if ln.startswith(("ATOM", "HETATM"))]
    if len(final_lines) != restored.GetNumAtoms():
        raise ValueError("split_bridged_pose_to_chains: relaxation changed atom count")
    conf = restored.GetConformer()
    for atom, line in zip(restored.GetAtoms(), final_lines, strict=True):
        if (line[12:16].strip() != atom.GetPDBResidueInfo().GetName().strip()
                or line[76:78].strip().upper() != atom.GetSymbol().upper()):
            raise ValueError("split_bridged_pose_to_chains: relaxation changed atom identity")
        conf.SetAtomPosition(atom.GetIdx(), tuple(float(line[i:i + 8]) for i in (30, 38, 46)))

    from .coupled import _rdkit_mol_to_pdb
    for side, output, chain, resname, reference in (
        ("sub", out_sub_pdb, substrate_chain, substrate_resname, native[0]),
        ("cof", out_cof_pdb, cofactor_chain, cofactor_resname, native[1]),
    ):
        rw = Chem.RWMol(restored)
        for idx in reversed(range(restored.GetNumAtoms())):
            if full_idx_to_side[idx] != side:
                rw.RemoveAtom(idx)
        fragment = rw.GetMol()
        # PDB communicates stereochemistry through coordinates. Check the
        # native defined stereo before emitting it for downstream validation.
        check = Chem.RemoveHs(fragment)
        Chem.AssignStereochemistryFrom3D(check)
        if not check.HasSubstructMatch(reference, useChirality=True):
            raise ValueError("split_bridged_pose_to_chains: docked native stereochemistry changed")
        output.parent.mkdir(parents=True, exist_ok=True)
        _rdkit_mol_to_pdb(fragment, output, resname=resname, chainid=chain, resseq=1)
    return out_sub_pdb, out_cof_pdb, heavy_match


def compute_bridge_nac_from_docked(
    docked_pdb: Path,
    heavy_match: list[int],
    sub_bridge_heavy_idx: int,
    n_sub_heavy: int,
    cof_bridge_heavy_idx: int,
) -> float:
    """Heavy-atom distance between the two bridge atoms in the docked PDB.

    ``heavy_match`` is the input-heavy -> docked-heavy idx list returned by
    :func:`split_bridged_pose_to_chains`. The bridge atoms are at:
      - input heavy idx ``sub_bridge_heavy_idx`` (substrate side)
      - input heavy idx ``n_sub_heavy + cof_bridge_heavy_idx`` (cofactor side)
    """
    docked_sub_idx = heavy_match[sub_bridge_heavy_idx]
    docked_cof_idx = heavy_match[n_sub_heavy + cof_bridge_heavy_idx]
    # Read xyz of these two specific heavy atoms from the docked PDB.
    xyz = _heavy_atom_xyz_from_pdb(docked_pdb)
    if docked_sub_idx >= len(xyz) or docked_cof_idx >= len(xyz):
        return float("nan")
    x1, y1, z1 = xyz[docked_sub_idx]
    x2, y2, z2 = xyz[docked_cof_idx]
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2)


def _heavy_atom_xyz_from_pdb(pdb_path: Path) -> list[tuple[float, float, float]]:
    out = []
    for line in Path(pdb_path).read_text().splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        el = line[76:78].strip().upper() or line[12:16].strip()[0:1].upper()
        if el == "H":
            continue
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        out.append((x, y, z))
    return out


# (compute_bridge_nac_distance was removed in favor of
#  ``compute_bridge_nac_from_docked``, which uses the docked-Mol heavy
#  match list to identify the bridge atoms exactly.)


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
    """Execute the full bridge-SMILES dock + stereo enumeration pipeline.

    ``run_gnina_fn`` is optional and defaults to
    :func:`pairzyme.docking.gnina.run_gnina` (unit tests inject a fake
    to avoid running the gnina binary).
    """
    from rdkit import Chem

    from .gnina import parse_gnina_pdbqt, run_gnina as _real_run_gnina
    from .meeko_prep import write_mol_pdbqt
    from .receptor_prep import receptor_pdb_to_pdbqt

    if run_gnina_fn is None:
        run_gnina_fn = _real_run_gnina

    spec.out_dir.mkdir(parents=True, exist_ok=True)

    # Convert receptor PDB → PDBQT once (= heavy step, ~1-2 s).
    receptor_pdbqt = spec.out_dir / "receptor.pdbqt"
    receptor_pdb_to_pdbqt(spec.receptor_pdb, receptor_pdbqt, strip=False)

    sub_mol_raw = _read_sdf(spec.substrate_sdf)
    cof_mol_raw = _read_sdf(spec.cofactor_sdf)

    # 1. Build the bridged Mol once (= shared template for stereo enum).
    bridged, _n_sub_total, _n_cof_total = build_bridged_mol(
        sub_mol_raw, cof_mol_raw, spec.sub_bridge_idx, spec.cof_bridge_idx,
    )

    # Heavy-atom counts and bridge heavy indices. Substrate atoms come
    # first in the bridged Mol's heavy-only view, then cofactor atoms.
    n_sub_heavy = sub_mol_raw.GetNumHeavyAtoms()
    sub_bridge_heavy = _to_heavy_idx(sub_mol_raw, spec.sub_bridge_idx)
    cof_bridge_heavy = _to_heavy_idx(cof_mol_raw, spec.cof_bridge_idx)

    # 2. Stereo enumerate (or skip when disabled).
    if spec.enumerate_stereo:
        isomers = enumerate_bridge_stereoisomers(
            bridged, max_isomers=spec.max_stereoisomers,
        )
    else:
        isomers = [bridged]

    # 3. For each isomer: embed, dock, split, NAC.
    candidates: list[BridgeStereoCandidate] = []
    for k, iso in enumerate(isomers):
        iso_tag = f"stereo_{k:02d}"
        sub_dir = spec.out_dir / iso_tag
        sub_dir.mkdir(parents=True, exist_ok=True)
        try:
            embedded = embed_bridged_mol(iso, seed=spec.seed + k)
        except Exception as exc:
            log.warning("run_bridge_dock[%s]: embed failed (%s); skipping", iso_tag, exc)
            continue

        # Persist the bridged SDF for inspection.
        sdf_path = sub_dir / "bridged.sdf"
        w = Chem.SDWriter(str(sdf_path))
        w.write(embedded)
        w.close()

        # 4. Write PDBQT and dock.
        lig_pdbqt = sub_dir / "bridged.pdbqt"
        try:
            write_mol_pdbqt(embedded, lig_pdbqt)
        except Exception as exc:
            log.warning(
                "run_bridge_dock[%s]: write_mol_pdbqt failed (%s); skipping",
                iso_tag, exc,
            )
            continue
        dock_out = sub_dir / "dock.pdbqt"
        try:
            run_gnina_fn(
                receptor_pdbqt,
                lig_pdbqt,
                dock_out,
                center=spec.pocket_center,
                size=spec.pocket_size,
                num_modes=spec.num_modes,
                exhaustiveness=spec.exhaustiveness,
                cpu=spec.cpu,
                seed=spec.seed + k,
            )
        except Exception as exc:
            log.warning(
                "run_bridge_dock[%s]: gnina failed (%s); skipping", iso_tag, exc,
            )
            continue
        poses = parse_gnina_pdbqt(dock_out)
        if not poses:
            log.warning("run_bridge_dock[%s]: gnina returned no poses; skipping", iso_tag)
            continue
        top = poses[0]

        # 5. Persist top-pose as its own PDBQT (= one MODEL), then split into
        #    substrate / cofactor chains using the heavy-match path.
        top_pdbqt = sub_dir / "top_pose.pdbqt"
        top_pdbqt.write_text(top.pdbqt_block)
        sub_pdb = sub_dir / "substrate.pdb"
        cof_pdb = sub_dir / "cofactor.pdb"
        nac = float("nan")
        try:
            _, _, heavy_match = split_bridged_pose_to_chains(
                top.pdbqt_block,
                top_pdbqt,
                embedded,
                n_sub_heavy,
                sub_pdb,
                cof_pdb,
                substrate_chain=spec.substrate_chain,
                cofactor_chain=spec.cofactor_chain,
                substrate_resname=spec.substrate_resname,
                cofactor_resname=spec.cofactor_resname,
                # PHASE 11 user option A: drop the dummy bridge bond and UFF
                # re-relax so the substrate / cofactor reactive atoms relax
                # from covalent 1.5 Å to van-der-Waals ~3-4 Å NAC distance.
                relax_after_bridge_removal=True,
                sub_bridge_heavy_idx=sub_bridge_heavy,
                cof_bridge_heavy_idx=cof_bridge_heavy,
                receptor_pdb=spec.receptor_pdb,
                reference_pdbqt=lig_pdbqt,
            )
            # NAC from the docked PDB heavy-atom positions.
            intermediate_pdb = top_pdbqt.with_suffix(".pdb.tmp")
            nac = compute_bridge_nac_from_docked(
                intermediate_pdb,
                heavy_match,
                sub_bridge_heavy,
                n_sub_heavy,
                cof_bridge_heavy,
            )
        except Exception as exc:
            log.warning(
                "run_bridge_dock[%s]: split/NAC failed (%s); skipping",
                iso_tag, exc,
            )
            continue

        # Compute canonical SMILES annotation for the report.
        try:
            smi = Chem.MolToSmiles(Chem.RemoveHs(iso))
        except Exception:
            smi = ""

        cand = BridgeStereoCandidate(
            stereo_index=k,
            smiles=smi,
            bridged_sdf=sdf_path,
            dock_pdbqt=dock_out,
            sub_pdb=sub_pdb,
            cof_pdb=cof_pdb,
            affinity=float(top.affinity),
            nac_distance=float(nac),
            n_sub_heavy=sub_mol_raw.GetNumHeavyAtoms(),
            n_cof_heavy=cof_mol_raw.GetNumHeavyAtoms(),
        )
        candidates.append(cand)
        log.info(
            "run_bridge_dock[%s]: aff=%.2f kcal/mol, NAC=%.3f Å, SMILES=%s",
            iso_tag, cand.affinity, cand.nac_distance, smi,
        )

    # 6. Rank.
    if spec.rank_by == "gnina_affinity":
        ranker = lambda c: (c.affinity, c.nac_distance)
    else:  # default: nac_distance asc, affinity asc tiebreak
        ranker = lambda c: (
            float("inf") if math.isnan(c.nac_distance) else c.nac_distance,
            c.affinity,
        )
    candidates_sorted = sorted(candidates, key=ranker)
    best = candidates_sorted[0] if candidates_sorted else None

    # 7. Persist a per-run summary.json.
    summary = {
        "rank_by": spec.rank_by,
        "n_candidates": len(candidates_sorted),
        "candidates": [
            {
                "stereo_index": c.stereo_index,
                "smiles": c.smiles,
                "affinity": c.affinity,
                "nac_distance": c.nac_distance,
                "sub_pdb": str(c.sub_pdb.relative_to(spec.out_dir)),
                "cof_pdb": str(c.cof_pdb.relative_to(spec.out_dir)),
            }
            for c in candidates_sorted
        ],
        "best_stereo_index": best.stereo_index if best is not None else None,
    }
    (spec.out_dir / "bridge_dock_summary.json").write_text(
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
        out_dir=Path(out_dir) / f"L6c_{state}",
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
