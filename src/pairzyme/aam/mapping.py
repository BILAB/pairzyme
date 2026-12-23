"""AAM map_num <-> atom_idx bridges for coupled-multistate docking.

Two helpers, both used by ``docking/coupled.py``:

- ``atom_map_to_idx(mol)`` — a thin dict view of ``GetAtomMapNum`` over every
  atom (atom map number 0 is skipped). RXNMapper-tagged Mols carry 1-based
  map numbers that are stable across the reactant/product halves; this helper
  is the canonical way to look up "which atom_idx in the SMILES Mol carries
  map_num k".

- ``bridge_smiles_to_sdf(smiles_mol, sdf_mol, symmetry_strategy="auto")`` —
  build a SMILES atom_idx -> SDF row idx bridge so that AAM map numbers
  (which live on the SMILES Mol) can address SDF rows used by
  ConstrainedEmbed / restraint synthesis. Symmetric matches are picked by
  template heavy-atom RMSD; ``"auto"`` picks the lowest-RMSD match and
  warns when >= 3 candidates remain, ``"warn"`` always warns on multi-match,
  ``"fail"`` raises on multi-match.

Hydrogen handling: every SDF atom is tagged with the ``orig_idx`` IntProp
before ``Chem.RemoveHs`` so heavy-only SubstructMatch indices can round-trip
back to the original SDF row order (matches the convention already used in
_resolve_sdf_entity helper).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from rdkit.Chem.rdchem import Mol  # type: ignore[import-not-found]

log = logging.getLogger(__name__)


def atom_map_to_idx(mol: "Mol") -> dict[int, int]:
    """Return ``{map_num: atom_idx}`` for every atom whose ``GetAtomMapNum`` != 0.

    Duplicate map numbers raise ``ValueError`` (RXNMapper output is supposed
    to have unique map numbers per side; a duplicate signals a corrupted
    mapping or an accidental concatenation of two halves).
    """
    out: dict[int, int] = {}
    for atom in mol.GetAtoms():
        m = atom.GetAtomMapNum()
        if m == 0:
            continue
        if m in out:
            raise ValueError(
                f"atom_map_to_idx: duplicate map_num {m} at atom_idx "
                f"{out[m]} and {atom.GetIdx()}"
            )
        out[m] = atom.GetIdx()
    return out


def _tag_orig_idx(mol: "Mol") -> None:
    for atom in mol.GetAtoms():
        atom.SetIntProp("orig_idx", atom.GetIdx())


def _heavy_view_with_orig_idx(sdf_mol: "Mol") -> "Mol":
    """Tag every SDF atom with ``orig_idx`` then return ``RemoveHs``-d view.

    Mirrors the AAM-side entity-resolution convention so that
    the integer map ``bridge_smiles_to_sdf`` returns is interchangeable with
    restraint-IR row references.
    """
    from rdkit import Chem

    copy = Chem.Mol(sdf_mol)
    _tag_orig_idx(copy)
    return Chem.RemoveHs(copy)


def _match_rmsd(smiles_mol: "Mol", sdf_heavy: "Mol", match: tuple[int, ...]) -> float:
    """Template heavy-atom RMSD for one SubstructMatch tuple.

    Both Mols must carry a 3D conformer (the SDF read from disk, the SMILES
    Mol embedded by RDKit). RMSD is unaligned (we want the absolute
    superposition residue, not a Kabsch-aligned shape similarity).
    """
    s_conf = smiles_mol.GetConformer()
    d_conf = sdf_heavy.GetConformer()
    n = len(match)
    if n == 0:
        return float("nan")
    sq = 0.0
    for smi_idx, sdf_heavy_idx in enumerate(match):
        sp = s_conf.GetAtomPosition(smi_idx)
        dp = d_conf.GetAtomPosition(sdf_heavy_idx)
        sq += (sp.x - dp.x) ** 2 + (sp.y - dp.y) ** 2 + (sp.z - dp.z) ** 2
    return (sq / n) ** 0.5


def _molecular_matches(query: "Mol", target: "Mol", *, max_matches: int = 1000):
    """Match complete graphs and require any stereochemistry specified by the query."""
    from rdkit import Chem

    if (query.GetNumAtoms(), query.GetNumBonds()) != (target.GetNumAtoms(), target.GetNumBonds()):
        return ()
    props = lambda atom: (atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge())
    expected = [props(a) for a in query.GetAtoms()]
    params = Chem.SubstructMatchParameters()
    params.useChirality = True
    params.useEnhancedStereo = True
    params.uniquify = False
    params.maxMatches = max_matches
    params.setExtraFinalCheck(
        lambda mol, match: all(props(mol.GetAtomWithIdx(j)) == expected[i] for i, j in enumerate(match))
    )
    return target.GetSubstructMatches(query, params)


def bridge_smiles_to_sdf(
    smiles_mol: "Mol",
    sdf_mol: "Mol",
    *,
    symmetry_strategy: str = "auto",
) -> dict[int, int]:
    """Return ``{smiles_atom_idx: sdf_row_idx}`` (0-based) via SubstructMatch.

    Parameters
    ----------
    smiles_mol
        AAM-tagged Mol carrying a 3D conformer (typically built by
        ``Chem.MolFromSmiles`` then ``AllChem.EmbedMolecule``; the AAM ones
        coming from RXNMapper have one such Mol per side).
    sdf_mol
        Mol as read from the user's SDF (with explicit Hs; coordinates set).
    symmetry_strategy
        - ``"auto"``: pick the SubstructMatch with the lowest template heavy
          RMSD; warn when 3+ candidates remain. (Recommended default.)
        - ``"warn"``: always warn on multi-match, still pick lowest-RMSD.
        - ``"fail"``: raise ``ValueError`` on any multi-match (no auto-pick).

    The mapping is from SMILES atom_idx to the *original SDF row* — i.e. the
    1-based row index from the input SDF *minus one*. Internally we run the
    match on the heavy-only view of the SDF (``Chem.RemoveHs``) and use the
    ``orig_idx`` IntProp tagged before the strip to recover the SDF row
    index of each matched heavy atom. This matches the convention in
    the AAM entity-resolution helper.
    """
    if symmetry_strategy not in ("auto", "warn", "fail"):
        raise ValueError(
            f"symmetry_strategy must be auto|warn|fail, got {symmetry_strategy!r}"
        )

    smiles_heavy = _heavy_view_with_orig_idx(smiles_mol)
    sdf_heavy = _heavy_view_with_orig_idx(sdf_mol)
    matches = _molecular_matches(smiles_heavy, sdf_heavy)
    if not matches:
        raise ValueError(
            "bridge_smiles_to_sdf: no SubstructMatch between SMILES Mol "
            f"({smiles_heavy.GetNumAtoms()} heavy atoms) and SDF Mol "
            f"({sdf_heavy.GetNumAtoms()} heavy atoms). Likely cause: "
            "different protonation / stereochemistry between SMILES and SDF."
        )

    if len(matches) > 1:
        msg = (
            f"bridge_smiles_to_sdf: {len(matches)} SubstructMatches; "
            "applying symmetry_strategy={!r}.".format(symmetry_strategy)
        )
        if symmetry_strategy == "fail":
            raise ValueError(msg + " (strategy=fail)")
        if symmetry_strategy == "warn" or len(matches) >= 3:
            log.warning(msg)

    # template-RMSD tie-break (works for any len(matches) >= 1; trivial when 1).
    smiles_has_conf = smiles_mol.GetNumConformers() > 0
    sdf_has_conf = sdf_mol.GetNumConformers() > 0
    if symmetry_strategy != "fail" and smiles_has_conf and sdf_has_conf and len(matches) > 1:
        scored = sorted(
            ((_match_rmsd(smiles_heavy, sdf_heavy, m), m) for m in matches),
            key=lambda kv: kv[0],
        )
        log.info(
            "bridge_smiles_to_sdf: %d candidates, RMSD range [%.3f, %.3f] Å; picked lowest.",
            len(scored),
            scored[0][0],
            scored[-1][0],
        )
        match = scored[0][1]
    else:
        match = matches[0]

    out: dict[int, int] = {}
    for smi_heavy_idx, sdf_heavy_idx in enumerate(match):
        sdf_row = sdf_heavy.GetAtomWithIdx(sdf_heavy_idx).GetIntProp("orig_idx")
        smi_row = smiles_heavy.GetAtomWithIdx(smi_heavy_idx).GetIntProp("orig_idx")
        out[smi_row] = sdf_row
    return out
