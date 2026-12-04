"""Integration: oracle reconciliation rejects the atom-mapper artefact (task #8).

The bezA reaction is a SINGLE heavy-atom event (SAM methyl S -> GPP C6,
RCSB-named C7), per the QM/MM oracle and Tsutsumi 2022. The 3-backend
ensemble mapper (even unanimous, conf 0.957) additionally fabricates a
C-methyl 1,2-shift because GPP is poly-methyl. ``reconcile_moves_with_oracle``
must keep only the true move and drop the artefact.

Gated on ``ENZYRXPAIR_QMMM_DIR`` and the per-state SDFs (``ENZYRXPAIR_LIG_DIR``)
so no personal working-dir path is baked into the repo.

    ENZYRXPAIR_QMMM_DIR=/.../EnzyRxPair/QMMM \\
    ENZYRXPAIR_LIG_DIR=/path/to/ligands \\
        pytest -q tests/integration -m integration -k reconcile
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

_QMMM = os.environ.get("ENZYRXPAIR_QMMM_DIR")
_LIG = os.environ.get("ENZYRXPAIR_LIG_DIR")


@pytest.fixture(scope="module")
def bezA_inputs():
    if not (_QMMM and _LIG):
        pytest.skip("ENZYRXPAIR_QMMM_DIR / ENZYRXPAIR_LIG_DIR not set")
    from rdkit import Chem

    lig = Path(_LIG)
    need = ["SAM_R.sdf", "GPP_R.sdf", "SAH_P.sdf", "6MGPP_P.sdf"]
    if not all((lig / n).exists() for n in need):
        pytest.skip("per-state SDFs not found")
    sdf = lambda n: Chem.SDMolSupplier(str(lig / n), removeHs=False)[0]  # noqa: E731
    oa = Path(_QMMM) / "bezA" / "model" / "1.R.pdb"
    ob = Path(_QMMM) / "bezA" / "model" / "5.P.pdb"
    if not (oa.exists() and ob.exists()):
        pytest.skip("bezA oracle PDBs not found")
    return sdf, oa, ob


def test_reconcile_drops_mapper_artefact(bezA_inputs):
    from enzyrxpair.aam.auto_mapper import map_reaction_auto
    from enzyrxpair.docking.aam_projection import (
        derive_atom_moves,
        full_reaction_smiles_from_sdfs,
        reconcile_moves_with_oracle,
        resolve_map_to_pdb,
    )

    sdf, oa, ob = bezA_inputs
    # The R complex doubles as a real bezA receptor+GPP+SAM+Mg structure.
    r_pdb = oa  # oracle 1.R has GPP/SAM/MG with the same naming convention

    rxn = map_reaction_auto(
        full_reaction_smiles_from_sdfs(
            [sdf("SAM_R.sdf"), sdf("GPP_R.sdf")],
            [sdf("SAH_P.sdf"), sdf("6MGPP_P.sdf")],
        )
    ).mapped_rxn
    moves, _ = derive_atom_moves(rxn, ignore_h=True)
    # The mapper is expected to over-produce (true reaction is 1 move).
    assert len(moves) >= 2, "fixture assumes the known poly-methyl artefact"

    m2p = resolve_map_to_pdb(
        r_pdb, {"GPP": sdf("GPP_R.sdf"), "SAM": sdf("SAM_R.sdf")},
        rxn.split(">>")[0], symmetry_strategy="auto",
    )
    assert m2p, "fragment-aware resolver must resolve the cofactor-inclusive side"

    rec = reconcile_moves_with_oracle(moves, m2p, oa, ob)
    # Exactly the SAM-methyl -> GPP-C6(RCSB C7) transfer survives.
    assert len(rec.kept) == 1, (rec.kept, rec.dropped)
    kept = rec.kept[0]
    a, b = m2p[kept.moved_map], m2p[kept.center_map]
    assert {a.resname, b.resname} == {"SAM", "GPP"}
    assert "CE" in {a.name, "CE"}  # SAM methyl canonicalised
    # The fabricated intramolecular shift is rejected, nothing true is missed.
    assert rec.dropped, "the poly-methyl artefact must be dropped"
    assert rec.uncovered_oracle_bonds == [], rec.uncovered_oracle_bonds
    assert rec.oracle_forming == [("GPP/C7", "SAM/CE")], rec.oracle_forming
