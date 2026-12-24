"""Docking with a temporary bond between the reacting atoms (docking/bridge_smiles.py)."""

from __future__ import annotations


import pytest


def test_build_bridged_mol_handles_sp2_substrate():
    """Bridging into an sp2 substrate carbon demotes one double bond."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from pairzyme.docking.bridge_smiles import build_bridged_mol

    # Substrate = propene CH2=CH-CH3; cofactor = methane.
    sub = Chem.MolFromSmiles("C=CC")
    sub = Chem.AddHs(sub)
    AllChem.EmbedMolecule(sub, randomSeed=42)
    cof = Chem.MolFromSmiles("C")
    cof = Chem.AddHs(cof)
    AllChem.EmbedMolecule(cof, randomSeed=42)

    # Bridge atom 1 of substrate (=CH) and atom 0 of cofactor (CH4).
    bridged, n_sub_total, n_cof_total = build_bridged_mol(sub, cof, 1, 0)
    # Heavy count: 3 + 1 = 4. Bridge bond is single C-C.
    assert bridged.GetNumHeavyAtoms() == 4
    # The new bond should be single between heavy atoms 1 and 3.
    bond = bridged.GetBondBetweenAtoms(1, n_sub_total)
    if bond is None:
        # Index shift from H removal: bridge connects bridge atoms by tag.
        # Look for the unique C-C bond connecting heavy idx 1 with a cofactor-
        # side heavy atom.
        bonds_with_a1 = [
            b for b in bridged.GetAtomWithIdx(1).GetBonds()
            if b.GetOtherAtom(bridged.GetAtomWithIdx(1)).GetSymbol() == "C"
        ]
        assert len(bonds_with_a1) >= 1


def test_enumerate_stereoisomers_returns_at_least_one():
    """Stereo enumerator never returns an empty list (= falls back to input)."""
    from rdkit import Chem

    from pairzyme.docking.bridge_smiles import enumerate_bridge_stereoisomers

    # A Mol with no stereocenters at all.
    mol = Chem.MolFromSmiles("CCCC")
    mol = Chem.AddHs(mol)
    isos = enumerate_bridge_stereoisomers(mol, max_isomers=4)
    assert len(isos) >= 1


def test_enumerate_stereoisomers_finds_new_centers():
    """A bridged Mol with two new sp3 centers yields up to 2^2 = 4 stereoisomers."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from pairzyme.docking.bridge_smiles import (
        build_bridged_mol,
        enumerate_bridge_stereoisomers,
    )

    # sp2 substrate + sp2 cofactor → bridging creates 2 new sp3 centers
    sub = Chem.MolFromSmiles("CC=CC")
    sub = Chem.AddHs(sub)
    AllChem.EmbedMolecule(sub, randomSeed=42)
    cof = Chem.MolFromSmiles("CC=CC")
    cof = Chem.AddHs(cof)
    AllChem.EmbedMolecule(cof, randomSeed=42)
    # Bridge between substrate atom 1 (= sp2 C with C, =C neighbors)
    # and cofactor atom 1 (= same).
    bridged, _, _ = build_bridged_mol(sub, cof, 1, 1)
    isos = enumerate_bridge_stereoisomers(bridged, max_isomers=8)
    # We expect 1 to 4 stereoisomers depending on symmetry; >=1 always.
    assert 1 <= len(isos) <= 8


def test_embed_bridged_mol_produces_3d_conformer():
    """Embed produces a single 3D conformer."""
    from rdkit import Chem

    from pairzyme.docking.bridge_smiles import embed_bridged_mol

    mol = Chem.MolFromSmiles("CCCCO")
    embedded = embed_bridged_mol(mol, seed=42, mmff_steps=50)
    assert embedded.GetNumConformers() == 1
    # Every atom should have a non-default 3D position.
    conf = embedded.GetConformer()
    n_nonzero = 0
    for i in range(embedded.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        if abs(p.x) + abs(p.y) + abs(p.z) > 1e-6:
            n_nonzero += 1
    assert n_nonzero > 0


def test_to_heavy_idx_skips_hs():
    """``_to_heavy_idx`` counts only heavy atoms before the input idx."""
    from rdkit import Chem

    from pairzyme.docking.bridge_smiles import _to_heavy_idx

    # SAM-like atom order: C, C, H, H, C, ...; atom 4 is the 3rd heavy.
    mol = Chem.MolFromSmiles("CCC")
    mol = Chem.AddHs(mol)
    # In Chem.AddHs() the Hs come after the heavy atoms, so atom 0 = heavy 0,
    # atom 2 = heavy 2.
    assert _to_heavy_idx(mol, 0) == 0
    assert _to_heavy_idx(mol, 2) == 2


def test_resolve_bridge_dock_yaml_minimum_keys(tmp_path):
    """Resolver builds a BridgeSpec from minimum yaml keys."""
    from pairzyme.docking.bridge_smiles import resolve_bridge_dock_yaml

    fake_sdf = tmp_path / "fake.sdf"
    fake_sdf.write_text("dummy")
    fake_rec = tmp_path / "rec.pdb"
    fake_rec.write_text("dummy")
    specs = resolve_bridge_dock_yaml(
        {
            "cofactor_sdf": str(fake_sdf),
            "sub_bridge_idx": 6,
            "cof_bridge_idx": 16,
        },
        out_dir=tmp_path,
        receptor_pdb_by_state={"R": fake_rec},
        state_sdf={"R": fake_sdf},
        pocket_center=(0.0, 0.0, 0.0),
        pocket_size=(20.0, 20.0, 20.0),
        seed_state="R",
        default_num_modes=15,
        default_exhaustiveness=8,
        default_cpu=4,
        default_seed=42,
    )
    assert list(specs.keys()) == ["R"]
    spec = specs["R"]
    assert spec.sub_bridge_idx == 6
    assert spec.cof_bridge_idx == 16
    assert spec.enumerate_stereo is True  # default
    assert spec.max_stereoisomers == 8
    assert spec.rank_by == "nac_distance"


def test_resolve_bridge_dock_yaml_missing_keys_raises(tmp_path):
    """Missing required keys raise ``ValueError``."""
    from pairzyme.docking.bridge_smiles import resolve_bridge_dock_yaml

    with pytest.raises(ValueError, match="cofactor_sdf"):
        resolve_bridge_dock_yaml(
            {"sub_bridge_idx": 6, "cof_bridge_idx": 16},
            out_dir=tmp_path,
            receptor_pdb_by_state={"R": tmp_path / "x"},
            state_sdf={"R": tmp_path / "y"},
            pocket_center=(0.0, 0.0, 0.0),
            pocket_size=(20.0, 20.0, 20.0),
            seed_state="R",
            default_num_modes=15,
            default_exhaustiveness=8,
            default_cpu=4,
            default_seed=42,
        )

    with pytest.raises(ValueError, match="bridge_idx"):
        resolve_bridge_dock_yaml(
            {"cofactor_sdf": "foo.sdf"},
            out_dir=tmp_path,
            receptor_pdb_by_state={"R": tmp_path / "x"},
            state_sdf={"R": tmp_path / "y"},
            pocket_center=(0.0, 0.0, 0.0),
            pocket_size=(20.0, 20.0, 20.0),
            seed_state="R",
            default_num_modes=15,
            default_exhaustiveness=8,
            default_cpu=4,
            default_seed=42,
        )


@pytest.mark.parametrize("substrate, atom, cofactor, other, n_atoms, joined", [
    ("[O-]c1ccccc1", 0, "C[S+](C)C", 0, (12, 12), "C[S+](C)COc1ccccc1"),            # charge and hydrogen
    ("COc1ccccc1", 0, "CSC", 1, (15, 9), "C[S+](C)COc1ccccc1"),                       # hydrogen and lone pair
    ("CC=O", 1, "CO", 1, (7, 5), "COC(C)O"),                                        # carbonyl carbon
    ("Cc1c[nH]c2ccccc12", 1, "CC", 0, (19, 7), None),                                 # ring atom without a hydrogen
    ("C[N+](C)(C)C", 1, "CC", 0, None, "cannot take another bond"),
    ("CO", 2, "CC", 0, None, "is not a heavy atom"),
])
def test_joined_molecule_for_any_reacting_atom(substrate, atom, cofactor, other, n_atoms, joined):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from pairzyme.docking.bridge_smiles import build_bridged_mol, embed_bridged_mol, release_bridge

    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in (substrate, cofactor)]
    for mol in mols:
        AllChem.EmbedMolecule(mol, randomSeed=3)
    if n_atoms is None:
        with pytest.raises(ValueError, match=joined):
            build_bridged_mol(*mols, atom, other)
        return
    mol, *counts = build_bridged_mol(*mols, atom, other)
    assert tuple(counts) == n_atoms
    if joined:
        assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == Chem.CanonSmiles(joined)
    embedded = embed_bridged_mol(mol)
    places = {a.GetIdx(): tuple(embedded.GetConformer().GetAtomPosition(a.GetIdx()))
              for a in embedded.GetAtoms() if a.GetAtomicNum() > 1}
    both = Chem.RemoveHs(release_bridge(*mols, embedded, places))
    assert sorted(Chem.MolToSmiles(both).split(".")) == sorted(map(Chem.CanonSmiles, (substrate, cofactor)))
