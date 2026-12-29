"""Start Boltz-2 with two corrections to the overlap term of RGI-toolkit: ionic radii for metal ions, and no
repulsion across a covalent bond between a ligand and the protein.

Runs in the environment of Boltz-2, which need not contain PairZyme, so it imports nothing from it:
``python launch.py '{"30": 0.74}' predict input.yaml ...``
"""
import importlib
import json
import sys


class _Table:
    def __init__(self, table, radii):
        self._table, self._radii = table, radii

    def GetRvdw(self, element):     # noqa: N802
        return self._radii.get(element) or self._table.GetRvdw(element)

    def __getattr__(self, name):
        return getattr(self._table, name)


class _Chem:
    """rdkit.Chem with other van der Waals radii."""

    def __init__(self, chem, radii):
        self._chem, self._radii = chem, radii

    def GetPeriodicTable(self):     # noqa: N802
        return _Table(self._chem.GetPeriodicTable(), self._radii)

    def __getattr__(self, name):
        return getattr(self._chem, name)


def set_radii(radii):
    """Replace the radii where the toolkit reads them. Stops if a later version reads them elsewhere."""
    for name in ("rgi_toolkit._vdw_chemistry", "rgi_toolkit.featurizer"):
        module = importlib.import_module(name)
        module.Chem = _Chem(module.Chem, radii)
    from rgi_toolkit._vdw_chemistry import elemental_type
    from rgi_toolkit.featurizer import _vdw_radius

    for z, r in radii.items():
        if elemental_type(z).radius != r or _vdw_radius(z) != r:
            raise SystemExit("this version of rgi_toolkit does not take the ionic radii; use v1.0.0")


def bonds_of(document):
    """The covalent bonds in an input of Boltz-2: [((chain, position, atom), (chain, position, atom))]."""
    import yaml

    with open(document) as handle:
        rows = yaml.safe_load(handle).get("constraints") or []
    return [tuple((str(c), int(i), str(n)) for c, i, n in (x["bond"]["atom1"], x["bond"]["atom2"])) for x in rows if "bond" in x]


def join(given):
    """Tell the overlap term about the bonds. Without them it holds the two atoms 2.5 A apart."""
    module = importlib.import_module("rgi_toolkit._vdw_chemistry")
    build = module.build_chemistry

    def index(records, atom):
        """A ligand has one position per atom in the toolkit, so its chain and atom name decide."""
        chain, position, name = atom
        found = [int(r.index) for r in records if r.chain == chain and r.name == name
                 and (r.mol_type == "ligand" or int(r.resid) == position)]
        if len(found) != 1:
            raise SystemExit(f"RGI-toolkit has {len(found)} atoms for the bonded atom {atom}")
        return found[0]

    def with_bonds(ligands, elements, records=(), config=None, reference_uids=None, bonds=(), planes=()):
        found = [(index(records, a), index(records, b)) for a, b in given] if len(records) else []
        return build(ligands, elements, records, config, reference_uids, bonds=[*bonds, *found], planes=planes)
    module.build_chemistry = with_bonds


if __name__ == "__main__":
    ionic = {int(k): v for k, v in json.loads(sys.argv.pop(1)).items()}
    if ionic:
        try:
            set_radii(ionic)
            covalent = bonds_of(sys.argv[2])
            if covalent:
                join(covalent)
        except ImportError as exc:
            raise SystemExit(f"the restrained run needs rgi_toolkit in the environment of Boltz-2: {exc}") from exc
    from boltz.main import cli

    sys.argv[0] = "boltz"
    cli()
