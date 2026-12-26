"""Start Boltz-2 with ionic radii for metal ions in the overlap term of RGI-toolkit.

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


if __name__ == "__main__":
    ionic = {int(k): v for k, v in json.loads(sys.argv.pop(1)).items()}
    if ionic:
        try:
            set_radii(ionic)
        except ImportError as exc:
            raise SystemExit(f"the restrained run needs rgi_toolkit in the environment of Boltz-2: {exc}") from exc
    from boltz.main import cli

    sys.argv[0] = "boltz"
    cli()
