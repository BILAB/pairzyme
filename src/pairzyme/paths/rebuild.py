"""Candidates that are built like those of the state next to them, for a step that no pair of candidates makes."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .select import least_motion, pair_shift

log = logging.getLogger(__name__)

_PLACES = 10           # places of the neighbour that are tried
_SHAPES = 3            # shapes per place and receptor
_NEAR_A = 1.0          # two places of the neighbour closer than this are one


def rebuild(path, states: dict, frame, step_limit: float, threads: int) -> dict[str, int]:
    """Add candidates to states without a link to the next or the previous one; the number that can react, by state.

    The atoms that both states share are put where the neighbour has them, in every receptor of the state, and gnina
    minimizes the result there. The new candidates are checked like all others."""
    added: dict[str, int] = {}

    def linked(a, b) -> bool:
        x, y = a.ready(), b.ready()
        return bool(x and y and least_motion([a.layer(x, 0), b.layer(y, 0)], limit=step_limit, apart=_NEAR_A, keep=1))
    pairs = [(states[a], states[b]) for a, b in path.steps]
    for given, wanted in [*pairs, *((b, a) for a, b in reversed(pairs))]:
        if given.ready() and not linked(given, wanted):
            n = _add_like(given, wanted, path.shared(given.name, wanted.name), frame, threads)
            if n:
                added[wanted.name] = added.get(wanted.name, 0) + n
    return added


def _add_like(given, wanted, shared: list[str], frame, threads: int) -> int:
    from ..docking import pull

    if wanted.rx.bonds and pull.substrate_bond(wanted.rx):
        log.warning("state %s: the substrate is bonded to the protein, so it is not built like that of %s", wanted.name, given.name)
        return 0
    at = [given.numbers().index(n) for n in shared]
    same, spots = [tuple((i, i) for i in range(len(at)))], []
    for r in sorted(given.ready(), key=lambda r: r["source"] != "boltz"):
        x = r["place"][at]
        if all(pair_shift(x[None], y[None], same)[0, 0] >= _NEAR_A for y in spots):
            spots.append(x)
        if len(spots) == _PLACES:
            break
    names = [wanted.lig.numbers[n] for n in shared]
    jobs = []
    for k, model in enumerate(wanted.models):
        _, turn, shift = frame.fit(wanted.rx, model, wanted.atoms(model[wanted.own][0][1]))
        for x in spots:                                      # from the common frame into that of the receptor
            jobs += [(k, m) for m in shaped_like(wanted.lig.state, wanted.lig.state_names, dict(zip(names, (x - shift) @ turn)), _SHAPES)]
    with ThreadPoolExecutor(max(1, threads)) as pool:
        poses = list(pool.map(lambda j: pull.settle(wanted.rx, wanted.folder / f"dock{j[0]}", j[1]), jobs))
    before = len(wanted.ready())
    for (k, _), (xyz, score) in zip(jobs, poses):
        wanted._add(k, xyz, "rebuilt", -1, score)
    wanted.place(frame)
    return len(wanted.ready()) - before


def shaped_like(mol, names: list[str], target: dict[str, np.ndarray], count: int) -> list:
    """Shapes of a molecule, with hydrogens, whose atoms ``target`` lie as close as possible to the given places."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from rdkit.Geometry import Point3D

    full = Chem.AddHs(mol)
    at = {names.index(n): Point3D(*map(float, x)) for n, x in target.items()}
    ids = list(AllChem.EmbedMultipleConfs(full, count, randomSeed=7, coordMap=at, useRandomCoords=True)) or \
        list(AllChem.EmbedMultipleConfs(full, count, randomSeed=7))
    goal = Chem.Mol(full, confId=ids[0]) if ids else None
    out = []
    for i in ids:
        for k, p in at.items():
            goal.GetConformer().SetAtomPosition(k, p)
        rdMolAlign.AlignMol(full, goal, prbCid=i, atomMap=[(k, k) for k in at])
        if AllChem.UFFHasAllMoleculeParams(full):
            field = AllChem.UFFGetMoleculeForceField(full, confId=i)
            for k, p in at.items():
                j = field.AddExtraPoint(p.x, p.y, p.z, fixed=True) - 1
                field.AddDistanceConstraint(j, k, 0.0, 0.0, 50.0)
            field.Initialize()
            field.Minimize(maxIts=500)
        out.append(Chem.Mol(full, confId=i))
    return out
