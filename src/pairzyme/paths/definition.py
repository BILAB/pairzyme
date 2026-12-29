"""The states of a reaction (for example R, IM and P) and the atoms that can be followed from one to the next."""
from __future__ import annotations

import itertools
from pathlib import Path

from ..cofold.reaction import DefinitionError, Reaction

_KEYS = {"case", "proteins", "states", "steps", "large_motion"}


class ReactionPath:
    """One `Reaction` per state. The map numbers of the substrate are common to all states."""

    def __init__(self, data: dict, dictionary: Path):
        if set(data) - _KEYS:
            raise DefinitionError(f"unknown key(s) {sorted(set(data) - _KEYS)}; known: {sorted(_KEYS)}")
        for key in ("case", "proteins", "states"):
            if not data.get(key):
                raise DefinitionError(f"the definition needs {key}")
        if not isinstance(data["states"], dict) or len(data["states"]) < 2:
            raise DefinitionError("states is a mapping of at least two states, in the order of the reaction")
        self.case = str(data["case"])
        self.large_motion = bool(data.get("large_motion", False))
        self.states: dict[str, Reaction] = {}
        for name, state in data["states"].items():
            if not isinstance(state, dict):
                raise DefinitionError(f"state {name} is not a mapping")
            if str(name) in self.states:
                raise DefinitionError(f"two states are called {name}")
            if not str(name).isalnum():
                raise DefinitionError(f"state {name}: use letters and digits, the name becomes part of file names")
            if set(state) & {"case", "proteins"}:
                raise DefinitionError(f"state {name}: case and proteins are common to all states")
            try:
                rx = Reaction({"case": f"{self.case}-{name}", "proteins": data["proteins"], **state}, dictionary)
            except DefinitionError as exc:
                raise DefinitionError(f"state {name}: {exc}") from exc
            lig = rx.ligands[rx.substrate]
            if set(lig.numbers.values()) != set(lig.names):
                raise DefinitionError(f"state {name}: every heavy atom of the substrate {rx.substrate} needs a map number")
            self.states[str(name)] = rx
        names = list(self.states)
        steps = [(str(s["from"]), str(s["to"])) for s in data.get("steps") or []] or list(itertools.pairwise(names))
        if steps != list(itertools.pairwise(names)):
            raise DefinitionError("steps must lead from each state to the next one, in the order of the states")
        self.steps = steps
        self.warnings: list[str] = []
        for a, b in steps:
            self._compare(a, b)

    def substrate(self, name: str):
        rx = self.states[name]
        return rx.ligands[rx.substrate]

    def shared(self, a: str, b: str) -> list[str]:
        """Map numbers of the atoms that the substrate has in both states. A group that moves to another molecule is
        in the substrate of one state only, so it is not among them."""
        there = self.substrate(b).numbers
        return [n for n in self.substrate(a).numbers if n in there]

    def _compare(self, a: str, b: str) -> None:
        x, y, common = self.substrate(a), self.substrate(b), self.shared(a, b)
        if not common:
            raise DefinitionError(f"the substrates of {a} and {b} share no map number; an atom keeps its number in all states")

        def atom(lig, n):
            return lig.mol.GetAtomWithIdx(lig.names.index(lig.numbers[n]))
        for n in common:
            if atom(x, n).GetSymbol() != atom(y, n).GetSymbol():
                raise DefinitionError(f"map number {n} is {atom(x, n).GetSymbol()} in {a} and {atom(y, n).GetSymbol()} in {b}")
        changed = []
        for n in common:
            (near, sense), (near2, sense2) = _winding(x, n), _winding(y, n)
            if near == near2 and sense * sense2 < 0:
                changed.append(n)
        if changed:
            self.warnings.append(f"the configuration of atom(s) {', '.join(changed)} differs between {a} and {b}, "
                                 "although their neighbours are the same; correct the SMILES unless the reaction inverts them")


def _winding(lig, number: str) -> tuple[tuple[int, ...], int]:
    """The neighbours of an atom, and their sense (+1 or -1) in the order of their map numbers; 0 without a stereocentre."""
    from rdkit import Chem

    back = {name: int(n) for n, name in lig.numbers.items()}
    a = lig.mol.GetAtomWithIdx(lig.names.index(lig.numbers[number]))
    order = [back[lig.names[b.GetOtherAtomIdx(a.GetIdx())]] for b in a.GetBonds()]
    sense = {Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1, Chem.ChiralType.CHI_TETRAHEDRAL_CCW: -1}.get(a.GetChiralTag(), 0)
    swaps = sum(p > q for p, q in itertools.combinations(order, 2))
    return tuple(sorted(order)), sense * (-1) ** swaps
