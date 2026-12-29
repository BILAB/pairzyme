"""Build candidates of every state, keep those that can react, and choose the path of least motion."""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..cofold.inputs import boltz_input
from ..cofold.reaction import Reaction, load_definition, read_model
from ..cofold.run import NOTE, _confidence, boltz_python, predict, write_model
from ..defaults import (
    COFOLD_CLASH_A,
    COFOLD_RECEPTOR_CLASH_A,
    PATHS_APART_A,
    PATHS_BOLTZ_SEEDS,
    PATHS_DOCK_MODES,
    PATHS_DOCK_SCORE_WEIGHT,
    PATHS_DOCK_SEEDS,
    PATHS_DOCKED_COST_A,
    PATHS_KEEP,
    PATHS_STEP_LIMIT_A,
)
from .definition import ReactionPath
from .rebuild import rebuild
from .select import Layer, factored_pair_shift, least_motion

log = logging.getLogger(__name__)

_POCKET_A = 10.0
_BOND_STRETCH = 1.25         # longest bond to the protein, as a multiple of the sum of the covalent radii
_COLUMNS = ("id", "source", "seed", "score", "ok", "missed", "clashes", "wrong_stereo", "bond_ok", "geometry",
            "receptor_clashes")


def find_paths(config: Path, out_dir: Path, *, python: Path | None = None, cache: Path = Path("~/.boltz"),
               seeds: tuple[int, ...] = PATHS_BOLTZ_SEEDS, dock_seeds: int = PATHS_DOCK_SEEDS,
               dock_modes: int = PATHS_DOCK_MODES, docked_cost: float = PATHS_DOCKED_COST_A,
               dock_score_weight: float = PATHS_DOCK_SCORE_WEIGHT,
               step_limit: float = PATHS_STEP_LIMIT_A, apart: float = PATHS_APART_A, keep: int = PATHS_KEEP,
               threads: int = 8, msa_server: bool = False, stop_after: str | None = None,
               extra: tuple[str, ...] = (), predict_fn=predict, dock_fn=None, rebuild_fn=rebuild) -> dict:
    """Write ``result.json``, one ``candidates.tsv`` per state and one directory per path into ``out_dir``.

    ``stop_after`` is ``prepare`` (inputs), ``predict`` (Boltz-2) or None. Finished parts are not computed again."""
    import yaml

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("give at least one seed, each of them once")
    if stop_after not in (None, "prepare", "predict"):
        raise ValueError("stop_after is prepare or predict")
    cache, out_dir = Path(cache).expanduser(), Path(out_dir).absolute()
    if not (cache / "mols").is_dir():
        raise RuntimeError(f"{cache}/mols, the molecule dictionary of Boltz-2, is missing; run boltz once or set --cache")
    path = ReactionPath(load_definition(config), cache / "mols")
    documents = {}
    for name, rx in path.states.items():
        document = out_dir / name / f"{re.sub(r'[^A-Za-z0-9-]+', '-', rx.case)}.yaml"
        text = yaml.safe_dump(boltz_input(rx, restrained=True, msa_server=msa_server), sort_keys=False)
        if document.exists() and document.read_text() != text:
            raise ValueError(f"{document} belongs to another definition; use another output directory")
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(text)
        documents[name] = document
    kept, settings = out_dir / "settings.json", {"case": path.case, "boltz_arguments": list(extra)}
    if kept.exists() and json.loads(kept.read_text()) != settings:
        raise ValueError(f"{kept} has other settings for the models in this directory; use another output directory")
    kept.write_text(json.dumps(settings) + "\n")
    _remove_results(out_dir)
    result = {"case": path.case, "status": "prepared", "states": {}, "paths": [], "warnings": list(path.warnings),
              "settings": {"seeds": list(seeds), "dock_seeds": dock_seeds, "dock_modes": dock_modes,
                           "docked_cost_A": docked_cost, "dock_score_weight": dock_score_weight,
                           "step_limit_A": step_limit, "apart_A": apart, "keep": keep},
              "note": NOTE}
    for name, rx in path.states.items():
        if rx.face_undecided:
            result["warnings"].append(f"{name}: no face could be derived from stereo.product_smiles, so the side of the "
                                      "attack is not checked")
    if stop_after == "prepare":
        return _save(result, out_dir)
    python = boltz_python(python)
    extra = (*(("--use_msa_server",) if msa_server else ()), *extra)
    models = {name: [predict_fn(documents[name], out_dir / name / f"seed{s}", s, 1, python=python, cache=cache,
                                restrained=True, extra=extra)[0] for s in seeds] for name in path.states}
    result["status"] = "predicted"
    if stop_after == "predict":
        return _save(result, out_dir)
    states = {name: _State(name, rx, models[name], seeds, out_dir / name, dock_seeds, dock_modes, threads, dock_fn)
              for name, rx in path.states.items()}
    frame = _Frame(list(states.values()))
    for s in states.values():
        s.place(frame)
    if path.large_motion:
        result["status"] = "candidates"
        result["warnings"].append("large_motion is set, so no path was chosen; every state has its own candidates")
        for s in states.values():
            written = s.write_places(out_dir / f"places_{s.name}", apart, keep)
            result["states"][s.name] = {**s.summary(), "written": written}
            result["warnings"] += s.notes
            s.write_table()
        return _save(result, out_dir)
    chosen = _choose(path, states, out_dir, docked_cost, dock_score_weight, step_limit, apart, keep)
    if not chosen and any(s.ready() for s in states.values()):
        reason, added = _reason(path, states, step_limit), rebuild_fn(path, states, frame, step_limit, threads)
        if added:
            chosen = _choose(path, states, out_dir, docked_cost, dock_score_weight, step_limit, apart, keep)
        if chosen:
            result["warnings"].append(f"{reason}. The candidates of {', '.join(added)} were built again like those of the "
                                      "neighbouring state (source: rebuilt), so a small shift is no evidence for them")
    for s in states.values():                    # after the choice, which can still drop candidates
        s.write_table()
        result["states"][s.name] = s.summary()
        result["warnings"] += s.notes
    result["paths"] = chosen
    result["status"] = "found" if chosen else "no_path"
    if not chosen:
        result["reason"] = _reason(path, states, step_limit)
    return _save(result, out_dir)


def _save(result: dict, out_dir: Path) -> dict:
    (out_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _remove_results(out_dir: Path) -> None:
    """Remove the result of an earlier run, file by file: the directory may hold other files of the user."""
    for name in ("result.json", "paths.tsv"):
        (out_dir / name).unlink(missing_ok=True)
    for folder in out_dir.iterdir():
        if folder.is_dir() and re.fullmatch(r"path\d+|places_[A-Za-z0-9]+", folder.name):
            for f in folder.iterdir():
                if f.is_file() and re.fullmatch(r"complex_[A-Za-z0-9]+(_\d+)?\.pdb|components\.json", f.name):
                    f.unlink()
            if not any(folder.iterdir()):
                folder.rmdir()


class _State:
    """The candidates of one state: models of Boltz-2, and poses docked into each of them."""

    def __init__(self, name, rx: Reaction, models, seeds, folder: Path, dock_seeds, dock_modes, threads, dock_fn):
        from ..docking import pull

        self.name, self.rx, self.folder = name, rx, folder
        self.models = [read_model(m) for m in models]
        self.files = [str(m) for m in models]
        self.whole = rx.fit_names(self.models)     # a distorted model is neither a candidate nor a receptor
        self.confidence = [_confidence(m) for m in models]
        self.rows: list[dict] = []
        self.notes = [f"{name}: the model of seed {s} has a distorted ligand and was not used"     # for the warnings
                      for s, w in zip(seeds, self.whole) if not w]
        self.own, self.lig = rx.ligand_chain[rx.substrate], rx.ligands[rx.substrate]
        for k, m in enumerate(self.models):
            self._add(k, m[self.own][0][1], "boltz", seeds[k], self.confidence[k])
            row = self.rows[-1]
            if self.whole[k] and row["receptor_clashes"] and not row["receptor_severe_clashes"]:
                self.notes.append(
                    f"{name}: non-substrate ligand in seed {seeds[k]} is {row['receptor_closest_A']:.2f} A from the "
                    f"receptor (< {COFOLD_CLASH_A} A, >= {COFOLD_RECEPTOR_CLASH_A} A); kept with warning"
                )
        self.docked = []
        run = dock_fn or pull.dock
        for k, m in self.receptors():
            poses = run(rx, m, folder / f"dock{k}", seeds=[100 * k + 42 + i for i in range(dock_seeds)], modes=dock_modes,
                        exhaustiveness=8, threads=threads)
            for p in poses:
                self._add(k, p["xyz"], "pulled" if p["pull"] else "docked", p["seed"], p["score"], p)
        fine = [r for r in self.rows if r["ok"] and r["source"] == "pulled"]
        if fine and dock_fn is None:             # the score of the search holds the attraction
            kept = folder / "scores.json"
            known = json.loads(kept.read_text()) if kept.exists() else {}
            with ThreadPoolExecutor(max(1, threads)) as pool:
                key = {r["id"]: _pose_key(r) for r in fine}
                missing = [r for r in fine if key[r["id"]] not in known]
                for r, v in zip(missing, pool.map(lambda r: pull.plain_score(folder / f"dock{r['model']}", r["pose"]), missing)):
                    known[key[r["id"]]] = v
            kept.write_text(json.dumps(known))
            for r in fine:
                r["score"] = known[key[r["id"]]]

    def _add(self, k: int, xyz: dict, source: str, seed: int, score: float, pose: dict | None = None) -> None:
        model = self.with_substrate(k, xyz)
        row = {"id": len(self.rows), "source": source, "model": k, "seed": seed, "score": score, "xyz": xyz, "pose": pose,
               **self.rx.check(model), "bond_ok": self._bonds(model)}
        row["ok"] = row["ok"] and row["bond_ok"] and self.whole[k]
        self.rows.append(row)

    def receptors(self) -> list[tuple[int, dict]]:
        return [(k, m) for k, m in enumerate(self.models) if self.whole[k]]

    def most_confident(self) -> dict:
        return max(self.receptors(), key=lambda r: self.confidence[r[0]])[1]

    def with_substrate(self, k: int, xyz: dict) -> dict:
        name, _, elements = self.models[k][self.own][0]
        return {**self.models[k], self.own: [(name, xyz, elements)]}

    def _bonds(self, model: dict) -> bool:
        """The bonds to the protein that the state has are formed, and a bonded substrate does not overlap the rest of
        the protein (`Reaction.clashes` counts it as a part of the protein)."""
        for a, b in self.rx.bonds:
            (c, i, n), (d, j, m) = self.rx.atom(a), self.rx.atom(b)
            if np.linalg.norm(model[c][i - 1][1][n] - model[d][j - 1][1][m]) > _BOND_STRETCH * self.rx.bond_length(a, b):
                return False
            if self.own == c and self._overlaps(model, n, d, j, m):
                return False
        return True

    def _overlaps(self, model: dict, bonded: str, chain: str, place: int, anchor: str) -> bool:
        """A bonded substrate (atom ``bonded`` on atom ``anchor``) is closer to its protein than bonds explain."""
        at = self.lig.names.index(bonded)
        beside = {self.lig.names[a.GetIdx()] for a in self.lig.mol.GetAtomWithIdx(at).GetNeighbors()}
        root = model[chain][place - 1][1][anchor]
        for q, (_, xyz, elements) in enumerate(model[chain], 1):
            for name, p in xyz.items():
                if elements[name] in ("H", "D"):
                    continue
                here, step = q == place, float(np.linalg.norm(p - root))
                for own, x in model[self.own][0][1].items():
                    near = here and (name == anchor and own in beside | {bonded} or step < 2.0 and own == bonded)
                    if not near and np.linalg.norm(p - x) < COFOLD_CLASH_A:
                        return True
        return False

    def ready(self) -> list[dict]:
        return [r for r in self.rows if r["ok"]]

    def numbers(self) -> list[str]:
        return list(self.lig.numbers)

    def atoms(self, xyz: dict) -> np.ndarray:
        return np.array([xyz[self.lig.numbers[n]] for n in self.numbers()])

    def symmetry(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
        """(backbone exchanges, disjoint local equivalent-atom groups), both as positions in `numbers`."""
        full, groups = self.rx._substrate_symmetry()
        full = [m for m in full if _same_hand(self.lig.mol, m)]
        at = {self.lig.names.index(self.lig.numbers[n]): k for k, n in enumerate(self.numbers())}
        order = sorted(at, key=at.get)
        full_pos = list(dict.fromkeys(tuple(at[m[i]] for i in order) for m in full))
        groups_pos = [tuple(at[i] for i in g if i in at) for g in groups]
        groups_pos = [g for g in groups_pos if len(g) > 1]
        return full_pos, groups_pos

    def exchanges(self) -> list[tuple[int, ...]]:
        """The exchanges of equal atoms, as positions in `numbers`."""
        full, groups = self.rx._substrate_symmetry()
        full = [m for m in full if _same_hand(self.lig.mol, m)]
        at = {self.lig.names.index(self.lig.numbers[n]): k for k, n in enumerate(self.numbers())}
        out = []
        for m in full:
            for turn in itertools.product(*(itertools.permutations(g) for g in groups)):
                q = list(m)
                for g, t in zip(groups, turn):
                    for i, j in zip(g, t):
                        q[i] = m[j]
                out.append(tuple(at[q[i]] for i in sorted(at, key=at.get)))
                if len(out) == 5000:
                    note = (f"{self.name}: the substrate has more than 5000 exchanges of equal atoms, and only these were "
                            "compared, so a shift can be too large and the choice is not exact")
                    if note not in self.notes:
                        self.notes.append(note)
                    return list(dict.fromkeys(out))
        return list(dict.fromkeys(out))

    def place(self, frame: "_Frame") -> None:
        """Move every candidate that can react into the common frame, with the chains in the order that fits it."""
        for r in self.ready():
            if "place" in r:
                continue
            model = self.with_substrate(r["model"], r["xyz"])
            r["chains"], r["turn"], r["shift"] = frame.fit(self.rx, model, self.atoms(r["xyz"]))
            r["place"] = self.atoms(r["xyz"]) @ r["turn"].T + r["shift"]

    def layer(self, rows: list[dict], docked_cost: float, dock_score_weight: float = 0.0) -> Layer:
        n = len(self.numbers())
        costs = np.zeros(len(rows), float)
        dock_idx = [k for k, r in enumerate(rows) if r["source"] in ("docked", "pulled")]
        if dock_idx:
            scores = np.array([float(rows[k]["score"]) for k in dock_idx], float)
            best = float(scores.min())
            for k, s in zip(dock_idx, scores):
                costs[k] = docked_cost + dock_score_weight * max(0.0, s - best)
        for k, r in enumerate(rows):
            if r["source"] not in ("boltz", "docked", "pulled"):
                costs[k] = docked_cost
        same, groups = self.symmetry()
        return Layer(self.numbers(), np.array([r["place"] for r in rows]).reshape(-1, n, 3), same, costs, groups)

    def write(self, r: dict, pdb: Path) -> dict:
        """The complex of a candidate in the common frame."""
        model = {c: [(name, {a: x @ r["turn"].T + r["shift"] for a, x in xyz.items()}, elements)
                     for name, xyz, elements in residues]
                 for c, residues in self.with_substrate(r["model"], r["xyz"]).items()}
        return write_model(self.rx, model, r["chains"], pdb, f"{self.files[r['model']]}, candidate {r['id']}")

    def write_places(self, folder: Path, apart: float, keep: int) -> list[dict]:
        """The best candidate of each place: models of Boltz-2 by confidence, then docked poses by score."""
        folder.mkdir(exist_ok=True)
        rows = sorted(self.ready(), key=lambda r: (r["source"] != "boltz", -r["score"] if r["source"] == "boltz" else r["score"]))
        same, groups = self.symmetry()
        nums = self.numbers()
        identity, out = [tuple(range(len(nums)))], []
        for r in rows:
            if len(out) < keep and all(
                factored_pair_shift(r["place"][None], o["place"][None], nums, nums, identity, [], same, groups)[0, 0] >= apart
                for o in out
            ):
                pdb = folder / f"complex_{self.name}_{len(out) + 1}.pdb"
                if self.holds_its_molecules(r, self.write(r, pdb)):
                    out.append(r)
                else:
                    pdb.unlink()
        return [{"id": r["id"], "source": r["source"], "pdb": str(folder / f"complex_{self.name}_{k}.pdb")} for k, r in enumerate(out, 1)]

    def holds_its_molecules(self, r: dict, made: dict) -> bool:
        """The molecules of a written complex are those of the definition; if not, the candidate is dropped."""
        wrong = {c["residue"]: sorted(c["failed"]) for c in made["checks"] if set(c["failed"]) - {"clash"}}
        if wrong:
            r.update(ok=False, wrong_molecules=wrong)
            log.warning("state %s: candidate %d is left out, wrong molecules: %s", self.name, r["id"], wrong)
        return not wrong

    def summary(self) -> dict:
        count = {s: [sum(r["source"] == s for r in self.rows), sum(r["source"] == s for r in self.ready())]
                 for s in ("boltz", "docked", "pulled", "rebuilt")}
        return {"models": self.files, "candidates": {s: n for s, (n, _) in count.items()},
                "ready": {s: n for s, (_, n) in count.items()}, "table": str(self.folder / "candidates.tsv")}

    def write_table(self) -> None:
        lines = ["\t".join(_COLUMNS)]
        for r in self.rows:
            lines.append("\t".join(str(int(r[c]) if isinstance(r[c], (bool, np.bool_)) else
                                       ",".join(r[c]) if isinstance(r[c], list) else r[c]) for c in _COLUMNS))
        (self.folder / "candidates.tsv").write_text("\n".join(lines) + "\n")


def _pose_key(r: dict) -> str:
    """A pose by its receptor and coordinates, so that a score is never taken for another pose."""
    return hashlib.sha256(json.dumps([r["model"], r["pose"]["coordinates"]]).encode()).hexdigest()[:20]


def _same_hand(mol, exchange: list[int]) -> bool:
    """False if the exchange turns a stereocentre into its mirror image (the two sides of tropinone are not equal), a
    double bond from E to Z, or one isotope into another."""
    from rdkit import Chem

    def side(b) -> int:
        return {Chem.BondStereo.STEREOE: -1, Chem.BondStereo.STEREOTRANS: -1, Chem.BondStereo.STEREOZ: 1,
                Chem.BondStereo.STEREOCIS: 1}.get(b.GetStereo(), 0)
    if any(a.GetIsotope() != mol.GetAtomWithIdx(exchange[a.GetIdx()]).GetIsotope() for a in mol.GetAtoms()):
        return False
    for b in mol.GetBonds():
        other = mol.GetBondBetweenAtoms(exchange[b.GetBeginAtomIdx()], exchange[b.GetEndAtomIdx()])
        if side(b) and side(other):
            moved, given = {exchange[i] for i in b.GetStereoAtoms()}, set(other.GetStereoAtoms())
            if side(b) != side(other) * (-1) ** len(moved - given):
                return False

    def sense(i: int, order: list[int]) -> int:
        a = mol.GetAtomWithIdx(i)
        given = [b.GetOtherAtomIdx(i) for b in a.GetBonds()]
        swaps = sum(order.index(p) > order.index(q) for p, q in itertools.combinations(given, 2))
        return (1 if a.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW else -1) * (-1) ** swaps
    for a in mol.GetAtoms():
        i, near = a.GetIdx(), [n.GetIdx() for n in a.GetNeighbors()]
        other = mol.GetAtomWithIdx(exchange[i])
        if Chem.ChiralType.CHI_UNSPECIFIED in (a.GetChiralTag(), other.GetChiralTag()):
            continue
        if sense(i, near) != sense(exchange[i], [exchange[n] for n in near]):
            return False
    return True


class _Frame:
    """The pocket of the most confident model of the first state, onto which all candidates are fitted."""

    def __init__(self, states: list[_State]):
        first = states[0]
        self.model = first.most_confident()
        self.keys = list(first.rx.proteins)
        substrate = first.atoms(self.model[first.own][0][1])
        self.centre = substrate.mean(0)
        scored = first.rx._chain_orders_scored(self.model)
        least = min(r[0] for r in scored)
        tied = [(r[1], r[3]) for r in scored if r[0] == least]
        if len(tied) == 1 or len(states) == 1:
            self.chains = tied[0][1]
        else:
            # Among equal-chain assignments tied on missed conditions, pick the one whose site agrees across states
            best_choice = None
            for idx, (dist_sum, cand_chains) in enumerate(tied):
                self.chains = cand_chains
                self.near = {key: set() for key in self.keys}
                self._add(self.model, self.chains, substrate)
                away_sum = 0.0
                for s in states[1:]:
                    m = s.most_confident()
                    x = s.atoms(m[s.own][0][1])
                    _, turn, shift = self.fit(s.rx, m, x)
                    away_sum += float(np.linalg.norm(x.mean(0) @ turn.T + shift - self.centre))
                key_val = (round(away_sum, 3), dist_sum, idx)
                if best_choice is None or key_val < best_choice[0]:
                    best_choice = (key_val, cand_chains)
            self.chains = best_choice[1]
        self.near = {key: set() for key in self.keys}
        self._add(self.model, self.chains, substrate)
        for s in states[1:]:                       # residues around the substrate in any state
            m = s.most_confident()
            x = s.atoms(m[s.own][0][1])
            self._add(m, self.fit(s.rx, m, x)[0], x)

    def _add(self, model: dict, chains: dict[str, str], substrate: np.ndarray) -> None:
        for key in self.keys:
            d = np.linalg.norm(_alphas(model, chains[key])[:, None] - substrate[None], axis=2).min(1)
            self.near[key] |= set(np.flatnonzero(d < _POCKET_A).tolist())

    def _pocket(self, model: dict, chains: dict[str, str]) -> np.ndarray:
        """CA atoms of the pocket, or of the whole protein if the pocket has fewer than four."""
        every = sum(map(len, self.near.values())) < 4
        return np.vstack([_alphas(model, chains[key])[slice(None) if every else sorted(self.near[key])] for key in self.keys])

    def fit(self, rx: Reaction, model: dict, substrate: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
        """Chain order, rotation and shift. Among orders that meet the conditions equally well, the one that puts the
        substrate into the same copy of the site."""
        rows, goal = rx.chain_orders(model), self._pocket(self.model, self.chains)
        least, found = min(r[0] for r in rows), []
        for missed, _, chains in rows:
            if missed == least:
                p, q = self._pocket(model, chains), goal
                if not _fixed(p, q):               # too few atoms in the pocket: the whole protein
                    p, q = (np.vstack([_alphas(m, c[key]) for key in self.keys]) for m, c in ((model, chains), (self.model, self.chains)))
                    if not _fixed(p, q):
                        raise RuntimeError("two models share fewer than three CA atoms that fix their frame")
                good = np.isfinite(p).all(1) & np.isfinite(q).all(1)
                turn, shift = _superpose(p[good], q[good])
                away = float(np.linalg.norm(substrate.mean(0) @ turn.T + shift - self.centre))
                found.append((away, len(found), chains, turn, shift))
        return min(found)[2:]


def _alphas(model: dict, chain: str) -> np.ndarray:
    return np.array([r[1].get("CA", np.full(3, np.nan)) for r in model[chain]])


def _fixed(p: np.ndarray, q: np.ndarray) -> bool:
    """Three or more common atoms that are not on one line."""
    good = np.isfinite(p).all(1) & np.isfinite(q).all(1)
    return good.sum() >= 3 and all(np.linalg.svd(x[good] - x[good].mean(0), compute_uv=False)[1] > 0.5 for x in (p, q))


def _superpose(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - a).T @ (q - b))
    r = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return r, b - r @ a


def _choose(path: ReactionPath, states: dict[str, _State], out_dir: Path, docked_cost, dock_score_weight,
            step_limit, apart, keep) -> list[dict]:
    """Choose the paths and write them. A candidate whose complex does not hold the right molecules is left out."""
    while True:
        rows = {n: s.ready() for n, s in states.items()}
        found = least_motion([states[n].layer(rows[n], docked_cost, dock_score_weight) for n in states],
                             limit=step_limit, apart=apart, keep=keep)
        _remove_results(out_dir)                   # of a choice with a candidate that was left out
        out, bad = [], False
        for k, p in enumerate(found, 1):
            folder = out_dir / f"path{k}"
            folder.mkdir(exist_ok=True)
            table, members = {}, {}
            for (n, s), i in zip(states.items(), p.members):
                r = rows[n][i]
                made = s.write(r, folder / f"complex_{n}.pdb")
                bad = not s.holds_its_molecules(r, made) or bad
                table[n] = made["components"]
                members[n] = {"id": r["id"], "source": r["source"], "score": r["score"], "geometry": r["geometry"],
                              "pdb": made["pdb"]}
            (folder / "components.json").write_text(json.dumps(table, indent=2) + "\n")
            out.append({"path": k, "total_A": round(p.total, 3), "shifts_A": {f"{a}-{b}": round(v, 3) for (a, b), v in zip(path.steps, p.shifts)},
                        "pocket_A": {f"{a}-{b}": _pocket_shift(states[a], rows[a][p.members[i]], states[b], rows[b][p.members[i + 1]])
                                     for i, (a, b) in enumerate(path.steps)}, "states": members})
            if bad:
                break
        if not bad:
            break
    lines = ["\t".join(["path", "total_A", *(f"shift_{a}_{b}_A" for a, b in path.steps),
                        *(f"side_chains_{a}_{b}_A" for a, b in path.steps), *(f"{n}_{c}" for n in states for c in ("id", "source"))])]
    for p in out:
        lines.append("\t".join(map(str, [p["path"], p["total_A"], *p["shifts_A"].values(),
                                         *(v["side_chains"] for v in p["pocket_A"].values()),
                                         *(v[c] for v in p["states"].values() for c in ("id", "source"))])))
    (out_dir / "paths.tsv").write_text("\n".join(lines) + "\n")
    return out


def _pocket_shift(s: _State, r: dict, t: _State, q: dict) -> dict:
    """RMSD (Å) of the residues around the substrate between two complexes; for information, it does not enter the choice."""
    x, side, back = r["place"], [], []
    for key in s.rx.proteins:
        a, b = s.models[r["model"]][r["chains"][key]], t.models[q["model"]][q["chains"][key]]
        for (_, u, _), (_, v, _) in zip(a, b):
            u = {n: p @ r["turn"].T + r["shift"] for n, p in u.items()}
            if min(np.linalg.norm(x - p, axis=1).min() for p in u.values()) > 5.0:
                continue
            for n in u.keys() & v.keys():
                (back if n in ("N", "CA", "C", "O") else side).append(((u[n] - v[n] @ q["turn"].T - q["shift"])**2).sum())
    return {"backbone": round(float(np.sqrt(np.mean(back))), 2) if back else None,
            "side_chains": round(float(np.sqrt(np.mean(side))), 2) if side else None}


def _reason(path: ReactionPath, states: dict[str, _State], step_limit: float) -> str:
    empty = [n for n, s in states.items() if not s.ready()]
    if empty:
        return f"no candidate of state(s) {', '.join(empty)} can react; see candidates.tsv"
    for a, b in path.steps:
        x, y = states[a].layer(states[a].ready(), 0), states[b].layer(states[b].ready(), 0)
        if not least_motion([x, y], limit=step_limit, apart=1.0, keep=1):
            best = least_motion([x, y], limit=np.inf, apart=1.0, keep=1)[0].shifts[0]
            return f"the substrate moves at least {best:.1f} A between {a} and {b}, more than the limit of {step_limit} A"
    return f"no path stays within {step_limit} A in every step"


def summary(result: dict) -> str:
    """A few lines for the terminal."""
    out = []
    for name, s in result["states"].items():
        out.append(f"{name}: {sum(s['ready'].values())} of {sum(s['candidates'].values())} candidates can react "
                   f"(Boltz-2 {s['ready']['boltz']}, docking {s['ready']['docked'] + s['ready']['pulled']}"
                   + (f", rebuilt {s['ready']['rebuilt']})" if s["candidates"]["rebuilt"] else ")"))
    for p in result["paths"]:
        out.append(f"path {p['path']}: total {p['total_A']:.2f} A; " + ", ".join(f"{k} {v:.2f} A" for k, v in p["shifts_A"].items())
                   + "; " + ", ".join(f"{n} {m['source']} {m['id']}" for n, m in p["states"].items()))
    if result["status"] == "no_path":
        out.append(f"no path: {result['reason']}")
    if result["paths"]:
        out.append("The path with the smallest motion can still have the substrate in the wrong place; compare the others.")
        out.append(result["note"])
    return "\n".join([f"{result['case']}: {result['status']}", *out, *(f"warning: {w}" for w in result["warnings"])])
