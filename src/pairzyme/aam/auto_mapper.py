"""Compare atom mappings across backends and list distinct candidates."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class BackendResult:
    mapper: str
    multi_mapped_rxn: Optional[str] = None
    alternatives: list[str] = field(default_factory=list)
    per_frag_mapped_rxn: Optional[str] = None
    multi_confidence: float = 0.0
    per_frag_confidence: float = 0.0
    self_consistent: bool = False
    consistency_diff: dict = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class AutoMapping:
    """One concrete mapping option to be tried downstream."""
    mapped_rxn: str
    bond_changes: list[dict]
    confidence: float
    source_mapper: str
    source_mode: str       # "multi" / "per-fragment"
    signature: tuple       # canonical correspondence key


@dataclass
class AutoMapResult:
    """Backend agreement and the distinct candidate correspondences."""

    mappings: list[AutoMapping]
    chosen: AutoMapping                          # primary (= top vote, backward compat)
    bond_changes: list[dict]                     # of chosen, backward compat
    mapped_rxn: str                              # of chosen, backward compat
    confidence: float                            # of chosen, backward compat
    chosen_mapper: str                           # backward compat
    chosen_mode: str
    ensemble_status: str   # "unanimous" / "majority" / "disagreement"
    n_agree: int
    n_backends_consistent: int
    warnings: list[str]
    per_backend: list[dict]


def _mapping_key(mapped_rxn: str) -> tuple:
    """Canonicalize the two labelled molecular graphs joined by atom correspondence."""
    from rdkit import Chem
    from rdkit.Chem import rdCIPLabeler

    from .bond_changes import _read_mapped_smiles
    from .mapping import atom_map_to_idx

    sides = [_read_mapped_smiles(smiles, False) for smiles in mapped_rxn.split(">>")]
    mapped = [atom_map_to_idx(mol) for mol in sides]

    # Atom and bond labels become vertex colors in an ordinary graph. Cross-side
    # edges encode the correspondence, independent of the actual map numbers.
    labels = []
    edges = []
    offsets = []
    for side, mol in enumerate(sides):
        offsets.append(len(labels))
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        rdCIPLabeler.AssignCIPLabels(mol)
        offset = offsets[-1]
        labels.extend(("atom", side, a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge(),
                       a.GetTotalNumHs(), a.GetNumRadicalElectrons(),
                       a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "")
                      for a in mol.GetAtoms())
        for bond in mol.GetBonds():
            begin = offset + bond.GetBeginAtomIdx()
            end = offset + bond.GetEndAtomIdx()
            vertex = len(labels)
            labels.append(("bond", side, str(bond.GetBondType()),
                           bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else ""))
            if bond.GetBondType() == Chem.BondType.DATIVE:
                edges.append((begin, len(labels)))
                labels.append(("donor",))
                begin = len(labels) - 1
            edges.extend(((begin, vertex), (end, vertex)))
    edges.extend((offsets[0] + mapped[0][n], offsets[1] + mapped[1][n])
                 for n in mapped[0].keys() & mapped[1].keys())

    palette = tuple(sorted(set(labels)))
    colors = {label: i for i, label in enumerate(palette, 1)}
    graph = Chem.RWMol()
    for label in labels:
        atom = Chem.Atom(0)
        atom.SetAtomMapNum(colors[label])
        graph.AddAtom(atom)
    for i, j in edges:
        graph.AddBond(i, j, Chem.BondType.SINGLE)
    return palette, Chem.MolToSmiles(graph)


def _run_one(mapper: str, reaction_smiles: str):
    try:
        if mapper == "rxnmapper":
            from .rxnmapper_wrap import map_reaction
            r = map_reaction(reaction_smiles)
            return r.mapped_rxn, r.confidence
        elif mapper == "slap":
            from slapmapper.aam import SlapAAM  # type: ignore[import-not-found]
            m = SlapAAM(binary=True)
            m.map_smiles(reaction_smiles)
            if not m.results:
                return None
            val = float(m.results[0].get("val", 0))
            return m.results[0]["smiles"], 1.0 / (1.0 + val / 10.0)
        elif mapper == "mcs":
            from .mcs_mapper import map_reaction_mcs
            r = map_reaction_mcs(reaction_smiles)
            return r.mapped_rxn, r.confidence, r.alternatives
        elif mapper == "centre":
            from .centre_subrxn import reaction_centre_subrxn
            from .rxnmapper_wrap import map_reaction
            sub = reaction_centre_subrxn(reaction_smiles)
            if sub is None:
                return None
            r = map_reaction(sub)
            # The mapping covers only the compacted neighbourhood.
            return r.mapped_rxn, r.confidence
    except Exception as exc:
        log.warning("AAM %s failed: %s", mapper, exc)
    return None


def _split_per_fragment_pairs(reaction_smiles: str) -> list[str] | None:
    from collections import Counter
    from rdkit import Chem

    if ">>" not in reaction_smiles: return None
    r_smi, p_smi = reaction_smiles.split(">>", 1)
    r_mol, p_mol = Chem.MolFromSmiles(r_smi), Chem.MolFromSmiles(p_smi)
    if r_mol is None or p_mol is None: return None
    r_frags = list(Chem.GetMolFrags(r_mol, asMols=True))
    p_frags = list(Chem.GetMolFrags(p_mol, asMols=True))
    if len(r_frags) != len(p_frags): return None

    def sig(mol):
        return tuple(sorted(Counter(a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() != "H").items()))

    p_remaining = list(range(len(p_frags)))
    pairs = []
    for ri, rf in enumerate(r_frags):
        rs = dict(sig(rf))
        best_pi, best_overlap = None, -1
        for pi in p_remaining:
            ps = dict(sig(p_frags[pi]))
            overlap = sum(min(rs.get(el, 0), ps.get(el, 0)) for el in rs)
            if overlap > best_overlap:
                best_overlap, best_pi = overlap, pi
        if best_pi is None: return None
        p_remaining.remove(best_pi)
        pairs.append((rf, p_frags[best_pi]))

    return [f"{Chem.MolToSmiles(r)}>>{Chem.MolToSmiles(p)}" for r, p in pairs]


def _run_per_fragment(mapper: str, reaction_smiles: str):
    """Run mapper on each fragment pair, combine results back."""
    pair_rxns = _split_per_fragment_pairs(reaction_smiles)
    if not pair_rxns: return None
    out_pairs = []
    conf_avg = 0.0
    for pr in pair_rxns:
        out = _run_one(mapper, pr)
        if out is None: return None
        out_pairs.append(out[:2])
        conf_avg += out[1]
    conf_avg /= max(1, len(out_pairs))
    # Concatenate: R1.R2>>P1.P2 — note map_nums may collide between fragments
    # Re-offset map_nums: shift each subsequent fragment's by max of previous
    from rdkit import Chem
    cum_offset = 0
    r_parts, p_parts = [], []
    for mr, _ in out_pairs:
        r_smi, p_smi = mr.split(">>", 1)
        r_mol = Chem.MolFromSmiles(r_smi)
        p_mol = Chem.MolFromSmiles(p_smi)
        if r_mol is None or p_mol is None: return None
        # Shift map nums
        max_local = 0
        for a in list(r_mol.GetAtoms()) + list(p_mol.GetAtoms()):
            m = a.GetAtomMapNum()
            if m > 0:
                a.SetAtomMapNum(m + cum_offset)
                max_local = max(max_local, m)
        cum_offset += max_local
        r_parts.append(Chem.MolToSmiles(r_mol))
        p_parts.append(Chem.MolToSmiles(p_mol))
    combined = ".".join(r_parts) + ">>" + ".".join(p_parts)
    return combined, conf_avg


def map_reaction_auto(
    reaction_smiles: str,
    *,
    mappers: tuple[str, ...] = ("rxnmapper", "slap", "mcs"),
) -> AutoMapResult:
    """Vote on full-reaction mappings and include other distinct candidates."""
    from .bond_changes import extract_bond_changes

    per_backend = []
    votes = defaultdict(list)
    candidates = {}
    keys = {}

    def candidate(rx, br, mode, confidence):
        signature = _mapping_key(rx)
        if signature not in candidates:
            bonds = [{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind}
                     for b in extract_bond_changes(rx)]
            candidates[signature] = AutoMapping(rx, bonds, confidence, br.mapper, mode, signature)
        return signature

    for mp in mappers:
        br = BackendResult(mapper=mp)
        per_backend.append(br)
        multi = per_frag = None
        try:
            result = _run_one(mp, reaction_smiles)
            if result:
                br.multi_mapped_rxn, br.multi_confidence = result[:2]
                multi = candidate(br.multi_mapped_rxn, br, "multi", br.multi_confidence)
                votes[multi].append(br)
                br.alternatives = result[2] if len(result) > 2 else []
                for rx in br.alternatives:
                    candidate(rx, br, "alternative", br.multi_confidence)
        except Exception as exc:
            br.error = f"full reaction mapping failed: {exc}"

        try:
            result = _run_per_fragment(mp, reaction_smiles)
            if result:
                br.per_frag_mapped_rxn, br.per_frag_confidence = result
                per_frag = candidate(br.per_frag_mapped_rxn, br, "per-fragment", br.per_frag_confidence)
        except Exception as exc:
            br.error = f"{br.error or ''} Fragment mapping failed: {exc}".strip()

        keys[mp] = multi, per_frag
        br.self_consistent = multi is not None and multi == per_frag
        br.consistency_diff = {"multi_signature": multi, "per_frag_signature": per_frag}

    if not votes:
        raise RuntimeError("auto-mapper: all backends failed")

    top_sig = max(votes, key=lambda sig: len(votes[sig]))
    top_n = len(votes[top_sig])
    total_voted = sum(map(len, votes.values()))
    warnings_list = []
    if top_n == len(per_backend):
        ensemble_status = "unanimous"
    elif top_n >= 2:
        ensemble_status = "majority"
        warnings_list.append(f"{top_n}/{total_voted} backends agree. Inspect the other mappings.")
    else:
        ensemble_status = "disagreement"
        warnings_list.append(f"No consensus across {total_voted} backends. Inspect the mappings.")

    for br in per_backend:
        if br.multi_mapped_rxn and not br.self_consistent:
            warnings_list.append(f"{br.mapper}: fragment mapping did not confirm the full reaction mapping")

    priority = {"mcs": 3, "slap": 2, "rxnmapper": 1}
    for sig, backends in votes.items():
        rep = max(backends, key=lambda br: (br.self_consistent, priority.get(br.mapper, 0)))
        rx = rep.multi_mapped_rxn
        bonds = [{"map_i": b.map_i, "map_j": b.map_j, "kind": b.kind}
                 for b in extract_bond_changes(rx)]
        candidates[sig] = AutoMapping(rx, bonds, rep.multi_confidence, rep.mapper, "multi", sig)
    chosen = candidates[top_sig]
    signatures = [top_sig, *sorted((sig for sig in candidates if sig != top_sig),
                                  key=lambda sig: -len(votes.get(sig, ())))]
    return AutoMapResult(
        mappings=[candidates[sig] for sig in signatures],
        chosen=chosen,
        mapped_rxn=chosen.mapped_rxn,
        bond_changes=chosen.bond_changes,
        confidence=chosen.confidence,
        chosen_mapper=chosen.source_mapper,
        chosen_mode=chosen.source_mode,
        ensemble_status=ensemble_status,
        n_agree=top_n,
        n_backends_consistent=sum(br.self_consistent for br in per_backend),
        warnings=warnings_list,
        per_backend=[
            {
                "mapper": br.mapper,
                "multi_signature": keys[br.mapper][0],
                "per_frag_signature": keys[br.mapper][1],
                "self_consistent": br.self_consistent,
                "consistency_diff": br.consistency_diff,
                "multi_mapped_rxn": br.multi_mapped_rxn,
                "per_frag_mapped_rxn": br.per_frag_mapped_rxn,
                "multi_confidence": br.multi_confidence,
                "error": br.error,
            }
            for br in per_backend
        ],
    )
