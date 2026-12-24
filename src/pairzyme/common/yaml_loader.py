"""Read the YAML of ``pairzyme predict`` and ``pairzyme build``.

For ``predict``::

    backend: af3 | boltz
    case: <str>
    protein_fasta: <path>
    ligand_entities:
      <name>:
        sdf: <path>     # or
        ccd: <code>
    state_composition:
      <state>: [<entity_name>, ...]
    seeds: [<int>, ...]
    protein_templates:
      - path: <path>
        chain_id: [<chain>, ...]
        template_id: [<chain>, ...]
        boltz_extra: { force: bool, threshold: float }
    predict:
      restraints:
        <state>: <path>     # state -> restraints.json
    af3 / boltz:
      <settings of the backend>

For ``build``::

    case: <str>
    receptor: <path>                  # one for all states, or
    receptors: {<state>: <path>}      # one per state, superposed, or
    receptors_pool: [<path>, ...]     # several, of which the best is used
    pocket_json: <path>               # or pocket_center and pocket_size
    states:
      <state>: <path>                 # SDF of the reacting molecule, or a list with every molecule:
                                      # <path>, receptor:<chain>:<resseq>, or
                                      # {sdf: <path>, residue: <chain>:<resseq>, resname: <name>}
    maps:
      - sides: [<state_a>, <state_b>]
        path: <path>                  # written by `pairzyme map`
    coupled: {...}                    # settings of the docking, see docs/docking.md

Paths are relative to the YAML file.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import TypedDict

from .run_inputs import LigandEntity, RunInputs, TemplateSpec

log = logging.getLogger(__name__)


_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {
        "backend",
        "case",
        "protein_fasta",
        "ligand_entities",
        "state_composition",
        "seeds",
        "protein_templates",
        "predict",
        "af3",
        "boltz",
        "receptor",
        "receptors",
        "receptors_pool",
        "pocket_json",
        "pocket_center",
        "pocket_size",
        "states",
        "maps",
        "coupled",
    }
)


class LoadedConfig(TypedDict, total=False):
    backend: str
    case: str
    inputs: RunInputs | None   # None when the YAML only builds from a prepared receptor
    cfg: dict
    yaml_path: Path
    raw: dict
    coupled: dict | None


def load_config(
    yaml_path: Path,
    *,
    cli_restraints: dict[str, Path] | None = None,
) -> LoadedConfig:
    """Read ``yaml_path`` and return (backend, RunInputs, backend cfg, raw dict).

    ``cli_restraints`` (from ``--restraints STATE=PATH``) takes precedence over
    yaml ``predict.restraints`` per state (per-state replacement, not merge).
    Paths are resolved relative to ``yaml_path``'s parent.
    """
    import yaml

    raw = yaml.safe_load(yaml_path.read_text()) or {}
    base = yaml_path.parent

    coupled = _parse_coupled_block(raw, base)
    case = str(raw.get("case", "")).strip()
    prediction = ("backend", "protein_fasta", "ligand_entities", "state_composition", "seeds")
    if coupled and any(coupled.get(k) for k in ("receptor", "receptors", "receptors_pool")) \
            and not any(raw.get(k) for k in prediction):
        # `build` from a prepared receptor: nothing is predicted
        if not case:
            raise ValueError("yaml `case:` must be non-empty")
        _warn_unknown(raw, yaml_path)
        return {"backend": "", "case": case, "inputs": None, "cfg": {}, "yaml_path": yaml_path,
                "raw": raw, "coupled": coupled}

    backend = str(raw.get("backend", "")).strip()
    if backend not in ("af3", "boltz"):
        raise ValueError(
            f"yaml `backend:` must be one of af3|boltz, got {backend!r}"
        )

    protein_fasta = _resolve(raw.get("protein_fasta"), base)
    seeds = list(raw.get("seeds") or [])
    if not isinstance(seeds, list) or not all(isinstance(s, int) for s in seeds):
        raise ValueError("yaml `seeds:` must be a list of int")

    ligand_entities = _parse_ligand_entities(raw.get("ligand_entities") or {}, base)
    state_composition = {
        str(state): [str(n) for n in (entries or [])]
        for state, entries in (raw.get("state_composition") or {}).items()
    }
    protein_templates = _parse_templates(raw.get("protein_templates") or [], base)

    yaml_restraints = (raw.get("predict") or {}).get("restraints") or {}
    yaml_restraints = {
        str(s): _resolve(p, base) for s, p in yaml_restraints.items()
    }
    if cli_restraints:
        yaml_restraints.update(cli_restraints)
    restraints = yaml_restraints or None

    inputs = RunInputs(
        case=case,
        protein_fasta=protein_fasta,
        ligand_entities=ligand_entities,
        state_composition=state_composition,
        seeds=seeds,
        protein_templates=protein_templates,
        restraints=restraints,
    )
    cfg = dict(raw.get(backend) or {})

    _warn_unknown(raw, yaml_path)

    return {
        "backend": backend,
        "case": case,
        "inputs": inputs,
        "cfg": cfg,
        "yaml_path": yaml_path,
        "raw": raw,
        "coupled": coupled,
    }


def _warn_unknown(raw: dict, yaml_path: Path) -> None:
    unknown = sorted(set(raw) - _KNOWN_TOP_LEVEL_KEYS)
    if unknown:
        log.warning(
            "load_config(%s): ignoring %d unknown top-level key(s): %s. "
            "Typo? Known keys: %s",
            yaml_path,
            len(unknown),
            unknown,
            sorted(_KNOWN_TOP_LEVEL_KEYS),
        )


def _parse_coupled_block(raw: dict, base: Path) -> dict | None:
    """The keys of ``build`` as one dict, or ``None`` if the YAML has none of them.

    ``receptor`` (single path) and ``receptors`` (per-state map) are mutually
    exclusive — having both set is a config bug and raises ``ValueError``.
    """
    receptor = raw.get("receptor")
    receptors = raw.get("receptors")
    receptors_pool = raw.get("receptors_pool")
    pocket_json = raw.get("pocket_json")
    pocket_center = raw.get("pocket_center")
    pocket_size = raw.get("pocket_size")
    states = raw.get("states")
    maps = raw.get("maps")
    coupled_opts = raw.get("coupled")

    if all(
        x is None
        for x in (
            receptor,
            receptors,
            receptors_pool,
            pocket_json,
            pocket_center,
            pocket_size,
            states,
            maps,
            coupled_opts,
        )
    ):
        return None

    if receptor is not None and receptors is not None:
        raise ValueError(
            "yaml `receptor:` (shared mode) and `receptors:` (state-specific mode) "
            "are mutually exclusive. Pick exactly one."
        )

    out: dict = {}
    if receptor is not None:
        out["receptor"] = _resolve(receptor, base)
    if receptors is not None:
        out["receptors"] = {
            str(state): _resolve(p, base) for state, p in receptors.items()
        }
    if receptors_pool is not None:
        out["receptors_pool"] = [_resolve(p, base) for p in receptors_pool]
    if pocket_json is not None:
        out["pocket_json"] = _resolve(pocket_json, base)
    if pocket_center is not None:
        out["pocket_center"] = [float(v) for v in pocket_center]
    if pocket_size is not None:
        out["pocket_size"] = [float(v) for v in pocket_size]
    if states is not None:
        # A list names every molecule of the state (docking/assembly.py).
        from ..docking.assembly import parse_entry

        resolved_states: dict[str, object] = {}
        for s, p in states.items():
            key = str(s)
            if isinstance(p, list):
                resolved_states[key] = [parse_entry(item, base) for item in p]
            else:
                resolved_states[key] = _resolve(p, base)
        out["states"] = resolved_states
    if maps is not None:
        out["maps"] = [_parse_map_entry(m, base) for m in maps]
    if coupled_opts is not None:
        if not isinstance(coupled_opts, dict):
            raise ValueError(
                f"yaml `coupled:` must be a mapping, got {type(coupled_opts).__name__}"
            )
        out["options"] = _resolve_option_paths(coupled_opts, base)
    return out


def _resolve_option_paths(options: dict, base: Path) -> dict:
    """The ``coupled:`` block with the paths inside it taken from the place of the YAML."""
    out = copy.deepcopy(options)
    for state, paths in (out.get("byproducts") or {}).items():
        out["byproducts"][state] = [str(_resolve(p, base)) for p in (paths or [])]
    for entry in (out.get("cofactor_from_pdb") or {}).values():
        entry["pdb"] = str(_resolve(entry.get("pdb"), base))
    bridge = out.get("bridge_dock") or {}
    for block in [bridge, *(v for v in bridge.values() if isinstance(v, dict))]:
        if block.get("cofactor_sdf"):
            block["cofactor_sdf"] = str(_resolve(block["cofactor_sdf"], base))
    return out


def absolute_build_config(raw: dict, base: Path) -> dict:
    """A build YAML with absolute paths, so that a copy of it works in another directory."""
    out = copy.deepcopy(raw)
    for key in ("protein_fasta", "receptor", "pocket_json"):
        if out.get(key):
            out[key] = str(_resolve(out[key], base).resolve())
    for state, path in (out.get("receptors") or {}).items():
        out["receptors"][state] = str(_resolve(path, base).resolve())
    if out.get("receptors_pool"):
        out["receptors_pool"] = [str(_resolve(p, base).resolve()) for p in out["receptors_pool"]]

    def entry(value):
        if isinstance(value, dict):
            return {**value, "sdf": entry(value["sdf"])} if value.get("sdf") else value
        return value if str(value).startswith("receptor:") else str(_resolve(value, base).resolve())
    for state, value in (out.get("states") or {}).items():
        out["states"][state] = [entry(v) for v in value] if isinstance(value, list) else entry(value)
    for item in out.get("maps") or []:
        item["path"] = str(_resolve(item["path"], base).resolve())
    for item in out.get("protein_templates") or []:
        item["path"] = str(_resolve(item["path"], base).resolve())
    for item in (out.get("ligand_entities") or {}).values():
        if item and item.get("sdf"):
            item["sdf"] = str(_resolve(item["sdf"], base).resolve())
    if isinstance(out.get("coupled"), dict):
        out["coupled"] = _resolve_option_paths(out["coupled"], base.resolve())
    return out


def _parse_map_entry(entry: dict | None, base: Path) -> dict:
    entry = entry or {}
    sides = entry.get("sides") or []
    path = entry.get("path")
    if path is None:
        raise ValueError(f"yaml `maps:` entry needs a `path:` key (got {entry!r})")
    return {
        "sides": [str(s) for s in sides],
        "path": _resolve(path, base),
    }


def _resolve(p: object, base: Path) -> Path:
    if p is None:
        raise ValueError("missing required path field")
    pp = Path(str(p))
    return pp if pp.is_absolute() else (base / pp)


def _parse_ligand_entities(
    block: dict, base: Path
) -> dict[str, LigandEntity]:
    out: dict[str, LigandEntity] = {}
    for name, body in block.items():
        body = body or {}
        sdf = body.get("sdf")
        ccd = body.get("ccd")
        out[str(name)] = LigandEntity(
            name=str(name),
            sdf=_resolve(sdf, base) if sdf is not None else None,
            ccd=str(ccd) if ccd is not None else None,
        )
    return out


def _parse_templates(block: list, base: Path) -> list[TemplateSpec]:
    out: list[TemplateSpec] = []
    for entry in block:
        entry = entry or {}
        path = _resolve(entry.get("path"), base)
        out.append(
            TemplateSpec(
                path=path,
                chain_id=list(entry["chain_id"]) if entry.get("chain_id") else None,
                template_id=list(entry["template_id"]) if entry.get("template_id") else None,
                boltz_extra=dict(entry["boltz_extra"]) if entry.get("boltz_extra") else None,
            )
        )
    return out
