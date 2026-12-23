"""Backend-agnostic input dataclasses consumed by all `Backend.prepare()`.

A single `RunInputs` describes one prediction-target case for a specific
backend at the parent dispatcher level. Each backend reads only the fields it
understands and ignores backend-specific extras with an info-level log.

Design contract (see plan/boltz_backend_v4.md §4.1):

  - LigandEntity: SDF or CCD per entity. SMILES is rejected harness-wide so
    that atom-index restraint references are reproducible.
  - TemplateSpec: per-template path + optional Boltz-only knobs (force /
    threshold) under `boltz_extra`. AF3 ignores `boltz_extra`.
  - RunInputs: case + protein FASTA + ligand_entities + state_composition
    (state -> [entity_name, ...]) + seeds + templates (boltz
    only). The validator enforces that every state_composition entity exists in
    ligand_entities, and that any state referenced by `restraints` has all of
    its entities resolvable to either an SDF (with atom_index) or a CCD code
    (with atom_name).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LigandEntity:
    """A single ligand entity, addressable by either an SDF file or a CCD code.

    Exactly one of ``sdf`` or ``ccd`` must be set. SMILES strings are not
    accepted because RDKit/Boltz atom ordering depends on protonation and
    canonicalization, which would make atom-index restraint references
    non-deterministic across versions.
    """

    name: str
    sdf: Path | None = None
    ccd: str | None = None

    def __post_init__(self) -> None:
        if (self.sdf is None) == (self.ccd is None):
            raise ValueError(
                f"LigandEntity {self.name!r}: exactly one of sdf= or ccd= must be set "
                f"(got sdf={self.sdf!r}, ccd={self.ccd!r}). SMILES strings are "
                "intentionally rejected; export to SDF first."
            )
        if self.sdf is not None and not isinstance(self.sdf, Path):
            raise TypeError(f"LigandEntity {self.name!r}: sdf must be Path, got {type(self.sdf)!r}")


@dataclass(frozen=True)
class TemplateSpec:
    """A protein-fold template for the Boltz backend.

    The AF3 builder rejects templates because this dataclass does not
    provide an explicit query/template residue correspondence.
    """

    path: Path
    chain_id: list[str] | None = None
    template_id: list[str] | None = None
    boltz_extra: dict | None = None


@dataclass(frozen=True)
class RunInputs:
    """Complete input for one ``Backend.prepare()`` call.

    Validators run on construction; backends do not need to re-check basic
    structural constraints, only their backend-specific compatibility (e.g.
    Boltz vanilla rejecting any restraint that references a SDF atom_index,
    since upstream YAML cannot express ligand atom_index selectors).
    """

    case: str
    protein_fasta: Path
    ligand_entities: dict[str, LigandEntity]
    state_composition: dict[str, list[str]]
    seeds: list[int]
    protein_templates: list[TemplateSpec] = field(default_factory=list)
    restraints: dict[str, Path] | None = None

    def __post_init__(self) -> None:
        if not self.case:
            raise ValueError("RunInputs.case must be non-empty")
        if not isinstance(self.protein_fasta, Path):
            raise TypeError(f"RunInputs.protein_fasta must be Path, got {type(self.protein_fasta)!r}")
        if not self.ligand_entities:
            raise ValueError("RunInputs.ligand_entities must not be empty")
        if not self.state_composition:
            raise ValueError("RunInputs.state_composition must not be empty")
        if not self.seeds:
            raise ValueError("RunInputs.seeds must not be empty")
        for state, entities in self.state_composition.items():
            for entity_name in entities:
                if entity_name not in self.ligand_entities:
                    raise ValueError(
                        f"state_composition[{state!r}] references entity "
                        f"{entity_name!r} not declared in ligand_entities "
                        f"(known: {sorted(self.ligand_entities)})"
                    )
        if self.restraints is not None:
            for state in self.restraints:
                if state not in self.state_composition:
                    raise ValueError(
                        f"restraints[{state!r}] references state not in state_composition"
                    )
