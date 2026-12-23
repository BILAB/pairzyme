"""Beam search over R → IM → P pose triplets.

For multistate (R, IM, P) candidates we want to avoid the full Cartesian
expansion. Instead:

    1. score every (R, IM) pair via `score_edge`,
    2. keep the best `beam_size`,
    3. for each beam entry extend with every IM-compatible P pose
       (i.e. P paired with the same IM index),
    4. score each (IM, P) sub-edge,
    5. combine into a path total and return the best paths.

Concretely the candidate pool is supplied as `state_pose_pdbs[state]` =
list[Path]. We iterate the Cartesian product but prune at the R-IM stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

from ..defaults import DEFAULT_BEAM_SIZE, DEFAULT_POSE_TOP_K
from ..validation.qmmm_oracle import parse_pdb
from .edge_score import EdgeScoreBreakdown, score_edge


@dataclass
class PathCandidate:
    r_pdb: Path
    im_pdb: Path
    p_pdb: Path
    edge_r_im: EdgeScoreBreakdown
    edge_im_p: EdgeScoreBreakdown
    total: float


def beam_search_paths(
    *,
    r_poses: list[Path],
    im_poses: list[Path],
    p_poses: list[Path],
    oracle_r: Path,
    oracle_im: Path,
    oracle_p: Path,
    beam_size: int = DEFAULT_BEAM_SIZE,
    pose_top_k: int = DEFAULT_POSE_TOP_K,
) -> list[PathCandidate]:
    """Return top R-IM-P paths sorted by total ascending (lower = better)."""
    or_struct = parse_pdb(oracle_r)
    oim_struct = parse_pdb(oracle_im)
    op_struct = parse_pdb(oracle_p)

    # 1. cap each pool by pose_top_k (caller is responsible for ordering)
    r_pool = r_poses[:pose_top_k]
    im_pool = im_poses[:pose_top_k]
    p_pool = p_poses[:pose_top_k]

    # 2. score (R, IM)
    r_im: list[tuple[Path, Path, EdgeScoreBreakdown]] = []
    for r_path, im_path in product(r_pool, im_pool):
        rs = parse_pdb(r_path)
        ims = parse_pdb(im_path)
        bd = score_edge(rs, ims, or_struct, oim_struct)
        r_im.append((r_path, im_path, bd))
    r_im.sort(key=lambda t: (t[2].missing_bonds > 0, t[2].total))
    r_im = r_im[:beam_size]

    # 3. extend each beam entry with every P pose, score (IM, P)
    paths: list[PathCandidate] = []
    for r_path, im_path, edge_a in r_im:
        ims = parse_pdb(im_path)
        for p_path in p_pool:
            ps = parse_pdb(p_path)
            edge_b = score_edge(ims, ps, oim_struct, op_struct)
            paths.append(
                PathCandidate(
                    r_pdb=r_path,
                    im_pdb=im_path,
                    p_pdb=p_path,
                    edge_r_im=edge_a,
                    edge_im_p=edge_b,
                    total=edge_a.total + edge_b.total,
                )
            )
    paths.sort(key=lambda c: (c.edge_r_im.missing_bonds + c.edge_im_p.missing_bonds > 0, c.total))
    return paths
