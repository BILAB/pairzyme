"""Cross-product R/P pair selection and native endpoint export.

Module entry points:
- :func:`enumerate.iter_pose_pool` collects (predictor × receptor × strategy × num_poses)
  docked complexes per state.
- :func:`score.pair_score` returns a composite (RMSD + reactive-deviation + clash) score
  for a candidate (R_pose, P_pose) pair after Kabsch backbone alignment.
- :func:`select.select_top_k` keeps the top-K pairs by score via a heap.
- :func:`emit.write_pair` preserves native R/P PDB records and transforms all P
  atoms into R's frame. Export does not validate chemistry or impose R topology.

See :mod:`enzyrxpair.cli` ``pair-search`` subcommand for the orchestration glue.
"""

from .enumerate import PoseRecord, iter_pose_pool
from .score import pair_score
from .select import select_top_k
from .emit import write_pair

__all__ = [
    "PoseRecord",
    "iter_pose_pool",
    "pair_score",
    "select_top_k",
    "write_pair",
]
