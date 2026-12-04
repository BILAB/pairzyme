"""Single source of truth for EnzyRxPair defaults.

Any threshold / weight / config constant referenced from docs, paper, or skill
must be grep-able from this file (CLAUDE.md feedback_threshold_grep_source).
"""

DEFAULT_AF3_SEEDS = [1, 2, 3, 4, 5]

DEFAULT_GNINA_NUM_MODES = 50
DEFAULT_GNINA_EXHAUSTIVENESS = 8
DEFAULT_GNINA_CNN_SCORING = "none"
DEFAULT_POSE_TOP_K = 10
DEFAULT_BEAM_SIZE = 30

# Common 3-letter resnames for metals & cofactors retained from AF3 / QM/MM
# inputs. We accept Amber/CHARMM variants like `MG2` (divalent magnesium) and
# numbered metal labels (`ZN1`, `ZN2`, `MN1`). Cofactor list is extensible.
DEFAULT_KEEP_STATIC_ENTITIES = [
    "MG", "MG2", "ZN", "ZN1", "ZN2", "MN", "MN1", "MN2",
    "FE", "FE2", "FE3", "CA", "CO", "CU", "NI", "K", "NA",
    "FAD", "FMN", "NAD", "NDP", "SAM", "SAH", "PLP",
]
KNOWN_METAL_RESNAMES = frozenset({
    "MG", "MG2", "ZN", "ZN1", "ZN2", "MN", "MN1", "MN2",
    "FE", "FE2", "FE3", "CA", "CO", "CU", "NI", "K", "NA",
})

# Metal–donor coordination distance cutoff (Å). Standard divalent ions sit
# 1.8–2.5 Å from coordinating O / N; we add slack to cover crystallographic
# noise.
DEFAULT_METAL_COORD_CUTOFF_A = 3.0

DEFAULT_RXN_CENTER_RMSD_THRESH_A = 0.8  # Å
DEFAULT_HEAVY_ATOM_RMSD_THRESH_A = 1.5  # Å

# --- coupled-multistate docking (plan/coupled_dock_v3.md §1.x, §4) ---
# All values are Å unless noted.
DEFAULT_COUPLED_MCS_WARN_AA = 2.0
"""mcs_rmsd_pocket > this Å => candidate `status = "diverge"`; <= this Å => "consensus"."""

DEFAULT_COUPLED_CLASH_VDW_FACTOR = 0.6
"""Two heavy atoms count as a clash when their distance < (sum of vdW radii) * this factor."""

DEFAULT_COUPLED_TOP_SEED = 5
"""Top-K gnina poses kept per (seed, state) pair before consensus ranking."""

DEFAULT_COUPLED_POCKET_RADIUS_AA = 6.0
"""Sphere around the pocket center used for the optional UFF fallback fragment."""

DEFAULT_COUPLED_UFF_STEPS = 500
"""Conjugate-gradient step count for the optional UFF active-site relax."""

DEFAULT_COUPLED_STATE_FRAME_CA_RMSD_AA = 3.0
"""CA-backbone RMSD warn threshold when --state-specific-receptor pulls R/P into a common frame."""

# Bondi van-der-Waals radii (Å) for the elements we expect on small-molecule
# ligands and protein side chains. Used by docking/coupled.py::count_clashes.
DEFAULT_VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "BR": 1.85,
    "I": 1.98,
    "MG": 1.73,
    "ZN": 1.39,
    "FE": 1.94,
    "MN": 1.97,
    "NA": 2.27,
    "K": 2.75,
    "CA": 2.31,
}

# --- pair-search (cross-product R/P pair selection) ---
DEFAULT_PAIR_SEARCH_NUM_RECEPTORS = 5
"""Per-predictor receptor sample count (AF3 N + Boltz2 N when --predictor both)."""

DEFAULT_PAIR_SEARCH_NUM_POSES = 100
"""gnina --num_modes per (receptor, state, strategy)."""

DEFAULT_PAIR_SEARCH_TOP_K = 5
"""Top-K pairs emitted from the R×P cross-product."""

DEFAULT_PAIR_SEARCH_NAC_TARGET_A = 2.9
"""Near-attack-complex CE-target distance for R state (catalytic geometry)."""

DEFAULT_PAIR_SEARCH_BOND_TARGET_A = 1.52
"""sp3 C-C bond length for P state (= formed CE-target bond)."""

DEFAULT_PAIR_SEARCH_W_RMSD = 1.0
DEFAULT_PAIR_SEARCH_W_REACT = 1.0
DEFAULT_PAIR_SEARCH_W_CLASH = 0.0
"""Composite score weights: w_rmsd * RMSD + w_react * react_dev + w_clash * clash_count."""

DEFAULT_PAIR_SEARCH_REACTIVE_DOCK = ("multiseed",)
"""Default reactive-dock strategies pooled in pair-search (tuple → CLI csv)."""

DEFAULT_WEIGHTS = {
    "state": {
        "docking": 1.0,
        "clash": 5.0,
        "af3_locator": 1.5,
        "catalytic_geometry": 1.5,
        "metal_coordination": 1.5,
    },
    "edge": {
        "reaction_geometry": 3.0,
        "pair_consistency": 2.0,
        "mapping_prior": 0.5,
    },
    "global_": {
        "centroid_spread": 1.0,
        "contact_continuity": 1.0,
        "mapping_path_consistency": 1.0,
    },
}

