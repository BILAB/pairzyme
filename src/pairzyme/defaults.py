"""Default values: thresholds, weights and settings."""

DEFAULT_AF3_SEEDS = [1, 2, 3, 4, 5]

DEFAULT_GNINA_NUM_MODES = 50
DEFAULT_GNINA_EXHAUSTIVENESS = 8
DEFAULT_GNINA_CNN_SCORING = "none"
DEFAULT_POSE_TOP_K = 10
DEFAULT_BEAM_SIZE = 30

# Residue names of metal ions, with the Amber/CHARMM variants such as `MG2` and numbered labels (`ZN1`).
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

# --- docking of states with one molecule ---
# All values are Å unless noted.
DEFAULT_COUPLED_MCS_WARN_AA = 2.0
"""mcs_rmsd_pocket > this Å => candidate `status = "diverge"`; <= this Å => "consensus"."""

DEFAULT_COUPLED_CLASH_VDW_FACTOR = 0.6
"""Two heavy atoms count as a clash when their distance < (sum of vdW radii) * this factor."""

DEFAULT_COUPLED_TOP_SEED = 5
"""Poses of the seed state that are kept; each gives one candidate."""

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

# --- assembly: states with several molecules (docking/assembly.py) ---
DEFAULT_ASSEMBLY_SEEDS = 10
"""gnina runs (different --seed) per molecule and starting assembly."""

DEFAULT_ASSEMBLY_KEEP = 5
"""Assemblies kept after each docked molecule, and pairs written at the end."""

DEFAULT_ASSEMBLY_NAC_THRESHOLD_A = 5.0
"""A pose is kept only if every atom pair to be bonded is within this distance (as multipass)."""

DEFAULT_ASSEMBLY_NAC_TARGET_A = 3.0
"""Distance of an atom pair to be bonded that costs nothing in the score (as multipass)."""

DEFAULT_ASSEMBLY_NAC_SCORE_WEIGHT = 1.0
"""kcal/mol per Angstrom away from the target distance (as multipass)."""

DEFAULT_IN_LINE_ANGLE_MIN_DEG = 150.0
"""Smallest attack angle that `select-pose` accepts for a displacement at C or P: a published in-line
criterion, O-P-O of at least 150 degrees (Lee et al. 2008, doi:10.1021/ja076529e). Methyl transfer is closer to
linear: S-C-O > 165 degrees for COMT (Lau and Bruice 1998), 180 +- 15 degrees for PRMT1 (Price 2021)."""

DEFAULT_ASSEMBLY_CONFORMERS = 30
"""Starting conformers per molecule of the other state."""

DEFAULT_ASSEMBLY_DUPLICATE_RMSD_A = 1.0
"""Two poses of a molecule closer than this count as the same pose."""

DEFAULT_ASSEMBLY_FRAME_SHIFT_A = 2.0
"""Median CA shift above which two per-state receptors do not share a frame."""

DEFAULT_ASSEMBLY_CLASH_A = 2.0
"""Heavy-atom contact with the receptor that `validate` reports as a clash."""

DEFAULT_ASSEMBLY_RELIEF_HOLDS = (100.0, 50.0, 20.0, 5.0)
"""kcal/mol/A^2 towards the given position when a molecule of the receptor is moved off a clash;
tried in this order until the clash is gone."""

DEFAULT_ASSEMBLY_CONTACT_FACTOR = 0.85
"""Heavy atoms closer than (sum of vdW radii) * this repel in the relaxation; H bonds stay allowed."""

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


# --- co-folding of the reactant complex (cofold/) ---
COFOLD_LIMIT_A = {"form": 4.0, "hydride": 4.0, "proton": 3.5, "metal": 2.6, "hat_metal": 5.0, "hat_radical": 4.0}
"""Largest distance (Å) of a contact in an accepted model, by type. ``hat`` is a hydrogen abstraction, by a metal
centre (distance to the metal) or by a carbon radical."""

COFOLD_WINDOW_A = {"form": (2.8, 3.6), "hydride": (3.0, 3.8), "proton": (2.6, 3.4), "metal": (1.9, 2.4),
                   "hat_metal": (3.6, 4.8), "hat_radical": (3.2, 3.8)}
"""Flat bottom (Å) of the restraint, inside the limit above. The same for every reaction."""

COFOLD_CARBONYL_DEG = (75.0, 120.0)
"""Accepted angle attacking atom - C=O carbon - oxygen. The restraint is flat from 85 to 115 degrees."""

COFOLD_HYDRIDE_MIN_DEG = 120.0
"""Smallest C-H...C angle of a hydride transfer."""

COFOLD_IN_LINE_TARGET_DEG = 160.0
"""The in-line restraint pushes angles below this up; `COFOLD_IN_LINE_MIN_DEG` decides on acceptance."""

COFOLD_IN_LINE_MIN_DEG = 135.0
"""Smallest accepted attacking-centre-leaving angle (deg) for ground-state complexes in `cofold` and `paths`.
Crystal Michaelis/product complexes of transferases show 138-141 deg (e.g. 3MUF, 5YF2, 8HDF, 4KQI, 1ESQ)."""

COFOLD_CLASH_A = 2.3
"""Heavy atoms of the substrate closer than this to another molecule clash. Metal ions are not counted."""

COFOLD_RECEPTOR_CLASH_A = 1.5
"""Heavy atoms of a non-substrate ligand (cofactor, water) closer than this to the rest of the receptor
reject the model as physically interpenetrating; contacts between this and `COFOLD_CLASH_A` are warned."""

COFOLD_SPREAD_A = 1.0
"""Largest median distance (Å, RMSD of the substrate after a fit of the pocket) between the chosen model and the free
models. Above it, the predictions do not agree on the place of the substrate, and the model is not accepted."""

COFOLD_SEEDS = (0, 1, 2, 3, 4)
COFOLD_SAMPLES = 5

IONIC_RADII_A = {11: 1.02, 12: 0.72, 19: 1.38, 20: 1.00, 25: 0.83, 26: 0.78, 27: 0.745, 28: 0.69, 29: 0.73, 30: 0.74,
                 48: 0.95}
"""Effective ionic radii of six-coordinate metal ions by atomic number (Shannon 1976, doi:10.1107/S0567739476001551).
They replace the van der Waals radii in the overlap term, which would push ligands off a metal."""

# --- paths of least motion (paths/) ---
PATHS_BOLTZ_SEEDS = (0, 1, 2, 3, 4)
"""One restrained model of Boltz-2 per seed and state. Each is also a receptor for docking."""

PATHS_DOCK_SEEDS = 2
PATHS_DOCK_MODES = 50
"""Docking per receptor: each seed runs once without and once with the attraction between the reacting atoms, so that
five receptors give up to 1,000 poses."""

PATHS_DOCKED_COST_A = 0.75
"""Added to the total shift of a path (Å) for every docked pose in it, so that the models of Boltz-2 are preferred."""

PATHS_DOCK_SCORE_WEIGHT = 0.5
"""Å per kcal/mol above the best docked score in a state, added to each docked pose's cost."""

PATHS_STEP_LIMIT_A = 3.0
"""Largest shift of the substrate in one step. In 257 of 262 enzymes with crystal structures of both sides and the
ligands in one site, the shared atoms move less."""

PATHS_APART_A = 2.0
"""Two places of the substrate count as different from this RMSD (Å) on."""

PATHS_KEEP = 8
"""Paths that are written: the one with the smallest total and up to seven through other places."""
