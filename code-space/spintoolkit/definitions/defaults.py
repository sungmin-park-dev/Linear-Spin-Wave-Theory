"""Default calculation parameters and numerical thresholds."""

DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIME = 0.0
DEFAULT_OMEGA = 0.0
DEFAULT_ETA = 1e-3
DEFAULT_TOLERANCE = 1e-8
DEFAULT_DELTA_PEAK = 100
DEFAULT_LEVEL_SPACING = 1e-2       # meV, verbose mesh advisory; not a degeneracy cutoff
DEFAULT_BAND_GAP_CUTOFF = 1e-8     # meV, configurable calculation policy; not an error bound
DEFAULT_INVALID_EXCLUDE = True

# =============================================================================
# Bose-Einstein numerical thresholds
# =============================================================================

BETA_E_THRESHOLD = 700             # overflow guard for exp(beta*E)
BETA_E_SMALL = 1e-10               # Taylor-expansion cutoff

# =============================================================================
# Hamiltonian numerical thresholds
# =============================================================================

HIGH_BE_THRESHOLD = 35.0
LOW_BE_THRESHOLD = 0.1
ZERO_ENERGY_THRESHOLD = 1e-15

# =============================================================================
# Diagonalizer numerical thresholds
# =============================================================================

TOLERANCE_DEFAULT = 1e-10
EPSILON_DEFAULT = 1e-6
THRESHOLD_DEFAULT = 1e-8


# =============================================================================
# Classical refinement and zero-point state selection (D17, D19)
# =============================================================================

CLASSICAL_REFINE_GTOL = 1e-14      # E0 per radian per site, L-BFGS-B gradient tolerance
CLASSICAL_REFINE_NEWTON_STEPS = 5  # Newton steps after L-BFGS-B
CLASSICAL_REFINE_ROUNDS = 20       # L-BFGS-B rounds, each re-centred on the previous result
CLASSICAL_REFINE_RECENTRE = 1e-3   # radians; a larger move in a round triggers another round
CLASSICAL_REFINE_ORBIT_FLOOR = 1e3  # x eps x max|Hessian|: G^T g above it marks a weakly pinned orbit (D50)
CLASSICAL_REFINE_ORBIT_PROBE = 1e-3  # radians, first secant step along the orbit
CLASSICAL_REFINE_ORBIT_STEPS = 30  # secant iterations of the orbit search
# Global classical search (D32): the differential-evolution settings of the former SpinOptimizer
STATIONARY_TORQUE_TOLERANCE = 1e-10  # E0, largest torque of a stationary point found by find_stationary_state (D63)
STATIONARY_MAX_STEPS = 100         # Newton steps of find_stationary_state
STATIONARY_HALVINGS = 30           # step halvings before a Newton step is rejected

CLASSICAL_SEARCH_POPSIZE = 18
CLASSICAL_SEARCH_TOL = 1e-9
CLASSICAL_SEARCH_MAXITER = 800
CLASSICAL_SEARCH_MUTATION = (0.5, 0.9)
CLASSICAL_SEARCH_RECOMBINATION = 0.8
CLASSICAL_SEARCH_SEED = 42
CLASSICAL_SEARCH_RESTARTS = "adaptive"  # or a fixed number of seeds (D70)
CLASSICAL_SEARCH_MAX_RUNS = 8      # adaptive: largest number of seeds
CLASSICAL_SEARCH_PATIENCE = 2      # adaptive: stop after this many seeds that do not lower the best
CLASSICAL_SEARCH_ENERGY_TOL = 1e-8  # E0 per site: bound reached / energy lowered

SELECTION_MODE = "physics"         # "physics" or "fixed"
SELECTION_GAP_RATIO = 1e-3         # fixed mode: w_min / w_next below this is a null mode
SELECTION_RANK_TOLERANCE = 1e-4    # fixed mode: relative generator singular value treated as zero
SELECTION_RESIDUAL_FACTOR = 10.0   # harmonic amplitude must exceed this times the fit residual
SELECTION_ROUNDOFF_FACTOR = 1e3    # multiples of machine epsilon times |E| treated as round-off
SELECTION_ACCURACY_FACTOR = 10.0   # physics mode: multiples of the estimated state accuracy
SELECTION_ADIABATIC_WARNING = 0.1   # warn when Gamma curvature / hard stiffness exceeds this (D28)
SELECTION_PATH_TOLERANCE = 1e-8     # relative gradient tolerance of the soft-path relaxation (D28)
SELECTION_ORBIT_POINTS = 36        # equally spaced orbit samples of E_qm
SELECTION_MAX_HARMONIC = 12        # highest Fourier harmonic fitted along the orbit

# =============================================================================
# Classical spin dynamics (D38)
# =============================================================================

DYNAMICS_MIDPOINT_TOL = 1e-13          # change of the midpoint (units of S) ending the fixed-point loop
DYNAMICS_MIDPOINT_MAX_ITERATIONS = 100

# =============================================================================
# Exact diagonalization (stage 3)
# =============================================================================

ED_DENSE_LIMIT = 2000              # largest block diagonalized densely
ED_LANCZOS_MIN_DIMENSION = 256     # smaller blocks are always diagonalized densely
ED_SYMMETRY_TOLERANCE = 1e-12      # relative size of sector-changing coefficients treated as round-off

# =============================================================================
# LSWT on the common model types (stage 4)
# =============================================================================

LSWT_DEFAULT_MESH = (24, 24)       # thermodynamic-limit mesh of the magnetic reciprocal cell
LSWT_STATIONARITY_TOLERANCE = 1e-8 # largest relative torque max|S_i x h_i| / max S_i|h_i| accepted (D68)
LSWT_ZERO_MODE_TOLERANCE = 1e-10   # min eig H(k) / max |eig H(k)| at or below this is a zero mode
AUGMENTATION_PADDING = 1e-9        # MAGSWT (D62): mu = mu_min + this x spectral scale, lifting the zero mode at mu_min
AUGMENTATION_BISECTION_STEPS = 50  # MAGSWT: bisection steps for the comparison shift mu_real_spectrum
SPIRAL_SYMMETRY_TOLERANCE = 1e-10  # relative |[J, R_n]| or transverse field treated as U(1) symmetric (D34)
# Topology (D29, confirmed as D31 on 2026-09-30)
TOPOLOGY_BAND_GAP_CUTOFF = 1e-8    # E0; signed BdG separation at or below this leaves a band's curvature undefined
TOPOLOGY_MIN_LINK_OVERLAP = 1e-3   # FHS: |u^+ eta u'| at or below this marks a band crossing or an unresolved mesh
TOPOLOGY_PLAQUETTE_PHASE_MARGIN = 1e-6  # FHS: a plaquette phase within this of +-pi (rad) is not admissible
TOPOLOGY_CHERN_AGREEMENT = 0.1     # Kubo integral within this of the FHS integer accepts the Chern number
TOPOLOGY_GAP_RESOLUTION = 0.5     # continuous-k band separation below this fraction of the mesh minimum: mesh does not resolve it
TOPOLOGY_ADAPTIVE_RELATIVE = 1e-3   # adaptive k integration: relative tolerance of kappa_xy / T
TOPOLOGY_ADAPTIVE_ABSOLUTE = 1e-7   # adaptive k integration: absolute tolerance (units of k_B^2 / hbar)
TOPOLOGY_ADAPTIVE_MAX_POINTS = 200_000  # adaptive k integration: evaluation budget
TOPOLOGY_ADAPTIVE_MAX_DEPTH = 12    # adaptive k integration: halvings of an initial cell

# =============================================================================
# Zero-mode scan and finite temperature (stage 4b)
# =============================================================================

ZERO_MODE_ZERO_TOLERANCE = 1e-12       # lambda_min(H) / scale at or below: numerically zero
THERMAL_ZERO_MODE_SLOPE = 1e-2         # shift of the soft eigenvalues of H(k0) even in the field step, per Zeeman energy of the step, above: the field moves a zero mode (D49, D76)
THERMAL_ZERO_MODE_ROUNDING = 2e-13     # odd shift / max |eig H| above this (~1e3 eps) is not rounding (D76)
ZERO_MODE_CANDIDATE_TOLERANCE = 1e-6   # up to this: candidate, the user decides
ZERO_MODE_MESH_SEEDS = 8               # lowest mesh points used as scan starting points
ZERO_MODE_SEARCH_THRESHOLD = 1e-2      # minimize lambda_min only from points at or below this
ZERO_MODE_LINE_DIRECTIONS = 12         # directions probed for lines of zero modes
ZERO_MODE_LIMIT_DIRECTIONS = 8         # structure factor: directions sampled about a zero-mode q
ZERO_MODE_LIMIT_RADIUS = 1e-4          # first radius, units of the shortest magnetic reciprocal vector
ZERO_MODE_LIMIT_TOLERANCE = 1e-6       # agreement of the limits, relative to max(1, |value|)

# =============================================================================
# Local stability over continuous momenta (D51)
# =============================================================================

STABILITY_MESH = 24                    # seed mesh per direction (unshifted and half-step shifted)
STABILITY_SEEDS = 6                    # lowest mesh points minimized over continuous k
STABILITY_BALL_RADIUS = 0.02           # ball about a zero mode, units of the shortest reciprocal vector
STABILITY_ZERO_TOLERANCE = 1e-12       # |lambda_min(H)| / scale at or below: zero
STABILITY_STIFFNESS_TOLERANCE = 1e-8   # |rho| / (scale length^2) at or below: flat
STABILITY_AMPLITUDE = 0.2              # largest amplitude (rad) of the beyond-harmonic test (D54)
STABILITY_AMPLITUDE_FLOOR = 1e-11      # |energy change per spin| / scale at or below: unresolved zero
STABILITY_FOLD_DENOMINATOR = 6         # largest denominator of a zero mode q folded to k = 0
STABILITY_FOLD_SPINS = 144             # largest folded cell for the beyond-harmonic test
