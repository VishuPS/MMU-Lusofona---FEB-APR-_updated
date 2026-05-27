"""
config.py  —  All simulation parameters (normalised energy units).
Bmax = 1 throughout.  1 unit ≈ 1 mJ for a typical IoT sensor.
"""
import numpy as np

# ── Network ───────────────────────────────────────────────────────────────────
NUM_UAVS   = 2
NUM_NODES  = 20
AREA_SIZE  = 500.0

# ── UAV ───────────────────────────────────────────────────────────────────────
UAV_ALTITUDE = 100.0
UAV_RADIUS   = 150.0
UAV_CENTERS  = [(150.0, 250.0), (350.0, 250.0)]

# ── Channel ───────────────────────────────────────────────────────────────────
ALPHA_LOS  = 2.0;   ALPHA_NLOS  = 3.5
ETA_LOS_DB = 1.0;   ETA_NLOS_DB = 20.0
ETA_LOS    = 10**(ETA_LOS_DB/10);  ETA_NLOS = 10**(ETA_NLOS_DB/10)
BETA0      = 1e-3
SIGMA_LOS_DB  = 1.0;  SIGMA_NLOS_DB = 4.0
A_ENV=9.61; B_ENV=0.16; THETA0=20.0
K_MIN=0.0;  K_MAX=10.0; KAPPA=0.3; THETA0_K=20.0
NOISE_POWER = 10**((-100-30)/10)  # W  (-100 dBm)
PT_DEFAULT  = 10.0                # W  (40 dBm)

# Power range for Fig 5 sweep (dBm)
PT_RANGE_DBM = np.linspace(20, 40, 10)
PT_RANGE     = 10**((PT_RANGE_DBM - 30)/10)

# ── Normalised received power reference ──────────────────────────────────────
# x_norm = Pt * G / P_REF  where P_REF chosen so x_norm ~ O(1)
# G_ref (mean channel gain) ≈ 2e-8  →  P_REF = PT_DEFAULT * G_REF
G_REF = 2.0e-8                 # calibrated from channel statistics
P_REF = PT_DEFAULT * G_REF     # 2e-7 W

# ── EH model (normalised, sigmoid) ───────────────────────────────────────────
# phi(x) = clip( [sigmoid(A*(x-B)) - sigmoid(-A*B)] / [1 - sigmoid(-A*B)], 0,1 )
EH_A = 3.0
EH_B = 0.3

# ── Battery (normalised, Bmax=1) ─────────────────────────────────────────────
B_MAX  = 1.0
B_MIN  = 0.05
B_INIT = 0.5

# ── Node energy (normalised per slot) ────────────────────────────────────────
P_CIRCUIT  = 0.02     # pc  [norm/s]
E_TX       = 0.005    # Etx [norm/attempt]
LAMBDA_MAX = 5.0      # max attempt rate [1/s]

# Security
S_MAX  = 1.0
C_SEC  = 0.01         # [norm/s per unit effort]

# ── Attack hazard ─────────────────────────────────────────────────────────────
ALPHA_SEC = 2.0
BETA_SEC  = 2.0
GAMMA_SEC = 1.0
K_ATK     = 0.3
V_BASE    = 0.5

# ── Cyber-tolerance sweep ────────────────────────────────────────────────────
GAMMA_VALUES  = np.logspace(-2, 0, 25)
GAMMA_DEFAULT = 0.1

# ── Time ──────────────────────────────────────────────────────────────────────
DELTA   = 0.1
K_SLOTS = 50
T_TOTAL = DELTA * K_SLOTS

# ── Contention ────────────────────────────────────────────────────────────────
ZETA     = 0.1
P_UL_MIN = 0.50

# ── SCA ───────────────────────────────────────────────────────────────────────
SCA_MAX_ITER = 20
SCA_TOL      = 1e-4

# ── TinyML ───────────────────────────────────────────────────────────────────
TINYML_HIDDEN  = [64, 32]
TINYML_LR      = 1e-3
TINYML_EPOCHS  = 300
TINYML_BATCH   = 256
TINYML_TRAIN_N = 10000
TINYML_VAL_N   = 1500
TINYML_TEST_N  = 1500

# ── Misc ─────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
FIG_DPI     = 150
FIGS_DIR    = "figures"
BASELINES   = ["Proposed SCA", "Static", "Rate-Greedy", "EH-Greedy", "Security-First"]
NOISE_POWER_DBM = -100.0
