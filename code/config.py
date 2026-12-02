import os

DATA_ROOT = os.environ.get (
    "UAV_DATA_ROOT",
    "/shared/UAVAttackData/Simulated - OTU Survey"
)
OUT_ROOT = os.environ.get ("UAV_OUT_ROOT", "./outputs")

# AAV client folders (4 FL clients, VTOL is test-only)
AAV_CLIENTS = {
    1: ("H480",       "PX4-H480-SITL"),
    2: ("Plane",      "PX4-PLANE-SITL"),
    3: ("Quadcopter", "PX4-QUAD-SITL"),
    4: ("Tailsitter", "PX4-TAIL-SITL"),
}
VTOL_FOLDER  = "PX4-VTOL-SITL"
TARGET_NAME  = "VTOL"

CLASSES      = ["Normal", "GPS Spoofing", "Ping DoS"]
N_CLASSES    = 3
CLASS_MAP    = {"Normal": 0, "GPS Spoofing": 1, "Ping DoS": 2}
CLASS_DIRS   = ["Normal", "GPS Spoofing", "Ping DoS"]

# Output Directories
CKPT_DIR  = os.path.join (OUT_ROOT, "checkpoints")
LOG_DIR   = os.path.join (OUT_ROOT, "logs")
PLOT_DIR  = os.path.join (OUT_ROOT, "plots")
GUARD_DIR = os.path.join (OUT_ROOT, "cnn_guard")

for d in [OUT_ROOT, CKPT_DIR, LOG_DIR, PLOT_DIR, GUARD_DIR]:
    os.makedirs (d, exist_ok = True)

# Windowing (MapReduce)
WINDOW_LEN    = 200
WINDOW_STRIDE = 25
MAX_WINDOWS   = 8000

# Federated Learning  (FedProx + Weighted FedAvg)
COMM_ROUNDS   = 10
LOCAL_EPOCHS  = 15
BATCH_SIZE    = 256
LEARNING_RATE = 0.001
WEIGHT_DECAY  = 1e-4
FEDPROX_MU    = 0.01
PATIENCE      = 5
TEST_SPLIT    = 0.20
VAL_SPLIT     = 0.10
SEED          = 42

# Model
HIDDEN_DIMS  = [256, 128, 64]
DROPOUT      = 0.3
USE_TCN      = True

# TCN settings (used when USE_TCN = True)
TCN_CHANNELS    = [64, 128, 64]
TCN_KERNEL_SIZE = 3
TCN_DILATIONS   = [1, 2, 4, 8]

# CNN Adversarial Guard
GUARD_EPOCHS         = 20
GUARD_BATCH          = 128
GUARD_LR             = 1e-3
GUARD_ANOMALY_THRESH = None    # auto-calibrated: mean + 3σ on val Normal

# Load Balancer
LB_ALPHA     = 0.3    # EMA smoothing for per-client time
LB_IMBALANCE = 0.15   # rebalance if max / min ratio exceeds 1 + this

# Speedup Analysis
SPEEDUP_WORKERS = [1, 2, 4]
SPEEDUP_ROUNDS  = 3
AMDAHL_PARALLEL = 0.92

# MPI Tags
TAG_WEIGHTS = 10
TAG_METRICS = 11
TAG_TIMING  = 12
TAG_WINDOWS = 13
TAG_GUARD   = 14

MASTER_RANK = 0