"""Project 03 - Autonomous-driving trajectory prediction & lightweight world model.

All paths are absolute, derived from this file location so scripts can be run
from any working directory:  python src/<script>.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
DATA = ROOT / "data"
RAW = DATA / "raw" / "episodes"
OUT = ROOT / "outputs"
FIG = OUT / "figs"

for _p in (DATA, RAW, OUT, FIG):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Simulation (highway-env)
# ---------------------------------------------------------------------------
SEED = 20261225
LANES = 4
VEHICLES = 22          # ego + 21 IDM traffic vehicles
POLICY_FREQ = 2        # 2 Hz  -> 0.5 s per step
SIM_FREQ = 15
DT = 1.0 / POLICY_FREQ
DURATION = 40          # seconds
MAX_STEPS = int(DURATION / DT)   # 80 steps
EPISODES = 400
EPISODES_VAL = 40
EPISODES_TEST = 40
EPISODES_TRAIN = EPISODES - EPISODES_VAL - EPISODES_TEST

# ---------------------------------------------------------------------------
# Trajectory prediction task
# ---------------------------------------------------------------------------
HIST = 8               # 4.0 s history
FUT = 12               # 6.0 s future
WIN = HIST + FUT       # 20 steps
TRAJ_STRIDE = 2        # t0 stride (steps) when sampling windows
MAX_AGENTS = 24
NEIGHBOR_RADIUS = 40.0  # metres, used only for "interactive vs lonely" breakdown

# ---------------------------------------------------------------------------
# BEV world-model task
# ---------------------------------------------------------------------------
BEV_X = (-16.0, 80.0)    # metres, relative to anchor (ego position at t0), along road
BEV_Y = (-2.0, 16.0)     # metres, lateral (4 lanes of 4 m)
BEV_RES = 1.0            # metre / cell  -> 18 x 96 grid
BEV_H = int(round((BEV_Y[1] - BEV_Y[0]) / BEV_RES))
BEV_W = int(round((BEV_X[1] - BEV_X[0]) / BEV_RES))
WM_HIST = 4              # 4 frames  (2.0 s) given as context
WM_FUT = 8               # 8 frames  (4.0 s) to roll out
WM_WIN = WM_HIST + WM_FUT
WM_STRIDE = 3            # sample window every 3 steps (1.5 s)
Z_DIM = 64

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
BATCH = 128
EPOCHS_TRAJ = 30
EPOCHS_AE = 25
EPOCHS_DYN = 30
LR = 1e-3
DEVICE = "cuda"
