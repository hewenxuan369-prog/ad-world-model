"""PyTorch datasets for the two tasks.

TrajDataset  - per (window, target-agent) sample in the target's local frame.
WMWorldDataset - BEV occupancy / speed grid sequences for the world model.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import (DATA, HIST, FUT, WIN, MAX_AGENTS, NEIGHBOR_RADIUS, DT,
                    BEV_X, BEV_Y, BEV_RES, BEV_H, BEV_W, WM_HIST, WM_FUT,
                    WM_WIN, WM_STRIDE, EPISODES_TRAIN, EPISODES_VAL)

_CACHE = {}


# ---------------------------------------------------------------------------
# Trajectory prediction
# ---------------------------------------------------------------------------
def _traj_arrays():
    if "states" not in _CACHE:
        w = np.load(DATA / "traj_windows.npz")
        s = np.load(DATA / "traj_samples.npz")
        _CACHE["states"] = w["states"]       # (W, MAXA, WIN, 6)
        _CACHE["wmask"] = w["mask"]          # (W, MAXA)
        _CACHE["sw"] = s["win"]
        _CACHE["st"] = s["target"]
        _CACHE["ss"] = s["split"]
        _CACHE["se"] = s["ep"]
        _CACHE["wt0"] = w["t0"]
    return _CACHE


class TrajDataset(Dataset):
    """Sample = target agent history in its own frame + neighbours' histories."""

    def __init__(self, split, max_n=None, seed=0):
        A = _traj_arrays()
        idx = np.where(A["ss"] == split)[0]
        if max_n is not None and len(idx) > max_n:
            rng = np.random.default_rng(seed)
            idx = rng.choice(idx, max_n, replace=False)
        self.idx = idx
        self.A = A

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        k = int(self.idx[i])
        A = self.A
        w = int(A["sw"][k])
        j = int(A["st"][k])

        S = A["states"][w][A["wmask"][w]]          # (N, WIN, 6)
        x0 = S[j, HIST - 1, 0]
        y0 = S[j, HIST - 1, 1]
        h0 = S[j, HIST - 1, 4]
        c, s = np.cos(h0), np.sin(h0)
        dx = S[:, :, 0] - x0
        dy = S[:, :, 1] - y0
        X = c * dx + s * dy
        Y = -s * dx + c * dy
        VX = c * S[:, :, 2] + s * S[:, :, 3]
        VY = -s * S[:, :, 2] + c * S[:, :, 3]

        hist = np.stack([X[:, :HIST], Y[:, :HIST], VX[:, :HIST], VY[:, :HIST]], axis=-1)
        fut = np.stack([X[j, HIST:], Y[j, HIST:]], axis=-1)

        order = np.concatenate(([j], np.delete(np.arange(S.shape[0]), j)))
        hist = hist[order]
        A_n = hist.shape[0]

        out = np.zeros((MAX_AGENTS, HIST, 4), dtype=np.float32)
        out[:A_n] = hist.astype(np.float32)
        m = np.zeros((MAX_AGENTS,), dtype=bool)
        m[:A_n] = True

        # neighbour statistics at t0 (target sits at the origin)
        rel = np.hypot(X[:, HIST - 1], Y[:, HIST - 1])
        nbr = int((rel[1:] < NEIGHBOR_RADIUS).sum()) if A_n > 1 else 0

        return {
            "hist": torch.from_numpy(out),
            "mask": torch.from_numpy(m),
            "fut": torch.from_numpy(fut.astype(np.float32)),
            "nbr": torch.tensor(nbr),
            "n_all": torch.tensor(A_n - 1),
            "ep": torch.tensor(int(A["se"][k])),
            "t0": torch.tensor(int(A["wt0"][w])),
        }


def collate_traj(batch):
    hist = torch.stack([b["hist"] for b in batch])
    mask = torch.stack([b["mask"] for b in batch])
    fut = torch.stack([b["fut"] for b in batch])
    nbr = torch.stack([b["nbr"] for b in batch])
    ep = torch.stack([b["ep"] for b in batch])
    return {"hist": hist, "mask": mask, "fut": fut, "nbr": nbr, "ep": ep}


# ---------------------------------------------------------------------------
# BEV occupancy world model
# ---------------------------------------------------------------------------
def _episodes():
    if "eps" not in _CACHE:
        files = sorted((DATA / "raw" / "episodes").glob("ep_*.npz"))
        _CACHE["eps"] = [np.load(f) for f in files]
    return _CACHE["eps"]


def render_bev(states, valid, anchor_x, anchor_y, res=BEV_RES):
    """Rasterise one frame (N, 6) into (2, BEV_H, BEV_W): occupancy + speed."""
    occ = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    spd = np.zeros((BEV_H, BEV_W), dtype=np.float32)
    x_min, x_max = BEV_X
    y_min, y_max = BEV_Y
    for k in range(states.shape[0]):
        if not valid[k]:
            continue
        x, y, vx, vy = states[k, 0], states[k, 1], states[k, 2], states[k, 3]
        # vehicle footprint: 4.8 m long, 2.0 m wide (conservative)
        cx = (x - anchor_x - x_min) / res
        cy = (y - anchor_y - y_min) / res
        ix, iy = int(round(cx)), int(round(cy))
        hx, hy = 2, 1
        x0, x1 = max(0, ix - hx), min(BEV_W, ix + hx + 1)
        y0, y1 = max(0, iy - hy), min(BEV_H, iy + hy + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        occ[y0:y1, x0:x1] = 1.0
        spd[y0:y1, x0:x1] = min(1.0, np.hypot(vx, vy) / 30.0)
    return occ, spd


class WMWorldDataset(Dataset):
    """BEV frames (WM_WIN x 2 x 32 x 144) anchored on the ego position at t0."""

    def __init__(self, split, stride=WM_STRIDE):
        eps = _episodes()
        rng = range(EPISODES_TRAIN, EPISODES_TRAIN + EPISODES_VAL) if split == 1 else \
              range(EPISODES_TRAIN + EPISODES_VAL, len(eps))
        if split == 0:
            rng = range(0, EPISODES_TRAIN)
        idx = []
        ego_col = {}
        for ei in rng:
            S0 = eps[ei]["states"]
            T = S0.shape[0]
            ego_col[ei] = int(np.argmax(S0[0, :, 5]))     # is_ego flag is constant per column
            for t0 in range(0, T - WM_WIN + 1, stride):
                idx.append((ei, t0))
        self.idx = idx
        self.eps = eps
        self.ego_col = ego_col

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        ei, t0 = self.idx[i]
        S = self.eps[ei]["states"][t0:t0 + WM_WIN]
        M = self.eps[ei]["valid"][t0:t0 + WM_WIN]
        ec = self.ego_col[ei]
        frames = np.zeros((WM_WIN, 2, BEV_H, BEV_W), dtype=np.float32)
        for t in range(WM_WIN):
            # ego-centric BEV: anchor on the ego position of this frame
            ax, ay = S[t, ec, 0], S[t, ec, 1]
            occ, spd = render_bev(S[t], M[t], ax, ay)
            frames[t, 0] = occ
            frames[t, 1] = spd
        return {"frames": torch.from_numpy(frames), "meta": torch.tensor([ei, t0])}


class BEVFrameDataset(Dataset):
    """Random single BEV frames (occupancy + speed) for auto-encoder training."""

    def __init__(self, split, n=20000, seed=0):
        eps = _episodes()
        if split == 0:
            lo, hi = 0, EPISODES_TRAIN
        elif split == 1:
            lo, hi = EPISODES_TRAIN, EPISODES_TRAIN + EPISODES_VAL
        else:
            lo, hi = EPISODES_TRAIN + EPISODES_VAL, len(eps)
        rng = np.random.default_rng(seed)
        eis = rng.integers(lo, hi, size=n)
        ts = [int(rng.integers(0, eps[int(e)]["states"].shape[0])) for e in eis]
        self.idx = list(zip([int(e) for e in eis], ts))
        self.eps = eps

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        ei, t = self.idx[i]
        S = self.eps[ei]["states"][t]
        M = self.eps[ei]["valid"][t]
        e = np.where(S[:, 5] == 1.0)[0]
        if len(e):
            ax, ay = S[e[0], 0], S[e[0], 1]
        else:
            ax, ay = S[0, 0], S[0, 1]
        occ, spd = render_bev(S, M, ax, ay)
        return torch.from_numpy(np.stack([occ, spd], axis=0))
