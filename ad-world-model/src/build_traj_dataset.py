"""Build sliding-window arrays for the trajectory-prediction task.

Reads   data/raw/episodes/ep_*.npz   (states: T x N x 6)
Writes  data/traj_windows.npz        states (W, MAXA, WIN, 6), mask (W, MAXA)
                                     split (W,), ep (W,), t0 (W,)
        data/traj_samples.npz        sample arrays (win, target, split, ep)
A window = 20 steps (4 s history + 6 s future); every agent that is present
during the whole window can serve as a prediction target.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (RAW, DATA, HIST, FUT, WIN, TRAJ_STRIDE, MAX_AGENTS,
                    EPISODES, EPISODES_TRAIN, EPISODES_VAL)


def main():
    files = sorted(RAW.glob("ep_*.npz"))
    assert len(files) == EPISODES, f"found {len(files)} episodes"

    wins, ep_ids, t0s = [], [], []
    for ei, f in enumerate(files):
        d = np.load(f)
        S, M = d["states"], d["valid"]
        T = S.shape[0]
        for t0 in range(HIST - 1, T - FUT, TRAJ_STRIDE):
            a, b = t0 - (HIST - 1), t0 + FUT + 1
            present = M[a:b].all(axis=0)          # (N,) agents alive across window
            if present.sum() < 2:
                continue
            sub = S[a:b][:, present]              # (WIN, A, 6)
            sub = np.transpose(sub, (1, 0, 2))    # (A, WIN, 6)
            if sub.shape[0] > MAX_AGENTS:
                sub = sub[:MAX_AGENTS]
            wins.append(sub.astype(np.float32))
            ep_ids.append(ei)
            t0s.append(t0)

    W = len(wins)
    states = np.zeros((W, MAX_AGENTS, WIN, 6), dtype=np.float32)
    mask = np.zeros((W, MAX_AGENTS), dtype=bool)
    for i, w in enumerate(wins):
        states[i, :w.shape[0]] = w
        mask[i, :w.shape[0]] = True

    ep_arr = np.array(ep_ids, dtype=np.int16)
    split = np.where(ep_arr < EPISODES_TRAIN, 0,
                     np.where(ep_arr < EPISODES_TRAIN + EPISODES_VAL, 1, 2)).astype(np.int8)

    np.savez_compressed(DATA / "traj_windows.npz", states=states, mask=mask,
                        split=split, ep=ep_arr, t0=np.array(t0s, dtype=np.int16))

    # flat list of (window, agent-in-window-as-target) samples
    sw, st, ss, se = [], [], [], []
    na = mask.sum(axis=1)
    for i in range(W):
        for j in range(na[i]):
            sw.append(i); st.append(j); ss.append(split[i]); se.append(ep_arr[i])
    sw = np.array(sw, dtype=np.int32); st = np.array(st, dtype=np.int8)
    np.savez_compressed(DATA / "traj_samples.npz", win=sw, target=st,
                        split=np.array(ss, dtype=np.int8), ep=np.array(se, dtype=np.int16))

    info = {
        "windows": int(W), "samples": int(len(sw)),
        "samples_per_split": {"train": int((np.array(ss) == 0).sum()),
                              "val": int((np.array(ss) == 1).sum()),
                              "test": int((np.array(ss) == 2).sum())},
        "windows_per_split": {"train": int((split == 0).sum()),
                              "val": int((split == 1).sum()),
                              "test": int((split == 2).sum())},
        "agents_per_window": {"min": int(na.min()), "mean": float(na.mean()),
                              "max": int(na.max())},
    }
    (DATA / "traj_dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
