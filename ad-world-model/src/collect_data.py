"""Collect multi-agent highway trajectories from highway-env (IDM/MOBIL traffic).

Every vehicle - including the ego - is driven by the IDM/MOBIL behaviour model,
so trajectories are natural multi-agent traffic instead of random RL actions.
Episodes are generated in parallel (one environment per worker process).

Output: data/raw/episodes/ep_XXXX.npz with
    states : (T, N, 6) float32  [x, y, vx, vy, heading, is_ego]
    valid  : (T, N) bool
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401  (registers envs)
from highway_env.vehicle.behavior import IDMVehicle

from config import (RAW, DATA, SEED, LANES, VEHICLES, POLICY_FREQ, SIM_FREQ,
                    DURATION, MAX_STEPS, EPISODES, DT)

NPROC = 12
_ENV = None


def make_env():
    return gym.make(
        "highway-v0",
        config={
            "lanes_count": LANES,
            "vehicles_count": VEHICLES,
            "duration": DURATION,
            "policy_frequency": POLICY_FREQ,
            "simulation_frequency": SIM_FREQ,
            "action_type": "DiscreteMetaAction",
            "collision_reward": -1.0,
            "high_speed_reward": 0.4,
            "reward_speed_range": [20, 30],
            "normalize_reward": True,
        },
        render_mode=None,
    )


def _init_worker():
    global _ENV
    _ENV = make_env()


def _run_episode(ep):
    env = _ENV
    env.reset(seed=SEED + ep)
    u = env.unwrapped

    # Replace the (normally RL-controlled) ego with a regular IDM vehicle so
    # that it keeps lanes / overtakes like the surrounding traffic.
    old = u.vehicle
    ego = IDMVehicle(u.road, old.position, old.heading, old.speed)
    u.road.vehicles.remove(old)
    u.road.vehicles.append(ego)
    u.vehicle = ego

    track = {}          # vehicle object -> column index (stable within episode)
    states, valid = [], []

    for step in range(MAX_STEPS):
        vehs = list(u.road.vehicles)
        for v in vehs:
            if v not in track:
                track[v] = len(track)
        ncol = len(track)
        row = np.zeros((ncol, 6), dtype=np.float32)
        m = np.zeros((ncol,), dtype=bool)
        for v in vehs:
            c = track[v]
            row[c] = (v.position[0], v.position[1], v.velocity[0], v.velocity[1],
                      v.heading, 1.0 if v is ego else 0.0)
            m[c] = True
        states.append(row)
        valid.append(m)

        u.time += DT
        u._simulate(None)
        if u._is_terminated() or u._is_truncated():
            break

    T = len(states)
    nmax = max(len(s) for s in states)
    S = np.zeros((T, nmax, 6), dtype=np.float32)
    M = np.zeros((T, nmax), dtype=bool)
    for t in range(T):
        c = len(states[t])
        S[t, :c] = states[t]
        M[t, :c] = valid[t]

    np.savez_compressed(RAW / f"ep_{ep:04d}.npz", states=S, valid=M)
    return ep, T, bool(ego.crashed)


def collect():
    t0 = time.time()
    done = 0
    crash = 0
    lens = []
    with Pool(NPROC, initializer=_init_worker) as pool:
        for ep, T, crashed in pool.imap_unordered(_run_episode, range(EPISODES), chunksize=2):
            done += 1
            lens.append(T)
            crash += int(crashed)
            if done % 50 == 0:
                print(f"{done}/{EPISODES} episodes, elapsed {time.time() - t0:.1f}s", flush=True)

    meta = {
        "episodes": done, "seed": SEED, "lanes": LANES, "vehicles": VEHICLES,
        "policy_freq": POLICY_FREQ, "dt": DT, "max_steps": MAX_STEPS,
        "elapsed_sec": round(time.time() - t0, 1),
        "episode_steps": {"min": int(min(lens)), "max": int(max(lens)),
                          "mean": float(np.mean(lens))},
        "episodes_with_ego_crash": int(crash),
    }
    (DATA / "raw" / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("saved", done, "episodes in", round(time.time() - t0, 1), "s; steps min/mean/max:",
          min(lens), round(float(np.mean(lens)), 1), max(lens), "; crashes:", crash)


if __name__ == "__main__":
    collect()
