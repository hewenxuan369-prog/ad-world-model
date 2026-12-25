"""Evaluate trajectory predictors on the held-out test episodes (28,520 samples).

Baselines: constant velocity (CV), constant position (CP).
Models:    GRU (single-agent), SocialTransformer (multi-agent).
Outputs:   outputs/traj_eval.json, traj_error_by_horizon.csv, traj_by_interaction.csv,
           traj_predictions.npz (per-sample errors for further analysis/plots)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import OUT, FUT, DT, NEIGHBOR_RADIUS
from dataset import TrajDataset, collate_traj
from models import GRUPredictor, SocialTransformer

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = OUT / "checkpoints"


def load_model(kind):
    m = SocialTransformer() if kind == "transformer" else GRUPredictor()
    sd = torch.load(CKPT / f"traj_{kind}.pt", map_location=DEV)
    m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    m.to(DEV).eval()
    return m


@torch.no_grad()
def main():
    ds = TrajDataset(2)
    dl = DataLoader(ds, batch_size=512, shuffle=False, collate_fn=collate_traj, num_workers=0)
    kinds = ["cp", "cv", "gru", "transformer"]
    models = {k: load_model(k) for k in ("gru", "transformer")}
    err = {k: [] for k in kinds}          # per-sample (FUT,) errors
    nbr, ep = [], []
    k_steps = torch.arange(1, FUT + 1, dtype=torch.float32) * DT

    for b in dl:
        hist = b["hist"].to(DEV)
        mask = b["mask"].to(DEV)
        fut = b["fut"].to(DEV)
        B = hist.shape[0]

        # constant position: stay at origin of the target frame
        pred_cp = torch.zeros_like(fut)
        # constant velocity
        v = hist[:, 0, -1, 2:4]
        pred_cv = v.unsqueeze(1) * k_steps.to(DEV).view(1, FUT, 1)
        preds = {"cp": pred_cp, "cv": pred_cv}
        preds["gru"] = models["gru"](hist[:, 0])
        preds["transformer"] = models["transformer"](hist, mask)

        for k in kinds:
            e = torch.linalg.norm(preds[k] - fut, dim=-1)     # (B, FUT)
            err[k].append(e.cpu().numpy())
        nbr.append(b["nbr"].numpy())
        ep.append(b["ep"].numpy())

    err = {k: np.concatenate(v, 0) for k, v in err.items()}     # (S, FUT)
    nbr = np.concatenate(nbr); ep = np.concatenate(ep)
    S = err["cv"].shape[0]

    summary, horizon_rows, inter_rows = {}, [], []
    bins = [("0", nbr == 0), ("1-2", (nbr >= 1) & (nbr <= 2)),
            ("3-5", (nbr >= 3) & (nbr <= 5)), ("6+", nbr >= 6)]
    for k in kinds:
        ade = err[k].mean(1); fde = err[k][:, -1]
        summary[k] = {
            "ADE": float(ade.mean()), "FDE": float(fde.mean()),
            "ADE_median": float(np.median(ade)), "FDE_median": float(np.median(fde)),
            "n": int(S),
        }
        horizon_rows.append({"model": k, **{f"h{j+1}": float(err[k][:, j].mean()) for j in range(FUT)}})
        for name, m in bins:
            inter_rows.append({"model": k, "neighbors": name, "n": int(m.sum()),
                               "ADE": float(ade[m].mean()), "FDE": float(fde[m].mean())})

    # paired significance: Transformer vs GRU (per-sample ADE, paired t-test)
    from scipy import stats
    t_g = err["gru"].mean(1); t_t = err["transformer"].mean(1)
    tt = stats.ttest_rel(t_t, t_g)
    ttest = {"t_stat": float(tt.statistic), "p_value": float(tt.pvalue),
             "mean_diff_m": float((t_t - t_g).mean())}

    # error by horizon relative to CV improvement
    out = {"n_test": int(S), "fut_steps": FUT, "dt_s": DT, "horizon_s": float(FUT * DT),
           "summary": summary, "transformer_vs_gru_ttest": ttest,
           "interaction_definition_m": NEIGHBOR_RADIUS}
    (OUT / "traj_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(horizon_rows).to_csv(OUT / "traj_error_by_horizon.csv", index=False)
    pd.DataFrame(inter_rows).to_csv(OUT / "traj_by_interaction.csv", index=False)
    np.savez_compressed(OUT / "traj_predictions.npz",
                        nbr=nbr, ep=ep, **{f"err_{k}": err[k] for k in kinds})
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
