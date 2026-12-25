"""Evaluate the BEV world model on held-out test episodes.

Compares, for the 8 future frames (0.5 s .. 4.0 s):
  - static      : repeat last context frame
  - latent_lin  : linear extrapolation of the last two context latents
  - world_model : GRU latent dynamics rolled out autoregressively (closed-loop)
  - ae_recon    : AE reconstruction of the ground-truth future (decoder ceiling)
Metrics: IoU / precision / recall on the occupancy grid, latent MSE,
predicted-vs-true occupancy ratio.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import OUT, WM_HIST, WM_FUT, WM_WIN, Z_DIM, BEV_H, BEV_W
from dataset import WMWorldDataset
from models import ConvAE, LatentDynamics

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CKPT = OUT / "checkpoints"


def iou_pr(pred, gt, eps=1e-6):
    """pred, gt: (N, H, W) bool/float tensors -> tp, fp, fn per sample."""
    p = pred.float(); g = gt.float()
    dims = tuple(range(1, p.dim()))
    tp = (p * g).sum(dim=dims)
    fp = (p * (1 - g)).sum(dim=dims)
    fn = ((1 - p) * g).sum(dim=dims)
    return tp, fp, fn


@torch.no_grad()
def main():
    ae = ConvAE().to(DEV)
    ae.load_state_dict(torch.load(CKPT / "wm_ae.pt", map_location=DEV))
    ae.eval()
    dyn = LatentDynamics(ae).to(DEV)
    dyn.load_state_dict(torch.load(CKPT / "wm_dyn.pt", map_location=DEV))
    dyn.eval()

    ds = WMWorldDataset(2)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    names = ["static", "latent_lin", "world_model", "ae_recon"]
    iou = {n: [[] for _ in range(WM_FUT)] for n in names}
    prec = {n: [[] for _ in range(WM_FUT)] for n in names}
    rec = {n: [[] for _ in range(WM_FUT)] for n in names}
    occ_ratio = {n: [[] for _ in range(WM_FUT)] for n in names}
    lat_mse = {n: [] for n in ("latent_lin", "world_model")}
    # reconstruction IoU over all frames (AE sanity)
    recon_iou_all = []
    # keep the first batch for the example figure
    examples = None

    for bi, b in enumerate(dl):
        fr = b["frames"].to(DEV)                      # (B, 12, 2, H, W)
        B = fr.shape[0]
        gt_all = fr[:, :, 0]                          # (B, 12, H, W)

        # context latents
        ctx = fr[:, :WM_HIST].flatten(0, 1)
        z_hist = ae.encode(ctx).view(B, WM_HIST, Z_DIM)
        # ground-truth future latents (for latent MSE / recon ceiling)
        futfr = fr[:, WM_HIST:].flatten(0, 1)
        z_true = ae.encode(futfr).view(B, WM_FUT, Z_DIM)

        preds = {}
        # static
        preds["static"] = gt_all[:, WM_HIST - 1].unsqueeze(1).expand(-1, WM_FUT, -1, -1)
        # latent linear extrapolation
        zl = z_hist[:, -2:].clone()
        zlin = zl[:, 1:2] + torch.arange(1, WM_FUT + 1, device=DEV, dtype=zl.dtype).view(1, -1, 1) * (zl[:, 1:2] - zl[:, 0:1])
        preds["latent_lin"] = (torch.sigmoid(dyn.decode(zlin.reshape(-1, Z_DIM))[:, 0]) > 0.5).view(B, WM_FUT, BEV_H, BEV_W)
        # world model: closed-loop latent rollout
        zhat = dyn.rollout_with_hidden(z_hist)        # (B, WM_FUT, Z)
        preds["world_model"] = (torch.sigmoid(dyn.decode(zhat.reshape(-1, Z_DIM))[:, 0]) > 0.5).view(B, WM_FUT, BEV_H, BEV_W)
        # AE reconstruction of ground-truth future (ceiling for the decoder)
        preds["ae_recon"] = (torch.sigmoid(dyn.decode(z_true.reshape(-1, Z_DIM))[:, 0]) > 0.5).view(B, WM_FUT, BEV_H, BEV_W)

        # latent MSE
        lat_mse["latent_lin"].append(((zlin - z_true) ** 2).mean(-1).cpu().numpy())
        lat_mse["world_model"].append(((zhat - z_true) ** 2).mean(-1).cpu().numpy())

        gt_fut = gt_all[:, WM_HIST:]                  # (B, 8, H, W)
        for n in names:
            for k in range(WM_FUT):
                tp, fp, fn = iou_pr(preds[n][:, k].bool(), gt_fut[:, k].bool())
                iou[n][k].append((tp / (tp + fp + fn + 1e-6)).cpu().numpy())
                prec[n][k].append((tp / (tp + fp + 1e-6)).cpu().numpy())
                rec[n][k].append((tp / (tp + fn + 1e-6)).cpu().numpy())
                occ_ratio[n][k].append((preds[n][:, k].float().mean(dim=(1, 2)) /
                                        (gt_fut[:, k].float().mean(dim=(1, 2)) + 1e-6)).cpu().numpy())

        with torch.no_grad():
            rec_all = dyn.decode(ae.encode(fr[:, :WM_WIN].flatten(0, 1)))[:, 0]
            tp, fp, fn = iou_pr(torch.sigmoid(rec_all) > 0.5, fr[:, :, 0].flatten(0, 1) > 0.5)
            recon_iou_all.append((tp / (tp + fp + fn + 1e-6)).cpu().numpy())

        if examples is None:
            examples = {
                "frames_gt": gt_all[:4].cpu().numpy(),
                "frames_model": preds["world_model"][:4].cpu().numpy(),
                "frames_recon": preds["ae_recon"][:4].cpu().numpy(),
                "frames_lin": preds["latent_lin"][:4].cpu().numpy(),
            }

    # ---------------- summaries ----------------
    def cat(x):
        return np.concatenate([np.stack(a, 0) for a in x], 0) if False else np.concatenate([np.asarray(a) for a in x], 0)

    res = {"n_test_windows": len(ds), "hist_frames": WM_HIST, "fut_frames": WM_FUT, "dt_s": 0.5,
           "bev_shape": [BEV_H, BEV_W], "z_dim": Z_DIM, "ae_recon_iou_all_frames": float(np.concatenate(recon_iou_all).mean()),
           "by_horizon": {}, "mean": {}}
    rows = []
    for n in names:
        for k in range(WM_FUT):
            rows.append({"model": n, "horizon": k + 1, "seconds": (k + 1) * 0.5,
                         "iou": float(cat(iou[n][k]).mean()),
                         "precision": float(cat(prec[n][k]).mean()),
                         "recall": float(cat(rec[n][k]).mean()),
                         "occ_ratio": float(cat(occ_ratio[n][k]).mean())})
        res["mean"][n] = {
            "iou": float(np.mean([cat(iou[n][k]).mean() for k in range(WM_FUT)])),
            "precision": float(np.mean([cat(prec[n][k]).mean() for k in range(WM_FUT)])),
            "recall": float(np.mean([cat(rec[n][k]).mean() for k in range(WM_FUT)])),
            "iou_h1": float(cat(iou[n][0]).mean()),
            "iou_h8": float(cat(iou[n][WM_FUT - 1]).mean()),
        }
    for n in ("latent_lin", "world_model"):
        lm = np.concatenate(lat_mse[n], 0)          # (N, WM_FUT)
        res["mean"][n]["latent_mse"] = float(lm.mean())
        res["mean"][n]["latent_mse_h1"] = float(lm[:, 0].mean())
        res["mean"][n]["latent_mse_h8"] = float(lm[:, -1].mean())

    pd.DataFrame(rows).to_csv(OUT / "wm_iou_by_horizon.csv", index=False)
    (OUT / "wm_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "wm_examples.npz", **examples)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
