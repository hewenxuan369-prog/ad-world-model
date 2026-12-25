"""Figures for the BEV world model."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUT, FIG, WM_HIST, WM_FUT

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ev = json.loads((OUT / "wm_eval.json").read_text(encoding="utf-8"))
    hz = pd.read_csv(OUT / "wm_iou_by_horizon.csv")
    ex = np.load(OUT / "wm_examples.npz")
    names = {"static": "静止重复（基线）", "latent_lin": "潜空间线性外推",
             "world_model": "世界模型（GRU rollout）", "ae_recon": "AE 重建上界"}
    cols = {"static": "#9c9c9c", "latent_lin": "#c19f67", "world_model": "#4e7282", "ae_recon": "#5a8f5a"}

    # ---- 1. IoU-vs-horizon -----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    xs = np.arange(1, WM_FUT + 1) * 0.5
    for n in ["static", "latent_lin", "world_model", "ae_recon"]:
        d = hz[hz.model == n].sort_values("horizon")
        ax.plot(xs, d["iou"], marker="o", ms=3.5, lw=1.8, color=cols[n], label=names[n])
    ax.set_xlabel("预测步长（秒）"); ax.set_ylabel("BEV 占用栅格 IoU")
    ax.set_title("8 步 rollout：IoU 随预测步长变化", fontsize=10)
    ax.grid(alpha=.25); ax.legend(fontsize=8)

    ax = axes[1]
    for n, ls in (("world_model", "-"), ("ae_recon", "--")):
        d = hz[hz.model == n].sort_values("horizon")
        ax.plot(xs, d["precision"], marker="o", ms=3.5, lw=1.8, ls=ls, color=cols[n],
                label=f"{names[n]} 精确率")
        ax.plot(xs, d["recall"], marker="s", ms=3.5, lw=1.8, ls=ls, color=cols[n], alpha=.65,
                label=f"{names[n]} 召回率")
    ax.set_xlabel("预测步长（秒）"); ax.set_ylabel("占用像元 精确率 / 召回率")
    ax.set_title("占用预测的精确率与召回率", fontsize=10)
    ax.set_ylim(0, 1.02); ax.grid(alpha=.25); ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_wm_iou_horizon.png")
    plt.close(fig)

    # ---- 2. qualitative frames ------------------------------------------------
    import torch
    from config import Z_DIM
    from dataset import WMWorldDataset
    from models import ConvAE, LatentDynamics

    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = OUT / "checkpoints"
    ae = ConvAE().to(DEV)
    ae.load_state_dict(torch.load(ckpt / "wm_ae.pt", map_location=DEV))
    ae.eval()
    dyn = LatentDynamics(ae).to(DEV)
    dyn.load_state_dict(torch.load(ckpt / "wm_dyn.pt", map_location=DEV))
    dyn.eval()

    ds = WMWorldDataset(2)
    occ_counts = []
    for i in range(len(ds)):
        fr = ds[i]["frames"]
        occ_counts.append(float(fr[WM_HIST, 0].sum()))     # occupancy at first future frame
    order = np.argsort(occ_counts)[::-1][:3]
    pick = int(order[0])

    fr = ds[pick]["frames"].unsqueeze(0).to(DEV)
    with torch.no_grad():
        z_hist = ae.encode(fr[:, :WM_HIST].flatten(0, 1)).view(1, WM_HIST, Z_DIM)
        zhat = dyn.rollout_with_hidden(z_hist)
        pm = (torch.sigmoid(dyn.decode(zhat.reshape(-1, Z_DIM))[:, 0]) > 0.5).view(WM_FUT, 1, 18, 96).cpu().numpy()
        ztrue = ae.encode(fr[:, WM_HIST:].flatten(0, 1)).view(WM_FUT, 1, Z_DIM)
        pr = (torch.sigmoid(dyn.decode(ztrue.reshape(-1, Z_DIM))[:, 0]) > 0.5).view(WM_FUT, 1, 18, 96).cpu().numpy()
        gt = fr[0, WM_HIST:, 0].cpu().numpy()
    np.savez_compressed(OUT / "wm_example_best.npz", gt=gt, pred=pm[:, 0], recon=pr[:, 0],
                        meta=ds.idx[pick])
    hs = [0, 1, 3, 5, 7]
    fig, axes = plt.subplots(3, len(hs), figsize=(13, 3.0), dpi=170)
    rows = [("真实（GT）", gt, "gray_r"), ("世界模型（闭环 rollout）", pm[:, 0], "Blues"), ("AE 重建上界", pr[:, 0], "Greens")]
    for r, (name, arr, cmap) in enumerate(rows):
        for c, k in enumerate(hs):
            ax = axes[r, c]
            ax.imshow(np.flipud(arr[k]), cmap=cmap, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{(k + 1) * 0.5:.1f} s", fontsize=9)
        axes[r, 0].set_ylabel(name, fontsize=8)
    fig.suptitle("BEV 占用栅格预测示例（测试场景，按上下文车辆数选取；每一列为一个未来时刻）", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_wm_examples.png")
    plt.close(fig)

    # ---- 3. training curves ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), dpi=150)
    ae_log = json.loads((OUT / "wm_ae_history.json").read_text())
    axes[0].plot([r["epoch"] for r in ae_log], [r["train_loss"] for r in ae_log], color="#4e7282", lw=1.8, label="train")
    axes[0].plot([r["epoch"] for r in ae_log], [r["val_loss"] for r in ae_log], color="#b04a3a", lw=1.8, label="val")
    axes[0].set_yscale("log")
    axes[0].set_title("AE 训练损失（BCE + L1）", fontsize=10)
    axes[0].set_xlabel("epoch"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.25)
    dyn_log = json.loads((OUT / "wm_dyn_history.json").read_text())
    axes[1].plot([r["epoch"] for r in dyn_log], [r["train_mse"] for r in dyn_log], color="#4e7282", lw=1.8, label="train")
    axes[1].plot([r["epoch"] for r in dyn_log], [r["val_mse"] for r in dyn_log], color="#b04a3a", lw=1.8, label="val")
    axes[1].set_yscale("log")
    axes[1].set_title("潜空间动力学（GRU rollout）MSE", fontsize=10)
    axes[1].set_xlabel("epoch"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig7_wm_training.png")
    plt.close(fig)
    print("wm figures saved")


if __name__ == "__main__":
    main()
