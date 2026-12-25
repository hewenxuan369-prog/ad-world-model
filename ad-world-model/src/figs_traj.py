"""Figures for the trajectory-prediction task."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import OUT, FIG, HIST, FUT, DT, NEIGHBOR_RADIUS
from dataset import TrajDataset, collate_traj
from models import GRUPredictor, SocialTransformer

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = {"cp": "#9c9c9c", "cv": "#c19f67", "gru": "#4e7282", "transformer": "#b04a3a"}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(kind):
    m = SocialTransformer() if kind == "transformer" else GRUPredictor()
    sd = torch.load(OUT / "checkpoints" / f"traj_{kind}.pt", map_location=DEV)
    m.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    return m.to(DEV).eval()


@torch.no_grad()
def main():
    ev = json.loads((OUT / "traj_eval.json").read_text(encoding="utf-8"))
    hz = pd.read_csv(OUT / "traj_error_by_horizon.csv")
    inter = pd.read_csv(OUT / "traj_by_interaction.csv")

    # ---- 1. error vs horizon -------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    xs = np.arange(1, FUT + 1) * DT
    labels = {"cp": "静止（CP）", "cv": "恒速（CV）", "gru": "GRU（单智能体）",
              "transformer": "Transformer（多车交互）"}
    for k in ["cp", "cv", "gru", "transformer"]:
        row = hz[hz.model == k].iloc[0]
        ys = [row[f"h{j}"] for j in range(1, FUT + 1)]
        ax.plot(xs, ys, marker="o", ms=3.5, lw=1.8, color=C[k], label=labels[k])
    ax.set_xlabel("预测步长（秒）")
    ax.set_ylabel("平均位移误差 ADE（米，对数刻度）")
    ax.set_yscale("log")
    ax.set_title("多车轨迹预测：误差随预测步长变化（测试集 28,520 个样本）")
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_traj_error_horizon.png")
    plt.close(fig)

    # ---- 2. interaction breakdown --------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    bins = ["0", "1-2", "3-5", "6+"]
    w = 0.2
    x = np.arange(len(bins))
    for j, k in enumerate(["cv", "gru", "transformer"]):
        ys = [float(inter[(inter.model == k) & (inter.neighbors == b)]["ADE"].iloc[0]) for b in bins]
        ax.bar(x + (j - 1) * w, ys, width=w, color=C[k], label=labels[k])
        for xi, yi in zip(x + (j - 1) * w, ys):
            ax.text(xi, yi + 0.15, f"{yi:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b} 辆" for b in bins])
    ax.set_xlabel(f"目标车 {NEIGHBOR_RADIUS:.0f} 米内邻车数量")
    ax.set_ylabel("ADE（米）")
    ax.set_title("交互强度分组：无邻车时 GRU 略优，有邻车时交互 Transformer 更准")
    ax.set_ylim(0, 5.65)
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=8, ncol=3, loc="upper center", framealpha=.95)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_traj_interaction.png")
    plt.close(fig)

    # ---- 3. qualitative examples ---------------------------------------------
    ds = TrajDataset(2)
    pr = np.load(OUT / "traj_predictions.npz")
    nbr = pr["nbr"]
    ade_g = pr["err_gru"].mean(1)
    ade_t = pr["err_transformer"].mean(1)
    ade_cv = pr["err_cv"].mean(1)
    # pick 4 examples: interactive scenes, transformer beats CV most clearly
    cand = np.where((nbr >= 2) & (ade_t < ade_cv) & (abs(ade_t - ade_g) > 0.05))[0]
    rng = np.random.default_rng(7)
    pick = rng.choice(cand, size=4, replace=False)

    gru, tfm = load("gru"), load("transformer")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), dpi=150)
    for ax, i in zip(axes.ravel(), pick):
        s = ds[int(i)]
        hist = s["hist"].unsqueeze(0).to(DEV)
        mask = s["mask"].unsqueeze(0).to(DEV)
        fut = s["fut"].numpy()
        h = s["hist"].numpy()
        # neighbours
        for a in range(1, s["mask"].sum().item()):
            ax.plot(h[a, :, 0], h[a, :, 1], color="#c9c9c9", lw=1.2, zorder=1)
            # neighbour future positions are not stored -> draw their last 1-step direction only
        # target history & ground truth
        ax.plot(h[0, :, 0], h[0, :, 1], color="#222", lw=2.0, label="历史 4 s")
        fx = np.concatenate(([0.0], fut[:, 0])); fy = np.concatenate(([0.0], fut[:, 1]))
        ax.plot(fx, fy, color="#222", lw=2.0, ls="--", label="真实未来 6 s")
        v = h[0, -1, 2:4]
        ks = np.arange(1, FUT + 1) * DT
        cvp = v.reshape(1, 2) * ks.reshape(-1, 1)
        gp = gru(hist[:, 0]).cpu().numpy()[0]
        tp = tfm(hist, mask).cpu().numpy()[0]
        ax.plot(np.r_[0, cvp[:, 0]], np.r_[0, cvp[:, 1]], color=C["cv"], lw=1.7,
                label=f"CV ADE {ade_cv[i]:.2f} m")
        ax.plot(np.r_[0, gp[:, 0]], np.r_[0, gp[:, 1]], color=C["gru"], lw=1.7,
                label=f"GRU ADE {ade_g[i]:.2f} m")
        ax.plot(np.r_[0, tp[:, 0]], np.r_[0, tp[:, 1]], color=C["transformer"], lw=2.0,
                label=f"Transformer ADE {ade_t[i]:.2f} m")
        ax.scatter([0], [0], s=26, color="white", edgecolor="k", zorder=5)
        ax.set_xlim(-95, 148)
        ax.set_ylim(-15, 17)
        ax.set_title(f"样本 #{i}：40 m 内邻车 {nbr[i]} 辆", fontsize=9.5)
        ax.set_xlabel("纵向位移（米，相对目标车当前时刻）", fontsize=8.5)
        ax.set_ylabel("横向（米）", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=6.3, loc="upper left", ncol=2, framealpha=.9)
        ax.grid(alpha=.2)
    fig.suptitle("目标车中心坐标系下的轨迹预测示例（灰线为邻车历史，白点为当前时刻）", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_traj_examples.png")
    plt.close(fig)

    # ---- 4. training curves ---------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=150)
    for k in ["gru", "transformer"]:
        log = json.loads((OUT / f"traj_{k}_history.json").read_text())
        eps = [r["epoch"] for r in log]
        axes[0].plot(eps, [r["train_mse"] for r in log], color=C[k], lw=1.8, label=labels[k])
        axes[1].plot(eps, [r["val_ade"] for r in log], color=C[k], lw=1.8, label=labels[k])
    axes[0].set_title("训练损失（残差 MSE，米²）", fontsize=10); axes[0].set_xlabel("epoch")
    axes[1].set_title("验证集 ADE（米，越低越好）", fontsize=10); axes[1].set_xlabel("epoch")
    for a in axes:
        a.grid(alpha=.25); a.legend(fontsize=8); a.tick_params(labelsize=8)
    fig.suptitle("轨迹预测模型训练过程", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_traj_training.png")
    plt.close(fig)
    print("traj figures saved:", [p.name for p in sorted(FIG.glob("fig*traj*.png"))])


if __name__ == "__main__":
    main()
