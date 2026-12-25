"""Train the lightweight BEV world model.

Stage 1  AE  : convolutional auto-encoder, frames (2, 18, 96) -> z (64)
Stage 2  LAT : encode every world-model window with the frozen AE
Stage 3  DYN : GRU latent dynamics, rolled out autoregressively for 8 steps

Usage:  python src/train_world.py --stage all
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import (OUT, DATA, Z_DIM, WM_HIST, WM_FUT, WM_WIN, DEVICE,
                    EPOCHS_AE, EPOCHS_DYN, BATCH)
from dataset import BEVFrameDataset, WMWorldDataset
from models import ConvAE, LatentDynamics

CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def train_ae(epochs=EPOCHS_AE, n_train=24000, n_val=2000, batch=64, lr=1e-3):
    tr = BEVFrameDataset(0, n=n_train, seed=0)
    va = BEVFrameDataset(1, n=n_val, seed=1)
    tr_l = DataLoader(tr, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    va_l = DataLoader(va, batch_size=128, shuffle=False, num_workers=0)

    ae = ConvAE().to(DEV)
    opt = torch.optim.AdamW(ae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = 1e9
    log = []

    @torch.no_grad()
    def val_loss():
        ae.eval()
        tot = n = 0
        for x in va_l:
            x = x.to(DEV)
            out = ae(x)
            occ = (out[:, 0] > 0).float().mean().item()
            l = F.binary_cross_entropy_with_logits(out[:, 0], x[:, 0]) + \
                F.l1_loss(torch.sigmoid(out[:, 1]), x[:, 1])
            tot += l.item() * x.shape[0]
            n += x.shape[0]
        return tot / n

    for ep in range(1, epochs + 1):
        t0 = time.time()
        ae.train()
        tot = n = 0
        for x in tr_l:
            x = x.to(DEV)
            out = ae(x)
            loss = F.binary_cross_entropy_with_logits(out[:, 0], x[:, 0]) + \
                   F.l1_loss(torch.sigmoid(out[:, 1]), x[:, 1])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * x.shape[0]
            n += x.shape[0]
        sched.step()
        vl = val_loss()
        flag = ""
        if vl < best:
            best = vl
            torch.save(ae.state_dict(), CKPT / "wm_ae.pt")
            flag = " *"
        log.append({"epoch": ep, "train_loss": tot / n, "val_loss": vl})
        print(f"[ae] ep{ep:02d} train {tot / n:.4f} val {vl:.4f} ({time.time() - t0:.1f}s){flag}", flush=True)
    (OUT / "wm_ae_history.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("[ae] best val loss", round(best, 4))


def encode_latents():
    ae = ConvAE().to(DEV)
    ae.load_state_dict(torch.load(CKPT / "wm_ae.pt", map_location=DEV))
    ae.eval()
    stats = {}
    for split, name in ((0, "train"), (1, "val"), (2, "test")):
        ds = WMWorldDataset(split)
        dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        Z, EP, T0 = [], [], []
        with torch.no_grad():
            for b in dl:
                fr = b["frames"].to(DEV)                 # (B, T, 2, H, W)
                B, T = fr.shape[:2]
                z = ae.encode(fr.flatten(0, 1)).view(B, T, -1)
                Z.append(z.cpu().numpy())
                EP.append(b["meta"][:, 0].numpy())
                T0.append(b["meta"][:, 1].numpy())
        Z = np.concatenate(Z); EP = np.concatenate(EP); T0 = np.concatenate(T0)
        np.savez_compressed(DATA / f"wm_latents_{name}.npz", z=Z, ep=EP, t0=T0)
        stats[name] = {"windows": int(len(Z)), "shape": list(Z.shape[1:]),
                       "latent_std": float(Z.std())}
        print(f"[latents] {name}: {stats[name]}", flush=True)
    (OUT / "wm_latents_info.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


def train_dynamics(epochs=EPOCHS_DYN, batch=128, lr=1e-3):
    tr = np.load(DATA / "wm_latents_train.npz")["z"]
    va = np.load(DATA / "wm_latents_val.npz")["z"]
    tr_t = torch.from_numpy(tr).float()
    va_t = torch.from_numpy(va).float()

    ae = ConvAE().to(DEV)
    ae.load_state_dict(torch.load(CKPT / "wm_ae.pt", map_location=DEV))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    dyn = LatentDynamics(ae).to(DEV)
    opt = torch.optim.AdamW(dyn.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    def make_loader(z, shuffle):
        ds = TensorDataset(z[:, :WM_HIST], z[:, WM_HIST:WM_WIN])
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0, drop_last=shuffle)

    tr_l = make_loader(tr_t, True)
    va_l = make_loader(va_t, False)

    @torch.no_grad()
    def val_mse():
        dyn.eval()
        tot = n = 0
        for zh, zf in va_l:
            zh, zf = zh.to(DEV), zf.to(DEV)
            pred = dyn.rollout_with_hidden(zh)
            tot += F.mse_loss(pred, zf, reduction="mean").item() * zh.shape[0]
            n += zh.shape[0]
        return tot / n

    best = 1e9
    log = []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        dyn.train()
        tot = n = 0
        for zh, zf in tr_l:
            zh, zf = zh.to(DEV), zf.to(DEV)
            pred = dyn.rollout_with_hidden(zh)
            loss = F.mse_loss(pred, zf)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * zh.shape[0]
            n += zh.shape[0]
        sched.step()
        vl = val_mse()
        flag = ""
        if vl < best:
            best = vl
            torch.save(dyn.state_dict(), CKPT / "wm_dyn.pt")
            flag = " *"
        log.append({"epoch": ep, "train_mse": tot / n, "val_mse": vl})
        print(f"[dyn] ep{ep:02d} train {tot / n:.4f} val {vl:.4f} ({time.time() - t0:.1f}s){flag}", flush=True)
    (OUT / "wm_dyn_history.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print("[dyn] best val MSE", round(best, 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ae", "latents", "dyn", "all"], default="all")
    ap.add_argument("--ae_epochs", type=int, default=EPOCHS_AE)
    ap.add_argument("--dyn_epochs", type=int, default=EPOCHS_DYN)
    args = ap.parse_args()
    if args.stage in ("ae", "all"):
        train_ae(epochs=args.ae_epochs)
    if args.stage in ("latents", "all"):
        encode_latents()
    if args.stage in ("dyn", "all"):
        train_dynamics(epochs=args.dyn_epochs)
