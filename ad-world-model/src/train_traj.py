"""Train trajectory-prediction models (GRU baseline / social Transformer)."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import OUT, BATCH
from dataset import TrajDataset, collate_traj
from models import GRUPredictor, SocialTransformer

CKPT = OUT / "checkpoints"
CKPT.mkdir(parents=True, exist_ok=True)


def predict(model, kind, hist, mask):
    if kind == "gru":
        return model(hist[:, 0])
    return model(hist, mask)


@torch.no_grad()
def eval_ade(model, kind, loader, device):
    model.eval()
    tot = 0
    ade = fde = 0.0
    for b in loader:
        hist = b["hist"].to(device)
        mask = b["mask"].to(device)
        fut = b["fut"].to(device)
        pred = predict(model, kind, hist, mask)
        err = torch.linalg.norm(pred - fut, dim=-1)          # (B, FUT)
        ade += err.mean(1).sum().item()
        fde += err[:, -1].sum().item()
        tot += err.shape[0]
    return ade / tot, fde / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["gru", "transformer"], default="gru")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train_n", type=int, default=80000)
    ap.add_argument("--val_n", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)

    tr = TrajDataset(0, max_n=args.train_n, seed=1)
    va = TrajDataset(1, max_n=args.val_n, seed=2)
    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True,
                           collate_fn=collate_traj, num_workers=0, drop_last=True)
    va_loader = DataLoader(va, batch_size=512, shuffle=False,
                           collate_fn=collate_traj, num_workers=0)

    model = SocialTransformer() if args.model == "transformer" else GRUPredictor()
    model.to(device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"model={args.model} params={nparam} device={device} train_n={len(tr)} val_n={len(va)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best = 1e9
    log = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        n = 0
        for b in tr_loader:
            hist = b["hist"].to(device, non_blocking=True)
            mask = b["mask"].to(device, non_blocking=True)
            fut = b["fut"].to(device, non_blocking=True)
            pred = predict(model, args.model, hist, mask)
            loss = F.mse_loss(pred, fut)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * hist.shape[0]
            n += hist.shape[0]
        sched.step()
        va_ade, va_fde = eval_ade(model, args.model, va_loader, device)
        flag = ""
        if va_ade < best:
            best = va_ade
            torch.save({"state_dict": model.state_dict(), "args": vars(args)}, CKPT / f"traj_{args.model}.pt")
            flag = " *"
        log.append({"epoch": ep, "train_mse": loss_sum / n, "val_ade": va_ade,
                    "val_fde": va_fde, "sec": round(time.time() - t0, 1)})
        print(f"[{args.model}] ep{ep:02d} mse={loss_sum / n:.2f} val_ade={va_ade:.3f} "
              f"val_fde={va_fde:.3f} ({time.time() - t0:.1f}s){flag}", flush=True)

    (OUT / f"traj_{args.model}_history.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[{args.model}] best val ADE {best:.3f} m -> {CKPT / f'traj_{args.model}.pt'}", flush=True)


if __name__ == "__main__":
    main()
