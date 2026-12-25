"""PyTorch models: trajectory predictors and the lightweight BEV world model."""
import torch
import torch.nn as nn

from config import HIST, FUT, DT, WM_WIN, WM_HIST, WM_FUT, Z_DIM, BEV_H, BEV_W


# ---------------------------------------------------------------------------
# Trajectory prediction
# ---------------------------------------------------------------------------
class GRUPredictor(nn.Module):
    """Single-agent seq2seq baseline: (B, HIST, 4) -> (B, FUT, 2)."""

    def __init__(self, hidden=64, drop=0.0):
        super().__init__()
        self.gru = nn.GRU(4, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, 64), nn.GELU(),
                                  nn.Linear(64, FUT * 2))

    def forward(self, hist):
        # predict residual over the constant-velocity extrapolation
        x = hist.clone()
        x[..., 0:2] /= 50.0
        x[..., 2:4] /= 25.0
        out, _ = self.gru(x)
        res = self.head(out[:, -1]).view(-1, FUT, 2)
        v = hist[:, -1, 2:4]
        k = torch.arange(1, FUT + 1, device=hist.device, dtype=hist.dtype) * DT
        cv = v.unsqueeze(1) * k.view(1, FUT, 1)
        return cv + res


class SocialTransformer(nn.Module):
    """Multi-agent interaction model: per-agent GRU tokeniser + Transformer over
    agents (target token at index 0) + trajectory head."""

    def __init__(self, d=64, nhead=4, nlayers=2, ff=128, drop=0.0):
        super().__init__()
        self.in_proj = nn.Linear(4, 32)
        self.temporal = nn.GRU(32, d, batch_first=True)
        self.pos = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=ff, dropout=drop,
            batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, FUT * 2))

    def forward(self, hist, mask):
        B, A, T, _ = hist.shape
        x = hist.clone()
        x[..., 0:2] /= 50.0
        x[..., 2:4] /= 25.0
        z = self.in_proj(x).reshape(B * A, T, 32)
        h = self.temporal(z)[0][:, -1].reshape(B, A, -1)
        tok = h + self.pos(x[:, :, -1, :2])
        h = self.enc(tok, src_key_padding_mask=~mask)
        res = self.head(h[:, 0]).view(-1, FUT, 2)
        v = hist[:, 0, -1, 2:4]
        k = torch.arange(1, FUT + 1, device=hist.device, dtype=hist.dtype) * DT
        cv = v.unsqueeze(1) * k.view(1, FUT, 1)
        return cv + res


# ---------------------------------------------------------------------------
# BEV world model
# ---------------------------------------------------------------------------
class ConvAE(nn.Module):
    """Small convolutional auto-encoder: (B, C, H, W) <-> latent (B, Z)."""

    def __init__(self, in_ch=2, z_dim=Z_DIM, base=16):
        super().__init__()
        self.z_dim = z_dim
        c = base
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, c, 3, stride=2, padding=1), nn.GroupNorm(4, c), nn.GELU(),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1), nn.GroupNorm(4, c * 2), nn.GELU(),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.GroupNorm(8, c * 4), nn.GELU(),
            nn.Conv2d(c * 4, c * 4, 3, stride=2, padding=1), nn.GroupNorm(8, c * 4), nn.GELU(),
        )
        with torch.no_grad():
            feat = self.enc(torch.zeros(1, in_ch, BEV_H, BEV_W))
        self.feat_shape = feat.shape[1:]          # (C, h, w)
        n_flat = int(torch.tensor(self.feat_shape).prod())
        self.fc_enc = nn.Linear(n_flat, z_dim)
        self.fc_dec = nn.Linear(z_dim, n_flat)
        cf = self.feat_shape[0]
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(cf, cf, 4, stride=2, padding=1), nn.GroupNorm(8, cf), nn.GELU(),
            nn.ConvTranspose2d(cf, c * 2, 4, stride=2, padding=1), nn.GroupNorm(4, c * 2), nn.GELU(),
            nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1), nn.GroupNorm(4, c), nn.GELU(),
            nn.ConvTranspose2d(c, in_ch, 4, stride=2, padding=1),
        )

    def encode(self, x):
        return self.fc_enc(self.enc(x).flatten(1))

    def decode(self, z):
        h = self.fc_dec(z).view(-1, *self.feat_shape)
        return self.dec(h)[:, :, :BEV_H, :BEV_W]

    def forward(self, x):
        return self.decode(self.encode(x))


class LatentDynamics(nn.Module):
    """Latent world model: encodes WM_HIST context frames with the frozen AE,
    warms up a GRU over the context latents, then rolls out WM_FUT future latents
    autoregressively (prediction fed back as the next input)."""

    def __init__(self, ae: ConvAE, hid: int = 128):
        super().__init__()
        self.ae = ae
        self.hid = hid
        self.cell = nn.GRUCell(Z_DIM, hid)
        self.head = nn.Sequential(nn.Linear(hid, 128), nn.GELU(), nn.Linear(128, Z_DIM))

    def step(self, z_in, h):
        h = self.cell(z_in, h)
        return z_in + self.head(h), h          # residual latent update

    def encode_frames(self, frames):
        B, T = frames.shape[:2]
        z = self.ae.encode(frames.reshape(B * T, *frames.shape[2:]))
        return z.view(B, T, -1)

    def rollout_with_hidden(self, z_hist):
        """Consume context latents, return (B, WM_FUT, Z) future predictions."""
        B = z_hist.shape[0]
        h = torch.zeros(B, self.hid, device=z_hist.device, dtype=z_hist.dtype)
        zhat = None
        for k in range(z_hist.shape[1]):
            zhat, h = self.step(z_hist[:, k], h)
        zs = []
        cur = zhat
        for _ in range(WM_FUT):
            zs.append(cur)
            cur, h = self.step(cur, h)
        return torch.stack(zs, dim=1)

    def decode(self, z):
        return self.ae.decode(z.reshape(-1, Z_DIM))
