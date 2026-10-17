"""DDPM scenario generator and shared neural utilities.

DDPM uses complete, overlapping 168-hour training windows and a dilated
one-dimensional convolutional denoiser. Generated paths have shape (K, 168, N).
The strategy and differentiable-sorting helpers are also used by the Tail-GAN
audit modules; they do not form part of the DDPM training objective.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H = 168


# Choose the available execution device for neural model tensors.


def device():
    return (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else torch.device("cpu")
    )


# Extract complete windows without crossing a missing hour or segment boundary.


def training_windows(x, seg, H=H, stride=1):
    """All windows of H consecutive complete hours (same segment)."""
    T = len(seg)
    run = np.zeros(T, dtype=int)
    for t in range(T - 1, -1, -1):
        if seg[t] < 0:
            run[t] = 0
        elif t + 1 < T and seg[t + 1] == seg[t]:
            run[t] = run[t + 1] + 1
        else:
            run[t] = 1
    starts = np.where(run >= H)[0][::stride]
    W = np.stack([x[s : s + H] for s in starts]).astype(np.float32)
    return W


# ============================================================== Tail-GAN parts
def neural_sort(s, tau=0.01):
    """Deterministic NeuralSort relaxation (Grover et al. 2019).
    s: (K, B) scores -> relaxed permutation applied to s, ascending order."""
    K, B = s.shape
    s = s.unsqueeze(-1)  # K,B,1
    A = (s - s.transpose(1, 2)).abs()  # K,B,B
    one = torch.ones(B, 1, device=s.device)
    Bv = A @ one  # K,B,1
    scaling = (B + 1 - 2 * (torch.arange(B, device=s.device) + 1)).float()  # B
    C = s @ scaling.view(1, B)  # K,B,B   [k, i, j] = s_i * scaling_j
    P_max = (C - Bv).transpose(1, 2)  # K,B,B
    P_hat = F.softmax(P_max / tau, dim=-1)
    out = (P_hat @ s).squeeze(-1)  # descending
    return out.flip(-1)


class Strategies:
    """Benchmark strategies on scaled-return paths x (B, H, N); terminal PnL."""

    def __init__(self, N, train_windows, n_static=30, wh=10, seed=12345):
        rng = np.random.default_rng(seed)
        Wl = rng.standard_normal((n_static, N))
        Wl *= rng.random((n_static, N)) < 0.9
        Wl /= np.abs(Wl).sum(axis=1, keepdims=True)
        self.static = torch.tensor(np.vstack([np.eye(N), Wl]), dtype=torch.float32)
        self.wh = wh
        # thresholds from training z-scores (31st / 69th percentiles)
        xt = torch.tensor(train_windows[:2000])
        zmr, ztf = self._signals(xt)
        self.mr_lo, self.mr_hi = [
            float(torch.quantile(zmr[torch.isfinite(zmr)][:2_000_000], q))
            for q in (0.31, 0.69)
        ]
        self.tf_lo, self.tf_hi = [
            float(torch.quantile(ztf[torch.isfinite(ztf)][:2_000_000], q))
            for q in (0.31, 0.69)
        ]
        self.n = self.static.shape[0] + 2 * N

    def _signals(self, x):
        """Rolling statistics via cumulative sums (same definitions as before):
        zmr_t = (p_t - MA_wh(p)_t) / sd_wh(x)_t,  ztf_t = (MA_wh - MA_2wh)(p)_t / sd_wh(x)_t.
        """
        wh = self.wh
        p = torch.cumsum(x, dim=1).permute(0, 2, 1)  # B,N,H
        xr = x.permute(0, 2, 1)
        z0 = torch.zeros_like(p[:, :, :1])
        cp = torch.cat([z0, torch.cumsum(p, dim=2)], dim=2)
        ma1 = (
            cp[:, :, wh:] - cp[:, :, :-wh]
        ) / wh  # length H-wh+1, ends at t = wh-1..H-1
        ma2 = (cp[:, :, 2 * wh :] - cp[:, :, : -2 * wh]) / (2 * wh)  # length H-2wh+1
        cx = torch.cat([z0, torch.cumsum(xr, dim=2)], dim=2)
        cx2 = torch.cat([z0, torch.cumsum(xr**2, dim=2)], dim=2)
        m = (cx[:, :, wh:] - cx[:, :, :-wh]) / wh
        v = ((cx2[:, :, wh:] - cx2[:, :, :-wh]) - wh * m**2) / (wh - 1)
        sd = v.clamp_min(0).sqrt() + 1e-6
        cur = p[:, :, wh - 1 :]
        zmr = (cur - ma1) / sd
        ztf = (ma1[:, :, wh:] - ma2) / sd[:, :, wh:]
        return zmr, ztf

    def pnl(self, x):
        st = self.static.to(x.device)
        tot = x.sum(dim=1)  # B,N
        p_static = tot @ st.T  # B,S
        zmr, ztf = self._signals(x)
        wh = self.wh
        pos_mr = torch.where(
            zmr > self.mr_hi, -1.0, torch.where(zmr < self.mr_lo, 1.0, 0.0)
        )
        pos_tf = torch.where(
            ztf > self.tf_hi, 1.0, torch.where(ztf < self.tf_lo, -1.0, 0.0)
        )
        xr = x.permute(0, 2, 1)  # B,N,H
        # position decided at hour t is applied to the return of hour t+1
        p_mr = (pos_mr[:, :, :-1] * xr[:, :, wh:]).sum(-1)
        p_tf = (pos_tf[:, :, :-1] * xr[:, :, 2 * wh :]).sum(-1)
        return torch.cat([p_static, p_mr, p_tf], dim=1)  # B, n_strat


# ===================================================================== DDPM
# Encode diffusion time steps with sinusoidal features.


class StepEmb(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))

    def forward(self, t):
        half = self.d // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=1))


# Apply a dilated residual convolution conditioned on the diffusion step.


class ResBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.conv = nn.Conv1d(ch, 2 * ch, 3, padding=dil, dilation=dil)
        self.temb = nn.Linear(ch, ch)
        self.out = nn.Conv1d(ch, 2 * ch, 1)
        self.norm = nn.GroupNorm(8, ch)

    def forward(self, h, te):
        y = self.norm(h) + self.temb(te)[:, :, None]
        y = self.conv(y)
        a, b = y.chunk(2, dim=1)
        y = torch.tanh(a) * torch.sigmoid(b)
        y = self.out(y)
        res, skip = y.chunk(2, dim=1)
        return (h + res) / math.sqrt(2), skip


# Predict clean return paths with a stack of dilated residual blocks.


class Denoiser(nn.Module):
    def __init__(self, N, ch=96, dils=(1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8, 16)):
        super().__init__()
        self.inp = nn.Conv1d(N, ch, 1)
        self.emb = StepEmb(ch)
        self.blocks = nn.ModuleList([ResBlock(ch, d) for d in dils])
        self.head = nn.Sequential(
            nn.SiLU(), nn.Conv1d(ch, ch, 1), nn.SiLU(), nn.Conv1d(ch, N, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, t):  # x: B,N,H
        h = self.inp(x)
        te = self.emb(t)
        skips = 0
        for b in self.blocks:
            h, s = b(h, te)
            skips = skips + s
        return self.head(skips / math.sqrt(len(self.blocks)))


# Construct the cosine diffusion noise schedule.


def cosine_betas(T, s=0.008):
    steps = np.arange(T + 1) / T
    f = np.cos((steps + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    return np.clip(1 - ab[1:] / ab[:-1], 1e-5, 0.999)


# Train the path denoiser and draw samples by reverse diffusion.


class DDPM:
    name = "DDPM"

    def __init__(self, iters=20000, batch=128, lr=2e-4, T=200, ch=96, transform="none"):
        self.cfg = dict(
            iters=iters, batch=batch, lr=lr, T=T, ch=ch, transform=transform
        )

    # fixed marginal transform option (decided in the pilot, applied identically to all windows)
    def _fwd(self, x):
        return np.arcsinh(x) if self.cfg["transform"] == "asinh" else x

    def _inv(self, y):
        return np.sinh(y) if self.cfg["transform"] == "asinh" else y

    def fit(self, x, seg, seed=1, log=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = device()
        c = self.cfg
        Wn = self._fwd(training_windows(x, seg)).astype(np.float32)
        N = Wn.shape[2]
        self.sd = float(Wn.std())
        # x0 clipping bound for sampling: 1.5 x largest absolute training value (normalised units)
        self.clip = 1.5 * float(np.abs(Wn).max()) / self.sd
        # Store paths as batch-by-asset-by-hour tensors for convolution.
        data = (
            torch.tensor(Wn / self.sd, device=dev).permute(0, 2, 1).contiguous()
        )  # M,N,H
        betas = torch.tensor(cosine_betas(c["T"]), dtype=torch.float32, device=dev)
        alphas = 1 - betas
        ab = torch.cumprod(alphas, 0)
        self.betas, self.alphas, self.ab = betas, alphas, ab
        net = Denoiser(N, ch=c["ch"]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["iters"])
        ema = [p.detach().clone() for p in net.parameters()]
        gen = torch.Generator(device="cpu").manual_seed(seed)
        t0 = time.time()
        hist = []
        # Train on randomly sampled paths and diffusion times.
        for it in range(c["iters"]):
            idx = torch.randint(0, data.shape[0], (c["batch"],), generator=gen).to(dev)
            x0 = data[idx]
            t = torch.randint(0, c["T"], (c["batch"],), generator=gen).to(dev)
            eps = torch.randn(x0.shape, generator=gen).to(dev)
            a = ab[t].sqrt()[:, None, None]
            s = (1 - ab[t]).sqrt()[:, None, None]
            loss = F.mse_loss(net(a * x0 + s * eps, t), eps)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for e_, p in zip(ema, net.parameters()):
                    e_.mul_(0.999).add_(p.detach(), alpha=0.001)
            if it % 1000 == 0 or it == c["iters"] - 1:
                hist.append((it, float(loss)))
                if log:
                    log(f"DDPM it {it} loss {float(loss):.4f}")
        with torch.no_grad():
            for e_, p in zip(ema, net.parameters()):
                p.copy_(e_)
        self.net = net.eval()
        self.dev = dev
        self.N = N
        self.info = {
            "train_windows": int(len(Wn)),
            "seconds": time.time() - t0,
            "params": sum(p.numel() for p in net.parameters()),
            "loss_hist": hist,
            **c,
            "device": str(dev),
        }
        return self

    @torch.no_grad()
    def sample(self, K, seed, chunk=512):
        g = torch.Generator(device="cpu").manual_seed(seed)
        out = []
        T = self.cfg["T"]
        for k0 in range(0, K, chunk):
            b = min(chunk, K - k0)
            xt = torch.randn((b, self.N, H), generator=g).to(self.dev)
            for t in range(T - 1, -1, -1):
                tt = torch.full((b,), t, device=self.dev, dtype=torch.long)
                eps = self.net(xt, tt)
                a, ab_ = self.alphas[t], self.ab[t]
                ab_prev = (
                    self.ab[t - 1] if t > 0 else torch.tensor(1.0, device=self.dev)
                )
                # x0-parametrised posterior mean with clipping of the x0 prediction
                x0 = ((xt - (1 - ab_).sqrt() * eps) / ab_.sqrt()).clamp(
                    -self.clip, self.clip
                )
                mean = (self.betas[t] * ab_prev.sqrt() / (1 - ab_)) * x0 + (
                    (1 - ab_prev) * a.sqrt() / (1 - ab_)
                ) * xt
                if t > 0:
                    var = self.betas[t] * (1 - ab_prev) / (1 - ab_)
                    xt = mean + var.sqrt() * torch.randn(
                        (b, self.N, H), generator=g
                    ).to(self.dev)
                else:
                    xt = x0
            out.append(xt.permute(0, 2, 1).cpu().numpy() * self.sd)
        return self._inv(np.concatenate(out)).astype(np.float32)
