"""AUDIT MATERIAL — Tail-GAN, author-aligned reimplementation (v3). This implementation did not pass the
prespecified benchmark audit (PROTOCOL.md, Change 5) and is not part of the method comparison.

Tail-GAN, author-aligned reimplementation (v3).

Written for this study after an implementation audit against the authors' public
repository (github.com/chaozhang-ox/Tail-GAN, commit bfbe950; read for comparison only,
no code copied). Differences from v2 that the audit identified and v3 corrects:
  * scale: the generator produces *price increments* in raw return units (prices start at
    1, P_t = 1 + cumsum), strategy PnL uses capital Cap = 10, so VaR/ES are O(1) as in
    the reference implementation (v2 used standardised returns, ~14x larger PnL);
  * outputs are clamped to [-1, 1] as in the reference implementation;
  * the discriminator's (VaR, ES) output is projected onto {W v <= e} (alpha < 0.5),
    the region on which the quadratic Fissler-Ziegel score is well behaved;
  * strategies: buy-and-hold per asset, 50 random long-short static portfolios (normal
    weights, ~90% non-zero, L1-normalised), mean-reversion and trend-following rules with
    entry at threshold crossings and exit at zero crossings (position hysteresis), z-scores
    (P_t - mean(P_0..P_WH))/0.01 and (MA_WH - MA_2WH)/0.01, thresholds = 31st/69th
    percentiles of training z-scores, WH = 10, Cap = 10;
  * batch size 1,000 and latent Student-t(5) noise of dimension 1,000;
  * checkpoint selection on training data only: every `eval_every` iterations the
    generator's target error (relative error of 5% VaR and ES of the strategy PnLs vs the
    training windows) is computed and the best checkpoint is kept (analogue of the
    authors' screening of ensemble members by training loss).
Remaining deviations: no 10-member ensemble; far fewer iterations (computing budget);
learning rates tuned on validation data for the reduced budget.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gens_neural import neural_sort, device, training_windows  # noqa: E402


def fz_score_quant(v, e, x, alpha=0.05, W=10.0):
    """Quadratic FZ score: H1(v) = -W v^2/2, H2(e) = alpha e^2/2 (alpha < 0.5). v, e: (S,), x: (B,S)."""
    ind = (x <= v).float()
    G1 = lambda u: -W * u**2 / 2  # noqa: E731
    s = (
        (ind - alpha) * (G1(v) - G1(x))
        + (1 / alpha) * (alpha * e) * ind * (v - x)
        + (alpha * e) * (e - v)
        - alpha * e**2 / 2
    )
    return s.mean()


def project_ve(v, e, W=10.0):
    """Euclidean projection of (v, e) onto the half-plane {e >= W v} when violated."""
    bad = (W * v >= e).float()
    vp = (v + W * e) / (1 + W**2)
    return (1 - bad) * v + bad * vp, (1 - bad) * e + bad * W * vp


class StrategiesV3:
    def __init__(
        self, N, H, train_inc, n_static=50, WH=10, Cap=10.0, seed=12345, dev="cpu"
    ):
        rng = np.random.default_rng(seed)
        Wl = rng.standard_normal((N, n_static)) * (rng.random((N, n_static)) < 0.9)
        Wl /= np.abs(Wl).sum(axis=0, keepdims=True)
        self.static = torch.tensor(Wl, dtype=torch.float32, device=dev)
        self.WH, self.Cap, self.N, self.H = WH, Cap, N, H
        with torch.no_grad():
            P = self.prices(
                torch.tensor(np.asarray(train_inc[:2000], dtype=np.float32), device=dev)
            )
            zmr, ztf = self.zscores(P)
            q = lambda z, p: torch.quantile(
                z.permute(1, 0, 2).reshape(N, -1).cpu(), p, dim=1
            ).to(
                dev
            )  # noqa: E731
            self.mr_lo, self.mr_hi = q(zmr, 0.31), q(zmr, 0.69)
            self.tf_lo, self.tf_hi = q(ztf, 0.31), q(ztf, 0.69)
        self.n = N + n_static + 2 * N

    def prices(self, inc):  # inc: B,H,N -> B,N,H+1
        x = inc.permute(0, 2, 1)
        return torch.cat(
            [torch.ones_like(x[:, :, :1]), 1 + torch.cumsum(x, dim=2)], dim=2
        )

    def zscores(self, P):
        WH = self.WH
        zmr = (P - P[:, :, : WH + 1].mean(dim=2, keepdim=True)) / 0.01

        def ma(P, w):
            c = torch.cumsum(F.pad(P, (1, 0)), dim=2)
            out = P.clone()
            out[:, :, w - 1 :] = (c[:, :, w:] - c[:, :, :-w]) / w
            return out

        ztf = (ma(P, WH) - ma(P, 2 * WH)) / 0.01
        return zmr, ztf

    @staticmethod
    def _positions(z, lo_enter_short, hi_enter_long, mode):
        """State machine on CPU (numpy): enter at threshold crossings, clear at zero crossings.
        mode 'MR': short when z crosses above hi, long when z crosses below lo.
        mode 'TF': short when z crosses below lo, long when z crosses above hi.
        z: (B,N,T) tensor; thresholds: (N,) tensors. Returns positions (B,N,T) on z.device.
        """
        zz = z.detach().float().cpu().numpy()
        lo = lo_enter_short.detach().cpu().numpy()[None, :]
        hi = hi_enter_long.detach().cpu().numpy()[None, :]
        B, N, T = zz.shape
        pos = np.zeros((B, N, T), dtype=np.float32)
        cur = np.zeros((B, N), dtype=np.float32)
        for t in range(1, T):
            zp, zn = zz[:, :, t - 1], zz[:, :, t]
            zero = ((zp < 0) & (zn >= 0)) | ((zp > 0) & (zn <= 0))
            cur[zero] = 0
            if mode == "MR":
                es = (zp < hi) & (zn >= hi)
                el = (zp > lo) & (zn <= lo)
            else:
                es = (zp > lo) & (zn <= lo)
                el = (zp < hi) & (zn >= hi)
            cur[es & (cur == 0)] = -1
            cur[el & (cur == 0)] = 1
            pos[:, :, t] = cur
        pos[:, :, -1] = 0
        return torch.tensor(pos, device=z.device)

    def pnl(self, inc):
        P = self.prices(inc)  # B,N,H+1
        bh = self.Cap * (P[:, :, -1] - P[:, :, 0])
        Ps = torch.einsum("bnt,ns->bst", P, self.static)
        st = self.Cap * (Ps[:, :, -1] - Ps[:, :, 0])
        with torch.no_grad():
            zmr, ztf = self.zscores(P)
            pmr = self._positions(zmr, self.mr_lo, self.mr_hi, "MR")
            ptf = self._positions(ztf, self.tf_lo, self.tf_hi, "TF")
        dP = P[:, :, 1:] - P[:, :, :-1]
        mr = (self.Cap * pmr[:, :, :-1] * dP).sum(dim=2)
        tf = (self.Cap * ptf[:, :, :-1] * dP).sum(dim=2)
        return torch.cat([bh, st, mr, tf], dim=1)


class GenV3(nn.Module):
    def __init__(self, N, H, zdim=1000, out_scale=None, clip=1.0):
        super().__init__()
        self.N, self.H, self.zdim = N, H, zdim
        # optional output scaling (protocol change 5a): standardised increments times per-asset sd
        self.register_buffer(
            "scale",
            (
                torch.ones(N)
                if out_scale is None
                else torch.tensor(out_scale, dtype=torch.float32)
            ),
        )
        self.clip = clip
        blk = (
            lambda i, o, bn: [nn.Linear(i, o)]
            + ([nn.BatchNorm1d(o, 0.8)] if bn else [])
            + [nn.LeakyReLU(0.2)]
        )  # noqa: E731
        self.net = nn.Sequential(
            *blk(zdim, 128, False),
            *blk(128, 256, True),
            *blk(256, 512, True),
            *blk(512, 1024, True),
            nn.Linear(1024, H * N),
        )

    def noise(self, B, dev):
        g = torch.randn(B, self.zdim, 6, device=dev)
        return g[..., 0] / (g[..., 1:].pow(2).mean(-1)).sqrt()

    def forward(self, z):
        return (
            torch.clamp(self.net(z), -self.clip, self.clip).view(-1, self.H, self.N)
            * self.scale
        )


class DiscV3(nn.Module):
    def __init__(self, B, W=10.0):
        super().__init__()
        self.W = W
        self.net = nn.Sequential(
            nn.Linear(B, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, pnl, temp=0.01):
        o = self.net(neural_sort(pnl.T.contiguous(), tau=temp))
        return project_ve(o[:, 0], o[:, 1], self.W)


def var_es_np(p, a=0.05):
    q = np.quantile(p, a, axis=0)
    return q, np.array([p[p[:, j] <= q[j], j].mean() for j in range(p.shape[1])])


def target_error(pf, vr, er):
    vf, ef = var_es_np(pf)
    return float(np.mean(np.abs(np.r_[vf - vr, ef - er]) / np.abs(np.r_[vr, er])))


class TailGANv3:
    name = "Tail-GAN"

    def __init__(
        self,
        iters=10000,
        batch=1000,
        lr_g=1e-4,
        lr_d=1e-5,
        alpha=0.05,
        W=10.0,
        eval_every=500,
        eval_n=2000,
        out_scaling=False,
    ):
        self.cfg = dict(
            iters=iters,
            batch=batch,
            lr_g=lr_g,
            lr_d=lr_d,
            alpha=alpha,
            W=W,
            eval_every=eval_every,
            eval_n=eval_n,
            out_scaling=out_scaling,
            version="v3",
        )

    def fit_increments(self, inc, seed=1, log=None):
        """inc: (M, H, N) raw training windows (price increments)."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = device()
        if dev.type == "mps":
            torch.mps.manual_seed(seed)
        c = self.cfg
        M, H, N = inc.shape
        self.H, self.N = H, N
        st = StrategiesV3(N, H, inc, dev=dev)
        data = torch.tensor(inc, dtype=torch.float32, device=dev)
        with torch.no_grad():
            real_pnl = torch.cat(
                [st.pnl(data[i : i + 2000]) for i in range(0, M, 2000)]
            )
        rp = real_pnl.cpu().numpy()
        vr, er = var_es_np(rp)
        if c["out_scaling"]:
            sd = inc.reshape(-1, N).std(axis=0)
            G = GenV3(N, H, out_scale=sd, clip=float(np.abs(inc).max() / sd.min())).to(
                dev
            )
        else:
            G = GenV3(N, H).to(dev)
        D = DiscV3(c["batch"], c["W"]).to(dev)
        og = torch.optim.Adam(G.parameters(), lr=c["lr_g"], betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), lr=c["lr_d"], betas=(0.5, 0.999))
        gen = torch.Generator(device="cpu").manual_seed(seed)
        B = c["batch"]
        best, hist, t0 = (np.inf, None, -1), [], time.time()
        for it in range(c["iters"]):
            idx = torch.randint(0, M, (B,), generator=gen).to(dev)
            pr = real_pnl[idx]
            fake = G(G.noise(B, dev))
            pf = st.pnl(fake)
            vr_, er_ = D(pr)
            vf_, ef_ = D(pf.detach())
            ld = fz_score_quant(vr_, er_, pr, c["alpha"], c["W"]) - fz_score_quant(
                vf_, ef_, pr, c["alpha"], c["W"]
            )
            od.zero_grad()
            ld.backward()
            od.step()
            vf_, ef_ = D(pf)
            lg = fz_score_quant(vf_, ef_, pr, c["alpha"], c["W"])
            og.zero_grad()
            lg.backward()
            og.step()
            if (it + 1) % c["eval_every"] == 0 or it == 0:
                G.eval()
                with torch.no_grad():
                    pe = (
                        torch.cat(
                            [
                                st.pnl(G(G.noise(1000, dev)))
                                for _ in range(c["eval_n"] // 1000)
                            ]
                        )
                        .cpu()
                        .numpy()
                    )
                G.train()
                te = target_error(pe, vr, er)
                hist.append((it + 1, float(ld.detach()), float(lg.detach()), te))
                if te < best[0]:
                    best = (te, copy.deepcopy(G.state_dict()), it + 1)
                if log:
                    log(
                        f"TGv3 it {it + 1} lossD {hist[-1][1]:.4f} lossG {hist[-1][2]:.4f} train-target-err {te:.3f}"
                    )
        G.load_state_dict(best[1])
        self.G, self.dev, self.strat = G.eval(), dev, st
        self.info = {
            "seconds": time.time() - t0,
            "best_iter": best[2],
            "best_train_target_err": best[0],
            "params_G": sum(p.numel() for p in G.parameters()),
            "params_D": sum(p.numel() for p in D.parameters()),
            "loss_hist": hist,
            **c,
            "device": str(dev),
        }
        return self

    @torch.no_grad()
    def sample_increments(self, K, seed):
        torch.manual_seed(seed)
        if self.dev.type == "mps":
            torch.mps.manual_seed(seed)
        out = [
            self.G(self.G.noise(min(1000, K - k), self.dev)).cpu().numpy()
            for k in range(0, K, 1000)
        ]
        return np.concatenate(out).astype(np.float32)

    # interface used by run_refit: scaled returns x with per-asset scale s
    def fit(self, x, seg, seed=1, log=None, scale=None):
        self.scale = np.asarray(scale, dtype=np.float32)
        inc = (training_windows(x, seg) * self.scale).astype(
            np.float32
        )  # raw hourly log returns as increments
        return self.fit_increments(inc, seed=seed, log=log)

    def sample(self, K, seed):
        return (
            self.sample_increments(K, seed) / self.scale
        )  # back to scaled returns for networks
