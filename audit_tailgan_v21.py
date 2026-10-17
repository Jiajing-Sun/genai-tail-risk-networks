"""SUPERSEDED — initial Tail-GAN reimplementation (v2.1), retained only as an implementation-audit
record (see PROTOCOL.md, Change 5, and Online Resource 3). Not part of the method comparison.

Known deviations from the reference implementation: strategies on standardised returns (PnL ~14x
larger), no (VaR, ES) projection, simplified MR/TF rules, 30 static portfolios, batch 500, final
iterate instead of model screening, no output clamp. Use gens_tailgan_v3.py for the author-aligned
version.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gens_neural import (
    H,
    Strategies,
    device,
    neural_sort,
    training_windows,
)  # noqa: F401


def fz_score(v, e, x, alpha=0.05, W=10.0):
    """Fissler-Ziegel joint score S(v, e, x) with H1(v) = -(W/2) v^2, H2(e) = (alpha/2) e^2.
    v, e: (S,) predictions; x: (B, S) realisations. Returns mean score."""
    ind = (x <= v).float()
    H1 = lambda u: -(W / 2) * u**2  # noqa: E731
    H2 = (alpha / 2) * e**2
    dH2 = alpha * e
    s = (
        (ind - alpha) * (H1(v) - H1(x))
        + (1 / alpha) * dH2 * ind * (v - x)
        + dH2 * (e - v)
        - H2
    )
    return s.mean()


class TGGenerator(nn.Module):
    def __init__(self, N, H=H, zdim=1000):
        super().__init__()
        self.N, self.H, self.zdim = N, H, zdim
        self.net = nn.Sequential(
            nn.Linear(zdim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, H * N),
        )

    def noise(self, B, gen, dev):
        """i.i.d. Student-t(5) latent noise drawn on the device: N(0,1) / sqrt(chi2_5 / 5)."""
        g = torch.randn(B, self.zdim, 6, device=dev)
        return g[..., 0] / (g[..., 1:].pow(2).mean(-1)).sqrt()

    def forward(self, z):
        return self.net(z).view(-1, self.H, self.N)


class TGDiscriminator(nn.Module):
    def __init__(self, B):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(B, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, pnl):  # pnl: (B, S)
        srt = neural_sort(pnl.T.contiguous(), tau=0.01)  # S,B ascending
        o = self.net(srt)
        v = o[:, 0]
        e = v - F.softplus(o[:, 1])
        return v, e


class TailGAN:
    name = "Tail-GAN"

    def __init__(
        self, iters=3000, batch=500, lr_g=1e-4, lr_d=1e-4, lam=1.0, alpha=0.05
    ):
        self.cfg = dict(
            iters=iters, batch=batch, lr_g=lr_g, lr_d=lr_d, lam=lam, alpha=alpha
        )

    def fit(self, x, seg, seed=1, log=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        dev = device()
        Wn = training_windows(x, seg)
        N = Wn.shape[2]
        self.strat = Strategies(N, Wn)
        c = self.cfg
        B = c["batch"]
        G = TGGenerator(N).to(dev)
        D = TGDiscriminator(B).to(dev)
        og = torch.optim.Adam(G.parameters(), lr=c["lr_g"], betas=(0.5, 0.999))
        od = torch.optim.Adam(D.parameters(), lr=c["lr_d"], betas=(0.5, 0.999))
        data = torch.tensor(Wn, device=dev)
        with torch.no_grad():
            real_pnl = torch.cat(
                [self.strat.pnl(data[i : i + 2000]) for i in range(0, len(data), 2000)]
            )
        gen = torch.Generator(device="cpu").manual_seed(seed)
        torch.mps.manual_seed(seed) if dev.type == "mps" else None
        t0 = time.time()
        hist = []
        for it in range(c["iters"]):
            idx = torch.randint(0, data.shape[0], (B,), generator=gen)
            pr = real_pnl[idx.to(dev)]
            # discriminator step
            fake = G(G.noise(B, gen, dev)).detach()
            pf = self.strat.pnl(fake)
            vr, er = D(pr)
            vf, ef = D(pf)
            ld = fz_score(vr, er, pr, c["alpha"]) - c["lam"] * fz_score(
                vf, ef, pr, c["alpha"]
            )
            od.zero_grad()
            ld.backward()
            od.step()
            # generator step
            fake = G(G.noise(B, gen, dev))
            pf = self.strat.pnl(fake)
            vf, ef = D(pf)
            lg = fz_score(vf, ef, pr.detach(), c["alpha"])
            og.zero_grad()
            lg.backward()
            og.step()
            if it % 250 == 0 or it == c["iters"] - 1:
                hist.append((it, float(ld.detach()), float(lg.detach())))
                if log:
                    log(
                        f"TailGAN it {it} lossD {hist[-1][1]:.4f} lossG {hist[-1][2]:.4f}"
                    )
        self.G = G.eval()
        self.dev = dev
        self.info = {
            "train_windows": int(len(Wn)),
            "seconds": time.time() - t0,
            "params_G": sum(p.numel() for p in G.parameters()),
            "params_D": sum(p.numel() for p in D.parameters()),
            "loss_hist": hist,
            **c,
            "device": str(dev),
        }
        return self

    @torch.no_grad()
    def sample(self, K, seed):
        torch.manual_seed(seed)
        if self.dev.type == "mps":
            torch.mps.manual_seed(seed)
        out = []
        for k0 in range(0, K, 1000):
            b = min(1000, K - k0)
            z = self.G.noise(b, None, self.dev)
            out.append(self.G(z).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
