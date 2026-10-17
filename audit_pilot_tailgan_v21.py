"""Extended Tail-GAN pilot (Protocol v2.0 -> v2.1), validation refits only.

Candidates: TG-A (2,000 iterations) and TG-C (10,000 iterations), both batch 500, lr 1e-4.
Recorded for each: the general diagnostics used by the selection rule (unchanged), and the
Tail-GAN's own training target, i.e. the mean relative error of the 5% VaR and ES of the
terminal PnL of the 60 training strategies (generated paths vs all observed 168-hour windows).
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
import time
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as DG  # noqa: E402
import gens_neural as GN  # noqa: E402
from audit_tailgan_v21 import TailGAN  # noqa: E402
import netlib as NL  # noqa: E402
from common import TAB  # noqa: E402
from pilot_neural import KEYS  # noqa: E402
from run_refit import window  # noqa: E402

CFG = {
    "TG-A": dict(iters=2000, batch=500, lr_g=1e-4, lr_d=1e-4),
    "TG-C": dict(iters=10000, batch=500, lr_g=1e-4, lr_d=1e-4),
}


def var_es(p, a=0.05):
    q = np.quantile(p, a, axis=0)
    return q, np.array([p[p[:, j] <= q[j], j].mean() for j in range(p.shape[1])])


# Run the extended validation-only pilot of the superseded Tail-GAN implementation.


def main():
    rows = []
    for d in ["2021-07-01", "2021-10-01"]:
        x, seg, s, cols, span = window("conf", d)
        O = DG.observed_paths(x, seg)
        Wp = DG.benchmark_portfolios(len(cols))
        so = DG.panel_stats(O, s, Wp)
        K = ceil(13000 / (168 - NL.BURN))
        Wn = GN.training_windows(x, seg)
        for name, cfg in CFG.items():
            G = TailGAN(**cfg)
            t0 = time.time()
            G.fit(x, seg, seed=1, log=lambda m: print(d, name, m, flush=True))
            tf = time.time() - t0
            with torch.no_grad():
                pr = torch.cat(
                    [
                        G.strat.pnl(torch.tensor(Wn[i : i + 2000]))
                        for i in range(0, len(Wn), 2000)
                    ]
                ).numpy()
            vr, er = var_es(pr)
            P = G.sample(3 * K, seed=99)
            with torch.no_grad():
                pf = G.strat.pnl(torch.tensor(P)).numpy()
            vf, ef = var_es(pf)
            target_err = float(
                np.mean(np.abs(np.r_[vf - vr, ef - er]) / np.abs(np.r_[vr, er]))
            )
            for r in range(3):
                dd = DG.stat_discrepancy(
                    DG.panel_stats(P[r * K : (r + 1) * K], s, Wp), so
                )
                rows.append(
                    dict(
                        date=d,
                        config=name,
                        panel=r,
                        fit_seconds=tf,
                        target_rel_err_VaR_ES=target_err,
                        **dd,
                    )
                )
            print(d, name, f"fit {tf:.0f}s target err {target_err:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "pilot_tailgan_extended.csv", index=False)
    m = df.groupby(["date", "config"])[
        KEYS + ["target_rel_err_VaR_ES", "fit_seconds"]
    ].mean()
    print(m.round(3))
    rk = m[KEYS].groupby(level=0).rank().mean(axis=1).groupby(level=1).mean()
    print("mean rank score (selection rule):\n", rk)


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
