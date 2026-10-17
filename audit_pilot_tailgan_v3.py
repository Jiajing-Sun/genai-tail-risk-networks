"""Validation-only tuning of the author-aligned Tail-GAN (v3); protocol change 5.

Candidates (5,000 iterations, batch 1,000, checkpoint selection on training data):
  V3-A: lr_G = 1e-4, lr_D = 1e-5   (generator faster than discriminator, as in the authors' 10:1 ratio)
  V3-B: lr_G = 1e-4, lr_D = 1e-4
Selection rule unchanged from the v2 pilot: mean rank over the six general diagnostics on the
two validation refits (3 panels each); network metrics are not computed. The Tail-GAN target
error on the validation windows and training stability are recorded for both candidates.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import ast

import sys
import time
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as DG  # noqa: E402
import gens_neural as GN  # noqa: E402
import netlib as NL  # noqa: E402
from common import TAB  # noqa: E402
from audit_gens_tailgan_v3 import TailGANv3, target_error, var_es_np  # noqa: E402
from pilot_neural import KEYS  # noqa: E402
from run_refit import window  # noqa: E402

CFG = {
    "V3-A": dict(iters=5000, lr_g=1e-4, lr_d=1e-5),
    "V3-B": dict(iters=5000, lr_g=1e-4, lr_d=1e-4),
}
if (
    len(sys.argv) > 1
):  # configuration selected on the synthetic benchmark: name=dict(...)
    CFG = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in sys.argv[1:])}


# Run the validation-only pilot of the author-aligned Tail-GAN candidate.


def main():
    rows = []
    for d in ["2021-07-01", "2021-10-01"]:
        x, seg, s, cols, span = window("conf", d)
        O = DG.observed_paths(x, seg)
        Wp = DG.benchmark_portfolios(len(cols))
        so = DG.panel_stats(O, s, Wp)
        K = ceil(13000 / (168 - NL.BURN))
        inc = (GN.training_windows(x, seg) * s).astype(np.float32)
        for name, cfg in CFG.items():
            tg = TailGANv3(**cfg)
            print(d, name, cfg, flush=True)
            t0 = time.time()
            tg.fit(x, seg, seed=1, log=lambda m: print(d, name, m, flush=True), scale=s)
            tf = time.time() - t0
            with torch.no_grad():
                pr = (
                    torch.cat(
                        [
                            tg.strat.pnl(torch.tensor(inc[i : i + 2000], device=tg.dev))
                            for i in range(0, len(inc), 2000)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
                P = tg.sample(3 * K, seed=99)
                pf = (
                    torch.cat(
                        [
                            tg.strat.pnl(
                                torch.tensor(
                                    P[i : i + 2000] * s,
                                    dtype=torch.float32,
                                    device=tg.dev,
                                )
                            )
                            for i in range(0, len(P), 2000)
                        ]
                    )
                    .cpu()
                    .numpy()
                )
            vr, er = var_es_np(pr)
            te = target_error(pf, vr, er)
            hist = np.array([h[1:3] for h in tg.info["loss_hist"]])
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
                        target_rel_err_VaR_ES=te,
                        best_iter=tg.info["best_iter"],
                        max_abs_logged_loss=float(np.abs(hist).max()),
                        **dd,
                    )
                )
            print(
                d,
                name,
                f"fit {tf:.0f}s target err {te:.3f} best_iter {tg.info['best_iter']}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    out = TAB / "pilot_tailgan_v3.csv"
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.config.isin(list(CFG))], df])
    df.to_csv(out, index=False)
    m = df.groupby(["date", "config"])[
        KEYS + ["target_rel_err_VaR_ES", "max_abs_logged_loss", "fit_seconds"]
    ].mean()
    print(m.round(3).to_string())
    rk = m[KEYS].groupby(level=0).rank().mean(axis=1).groupby(level=1).mean()
    print("mean rank score (selection rule):\n", rk)


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
