"""Pilot for neural generator configurations (validation refits only).

Selection uses ONLY general diagnostics (marginal quantiles, ACF of returns and
squares, correlation matrix, benchmark-portfolio VaR/ES) of generated panels vs the
observed fitting window. Network metrics are deliberately not computed here.
Rule (frozen before running): for each model family choose the configuration with
the lowest mean rank across D_quantile, D_acf, D_acf2, D_corr, D_VaR, D_ES, averaged
over the two validation refits; ties -> cheaper configuration.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import json
import sys
import time
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import gens_neural as GN  # noqa: E402
import netlib as NL  # noqa: E402
from common import TAB  # noqa: E402
from run_refit import window  # noqa: E402

CONFIGS = {
    "TG-A": ("TG", dict(iters=2000, batch=500, lr_g=1e-4, lr_d=1e-4)),
    "TG-B": ("TG", dict(iters=4000, batch=500, lr_g=5e-5, lr_d=5e-5)),
    "DDPM-A": ("DDPM", dict(iters=6000, transform="none")),
    "DDPM-B": ("DDPM", dict(iters=6000, transform="asinh")),
}
KEYS = ["D_quantile", "D_acf", "D_acf2", "D_corr", "D_VaR", "D_ES"]


# Compare neural configurations on the two validation refits using general diagnostics.


def main(which):
    rows = []
    for d in ["2021-07-01", "2021-10-01"]:
        x, seg, s, cols, span = window("conf", d)
        O = DG.observed_paths(x, seg)
        Wp = DG.benchmark_portfolios(len(cols))
        so = DG.panel_stats(O, s, Wp)
        K = ceil(13000 / (168 - NL.BURN))
        for name in which:
            fam, cfg = CONFIGS[name]
            G = (
                __import__("audit_tailgan_v21", fromlist=["TailGAN"]).TailGAN(**cfg)
                if fam == "TG"
                else GN.DDPM(**cfg)
            )
            t0 = time.time()
            G.fit(x, seg, seed=1, log=lambda m: print(d, name, m, flush=True))
            tf = time.time() - t0
            P = G.sample(3 * K, seed=99)
            for r in range(3):
                dd = DG.stat_discrepancy(
                    DG.panel_stats(P[r * K : (r + 1) * K], s, Wp), so
                )
                rows.append(
                    dict(date=d, config=name, family=fam, panel=r, fit_seconds=tf, **dd)
                )
            print(d, name, f"fit {tf:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = TAB / "pilot_neural_diagnostics.csv"
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.config.isin(which)], df])
    df.to_csv(out, index=False)
    m = df.groupby(["family", "date", "config"])[KEYS].mean()
    rk = m.groupby(level=[0, 1]).rank()
    score = rk.mean(axis=1).groupby(level=[0, 2]).mean()
    print(m.round(3))
    print("mean rank score:\n", score)
    json.dump(
        {f"{a}|{b}": float(v) for (a, b), v in score.items()},
        open(TAB / "pilot_neural_scores.json", "w"),
        indent=1,
    )


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
