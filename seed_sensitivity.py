"""Training-seed sensitivity of the neural generators on the four Q1 test refits.

For TG and DDPM, seeds 1-3: network metrics of the aggregated network against the
observed reference, top-three sets, and agreement between seeds. Training instability
(non-finite or exploding losses) is read from the saved loss histories.
Output: outputs/tables/T12_seed_sensitivity.csv and _long.csv
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import TAB  # noqa: E402
from evaluate_networks import load_refit  # noqa: E402

DATES = ["2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"]


# Compare network estimates across training seeds on four first-quarter test refits.


def main():
    rows, pair_rows = [], []
    for d in DATES:
        ref, res = load_refit("conf", d)
        Wo = ref["obs"]["W"]
        top_o = set(NL.rank_nodes(Wo)[:3])
        for g in ("TG", "TG3", "DDPM"):
            W = {}
            for (gg, seed), r in res.items():
                if gg != g:
                    continue
                W[seed] = np.mean([n["W"] for n in r["nets"]], axis=0)
                hist = r["info"].get("loss_hist", [])
                lossmax = max(
                    (max(abs(v) for v in h[1:]) for h in hist), default=np.nan
                )
                dd = DG.net_discrepancy(W[seed], Wo)
                rows.append(
                    {
                        "date": d,
                        "gen": g,
                        "seed": seed,
                        **dd,
                        "top3": "-".join(
                            ref["cols"][j][:-4]
                            for j in sorted(NL.rank_nodes(W[seed])[:3])
                        ),
                        "top3_overlap_with_HN": len(
                            set(NL.rank_nodes(W[seed])[:3]) & top_o
                        ),
                        "max_abs_logged_loss": lossmax,
                        "fit_seconds": r["t_fit"],
                    }
                )
            for a, b in combinations(sorted(W), 2):
                dd = DG.net_discrepancy(W[a], W[b])
                pair_rows.append(
                    {
                        "date": d,
                        "gen": g,
                        "seed_a": a,
                        "seed_b": b,
                        "N_fro": dd["N_fro"],
                        "N_spearman": dd["N_spearman"],
                        "N_top3": dd["N_top3"],
                    }
                )
    df = pd.DataFrame(rows)
    pr = pd.DataFrame(pair_rows)
    df.to_csv(TAB / "T12_seed_sensitivity_long.csv", index=False)
    pr.to_csv(TAB / "T12_seed_pairs_long.csv", index=False)
    out = []
    for g, lab in (
        ("DDPM", "Diffusion (DDPM)"),
        ("TG3", "Tail-GAN v3"),
        ("TG", "Tail-GAN v2 (implementation audit)"),
    ):
        s = df[df.gen == g]
        if s.empty:
            continue
        p = pr[pr.gen == g]
        out.append(
            {
                "Generator": lab,
                "Refits × seeds": len(s),
                "Rel. Frobenius error vs observed: mean": s.N_fro.mean(),
                "range across seeds (mean over refits)": s.groupby("date")
                .N_fro.agg(lambda v: v.max() - v.min())
                .mean(),
                "Spearman vs observed: mean": s.N_spearman.mean(),
                "Top-3 overlap with HN: mean": s.top3_overlap_with_HN.mean(),
                "Seed pairs: Spearman": p.N_spearman.mean(),
                "Seed pairs: top-3 overlap": p.N_top3.mean(),
                "Seed pairs with identical top-3 (share)": (p.N_top3 == 3).mean(),
                "Runs with logged |loss| > 1e4": int(
                    (s.max_abs_logged_loss > 1e4).sum()
                ),
            }
        )
    o = pd.DataFrame(out).round(3)
    o[~o.Generator.str.contains("v2")].to_csv(
        TAB / "T12_seed_sensitivity.csv", index=False
    )  # main comparison
    o[o.Generator.str.contains("v2")].to_csv(
        TAB / "T18b_tailgan_v2_seed_audit.csv", index=False
    )  # audit only
    print(pd.DataFrame(out).round(3).T)
    print(
        df[
            [
                "date",
                "gen",
                "seed",
                "N_fro",
                "N_spearman",
                "top3",
                "top3_overlap_with_HN",
                "max_abs_logged_loss",
            ]
        ]
        .round(3)
        .to_string()
    )


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
