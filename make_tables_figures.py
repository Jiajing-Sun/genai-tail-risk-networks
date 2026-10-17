"""Paper tables (outputs/tables/T*.csv) and figures (outputs/figures/*.png|pdf) from
executed outputs only. Rerun after all evaluation scripts have finished.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import netlib as NL  # noqa: E402
from common import REFITS, FIG, OUT, PROC, TAB  # noqa: E402
from evaluate_networks import TEST_DATES  # noqa: E402

# reference categorical palette (fixed order), secondary encodings via marker/linestyle
COL = {
    "SB": "#2a78d6",
    "GARCH": "#eb6834",
    "TG": "#1baf7a",
    "TG3": "#4a3aa7",
    "DDPM": "#eda100",
    "HN": "#0b0b0b",
    "EW": "#52514e",
    "HV": "#e87ba4",
    "FN (ex post)": "#e34948",
    "MBB": "#9a9a95",
}
MRK = {"SB": "o", "GARCH": "s", "TG": "^", "TG3": "v", "DDPM": "D"}
LAB = {
    "SB": "Stationary bootstrap",
    "GARCH": "GJR-GARCH-t + t-copula",
    "TG": "Tail-GAN v2 (initial reimpl.)",
    "TG3": "Tail-GAN v3 (author-aligned)",
    "DDPM": "Diffusion (DDPM)",
}
GENS = ["SB", "GARCH", "TG", "TG3", "DDPM"]
_dec = TAB / "tailgan_audit_decision.json"
TG3_PASS = (
    json.loads(_dec.read_text()).get("tg3_pass", False) if _dec.exists() else False
)
MAIN_GENS = ["SB", "GARCH", "DDPM"] + (
    ["TG3"] if TG3_PASS else []
)  # v2.1 Tail-GAN never in main comparison
plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e3",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#52514e",
        "axes.labelcolor": "#0b0b0b",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "legend.frameon": False,
        "savefig.dpi": 600,
    }
)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(df, nd=3):
    return df.round(nd)


# ----------------------------------------------------------------- Table 1
def table1():
    inv = pd.read_csv(TAB / "asset_inventory_binance_usdt.csv")
    r = pd.read_pickle(PROC / "ret_1h_conf.pkl")
    rows = []
    for c in r.columns:
        x = r[c].dropna()
        iv = inv[inv.symbol == c].iloc[0]
        status = {
            "MATICUSDT": "Migrated to POL (Sep 2024)",
            "EOSUSDT": "Migrated to A (May 2025)",
        }.get(c, "Continuous")
        rows.append(
            {
                "Asset": c.replace("USDT", ""),
                "Pre-test rank": int(iv.liquidity_rank_pretest),
                "Quote volume 2020–21 (bn USDT)": round(
                    iv.quote_volume_2020_2021_usdt / 1e9, 1
                ),
                "Test-period status": status,
                "Hourly returns (n)": len(x),
                "Ann. vol. (%)": round(100 * x.std() * np.sqrt(24 * 365), 1),
                "Skewness": round(x.skew(), 2),
                "Excess kurtosis": round(x.kurt(), 1),
                "Min (%)": round(100 * x.min(), 1),
                "Max (%)": round(100 * x.max(), 1),
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "T1_assets.csv", index=False)


# ----------------------------------------------------------------- Table 2
def table2():
    rows = []
    for g in MAIN_GENS:
        fits, samp, info = [], [], {}
        for d in TEST_DATES:
            f = REFITS / "conf" / d / f"results_{g}_s1.pkl"
            if f.exists():
                r = pickle.load(open(f, "rb"))
                fits.append(r["t_fit"])
                samp.append(r["t_sample"])
                info = r["info"]
        if not fits:
            continue
        key = {
            "SB": f"mean block length {np.mean([pickle.load(open(REFITS/'conf'/d/'results_SB_s1.pkl','rb'))['info']['mean_block_length_h'] for d in TEST_DATES if (REFITS/'conf'/d/'results_SB_s1.pkl').exists()]):.0f} h (PW rule)",
            "GARCH": "GJR-GARCH(1,1)-t margins; t-copula",
            "TG": f"{info.get('iters')} iterations, batch {info.get('batch')}, lr {info.get('lr_g')}; G {info.get('params_G', 0)/1e6:.2f}M / D {info.get('params_D', 0)/1e6:.2f}M parameters",
            "TG3": f"v3 author-aligned; {info.get('iters')} iterations, batch {info.get('batch')}, lr_G {info.get('lr_g')}, lr_D {info.get('lr_d')}, output scaling; checkpoint {info.get('best_iter')}",
            "DDPM": f"{info.get('iters')} iterations, batch {info.get('batch')}, T = {info.get('T')}; {info.get('params', 0)/1e6:.2f}M parameters",
        }[g]
        rows.append(
            {
                "Generator": LAB[g],
                "Configuration": key,
                "Refits": len(fits),
                "Mean fit time (s)": round(np.mean(fits)),
                "Mean sampling time (s)": round(np.mean(samp), 1),
                "Device": {"mps": "Apple GPU (MPS)"}.get(
                    info.get("device", "CPU"), "CPU"
                ),
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "T2_generators.csv", index=False)


# ----------------------------------------------------------------- RQ1 / RQ2
def rq_tables():
    m = pd.read_csv(TAB / "rq1_network_metrics_conf_all.csv")
    m = m[m.date.isin(TEST_DATES)]
    out = []
    for lvl, nm in (
        ("MBB pairs (single)", "Reference band: two bootstrap networks"),
        (
            "MBB mean-of-R vs single",
            "Reference band: mean of 10 vs one bootstrap network",
        ),
    ):
        s = m[(m.gen == "MBB") & (m.level == lvl)]
        out.append(
            {
                "Network": nm,
                "Refits": len(s),
                "Rel. Frobenius error": s.N_fro.mean(),
                "Sign agreement": s.N_sign_agree.mean(),
                "Spearman (node scores)": s.N_spearman.mean(),
                "Top-3 overlap (0–3)": s.N_top3.mean(),
                "Top-3 identical (share)": s.N_top3_share3.mean(),
                "Within band: Frobenius": np.nan,
                "Within band: Spearman": np.nan,
            }
        )
    for g in MAIN_GENS:
        for lvl, nm in (
            ("single-panel mean", "single panel"),
            ("aggregated (mean of R)", "aggregated"),
        ):
            s = m[(m.gen == g) & (m.level == lvl) & (m.seed == 1)]
            if s.empty:
                continue
            out.append(
                {
                    "Network": f"{LAB[g]} — {nm}",
                    "Refits": len(s),
                    "Rel. Frobenius error": s.N_fro.mean(),
                    "Sign agreement": s.N_sign_agree.mean(),
                    "Spearman (node scores)": s.N_spearman.mean(),
                    "Top-3 overlap (0–3)": s.N_top3.mean(),
                    "Top-3 identical (share)": (
                        s.N_top3_share3.mean()
                        if lvl.startswith("single")
                        else (s.N_top3 == 3).mean()
                    ),
                    "Within band: Frobenius": s.pass_fro.mean(),
                    "Within band: Spearman": s.pass_spearman.mean(),
                }
            )
    fmt(pd.DataFrame(out)).to_csv(TAB / "T3_network_preservation.csv", index=False)

    # FRM (structure-matched reference = MBB)
    f = pd.read_csv(TAB / "rq1_frm_conf_all.csv")
    f = f[f.date.isin(TEST_DATES)]
    mb = f[f.gen == "MBB"].set_index("date")
    rows = [
        {
            "Panels": "Observed (consecutive weeks)",
            "Mean FRM ×10⁴": 1e4 * mb.frm_obs.mean(),
            "Ratio to bootstrap mean": (mb.frm_obs / mb.frm_syn_mean).mean(),
            "Within bootstrap 95% interval (share)": (
                (mb.frm_obs >= mb.frm_q025) & (mb.frm_obs <= mb.frm_q975)
            ).mean(),
        },
        {
            "Panels": "Bootstrap reference (MBB-168)",
            "Mean FRM ×10⁴": 1e4 * mb.frm_syn_mean.mean(),
            "Ratio to bootstrap mean": 1.0,
            "Within bootstrap 95% interval (share)": np.nan,
        },
    ]
    for g in MAIN_GENS:
        s = f[(f.gen == g) & (f.seed == 1)].set_index("date")
        if s.empty:
            continue
        j = s.join(mb[["frm_syn_mean", "frm_q025", "frm_q975"]], rsuffix="_mbb")
        rows.append(
            {
                "Panels": LAB[g],
                "Mean FRM ×10⁴": 1e4 * s.frm_syn_mean.mean(),
                "Ratio to bootstrap mean": (j.frm_syn_mean / j.frm_syn_mean_mbb).mean(),
                "Within bootstrap 95% interval (share)": (
                    (j.frm_syn_mean >= j.frm_q025_mbb)
                    & (j.frm_syn_mean <= j.frm_q975_mbb)
                ).mean(),
            }
        )
    fmt(pd.DataFrame(rows)).to_csv(TAB / "T4_frm.csv", index=False)

    # RQ2 diagnostics with pass rates against MBB pair band (per refit q95)
    p = pd.read_csv(TAB / "rq2_panel_diagnostics_conf_all.csv")
    p = p[p.date.isin(TEST_DATES)]
    X = pickle.load(open(OUT / "eval_extra_conf_all.pkl", "rb"))
    keys = ["D_quantile", "D_acf", "D_acf2", "D_corr", "D_VaR", "D_ES", "D_energy24"]
    thr = {
        d: X[d]["bands"]["stats_pairs"][keys].quantile(0.95)
        for d in TEST_DATES
        if d in X and X[d]["bands"]
    }
    nthr = {
        d: X[d]["bands"]["pairs"]["N_fro"].quantile(0.95)
        for d in TEST_DATES
        if d in X and X[d]["bands"]
    }
    sthr = {
        d: X[d]["bands"]["pairs"]["N_spearman"].quantile(0.05)
        for d in TEST_DATES
        if d in X and X[d]["bands"]
    }
    rows, cls = [], []
    tg = (
        pd.read_csv(TAB / "tg_target_metric_conf.csv")
        if (TAB / "tg_target_metric_conf.csv").exists()
        else None
    )
    for g in ["MBB"] + MAIN_GENS:
        s = p[(p.gen == g) & ((p.seed == 1) | (g == "MBB"))]
        if s.empty:
            continue
        row = {"Generator": "Bootstrap reference (MBB-168)" if g == "MBB" else LAB[g]}
        nice = {
            "D_quantile": "Quantiles",
            "D_acf": "ACF",
            "D_acf2": "ACF of squares",
            "D_corr": "Correlations",
            "D_VaR": "Portfolio VaR",
            "D_ES": "Portfolio ES",
            "D_energy24": "Energy distance (24 h)",
        }
        for k in keys:
            row[nice[k]] = s[k].mean()
        passes = []
        for _, rr in s.iterrows():
            t = thr.get(rr.date)
            if t is None:
                continue
            gen_pass = all(rr[k] <= t[k] for k in keys if k != "D_energy24")
            omni_pass = rr["D_energy24"] <= t["D_energy24"]
            net_pass = (rr["N_fro"] <= nthr[rr.date]) and (
                rr["N_spearman"] >= sthr[rr.date]
            )
            passes.append((gen_pass, omni_pass, net_pass))
            cls.append(
                {
                    "gen": g,
                    "date": rr.date,
                    "general_pass": gen_pass,
                    "omnibus_pass": omni_pass,
                    "network_pass": net_pass,
                }
            )
        pa = np.array(passes)
        row["All general diagnostics within band (share)"] = pa[:, 0].mean()
        row["Energy distance within band (share)"] = pa[:, 1].mean()
        row["Network within band (share)"] = pa[:, 2].mean()
        if tg is not None:
            if "strategy_set" not in tg:
                tg["strategy_set"] = "v2"
            for ss, lab in (
                ("v2", "Strategy VaR/ES error (v2 set)"),
                ("v3 (author-aligned)", "Strategy VaR/ES error (author-aligned set)"),
            ):
                tt = tg[
                    (tg.gen == g) & tg.date.isin(TEST_DATES) & (tg.strategy_set == ss)
                ]
                row[lab] = tt["all"].mean() if len(tt) else np.nan
        rows.append(row)
    fmt(pd.DataFrame(rows)).to_csv(TAB / "T5_general_diagnostics.csv", index=False)
    c = pd.DataFrame(cls)
    c.to_csv(TAB / "rq2_classification_long.csv", index=False)
    ct = []
    for g in MAIN_GENS:
        s = c[c.gen == g]
        if s.empty:
            continue
        for a, b in ((True, False), (False, True), (True, True), (False, False)):
            ct.append(
                {
                    "Generator": LAB[g],
                    "General diagnostics": "within band" if a else "outside band",
                    "Network": "within band" if b else "outside band",
                    "Panels (of 10 × refits)": int(
                        ((s.general_pass == a) & (s.network_pass == b)).sum()
                    ),
                    "Energy distance within band among these": int(
                        (
                            (s.general_pass == a)
                            & (s.network_pass == b)
                            & s.omnibus_pass
                        ).sum()
                    ),
                }
            )
    pd.DataFrame(ct).to_csv(TAB / "T6_diagnostic_vs_network.csv", index=False)
    return p


def fig_network_errors():
    m = pd.read_csv(TAB / "rq1_network_metrics_conf_all.csv")
    m = m[m.date.isin(TEST_DATES)]
    X = pickle.load(open(OUT / "eval_extra_conf_all.pkl", "rb"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(len(TEST_DATES))
    lab = [d[2:7] for d in TEST_DATES]
    for ax, metric, ttl in (
        (axes[0], "N_fro", "Relative Frobenius error (aggregated network)"),
        (axes[1], "N_spearman", "Spearman correlation of node scores"),
    ):
        q = [
            (
                X[d]["bands"]["agg"][metric].quantile(
                    0.95 if metric == "N_fro" else 0.05
                )
                if d in X
                else np.nan
            )
            for d in TEST_DATES
        ]
        med = [
            X[d]["bands"]["agg"][metric].median() if d in X else np.nan
            for d in TEST_DATES
        ]
        ax.fill_between(
            x,
            med,
            q,
            color=COL["MBB"],
            alpha=0.35,
            lw=0,
            label="Bootstrap band (median–95%)",
        )
        for g in MAIN_GENS:
            s = m[
                (m.gen == g) & (m.level == "aggregated (mean of R)") & (m.seed == 1)
            ].set_index("date")
            if s.empty:
                continue
            y = [s[metric].get(d, np.nan) for d in TEST_DATES]
            ax.plot(x, y, color=COL[g], marker=MRK[g], ms=4, lw=1.5, label=LAB[g])
        ax.set_title(ttl, fontsize=9, loc="left")
        ax.set_xticks(x[::2])
        ax.set_xticklabels(lab[::2], rotation=45, ha="right", fontsize=7.5)
        ax.set_xlabel("Refit (YY-MM)")
    axes[0].set_yscale("log")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=8
    )
    fig.tight_layout()
    save(fig, "F2_network_error_by_refit")


def fig_observed_network():
    Ws, tops, ds = [], [], []
    cols = None
    for d in TEST_DATES:
        f = REFITS / "conf" / d / "reference.pkl"
        if not f.exists():
            continue
        ref = pickle.load(open(f, "rb"))
        cols = [c.replace("USDT", "") for c in ref["cols"]]
        Ws.append(ref["obs"]["W"])
        tops.append(NL.rank_nodes(ref["obs"]["W"])[:3])
        ds.append(d)
    W = np.mean(Ws, axis=0)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.25]}
    )
    ax = axes[0]
    im = ax.imshow(np.where(np.eye(len(cols)) == 1, np.nan, W), cmap="Blues", vmin=0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=7)
    ax.set_xlabel("Conditioning asset j (edge j → i)")
    ax.set_ylabel("Response asset i")
    ax.grid(False)
    ax.set_title("(a) Mean coefficient β_ij, test refits", fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax = axes[1]
    for k, t in enumerate(tops):
        ax.scatter([k] * 3, t, s=22, color=COL["HN"], marker="s", zorder=3)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=7)
    ax.set_xticks(range(len(tops))[::2])
    ax.set_xticklabels([d[2:7] for d in ds][::2], rotation=45, ha="right", fontsize=7)
    ax.invert_yaxis()
    ax.set_title("(b) Top-3 nodes of the observed network", fontsize=9, loc="left")
    fig.tight_layout()
    save(fig, "F1_observed_network")


def fig_diag_vs_network():
    c = pd.read_csv(TAB / "rq2_panel_diagnostics_conf_all.csv")
    c = c[c.date.isin(TEST_DATES)]
    X = pickle.load(open(OUT / "eval_extra_conf_all.pkl", "rb"))
    keys = ["D_quantile", "D_acf", "D_acf2", "D_corr", "D_VaR", "D_ES"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for g in ["MBB"] + MAIN_GENS:
        s = c[(c.gen == g) & ((c.seed == 1) | (g == "MBB"))]
        if s.empty:
            continue
        xs, ys, es = [], [], []
        for _, r in s.iterrows():
            b = X[r.date]["bands"]
            t = b["stats_pairs"][keys + ["D_energy24"]].quantile(0.95)
            xs.append(np.max([r[k] / t[k] for k in keys]))
            es.append(r["D_energy24"] / t["D_energy24"])
            ys.append(r["N_fro"] / b["pairs"]["N_fro"].quantile(0.95))
        kw = dict(
            s=10,
            alpha=0.6,
            color=COL[g],
            marker=MRK.get(g, "."),
            label="Bootstrap reference" if g == "MBB" else LAB[g],
        )
        axes[0].scatter(xs, ys, **kw)
        axes[1].scatter(es, ys, **kw)
    for ax, xl in (
        (axes[0], "Worst general diagnostic / band 95% (max over 6)"),
        (axes[1], "Energy distance (24-h blocks) / band 95%"),
    ):
        ax.axvline(1, color="#52514e", lw=0.8, ls="--")
        ax.axhline(1, color="#52514e", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xl)
    # Display sparse decimal x-axis labels; retain the original log scales and data.
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    for ax in axes:
        ax.xaxis.set_major_locator(FixedLocator([0.4, 0.6, 1, 2, 4]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Network error / band 95%")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.1),
        fontsize=7.5,
        markerscale=1.6,
    )
    fig.tight_layout()
    save(fig, "F3_diagnostics_vs_network")


# ----------------------------------------------------------------- RQ3
def rq3():
    s = pd.read_csv(TAB / "rq3_allocation_summary_conf.csv")
    main = s[s.variant == "main"]
    order = ["EW", "HV", "HN"] + [f"SN-{g}" for g in MAIN_GENS] + ["FN (ex post)"]
    names = {
        "EW": "Equal weight",
        "HV": "Historical volatility",
        "HN": "Historical network",
        "SN-SB": "Synthetic network: stationary bootstrap",
        "SN-GARCH": "Synthetic network: GARCH-t",
        "SN-TG": "Synthetic network: Tail-GAN v2 (audit)",
        "SN-TG3": "Synthetic network: Tail-GAN v3",
        "SN-DDPM": "Synthetic network: DDPM",
        "FN (ex post)": "Future network (ex post, infeasible)",
    }
    b = pd.read_csv(TAB / "rq3_es_diff_bootstrap_conf.csv")
    bh = b[b.base == "HN"].set_index("strategy")
    rows = []
    for k in order:
        r = main[main.strategy == k]
        if r.empty:
            continue
        r = r.iloc[0]
        d = bh.loc[k] if k in bh.index else None
        rows.append(
            {
                "Strategy": names[k],
                "ES95 daily (%)": r.ES95_daily_pct,
                "VaR95 daily (%)": r.VaR95_daily_pct,
                "Mean daily return (%)": r.mean_daily_ret_pct,
                "Ann. volatility (%)": r.ann_vol_pct,
                "Max drawdown (%)": r.max_drawdown_pct,
                "Avg turnover": r.avg_turnover,
                "ΔES vs HN (pp)": None if d is None else 100 * d["diff"],
                "95% interval": (
                    None
                    if d is None or k == "HN"
                    else f"[{100*d['lo']:.3f}, {100*d['hi']:.3f}]"
                ),
            }
        )
    fmt(pd.DataFrame(rows)).to_csv(TAB / "T7_allocation.csv", index=False)
    # variants table: ΔES vs HN per variant
    VARIANT_LAB = {
        "main": "Main",
        "cost25": "25 bp costs",
        "lag24": "24-h lag",
        "riskmatched": "Risk-matched",
        "exitrule": "Exit rule",
    }
    vr = []
    for v in ("main", "cost25", "lag24", "riskmatched", "exitrule"):
        base = "HN" if v == "main" else f"HN [{v}]"
        bb = b[b.base == base].set_index("strategy")
        for k in ["EW", "HV"] + [f"SN-{g}" for g in MAIN_GENS]:
            if k in bb.index:
                vr.append(
                    {
                        "Variant": VARIANT_LAB[v],
                        "Strategy": names[k],
                        "ΔES vs HN (pp)": 100 * bb.loc[k, "diff"],
                        "Lower": 100 * bb.loc[k, "lo"],
                        "Upper": 100 * bb.loc[k, "hi"],
                    }
                )
    fmt(pd.DataFrame(vr)).to_csv(TAB / "T8_allocation_variants.csv", index=False)
    # single-panel dispersion
    sp = []
    for g in MAIN_GENS:
        x = main[main.strategy.str.startswith(f"SN-{g}-panel")]
        if len(x):
            sp.append(
                {
                    "Generator": LAB[g],
                    "Single-panel ES95 min (%)": x.ES95_daily_pct.min(),
                    "median": x.ES95_daily_pct.median(),
                    "max": x.ES95_daily_pct.max(),
                }
            )
    fmt(pd.DataFrame(sp)).to_csv(TAB / "T9_single_panel_dispersion.csv", index=False)
    # figure: cumulative value
    A = pickle.load(open(OUT / "allocation_conf.pkl", "rb"))
    fig, axes = plt.subplots(
        2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    sty = {"HN": ("HN", "-"), "EW": ("EW", "--"), "HV": ("HV", ":")}
    sty.update({f"SN-{g}": (g, "-") for g in MAIN_GENS})
    base = A["curves"]["HN"]
    for k, (c, ls) in sty.items():
        if k not in A["curves"]:
            continue
        V = A["curves"][k]
        Vd = V[V.index.hour == 0]
        axes[0].plot(
            Vd.index,
            Vd.values,
            color=COL[c],
            ls=ls,
            lw=1.2 if k != "HN" else 1.8,
            label=names[k].replace("Synthetic network: ", "SN: "),
        )
        if k != "HN":
            rel = V / base
            rel = rel[rel.index.hour == 0]
            axes[1].plot(rel.index, 100 * (rel.values - 1), color=COL[c], ls=ls, lw=1.1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Portfolio value (log scale)")
    axes[1].axhline(0, color=COL["HN"], lw=1)
    axes[1].set_ylabel("Value relative\nto HN (%)")
    axes[0].legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    save(fig, "F4_allocation_paths")


def sim_outputs():
    s = pd.read_csv(TAB / "sim_summary.csv")
    keep = (
        ["HN (observed)"]
        + [f"{g} aggregated" for g in MAIN_GENS]
        + [f"{g} single" for g in MAIN_GENS]
    )
    s = s[s.source.isin(keep)]
    s.to_csv(TAB / "T10_simulation.csv", index=False)
    c = s[s.source.str.contains("aggregated|HN")].copy()
    c["Source"] = c.source.map(
        {
            "HN (observed)": "Historical network",
            "SB aggregated": "Stationary bootstrap",
            "GARCH aggregated": "GARCH-t",
            "TG3 aggregated": "Tail-GAN v3",
            "DDPM aggregated": "DDPM",
        }
    )
    c = c.rename(
        columns={
            "design": "Design",
            "n": "Training hours",
            "eval_regime": "Regime",
            "reps": "Reps",
            "spearman": "Spearman",
            "top3_all3": "Top-3 = 3 (share)",
            "ES_excess_pct": "ES excess (%)",
        }
    )
    c = c[
        [
            "Design",
            "Training hours",
            "Regime",
            "Source",
            "Reps",
            "Spearman",
            "Top-3 = 3 (share)",
            "ES excess (%)",
        ]
    ]
    c = c[c["Regime"].isin(["R0", "R1s", "R2", "T0", "T1s", "T2"])]
    order = {
        "Historical network": 0,
        "Stationary bootstrap": 1,
        "GARCH-t": 2,
        "DDPM": 3,
        "Tail-GAN v3": 4,
    }
    c = c.sort_values(
        ["Design", "Training hours", "Regime", "Source"],
        key=lambda v: v.map(order) if v.name == "Source" else v,
    )
    c.round(2).to_csv(TAB / "T10_simulation_compact.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, des in zip(axes, ["A", "B"]):
        t = s[
            (s.design == des)
            & (s.n == 17520)
            & s.source.str.contains("aggregated|HN")
            & (s.reps >= 50)
        ]
        regs = list(dict.fromkeys(t.eval_regime))
        srcs = [
            x
            for x in ["HN (observed)"] + [f"{g} aggregated" for g in MAIN_GENS]
            if x in set(t.source)
        ]
        w = 0.8 / max(len(srcs), 1)
        for i, src in enumerate(srcs):
            y = [
                t[(t.eval_regime == r) & (t.source == src)].top3_all3.mean()
                for r in regs
            ]
            key = src.split()[0] if src.split()[0] in COL else "HN"
            ax.bar(
                np.arange(len(regs)) + i * w - 0.4 + w / 2,
                y,
                width=w * 0.92,
                color=COL[key],
                label=("Historical network" if key == "HN" else LAB[key]),
            )
        ax.set_xticks(range(len(regs)))
        ax.set_xticklabels(regs)
        ax.set_title(
            f"Design {des}: true top-3 recovered (share of replications)",
            fontsize=8.5,
            loc="left",
        )
        ax.set_ylim(0, 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1), fontsize=7.5
    )
    fig.tight_layout()
    save(fig, "F5_simulation_top3")


def sci(x):
    return f"{x:.0e}".replace("e-0", "e-")


def audit_table():
    """Tail-GAN implementation audit (T18): benchmark selection and evaluation, crypto v2.1 audit."""
    rows = []
    sel = json.loads((TAB / "tailgan_benchmark.json").read_text())
    for r in sel:
        lab = "v3 unscaled" if not r.get("out_scaling") else "v3 + output scaling"
        stage = (
            "Check (validation)"
            if not r.get("out_scaling")
            else "Selection (validation)"
        )
        rows.append(
            {
                "Stage": stage,
                "Configuration": f"{'no scaling' if not r.get('out_scaling') else 'scaled'}; G {sci(r['lr_g'])} / D {sci(r['lr_d'])}",
                "Seed": r.get("seed", 1),
                "Data scale": 1.0,
                "Tail-GAN error": f"{r['TailGAN_v3_err_vs_test']:.3f}",
                "Historical simulation error": f"{r['HSM_train_paths_err_vs_test']:.3f}",
                "Sampling floor": f"{r['sampling_floor_fresh_err_vs_test']:.3f}",
                "Marginal-quantile error (TG / HS)": np.nan,
                "Correlation error (TG / HS)": np.nan,
                "Training time (min)": round(r["seconds"] / 60),
            }
        )
    ev = TAB / "tailgan_benchmark_eval.json"
    if ev.exists():
        for r in json.loads(ev.read_text()):
            rows.append(
                {
                    "Stage": "Evaluation"
                    + ("" if r["data_scale"] == 1.0 else " (scale)"),
                    "Configuration": f"scaled; G {sci(r['lr_g'])} / D {sci(r['lr_d'])}",
                    "Seed": r["seed"],
                    "Data scale": r["data_scale"],
                    "Tail-GAN error": f"{r['TailGAN_err_vs_eval']:.3f}",
                    "Historical simulation error": f"{r['HSM_err_vs_eval']:.3f}",
                    "Sampling floor": f"{r['floor_err_vs_eval']:.3f}",
                    "Marginal-quantile error (TG / HS)": f"{r['TailGAN_diag']['marg']:.3f} / {r['HSM_diag']['marg']:.3f}",
                    "Correlation error (TG / HS)": f"{r['TailGAN_diag']['corr']:.3f} / {r['HSM_diag']['corr']:.3f}",
                    "Training time (min)": round(r["seconds"] / 60),
                }
            )
    df = pd.DataFrame(rows)
    order = {
        "Check (validation)": 0,
        "Selection (validation)": 1,
        "Evaluation": 2,
        "Evaluation (scale)": 3,
    }
    df = (
        df.assign(_o=df.Stage.map(order))
        .sort_values(["_o", "Data scale", "Seed"])
        .drop(columns="_o")
    )
    fmt(df).to_csv(TAB / "T18_tailgan_audit.csv", index=False)


def supp_tables():
    """Online Resource 3 tables (S*): event windows, Kraken and development-panel allocation, v2.1 audit."""
    nm = {
        "EW": "Equal weight",
        "HV": "Historical volatility",
        "HN": "Historical network",
        "SN-SB": "SN: stationary bootstrap",
        "SN-GARCH": "SN: GARCH-t",
        "SN-DDPM": "SN: DDPM",
        "SN-TG3": "SN: Tail-GAN v3",
        "FN (ex post)": "Future network (ex post)",
    }
    keep = ["EW", "HV", "HN"] + [f"SN-{g}" for g in MAIN_GENS] + ["FN (ex post)"]
    e = pd.read_csv(TAB / "rq3_event_windows_conf.csv")
    e = e[e.strategy.isin(keep)]
    ev = (
        e.pivot(index="event", columns="strategy", values="cum_return_pct")[keep]
        .rename(columns=nm)
        .reset_index()
    )
    fmt(ev, 2).rename(columns={"event": "Event window (cumulative return, %)"}).to_csv(
        TAB / "S1_event_windows.csv", index=False
    )
    k = pd.read_csv(TAB / "kraken_allocation.csv")
    k = (
        k[k.strategy.isin(keep)]
        .pivot(index="strategy", columns="prices", values="ES95_daily_pct")
        .reindex(keep)
        .reset_index()
    )
    k["strategy"] = k.strategy.map(nm)
    fmt(k, 3).rename(
        columns={
            "strategy": "Strategy (8 common assets)",
            "Binance USDT": "ES95 daily (%), Binance USDT",
            "Kraken USD": "ES95 daily (%), Kraken USD",
        }
    ).to_csv(TAB / "S2_kraken_allocation.csv", index=False)
    d = (
        pd.read_csv(TAB / "rq3_allocation_summary_dev.csv")
        .query("variant == 'main'")
        .set_index("strategy")
    )
    b = pd.read_csv(TAB / "rq3_es_diff_bootstrap_dev.csv")
    rows = []
    for kk in ["EW", "HV", "HN", "SN-SB", "SN-GARCH", "FN (ex post)"]:
        r = {
            "Strategy": nm[kk],
            "ES95 daily (%)": d.loc[kk, "ES95_daily_pct"],
            "Ann. volatility (%)": d.loc[kk, "ann_vol_pct"],
        }
        for base, lab in (
            ("HN", "ΔES vs HN"),
            ("HN [riskmatched]", "ΔES vs HN, risk-matched"),
        ):
            x = b[(b.base == base) & (b.strategy == kk)]
            if len(x) and kk != "HN":
                x = x.iloc[0]
                r[lab + " (pp) [95% interval]"] = (
                    f"{100 * x['diff']:.2f} [{100 * x['lo']:.2f}, {100 * x['hi']:.2f}]"
                )
        rows.append(r)
    fmt(pd.DataFrame(rows), 3).to_csv(TAB / "S3_dev_allocation.csv", index=False)
    # v2.1 Tail-GAN implementation-audit results on the crypto data (not part of the method comparison)
    m = pd.read_csv(TAB / "rq1_network_metrics_conf_all.csv")
    m = m[m.date.isin(TEST_DATES) & (m.gen == "TG") & (m.seed == 1)]
    p = pd.read_csv(TAB / "rq2_panel_diagnostics_conf_all.csv")
    p = p[p.date.isin(TEST_DATES) & (p.gen == "TG") & (p.seed == 1)]
    a = (
        pd.read_csv(TAB / "rq3_allocation_summary_conf.csv")
        .query("variant == 'main'")
        .set_index("strategy")
    )
    agg = m[m.level == "aggregated (mean of R)"]
    rows = [
        {
            "Quantity": "Aggregated network: relative Frobenius error",
            "Value": agg.N_fro.mean(),
        },
        {
            "Quantity": "Aggregated network: Spearman correlation with observed node scores",
            "Value": agg.N_spearman.mean(),
        },
        {
            "Quantity": "Aggregated network: top-3 overlap with observed (0–3)",
            "Value": agg.N_top3.mean(),
        },
        {
            "Quantity": "General diagnostics: marginal-quantile discrepancy",
            "Value": p.D_quantile.mean(),
        },
        {
            "Quantity": "General diagnostics: correlation discrepancy",
            "Value": p.D_corr.mean(),
        },
        {
            "Quantity": "Allocation: realised daily ES95 (%)",
            "Value": a.loc["SN-TG", "ES95_daily_pct"] if "SN-TG" in a.index else np.nan,
        },
    ]
    fmt(pd.DataFrame(rows), 3).to_csv(
        TAB / "S4_tailgan_v21_crypto_audit.csv", index=False
    )


def robust_tables():
    v = pd.read_csv(TAB / "robust_variants_conf.csv")
    v = v[v.date.isin(TEST_DATES)]
    names = {
        "tau10": "τ = 0.10",
        "tau01": "τ = 0.01",
        "4h": "4-hour returns (τ = 0.05)",
    }
    rows = []
    for var in ("tau10", "tau01", "4h"):
        x = v[v.variant == var]
        band = x[x.gen.str.startswith("MBB")]
        rows.append(
            {
                "Specification": names[var],
                "Network": "Bootstrap band (mean of 5 vs one)",
                "Refits": len(band),
                "Rel. Frobenius error": band.N_fro.mean(),
                "Spearman": band.N_spearman.mean(),
                "Top-3 overlap": band.N_top3.mean(),
                "Frobenius within band (share)": np.nan,
            }
        )
        for g in MAIN_GENS:
            y = (
                x[x.gen == g]
                .drop(columns=["fro_q95"])
                .merge(band[["date", "fro_q95"]], on="date")
            )
            if y.empty:
                continue
            rows.append(
                {
                    "Specification": names[var],
                    "Network": LAB[g] + " (aggregated, 5 panels)",
                    "Refits": len(y),
                    "Rel. Frobenius error": y.N_fro.mean(),
                    "Spearman": y.N_spearman.mean(),
                    "Top-3 overlap": y.N_top3.mean(),
                    "Frobenius within band (share)": (y.N_fro <= y.fro_q95).mean(),
                }
            )
    fmt(pd.DataFrame(rows)).to_csv(TAB / "T13_robust_specifications.csv", index=False)
    n = pd.read_csv(TAB / "negative_control_conf.csv")
    n = n[n.date.isin(TEST_DATES)]
    nc = {
        "Refits": len(n),
        "Rel. Frobenius error": n.N_fro.mean(),
        "Spearman": n.N_spearman.mean(),
        "Top-3 overlap": n.N_top3.mean(),
        "Quantile discrepancy": n.D_quantile.mean(),
        "ACF discrepancy": n.D_acf.mean(),
        "ACF² discrepancy": n.D_acf2.mean(),
        "Correlation discrepancy": n.D_corr.mean(),
        "Energy distance": n.D_energy24.mean(),
    }
    fmt(pd.DataFrame([nc])).to_csv(TAB / "T14_negative_control.csv", index=False)


def dev_tables():
    m = pd.read_csv(TAB / "rq1_network_metrics_dev_test.csv")
    rows = []
    for g in ("SB", "GARCH"):
        a = m[(m.gen == g) & (m.level == "aggregated (mean of R)")]
        rows.append(
            {
                "Network": LAB[g] + " (aggregated)",
                "Refits": len(a),
                "Rel. Frobenius error": a.N_fro.mean(),
                "Spearman": a.N_spearman.mean(),
                "Top-3 overlap": a.N_top3.mean(),
                "Frobenius within band (share)": a.pass_fro.mean(),
            }
        )
    b = m[(m.gen == "MBB") & (m.level == "MBB mean-of-R vs single")]
    rows.append(
        {
            "Network": "Bootstrap band (mean of 10 vs one; B = 30)",
            "Refits": len(b),
            "Rel. Frobenius error": b.N_fro.mean(),
            "Spearman": b.N_spearman.mean(),
            "Top-3 overlap": b.N_top3.mean(),
            "Frobenius within band (share)": np.nan,
        }
    )
    fmt(pd.DataFrame(rows)).to_csv(TAB / "T15_development_panel.csv", index=False)


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    which = sys.argv[1:] or [
        "t1",
        "t2",
        "rq",
        "figs",
        "rq3",
        "sim",
        "robust",
        "dev",
        "audit",
        "supp",
    ]
    if "t1" in which:
        table1()
    if "t2" in which:
        table2()
    if "rq" in which:
        rq_tables()
    if "figs" in which:
        fig_observed_network()
        fig_network_errors()
        fig_diag_vs_network()
    if "rq3" in which:
        rq3()
    if "sim" in which:
        sim_outputs()
    if "robust" in which:
        robust_tables()
    if "dev" in which:
        dev_tables()
    if "audit" in which:
        audit_table()
    if "supp" in which:
        supp_tables()
    print("ok")
