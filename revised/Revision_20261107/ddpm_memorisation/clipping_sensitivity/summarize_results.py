"""Collate the completed, fixed-design validation sensitivity."""

# Anonymous-package adaptation: only input locations/defaults are changed.
import os as _archive_os
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.dont_write_bytecode = True
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents
                     if (p / "code/revision_archive_paths.py").is_file())
_archive_sys.path.insert(0, str(_archive_root / "code"))
from revision_archive_paths import refits as _archive_refits, corrected_outputs as _archive_outputs, legacy_outputs as _archive_legacy, relative_source as _archive_relative
_archive_os.environ.setdefault("REFITS_DIR", str(_archive_refits()))
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import run_clipping as C


def main():
    rows, checks, losses = [], [], []
    for date in C.PROTOCOL["validation_dates"]:
        od = C.HERE / date
        net = pd.read_csv(od / "network_metrics.csv")
        tail = pd.read_csv(od / "tail_metrics.csv")
        quantile = pd.read_csv(od / "asset_quantiles.csv")
        loss = pd.read_csv(od / "denoising_loss.csv")
        ema = json.loads((od / "terminal_ema_denoising_loss.json").read_text())
        archived = pickle.loads((_archive_refits()/'conf' / date / "results_DDPM_s1.pkl").read_bytes())["info"]
        training = pd.read_csv(od / "training_loss.csv").set_index("iteration")
        matched = [{"iteration": int(it), "archived_loss": original, "new_loss": float(training.loc[it, "batch_loss"]), "absolute_difference": abs(original-float(training.loc[it, "batch_loss"]))} for it, original in archived["loss_hist"]]
        original_nets = pickle.loads((_archive_refits()/'conf' / date / "results_DDPM_s1.pkl").read_bytes())["nets"]
        network_difference = max(float(np.abs(np.load(od/f"network_clip_1.5_p{j:02d}.npz")["W"]-v["W"]).max()) for j,v in enumerate(original_nets))
        checks.append({"date": date, "sampler": json.loads((od / "sampler_equivalence.json").read_text()), "baseline_reproduction": json.loads((od / "archived_baseline_reproduction.json").read_text()), "archived_training_loss_comparison": matched, "maximum_baseline_network_difference": network_difference})
        losses.append({"date": date, "online_start_train_mse": float(loss.iloc[0].train_denoising_mse), "online_end_train_mse": float(loss.iloc[-1].train_denoising_mse), "online_start_heldout_mse": float(loss.iloc[0].heldout_denoising_mse), "online_end_heldout_mse": float(loss.iloc[-1].heldout_denoising_mse), "online_lowest_heldout_step": int(loss.loc[loss.heldout_denoising_mse.idxmin(), "step"]), **ema})
        for multiplier in C.PROTOCOL["clipping_multipliers"]:
            source = f"clip_{multiplier:.1f}"
            n = net.loc[net.source == source].iloc[0].to_dict()
            metadata = json.loads((od / f"sampling_clip_{multiplier:.1f}.json").read_text())
            q = quantile.loc[quantile.source == source]
            row = {"date": date, "multiplier": multiplier, "clipped_prediction_fraction": metadata["clipped_prediction_fraction"], "paths_ever_clipped_fraction": metadata["paths_ever_clipped_fraction"], "mean_asset_q01": float(q.q01_hourly_log_return.mean()), "mean_asset_q05": float(q.q05_hourly_log_return.mean()), **n}
            for h, lev in ((1,.99), (24,.95), (24,.99), (168,.95)):
                t = tail.loc[(tail.source == source) & (tail.horizon_hours == h) & (tail.level == lev)].iloc[0]
                row[f"ES_h{h}_level{lev}"] = float(t.ES_log_score)
            rows.append(row)
    frame = pd.DataFrame(rows)
    original_sensitivity_columns = [v for v in frame.columns if (v.startswith("ES_h") or v in ("mean_asset_q01", "mean_asset_q05")) and not v.endswith("_relative_change_vs_1p5")]
    for date in C.PROTOCOL["validation_dates"]:
        baseline = frame.loc[(frame.date == date) & (frame.multiplier == 1.5)].iloc[0]
        for col in original_sensitivity_columns:
            frame.loc[frame.date == date, col+"_relative_change_vs_1p5"] = frame.loc[frame.date == date, col]/baseline[col]-1
    frame.to_csv(C.HERE / "validation_sensitivity_summary.csv", index=False)
    pd.DataFrame(losses).to_csv(C.HERE / "validation_denoising_summary.csv", index=False)
    json_rows = json.loads(frame.to_json(orient="records"))
    result = {"protocol": C.PROTOCOL, "checks": checks, "losses": losses, "rows": json_rows, "script_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in C.HERE.glob("*.py")}}
    C.dump_json(result, C.HERE / "results.json")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, date in zip(axes, C.PROTOCOL["validation_dates"]):
        loss = pd.read_csv(C.HERE / date / "denoising_loss.csv")
        ema = json.loads((C.HERE / date / "terminal_ema_denoising_loss.json").read_text())
        for label, column, color, style in (("Training reference", "train_denoising_mse", "#2E4057", "-"), ("Held-out quarter", "heldout_denoising_mse", "#BB4B14", "--")):
            ax.plot(loss.step, loss[column], style, marker="o", markersize=3, color=color, label=label+" (online)")
            ax.scatter([6000], [ema[column]], marker="x", s=55, color=color, label=label+" (terminal EMA)")
        ax.set(title=date, xlabel="Training iterations", xticks=[0, 2000, 4000, 6000], ylim=(0, 1.05))
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Fixed-noise denoising MSE")
    axes[1].legend(fontsize=7, frameon=False)
    fig.savefig(C.HERE / "validation_denoising_loss.pdf")
    fig.savefig(C.HERE / "validation_denoising_loss.png", dpi=200)
    plt.close(fig)
    print(frame[["date", "multiplier", "clipped_prediction_fraction", "mean_asset_q01", "ES_h24_level0.95", "N_top3", "N_fro", "vs_clip1p5_N_top3"]].to_string(index=False))


if __name__ == "__main__":
    main()
