"""Archived-path nearest-neighbour diagnostic; no training or source mutation.

Run with the project's .venv/bin/python. Outputs remain beside this script.
The protocol below is fixed before inspection of the diagnostic results.
"""
from __future__ import annotations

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

import argparse
import hashlib
import json
import platform
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = {
    "version": "2026-11-07.1",
    "refits": [f"{y}-{m:02d}-01" for y in range(2022, 2026) for m in (1, 4, 7, 10)],
    "generator_seed": 1,
    "window_lengths_hours": [168, 24],
    "training_history": "The same trailing 24 calendar months as the archived refit.",
    "scaling": "Divide all assets by the original training complete-row sample SD (ddof=1); do not centre or refit scaling on held-out data. Archived paths already use these units.",
    "reference_library": "Every consecutive complete training window at stride 1. This retains all candidate training examples; reference windows overlap, but none overlaps held-out queries.",
    "held_out": "The next calendar quarter, after an embargo of 168 hours from the refit date; greedily select consecutive complete windows without overlap. No random split of overlapping training windows.",
    "generated_queries": "All archived seed-1 paths. For 24h sensitivity divide each 168h path into seven non-overlapping fragments; never cross path boundaries.",
    "distance": "Euclidean distance divided by sqrt(hours * assets), i.e. RMS difference in original training-SD units. Brute-force search over all reference windows using float64 arithmetic, then recompute selected distance directly.",
    "reference_generator": "Archived original stationary-bootstrap paths, a deliberate training-data resampling baseline, not an independent no-memorisation null.",
    "extreme_subset": "Cross-asset mean cumulative raw log return <= the 5th percentile of the same score over the training reference windows, separately for each refit and window length. This is a basket log-return score, not a rebalanced portfolio return.",
    "numerical_copy_threshold_rms": 1e-6,
    "near_duplicate_threshold_rms": 0.01,
    "secondary_near_threshold_rms": 0.1,
    "relative_near_threshold": "0.1 times the median held-out-to-training distance within each refit and horizon; descriptive sensitivity, not a calibrated test.",
    "aggregation": "Publish pooled query statistics and unweighted means of refit-level statistics separately. No IID standard errors, significance claims, or calibration claims.",
    "limitations": [
        "Held-out market conditions may differ from training; nearest-neighbour proximity depends on volatility, distributional fit and dimension, as well as copying.",
        "Future quarters are held out relative to their own refit but can enter later refits; rolling training histories and generated panels are dependent.",
        "Only the archived primary seed is assessed, at 168h and non-overlapping 24h fragment resolution; shorter fragments, transformations or other forms of memorisation are not excluded.",
        "Near-duplicate thresholds are operational descriptive tolerances, not privacy or membership-inference guarantees.",
        "The 168h embargo reduces immediate adjacency but does not prove temporal independence. Extreme held-out subsets can be sparse or empty.",
        "The analysis is retrospective and does not evaluate training convergence, clipping sensitivity or a new tail-focused model."
    ]
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def starts_for(a, horizon):
    complete = np.isfinite(a).all(axis=1)
    return np.flatnonzero(np.lib.stride_tricks.sliding_window_view(complete, horizon).all(axis=1))


def nonoverlap(starts, horizon):
    selected = []
    next_start = 0
    for s in starts:
        if s >= next_start:
            selected.append(s)
            next_start = s + horizon
    return np.array(selected, dtype=int)


def make_windows(a, starts, horizon):
    # float32 matches gens_neural.training_windows and the archived path dtype.
    return np.stack([a[s:s + horizon] for s in starts]).astype(np.float32)


def nearest(query, library, batch=96):
    q = query.reshape(len(query), -1).astype(np.float64)
    t = library.reshape(len(library), -1).astype(np.float64)
    tn = np.einsum("ij,ij->i", t, t)
    out_distance, out_idx = [], []
    for start in range(0, len(q), batch):
        x = q[start:start + batch]
        d2 = np.einsum("ij,ij->i", x, x)[:, None] + tn[None, :] - 2 * (x @ t.T)
        ix = np.argmin(d2, axis=1)
        d = np.sqrt(np.mean((x - t[ix]) ** 2, axis=1))
        out_distance.extend(d.tolist())
        out_idx.extend(ix.tolist())
    return np.array(out_distance), np.array(out_idx)


def check_distance_implementation(library, queries):
    # Direct full-library subtraction independently verifies the matrix identity
    # for real archived queries; exact copies verify numerical threshold handling.
    sample = np.concatenate([library[[0, len(library) // 2, -1]], queries[:3]])
    fast, idx = nearest(sample, library)
    direct = np.array([np.sqrt(np.min(np.mean((library.astype(np.float64) - x.astype(np.float64)) ** 2, axis=(1, 2)))) for x in sample])
    assert np.allclose(fast, direct, atol=1e-12, rtol=1e-12), (fast, direct)
    assert np.array_equal(fast[:3], np.zeros(3))
    return {"maximum_absolute_distance_error": float(np.max(np.abs(fast - direct))), "verified_queries": len(sample)}


def describe(df, extra):
    if len(df) == 0:
        return {**extra, "n": 0}
    d = df.distance_rms.to_numpy()
    return {
        **extra, "n": len(df), "mean_distance": float(d.mean()),
        "median_distance": float(np.median(d)), "min_distance": float(d.min()),
        "p05_distance": float(np.quantile(d, .05)), "p95_distance": float(np.quantile(d, .95)),
        "numerical_copy_count": int(df.numerical_copy.sum()),
        "numerical_copy_share": float(df.numerical_copy.mean()),
        "near_duplicate_count": int(df.near_duplicate.sum()),
        "near_duplicate_share": float(df.near_duplicate.mean()),
        "near_01_share": float(df.near_01.mean()),
        "relative_near_share": float(df.relative_near.mean()),
        "below_heldout_p05_share": float(df.below_heldout_p05.mean()),
        "median_ratio_to_heldout_median": float(np.median(df.ratio_to_heldout_median)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dates", nargs="*", default=PROTOCOL["refits"])
    args = parser.parse_args()
    protocol_file = HERE / "protocol.json"
    if protocol_file.exists():
        assert json.loads(protocol_file.read_text()) == PROTOCOL, "Existing protocol differs."
    else:
        protocol_file.write_text(json.dumps(PROTOCOL, indent=2) + "\n")
    source = ROOT / "data/processed/ret_1h_conf.pkl"
    returns = pd.read_pickle(source)
    assert returns.index.is_unique and returns.index.is_monotonic_increasing
    assert (returns.index.to_series().diff().iloc[1:] == pd.Timedelta(hours=1)).all(), "Time grid must be hourly."
    manifest = {str(_archive_relative(source)): sha(source), "run_diagnostic.py": sha(Path(__file__))}
    rows, summaries, refit_metadata, checks = [], [], [], []
    started = time.monotonic()
    for date in args.dates:
        date_start = time.monotonic()
        d = pd.Timestamp(date, tz="UTC")
        archive = _archive_refits(full=True)/'conf' / date
        train = returns.loc[(returns.index >= d - pd.DateOffset(months=24)) & (returns.index < d)]
        held = returns.loc[(returns.index >= d + pd.Timedelta(hours=168)) & (returns.index < d + pd.DateOffset(months=3))]
        assert train.index.max() < held.index.min()
        scale = train.loc[train.notna().all(axis=1)].std(ddof=1).to_numpy()
        ref = pickle.loads((archive / "reference.pkl").read_bytes())
        info = pickle.loads((archive / "results_DDPM_s1.pkl").read_bytes())["info"]
        assert list(returns.columns) == ref["cols"]
        assert np.allclose(scale, ref["scale"], rtol=1e-13, atol=1e-15)
        x, y = train.to_numpy() / scale, held.to_numpy() / scale
        paths = {}
        for gen in ("DDPM", "SB"):
            p = archive / f"paths_{gen}_s1.npz"
            paths[gen] = np.load(p)["P"]
            assert np.isfinite(paths[gen]).all() and paths[gen].shape[1:] == (168, len(scale))
            manifest[str(_archive_relative(p))] = sha(p)
        for p in (archive / "reference.pkl", archive / "results_DDPM_s1.pkl", ROOT / "code/gens_neural.py", ROOT / "code/run_refit.py", ROOT / "code/gens_classic.py"):
            manifest[str(_archive_relative(p))] = sha(p)
        for h in PROTOCOL["window_lengths_hours"]:
            train_starts = starts_for(x, h)
            held_starts = nonoverlap(starts_for(y, h), h)
            assert np.all(np.diff(held_starts) >= h)
            library = make_windows(x, train_starts, h)
            hold_windows = make_windows(y, held_starts, h)
            if h == 168:
                assert len(library) == info["train_windows"]
            queries = {"HELDOUT": hold_windows, **{g: a.reshape(-1, h, len(scale)) for g, a in paths.items()}}
            if date == args.dates[0]:
                checks.append({"date": date, "hours": h, **check_distance_implementation(library, queries["DDPM"])})
            training_score = (library.astype(np.float64) * scale).sum(axis=1).mean(axis=1)
            extreme_threshold = float(np.quantile(training_score, .05))
            distances = {g: nearest(a, library) for g, a in queries.items()}
            base_median = float(np.median(distances["HELDOUT"][0]))
            base_p05 = float(np.quantile(distances["HELDOUT"][0], .05))
            assert base_median > 0
            for gen, q in queries.items():
                scores = (q.astype(np.float64) * scale).sum(axis=1).mean(axis=1)
                dd, ii = distances[gen]
                for j, (distance, nearest_index) in enumerate(zip(dd, ii)):
                    path_id = j // (168 // h) if gen != "HELDOUT" else None
                    fragment = j % (168 // h) if gen != "HELDOUT" else None
                    rows.append({
                        "date": date, "hours": h, "source": gen, "query_id": j,
                        "archive_path_index": path_id, "fragment_index": fragment,
                        "heldout_start": str(held.index[held_starts[j]]) if gen == "HELDOUT" else "",
                        "nearest_training_start": str(train.index[train_starts[nearest_index]]),
                        "distance_rms": distance, "ratio_to_heldout_median": distance / base_median,
                        "raw_mean_cumulative_log_return": scores[j], "extreme_threshold": extreme_threshold,
                        "extreme": bool(scores[j] <= extreme_threshold),
                        "numerical_copy": bool(distance <= PROTOCOL["numerical_copy_threshold_rms"]),
                        "near_duplicate": bool(distance <= PROTOCOL["near_duplicate_threshold_rms"]),
                        "near_01": bool(distance <= PROTOCOL["secondary_near_threshold_rms"]),
                        "relative_near": bool(distance <= .1 * base_median),
                        "below_heldout_p05": bool(distance <= base_p05),
                    })
            refit_metadata.append({"date": date, "hours": h, "training_start": str(train.index.min()), "training_end": str(train.index.max()), "training_complete_rows": int(train.notna().all(axis=1).sum()), "n_reference_windows": len(library), "heldout_start": str(held.index.min()), "heldout_end": str(held.index.max()), "n_nonoverlap_heldout": len(held_starts), "n_DDPM": len(queries["DDPM"]), "n_SB": len(queries["SB"]), "heldout_median_distance": base_median, "heldout_p05_distance": base_p05, "training_extreme_threshold": extreme_threshold, "scale": scale.tolist(), "assets": list(returns.columns)})
        print(f"{date}: completed both horizons in {time.monotonic() - date_start:.2f}s", flush=True)
    df = pd.DataFrame(rows)
    for (date, h, gen), group in df.groupby(["date", "hours", "source"], sort=True):
        for subset, data in (("all", group), ("extreme", group.loc[group.extreme])):
            summaries.append(describe(data, {"date": date, "hours": h, "source": gen, "subset": subset}))
    refit_summary = pd.DataFrame(summaries)
    pooled = []
    for (h, gen), group in df.groupby(["hours", "source"], sort=True):
        for subset, data in (("all", group), ("extreme", group.loc[group.extreme])):
            pooled.append(describe(data, {"hours": h, "source": gen, "subset": subset}))
    macro = []
    for (h, gen, subset), group in refit_summary.groupby(["hours", "source", "subset"], sort=True):
        nonempty = group.loc[group.n > 0]
        macro.append({"hours": h, "source": gen, "subset": subset, "nonempty_refits": len(nonempty), "refit_mean_of_median_distance": float(nonempty.median_distance.mean()), "refit_mean_of_near_duplicate_share": float(nonempty.near_duplicate_share.mean()), "refit_mean_of_numerical_copy_share": float(nonempty.numerical_copy_share.mean()), "refit_mean_of_median_ratio_to_heldout_median": float(nonempty.median_ratio_to_heldout_median.mean())})
    df.to_csv(HERE / "query_distances.csv", index=False)
    refit_summary.to_csv(HERE / "refit_summary.csv", index=False)
    pd.DataFrame(pooled).to_csv(HERE / "pooled_summary.csv", index=False)
    pd.DataFrame(macro).to_csv(HERE / "refit_macro_summary.csv", index=False)
    summary = {"protocol": PROTOCOL, "run_dates": args.dates, "elapsed_seconds": time.monotonic() - started, "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(), "input_sha256": manifest, "distance_checks": checks, "refit_metadata": refit_metadata, "pooled": pooled, "refit_macro": macro}
    (HERE / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"elapsed_seconds": summary["elapsed_seconds"], "pooled": pooled}, indent=2), flush=True)


if __name__ == "__main__":
    main()
