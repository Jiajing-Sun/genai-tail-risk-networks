"""Conditional allocation precision; reads frozen fits, writes only this directory.

Run from project root: .venv/bin/python Revision_20261107/es_precision/analyze.py
No fitting, tuning, model selection or source-output overwrites are performed.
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
import hashlib
import json
import pickle
import platform
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import backtest as bt
import netlib as nl

NAMES = ["HN", "SN-SB", "SN-GARCH", "SN-DDPM", "EW", "HV"]
GENS = {"SN-SB": "SB", "SN-GARCH": "GARCH", "SN-DDPM": "DDPM"}
DATES = pd.date_range("2022-01-01", "2025-10-01", freq="QS", tz="UTC")
EVENTS = {"Terra/LUNA": ("2022-05-07", "2022-05-20"), "FTX": ("2022-11-06", "2022-11-14"),
          "USDC de-peg": ("2023-03-09", "2023-03-14"), "Yen-carry unwind": ("2024-08-02", "2024-08-07"),
          "Oct-2025 liquidation": ("2025-10-10", "2025-10-12")}
SOURCES = set()

def read_pickle(path):
    path = Path(path)
    if not path.is_absolute() and path.parts[:2] == ("outputs", "refits"):
        path = _archive_refits().joinpath(*path.parts[2:])
    path = ROOT / path
    SOURCES.add(path)
    with path.open("rb") as f:
        return pickle.load(f)

def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE / name, index=False)

def es_columns(a):
    q = np.quantile(a, .95, axis=0)
    keep = a >= q
    return (a * keep).sum(axis=0) / keep.sum(axis=0)

def audit_path(schedule, hourly):
    hh = hourly.loc[(hourly.index >= bt.TEST_START) & (hourly.index < bt.TEST_END)]
    gross = np.exp(hh.to_numpy())
    hold, cash = np.zeros(hh.shape[1]), 1.0
    values, leverages, cashweights = [], [], []
    for t, timestamp in enumerate(hh.index):
        hold *= gross[t]
        total = hold.sum() + cash
        if timestamp in schedule:
            hold = schedule[timestamp] * total
            cash = (1 - schedule[timestamp].sum()) * total
        total = hold.sum() + cash
        assert total > 0
        values.append(total)
        leverages.append(np.abs(hold).sum() / total)
        cashweights.append(cash / total)
    idx = hh.index + pd.Timedelta(hours=1)
    return pd.Series(values, index=idx), np.array(leverages), np.array(cashweights)

def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z*z/(2*n)) / (1 + z*z/n)
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return center-half, center+half

def draw_indices(n, quarters, scheme, rng):
    kind, size = scheme
    if kind == "daily_stationary":
        return bt.stationary_indices(n, size, rng)
    selected = []
    while len(selected) < len(quarters):
        start = int(rng.integers(len(quarters)))
        selected.extend((start + k) % len(quarters) for k in range(size))
    return np.concatenate([quarters[i] for i in selected[:len(quarters)]])

def draws(a, quarters, scheme, count, seed):
    rng = np.random.default_rng(seed)
    out = np.empty((count, a.shape[1]-1))
    for b in range(count):
        ii = draw_indices(len(a), quarters, scheme, rng)
        es = es_columns(a[ii])
        out[b] = 100 * (es[1:] - es[0])
    return out

def main():
    ret = read_pickle("data/processed/ret_1h_conf.pkl")
    archive = read_pickle("outputs/allocation_conf.pkl")
    cols = list(ret.columns)
    hpath = ROOT / "data/processed/close_1h_conf.pkl"
    SOURCES.add(hpath)
    hourly = bt.holding_returns("conf")
    weights = {name: {} for name in NAMES}
    covs = {}
    for d in DATES:
        directory = Path("outputs/refits/conf") / str(d.date())
        ref = read_pickle(directory / "reference.pkl")
        assert list(ref["cols"]) == cols
        weights["HN"][d] = bt.target_weights(nl.rank_nodes(ref["obs"]["W"])[:3], len(cols))
        weights["EW"][d] = np.repeat(1/len(cols), len(cols))
        history = ret.loc[(ret.index >= d-pd.DateOffset(months=24)) & (ret.index < d)].dropna()
        weights["HV"][d] = bt.target_weights(np.argsort(-history.std().to_numpy(), kind="stable")[:3], len(cols))
        for name, gen in GENS.items():
            fit = read_pickle(directory / f"results_{gen}_s1.pkl")
            w = np.mean([n["W"] for n in fit["nets"]], axis=0)
            weights[name][d] = bt.target_weights(nl.rank_nodes(w)[:3], len(cols))
        trailing = ret.loc[(ret.index >= d-pd.Timedelta(hours=2160)) & (ret.index < d)].dropna()
        covs[d] = (np.cov(trailing.to_numpy().T), len(trailing))
    # The corrected primary SB fit selects the same assets at every refit.
    boundary_file = ROOT / "Revision_20261102/boundary/refit_metrics.csv"
    SOURCES.add(boundary_file)
    boundary = pd.read_csv(boundary_file)
    for d in DATES:
        row = boundary[(boundary.date == str(d.date())) & (boundary.version == "corrected")].iloc[0]
        selected = set(row.selected.split())
        expected = {cols[i].replace("USDT", "") for i in np.flatnonzero(weights["SN-SB"][d] < .1)}
        assert selected == expected

    exposure, exposure_summary, taildates, tailsummary, quarter_summary, precision, checks = [], [], [], [], [], [], []
    powercurves, mdes, calibrations = [], [], []
    loss_frames = {}
    for variant in ("main", "riskmatched"):
        loss_frames[variant] = pd.DataFrame({name: archive["losses"][variant][name] for name in NAMES})
        frame = loss_frames[variant]
        assert len(frame) == 1461 and not frame.isna().any().any()
        frame.to_csv(HERE / f"daily_losses_{variant}.csv", index_label="loss_interval_end_utc")
        loss_days = frame.index-pd.Timedelta(days=1)
        periods = loss_days.tz_localize(None).to_period("Q")
        quarters = [np.flatnonzero(periods == q) for q in periods.unique()]
        assert len(quarters) == 16
        for name in NAMES:
            schedule = {}
            scales = []
            for d, w in weights[name].items():
                cov, hours = covs[d]
                base = weights["HN"][d]
                scale = np.sqrt(base@cov@base / (w@cov@w)) if variant == "riskmatched" else 1.0
                scaled = w*scale
                schedule[d] = scaled
                scales.append(scale)
                row = dict(variant=variant, strategy=name, refit_date=str(d.date()), covariance_complete_hours=hours,
                           scale=scale, risky_target_gross=float(np.abs(scaled).sum()), cash_target=float(1-scaled.sum()),
                           borrowing_target=float(max(scaled.sum()-1, 0)),
                           annualized_forecast_vol_pct=float(100*np.sqrt(scaled@cov@scaled*24*365)))
                row.update({"weight_"+c: float(v) for c, v in zip(cols, scaled)})
                exposure.append(row)
            nav, lev, cash = audit_path(schedule, hourly)
            recomputed = bt.daily_losses(nav)
            np.testing.assert_allclose(recomputed, frame[name], rtol=1e-10, atol=1e-12)
            checks.append(dict(variant=variant, strategy=name, n_days=len(frame),
                               max_abs_loss_reconstruction_error=float(np.max(np.abs(recomputed-frame[name])))))
            values = frame[name].to_numpy()
            cutoff = float(np.quantile(values, .95))
            tail = values >= cutoff
            total_tail_loss = values[tail].sum()
            exposure_summary.append(dict(variant=variant, strategy=name, scale_min=min(scales), scale_median=np.median(scales),
                scale_max=max(scales), targets_with_borrowing=sum(s>1+1e-12 for s in scales),
                hourly_gross_risky_min=lev.min(), hourly_gross_risky_median=np.median(lev), hourly_gross_risky_max=lev.max(),
                hourly_cash_weight_min=cash.min(), hourly_cash_weight_max=cash.max(),
                realized_annualized_vol_pct=100*frame[name].std()*np.sqrt(365), daily_ES95_pct=100*bt.es(values),
                daily_VaR95_pct=100*cutoff, tail_days=int(tail.sum()), n_days=len(values)))
            event_labels=[]
            for day in loss_days:
                event_labels.append(";".join(event for event, (start,end) in EVENTS.items()
                                             if pd.Timestamp(start,tz="UTC")<=day<=pd.Timestamp(end,tz="UTC")))
            for i in np.flatnonzero(tail):
                taildates.append(dict(variant=variant,strategy=name,loss_day_utc=str(loss_days[i].date()),
                    loss_interval_end_utc=frame.index[i].isoformat(),loss_pct=100*values[i],
                    year=loss_days[i].year,quarter=str(periods[i]),prespecified_event=event_labels[i],
                    share_of_tail_loss=values[i]/total_tail_loss))
            groups = [("year", str(y), loss_days.year == y) for y in sorted(set(loss_days.year))]
            groups += [("event", e, np.array([e in label.split(";") for label in event_labels])) for e in EVENTS]
            groups += [("event", "outside_prespecified_events", np.array([not label for label in event_labels]))]
            for kind,label,mask in groups:
                selected = tail & mask
                tailsummary.append(dict(variant=variant,strategy=name,group_type=kind,group=label,
                    calendar_days=int(mask.sum()),tail_days=int(selected.sum()),share_of_tail_days=float(selected.sum()/tail.sum()),
                    share_of_tail_loss=float(values[selected].sum()/total_tail_loss)))
            for q,ii in zip(periods.unique(),quarters):
                quarter_summary.append(dict(variant=variant,strategy=name,quarter=str(q),days=len(ii),
                    annualized_vol_pct=100*np.std(values[ii],ddof=1)*np.sqrt(365),
                    full_sample_tail_days=int(tail[ii].sum()), share_of_full_sample_tail_loss=float(values[ii][tail[ii]].sum()/total_tail_loss)))
        a = frame.to_numpy()
        point = 100*(es_columns(a)[1:]-es_columns(a)[0])
        schemes = [("daily_stationary", size) for size in (5,10,20,40,60)]
        schemes += [("quarter_circular_blocks",size) for size in (1,2,4)]
        for kind,size in schemes:
            scheme=(kind,size)
            seed=71100+(0 if variant=="main" else 1000)+(size if kind=="daily_stationary" else 100+size)
            samples=draws(a,quarters,scheme,4000,seed)
            for j,name in enumerate(NAMES[1:]):
                lo,hi=np.quantile(samples[:,j],[.025,.975])
                precision.append(dict(variant=variant,strategy=name,scheme=kind,block_length=size,
                    block_unit="days" if kind=="daily_stationary" else "quarters",bootstrap_draws=len(samples),seed=seed,
                    ES_difference_pp=point[j],percentile_lo_pp=lo,percentile_hi_pp=hi,
                    bootstrap_sd_pp=np.std(samples[:,j],ddof=1),conditional_share_positive=np.mean(samples[:,j]>0)))
            print(variant,kind,size,"complete",flush=True)
        # Explicit stylized conditional alternative: add delta/100 to every strategy daily log loss.
        # ES is translation equivariant, so resampling the null-adjusted paired paths gives draws-point.
        # Null calibration and checks use separate RNG streams. No retraining takes place.
        if variant == "riskmatched":
            for size in (1,2,4):
                scheme=("quarter_circular_blocks",size)
                cal=draws(a,quarters,scheme,8000,72100+size)-point
                val=draws(a,quarters,scheme,8000,73100+size)-point
                for j,name in enumerate(NAMES[1:4]):
                    lower,upper=np.quantile(cal[:,j],[.025,.975])
                    null_reject=(val[:,j]<lower)|(val[:,j]>upper)
                    ci=wilson(int(null_reject.sum()),len(val))
                    calibrations.append(dict(strategy=name,quarter_block_length=size,calibration_draws=len(cal),validation_draws=len(val),
                        calibration_seed=72100+size,validation_seed=73100+size,critical_lower_pp=lower,critical_upper_pp=upper,
                        null_rejection_rate=np.mean(null_reject),null_rate_mc_lo=ci[0],null_rate_mc_hi=ci[1]))
                    for direction in (-1,1):
                        found=False
                        for delta in np.arange(0,1.00001,.0025):
                            shifted=val[:,j]+direction*delta
                            reject=(shifted<lower)|(shifted>upper)
                            k=int(reject.sum()); rate=k/len(val); lo,hi=wilson(k,len(val))
                            powercurves.append(dict(strategy=name,quarter_block_length=size,direction=direction,ES_shift_pp=direction*delta,
                                rejection_rate=rate,mc_lo=lo,mc_hi=hi,draws=len(val)))
                            if not found and rate>=.80:
                                mdes.append(dict(strategy=name,quarter_block_length=size,direction=direction,
                                    detectable_constant_shift_pp=delta,estimated_power=rate,power_mc_lo=lo,power_mc_hi=hi,
                                    grid_step_pp=.0025,target_power=.8,two_sided_level=.05))
                                found=True
                        assert found, (name,size,direction)
                print("conditional shift experiment",size,"quarters complete",flush=True)
    for filename,rows in [("target_exposures.csv",exposure),("exposure_summary.csv",exposure_summary),("es_tail_dates.csv",taildates),
        ("tail_concentration.csv",tailsummary),("quarter_summary.csv",quarter_summary),("paired_precision.csv",precision),
        ("reconstruction_checks.csv",checks),("conditional_shift_power.csv",powercurves),
        ("conditional_shift_mde.csv",mdes),("conditional_null_calibration.csv",calibrations)]:
        save(filename,rows)
    manifest=[]
    for path in sorted(SOURCES):
        manifest.append(dict(path=str(_archive_relative(path)),bytes=path.stat().st_size,
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    metadata=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        source_files=manifest,strategies=NAMES,variants=["main","riskmatched"],ES_level=.95,
        analysis_status="exploratory, conditional on archived fitted strategies; no retraining",
        daily_loss_assignment="UTC date of interval start, end timestamp minus one day",
        precision="paired percentile intervals; resample identical day/quarter indices for all strategies",
        quarterly_resampling="sample 16 quarters in circular blocks of 1, 2 or 4; retain all days, allowing resample length to vary",
        shift_alternative="for each strategy subtract its observed ES difference from every daily loss to impose empirical null; then add delta percentage points to every daily loss",
        shift_test="two-sided empirical null 2.5%/97.5% critical values from 8000 calibration draws; rejection rate from independent 8000 draws",
        limitations=["16 observed quarters; empirical resampling model only, not a calibrated population test",
          "overlapping 24-month training windows are not resimulated; four-quarter blocks still do not span all induced dependence",
          "no model refitting, new regimes, asset selection or generator training uncertainty",
          "constant daily loss translation is a deliberately restrictive alternative, not a new implementable portfolio",
          "Monte Carlo intervals condition on estimated critical values and quantify simulation precision, not population validity",
          "power thresholds are grid estimates in this conditional model, not an economic equivalence margin"])
    (HERE/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("Wrote",HERE,flush=True)

if __name__=="__main__":
    main()
