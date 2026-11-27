"""Common-noise reverse-step clipping sensitivity and saved-network evaluation.
Run after run_clipping.py. All computation stays inside this experiment directory.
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
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
import run_clipping as C
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def restore(date):
    state = torch.load(C.HERE / date / "terminal_ema.pt", map_location="cpu", weights_only=False)
    model = C.GN.DDPM(**C.CONFIG)
    model.dev = C.GN.device()
    model.N, model.sd = state["N"], state["sd"]
    model.clip = 1.5 * state["max_abs_training"] / state["sd"]
    model.net = C.GN.Denoiser(model.N, ch=C.CONFIG["ch"]).to(model.dev)
    model.net.load_state_dict(state["model"])
    model.net.eval()
    model.betas = torch.tensor(C.GN.cosine_betas(C.CONFIG["T"]), dtype=torch.float32, device=model.dev)
    model.alphas = 1 - model.betas
    model.ab = torch.cumprod(model.alphas, 0)
    return model, state


@torch.no_grad()
def sample(model, count, multiplier, chunk=512):
    generator = torch.Generator(device="cpu").manual_seed(1001)
    noise_hash = hashlib.sha256()
    limit = model.clip if multiplier == 1.5 else multiplier * model.clip / 1.5
    all_paths, any_clipped = [], []
    clipped_count = torch.zeros(C.CONFIG["T"], dtype=torch.int64, device=model.dev)
    total_count = np.zeros(C.CONFIG["T"], dtype=np.int64)
    for first in range(0, count, chunk):
        b = min(chunk, count-first)
        noise = torch.randn((b, model.N, 168), generator=generator)
        noise_hash.update(noise.numpy().tobytes())
        xt = noise.to(model.dev)
        path_flag = torch.zeros(b, dtype=torch.bool, device=model.dev)
        for t in range(C.CONFIG["T"]-1, -1, -1):
            tt = torch.full((b,), t, device=model.dev, dtype=torch.long)
            eps = model.net(xt, tt)
            a, ab = model.alphas[t], model.ab[t]
            previous = model.ab[t-1] if t > 0 else torch.tensor(1.0, device=model.dev)
            raw_x0 = (xt-(1-ab).sqrt()*eps)/ab.sqrt()
            mask = raw_x0.abs() > limit
            clipped_count[t] += mask.sum()
            total_count[t] += mask.numel()
            path_flag |= mask.any(dim=2).any(dim=1)
            x0 = raw_x0.clamp(-limit, limit)
            mean = (model.betas[t]*previous.sqrt()/(1-ab))*x0 + ((1-previous)*a.sqrt()/(1-ab))*xt
            if t > 0:
                variance = model.betas[t]*(1-previous)/(1-ab)
                noise = torch.randn((b, model.N, 168), generator=generator)
                noise_hash.update(noise.numpy().tobytes())
                xt = mean+variance.sqrt()*noise.to(model.dev)
            else:
                xt = x0
        all_paths.append(xt.permute(0, 2, 1).cpu().numpy()*model.sd)
        any_clipped.extend(path_flag.cpu().numpy().tolist())
    paths = np.concatenate(all_paths).astype(np.float32)
    counts = clipped_count.cpu().numpy()
    metadata = {"multiplier": multiplier, "n_paths": count, "chunk": chunk, "sampling_seed": 1001,
                "noise_sha256": noise_hash.hexdigest(), "normalised_x0_bound": limit,
                "clipped_prediction_fraction": float(counts.sum()/total_count.sum()),
                "paths_ever_clipped_count": int(sum(any_clipped)), "paths_ever_clipped_fraction": float(np.mean(any_clipped)),
                "clipped_counts_by_step": counts.tolist(), "prediction_counts_by_step": total_count.tolist()}
    assert np.isfinite(paths).all()
    return paths, metadata


def sample_date(date):
    od = C.HERE / date
    model, state = restore(date)
    terminal_loss_file = od / "terminal_ema_denoising_loss.json"
    if not terminal_loss_file.exists():
        x, seg, scale, hx, hs, ref = C.load_data(date)
        train_windows = C.GN.training_windows(x, seg).astype(np.float32)
        held_windows = C.DG.observed_paths(hx, hs).astype(np.float32)
        selected = np.linspace(0, len(train_windows)-1, len(held_windows)).round().astype(int)
        eg = torch.Generator(device="cpu").manual_seed(20261107)
        n_eval = 32*len(held_windows)
        et = torch.randint(0, C.CONFIG["T"], (n_eval,), generator=eg)
        ee = torch.randn((n_eval, model.N, 168), generator=eg)
        output = {"weights": "terminal 6000-step EMA", "step": 6000, "n_train_reference_windows": len(held_windows), "n_heldout_windows": len(held_windows), "noise_replicates": 32}
        with torch.no_grad():
            for label, windows in (("train", train_windows[selected]), ("heldout", held_windows)):
                arr = np.tile(windows, (32, 1, 1))/state["sd"]
                total, n = 0.0, 0
                for j in range(0, n_eval, 128):
                    clean = torch.tensor(arr[j:j+128], device=model.dev).permute(0, 2, 1)
                    ti, eps = et[j:j+128].to(model.dev), ee[j:j+128].to(model.dev)
                    noisy = model.ab[ti].sqrt()[:, None, None]*clean + (1-model.ab[ti]).sqrt()[:, None, None]*eps
                    total += float(F.mse_loss(model.net(noisy, ti), eps, reduction="sum").cpu())
                    n += clean.numel()
                output[label+"_denoising_mse"] = total/n
        C.dump_json(output, terminal_loss_file)
    comparison_file = od / "sampler_equivalence.json"
    if not comparison_file.exists():
        original = model.sample(32, seed=1001)
        instrumented, _ = sample(model, 32, 1.5)
        delta = float(np.max(np.abs(original.astype(np.float64)-instrumented)))
        assert np.allclose(original, instrumented, atol=1e-6, rtol=1e-6), delta
        C.dump_json({"n_paths": 32, "max_absolute_difference": delta, "bitwise_equal": bool(np.array_equal(original, instrumented)), "comparison": "Unmodified gens_neural.DDPM.sample versus instrumented reverse-step sampler at baseline multiplier 1.5"}, comparison_file)
    noise_hashes = []
    for multiplier in C.PROTOCOL["clipping_multipliers"]:
        path = od / f"paths_clip_{multiplier:.1f}.npz"
        meta = od / f"sampling_clip_{multiplier:.1f}.json"
        if not path.exists() or not meta.exists():
            started = time.monotonic()
            paths, metadata = sample(model, 10*state["K"], multiplier)
            np.savez_compressed(path, P=paths)
            metadata["elapsed_seconds"] = time.monotonic()-started
            C.dump_json(metadata, meta)
            print(date, "sampled multiplier", multiplier, "seconds", metadata["elapsed_seconds"], flush=True)
        noise_hashes.append(json.loads(meta.read_text())["noise_sha256"])
    assert len(set(noise_hashes)) == 1, "Sampling innovations must be identical across clipping multipliers."
    archived = np.load(_archive_refits(full=True)/'conf' / date / "paths_DDPM_s1.npz")["P"]
    repeated = np.load(od / "paths_clip_1.5.npz")["P"]
    assert archived.shape == repeated.shape
    difference = repeated.astype(np.float64)-archived.astype(np.float64)
    C.dump_json({"shape": list(repeated.shape), "bitwise_equal_to_archived": bool(np.array_equal(repeated, archived)), "rms_difference_to_archived": float(np.sqrt(np.mean(difference**2))), "maximum_absolute_difference_to_archived": float(np.abs(difference).max()), "interpretation": "Numerical replication check for original frozen configuration and baseline bound; diagnostic only, not required to retune the model."}, od / "archived_baseline_reproduction.json")


def tail_stats(paths, scale, date, label):
    raw = paths.astype(np.float64)*scale
    rows = []
    for h in (1, 24, 168):
        basket = raw.reshape(len(paths), 168//h, h, len(scale)).sum(axis=2).mean(axis=2).reshape(-1)
        loss = -basket
        for level in ((.95,) if h == 168 else (.95, .99)):
            value_at_risk = float(np.quantile(loss, level))
            rows.append({"date": date, "source": label, "horizon_hours": h, "level": level, "n_scores": len(loss), "VaR_log_score": value_at_risk, "ES_log_score": float(loss[loss >= value_at_risk].mean())})
    return rows


def evaluate_date(date):
    od = C.HERE / date
    state = torch.load(od / "terminal_ema.pt", map_location="cpu", weights_only=False)
    x, seg, scale, hx, hs, ref = C.load_data(date)
    tail_rows, quantile_rows, network_rows = [], [], []
    historical = C.DG.observed_paths(x, seg)
    heldout = C.DG.observed_paths(hx, hs)
    input_paths = {"training_observed": historical, "heldout_observed": heldout}
    for multiplier in C.PROTOCOL["clipping_multipliers"]:
        input_paths[f"clip_{multiplier:.1f}"] = np.load(od / f"paths_clip_{multiplier:.1f}.npz")["P"]
    input_paths["archived_baseline"] = np.load(_archive_refits(full=True)/'conf' / date / "paths_DDPM_s1.npz")["P"]
    aggregate_networks = {}
    for label, paths in input_paths.items():
        tail_rows += tail_stats(paths, scale, date, label)
        flat_raw = (paths.astype(np.float64)*scale).reshape(-1, len(scale))
        for j, asset in enumerate(ref["cols"]):
            quantile_rows.append({"date": date, "source": label, "asset": asset, "q01_hourly_log_return": float(np.quantile(flat_raw[:, j], .01)), "q05_hourly_log_return": float(np.quantile(flat_raw[:, j], .05))})
        if not label.startswith("clip_"):
            continue
        networks = []
        for panel in range(10):
            result_file = od / f"network_{label}_p{panel:02d}.npz"
            if not result_file.exists():
                pp = paths[panel*state["K"]:(panel+1)*state["K"]]
                xp = pp.reshape(-1, len(scale)).astype(np.float64)
                sp = np.repeat(np.arange(len(pp)), 168)
                result = C.NL.estimate_network(xp, sp, n_max=state["n_eff"])
                assert result["n_obs"] == state["n_eff"] and np.isfinite(result["W"]).all()
                np.savez(result_file, **result)
                print(date, label, "network panel", panel, "complete", flush=True)
            networks.append(np.load(result_file)["W"])
        w = np.mean(networks, axis=0)
        aggregate_networks[label] = w
        rank = C.NL.rank_nodes(w)
        scores = C.NL.node_scores(w)[0]
        network_rows.append({"date": date, "source": label, "top3": "|".join(ref["cols"][j] for j in rank[:3]), "rank_all": "|".join(ref["cols"][j] for j in rank), "third_fourth_score_gap": float(scores[rank[2]]-scores[rank[3]]), **C.DG.net_discrepancy(w, ref["obs"]["W"])})
    baseline = aggregate_networks["clip_1.5"]
    for row in network_rows:
        delta = C.DG.net_discrepancy(aggregate_networks[row["source"]], baseline)
        row.update({"vs_clip1p5_"+k: v for k, v in delta.items()})
    pd.DataFrame(tail_rows).to_csv(od / "tail_metrics.csv", index=False)
    pd.DataFrame(quantile_rows).to_csv(od / "asset_quantiles.csv", index=False)
    pd.DataFrame(network_rows).to_csv(od / "network_metrics.csv", index=False)
    print(date, "evaluation complete", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=C.PROTOCOL["validation_dates"])
    ap.add_argument("--stage", choices=["sample", "evaluate", "all"], default="all")
    args = ap.parse_args()
    torch.set_num_threads(1)
    for date in args.dates:
        assert date in C.PROTOCOL["validation_dates"]
        if args.stage in ("sample", "all"):
            sample_date(date)
        if args.stage in ("evaluate", "all"):
            evaluate_date(date)


if __name__ == "__main__":
    main()
