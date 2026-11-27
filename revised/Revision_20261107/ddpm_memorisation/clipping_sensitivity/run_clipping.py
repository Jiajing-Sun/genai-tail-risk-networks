"""Post-review validation DDPM replication with resumable frozen training.

No original paths, results, model source, or manuscript files are modified.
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
import os
for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "code"))
import gens_neural as GN
import netlib as NL
import diagnostics as DG

CONFIG = dict(iters=6000, batch=128, lr=0.0002, T=200, ch=96, transform="none")
PROTOCOL = {
    "version": "2026-11-07.1", "status": "post-review validation sensitivity; no test-period retuning",
    "validation_dates": ["2021-07-01", "2021-10-01"], "training_seed": 1,
    "sampling_seed": 1001, "configuration": CONFIG, "clipping_multipliers": [1.0, 1.5, 2.0],
    "clipping_rule": "At EVERY reverse-diffusion step, bound predicted x0 to multiplier times largest absolute training value divided by the training global SD. The archived baseline multiplier is 1.5.",
    "common_noise": "Identical CPU generator seed and identical chunk boundaries for each multiplier, fixing initial and all reverse-step innovations. We do not clip already-generated final paths.",
    "panels": "10 panels per validation date, with original K paths and n_eff network rows per panel.",
    "checkpoint": "Training state every 500 steps; fixed 6000-step terminal EMA model. No early stopping or configuration selection.",
    "convergence": "At steps 0,1000,...,6000 evaluate fixed-noise denoising MSE on 32 replicates of non-overlapping following-quarter windows after a 168h embargo and an equal number of deterministically selected training windows. This retrospective diagnostic does not choose the model.",
    "metrics": "Per-asset lower 1% and 5% hourly quantiles; 95% and 99% ES of one-hour and daily cross-asset equal-weight log-return scores and 95% weekly ES; the study's primary aggregated-network rank, Frobenius error and top-three overlap; fraction of x0 predictions clipped by reverse step and fraction of paths ever clipped.",
    "limitations": "New training is a frozen-configuration replication, not guaranteed bitwise recovery of original MPS weights. Only two original validation dates and seed 1 are used. Universe selection through December 2021 remains retrospective to those dates. No test-period model or clipping choice is selected from this exercise."
}


def dump_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def atomic_torch(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def load_data(date):
    r = pd.read_pickle(ROOT / "data/processed/ret_1h_conf.pkl")
    d = pd.Timestamp(date, tz="UTC")
    tr = r.loc[(r.index >= d - pd.DateOffset(months=24)) & (r.index < d)]
    ho = r.loc[(r.index >= d + pd.Timedelta(hours=168)) & (r.index < d + pd.DateOffset(months=3))]
    ok = tr.notna().all(axis=1).to_numpy()
    scale = tr.loc[ok].std().to_numpy()
    x = tr.to_numpy() / scale
    x[~ok] = np.nan
    seg = NL.segments_from_index(ok)
    hx = ho.to_numpy() / scale
    hs = NL.segments_from_index(ho.notna().all(axis=1).to_numpy())
    ref = pickle.loads((_archive_refits()/'conf' / date / "reference.pkl").read_bytes())
    assert np.allclose(scale, ref["scale"], rtol=1e-13, atol=1e-15)
    assert list(r.columns) == ref["cols"]
    return x, seg, scale, hx, hs, ref


def train(date):
    od = HERE / date
    od.mkdir(exist_ok=True)
    final = od / "terminal_ema.pt"
    if final.exists():
        print(date, "terminal model already exists", flush=True)
        return
    torch.set_num_threads(1)
    torch.manual_seed(1)
    np.random.seed(1)
    dev = GN.device()
    assert dev.type == "mps", "Expected the original MPS training backend."
    x, seg, scale, hx, hs, ref = load_data(date)
    Wn = GN.training_windows(x, seg).astype(np.float32)
    sd = float(Wn.std())
    max_abs = float(np.abs(Wn).max())
    data = torch.tensor(Wn / sd, device=dev).permute(0, 2, 1).contiguous()
    N = Wn.shape[2]
    betas = torch.tensor(GN.cosine_betas(CONFIG["T"]), dtype=torch.float32, device=dev)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    net = GN.Denoiser(N, ch=CONFIG["ch"]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=CONFIG["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CONFIG["iters"])
    ema = [p.detach().clone() for p in net.parameters()]
    gen = torch.Generator(device="cpu").manual_seed(1)
    held = DG.observed_paths(hx, hs).astype(np.float32)
    # Same fixed noise and diffusion times for equally sized train/held-out queries.
    selected = np.linspace(0, len(Wn) - 1, len(held)).round().astype(int)
    eval_train = np.tile(Wn[selected], (32, 1, 1)) / sd
    eval_held = np.tile(held, (32, 1, 1)) / sd
    eg = torch.Generator(device="cpu").manual_seed(20261107)
    et = torch.randint(0, CONFIG["T"], (len(eval_held),), generator=eg)
    ee = torch.randn((len(eval_held), N, 168), generator=eg)
    step, elapsed_prior, history, evaluation = 0, 0.0, [], []
    cp = od / "training_checkpoint.pt"
    if cp.exists():
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        assert ck["configuration"] == CONFIG and ck["date"] == date
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        ema = [e.to(dev) for e in ck["ema"]]
        gen.set_state(ck["generator_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        step, elapsed_prior = ck["next_step"], ck["elapsed_seconds"]
        history, evaluation = ck["history"], ck["evaluation"]
    started = time.monotonic()

    @torch.no_grad()
    def evaluate(current_step):
        out = {"step": current_step, "n_heldout_windows": len(held), "noise_replicates": 32}
        net.eval()
        for name, arr in (("train", eval_train), ("heldout", eval_held)):
            total = 0.0
            count = 0
            for j in range(0, len(arr), 128):
                clean = torch.tensor(arr[j:j+128], device=dev).permute(0, 2, 1)
                ti = et[j:j+128].to(dev)
                noise = ee[j:j+128].to(dev)
                noisy = ab[ti].sqrt()[:, None, None] * clean + (1-ab[ti]).sqrt()[:, None, None] * noise
                total += float(F.mse_loss(net(noisy, ti), noise, reduction="sum").cpu())
                count += clean.numel()
            out[name + "_denoising_mse"] = total / count
        evaluation.append(out)
        pd.DataFrame(evaluation).to_csv(od / "denoising_loss.csv", index=False)
        net.train()
        print(date, "evaluation", out, flush=True)

    if step == 0:
        evaluate(0)
    for it in range(step, CONFIG["iters"]):
        idx = torch.randint(0, data.shape[0], (CONFIG["batch"],), generator=gen).to(dev)
        x0 = data[idx]
        t = torch.randint(0, CONFIG["T"], (CONFIG["batch"],), generator=gen).to(dev)
        eps = torch.randn(x0.shape, generator=gen).to(dev)
        noisy = ab[t].sqrt()[:, None, None] * x0 + (1-ab[t]).sqrt()[:, None, None] * eps
        loss = F.mse_loss(net(noisy, t), eps)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for e, p in zip(ema, net.parameters()):
                e.mul_(.999).add_(p.detach(), alpha=.001)
        if it % 100 == 0 or it == CONFIG["iters"]-1:
            history.append({"iteration": it, "batch_loss": float(loss), "elapsed_seconds": elapsed_prior + time.monotonic()-started})
            print(date, "training", history[-1], flush=True)
        if (it+1) % 1000 == 0:
            evaluate(it+1)
        if (it+1) % 500 == 0 or it == CONFIG["iters"]-1:
            atomic_torch({"date": date, "configuration": CONFIG, "next_step": it+1, "model": net.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "ema": [e.cpu() for e in ema], "generator_state": gen.get_state(), "torch_rng_state": torch.get_rng_state(), "history": history, "evaluation": evaluation, "elapsed_seconds": elapsed_prior+time.monotonic()-started}, cp)
            pd.DataFrame(history).to_csv(od / "training_loss.csv", index=False)
    with torch.no_grad():
        for p, e in zip(net.parameters(), ema):
            p.copy_(e)
    atomic_torch({"date": date, "configuration": CONFIG, "model": {k:v.cpu() for k,v in net.state_dict().items()}, "sd": sd, "max_abs_training": max_abs, "N": N, "train_windows": len(Wn), "scale": scale, "K": ref["K"], "n_eff": ref["n_eff"], "elapsed_seconds": elapsed_prior+time.monotonic()-started, "seed": 1, "torch_version": torch.__version__}, final)
    print(date, "training complete", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=PROTOCOL["validation_dates"])
    ap.add_argument("--stage", choices=["train"], default="train")
    args = ap.parse_args()
    if (HERE / "protocol.json").exists():
        assert json.loads((HERE / "protocol.json").read_text()) == PROTOCOL
    else:
        dump_json(PROTOCOL, HERE / "protocol.json")
    dump_json({"python": sys.version, "numpy": np.__version__, "torch": torch.__version__, "mps": torch.backends.mps.is_available(), "source_sha256": {str(_archive_relative(p)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/"code/gens_neural.py", ROOT/"code/netlib.py", ROOT/"data/processed/ret_1h_conf.pkl", ROOT/"configs/run_configs.json"]}}, HERE / "environment.json")
    for date in args.dates:
        assert date in PROTOCOL["validation_dates"]
        train(date)


if __name__ == "__main__":
    main()
