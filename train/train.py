"""
TaxGPT v2 trainer (single GPU, or CPU for a local smoke test).

    python train/train.py --config train/configs/taxgpt-500m.json
    python train/train.py --config train/configs/tiny-cpu.json          # laptop test
    python train/train.py --config ... --set lr=2e-4 max_hours=30       # overrides

Features
  * weighted mixture of token buckets (fineweb / legal / gst / gst_hq), random
    offsets into memory-mapped shards -- no fixed chunks, no epochs
  * a second "anneal" mixture for the final decay phase (more GST)
  * warmup -> stable -> decay (WSD) learning rate
  * bf16 autocast + torch.compile on GPU, grad accumulation, grad clipping
  * deterministic batches from (seed, step): resume is exact
  * checkpoints to local disk + S3; auto-resume from either
  * Spot-safe: SIGTERM or an EC2 Spot interruption notice -> save and exit
  * max_hours wall-clock cap -> save and exit cleanly
"""

import argparse
import glob
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from model_v2 import ModelConfig, PRESETS, TaxGPT  # noqa: E402

DEFAULTS = dict(
    model="taxgpt-500m",
    data_root="/opt/dlami/nvme/shards",
    mixture={"fineweb": 0.85, "legal": 0.10, "gst": 0.05},
    anneal_mixture={"fineweb": 0.65, "legal": 0.10, "gst": 0.10, "gst_hq": 0.15},
    seq_len=2048, micro_batch=8, grad_accum=32,
    total_tokens=10e9,
    lr=3e-4, min_lr=3e-5, warmup_steps=700, decay_frac=0.10,
    weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
    eval_every=500, eval_batches=16, log_every=10,
    ckpt_every=500, keep_milestones_every=5000,
    out_dir="/opt/dlami/nvme/run", s3_uri="",
    compile=True, device="auto", seed=1337, max_hours=0.0, spot=False,
    sample_prompts=["Input tax credit under section 16 of the CGST Act", "The Authority for Advance Ruling held that"],
)


# ------------------------------------------------------------------ config
def load_config():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides (JSON values ok)")
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    cfg.update(json.load(open(a.config)))
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        cfg[k] = v
    return cfg


# ------------------------------------------------------------------ data
class Bucket:
    def __init__(self, files):
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
        self.lens = np.array([len(m) for m in self.maps], dtype=np.int64)
        self.tokens = int(self.lens.sum())


def open_buckets(root, split, names):
    out = {}
    for name in names:
        files = sorted(glob.glob(os.path.join(root, name, f"{split}_*.bin")))
        if files:
            out[name] = Bucket(files)
    return out


class MixtureSampler:
    """Every sequence: pick a bucket by weight, a shard by size, a uniform offset."""

    def __init__(self, buckets, weights, seq_len, seed):
        names = [n for n, w in weights.items() if w > 0]
        missing = [n for n in names if n not in buckets]
        if missing:
            print(f"WARNING: no data for buckets {missing}; renormalising the mixture without them")
        self.names = [n for n in names if n in buckets]
        if not self.names:
            raise SystemExit("No training data found -- check data_root and the bucket folder names.")
        w = np.array([weights[n] for n in self.names], dtype=np.float64)
        self.w = w / w.sum()
        self.buckets, self.T, self.seed = buckets, seq_len, seed

    def batch(self, step, micro, B):
        rng = np.random.default_rng([self.seed, step, micro])
        xs = np.empty((B, self.T + 1), dtype=np.int64)
        for i in range(B):
            b = self.buckets[self.names[rng.choice(len(self.names), p=self.w)]]
            s = rng.choice(len(b.maps), p=b.lens / b.lens.sum())
            off = rng.integers(0, b.lens[s] - self.T - 1)
            xs[i] = b.maps[s][off: off + self.T + 1]
        t = torch.from_numpy(xs)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


def val_batches(bucket, T, B, n):
    """Fixed, deterministic windows from the start of the val shards."""
    m = bucket.maps[0]
    n = min(n, max(1, (len(m) - 1) // (T * B)))
    for k in range(n):
        x = np.asarray(m[k * T * B: k * T * B + T * B + 1], dtype=np.int64)
        if len(x) < T * B + 1:
            return
        t = torch.from_numpy(x)
        yield t[:-1].view(B, T), t[1:].view(B, T)


# ------------------------------------------------------------------ schedule
def lr_at(step, total, c):
    decay_start = int(total * (1 - c["decay_frac"]))
    if step < c["warmup_steps"]:
        return c["lr"] * (step + 1) / c["warmup_steps"]
    if step < decay_start:
        return c["lr"]
    p = (step - decay_start) / max(1, total - decay_start)       # 0 -> 1
    return c["min_lr"] + (c["lr"] - c["min_lr"]) * 0.5 * (1 + math.cos(math.pi * p))


# ------------------------------------------------------------------ s3 / spot
_upload = None


def s3_put(local, uri):
    """Background upload; waits for the previous one first."""
    global _upload
    if not uri:
        return
    if _upload is not None:
        _upload.wait()
    _upload = subprocess.Popen(["aws", "s3", "cp", "--only-show-errors", str(local), uri])


def s3_get(uri, local):
    if not uri:
        return False
    r = subprocess.run(["aws", "s3", "cp", "--only-show-errors", uri, str(local)], capture_output=True)
    return r.returncode == 0


def spot_interruption_pending():
    try:
        req = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        tok = urllib.request.urlopen(req, timeout=0.3).read().decode()
        req = urllib.request.Request("http://169.254.169.254/latest/meta-data/spot/instance-action",
                                     headers={"X-aws-ec2-metadata-token": tok})
        urllib.request.urlopen(req, timeout=0.3)
        return True            # 200 => notice issued
    except Exception:
        return False           # 404 / not on EC2


STOP = {"flag": False}
signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))


# ------------------------------------------------------------------ main
def main():
    c = load_config()
    out = Path(c["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    json.dump(c, open(out / "run_config.json", "w"), indent=2)

    dev = c["device"] if c["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = dev == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if cuda else torch.autocast("cpu", enabled=False)

    mcfg = ModelConfig(**PRESETS[c["model"]]) if c["model"] in PRESETS else ModelConfig.from_dict(c["model"])
    mcfg.context_length = max(mcfg.context_length, c["seq_len"])
    model = TaxGPT(mcfg).to(dev)
    T, B, A = c["seq_len"], c["micro_batch"], c["grad_accum"]
    tok_per_step = T * B * A
    total_steps = int(c["total_tokens"] // tok_per_step)
    decay_start = int(total_steps * (1 - c["decay_frac"]))
    print(f"model {c['model']}: {model.num_params()/1e6:.1f}M params | {tok_per_step:,} tok/step | "
          f"{total_steps:,} steps | decay+anneal from step {decay_start:,} | device {dev}")

    names = set(c["mixture"]) | set(c["anneal_mixture"])
    train_b = open_buckets(c["data_root"], "train", names)
    val_b = open_buckets(c["data_root"], "val", names)
    for n, b in train_b.items():
        print(f"  bucket {n:8s} train {b.tokens/1e6:10.1f}M tok"
              f"{'' if n not in val_b else f' | val {val_b[n].tokens/1e6:.1f}M'}")
    main_mix = MixtureSampler(train_b, c["mixture"], T, c["seed"])
    anneal_mix = MixtureSampler(train_b, c["anneal_mixture"], T, c["seed"] + 1)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 and "embed_tokens" not in n else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": c["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=c["lr"], betas=(c["beta1"], c["beta2"]), fused=cuda)

    # ---- resume
    step, ckpt = 0, out / "latest.pt"
    if not ckpt.exists() and c["s3_uri"]:
        if s3_get(f"{c['s3_uri']}/latest.pt", ckpt):
            print("pulled latest.pt from S3")
    if ckpt.exists():
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optim"])
        step = st["step"]
        print(f"resumed from step {step:,}")

    train_model = torch.compile(model) if (c["compile"] and cuda) else model

    def save(tag="latest"):
        state = {"model": model.state_dict(), "optim": opt.state_dict(), "step": step,
                 "model_config": mcfg.to_dict(), "run_config": c}
        tmp = out / f"{tag}.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, out / f"{tag}.pt")
        s3_put(out / f"{tag}.pt", f"{c['s3_uri']}/{tag}.pt" if c["s3_uri"] else "")

    def save_weights(tag):
        path = out / f"{tag}.pt"
        torch.save({"model": model.state_dict(), "step": step, "model_config": mcfg.to_dict()}, path)
        s3_put(path, f"{c['s3_uri']}/{tag}.pt" if c["s3_uri"] else "")

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for n, b in val_b.items():
            losses = []
            for x, y in val_batches(b, T, B, c["eval_batches"]):
                with amp:
                    _, loss = model(x.to(dev), y.to(dev))
                losses.append(loss.item())
            if losses:
                res[n] = sum(losses) / len(losses)
        model.train()
        return res

    def samples():
        try:
            sys.path.insert(0, str(ROOT / "data"))
            from common import get_encoder
            enc = get_encoder()
        except Exception:
            return
        for p in c["sample_prompts"]:
            idx = torch.tensor([enc.encode_ordinary(p)], device=dev)
            with amp:
                o = model.generate(idx, 60, temperature=0.7, top_k=40, eos_id=50256)
            print("   >>", enc.decode([t for t in o[0].tolist() if t < 50257]).replace("\n", " ")[:400])
        model.train()

    log = open(out / "log.jsonl", "a")
    flops_tok = model.flops_per_token()
    peak = 989e12 if cuda and "H100" in torch.cuda.get_device_name() else None
    t_start = t0 = time.time()
    model.train()
    while step < total_steps:
        mixer = anneal_mix if step >= decay_start else main_mix
        lr = lr_at(step, total_steps, c)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for micro in range(A):
            x, y = mixer.batch(step, micro, B)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with amp:
                _, loss = train_model(x, y)
            (loss / A).backward()
            loss_acc += loss.item() / A
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"]).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % c["log_every"] == 0:
            dt = (time.time() - t0) / c["log_every"]
            t0 = time.time()
            tps = tok_per_step / dt
            mfu = f" | MFU {100*tps*flops_tok/peak:.0f}%" if peak else ""
            eta_h = (total_steps - step) * dt / 3600
            print(f"step {step:6d}/{total_steps} | loss {loss_acc:.4f} | lr {lr:.2e} | gnorm {gnorm:.2f} | "
                  f"{tps/1e3:.0f}k tok/s{mfu} | ETA {eta_h:.1f}h", flush=True)
            log.write(json.dumps({"step": step, "loss": loss_acc, "lr": lr, "gnorm": gnorm, "tok_s": tps}) + "\n")
            log.flush()

        if step % c["eval_every"] == 0 or step == total_steps:
            ev = evaluate()
            print("   eval " + " | ".join(f"{k} {v:.4f} (ppl {math.exp(v):.1f})" for k, v in ev.items()), flush=True)
            log.write(json.dumps({"step": step, "eval": ev}) + "\n")
            log.flush()
            samples()

        stop_now = STOP["flag"] or (c["spot"] and step % 20 == 0 and spot_interruption_pending())
        over_time = c["max_hours"] and (time.time() - t_start) / 3600 >= c["max_hours"]
        if step % c["ckpt_every"] == 0 or stop_now or over_time or step == total_steps:
            save()
        if c["keep_milestones_every"] and step % c["keep_milestones_every"] == 0:
            save_weights(f"step_{step:06d}")
        if step == decay_start:
            save_weights("pre_anneal")        # handy for comparing anneal mixes
        if stop_now or over_time:
            print("stopping early (signal / spot notice / max_hours) -- checkpoint saved, rerun to resume")
            break

    if step >= total_steps:
        save_weights("final")
        print("TRAINING COMPLETE")
    if _upload is not None:
        _upload.wait()


if __name__ == "__main__":
    main()
