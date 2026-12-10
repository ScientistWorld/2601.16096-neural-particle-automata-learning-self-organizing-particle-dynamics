#!/usr/bin/env python3
"""Train the PointMNIST NPA with the paper's recipe (Sec. 3.2.3, 4.3, Table 3).

Defaults follow Table 3 for point-cloud classification: 512 particles,
SPH radius 0.1, 16 channels, MLP width 256, rollout length T ~ U[12, 24],
batch 64, 50k iterations, learning rate 1e-3, weight decay 0.1, pool 1024,
stochastic update probability 0.5, and the per-particle L2 loss against the
one-hot target (Sec. 4.3) plus the NCA overflow regulariser. Training uses
the NCA state pool: each batch is drawn from a pool of 1024 (digit, state)
entries; a fraction of the drawn entries is replaced by fresh training digits
with zero state, and the evolved states are written back, so states persist
across iterations.

Details the paper leaves open and the values used here: AdamW, gradient-norm
clipping at 1.0, overflow weight 1e-3, pool replacement probability 0.25 per
drawn entry, and a step learning-rate decay (x0.3 at 50% and 80% of the
iterations). The final iterate is kept (no checkpoint selection).

Writes <out-dir>/model.pt ({"model": state_dict, "config": ...}) and nothing
else there (every file in a run directory counts against the evaluator's
storage budget). The training log <work-dir>/train_log.jsonl and the resumable
state live in <work-dir>.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from npa import NPAClassifier, count_parameters, load_model, overflow_loss, sph_geometry


def parse_ints(text: str) -> list[int]:
    return [int(t) for t in text.split(",") if t.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/downloads/pointmnist/pointmnist_train_512.npz")
    p.add_argument("--train-range", default="0,55000", help="MNIST training images used for training")
    p.add_argument("--monitor-range", default="55000,56000", help="logged only, never used for selection")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--pool-size", type=int, default=1024)
    p.add_argument("--replace-prob", type=float, default=0.25)
    p.add_argument("--steps-min", type=int, default=12)
    p.add_argument("--steps-max", type=int, default=24)
    p.add_argument("--update-prob", type=float, default=0.5)
    p.add_argument("--n-points", default="512", help="comma list; each batch uses one, as the FPS prefix")
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--eps", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--lr-milestones", default="0.5,0.8", help="fractions of --iterations")
    p.add_argument("--lr-gamma", type=float, default=0.3)
    p.add_argument("--overflow-weight", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--init", default=None, help="start from these model weights (fine-tuning)")
    p.add_argument("--snapshots", default="", help="comma list of iterations whose weights are kept in work-dir")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--monitor-every", type=int, default=5000)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    out_dir, work_dir = Path(args.out_dir), Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "model.pt").exists() and (work_dir / "done").exists():
        print(f"{out_dir}/model.pt already trained; skipping", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    with np.load(args.data) as data:
        all_points = data["points"]
        all_labels = data["labels"]
    lo, hi = parse_ints(args.train_range)
    points = torch.from_numpy(np.ascontiguousarray(all_points[lo:hi])).to(device)
    labels = torch.from_numpy(all_labels[lo:hi].astype(np.int64)).to(device)
    mlo, mhi = parse_ints(args.monitor_range)
    mon_points = torch.from_numpy(np.ascontiguousarray(all_points[mlo:mhi])).to(device)
    mon_labels = torch.from_numpy(all_labels[mlo:mhi].astype(np.int64)).to(device)
    n_train, n_max = points.shape[0], points.shape[1]
    n_choices = parse_ints(args.n_points)
    assert all(0 < n <= n_max for n in n_choices)

    if args.init:
        model = load_model(args.init, device)
        model.train()
    else:
        model = NPAClassifier(channels=args.channels, hidden=args.hidden, eps=args.eps).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    milestones = [int(float(f) * args.iterations) for f in args.lr_milestones.split(",") if f.strip()]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=args.lr_gamma)

    pool_ids = torch.randint(0, n_train, (args.pool_size,), generator=gen)
    pool_state = torch.zeros(args.pool_size, n_max, model.channels, device=device)
    start_it = 0
    state_path = work_dir / "train_state.pt"
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        pool_ids = st["pool_ids"].cpu()
        pool_state = st["pool_state"].to(device)
        gen.set_state(st["gen"].cpu())
        torch.set_rng_state(st["cpu_rng"].cpu())
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"].cpu(), device)
        start_it = int(st["iteration"])
        print(f"resumed from {state_path} at iteration {start_it}", flush=True)

    snapshots = set(parse_ints(args.snapshots))
    log_path = work_dir / "train_log.jsonl"

    def save_state(it: int) -> None:
        tmp = state_path.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "pool_ids": pool_ids,
                "pool_state": pool_state,
                "gen": gen.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                "iteration": it,
            },
            tmp,
        )
        os.replace(tmp, state_path)

    def save_model(path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "config": model.config()}, tmp)
        os.replace(tmp, path)

    @torch.no_grad()
    def monitor() -> float:
        model.eval()
        g = torch.Generator().manual_seed(1234)
        correct = 0
        for s in range(0, mon_points.shape[0], 250):
            sc = model.class_scores(mon_points[s : s + 250], steps=args.steps_max, update_prob=args.update_prob, generator=g)
            correct += int((sc.argmax(dim=1) == mon_labels[s : s + 250]).sum())
        model.train()
        return correct / mon_points.shape[0]

    def log(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with log_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    if start_it == 0:
        log_path.unlink(missing_ok=True)
        log({"event": "start", "parameter_count": count_parameters(model), "n_train": n_train, **vars(args)})

    model.train()
    t0 = time.time()
    loss_acc, n_acc, skipped = 0.0, 0, 0
    for it in range(start_it, args.iterations):
        batch = torch.randperm(args.pool_size, generator=gen)[: args.batch_size]
        replace = torch.rand(args.batch_size, generator=gen) < args.replace_prob
        if bool(replace.any()):
            fresh = batch[replace]
            pool_ids[fresh] = torch.randint(0, n_train, (fresh.shape[0],), generator=gen)
            pool_state[fresh.to(device)] = 0.0
        n = n_choices[int(torch.randint(0, len(n_choices), (1,), generator=gen))]
        steps = int(torch.randint(args.steps_min, args.steps_max + 1, (1,), generator=gen))
        ids = pool_ids[batch].to(device)
        bdev = batch.to(device)
        x = points[ids, :n]
        y = labels[ids]
        s0 = pool_state[bdev, :n]

        geom = sph_geometry(x, model.eps)
        s_final = model.rollout(geom, s0, steps, args.update_prob)
        logits = model.readout(s_final)
        target = F.one_hot(y, num_classes=logits.shape[-1]).to(logits.dtype)[:, None, :].expand_as(logits)
        loss = F.mse_loss(logits, target) + args.overflow_weight * overflow_loss(s_final)

        if not torch.isfinite(loss):
            skipped += 1
            pool_state[bdev] = 0.0
            opt.zero_grad(set_to_none=True)
        else:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            pool_state[bdev, :n] = s_final.detach()
            loss_acc += float(loss.detach())
            n_acc += 1
        sched.step()

        done_it = it + 1
        if done_it % args.log_every == 0:
            log({
                "iteration": done_it,
                "loss": loss_acc / max(n_acc, 1),
                "lr": sched.get_last_lr()[0],
                "skipped": skipped,
                "sec_per_it": (time.time() - t0) / (done_it - start_it),
            })
            loss_acc, n_acc = 0.0, 0
        if done_it in snapshots:
            save_model(work_dir / f"model_it{done_it}.pt")
        if done_it % args.monitor_every == 0 or done_it == args.iterations:
            log({"iteration": done_it, "monitor_accuracy": monitor()})
        if done_it % args.save_every == 0 and done_it < args.iterations:
            save_state(done_it)

    save_model(out_dir / "model.pt")
    (work_dir / "done").write_text("ok\n")
    log({"event": "done", "iterations": args.iterations, "skipped": skipped, "minutes": (time.time() - t0) / 60})


if __name__ == "__main__":
    main()
