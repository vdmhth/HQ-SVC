"""Train one run of the HQ-SVC data-scaling study (resumable, guarded by a deadline).

    python -m scaling.train --run N010 --features /kaggle/input/feat-gt /kaggle/input/feat-ms1 ... \
        --pretrain_dir /kaggle/input/.../pretrain --out /kaggle/working/runs \
        [--resume_from /kaggle/input/<previous session>/runs/N010] [--deadline_unix T]

Recipe (scaling/config/train.yaml): the released HQ-SVC architecture trained from scratch,
AdamW with constant LR 1.5e-4, batch 64 (weighted P x K), 250k updates, losses
L_ddsp + L_diff + L_spk(InfoNCE) + L_f0 with unit weights.

Run directory ``<out>/<run>/``
  run_info.json         run spec, config, hashes (written once, verified on resume)
  latest.pt             model + optimizer + step + RNG (overwritten every 30 min and at exit)
  snapshots/step_*.pt   fixed grid from runs.json; steps in full_snapshot_steps keep the
                        optimizer too (starting points of the optional LR cooldown branch)
  logs/train.jsonl      mean losses every log_every steps
  logs/val.jsonl        fixed-noise losses on the dev windows: PopBuTFy, or the run's own
                        ``dev_clips_file`` (monitoring only)
  logs/sessions.jsonl   one line per session (start/end step, reason, environment)
  STATUS.json           running | paused | done | failed

Fine-tuning runs (``kind: finetune`` in runs.json, added by ``scaling.add_finetune_runs``):
  a fresh run starts from the released checkpoint (``run["init"]``, loaded with strict key
  matching, its sha256 in run_info.json and the fingerprint) with fresh AdamW moments, the
  run's own ``optim`` (lr, linear warm-up) and its own snapshot grid. Resume, deadline and
  snapshots work exactly as for the from-scratch runs.

Cooldown branch (robustness check, GUIDELINES 6.2):
  --cooldown_from_step S --cooldown_steps L  starts from snapshots/step_S.pt and decays the
  LR linearly to ~0 over L updates, writing to <out>/<run>/cooldown_S_L/ (snapshot read
  from --trunk_dir, default <out>/<run>). The branch keeps snapshots at L/2 and at its end
  (snapshots/step_{S+L/2}.pt, step_{S+L}.pt; the end one with the optimizer), which
  export_checkpoints exports as run ``<run>-cd<S>``.
"""
import argparse
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from scaling.common import (CONFIG_DIR, SPLITS_DIR, append_jsonl, env_info, git_info, link_pretrain,
                            read_json, read_tsv, sha256_bytes, sha256_file, stable_hash, write_json_atomic)
from scaling.data import FeatureBank, WeightedPKStream, fixed_windows, load_run
from scaling.model import build_model, build_vocoder, load_release_strict, n_params

MAX_MISSING_FRACTION = 0.001       # feature extraction failures tolerated (recorded)
STOP = {"flag": False}


def on_signal(signum, _frame):
    STOP["flag"] = True
    print(f"[signal {signum}] will save and stop after this step", flush=True)


def set_numerics(cfg):
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["matmul_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["cudnn_tf32"])
    torch.backends.cudnn.deterministic = bool(cfg["cudnn_deterministic"])
    torch.backends.cudnn.benchmark = bool(cfg["cudnn_benchmark"])


def rng_state():
    st = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st):
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def save_atomic(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def forward_losses(model, vocoder, x, k_step, with_spk=True):
    """The six losses of HQ_SVC.forward(infer=False), in its order."""
    return model(x["vq"], x["f0"], x["vol"], x["spk"], spk_id=x["spk_id"] if with_spk else None,
                 gt_spec=x["mel"].transpose(1, 2), infer=False, k_step=k_step, vocoder=vocoder)


LOSS_NAMES = ["ddsp", "diff", "spk", "mi", "style", "f0"]


def make_optimizer(model, ocfg):
    return torch.optim.AdamW(model.parameters(), lr=ocfg["lr"], betas=tuple(ocfg["betas"]),
                             eps=ocfg["eps"], weight_decay=ocfg["weight_decay"])


def train_step(model, opt, vocoder, x, k_step, lr):
    """One update, as in the author's loop: zero_grad -> sum of the losses -> backward -> step.

    Returns (losses, total). The update is skipped when the total is not finite (the
    caller stops the run). scaling/tools/check_author_loop.py runs this exact function
    against the author's training loop.
    """
    for g in opt.param_groups:
        g["lr"] = lr
    opt.zero_grad(set_to_none=True)
    losses = forward_losses(model, vocoder, x, k_step)
    total = sum(losses)
    if torch.isfinite(total):
        total.backward()
        opt.step()
    return losses, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--features", nargs="+", required=True, help="directories holding part_*.npz")
    ap.add_argument("--pretrain_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume_from", default=None, help="run directory of a previous session")
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    ap.add_argument("--config", default=str(CONFIG_DIR / "train.yaml"))
    ap.add_argument("--deadline_unix", type=float, default=None)
    ap.add_argument("--max_steps", type=int, default=None, help="pilot only: stop early (not a recipe change)")
    ap.add_argument("--cooldown_from_step", type=int, default=None)
    ap.add_argument("--cooldown_steps", type=int, default=None)
    ap.add_argument("--trunk_dir", default=None,
                    help="cooldown: run directory holding snapshots/ (default <out>/<run>)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bank_device", default=None,
                    help="where the feature bank lives (default: --device); cpu needs ~31 GB host RAM for N100")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    t_start = time.time()

    # ------------------------------------------------------------------ spec
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    meta, run, ids = load_run(args.splits_dir, args.run)
    assert sha256_bytes(("\n".join(ids) + "\n").encode()) == run["clips_sha256"], "clip list changed"
    cooldown = args.cooldown_from_step is not None
    if cooldown:
        assert args.cooldown_from_step in run["full_snapshot_steps"], "cooldown must start at a full snapshot"
        assert args.cooldown_steps and args.cooldown_steps > 0
        end_step = args.cooldown_from_step + args.cooldown_steps
    else:
        end_step = run["steps"]
    spec = dict(run=run, config=cfg, splits_version=meta["version"], E_star=meta["E_star"],
                splits_sha256={n: sha256_file(Path(args.splits_dir) / n) for n in ("clips.tsv", "singers.tsv")},
                cooldown=dict(from_step=args.cooldown_from_step, steps=args.cooldown_steps) if cooldown else None)
    init_path = None
    if run.get("init"):                      # fine-tuning run: the start weights are part of the spec
        init_path = Path(args.pretrain_dir) / run["init"]["checkpoint"]
        assert init_path.is_file(), f"init checkpoint missing: {init_path}"
        spec["init_sha256"] = sha256_file(init_path)
        print(f"init: {init_path.name} sha256 {spec['init_sha256'][:16]}", flush=True)
    fingerprint = stable_hash(spec)

    run_dir = Path(args.out) / args.run
    if cooldown:
        run_dir = run_dir / f"cooldown_{args.cooldown_from_step:07d}_{args.cooldown_steps}"
    if args.resume_from and not (run_dir / "latest.pt").exists():
        src = Path(args.resume_from)
        assert (src / "latest.pt").exists(), f"no latest.pt in {src}"
        print(f"copying previous session {src} -> {run_dir}", flush=True)
        shutil.copytree(src, run_dir, dirs_exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    info_path = run_dir / "run_info.json"
    if info_path.exists():
        old = read_json(info_path)
        assert old["fingerprint"] == fingerprint, "run_info.json belongs to another spec/config"
    else:
        write_json_atomic(info_path, dict(fingerprint=fingerprint, created_unix=t_start, **spec))

    # ------------------------------------------------------------------ setup
    device = torch.device(args.device)
    set_numerics(cfg["numerics"])
    link_pretrain(args.pretrain_dir)
    seed = run["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    singers = {r["singer"]: int(r["spk_id"]) for r in read_tsv(Path(args.splits_dir) / "singers.tsv")}
    clips = read_tsv(Path(args.splits_dir) / "clips.tsv")
    spk_of = {c["clip_id"]: singers[c["singer"]] for c in clips}
    t0 = time.time()
    bank_device = args.bank_device or args.device   # placement only; values are identical
    bank = FeatureBank(args.features, ids, spk_of, device=bank_device)
    miss = len(bank.missing) / len(ids)
    print(f"bank: {bank.n}/{len(ids)} clips, {bank.mel.shape[0]} frames, {bank.nbytes() / 2**30:.1f} GiB on {bank_device}, "
          f"{time.time() - t0:.0f} s; missing {len(bank.missing)}", flush=True)
    assert miss <= MAX_MISSING_FRACTION, f"{len(bank.missing)} clips have no features: {bank.missing[:5]}"
    bcfg = cfg["batch"]
    stream = WeightedPKStream(bank, seed, bcfg["P"], bcfg["K"], bcfg["crop_frames"])

    if run.get("dev_clips_file"):                   # a run may name its own dev clips (HT1: valid singers)
        dev_ids = [l for l in (Path(args.splits_dir) / run["dev_clips_file"]).read_text(encoding="utf-8").splitlines() if l]
        assert sha256_bytes(("\n".join(dev_ids) + "\n").encode()) == run["dev_clips_sha256"], "dev list changed"
        assert not set(dev_ids) & set(ids), "dev clips in the training list"
    else:
        dev_ids = [c["clip_id"] for c in clips if c["group"] == "pb" and c["usable"] == "1"]
    dev = FeatureBank(args.features, dev_ids, spk_of, device=bank_device) if dev_ids else None
    dev_batch = None
    if dev is not None and dev.n:
        w_idx, w_start = fixed_windows(dev, bcfg["crop_frames"])
        dev_batch = dev.gather(w_idx, w_start, bcfg["crop_frames"], device)
    print(f"dev windows: {0 if dev_batch is None else dev_batch['mel'].shape[0]}", flush=True)

    model = build_model(cfg["model"], device)
    vocoder = build_vocoder(device)
    ocfg = {**cfg["optim"], **run.get("optim", {})}      # a fine-tuning run sets its own lr / warm-up
    warmup = int(ocfg.pop("warmup_steps", 0))
    opt = make_optimizer(model, ocfg)
    print(f"model: {n_params(model) / 1e6:.2f} M parameters", flush=True)

    # ------------------------------------------------------------------ resume
    step = 0
    latest = run_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        assert ck["fingerprint"] == fingerprint, "latest.pt belongs to another spec/config"
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"])
        step = ck["step"]
        print(f"resumed at step {step}", flush=True)
    elif cooldown:
        trunk = Path(args.trunk_dir) if args.trunk_dir else Path(args.out) / args.run
        src = trunk / "snapshots" / f"step_{args.cooldown_from_step:07d}.pt"
        ck = torch.load(src, map_location="cpu", weights_only=False)
        assert "optimizer" in ck, f"{src} is not a full snapshot"
        trunk_fp = stable_hash({**spec, "cooldown": None})          # the trunk run's own spec
        assert ck["run"] == args.run and ck["fingerprint"] == trunk_fp, \
            f"{src} is not a snapshot of {args.run} with this spec (fingerprint {ck['fingerprint']} != {trunk_fp})"
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"])
        step = ck["step"]
        print(f"cooldown branch from step {step}", flush=True)
    elif init_path is not None:
        load_release_strict(model, init_path)
        print(f"fine-tuning from {init_path.name} (weights only, fresh optimizer)", flush=True)
    model.train()

    def lr_at(update):                       # update = 1-based index of the optimizer step
        if cooldown:
            k = update - args.cooldown_from_step - 1       # 0 .. L-1
            return ocfg["lr"] * (1.0 - k / args.cooldown_steps)
        if update <= warmup:
            return ocfg["lr"] * update / warmup
        return ocfg["lr"]

    def payload(full):
        d = dict(model=model.state_dict(), step=step, fingerprint=fingerprint, run=args.run)
        if full:
            d.update(optimizer=opt.state_dict(), rng=rng_state())
        return d

    if cooldown:
        snap_full = {end_step}
        snap_steps = {args.cooldown_from_step + args.cooldown_steps // 2, end_step}
    else:
        snap_full = set(run["full_snapshot_steps"])
        snap_steps = set(run["snapshot_steps"])
    stop_at = end_step if args.max_steps is None else min(end_step, args.max_steps)
    lcfg = cfg["logging"]
    session = dict(event="start", unix=t_start, step=step, stop_at=stop_at, git=git_info(), env=env_info(),
                   argv=sys.argv, bank_clips=bank.n, bank_missing=bank.missing)
    append_jsonl(run_dir / "logs" / "sessions.jsonl", session)
    write_json_atomic(run_dir / "STATUS.json", dict(state="running", step=step, unix=time.time()))

    def validate(at):
        model.eval()
        devs = [torch.cuda.current_device()] if device.type == "cuda" else []
        with torch.no_grad(), torch.random.fork_rng(devices=devs):
            torch.manual_seed(0)
            v = forward_losses(model, vocoder, dev_batch, cfg["k_step_max"], with_spk=False)
        model.train()
        rec = dict(step=at, **{k: float(l) for k, l in zip(LOSS_NAMES, v) if k in ("ddsp", "diff", "f0")})
        append_jsonl(run_dir / "logs" / "val.jsonl", rec)
        return rec

    if init_path is not None and step == 0 and dev_batch is not None:
        # the start point itself: if the release did not load, these losses are those of random weights
        print(f"[val] step 0 (release weights): {validate(0)}", flush=True)

    acc = torch.zeros(len(LOSS_NAMES), device=device)
    acc_n, t_log, last_latest, save_cost = 0, time.time(), time.time(), 60.0
    reason = "done"
    while step < stop_at:
        margin = 2 * save_cost + 60
        if STOP["flag"] or (args.deadline_unix and time.time() > args.deadline_unix - margin):
            reason = "signal" if STOP["flag"] else "deadline"
            break
        clip_idx, starts = stream.batch(step)
        x = bank.gather(clip_idx, starts, bcfg["crop_frames"], device)
        losses, loss = train_step(model, opt, vocoder, x, cfg["k_step_max"], lr_at(step + 1))
        if not torch.isfinite(loss):
            vals = [float(l) for l in losses]
            append_jsonl(run_dir / "logs" / "train.jsonl", dict(step=step + 1, nonfinite=vals))
            write_json_atomic(run_dir / "STATUS.json", dict(state="failed", reason="nonfinite loss",
                                                            step=step, losses=vals, unix=time.time()))
            raise SystemExit(f"non-finite loss at update {step + 1}: {vals}")
        step += 1
        acc += torch.stack([l.detach() for l in losses])
        acc_n += 1

        if step % lcfg["log_every"] == 0 or step == stop_at:
            vals = (acc / acc_n).tolist()
            dt = time.time() - t_log
            rec = dict(step=step, lr=opt.param_groups[0]["lr"], steps_per_s=round(acc_n / dt, 3),
                       total=sum(vals), **dict(zip(LOSS_NAMES, vals)))
            append_jsonl(run_dir / "logs" / "train.jsonl", rec)
            print(f"step {step} | " + " ".join(f"{k} {v:.4f}" for k, v in zip(LOSS_NAMES, vals) if k not in
                                               ("mi", "style")) + f" | {rec['steps_per_s']:.2f} it/s", flush=True)
            acc.zero_()
            acc_n, t_log = 0, time.time()

        if step in snap_steps:
            save_atomic(payload(step in snap_full), run_dir / "snapshots" / f"step_{step:07d}.pt")
            print(f"[snapshot] step {step}{' (full)' if step in snap_full else ''}", flush=True)

        if dev_batch is not None and (step % lcfg["val_every"] == 0 or (init_path is not None and step in snap_steps)):
            validate(step)

        if time.time() - last_latest > lcfg["latest_every_min"] * 60:
            ts = time.time()
            save_atomic(payload(True), latest)
            save_cost, last_latest = time.time() - ts, time.time()

    save_atomic(payload(True), latest)
    if step >= end_step:
        state = "done"
    elif step >= stop_at:
        state, reason = "paused", "max_steps"
    else:
        state = "paused"
    write_json_atomic(run_dir / "STATUS.json", dict(state=state, reason=reason, step=step, unix=time.time()))
    append_jsonl(run_dir / "logs" / "sessions.jsonl",
                 dict(event="end", unix=time.time(), step=step, state=state, reason=reason,
                      hours=round((time.time() - t_start) / 3600, 3)))
    print(f"{state} ({reason}) at step {step}/{end_step}", flush=True)


if __name__ == "__main__":
    main()
