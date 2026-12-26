"""Export training snapshots as stand-alone HQ-SVC checkpoints (for inference / release).

A snapshot ``<run>/snapshots/step_XXXXXXX.pt`` wraps the weights:
``{"model": state_dict, "step", "fingerprint", "run"[, "optimizer", "rng"]}``. The
inference loader ``utils.models.models_v2_beta.load_hq_svc`` expects a bare state_dict
and loads it with ``strict=False``: given a snapshot it would load nothing and run with
random weights, without any error. This script writes the bare state_dict and proves it
loads: each exported file is loaded back through ``load_hq_svc`` itself and compared
tensor by tensor with the snapshot.

    python -m scaling.export_checkpoints --runs_root /kaggle/input [ROOT ...] --out /kaggle/working \
        [--steps ends|paper|final|epoch_matched|grid|all|rest|25000,50000] [--raw_steps none|...] [--only N010,N100] \
        [--code_commit 20df7a5 | "R*=65f7e4d,*=20df7a5"] [--assets_manifest .../assets/manifest.json]

Steps:
  ends           the end of every cooldown branch, nothing of the trunks (66-singer study)
  paper          epoch-matched step + 250k of every run (default; 22 files, ~5.3 GB: N100 and N100-s2 have one)
  final          250k
  epoch_matched  epoch-matched step (N100: 250k)
  grid           the run's fixed grid: every 25k (25k ... 250k); fine-tuning runs every
                 ``snapshot_every`` (5k ... 50k)
  all            every snapshot of the run (fixed grid + 1/4, 1/2, 3/4 of epoch-matched)
  rest           every snapshot except the paper ones (all - paper: the trajectory over steps)
  a,b,c          these steps

Output ``<out>/<run>/`` keeps the run directory's own layout:
  run_info.json, STATUS.json, logs/...   every file of the run except *.pt, same paths
  snapshots/step_XXXXXXX.pt              raw snapshots, only the steps in --raw_steps (default none)
  <run>_step0250000.pth                  bare state_dict (fp32, 289 tensors) -> model_path
  <run>_step0250000.json                 provenance: run spec, step, epochs, role, config, sha256
``<out>/SHA256SUMS`` and ``<out>/index.json`` list every exported checkpoint and raw snapshot.

Cooldown branches (``runs/<RUN>/cooldown_<S>_<L>/``, see ``scaling.train``) are exported as run
``<RUN>-cd<S>`` (e.g. ``N010-cd71038_step0085246.pth``). They hold two snapshots, at S + L/2 and
S + L: ``paper``, ``final`` and ``epoch_matched`` mean the end one, ``all`` and ``grid`` both,
``rest`` the middle one. ``--only`` takes the full name (``N010-cd71038``).
A raw snapshot at a full_snapshot_step also holds the optimizer (~3x the size).
"""
import argparse
import fnmatch
import glob
import json
import shutil
import sys
from pathlib import Path

import torch

from scaling.common import read_json, setup_repo_imports, sha256_file, stub_unused_modules, write_json_atomic
from scaling.model import RELEASE_N_KEYS

SNAP_BYTES = 240_100_000          # size of one exported file (59.98 M fp32 parameters), for the size check


def commit_for(name, spec):
    """--code_commit: one commit for every run, or "PATTERN=commit,..." (first match on the run name)."""
    if not spec or "=" not in spec:
        return spec
    for item in spec.split(","):
        pat, _, commit = item.strip().partition("=")
        if fnmatch.fnmatchcase(name, pat):
            return commit
    raise SystemExit(f"--code_commit: no pattern matches run {name}")


def branch_steps(info):
    """The two snapshots of a cooldown branch: (middle, end)."""
    cd = info["cooldown"]
    return cd["from_step"] + cd["steps"] // 2, cd["from_step"] + cd["steps"]


def run_label(info):
    cd = info.get("cooldown")
    return info["run"]["name"] + (f"-cd{cd['from_step']}" if cd else "")


def info_roles(info, step):
    if info.get("cooldown"):
        mid, end = branch_steps(info)
        return ["cooldown_end"] if step == end else ["cooldown_mid"] if step == mid else []
    return snapshot_roles(info["run"], step)


def info_steps(info, spec):
    if not info.get("cooldown"):
        return wanted_steps(info["run"], spec)
    mid, end = branch_steps(info)
    pick = {"ends": [end], "paper": [end], "final": [end], "epoch_matched": [end], "all": [mid, end], "grid": [mid, end],
            "rest": [mid]}
    if spec in pick:
        return pick[spec]
    steps = sorted({int(x) for x in spec.split(",") if x.strip()})
    bad = [x for x in steps if x not in (mid, end)]
    if bad:
        raise SystemExit(f"{run_label(info)}: no snapshot at {bad}; the branch has {mid}, {end}")
    return steps


def snapshot_roles(run, step):
    em = run["epoch_matched_step"]
    roles, every = [], run.get("snapshot_every", 25_000)
    if step % every == 0:
        roles.append(f"grid_{every // 1000}k")
    for frac in (0.25, 0.5, 0.75):
        if step == round(em * frac) and step != em:
            roles.append(f"epoch_matched_x{frac}")
    if step == em:
        roles.append("epoch_matched")
    if step == run["steps"]:
        roles.append("final")
    return roles


def wanted_steps(run, spec):
    have = run["snapshot_steps"]
    if spec == "ends":
        return []
    if spec == "paper":
        return sorted({run["epoch_matched_step"], run["steps"]})
    if spec == "final":
        return [run["steps"]]
    if spec == "epoch_matched":
        return [run["epoch_matched_step"]]
    if spec == "grid":
        return [s for s in have if s % run.get("snapshot_every", 25_000) == 0]
    if spec == "all":
        return list(have)
    if spec == "rest":
        return [s for s in have if s not in {run["epoch_matched_step"], run["steps"]}]
    steps = sorted({int(s) for s in spec.split(",") if s.strip()})
    bad = [s for s in steps if s not in have]
    if bad:
        raise SystemExit(f"{run['name']}: no snapshot is scheduled at {bad}; scheduled: {have}")
    return steps


def copy_run_files(src, dst):
    """Every file of the run directory except *.pt (latest.pt, snapshots), at the same paths."""
    n = 0
    for f in sorted(src.rglob("*")):
        if f.is_file() and f.suffix not in (".pt", ".tmp"):
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
            n += 1
    return n


def progress(d):
    f = d / "STATUS.json"
    s = read_json(f) if f.exists() else {}
    return s.get("state") == "done", s.get("step", 0)


def find_runs(roots, only, version=None):
    """{label: directory}. Of the sessions of one run (a stopped one and its continuation) the finished one counts."""
    runs = {}
    found = sorted({str(Path(p).resolve()) for root in roots for pat in ("*", "*/cooldown_*")
                    for p in glob.glob(str(Path(root) / "**" / "runs" / pat / "run_info.json"), recursive=True)})
    for p in found:
        d = Path(p).parent
        info = read_json(p)
        name, base, cd = run_label(info), info["run"]["name"], info.get("cooldown")
        if only and name not in only:
            continue
        if version is not None and info["splits_version"] != version:
            raise SystemExit(f"{d}: trained on splits version {info['splits_version']}, expected {version} "
                             "(a run of another study: detach it)")
        if name in runs:
            if (d / "STATUS.json").exists() and (runs[name] / "STATUS.json").exists() and \
                    (d / "STATUS.json").read_bytes() == (runs[name] / "STATUS.json").read_bytes():
                continue                         # carried over unchanged into the output of a later session
            a, b = progress(runs[name]), progress(d)
            if a[0] and b[0] or read_json(runs[name] / "run_info.json")["fingerprint"] != info["fingerprint"]:
                raise SystemExit(f"run {name} found twice: {runs[name]} and {d} (attach each run once)")
            print(f"[note] {name}: {runs[name]} (step {a[1]}) and {d} (step {b[1]}): the later one is used", flush=True)
            if b < a:
                continue
        if cd:
            assert d.parent.name == base and d.name == f"cooldown_{cd['from_step']:07d}_{cd['steps']}", \
                f"{d} holds the cooldown run_info of {name}"
        else:
            assert d.name == base, f"{d} holds run_info of {name}"
        runs[name] = d
    return runs


class Verifier:
    """Loads exported files with the inference code (load_hq_svc) on CPU."""

    def __init__(self, model_cfg):
        stub_unused_modules()
        setup_repo_imports()
        from logger.utils import DotDict
        from utils.models.models_v2_beta import load_hq_svc
        self.load = load_hq_svc
        self.hop = model_cfg["hop_size"]
        self.args = DotDict({k: v for k, v in model_cfg.items() if k != "hop_size"})

    def check(self, path, sd):
        model = self.load(mode="infer", model_path=str(path), device="cpu", hop_size=self.hop, args=self.args)
        got = model.state_dict()
        assert set(got) == set(sd), (f"key mismatch: missing {sorted(set(got) - set(sd))[:5]}, "
                                     f"unexpected {sorted(set(sd) - set(got))[:5]}")
        diff = [k for k in sd if not torch.equal(got[k], sd[k])]
        assert not diff, f"{len(diff)} tensors differ after load_hq_svc, e.g. {diff[:3]}"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", required=True, nargs="+",
                    help="one or more folders, searched recursively for runs/<RUN>/run_info.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="paper")
    ap.add_argument("--raw_steps", default="none",
                    help="also copy these raw snapshots to <out>/<run>/snapshots/ (same choices as --steps)")
    ap.add_argument("--only", default=None, help="comma-separated run names (default: every run found)")
    ap.add_argument("--code_commit", default=None,
                    help='commit of the training code, recorded as given: one commit, or "PATTERN=commit,..." per run name')
    ap.add_argument("--splits_version", type=int, default=None, help="refuse runs trained on another version of the splits")
    ap.add_argument("--assets_manifest", default=None, help="assets/manifest.json of the training sessions")
    ap.add_argument("--no_verify", action="store_true", help="skip the load_hq_svc check (needs the repo env)")
    ap.add_argument("--allow_missing", action="store_true", help="exit 0 even if requested snapshots are absent")
    ap.add_argument("--max_gb", type=float, default=19.0, help="refuse to write more than this (Kaggle: 20 GB)")
    args = ap.parse_args()

    only = set(args.only.split(",")) if args.only else None
    runs = find_runs(args.runs_root, only, args.splits_version)
    if not runs:
        raise SystemExit(f"no runs/<RUN>/run_info.json under {args.runs_root}")
    if only and only - set(runs):
        print(f"[warn] runs not found: {sorted(only - set(runs))}", flush=True)
    assets = read_json(args.assets_manifest) if args.assets_manifest else None

    plan, raw, missing = [], [], []
    for name, d in sorted(runs.items()):
        info = read_json(d / "run_info.json")
        for step in info_steps(info, args.steps):
            src = d / "snapshots" / f"step_{step:07d}.pt"
            (plan if src.exists() else missing).append((name, d, info, step, src))
        for step in ([] if args.raw_steps == "none" else info_steps(info, args.raw_steps)):
            src = d / "snapshots" / f"step_{step:07d}.pt"
            (raw if src.exists() else missing).append((name, d, info, step, src))
    raw_gb = sum(r[4].stat().st_size for r in raw) / 1e9
    total_gb = len(plan) * SNAP_BYTES / 1e9 + raw_gb
    print(f"{len(runs)} runs: {len(plan)} checkpoints to export, {len(raw)} raw snapshots to copy "
          f"({raw_gb:.1f} GB), ~{total_gb:.1f} GB in all; {len(missing)} missing", flush=True)
    for name, _, _, step, src in missing:
        print(f"[missing] {name} step {step}: {src}", flush=True)
    if total_gb > args.max_gb:
        raise SystemExit(f"{total_gb:.1f} GB > --max_gb {args.max_gb}: export fewer steps or runs per session")

    out = Path(args.out)
    for name, d in sorted(runs.items()):
        print(f"[copy] {name}: {copy_run_files(d, out / name)} files from {d}", flush=True)
    verifier = None
    index = []
    for name, d, info, step, src in raw:
        dst = out / name / "snapshots" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        index.append(dict(path=f"{name}/snapshots/{src.name}", kind="raw_snapshot", run=name, step=step,
                          roles=info_roles(info, step), sha256=sha256_file(dst)))
        print(f"[raw] {name} step {step} -> {dst}", flush=True)
    for name, d, info, step, src in plan:
        run = info["run"]
        ck = torch.load(src, map_location="cpu", weights_only=False)     # our own snapshot file
        assert ck["run"] == run["name"] and ck["step"] == step, (src, ck["run"], ck["step"])
        assert ck["fingerprint"] == info["fingerprint"], f"{src}: fingerprint differs from run_info.json"
        sd = ck["model"]
        assert len(sd) == RELEASE_N_KEYS, f"{src}: {len(sd)} tensors, expected {RELEASE_N_KEYS}"
        # floating tensors must be fp32 and finite (integer buffers such as ddsp_model.block_size are fine)
        bad = [k for k, v in sd.items() if v.is_floating_point() and (v.dtype != torch.float32 or not torch.isfinite(v).all())]
        assert not bad, f"{src}: non-fp32 or non-finite tensors {bad[:3]}"

        run_out = out / name
        run_out.mkdir(parents=True, exist_ok=True)
        dst = run_out / f"{name}_step{step:07d}.pth"
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save(sd, tmp)
        tmp.replace(dst)
        if not args.no_verify:
            if verifier is None:
                verifier = Verifier(info["config"]["model"])
            verifier.check(dst, sd)

        sessions = []
        log = d / "logs" / "sessions.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                s = json.loads(line)
                sessions.append({k: s.get(k) for k in ("event", "unix", "step", "state", "reason", "hours", "git")}
                                | ({"torch": s["env"].get("torch"), "gpu": s["env"].get("gpu")} if "env" in s else {}))
        meta = dict(
            file=dst.name, sha256=sha256_file(dst), bytes=dst.stat().st_size,
            run=name, step=step, roles=info_roles(info, step),
            epochs=round(step / run["steps_per_epoch"], 2), E_star=run.get("E_star", info["E_star"]),
            init=dict(run["init"], sha256=info.get("init_sha256"), optim=run.get("optim")) if run.get("init") else None,
            cooldown=dict(info["cooldown"], trunk_run=run["name"], lr="linear to 0 over the branch") if info.get("cooldown") else None,
            data={k: run[k] for k in ("kind", "point", "seed", "n_singers", "n_singers_ms", "singers", "n_clips",
                                      "n_clips_ms", "hours", "hours_ms", "clips_file", "clips_sha256",
                                      "steps_per_epoch", "epoch_matched_step")},
            splits_version=info["splits_version"], splits_sha256=info["splits_sha256"],
            fingerprint=info["fingerprint"], config=info["config"],
            training_code_commit=(commit_for(name, args.code_commit) if args.code_commit else
                                  next((s["git"]["commit"] for s in reversed(sessions) if s.get("git")), None)),
            assets=None if assets is None else {"code": assets.get("code"), "hf": {k: assets["hf"][k] for k in ("repo", "revision")}},
            training_sessions=sessions,
            verified_with_load_hq_svc=not args.no_verify,
            inference=("bare state_dict for utils.models.models_v2_beta.load_hq_svc(mode='infer', model_path=...) "
                       "with configs/hq_svc_infer.yaml; needs FACodec, RMVPE and NSF-HiFiGAN of the HQ-SVC release"),
        )
        write_json_atomic(dst.with_suffix(".json"), meta)
        index.append(dict(path=f"{name}/{dst.name}", kind="checkpoint", run=name, step=step,
                          roles=meta["roles"], sha256=meta["sha256"]))
        print(f"[ok] {name} step {step} {meta['roles']} -> {dst} "
              f"({'verified' if not args.no_verify else 'NOT verified'})", flush=True)


    if index:
        old = read_json(out / "index.json")["files"] if (out / "index.json").exists() else []
        merged = {e["path"]: e for e in old + index}
        files = [merged[k] for k in sorted(merged)]
        write_json_atomic(out / "index.json", dict(splits_version=args.splits_version, steps=args.steps, raw_steps=args.raw_steps, files=files))
        with open(out / "SHA256SUMS", "w", encoding="utf-8", newline="\n") as f:   # LF: sha256sum -c
            f.writelines(f"{e['sha256']}  {e['path']}\n" for e in files)
    print(f"exported {len(plan)} checkpoints and {len(raw)} raw snapshots to {out}; missing {len(missing)}", flush=True)
    if missing and not args.allow_missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
