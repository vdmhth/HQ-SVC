# %% [markdown]
# # HQ-SVC · 03 train (offline, GPU)
#
# Only the first cell changes. Attach `00_assets`, the splits
# (`01_splits66`) and the feature shards: `ms1`..`ms4` for HT1, plus `gt` and `pb` for the scaling
# runs. The features sit in GPU memory: about 33 GB for HT1, 45 GB for N100.
#
# A run is a trunk at constant LR (200k updates) and cooldown branches (LR down to 0) that start from
# it. `HT1` trains both schedules. A scaling run trains the one HT1 picked, `COOLDOWN = "200k+50k"`:
# its trunk, then one branch per reading (`final` and `epoch_matched`; N100 has one for both).
# `COOLDOWN = None` trains the trunk only. A finished trunk that is attached is not trained again: the
# branches read it in place.
#
# `RUN` may list several runs, trained one after the other. One run with its branches is 250k to 290k
# updates, about 7 to 7.5 h at the 10.5 it/s that HT1 ran at, so two runs already take two sessions.
# The `stages:` lines of the log say what this session will train. A finished stage is skipped, so to
# continue a stopped session attach its output (the newest one only), set
# `RESUME_FROM = "/kaggle/input/**/runs/{RUN}"` and run again: every stage resumes bit-for-bit, and
# finished runs are carried into the new output. A run that has not started may be dropped from `RUN`
# and trained in another notebook. The session stops itself ~30 min before Kaggle's 12 h cap
# (latest.pt is also written every 30 min).

# %%
RUN = "N010,N075,N100"       # HT1 | HT1-ft | N000 N010 N025 N050 N075 N100 | F010 F025 F050 F075
COOLDOWN = "200k+50k"        # scaling runs: trunk + the branches of this schedule | None = trunk only
                             # HT1, HT1-ft: None (HT1 always runs its trunk and both schedules)
RESUME_FROM = None           # e.g. "/kaggle/input/**/runs/HT1"; several runs: "/kaggle/input/**/runs/{RUN}"
FEATURES = "/kaggle/input/**/features/*/shard.json"     # every attached 02_preprocess output (any name)
BENCH_STEPS = 30             # speed check before training (0 to skip)
MAX_STEPS = None             # pilot only, e.g. 2000 (trunk only); None = full run

# %%
# <<nb_common>>

# %%
assert Path("scaling/splits/clips.tsv").exists(), "attach the splits (output of 01_splits66)"
import torch
from scaling.common import deadline_from_session, read_tsv
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
meta = json.loads(Path("scaling/splits/runs.json").read_text())
assert meta["version"] == 2, "these are the splits of the 46-singer study"
todo = [r.strip() for r in RUN.split(",")]
assert set(todo) <= set(meta["runs"]), f"unknown run in {todo}; there are {sorted(meta['runs'])}"
RUNS = Path("/kaggle/working/runs")


def is_done(d):
    return (d / "STATUS.json").exists() and json.loads((d / "STATUS.json").read_text())["state"] == "done"


def earlier_session(r):
    """Directory of run r that RESUME_FROM names (copied below), or None."""
    if not RESUME_FROM:
        return None
    pattern = RESUME_FROM.replace("{RUN}", r)
    hits = [Path(p) for p in sorted(glob.glob(pattern, recursive=True))]
    if COOLDOWN:                         # a finished trunk without branches is read in place, not copied
        hits = [p for p in hits if not is_done(p) or any(p.glob("cooldown_*"))]
    if not hits and len(todo) > 1:
        print(f"[note] {r}: no earlier session to continue at {pattern}")
        return None
    assert len(hits) == 1 and hits[0].name == r, f"{pattern}: expected one directory of {r}, got {hits}"
    return hits[0]


stages = []                                              # (run, None = trunk | (from_step, steps), trunk directory)
resume = {r: earlier_session(r) for r in todo}
for r in todo:
    spec = meta["runs"][r]
    if "cooldowns" not in spec:
        assert COOLDOWN is None, f"COOLDOWN is for the scaling runs, not {r}"
        branches = [(200_000, 50_000), (150_000, 100_000)] if r == "HT1" else []
        stages += [(r, None, None)] + [(r, b, RUNS / r) for b in branches]
    elif COOLDOWN is None:
        stages.append((r, None, None))
    else:
        attached = [Path(p).parent for p in sorted(glob.glob(f"/kaggle/input/**/runs/{r}/run_info.json", recursive=True))]
        if any((d / "run_info.json").exists() for d in (RUNS / r, resume[r]) if d):
            trunk = RUNS / r                             # trained here, or copied from the session being continued
        elif attached:
            assert len(attached) == 1 and is_done(attached[0]), \
                f"{r}: attach one finished trunk, or set RESUME_FROM to continue an unfinished one; found {attached}"
            trunk = attached[0]
        else:
            trunk = RUNS / r
        branches = [(b["from_step"], b["steps"]) for b in spec["cooldowns"][COOLDOWN]]
        if trunk == RUNS / r:
            stages.append((r, None, None))
        else:
            print(f"{r}: trunk read from {trunk}")
            for s, _ in branches:
                assert (trunk / "snapshots" / f"step_{s:07d}.pt").exists(), f"{trunk}: no snapshot at {s}"
        stages += [(r, b, trunk) for b in branches]


def start_points(r):
    """Trunk snapshots that keep the optimizer in the output: all, or those this session's schedule starts from."""
    spec = meta["runs"][r]
    if COOLDOWN is None or "cooldowns" not in spec:
        return set(spec["full_snapshot_steps"])
    return {b["from_step"] for b in spec["cooldowns"][COOLDOWN]}


print("stages:", *[(r, f"cooldown {b[0]} + {b[1]}" if b else "trunk") for r, b, _ in stages], sep="\n  ")
# saved output: 0.24 GB per snapshot, 0.72 GB with the optimizer (two of these stay per branch end + latest.pt)
gb = 0.72
for r, b, _ in stages:
    full, n = len(start_points(r)), len(meta["runs"][r]["snapshot_steps"])
    gb += 0.96 if b else 0.72 * full + 0.24 * (n - full)
print(f"output: about {gb:.1f} GB")
assert gb < 19.5 or MAX_STEPS, "over Kaggle's 20 GB per output: list fewer runs"

feature_dirs = sorted(str(Path(p).parent) for p in glob.glob(FEATURES, recursive=True))
names = [Path(d).name for d in feature_dirs]
print("feature shards:", names)
assert len(names) == len(set(names)), f"same shard attached twice: {feature_dirs}"
shards = {r["clip_id"]: r["shard"] for r in read_tsv("scaling/splits/clips.tsv")}
specs = [meta["runs"][r] for r in todo]
lists = [v[k] for v in specs for k in ("clips_file", "dev_clips_file") if k in v]
need = {shards[i] for f in lists for i in Path("scaling/splits", f).read_text().splitlines()}
need |= set() if all("dev_clips_file" in v for v in specs) else {"pb"}
assert need <= set(names), f"attach the feature shards {sorted(need - set(names))}"
clips_sha = __import__("hashlib").sha256(Path("scaling/splits/clips.tsv").read_bytes()).hexdigest()
for d in feature_dirs:
    m = json.loads((Path(d) / "shard.json").read_text())
    assert m["complete"], f"shard {m['shard']} incomplete"
    if m["shard"].startswith("ms"):      # the 46-singer study also has shards called ms1..ms4
        n = sum(s == m["shard"] for s in shards.values())
        assert m["n_requested"] == n, f"{d}: {m['n_requested']} clips, expected {n} (features of the old study?)"
        if m["clips_tsv_sha256"] != clips_sha:
            print("[note]", m["shard"], "was extracted with another clips.tsv (same clip count)")
if BENCH_STEPS:
    sh(f"python -m scaling.check_setup --pretrain_dir {PRETRAIN} --bench_steps {BENCH_STEPS}")

# %%
for r, src in resume.items():
    if src and not (RUNS / r).exists():
        print("copying", src)
        shutil.copytree(src, RUNS / r)


def stage(run, branch=None, trunk=None):
    """Run or resume the trunk or one cooldown branch; True when it is finished."""
    d = RUNS / run / (f"cooldown_{branch[0]:07d}_{branch[1]}" if branch else "")
    if is_done(d):
        print("already done:", d)
        return True
    cmd = (f"python -m scaling.train --run {run} --features {' '.join(feature_dirs)} "
           f"--pretrain_dir {PRETRAIN} --out {RUNS} --deadline_unix {DEADLINE}")
    if branch:
        cmd += f" --cooldown_from_step {branch[0]} --cooldown_steps {branch[1]} --trunk_dir {trunk}"
    elif MAX_STEPS:
        cmd += f" --max_steps {MAX_STEPS}"
    sh(cmd)
    if not is_done(d):
        return False
    (d / "latest.pt").unlink()           # same content as the last snapshot, which keeps the optimizer too
    if not branch:                       # the schedule not used: keep its start points as plain snapshots
        for s in set(meta["runs"][run]["full_snapshot_steps"]) - start_points(run):
            f = d / "snapshots" / f"step_{s:07d}.pt"
            ck = torch.load(f, map_location="cpu", weights_only=False)
            torch.save({k: v for k, v in ck.items() if k not in ("optimizer", "rng")}, f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
    return True


for r, b, t in stages:
    if not stage(r, b, t):
        print("stopped before the end: attach this output and set RESUME_FROM to continue")
        break

# %%
for p in sorted(RUNS.rglob("STATUS.json")):
    print(p.relative_to(RUNS), p.read_text())
for p in sorted(RUNS.rglob("val.jsonl")):
    print(p.relative_to(RUNS), "last:", p.read_text().splitlines()[-1])
sh(f"du -sh {RUNS}/*; find {RUNS} -name 'step_*.pt' | sort")
