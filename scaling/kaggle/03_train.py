# %% [markdown]
# # HQ-SVC · 03 train (offline, GPU)
#
# Only the first cell changes. Attach `00_assets`, the splits
# (`01_splits66`) and the feature shards: `ms1`..`ms4` for HT1, plus `gt` and `pb` for the scaling
# runs. The features sit in GPU memory: about 33 GB for HT1, 45 GB for N100.
#
# A run is a trunk at constant LR (200k updates) and cooldown branches (LR down to 0) that start from
# it. `HT1` does both in one session. The scaling runs do them in two:
#
# 1. `COOLDOWN = None` trains the trunks. They hold the start points of both cooldown schedules, so
#    they do not wait for the LR test of HT1.
# 2. `COOLDOWN = "200k+50k"` or `"150k+100k"`, the schedule HT1 picked, trains the branches. Attach
#    the outputs with the finished trunks as well; nothing is copied from them.
#
# `RUN` may list several runs, trained one after the other (three trunks fit one session).
# A finished stage is skipped, so to continue a stopped session attach its output, set `RESUME_FROM`
# and run again: every stage resumes bit-for-bit. The session stops itself ~30 min before Kaggle's
# 12 h cap (latest.pt is also written every 30 min).

# %%
RUN = "HT1"                  # HT1 | HT1-ft | N000 N010 N025 N050 N075 N100 | N010-s2 N100-s2 | F010 F025 F050 F075
                             # several: "N010,N100,F010"
COOLDOWN = None              # scaling runs: None = trunk | "200k+50k" | "150k+100k" = branches of attached trunks
                             # (HT1 always runs its trunk and both schedules, HT1-ft has no branch)
RESUME_FROM = None           # e.g. "/kaggle/input/**/runs/HT1"; several runs: "/kaggle/input/**/runs/{RUN}"
FEATURES = "/kaggle/input/**/features/*/shard.json"     # every attached 02_preprocess output (any name)
BENCH_STEPS = 30             # speed check before training (0 to skip)
MAX_STEPS = None             # pilot only, e.g. 2000 (trunk only); None = full run

# %%
# <<nb_common>>

# %%
assert Path("scaling/splits/clips.tsv").exists(), "attach the splits (output of 01_splits66)"
from scaling.common import deadline_from_session, read_tsv
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
meta = json.loads(Path("scaling/splits/runs.json").read_text())
assert meta["version"] == 2, "these are the splits of the 46-singer study"
todo = [r.strip() for r in RUN.split(",")]
assert set(todo) <= set(meta["runs"]), f"unknown run in {todo}; there are {sorted(meta['runs'])}"
stages = []                                              # (run, None = trunk | (from_step, steps), trunk directory)
RUNS = Path("/kaggle/working/runs")
for r in todo:
    spec = meta["runs"][r]
    if "cooldowns" not in spec:
        assert COOLDOWN is None, f"COOLDOWN is for the scaling runs, not {r}"
        branches = [(200_000, 50_000), (150_000, 100_000)] if r == "HT1" else []
        stages += [(r, None, None)] + [(r, b, RUNS / r) for b in branches]
    elif COOLDOWN is None:
        stages.append((r, None, None))
    else:
        need_from = [(b["from_step"], b["steps"]) for b in spec["cooldowns"][COOLDOWN]]
        trunks = [Path(p).parent for p in sorted(glob.glob(f"/kaggle/input/**/runs/{r}/run_info.json", recursive=True))
                  if json.loads((Path(p).parent / "STATUS.json").read_text())["state"] == "done"]
        assert len(trunks) == 1, f"{r}: attach the output with its finished trunk (once); found {trunks}"
        for s, _ in need_from:
            assert (trunks[0] / "snapshots" / f"step_{s:07d}.pt").exists(), f"{trunks[0]}: no snapshot at {s}"
        stages += [(r, b, trunks[0]) for b in need_from]
print("stages:", *[(r, f"cooldown {b[0]} + {b[1]}" if b else "trunk") for r, b, _ in stages], sep="\n  ")
# saved output: 0.24 GB per snapshot, 0.72 GB with the optimizer (two of these stay per branch end + latest.pt)
gb = 0.72
for r, b, _ in stages:
    full, n = len(meta["runs"][r]["full_snapshot_steps"]), len(meta["runs"][r]["snapshot_steps"])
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
for r in todo if RESUME_FROM else []:
    if not (RUNS / r).exists():
        pattern = RESUME_FROM.replace("{RUN}", r)
        found = [Path(p) for p in sorted(glob.glob(pattern, recursive=True))]
        if COOLDOWN:                     # the attached trunks also match; they are read in place
            found = [p for p in found if not (p / "run_info.json").exists()]
        if len(todo) > 1 and not found:
            print(f"[note] {r}: no earlier session at {pattern}, it starts from the beginning")
            continue
        assert len(found) == 1 and found[0].name == r, f"{pattern}: expected one directory of {r}, got {found}"
        shutil.copytree(found[0], RUNS / r)


def stage(run, branch=None, trunk=None):
    """Run or resume the trunk or one cooldown branch; True when it is finished."""
    d = RUNS / run / (f"cooldown_{branch[0]:07d}_{branch[1]}" if branch else "")
    status = lambda: json.loads((d / "STATUS.json").read_text())["state"] if (d / "STATUS.json").exists() else None
    if status() == "done":
        print("already done:", d)
        return True
    cmd = (f"python -m scaling.train --run {run} --features {' '.join(feature_dirs)} "
           f"--pretrain_dir {PRETRAIN} --out {RUNS} --deadline_unix {DEADLINE}")
    if branch:
        cmd += f" --cooldown_from_step {branch[0]} --cooldown_steps {branch[1]} --trunk_dir {trunk}"
    elif MAX_STEPS:
        cmd += f" --max_steps {MAX_STEPS}"
    sh(cmd)
    if status() != "done":
        return False
    (d / "latest.pt").unlink()           # same content as the last snapshot, which keeps the optimizer too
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
