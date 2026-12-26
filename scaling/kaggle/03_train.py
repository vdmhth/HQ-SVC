# %% [markdown]
# # HQ-SVC · 03 train (offline, GPU)
#
# One run per notebook copy; only the first cell changes. Attach `00_assets`, the splits
# (`01_splits66`) and the feature shards: `ms1`..`ms4` for HT1, plus `gt` and `pb` for the scaling
# runs. The features sit in GPU memory: about 33 GB for HT1, 45 GB for N100.
#
# The run is a trunk at constant LR followed by its cooldown branches, one after the other in the
# same session. A finished stage is skipped, so to continue a stopped session attach its output,
# set `RESUME_FROM` and run again: every stage resumes bit-for-bit. The session stops itself
# ~30 min before Kaggle's 12 h cap (latest.pt is also written every 30 min).

# %%
RUN = "HT1"                  # HT1 | HT1-ft | N000 N010 N025 N050 N075 N100 | N010-s2 N100-s2 | F010 F025 F050 F075
BRANCHES = "auto"            # cooldown branches [(from_step, n_steps), ...]; "auto": HT1 = the LR test
                             # (200k + 50k, 150k + 100k), HT1-ft = none, scaling runs = em and final
COOLDOWN_FRACTION = 0.25     # scaling runs: branch length / from_step (200k -> 50k; use 2/3 for 150k -> 100k)
RESUME_FROM = None           # e.g. "/kaggle/input/**/runs/HT1"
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
run = meta["runs"][RUN]
if BRANCHES == "auto":
    if RUN == "HT1":
        BRANCHES = [(200_000, 50_000), (150_000, 100_000)]
    elif run["kind"] == "finetune":
        BRANCHES = []
    else:
        BRANCHES = [(s, round(COOLDOWN_FRACTION * s)) for s in sorted({run["steps"], run["epoch_matched_step"]}, reverse=True)]

feature_dirs = sorted(str(Path(p).parent) for p in glob.glob(FEATURES, recursive=True))
names = [Path(d).name for d in feature_dirs]
print("feature shards:", names)
assert len(names) == len(set(names)), f"same shard attached twice: {feature_dirs}"
shards = {r["clip_id"]: r["shard"] for r in read_tsv("scaling/splits/clips.tsv")}
lists = [run["clips_file"]] + [run[k] for k in ("dev_clips_file",) if k in run]
need = {shards[i] for f in lists for i in Path("scaling/splits", f).read_text().splitlines()}
need |= set() if "dev_clips_file" in run else {"pb"}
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
RUNS = Path("/kaggle/working/runs")
if RESUME_FROM and not (RUNS / RUN).exists():
    shutil.copytree(find_one(RESUME_FROM), RUNS / RUN)


def stage(branch=None):
    """Run or resume the trunk or one cooldown branch; True when it is finished."""
    d = RUNS / RUN / (f"cooldown_{branch[0]:07d}_{branch[1]}" if branch else "")
    status = lambda: json.loads((d / "STATUS.json").read_text())["state"] if (d / "STATUS.json").exists() else None
    if status() == "done":
        print("already done:", d)
        return True
    cmd = (f"python -m scaling.train --run {RUN} --features {' '.join(feature_dirs)} "
           f"--pretrain_dir {PRETRAIN} --out {RUNS} --deadline_unix {DEADLINE}")
    if branch:
        cmd += f" --cooldown_from_step {branch[0]} --cooldown_steps {branch[1]}"
    elif MAX_STEPS:
        cmd += f" --max_steps {MAX_STEPS}"
    sh(cmd)
    return status() == "done"


for b in [None, *BRANCHES]:
    if not stage(b):
        print("stopped before the end: attach this output and set RESUME_FROM to continue")
        break

# %%
run_dir = RUNS / RUN
for p in sorted(run_dir.rglob("STATUS.json")):
    print(p.relative_to(run_dir.parent), p.read_text())
for p in sorted(run_dir.rglob("val.jsonl")):
    print(p.relative_to(run_dir.parent), "last:", p.read_text().splitlines()[-1])
sh(f"du -sh {run_dir}; find {run_dir} -name 'step_*.pt' | sort")
