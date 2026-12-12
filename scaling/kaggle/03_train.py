# %% [markdown]
# # HQ-SVC scaling · 03 train (offline, GPU)
#
# One run per notebook copy; only the first cell changes. The session stops itself
# ~30 min before Kaggle's 12 h cap (latest.pt is also written every 30 min), so
# "Save Version" always keeps the output. To continue, attach this notebook's previous
# output and set `RESUME_FROM`; training resumes bit-for-bit (batches depend only on
# (seed, step); model, optimizer and RNG states are restored).

# %%
RUN = "N010"                 # N000 N010 N025 N050 N075 N100 | N010-s2 N100-s2 | F010 F025 F050 F075
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-train-n010/runs/N010"
FEATURES = "/kaggle/input/**/features/*/shard.json"     # every attached 02_preprocess output (any name)
BENCH_STEPS = 30             # speed check before training (0 to skip)
MAX_STEPS = None             # pilot only, e.g. 2000; None = full run
COOLDOWN = None              # robustness branch: (from_step, n_steps), from_step in full_snapshot_steps
TRUNK_FROM = None            # cooldown: input path of the trunk run directory (holds snapshots/)

# %%
# <<nb_common>>

# %%
assert Path("scaling/splits/clips.tsv").exists(), "attach the splits dataset (local scaling/splits/)"
from scaling.common import deadline_from_session
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
feature_dirs = sorted(str(Path(p).parent) for p in glob.glob(FEATURES, recursive=True))
names = [Path(d).name for d in feature_dirs]
print("feature shards:", names)
assert len(names) == len(set(names)), f"same shard attached twice: {feature_dirs}"
for d in feature_dirs:
    m = json.loads((Path(d) / "shard.json").read_text())
    assert m["complete"], f"shard {m['shard']} incomplete"
if BENCH_STEPS:
    sh(f"python -m scaling.check_setup --pretrain_dir {PRETRAIN} --bench_steps {BENCH_STEPS}")

cmd = (f"python -m scaling.train --run {RUN} --features {' '.join(feature_dirs)} "
       f"--pretrain_dir {PRETRAIN} --out /kaggle/working/runs --deadline_unix {DEADLINE}")
if RESUME_FROM:
    cmd += f" --resume_from {find_one(RESUME_FROM)}"
if MAX_STEPS:
    cmd += f" --max_steps {MAX_STEPS}"
if COOLDOWN:
    cmd += f" --cooldown_from_step {COOLDOWN[0]} --cooldown_steps {int(COOLDOWN[1])}"
    if TRUNK_FROM:
        cmd += f" --trunk_dir {find_one(TRUNK_FROM)}"
sh(cmd)

# %%
run_dir = Path("/kaggle/working/runs") / RUN
for p in sorted(run_dir.rglob("STATUS.json")):
    print(p.relative_to(run_dir.parent), p.read_text())
sh(f"du -sh {run_dir}; ls {run_dir}/snapshots | tail -5")
