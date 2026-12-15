# %% [markdown]
# # HQ-SVC scaling · 03 train (offline, GPU)
#
# One run per notebook copy; only the first cell changes. The session stops itself
# ~30 min before Kaggle's 12 h cap (latest.pt is also written every 30 min), so
# "Save Version" always keeps the output. To continue, attach this notebook's previous
# output and set `RESUME_FROM`; training resumes bit-for-bit (batches depend only on
# (seed, step); model, optimizer and RNG states are restored).
#
# **Cooldown branch** (robustness check): attach the trunk run's last output, set `RUN`,
# `COOLDOWN = "em"` or `"final"` and `TRUNK_FROM`. The branch starts from the full snapshot
# (model + optimizer) at that step and writes `runs/<RUN>/cooldown_<S>_<L>/`. To continue
# it, set `RESUME_FROM` to that cooldown folder of the previous session.

# %%
RUN = "N010"                 # N000 N010 N025 N050 N075 N100 | N010-s2 N100-s2 | F010 F025 F050 F075 | R000 R000-s2 R100 R100-s2 (fine-tune from the release)
RESUME_FROM = None           # e.g. "/kaggle/input/**/hqsvc-train-n010/runs/N010"
FEATURES = "/kaggle/input/**/features/*/shard.json"     # every attached 02_preprocess output (any name)
BENCH_STEPS = 30             # speed check before training (0 to skip)
MAX_STEPS = None             # pilot only, e.g. 2000; None = full run
COOLDOWN = None              # robustness branch (WSD, GUIDELINES 6.2): "em" | "final" | (from_step, n_steps)
COOLDOWN_FRACTION = 0.2      # "em" / "final": the LR decays linearly to 0 over this fraction of from_step
TRUNK_FROM = None            # cooldown: input path of the trunk run directory (holds snapshots/), e.g. "/kaggle/input/**/runs/N010"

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
    if isinstance(COOLDOWN, str):
        r = json.loads(Path("scaling/splits/runs.json").read_text())["runs"][RUN]
        S = {"em": r["epoch_matched_step"], "final": r["steps"]}[COOLDOWN]
        COOLDOWN = (S, round(COOLDOWN_FRACTION * S))
    print(f"cooldown branch of {RUN}: from step {COOLDOWN[0]}, {COOLDOWN[1]} updates", flush=True)
    assert TRUNK_FROM or RESUME_FROM, "a new cooldown branch needs TRUNK_FROM (the trunk's snapshots/)"
    cmd += f" --cooldown_from_step {COOLDOWN[0]} --cooldown_steps {int(COOLDOWN[1])}"
    if TRUNK_FROM:
        cmd += f" --trunk_dir {find_one(TRUNK_FROM)}"
sh(cmd)

# %%
run_dir = Path("/kaggle/working/runs") / RUN
for p in sorted(run_dir.rglob("STATUS.json")):
    print(p.relative_to(run_dir.parent), p.read_text())
sh(f"du -sh {run_dir}; find {run_dir} -name 'step_*.pt' | sort | tail -5")
