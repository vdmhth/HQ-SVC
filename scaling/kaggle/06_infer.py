# %% [markdown]
# # HQ-SVC scaling · 06 infer (offline, GPU)
#
# Converts every evaluation pair with the end of every cooldown branch found in the attached training
# outputs, on both test sets in one session: NUS-48E (`ref20`), then PopBuTFy (`ref20` main, `ref1` =
# the FreeSVC reference clip). Noise is seeded per pair, so checkpoints differ only by their weights.
# See `scaling/infer.py`.
#
# **In batches, on several accounts:** attach the `03_train` output of the runs that are ready; the
# others are converted later or elsewhere the same way. `04_export` is not needed: this notebook
# exports and checks the checkpoints itself (its output still works when attached instead of the
# training outputs). Convert each run in ONE place: 07 stops when it finds two different conversions
# of one pair. The release checkpoint is a batch of its own, done once: `CKPTS = "release"`, no
# training output needed.
#
# **To continue** a session that stopped (12 h, or the ~20 GB of /kaggle/working at `MAX_GB`): save
# the version, attach its output and run again. What is there is skipped, not copied. 07 takes all
# the outputs together.
#
# **Inputs:** `00_assets`; the `03_train` outputs; `05_eval_pairs` + the output holding
# `inference_pack/` + PopBuTFy (PopBuTFy set); `05_eval_pairs_nus` (NUS-48E set). The 05 outputs of
# the 46-singer study are used as they are: they do not depend on the training singers.
#
# **Output:** `/kaggle/working/<popbutfy|nus48e>/infer/`: `wavs/<checkpoint>/<ref_mode>/<split>/*.flac`,
# `rows/<checkpoint>.jsonl`, `targets.npz`, `infer_meta.json`, `STATUS.json`.

# %%
CKPTS = "trained"            # trained: every branch end attached | release: the authors' checkpoint, once | tags "N010-cd200000_step0250000,..."
COOLDOWN = "200k+50k"        # the schedule 03_train ran (picked on HT1)
CORPORA = "auto"             # auto: every set whose 05 output is attached | "popbutfy" | "nus48e" | "nus48e,popbutfy"
REF_MODES = {"popbutfy": "ref20,ref1", "nus48e": "ref20"}
SPLITS = {"popbutfy": "report,monitor", "nus48e": "report"}
SKIP_FROM = "auto"           # auto: earlier outputs of this notebook, if attached | None
FORMAT = "flac"              # flac | wav (same 16-bit samples, about twice the size)
MAX_GB = 18.0                # both sets together
EXPORT = "/kaggle/input/**/index.json"                  # 04_export output (optional)
EVALS = {"nus48e": "/kaggle/input/**/eval_pairs_nus48e/meta.json",       # 05_eval_pairs_nus output
         "popbutfy": "/kaggle/input/**/eval_pairs/meta.json"}            # 05_eval_pairs output
PACK = "/kaggle/input/**/inference_pack/pairs.csv"
PB = "/kaggle/input/**/popbutfy/data"

# %%
# <<nb_common>>

# %%
import torch
from scaling.common import deadline_from_session
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
assert torch.cuda.is_available(), "no GPU: turn the accelerator on"

# ---- test sets (checked before the export, so that a missing input stops the session at once)
found = {c: sorted(glob.glob(g, recursive=True)) for c, g in EVALS.items()}
corpora = [c for c in EVALS if found[c]] if CORPORA == "auto" else CORPORA.split(",")
assert corpora, "attach a 05 output (05_eval_pairs and/or 05_eval_pairs_nus)"
SETS = {}
for c in corpora:
    SETS[c] = f"--eval_dir {find_one(EVALS[c]).parent} --corpus {c} --ref_modes {REF_MODES[c]} --splits {SPLITS[c]}"
    if c == "popbutfy":
        SETS[c] += f" --pack {find_one(PACK).parent} --pb_root {find_one(PB)}"
print("test sets:", ", ".join(corpora), "" if len(corpora) == 2 else f"  <- only this one ({EVALS})")

# ---- checkpoints
export = sorted({str(Path(p).parent) for p in glob.glob(EXPORT, recursive=True) if (Path(p).parent / "SHA256SUMS").exists()})
trained = {}                                     # run -> {branch directory name: finished snapshot or None}
for p in sorted(glob.glob("/kaggle/input/**/runs/*/run_info.json", recursive=True)
                + glob.glob("/kaggle/input/**/runs/*/cooldown_*/run_info.json", recursive=True)):
    info = json.loads(Path(p).read_text())
    run = info["run"]
    if "cooldowns" not in run:                   # HT1
        print(f"[note] {p}: {run['name']} is not a scaling run, not converted here")
        continue
    assert info["splits_version"] == 2, f"{p}: a run of the 46-singer study, detach it"
    ends = trained.setdefault(run["name"], {f"cooldown_{b['from_step']:07d}_{b['steps']}": None
                                            for b in run["cooldowns"][COOLDOWN]})
    if info.get("cooldown"):
        d, cd = Path(p).parent, info["cooldown"]
        assert d.name in ends, f"{d}: not a branch of schedule {COOLDOWN}"
        snap = d / "snapshots" / f"step_{cd['from_step'] + cd['steps']:07d}.pt"
        ends[d.name] = ends[d.name] or (snap if snap.exists() else None)

ckpt_dir = None
if CKPTS == "release":
    print("the release checkpoint only")
elif export:
    assert len(export) == 1 and not trained, f"attach one 04_export output or the 03_train outputs, not both: {export}, {sorted(trained)}"
    ckpt_dir = export[0]
else:
    assert trained, "no scaling run attached: attach 03_train outputs, or set CKPTS = 'release' for the authors' checkpoint"
    for r, ends in trained.items():
        for b, snap in ends.items():
            print(f"  {r:<5} {b:<24} {'ready' if snap else 'NOT finished: left for a later batch'}")
    ready = [f"{r}-cd{int(b.split('_')[1])}" for r, ends in trained.items() for b, snap in ends.items() if snap]
    assert ready, "none of the attached runs has a finished cooldown branch"
    ckpt_dir = "/tmp/export"
    sh(f"python -m scaling.export_checkpoints --runs_root /kaggle/input --out {ckpt_dir} --steps ends "
       f"--only {','.join(ready)} --splits_version 2 --assets_manifest {ASSETS}/manifest.json")
if ckpt_dir:
    sh(f"cd {ckpt_dir} && sha256sum -c --quiet SHA256SUMS && echo checkpoints OK")

# %%
# ---- earlier outputs of this notebook, per test set
skip = {c: [] for c in corpora}
for p in sorted(glob.glob("/kaggle/input/**/infer_meta.json", recursive=True)) if SKIP_FROM == "auto" else []:
    m, d = json.loads(Path(p).read_text()), Path(p).parent
    if m.get("corpus") not in skip or "infer" not in m or not (d / "rows").is_dir():
        continue                                 # HT1's or FreeSVC's
    if m.get("splits_version") != 2 and {f.stem for f in (d / "rows").glob("*.jsonl")} - {"release"}:
        print(f"[note] {d}: an output of the 46-singer study, not used")
        continue
    skip[m["corpus"]].append(str(d))
print("earlier outputs:", skip)

size = lambda d: sum(f.stat().st_size for f in Path(d).rglob("*") if f.is_file()) / 1e9 if Path(d).exists() else 0.0
OUTS = {c: f"/kaggle/working/{c}/infer" for c in corpora}
states = {}
for c in corpora:
    left = MAX_GB - sum(size(o) for k, o in OUTS.items() if k != c)
    cmd = (f"python -m scaling.infer {SETS[c]} --pretrain_dir {PRETRAIN} "
           f"--ckpts {'exported' if CKPTS == 'trained' else CKPTS} --out {OUTS[c]} "
           f"--deadline_unix {DEADLINE} --format {FORMAT} --max_gb {left:.2f}")
    if ckpt_dir:
        cmd += f" --ckpt_dir {ckpt_dir}"
    if skip[c]:
        cmd += " --skip_from " + " ".join(skip[c])
    print(f"\n===== {c} =====")
    sh(cmd)
    states[c] = json.loads(Path(OUTS[c], "STATUS.json").read_text())["state"]
    if states[c] != "done":
        break

# %%
count = lambda d: {f.stem: sum(1 for _ in open(f)) for f in (Path(d) / "rows").glob("*.jsonl")}
for c in corpora:
    here, before = count(OUTS[c]), [count(d) for d in skip[c]]
    print(f"\n{c}: {states.get(c, 'not started')}, {size(OUTS[c]):.2f} GB, files per checkpoint:")
    for t in sorted(set(here).union(*before)):
        n = sum(b.get(t, 0) for b in before)
        print(f"    {t:<32} {here.get(t, 0):>4} here" + (f" + {n} in earlier outputs" if n else ""))
if [states.get(c) for c in corpora] == ["done"] * len(corpora):
    print("\nDONE: every checkpoint of this batch is converted on", " and ".join(corpora))
else:
    print("\nNOT FINISHED: save this version, attach its output to this notebook and run again")

# %%
# download link (interactive session): rows, meta, timbre vectors, input map (small, no audio)
from IPython.display import FileLink, display
os.chdir("/kaggle/working")
sh(f"rm -f infer_meta.zip && zip -qr infer_meta.zip {' '.join(c for c in corpora if Path(c).exists())} "
   "-x '*/infer/wavs/*' '*/infer/inputs/*' && ls -la infer_meta.zip")
display(FileLink("infer_meta.zip"))
