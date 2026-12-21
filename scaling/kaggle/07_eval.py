# %% [markdown]
# # HQ-SVC scaling · 07 eval (GPU, offline)
#
# Scores every conversion of 06_infer with the protocol of the FreeSVC evaluation
# (`scaling/eval_common.py`): ReDimNet-b6 and ReDimNet2-b6 (code and weights from the torch.hub
# cache of the assets: no Internet), calibration on the reference banks of 05, WORLD F0 against
# the source transposed by the pair's key. One run scores **every attached set** (PopBuTFy and
# NUS-48E, each with its own banks and calibration: `scaling/eval_metrics.py`), then reads them
# together (`scaling/eval_stats.py`) and draws the figures (`scaling/plot_stats.py`).
#
# ## Inputs
#
# | input | what for | needed |
# |---|---|---|
# | `hqsvc-scaling-assets` (00_assets, commit with `plot_stats.py`) | code, pyworld wheel, encoders (`torch_hub/`) | yes |
# | splits dataset (private; `runs.json`) | runs, epoch-matched steps, snapshots | yes |
# | 05_eval_pairs output (`eval_pairs/`) | PopBuTFy pairs, references, banks | for PopBuTFy |
# | `infer_pair_scale` (FreeSVC `inference_pack/`) | PopBuTFy `ref1` clips and cut sources | for PopBuTFy |
# | `popbutfy` | PopBuTFy banks and source originals | for PopBuTFy |
# | 05_eval_pairs_nus output (`eval_pairs_nus48e/`) | NUS-48E pairs, references, banks, segments | for NUS-48E |
# | 06_infer outputs (`infer/`) of the checkpoints not scored yet: rest A (72), rest B (70), NUS-48E (23) | the conversions | yes |
# | **earlier output of this notebook** (`eval/`: the 22 checkpoints + release of the first export, `ref20` and `ref1`) | its `per_pair.tsv` gives the checkpoints already scored, so their 06 output (first export) is **not** attached; its caches (`emb/`, `f0/`, if present) make the bank calibration faster | yes, for the first 23 checkpoints |
# | FreeSVC `calibration.json` | printed next to ours (`EXPECT_CALIBRATION`) | optional |
#
# Not needed: the 06 output of the first export (its scores are in the earlier `eval/`), the
# checkpoint datasets (04_export), NUS-48E audio (its segments are in `eval_pairs_nus48e/`).
# Attaching the first export anyway is harmless: its checkpoints are scored again and this run's
# rows win over the earlier `per_pair.tsv`. Copies of one 06 output (original and copy, or `infer/`
# next to an unzipped `infer_meta/infer/`) are read once; a conversion found twice with different
# audio stops the run.
#
# ## Input check
#
# The setup cell lists every attached 06 output (set, checkpoints per run) and, per set, the
# checkpoints converted here and scored earlier, run by run. It stops before scoring when an output
# named NUS holds PopBuTFy conversions, when an attached set has no 06 output, or when a checkpoint
# is missing: PopBuTFy needs every snapshot of `runs.json` and the release; NUS-48E the
# epoch-matched and final checkpoints of the runs from scratch, every snapshot of the fine-tuned
# runs and the release. `CHECK_ONLY = True` prints the check and stops; `IGNORE_PROBLEMS = True`
# scores anyway. Copies of one earlier output (`eval/`, `eval_full/eval/`, `eval_results/eval/`)
# are read once.
#
# ## Output
#
# `/kaggle/working/eval/` (PopBuTFy) and `/kaggle/working/eval_nus48e/`: `per_pair.tsv`,
# `calibration.json`, `meta.json`, caches. `/kaggle/working/stats/`: `points.csv`, `slopes.csv`,
# `paired.csv`, `trajectory.csv` (column `stratum`: all, target gender, each set, set x gender)
# and `figures/` (`scaling*`, `trajectory*`, `gender`; PNG + PDF). `eval_results.zip`: all of it
# without the caches.
#
# ## Expected log
#
# Setup: `popbutfy: 142 checkpoints converted here + 23 scored earlier = 165` and
# `nus48e: 23 checkpoints converted here + 0 scored earlier = 23`.
# PopBuTFy: `380 pairs, 20 targets, 142 checkpoints, modes ['ref20', 'ref1']: 53960 outputs,
# 0 missing; 142 (checkpoint, mode) not converted` (the extra snapshots have `ref20` only).
# NUS-48E: `396 pairs, 12 targets, 23 checkpoints, modes ['ref20']: 9108 outputs, 0 missing`.
# Stats: 53960 + 17480 (earlier, 23 checkpoints x 380 pairs x 2 modes) + 9108 rows.

# %%
CHECK_ONLY = False           # True: print the input check (setup cell) and stop before scoring
IGNORE_PROBLEMS = False      # True: score even when the input check reports problems
CORPORA = "auto"             # auto: every set whose 05 output is attached | "popbutfy" | "nus48e" | "popbutfy,nus48e"
REF_MODES = {"popbutfy": "ref20,ref1", "nus48e": "ref20"}
SPLITS = "report"
CKPTS = "all"
RESUME = "auto"              # auto: caches of an earlier output of this notebook for the same set, if attached | None
EXPECT_CALIBRATION = None    # e.g. "/kaggle/input/**/en_scaling_metrics/calibration.json" (PopBuTFy)
INFER = "/kaggle/input/**/infer/infer_meta.json"         # every 06_infer output
EVALS = {"popbutfy": "/kaggle/input/**/eval_pairs/meta.json",          # 05_eval_pairs output
         "nus48e": "/kaggle/input/**/eval_pairs_nus48e/meta.json"}        # 05_eval_pairs_nus output
PACK = "/kaggle/input/**/inference_pack/pairs.csv"
PB = "/kaggle/input/**/popbutfy/data"
STATS = "/kaggle/working/stats"

# %%
# <<nb_common>>

# %%
if not glob.glob(f"{ASSETS}/wheels/pyworld-*.whl"):
    print("no pyworld wheel in the assets: installing from PyPI (needs Internet ON; rerun 00_assets)")
    sh("pip install pyworld==0.3.5 -q")
else:
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
HUB = ASSETS / "torch_hub"
if HUB.exists():
    print("speaker encoders from", HUB, json.loads((ASSETS / "manifest.json").read_text()).get("torch_hub"))
else:
    print("no torch_hub in the assets: encoders downloaded by torch.hub (needs Internet ON; rerun 00_assets)")
import importlib; importlib.import_module("pyworld")
assert Path("scaling/plot_stats.py").exists(), "assets made before plot_stats.py: rerun 00_assets"
assert Path("scaling/splits/runs.json").exists(), "attach the splits dataset (runs.json)"

import csv, hashlib
from collections import Counter
label = lambda c: c.rsplit("_step", 1)[0]       # checkpoint -> run or cooldown branch ("release" stays)
by_run = lambda names: ", ".join(f"{r} {n}" for r, n in sorted(Counter(map(label, names)).items()))
problems = []                                    # input check: scoring stops on any of these

infer_dirs = sorted({str(Path(p).parent) for p in glob.glob(INFER, recursive=True)})
assert infer_dirs, "attach the 06_infer output(s)"
print("infer outputs:")
conv, first, kept = {}, {}, []                   # set -> checkpoints converted by the attached 06 outputs
for d in infer_dirs:
    st = json.loads((Path(d) / "STATUS.json").read_text()) if (Path(d) / "STATUS.json").exists() else {}
    corpus = json.loads((Path(d) / "infer_meta.json").read_text()).get("corpus") or "popbutfy"
    rows = sorted((Path(d) / "rows").glob("*.jsonl"))
    tags = frozenset(p.stem for p in rows)
    h = hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in rows)).hexdigest()
    if h in first:                               # a copy of one output (e.g. infer/ and infer_meta/infer/): read once
        print(f"  {d}\n    copy of {first[h]}: skipped")
        continue
    first[h] = d
    kept.append(d)
    conv.setdefault(corpus, set()).update(tags)
    print(f"  {d}\n    {corpus}, {len(tags)} checkpoints, state {st.get('state')}: {by_run(tags)}")
    if "nus" in Path(d).parent.name.lower() and corpus != "nus48e":
        problems.append(f"{d}: named NUS but holds {corpus} conversions (06 ran with the PopBuTFy 05 output)")
infer_dirs = kept

found = {c: sorted(glob.glob(g, recursive=True)) for c, g in EVALS.items()}
corpora = [c for c in EVALS if found[c]] if CORPORA == "auto" else CORPORA.split(",")
assert corpora, f"attach a 05 output (05_eval_pairs and/or 05_eval_pairs_nus): {found}"
for c in corpora:
    assert len(found[c]) == 1, f"{c}: expected one 05 output, found {found[c]}"

# earlier outputs of this notebook (calibration.json written by eval_metrics names its set):
# the stats read their per_pair.tsv; RESUME copies the caches of the one with the most
earlier = {}
for p in glob.glob("/kaggle/input/**/calibration.json", recursive=True):
    try:
        cal = json.loads(Path(p).read_text())
    except Exception:
        continue
    d = Path(p).parent
    if cal.get("corpus") in EVALS and (d / "per_pair.tsv").exists():
        earlier.setdefault(cal["corpus"], []).append(d)
n_npz = lambda d: len(list((d / "emb").rglob("*.npz"))) if (d / "emb").is_dir() else 0
sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
for c, ds in earlier.items():                    # copies of one output (eval_full/, eval_results/): read once
    keep = {}
    for d in sorted(ds, key=lambda d: -n_npz(d)):
        keep.setdefault(sha(d / "per_pair.tsv"), d)
    earlier[c] = list(keep.values())
print("sets:", corpora, "| earlier outputs (copies dropped):", {c: [str(d) for d in v] for c, v in earlier.items()})

runs = json.loads(Path("scaling/splits/runs.json").read_text())["runs"]
for c in corpora:                                # which checkpoints the stats will have, and from where
    old = set()
    for d in earlier.get(c, []):
        with open(d / "per_pair.tsv", encoding="utf-8") as f:
            old |= {r["checkpoint"] for r in csv.DictReader(f, delimiter="\t")}
    new = conv.get(c, set())
    print(f"\n{c}: {len(new)} checkpoints converted here + {len(old - new)} scored earlier = {len(new | old)}")
    # expected: PopBuTFy every snapshot of runs.json; NUS-48E epoch-matched + final of the runs from
    # scratch and every snapshot of the fine-tuned runs (cooldown branches: not in runs.json, listed only)
    want = {r: {f"{r}_step{s:07d}" for s in (v["snapshot_steps"] if c == "popbutfy" or v.get("init")
                                             else {v["epoch_matched_step"], v["steps"]})} for r, v in runs.items()}
    want["release"] = {"release"}
    here, before = Counter(map(label, new)), Counter(map(label, old - new))
    print(f"    {'run':<20} {'here':>5} {'earlier':>8} {'expected':>9}")
    for r in sorted(set(here) | set(before) | set(want)):
        lack = len(want[r] - new - old) if r in want else 0
        print(f"    {r:<20} {here[r]:>5} {before[r]:>8} {len(want.get(r, ())) or '-':>9}"
              + (f"   <- {lack} missing" if lack else ""))
    if not new:
        problems.append(f"{c}: no 06 output of this set attached (nothing converted here)")
    lacking = {r: sorted(w - new - old) for r, w in want.items() if w - new - old}
    if lacking:
        problems.append(f"{c}: checkpoints missing: " + "; ".join(
            f"{r} {len(m)} of {len(want[r])} ({', '.join(x.rsplit('_step', 1)[-1].lstrip('0') or '0' for x in m[:4])}"
            + (", ..." if len(m) > 4 else "") + ")" for r, m in lacking.items()))

if problems:
    print("\nINPUT CHECK - PROBLEMS:", *problems, sep="\n  ")
    if not (IGNORE_PROBLEMS or CHECK_ONLY):
        raise RuntimeError("input check failed: fix the inputs listed above, or set IGNORE_PROBLEMS = True")
else:
    print("\nINPUT CHECK: OK")
if CHECK_ONLY:
    raise RuntimeError("CHECK_ONLY = True: stopped before scoring")

# %%
OUTS = {}
for c in corpora:
    if not conv.get(c):                          # IGNORE_PROBLEMS: the earlier scores of this set only
        print(f"\n===== {c}: nothing converted here, earlier scores only =====")
        continue
    out = "/kaggle/working/eval" if c == "popbutfy" else f"/kaggle/working/eval_{c}"
    cmd = (f"python -m scaling.eval_metrics --eval_dir {Path(found[c][0]).parent} --corpus {c} "
           f"--infer_dir {' '.join(infer_dirs)} "
           + (f"--pack {find_one(PACK).parent} --pb_root {find_one(PB)} " if c == "popbutfy" else "") +
           f"--ref_modes {REF_MODES[c]} --splits {SPLITS} --ckpts {CKPTS} --out {out}")
    if HUB.exists():
        cmd += f" --torch_hub {HUB}"
    if RESUME == "auto" and earlier.get(c) and n_npz(earlier[c][0]):
        cmd += f" --resume_from {earlier[c][0]}"
    if EXPECT_CALIBRATION and c == "popbutfy":
        cmd += f" --expect_calibration {find_one(EXPECT_CALIBRATION)}"
    print(f"\n===== {c} =====")
    sh(cmd)
    OUTS[c] = out

# %%
# statistics of all sets together: this run's per_pair first; per_pair.tsv of earlier outputs
# after it, so that they only fill in checkpoints not scored here (eval_stats keeps the first row)
per_pair = [f"{o}/per_pair.tsv" for o in OUTS.values()]
per_pair += [str(d / "per_pair.tsv") for c in corpora for d in earlier.get(c, []) if (d / "per_pair.tsv").exists()]
modes = ",".join(dict.fromkeys(m for c in corpora for m in REF_MODES[c].split(",")))
sh(f"python -m scaling.eval_stats --per_pair {' '.join(per_pair)} --ref_modes {modes} --out {STATS}")
sh(f"python -m scaling.plot_stats --stats {STATS}")           # figures: {STATS}/figures/*.png|pdf
sh(f"ls -la {STATS} {STATS}/figures && du -sh {' '.join(OUTS.values())} {STATS}")

# %%
# download links (interactive session): results without the caches, and everything
from IPython.display import FileLink, display
os.chdir("/kaggle/working")
names = [Path(o).name for o in OUTS.values()] + [Path(STATS).name]
excl = " ".join(f"'{n}/emb/*' '{n}/f0/*'" for n in names)
sh("rm -f eval_results.zip eval_full.zip")
sh(f"zip -qr eval_results.zip {' '.join(names)} -x {excl} && zip -qr eval_full.zip {' '.join(names)} && ls -la *.zip")
display(FileLink("eval_results.zip"), FileLink("eval_full.zip"))
