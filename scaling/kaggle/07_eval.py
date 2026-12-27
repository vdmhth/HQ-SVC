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
# | `00_assets` output (66-singer code) | code, pyworld wheel, encoders (`torch_hub/`) | yes |
# | `01_splits66` output (`runs.json`) | runs, planned cooldown branches | yes |
# | 05_eval_pairs output (`eval_pairs/`) | PopBuTFy pairs, references, banks | for PopBuTFy |
# | `infer_pair_scale` (FreeSVC `inference_pack/`) | PopBuTFy `ref1` clips and cut sources | for PopBuTFy |
# | `popbutfy` | PopBuTFy banks and source originals | for PopBuTFy |
# | 05_eval_pairs_nus output (`eval_pairs_nus48e/`) | NUS-48E pairs, references, banks, segments | for NUS-48E |
# | every 06_infer output (`infer/`) of the 66-singer study, both sets | the conversions | yes |
# | an earlier output of this notebook (`eval/`) | its scores fill in what is not attached as 06 output, its caches save time | optional |
#
# The 05 outputs of the 46-singer study are used as they are. Not needed: checkpoints, NUS-48E audio.
# Copies of one output are read once; a conversion found twice with different audio stops the run.
#
# ## What is read
#
# A run is represented by the **end of its cooldown branches**: `epoch_matched` (as many epochs as
# N100) and `final` (as many updates as every run). This was fixed before any test score was seen.
#
# ## Input check
#
# Printed by the setup cell, which stops before scoring when
# * a 06 output holds checkpoints of another study (run names are the same as in the 46-singer
#   one; from an earlier `eval/` of that study only the `release` rows are read);
# * a run has one of its two branch ends but not the other, branches of both schedules are mixed,
#   the release is missing, or a run is scored on one set only.
#
# Runs without any checkpoint are listed as not trained yet, so the runs can be scored in blocks.
# `CHECK_ONLY = True` prints the check and stops; `IGNORE_PROBLEMS = True` scores anyway.
#
# ## Output
#
# `/kaggle/working/eval/` (PopBuTFy) and `/kaggle/working/eval_nus48e/`: `per_pair.tsv`,
# `calibration.json`, `meta.json`, caches. `/kaggle/working/stats/`: `points.csv`, `slopes.csv`,
# `paired.csv`, `trajectory.csv`, `readings.json` and `figures/` (PNG + PDF). `eval_results.zip`:
# all of it without the caches. With all 10 runs: 20 checkpoints, 15,200 PopBuTFy rows (380 pairs x
# 2 reference modes) and 7,920 NUS-48E rows (396 pairs).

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
import scaling.eval_common, pyworld        # eval_common first: it stands in for pkg_resources where setuptools lacks it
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
study = json.loads(Path("scaling/splits/runs.json").read_text())
runs = {r: v for r, v in study["runs"].items() if "cooldowns" in v}       # the scaling runs (HT1 is scored elsewhere)
assert runs, "attach the output of 01_splits66 (66-singer study), not the splits of the 46-singer one"
conv, first, kept = {}, {}, []                   # set -> checkpoints converted by the attached 06 outputs
for d in infer_dirs:
    st = json.loads((Path(d) / "STATUS.json").read_text()) if (Path(d) / "STATUS.json").exists() else {}
    infer_meta = json.loads((Path(d) / "infer_meta.json").read_text())
    corpus = infer_meta.get("corpus") or "popbutfy"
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
    if tags - {"release"} and infer_meta.get("splits_version") != study["version"]:
        problems.append(f"{d}: checkpoints of splits version {infer_meta.get('splits_version')}, not {study['version']}: detach it")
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

# per_pair.tsv of the earlier outputs; those of another study keep only the release rows
prior, scored = {}, {}
for c in corpora:
    for i, d in enumerate(earlier.get(c, [])):
        with open(d / "per_pair.tsv", encoding="utf-8") as f:
            lines = f.read().splitlines()
        at = lines[0].split("\t").index("checkpoint")
        path = d / "per_pair.tsv"
        if json.loads((d / "meta.json").read_text()).get("splits_versions") != [study["version"]]:
            lines = lines[:1] + [l for l in lines[1:] if l.split("\t")[at] == "release"]
            path = Path(f"/tmp/earlier_{c}_{i}.tsv")
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            print(f"[note] {d}: another study, only its {len(lines) - 1} release rows are read")
        prior.setdefault(c, []).append(path)
        scored.setdefault(c, set()).update(l.split("\t")[at] for l in lines[1:])

ends = {r: {sch: {f"{r}-cd{b['from_step']}_step{b['from_step'] + b['steps']:07d}" for b in bs}
            for sch, bs in v["cooldowns"].items()} for r, v in runs.items()}
have = {c: conv.get(c, set()) | scored.get(c, set()) for c in corpora}
every = set().union(*have.values())
schedules = {sch for v in ends.values() for sch, w in v.items() if w & every}
if len(schedules) != 1:
    problems.append(f"expected the branches of one cooldown schedule, found {sorted(schedules) or 'none'}")
for c in corpora:
    new, old = conv.get(c, set()), scored.get(c, set()) - conv.get(c, set())
    print(f"\n{c}: {len(new)} checkpoints converted here + {len(old)} scored earlier")
    if not new:
        problems.append(f"{c}: no 06 output of this set attached (nothing converted here)")
    if "release" not in have[c]:
        problems.append(f"{c}: the release is missing")
    for r in runs:
        want = set().union(*(ends[r][sch] for sch in schedules))
        got, lack = want & have[c], want - have[c]
        extra = sum(label(x) == r for x in have[c])
        print(f"    {r:<9} cooldown ends {len(got)}/{len(want)}" + (f", trunk snapshots {extra}" if extra else "")
              + ("" if got else "   (not trained or not converted yet)"))
        if got and lack:
            problems.append(f"{c}: {r} lacks {sorted(lack)}")
for r in runs:
    on = [c for c in corpora if any(w & have[c] for w in ends[r].values())]
    if on and len(on) < len(corpora):
        problems.append(f"{r}: converted for {on} only")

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
per_pair += [str(p) for c in corpora for p in prior.get(c, [])]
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
