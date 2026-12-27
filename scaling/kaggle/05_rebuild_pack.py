# %% [markdown]
# # HQ-SVC scaling · 05b rebuild `inference_pack` (CPU)
#
# Only needed when the output of the FreeSVC study that held `inference_pack/` is lost. The pack is
# copies of PopBuTFy clips at 24 kHz: the source clips and one reference clip per target singer. The
# `05_eval_pairs` output records, for each of them, the PopBuTFy file, the length and the F0 statistics,
# so the same clips are written again under the same names. Pairs, references and keys do not change.
#
# - A clip that is a whole file is simply read again.
# - A clip cut from a longer file needs the position of the cut. It is read from an earlier `06_infer`
#   output (`inputs.json`) when one is attached. Otherwise the start, the middle and the end of the file
#   are tried until length, median F0 and number of voiced frames agree with the record. If none does,
#   the closest passage is searched every 5 ms. Such a passage may be some tenths of a second off, so it
#   counts only with `ACCEPT_CLOSE = True`.
#
# A cut that is not confirmed is listed and the notebook stops: nothing is guessed silently.
#
# **Inputs:** `00_assets`, the `05_eval_pairs` output, PopBuTFy; optional: any `06_infer` output of the
# 46-singer study. Internet only if the assets hold no pyworld wheel.
# **Output:** `/kaggle/working/inference_pack/` (attach it wherever `inference_pack` is asked for) and
# `rebuild_report.tsv`.

# %%
EVAL = "/kaggle/input/**/eval_pairs/meta.json"          # 05_eval_pairs output
PB = "/kaggle/input/**/popbutfy/data"
OLD_INFER = "/kaggle/input/**/inputs.json"              # earlier 06_infer outputs (optional)
OUT = "/kaggle/working/inference_pack"
ACCEPT_CLOSE = False         # True: also use cuts that are only close to the record (listed as "search")

# %%
# <<nb_common>>

# %%
if glob.glob(f"{ASSETS}/wheels/pyworld-*.whl"):
    sh(f"pip install --no-index --no-deps --find-links {ASSETS}/wheels pyworld -q")
else:
    print("no pyworld wheel in the assets: installing from PyPI (needs Internet ON)")
    sh("pip install pyworld==0.3.5 -q")
import importlib.metadata, types
try:
    import pkg_resources
except ImportError:                              # pyworld reads its version through it
    sys.modules["pkg_resources"] = types.SimpleNamespace(
        get_distribution=lambda n: types.SimpleNamespace(version=importlib.metadata.version(n)))
import numpy as np, librosa, soundfile as sf
from scaling.common import read_tsv, sha256_file, write_tsv
from scaling.eval_pairs import f0_stats, load16, world_f0

SR_PACK, HOP = 24000, 0.005
ev, pb, out = find_one(EVAL).parent, find_one(PB), Path(OUT)
clips = [r for r in read_tsv(ev / "clips_popbutfy.tsv") if r["path"].startswith("pack:")]
used = {r["src_path"] for r in read_tsv(ev / "pairs_popbutfy.tsv")} | {
    r["path"] for r in read_tsv(ev / "refs_popbutfy.tsv") if r["path"].startswith("pack:")}
assert used <= {r["path"] for r in clips}, "the 05 output does not list every clip its pairs use"
assert all(r["pb_relpath"] and float(r["match_score"]) >= 0.99 for r in clips), "clips without a PopBuTFy match"
known = {}                                       # pack clip -> (file, start in s), from earlier 06 outputs
for p in glob.glob(OLD_INFER, recursive=True):
    for c in json.loads(Path(p).read_text()).get("cuts", []):
        known[c["pack"]] = (c["pb_relpath"], c["start"] / c["sr"])
print(f"{len(clips)} clips to rebuild, cut positions known from earlier outputs: {len(known)}")


def write_cut(dst, y, start, n):
    """n samples of y (24 kHz) from start, as PCM16; returns the record 05 made of the original clip."""
    sf.write(dst, y[start:start + n], SR_PACK, subtype="PCM_16")
    x = load16(dst)
    return dict(f0_stats(world_f0(x)), duration=len(x) / 16000)


def distance(st, r):
    """(relative difference of the median F0, difference of the number of voiced frames)"""
    m = float(r["f0_median"])
    d = 0.0 if np.isnan(m) and np.isnan(st["f0_median"]) else abs(st["f0_median"] - m) / m
    return (1.0 if np.isnan(d) else d), abs(st["n_voiced"] - int(r["n_voiced"]))


EXACT = lambda d: d[0] <= 1e-4 and d[1] <= 1     # the same samples up to rounding
CLOSE = lambda d: d[0] <= 2e-3 and d[1] <= 6     # the same passage, a few ms away


def find_cut(dst, y, n, r):
    """Start sample of the clip inside y, how it was found, and its distance; None when not found."""
    last = len(y) - n
    for how, s in (("start of the file", 0), ("middle of the file", last // 2), ("end of the file", last)):
        d = distance(write_cut(dst, y, s, n), r)
        if EXACT(d):
            return s, how, d
    f0 = world_f0(librosa.resample(y, orig_sr=SR_PACK, target_sr=16000).astype(np.float64))
    k, voiced = int(round(n / SR_PACK / HOP)) + 1, np.concatenate([[0], np.cumsum(f0 > 0)])
    scores = []
    for i in range(max(1, min(len(f0) - k, int(last / SR_PACK / HOP)) + 1)):
        w = f0[i:i + k]
        nv = voiced[min(i + k, len(f0))] - voiced[i]
        if nv and abs(nv - int(r["n_voiced"])) <= 25:
            d = abs(np.median(w[w > 0]) - float(r["f0_median"])) / float(r["f0_median"])
            if d < 0.01:
                scores.append((d + abs(nv - int(r["n_voiced"])) / k, i))
    hits = []
    for _, i in sorted(scores)[:60]:
        s = min(last, int(round(i * HOP * SR_PACK)))
        d = distance(write_cut(dst, y, s, n), r)
        if CLOSE(d):
            hits.append((d[0] + d[1] / k, s, d))
    if not hits:
        return None
    _, s, d = min(hits)
    spread = (max(h[1] for h in hits) - min(h[1] for h in hits)) / SR_PACK
    return (s, f"search, within {spread:.2f} s", d) if spread <= 0.5 else None


# %%
rows, bad = [], []
for j, r in enumerate(sorted(clips, key=lambda r: r["path"])):
    dst = out / r["path"].split(":", 1)[1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    y = librosa.load(str(pb / r["pb_relpath"]), sr=SR_PACK, mono=True)[0]
    dur, start = float(r["duration"]), 0
    n = int(round(dur * SR_PACK))
    if abs(len(y) / SR_PACK - dur) <= 0.05:      # the rule of scaling.infer: the whole file
        how, d = "whole file", distance(write_cut(dst, y, 0, len(y)), r)
        ok = d[0] <= 0.01 and d[1] <= 10         # same recording (05 matched it at >= 0.99)
    elif r["path"] in known:
        assert known[r["path"]][0] == r["pb_relpath"], r["path"]
        start, how = int(round(known[r["path"]][1] * SR_PACK)), "earlier 06 output"
        d = distance(write_cut(dst, y, start, n), r)
        ok = d[0] <= 0.01 and d[1] <= 40         # 06 already checked this position against the original pack
    else:
        hit = find_cut(dst, y, n, r)
        start, how, d = hit or (-1, "NOT FOUND", (float("nan"), -1))
        ok = hit is not None and (ACCEPT_CLOSE or not how.startswith("search"))
        if ok:
            write_cut(dst, y, start, n)
    if not ok:
        dst.unlink()
        bad.append(r["path"])
    rows.append(dict(path=r["path"], kind=r["kind"], pb_relpath=r["pb_relpath"], how=how, ok=int(ok),
                     start_s=round(start / SR_PACK, 4), duration=dur, f0_rel_diff=f"{d[0]:.1e}", voiced_diff=d[1],
                     same_file=int(ok and sha256_file(dst) == r["sha256"])))
    if (j + 1) % 25 == 0:
        print(f"{j + 1}/{len(clips)}", flush=True)
write_tsv(Path("/kaggle/working/rebuild_report.tsv"), rows, list(rows[0]))
for kind in sorted({r["kind"] for r in rows}):
    k = [r for r in rows if r["kind"] == kind]
    print(f"\n{kind}: {len(k)} clips, {sum(r['ok'] for r in k)} rebuilt, {sum(r['same_file'] for r in k)} identical byte for byte")
    for how in sorted({r["how"] for r in k}):
        print(f"    {sum(r['how'] == how for r in k):>4}  {how}")
for r in rows:
    if not r["ok"]:
        print("  NOT CONFIRMED:", r)
assert not bad, f"{len(bad)} clips not confirmed, see above: do not attach this output"
pairs = [dict(source=p["src_path"], target_ref=p["ref1_path"], split=p["split"], pair_id=p["pair_id"])
         for p in read_tsv(ev / "pairs_popbutfy.tsv")]
with open(out / "pairs.csv", "w", encoding="utf-8", newline="") as f:      # written last: marks a complete pack
    import csv
    w = csv.DictWriter(f, list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
sh(f"du -sh {OUT}")
print("DONE: every clip rebuilt. Attach this output wherever inference_pack is asked for.")
