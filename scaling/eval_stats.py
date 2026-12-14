"""Statistics of the scaling study from ``per_pair.tsv`` (CPU; GUIDELINES 6.5, 9.1).

Statistics of the FreeSVC evaluation (``eval_common``): means with a 95 % cluster-bootstrap
CI over target singers (pairs sharing a target are not independent), paired differences
with a sign-flip test, Holm within each metric, least-squares slopes per doubling.

Every comparison is read at both points of every run (GUIDELINES 6.5): ``epoch_matched``
(E* epochs, main) and ``final`` (250k steps); a conclusion needs the same order at both.
When more snapshots were converted (04_export ``rest``), the same families are also read at
every common step (``step025k`` ... ``step225k``: same compute) and at 1/4, 1/2, 3/4 of the
epoch-matched step (``em_x0.25`` ...: same number of epochs), and ``trajectory.csv`` holds
every checkpoint of every run (metric against training step).

  nested    N000 N010 N025 N050 N075 N100: curve, slope per doubling of training singers
            (3 ... 49, base singers included), each point vs N000
  fraction  F010 F025 F050 F075 + N100 (46 MultiSinger-EN singers): slope per doubling of hours
  singers   F0xx - N0xx at matched hours: effect of the number of singers
  seed      N010-s2 - N010, N100-s2 - N100: run-to-run variation (differences smaller than
            this are not interpreted)
  steps     final - epoch_matched of each run (same data, more steps)
  release   the released checkpoint, as a reference point

    python -m scaling.eval_stats --per_pair .../eval/per_pair.tsv [more.tsv ...] --out .../eval/stats \
        [--ref_modes ref20,ref1] [--subset pair_ids.txt]
"""
import argparse
from pathlib import Path

import numpy as np

from scaling.common import SPLITS_DIR, read_json
from scaling import eval_common as ec

SPK = [("secs", "Target SECS norm (%)", "pct"), ("secs_raw", "Target SECS raw", "f3"),
       ("leak_gm", "Source leak gender-matched (%)", "pct"), ("leak", "Source leak pooled floor (%)", "pct"),
       ("idg", "ID acc. same gender (%)", "pct")]
F0M = [("f0_rmse_cents", "F0 RMSE (cents)", "f1"), ("f0_med_cents", "F0 median |err| (cents)", "f1"),
       ("fpc", "FPC", "f3"), ("gross_err", "Gross pitch err >50c (%)", "pct"), ("vuv_err", "V/UV err (%)", "pct")]
FMT = {"pct": lambda v: f"{100 * v:.1f}", "f1": lambda v: f"{v:.1f}", "f3": lambda v: f"{v:.3f}"}
NESTED = ["N000", "N010", "N025", "N050", "N075", "N100"]
FRACTION = ["F010", "F025", "F050", "F075", "N100"]
SAME_HOURS = [("N010", "F010"), ("N025", "F025"), ("N050", "F050"), ("N075", "F075")]
SEEDS = [("N010", "N010-s2"), ("N100", "N100-s2")]


def wide(d, metric, pts):
    w = d.pivot_table(index=["pair_id", "group"], columns="checkpoint", values=metric, dropna=False)
    return w.reindex(columns=pts)


def per_point(d, metric, pts):
    w = wide(d, metric, pts)
    g = w.index.get_level_values("group")
    out = []
    for pt in pts:
        cl = ec.clusters(w[pt].to_numpy(), g)
        lo, hi = ec.boot_ci(cl)
        out.append(dict(checkpoint=pt, mean=float(np.nanmean(w[pt])), lo=lo, hi=hi,
                        n_pairs=int(w[pt].notna().sum()), n_targets=len(cl)))
    return out


def paired(d, metric, a, b):
    w = wide(d, metric, [a, b]).dropna()
    g = w.index.get_level_values("group")
    cl = ec.clusters((w[b] - w[a]).to_numpy(), g)
    lo, hi = ec.boot_ci(cl)
    return dict(delta=float((w[b] - w[a]).mean()), lo=lo, hi=hi, p=ec.signflip_p(cl), n=len(w), n_targets=len(cl))


def slope(d, metric, pts, x):
    """Per pair: least-squares slope of the metric on log2(x) over the points; then mean over pairs."""
    w = wide(d, metric, pts).dropna()
    g = w.index.get_level_values("group")
    lx = np.log2(np.asarray(x, dtype=float))
    xc = lx - lx.mean()
    cl = ec.clusters(w.to_numpy() @ xc / (xc @ xc), g)
    lo, hi = ec.boot_ci(cl)
    return dict(slope=float(np.mean([v for vs in cl.values() for v in vs])) if cl else float("nan"),
                lo=lo, hi=hi, p=ec.signflip_p(cl), n=len(w), n_targets=len(cl))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_pair", required=True, nargs="+")
    ap.add_argument("--runs_json", default=str(SPLITS_DIR / "runs.json"))
    ap.add_argument("--ref_modes", default="ref20,ref1")
    ap.add_argument("--subset", default=None, help="file with one pair_id per line: score only these pairs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd
    df = pd.concat([pd.read_csv(p, sep="\t") for p in args.per_pair], ignore_index=True)
    if args.subset:
        keep = {l.strip() for l in Path(args.subset).read_text(encoding="utf-8").splitlines() if l.strip()}
        df = df[df.pair_id.isin(keep)]
        print(f"subset: {df.pair_id.nunique()} pairs of {len(keep)} listed")
    df["group"] = df["corpus"] + ":" + df["target_singer"]          # bootstrap clusters = target singers
    encoders = [c[len("secs_raw_"):] for c in df.columns if c.startswith("secs_raw_")]
    runs = read_json(args.runs_json)["runs"]
    tag = lambda r, s: f"{r}_step{s:07d}"
    READ = {"epoch_matched": {r: tag(r, v["epoch_matched_step"]) for r, v in runs.items()},
            "final": {r: tag(r, v["steps"]) for r, v in runs.items()}}
    final = {v["steps"] for v in runs.values()}
    common = sorted(set.intersection(*(set(v["snapshot_steps"]) for v in runs.values())) - final)
    extra = {f"step{s // 1000:03d}k": {r: tag(r, s) for r in runs} for s in common if s % 1000 == 0}
    for frac in (0.25, 0.5, 0.75):
        extra[f"em_x{frac}"] = {r: tag(r, round(v["epoch_matched_step"] * frac)) for r, v in runs.items()}
    all_present = set(df.checkpoint)
    READ.update({k: v for k, v in extra.items() if set(v.values()) & all_present})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # one long table: metric columns per encoder become (encoder, metric) blocks; F0 metrics once
    blocks = [(e, {m: f"{m}_{e}" for m, _, _ in SPK}, SPK) for e in encoders] + [("F0", {m: m for m, _, _ in F0M}, F0M)]
    points, slopes, tests, trajectory = [], [], [], []
    for mode in args.ref_modes.split(","):
        dm = df[df.ref_mode == mode]
        if dm.empty:
            continue
        present = set(dm.checkpoint)
        for enc, colmap, mets in blocks:
            d = dm.rename(columns={v: k for k, v in colmap.items()})
            for k, lab, kind in mets:
                if k not in d or d[k].isna().all():
                    continue
                f = FMT[kind]
                for reading, ck in READ.items():
                    fam = [r for r in NESTED if ck[r] in present]
                    pts = [ck[r] for r in fam]
                    for r in per_point(d, k, pts + [c for c in ["release"] if c in present] +
                                       [ck[r] for r in runs if r not in NESTED and ck[r] in present]):
                        points.append(dict(ref_mode=mode, encoder=enc, metric=k, reading=reading, **r))
                    if len(fam) >= 3:
                        sl = slope(d, k, pts, [runs[r]["n_singers"] for r in fam])
                        slopes.append(dict(ref_mode=mode, encoder=enc, metric=k, reading=reading, family="nested",
                                           x="training singers", runs=" ".join(fam), **sl))
                    fr = [r for r in FRACTION if ck[r] in present]
                    if len(fr) >= 3:
                        sl = slope(d, k, [ck[r] for r in fr], [runs[r]["hours"] for r in fr])
                        slopes.append(dict(ref_mode=mode, encoder=enc, metric=k, reading=reading, family="fraction",
                                           x="training hours", runs=" ".join(fr), **sl))
                    block = []
                    for r in fam[1:]:
                        block.append(dict(test="vs N000", a=fam[0], b=r, **paired(d, k, ck[fam[0]], ck[r])))
                    for a, b in SAME_HOURS:
                        if ck[a] in present and ck[b] in present:
                            block.append(dict(test="singers (same hours)", a=a, b=b, **paired(d, k, ck[a], ck[b])))
                    for a, b in SEEDS:
                        if ck[a] in present and ck[b] in present:
                            block.append(dict(test="seed", a=a, b=b, **paired(d, k, ck[a], ck[b])))
                    for t_, ph in zip(block, ec.holm([t_["p"] for t_ in block])):
                        t_["p_holm"] = ph
                        tests.append(dict(ref_mode=mode, encoder=enc, metric=k, reading=reading, **t_))
                    if reading == "epoch_matched" and READ["final"]:
                        sblock = [dict(test="steps (final - epoch_matched)", a=r, b=r,
                                       **paired(d, k, READ["epoch_matched"][r], READ["final"][r]))
                                  for r in runs if READ["epoch_matched"][r] != READ["final"][r]
                                  and READ["epoch_matched"][r] in present and READ["final"][r] in present]
                        for t_, ph in zip(sblock, ec.holm([t_["p"] for t_ in sblock])):
                            t_["p_holm"] = ph
                            tests.append(dict(ref_mode=mode, encoder=enc, metric=k, reading="both", **t_))
                # trajectory: every checkpoint of every run, against its step
                run_of = {tag(r, st): (r, st) for r, v in runs.items() for st in v["snapshot_steps"]}
                cks = sorted((c for c in present if c in run_of), key=lambda c: run_of[c])
                for r_ in per_point(d, k, cks):
                    rn, st = run_of[r_["checkpoint"]]
                    trajectory.append(dict(ref_mode=mode, encoder=enc, metric=k, run=rn, step=st,
                                           x_epoch_matched=round(st / runs[rn]["epoch_matched_step"], 4),
                                           n_singers=runs[rn]["n_singers"], hours=runs[rn]["hours"], **r_))
                # console summary: nested curve at both readings
                for reading, ck in [(r, READ[r]) for r in ("epoch_matched", "final")]:
                    fam = [r for r in NESTED if ck[r] in present]
                    if not fam:
                        continue
                    pp = {p_["checkpoint"]: p_ for p_ in points if p_["ref_mode"] == mode and p_["encoder"] == enc
                          and p_["metric"] == k and p_["reading"] == reading}
                    sl = next((s for s in slopes if s["ref_mode"] == mode and s["encoder"] == enc and s["metric"] == k
                               and s["reading"] == reading and s["family"] == "nested"), None)
                    print(f"{mode:<6}{reading:<14}{ec.ENC_NAME.get(enc, enc):<13}{lab:<32}"
                          + "".join(f"{f(pp[ck[r]]['mean']):>8}" for r in fam)
                          + (f"   slope {f(sl['slope'])} [{f(sl['lo'])}, {f(sl['hi'])}]" if sl else ""))
    pd.DataFrame(points).to_csv(out / "points.csv", index=False)
    pd.DataFrame(slopes).to_csv(out / "slopes.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "paired.csv", index=False)
    tr = pd.DataFrame(trajectory)
    tr.to_csv(out / "trajectory.csv", index=False)
    if len(tr) and tr.groupby("run").step.nunique().max() > 2:      # console: metric x step, per run
        for (mode, enc, k), t in tr[tr.metric.isin(["secs", "leak_gm", "f0_rmse_cents"])].groupby(
                ["ref_mode", "encoder", "metric"], sort=False):
            if enc not in ("F0", encoders[0]):
                continue
            f = FMT[dict((m, kd) for m, _, kd in SPK + F0M)[k]]
            steps = sorted(t.step.unique())
            print(f"\n{mode} {ec.ENC_NAME.get(enc, enc)} {k} by step (k):" + "".join(f"{s // 1000:>6}" for s in steps))
            for rn, g in t.groupby("run"):
                m = dict(zip(g.step, g["mean"]))
                print(f"  {rn:<8}" + " " * 22 + "".join(f"{f(m[s]):>6}" if s in m else "      " for s in steps))
    sl = pd.DataFrame(slopes)
    if len(sl) and sl.reading.nunique() > 2:                           # console: nested slope by reading
        print("\nnested slope per doubling of singers, by reading (ref20 where present):")
        for (enc, k), g in sl[(sl.family == "nested") & sl.metric.isin(["secs", "leak_gm"])
                              & (sl.ref_mode == sl.ref_mode.iloc[0])].groupby(["encoder", "metric"], sort=False):
            print(f"  {ec.ENC_NAME.get(enc, enc):<13}{k:<9}" + "  ".join(
                f"{r.reading}: {100 * r.slope:+.1f} [{100 * r.lo:+.1f},{100 * r.hi:+.1f}]" for r in g.itertuples()))
    print(f"wrote {len(points)} points, {len(slopes)} slopes, {len(tests)} paired tests, "
          f"{len(trajectory)} trajectory points to {out}")


if __name__ == "__main__":
    main()
