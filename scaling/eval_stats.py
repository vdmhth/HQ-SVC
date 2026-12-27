"""Statistics of the scaling study from ``per_pair.tsv`` (CPU; GUIDELINES 6.5, 9.1).

Statistics of the FreeSVC evaluation (``eval_common``): means with a 95 % cluster-bootstrap
CI over target singers (pairs sharing a target are not independent), paired differences
with a sign-flip test, Holm within each metric, least-squares slopes per doubling.

Every comparison is read at both points of every run (GUIDELINES 6.5): ``epoch_matched``
(E* epochs, main) and ``final`` (the last step); a conclusion needs the same order at both.
Which checkpoint stands for a run at a reading (``--main``, written to ``readings.json``):
``trunk``, its snapshot at that step (46-singer study; FreeSVC), or ``cooldown``, the end of the
cooldown branch that ``runs.json`` plans for that reading (``cooldowns``, 66-singer study). A run
without that branch is left out, never replaced by its trunk; trunk snapshots that were converted
too are read apart as ``trunk@epoch_matched`` and ``trunk@final``.
When more snapshots were converted (04_export ``rest``), the same families are also read at
every common step (``step025k`` ... ``step225k``: same compute) and at 1/4, 1/2, 3/4 of the
epoch-matched step (``em_x0.25`` ...: same number of epochs), and ``trajectory.csv`` holds
every checkpoint of every run (metric against training step).

  nested    N000 N010 N025 N050 N075 N100: curve, slope per doubling of training singers
            (3 ... 49, base singers included), each point vs N000
  fraction  F010 F025 F050 F075 + N100 (46 MultiSinger-EN singers): slope per doubling of hours
  singers   F0xx - N0xx at matched hours: effect of the number of singers
  seed      N010-s2 - N010, N100-s2 - N100: run-to-run variation (differences smaller than
            this are not interpreted). Named ``seed + singer draw`` where the two runs also have
            other training clips (N010-s2 of the 66-singer study draws other singers)
  steps     final - epoch_matched of each run (same data, more steps)
  release   the released checkpoint, as a reference point; each run - release

Two further branches, read when their checkpoints are present (own Holm families, so the
families above do not change):

  finetune  R000 R100 (+ -s2): fine-tuned from the release on the clips of N000 / N100.
            R100 - R000 (more singers, pretrained start; also as a slope per doubling), each
            R run - the from-scratch run on the same clips, (R100 - R000) - (N100 - N000) (does
            pretraining change the gain of the data), seeds, final - epoch_matched, each - release
  cooldown  branches ``<RUN>-cd<S>`` (LR decayed linearly to 0 from snapshot S, exported as
            ``<RUN>-cd<S>_stepXXXXXXX``): end - trunk snapshot S of each branch; at the reading
            the branch starts from (S = epoch_matched or final step of its run), the N010 -> N100
            gap before and after the cooldown (slope per doubling over the two runs, and the
            change of the gap), the seed difference after the cooldown

  primary   the two comparisons fixed before any score (own Holm family of two): N100 - N010 (more
            data) and the mean of F0xx - N0xx over 10, 25, 50, 75 % (more singers at the same
            hours). The first is given as soon as N010 and N100 are present, its p-value corrected
            for two comparisons from the start; the second needs all eight runs
  last      N100 - N075, the last quarter of the data (one test, no correction): in the 46-singer
            study 75 % scored above 100 %. Read it next to the seed difference N100-s2 - N100

Strata (column ``stratum``): ``balanced`` (the main reading: the mean over each target's pairs,
then over the targets of a gender, then of the two genders, so that the 22 female and 10 male
targets weigh the same; bootstrap within gender), ``all`` (pooled over pairs), the target singer's
gender (``tgt_F``, ``tgt_M``: the training data are mostly male, the PopBuTFy targets mostly
female) and, when several corpora
are read together (PopBuTFy + NUS-48E), each corpus, its balanced mean and corpus x target gender. The extra
readings (``step...``, ``em_x...``) and the trajectory are computed only within one corpus
(the snapshots were converted for PopBuTFy only): ``all``, ``tgt_F``, ``tgt_M`` when one
corpus is read, else ``<corpus>``, ``<corpus>:balanced`` and ``<corpus>:tgt_F|M``; every stratum is read at
``epoch_matched`` and ``final``.

    python -m scaling.eval_stats --per_pair .../eval/per_pair.tsv [more.tsv ...] --out .../eval/stats \
        [--ref_modes ref20,ref1] [--subset pair_ids.txt] [--strata all|gender|full]
"""
import argparse
import re
from pathlib import Path

import numpy as np

from scaling.common import SPLITS_DIR, read_json, write_json_atomic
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
FT_SEEDS = [("R000", "R000-s2"), ("R100", "R100-s2")]
FT_PAIRS = [("R000", "R100"), ("R000-s2", "R100-s2")]          # few -> many singers, pretrained start
CD_PAIRS = [("N010", "N100"), ("N010-s2", "N100-s2")]          # the two ends of the nested curve
CD_RE = re.compile(r"^(?P<base>.+)-cd(?P<S>\d+)_step(?P<step>\d+)$")
BALANCED = "balanced|"             # group = BALANCED + gender + "|" + corpus:singer in the balanced strata
tag = lambda r, s: f"{r}_step{s:07d}"


def summary(cl, pooled):
    """Mean, 95 % CI and sign-flip p of {target: values}: pooled over pairs, or balanced over target genders."""
    if not (cl and all(g.startswith(BALANCED) for g in cl)):
        lo, hi = ec.boot_ci(cl)
        return pooled, lo, hi, ec.signflip_p(cl)
    by = {}
    for g, v in cl.items():
        by.setdefault(g.split("|")[1], []).append(float(np.mean(v)))
    if len(by) < 2:                                # only one gender scored: there is no balanced mean
        return (float("nan"),) * 4
    by = [np.array(by[g]) for g in sorted(by)]
    rng = np.random.default_rng(ec.SEED)
    bs = np.mean([v[rng.integers(len(v), size=(ec.N_BOOT, len(v)))].mean(1) for v in by], axis=0)
    obs = float(np.mean([v.mean() for v in by]))
    fl = np.mean([(rng.choice([-1, 1], size=(10000, len(v))) * v).mean(1) for v in by], axis=0)
    p = float((np.sum(np.abs(fl) >= abs(obs) - 1e-12) + 1) / (len(fl) + 1))
    lo, hi = np.percentile(bs, [2.5, 97.5]) if min(map(len, by)) > 1 else (np.nan, np.nan)
    return obs, float(lo), float(hi), p


def seed_test(runs, a, b):
    same = runs[a].get("clips_sha256") == runs[b].get("clips_sha256") or "cooldowns" not in runs[a]
    return "seed" if same else "seed + singer draw"


def wide(d, metric, pts):
    w = d.pivot_table(index=["pair_id", "group"], columns="checkpoint", values=metric, dropna=False)
    return w.reindex(columns=pts)


def per_point(d, metric, pts):
    w = wide(d, metric, pts)
    g = w.index.get_level_values("group")
    out = []
    for pt in pts:
        cl = ec.clusters(w[pt].to_numpy(), g)
        mean, lo, hi, _ = summary(cl, float(np.nanmean(w[pt])))
        out.append(dict(checkpoint=pt, mean=mean, lo=lo, hi=hi,
                        n_pairs=int(w[pt].notna().sum()), n_targets=len(cl)))
    return out


def paired(d, metric, a, b):
    w = wide(d, metric, [a, b]).dropna()
    g = w.index.get_level_values("group")
    cl = ec.clusters((w[b] - w[a]).to_numpy(), g)
    delta, lo, hi, p = summary(cl, float((w[b] - w[a]).mean()))
    return dict(delta=delta, lo=lo, hi=hi, p=p, n=len(w), n_targets=len(cl))


def contrast(d, metric, weights):
    """Per pair: sum of weight x metric over the checkpoints (e.g. a difference of differences)."""
    cols = list(weights)
    w = wide(d, metric, cols).dropna()
    g = w.index.get_level_values("group")
    v = w.to_numpy() @ np.array([weights[c] for c in cols], dtype=float)
    cl = ec.clusters(v, g)
    delta, lo, hi, p = summary(cl, float(v.mean()) if len(v) else float("nan"))
    return dict(delta=delta, lo=lo, hi=hi, p=p, n=len(w), n_targets=len(cl))


def slope(d, metric, pts, x):
    """Per pair: least-squares slope of the metric on log2(x) over the points; then mean over pairs."""
    w = wide(d, metric, pts).dropna()
    g = w.index.get_level_values("group")
    lx = np.log2(np.asarray(x, dtype=float))
    xc = lx - lx.mean()
    cl = ec.clusters(w.to_numpy() @ xc / (xc @ xc), g)
    b, lo, hi, p = summary(cl, float(np.mean([v for vs in cl.values() for v in vs])) if cl else float("nan"))
    return dict(slope=b, lo=lo, hi=hi, p=p, n=len(w), n_targets=len(cl))


def analyse(d, k, reads, present, runs, tagd, points, slopes, tests):
    """Points, slopes and paired tests of one metric at every reading."""
    for reading, ck in reads.items():
        fam = [r for r in NESTED if ck.get(r) in present]
        pts = [ck[r] for r in fam]
        others = [ck[r] for r in runs if r not in NESTED and ck.get(r) in present]
        for r in per_point(d, k, pts + [c for c in ["release"] if c in present] + others):
            points.append(dict(tagd, reading=reading, **r))
        if len(fam) >= 3:
            sl = slope(d, k, pts, [runs[r]["n_singers"] for r in fam])
            slopes.append(dict(tagd, reading=reading, family="nested", x="training singers", runs=" ".join(fam), **sl))
        fr = [r for r in FRACTION if ck.get(r) in present]
        if len(fr) >= 3:
            sl = slope(d, k, [ck[r] for r in fr], [runs[r]["hours"] for r in fr])
            slopes.append(dict(tagd, reading=reading, family="fraction", x="training hours", runs=" ".join(fr), **sl))
        block = [dict(test=f"vs {fam[0]}", a=fam[0], b=r, **paired(d, k, ck[fam[0]], ck[r])) for r in fam[1:]]
        block += [dict(test="singers (same hours)", a=a, b=b, **paired(d, k, ck[a], ck[b]))
                  for a, b in SAME_HOURS if ck.get(a) in present and ck.get(b) in present]
        block += [dict(test=seed_test(runs, a, b), a=a, b=b, **paired(d, k, ck[a], ck[b]))
                  for a, b in SEEDS if ck.get(a) in present and ck.get(b) in present]
        add_holm(block, tests, dict(tagd, reading=reading))
        has = lambda *names: all(ck.get(r) in present for r in names)
        if has("N010", "N100"):
            block = [dict(test="primary: more data", a="N010", b="N100", **paired(d, k, ck["N010"], ck["N100"]))]
            if has(*(r for ab in SAME_HOURS for r in ab)):
                block.append(dict(test="primary: more singers (same hours)", a=" ".join(n for n, _ in SAME_HOURS),
                                  b=" ".join(f for _, f in SAME_HOURS),
                                  **contrast(d, k, {ck[r]: w / len(SAME_HOURS) for n, f in SAME_HOURS
                                                    for r, w in ((f, 1), (n, -1))})))
                add_holm(block, tests, dict(tagd, reading=reading))
            else:                                # the second one is still to come: correct for both already
                tests.append(dict(tagd, reading=reading, **block[0], p_holm=min(1.0, 2 * block[0]["p"])))
        if has("N075", "N100"):
            add_holm([dict(test="last: 100 % vs 75 %", a="N075", b="N100", **paired(d, k, ck["N075"], ck["N100"]))],
                     tests, dict(tagd, reading=reading))
        if "release" in present:                 # each run against the released checkpoint (own Holm family)
            add_holm([dict(test="vs release", a="release", b=r, **paired(d, k, "release", ck[r]))
                      for r in runs if not runs[r].get("init") and ck.get(r) in present], tests,
                     dict(tagd, reading=reading))
    if "epoch_matched" in reads and "final" in reads:
        em, fi = reads["epoch_matched"], reads["final"]
        add_holm([dict(test="steps (final - epoch_matched)", a=r, b=r, **paired(d, k, em[r], fi[r]))
                  for r in runs if not runs[r].get("init") and em[r] != fi[r] and em[r] in present
                  and fi[r] in present], tests, dict(tagd, reading="both"))


def analyse_finetune(d, k, reads, present, runs, tagd, slopes, tests):
    """Runs fine-tuned from the release (R*): one Holm family per reading."""
    for reading in ("epoch_matched", "final"):
        ck = reads[reading]
        has = lambda *rs: all(ck.get(r) in present for r in rs)
        block = []
        for a, b in FT_PAIRS:
            if has(a, b):
                block.append(dict(test="finetune: more singers", a=a, b=b, **paired(d, k, ck[a], ck[b])))
                sl = slope(d, k, [ck[a], ck[b]], [runs[a]["n_singers"], runs[b]["n_singers"]])
                slopes.append(dict(tagd, reading=reading, family="finetune", x="training singers",
                                   runs=f"{a} {b}", **sl))
        for r in runs:
            base = runs[r].get("base_run")
            if runs[r].get("init") and base and has(r, base):
                block.append(dict(test="finetune - scratch (same clips)", a=base, b=r, **paired(d, k, ck[base], ck[r])))
        if has("R000", "R100", "N000", "N100"):
            block.append(dict(test="gain of the data: finetune - scratch", a="N000 N100", b="R000 R100",
                              **contrast(d, k, {ck["R100"]: 1, ck["R000"]: -1, ck["N100"]: -1, ck["N000"]: 1})))
        block += [dict(test="seed", a=a, b=b, **paired(d, k, ck[a], ck[b])) for a, b in FT_SEEDS if has(a, b)]
        if "release" in present:
            block += [dict(test="vs release", a="release", b=r, **paired(d, k, "release", ck[r]))
                      for r in runs if runs[r].get("init") and has(r)]
        if block:
            add_holm(block, tests, dict(tagd, reading=f"finetune@{reading}"))
    em, fi = reads["epoch_matched"], reads["final"]
    block = [dict(test="finetune: steps (final - epoch_matched)", a=r, b=r, **paired(d, k, em[r], fi[r]))
             for r in runs if runs[r].get("init") and em[r] != fi[r] and em[r] in present and fi[r] in present]
    if block:
        add_holm(block, tests, dict(tagd, reading="finetune@both"))


def cooldown_branches(checkpoints, runs):
    """Cooldown branches found among the checkpoints: name -> base run, start step, steps, trunk, end."""
    found = {}
    for c in checkpoints:
        m = CD_RE.match(str(c))
        if m and m["base"] in runs:
            b = found.setdefault(f"{m['base']}-cd{int(m['S'])}", dict(base=m["base"], S=int(m["S"]), steps=set()))
            b["steps"].add(int(m["step"]))
    out = {}
    for name, b in sorted(found.items()):
        r = runs[b["base"]]
        if "cooldowns" in r:                 # planned branches: start, length and reading from runs.json
            plan = [(schedule, p) for schedule, ps in r["cooldowns"].items() for p in ps if p["from_step"] == b["S"]]
            assert len(plan) == 1, f"{name}: {len(plan)} planned branches start at {b['S']}"
            schedule, p = plan[0]
            assert max(b["steps"]) <= b["S"] + p["steps"], f"{name}: longer than planned ({p['steps']} updates)"
            out[name] = dict(name=name, base=b["base"], S=b["S"], steps=sorted(b["steps"]), trunk=tag(b["base"], b["S"]),
                             end=tag(name, b["S"] + p["steps"]), at=p["readings"], schedule=schedule)
            continue
        out[name] = dict(name=name, base=b["base"], S=b["S"], steps=sorted(b["steps"]), trunk=tag(b["base"], b["S"]),
                         end=tag(name, max(b["steps"])),
                         at=[x for x, s in (("epoch_matched", r["epoch_matched_step"]), ("final", r["steps"]))
                             if s == b["S"]])
    return out


def cooldown_readings(branches):
    """Reading -> run -> end of its branch, and the same for the trunk snapshots the branches start from."""
    schedules = {b["schedule"] for b in branches.values()}
    if len(schedules) != 1:
        raise SystemExit(f"checkpoints of several cooldown schedules {sorted(schedules)}: score one schedule at a time")
    at = {x: [b for b in branches.values() if x in b["at"]] for x in ("epoch_matched", "final")}
    ends = {x: {b["base"]: b["end"] for b in bs} for x, bs in at.items()}
    return ends, {f"trunk@{x}": {b["base"]: b["trunk"] for b in bs} for x, bs in at.items()}


def analyse_cooldown(d, k, main, branches, present, runs, tagd, points, slopes, tests):
    """Cooldown branches: each branch end vs its trunk; the N010 -> N100 gap before / after."""
    cks = [tag(n, s) for n, b in branches.items() for s in b["steps"] if tag(n, s) in present]
    if not cks:
        return
    for r in per_point(d, k, cks):
        points.append(dict(tagd, reading="cooldown", **r))
    block = [dict(test="cooldown (end - trunk)", a=b["base"], b=n, **paired(d, k, b["trunk"], b["end"]))
             for n, b in branches.items() if b["trunk"] in present and b["end"] in present]
    if block:
        add_holm(block, tests, dict(tagd, reading="cooldown"))
    for reading in ("epoch_matched", "final"):
        before = {b["base"]: b["trunk"] for b in branches.values() if reading in b["at"]}
        after = {b["base"]: b["end"] for b in branches.values() if reading in b["at"] and b["end"] in present}
        block = []
        for a, b in CD_PAIRS:
            if not (a in after and b in after and before.get(a) in present and before.get(b) in present):
                continue
            x = [runs[a]["n_singers"], runs[b]["n_singers"]]
            for when, ck in (("before", before), ("after", after)):
                sl = slope(d, k, [ck[a], ck[b]], x)
                slopes.append(dict(tagd, reading=f"cooldown@{reading}", family=f"cooldown {when}",
                                   x="training singers", runs=f"{a} {b}", **sl))
            block.append(dict(test="cooldown: change of the gap", a=f"{a} {b}", b=f"{a} {b} cooled",
                              **contrast(d, k, {after[b]: 1, after[a]: -1, before[b]: -1, before[a]: 1})))
        name = lambda r: after[r].rsplit("_step", 1)[0]
        # with the branch ends as the main reading this difference is already in its ``seed`` tests
        block += [] if main == "cooldown" else [dict(test="seed after cooldown", a=name(a), b=name(b), **paired(d, k, after[a], after[b]))
                  for a, b in SEEDS if a in after and b in after]
        if block:
            add_holm(block, tests, dict(tagd, reading=f"cooldown@{reading}"))


def add_holm(block, tests, tagd):
    for t_, ph in zip(block, ec.holm([t_["p"] for t_ in block])):
        tests.append(dict(tagd, **t_, p_holm=ph))


def console_curve(points, slopes, tagd, reads, present, lab, f):
    for reading in ("epoch_matched", "final"):
        ck = reads[reading]
        fam = [r for r in NESTED if ck.get(r) in present]
        if not fam:
            continue
        pp = {p_["checkpoint"]: p_ for p_ in points if p_["reading"] == reading
              and all(p_[x] == tagd[x] for x in tagd)}
        sl = next((s for s in slopes if s["reading"] == reading and s["family"] == "nested"
                   and all(s[x] == tagd[x] for x in tagd)), None)
        print(f"{tagd['stratum']:<9}{tagd['ref_mode']:<6}{reading:<14}{ec.ENC_NAME.get(tagd['encoder'], tagd['encoder']):<13}{lab:<32}"
              + "".join(f"{f(pp[ck[r]]['mean']):>8}" for r in fam)
              + (f"   slope {f(sl['slope'])} [{f(sl['lo'])}, {f(sl['hi'])}]" if sl else ""))


def console_strata(points, encoder, names):
    """SECS / leak / idg at epoch_matched per stratum (ref20 if present)."""
    import pandas as pd
    P = pd.DataFrame(points)
    if P.empty or P.stratum.nunique() < 2:
        return
    mode = "ref20" if (P.ref_mode == "ref20").any() else P.ref_mode.iloc[0]
    P = P[(P.ref_mode == mode) & (P.encoder == encoder) & (P.reading == "epoch_matched")]
    print(f"\n{mode} {ec.ENC_NAME.get(encoder, encoder)} at epoch_matched, by stratum (mean, %):")
    for k in ("secs", "leak_gm", "idg"):
        Q = P[P.metric == k]
        if Q.empty:
            continue
        run_of = lambda c: "release" if c == "release" else c.rsplit("_step", 1)[0]
        order = ["release"] + [r for r in names if (Q.checkpoint.map(run_of) == r).any()]
        print(f"  {k:<8}{'stratum':<20}{'targets':>8}" + "".join(f"{r:>9}" for r in order))
        for st, g in Q.groupby("stratum", sort=False):
            m = {run_of(c): v for c, v in zip(g.checkpoint, g["mean"])}
            print(f"  {'':<8}{st:<20}{int(g.n_targets.max()):>8}"
                  + "".join(f"{100 * m[r]:>9.1f}" if r in m else f"{'':>9}" for r in order))


def console_primary(tests, encoder):
    """The primary comparisons and the last quarter of the data on SECS, balanced over target genders (pooled with --strata all)."""
    P = [t for t in tests if t["test"].startswith(("primary", "last")) and t["encoder"] == encoder and t["metric"] == "secs"]
    main = [t for t in P if t["stratum"] == "balanced"] or [t for t in P if t["stratum"] == "all"]
    if main:
        print(f"\nprimary comparisons, {ec.ENC_NAME.get(encoder, encoder)} SECS (%), stratum {main[0]['stratum']}:")
    for t in main:
        print(f"  {t['ref_mode']:<6}{t['reading']:<15}{t['test']:<38}{100 * t['delta']:+6.1f} "
              f"[{100 * t['lo']:+.1f}, {100 * t['hi']:+.1f}]  p_holm {t['p_holm']:.3f}")


def console_branches(tests, slopes, encoder):
    """Fine-tune and cooldown tests and slopes on SECS (first stratum, ref20 if present)."""
    import pandas as pd
    T, S = pd.DataFrame(tests), pd.DataFrame(slopes)
    if T.empty:
        return
    T = T[T.reading.str.startswith(("finetune", "cooldown"))]
    if T.empty:
        return
    st = T.stratum.iloc[0]
    mode = "ref20" if (T.ref_mode == "ref20").any() else T.ref_mode.iloc[0]
    sel = lambda X: X[(X.stratum == st) & (X.ref_mode == mode) & (X.encoder == encoder) & (X.metric == "secs")]
    print(f"\nfine-tune / cooldown, {mode} {ec.ENC_NAME.get(encoder, encoder)} SECS (%), stratum {st}:")
    for r in sel(T).itertuples():
        print(f"  {r.reading:<24}{r.test:<38}{r.a:>16} -> {r.b:<20}{100 * r.delta:+6.1f} "
              f"[{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]  p_holm {r.p_holm:.3f}")
    S = sel(S[S.family.str.startswith(("finetune", "cooldown"))]) if len(S) else S
    for r in S.itertuples():
        print(f"  {r.reading:<24}slope {r.family:<32}{r.runs:>16}   {100 * r.slope:+6.1f} "
              f"[{100 * r.lo:+.1f}, {100 * r.hi:+.1f}] per doubling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_pair", required=True, nargs="+")
    ap.add_argument("--runs_json", default=str(SPLITS_DIR / "runs.json"))
    ap.add_argument("--ref_modes", default="ref20,ref1")
    ap.add_argument("--subset", default=None, help="file with one pair_id per line: score only these pairs")
    ap.add_argument("--main", default="auto", choices=["auto", "trunk", "cooldown"],
                    help="checkpoints of the readings epoch_matched and final (auto: cooldown when runs.json "
                         "plans cooldowns and branch checkpoints are present)")
    ap.add_argument("--strata", default="full", choices=["all", "gender", "full"],
                    help="all: pooled only; gender: + target gender; full: + corpus and corpus x gender")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd
    df = pd.concat([pd.read_csv(p, sep="\t") for p in args.per_pair if Path(p).stat().st_size],  # empty: no rows
                   ignore_index=True)
    n0 = len(df)                                # the same conversion in several files: the first file wins
    df = df.drop_duplicates(["corpus", "checkpoint", "ref_mode", "pair_id"], keep="first")
    print(f"{n0} rows from {len(args.per_pair)} file(s), {n0 - len(df)} duplicates dropped, "
          f"{df.checkpoint.nunique()} checkpoints, corpora {sorted(df.corpus.unique())}")
    if args.subset:
        keep = {l.strip() for l in Path(args.subset).read_text(encoding="utf-8").splitlines() if l.strip()}
        df = df[df.pair_id.isin(keep)]
        print(f"subset: {df.pair_id.nunique()} pairs of {len(keep)} listed")
    df["group"] = df["corpus"] + ":" + df["target_singer"]          # bootstrap clusters = target singers
    df["tgt_gender"] = df["condition"].str.split("->").str[1]
    strata = [("all", None)]
    if args.strata != "all":
        strata += [("balanced", None)]
        strata += [(f"tgt_{g}", df.tgt_gender == g) for g in ("F", "M") if (df.tgt_gender == g).any()]
    corpora = sorted(df.corpus.unique())
    if args.strata == "full" and len(corpora) > 1:
        strata += [(c, df.corpus == c) for c in corpora]
        strata += [(f"{c}:balanced", df.corpus == c) for c in corpora]
        strata += [(f"{c}:tgt_{g}", (df.corpus == c) & (df.tgt_gender == g)) for c in corpora for g in ("F", "M")
                   if ((df.corpus == c) & (df.tgt_gender == g)).any()]
    print("strata:", ", ".join(f"{n} ({(df if m is None else df[m]).group.nunique()} targets)" for n, m in strata))
    encoders = [c[len("secs_raw_"):] for c in df.columns if c.startswith("secs_raw_")]
    # HT1 (model comparison) shares runs.json with the scaling runs but is not part of this study
    runs = {r: v for r, v in read_json(args.runs_json)["runs"].items() if not r.startswith("HT1")}
    scratch = {r: v for r, v in runs.items() if not v.get("init")}     # the extra readings: from-scratch runs
    READ = {"epoch_matched": {r: tag(r, v["epoch_matched_step"]) for r, v in runs.items()},
            "final": {r: tag(r, v["steps"]) for r, v in runs.items()}}
    final = {v["steps"] for v in scratch.values()}
    common = sorted(set.intersection(*(set(v["snapshot_steps"]) for v in scratch.values())) - final)
    extra = {f"step{s // 1000:03d}k": {r: tag(r, s) for r in scratch} for s in common if s % 1000 == 0}
    for frac in (0.25, 0.5, 0.75):
        extra[f"em_x{frac}"] = {r: tag(r, round(v["epoch_matched_step"] * frac)) for r, v in scratch.items()}
    all_present = set(df.checkpoint)
    branches = cooldown_branches(all_present, runs)
    planned = bool(branches) and all("schedule" in b for b in branches.values())
    assert args.main != "cooldown" or planned, "--main cooldown needs branch checkpoints and their plan in runs.json"
    main_reading = "cooldown" if planned and args.main != "trunk" else "trunk"
    if main_reading == "cooldown":
        ends, trunks = cooldown_readings(branches)
        READ = {x: {r: ends[x].get(r) for r in runs} for x in ends}
        READ.update({x: v for x, v in trunks.items() if set(v.values()) & all_present})
        for x, v in ends.items():
            print(f"{x}: cooldown ends of", ", ".join(r for r in runs if v.get(r) in all_present) or "no run")
    if branches:
        print("cooldown branches:", ", ".join(f"{n} (from {b['S']}, steps {b['steps']}, reading {'/'.join(b['at'])})"
                                              for n, b in branches.items()))
    if any(v.get("init") for r, v in runs.items() if tag(r, v["steps"]) in all_present):
        print("fine-tuned runs:", ", ".join(r for r, v in runs.items() if v.get("init")
                                             and {tag(r, s) for s in v["snapshot_steps"]} & all_present))
    READ.update({k: v for k, v in extra.items() if set(v.values()) & all_present})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out / "readings.json", dict(main=main_reading, readings={k: READ[k] for k in ("epoch_matched", "final")}))

    # one long table: metric columns per encoder become (encoder, metric) blocks; F0 metrics once
    blocks = [(e, {m: f"{m}_{e}" for m, _, _ in SPK}, SPK) for e in encoders] + [("F0", {m: m for m, _, _ in F0M}, F0M)]
    points, slopes, tests, trajectory = [], [], [], []
    run_of = {tag(r, st): (r, st) for r, v in runs.items() for st in v["snapshot_steps"]}
    info = dict(runs)                    # cooldown branches in the trajectory: the base run's x values
    for n, b in branches.items():
        info[n] = runs[b["base"]]
        run_of.update({tag(n, st): (n, st) for st in b["steps"]})
    for stratum, mask in strata:
        ds = df if mask is None else df[mask]
        if stratum.endswith("balanced"):
            ds = ds.assign(group=BALANCED + ds.tgt_gender + "|" + ds.group)
        one_corpus = ds.corpus.nunique() == 1           # steps / trajectory only within one corpus
        reads = READ if one_corpus else {k: v for k, v in READ.items()
                                          if k in ("epoch_matched", "final") or k.startswith("trunk@")}
        for mode in args.ref_modes.split(","):
            dm = ds[ds.ref_mode == mode]
            if dm.empty:
                continue
            present = set(dm.checkpoint)
            for enc, colmap, mets in blocks:
                d = dm.rename(columns={v: k for k, v in colmap.items()})
                for k, lab, kind in mets:
                    if k not in d or d[k].isna().all():
                        continue
                    tagd = dict(stratum=stratum, ref_mode=mode, encoder=enc, metric=k)
                    analyse(d, k, reads, present, runs, tagd, points, slopes, tests)
                    analyse_finetune(d, k, reads, present, runs, tagd, slopes, tests)
                    analyse_cooldown(d, k, main_reading, branches, present, runs, tagd, points, slopes, tests)
                    if one_corpus:                   # every checkpoint of every run, against its step
                        cks = sorted((c for c in present if c in run_of), key=lambda c: run_of[c])
                        for r_ in per_point(d, k, cks):
                            rn, st = run_of[r_["checkpoint"]]
                            trajectory.append(dict(tagd, run=rn, step=st,
                                                   x_epoch_matched=round(st / info[rn]["epoch_matched_step"], 4),
                                                   n_singers=info[rn]["n_singers"], hours=info[rn]["hours"], **r_))
                    if stratum in ("all", "balanced"):
                        console_curve(points, slopes, tagd, reads, present, lab, FMT[kind])
    pd.DataFrame(points).to_csv(out / "points.csv", index=False)
    pd.DataFrame(slopes).to_csv(out / "slopes.csv", index=False)
    pd.DataFrame(tests).to_csv(out / "paired.csv", index=False)
    tr = pd.DataFrame(trajectory)
    tr.to_csv(out / "trajectory.csv", index=False)
    console_strata(points, encoders[0] if encoders else "F0", list(runs) + list(branches))
    console_primary(tests, encoders[0] if encoders else "F0")
    tr = tr[tr.stratum == tr.stratum.iloc[0]] if len(tr) else tr     # all, or the first corpus
    kinds = [("from scratch", lambda r: r in scratch), ("fine-tuned from the release", lambda r: r in runs and r not in scratch),
             ("cooldown branches", lambda r: r in branches)]
    for kind, is_kind in kinds:                                     # console: metric x step, per run
        tk = tr[tr.run.map(is_kind)] if len(tr) else tr
        if not len(tk) or tk.groupby("run").step.nunique().max() <= 2 and kind == "from scratch":
            continue
        for (mode, enc, k), t in tk[tk.metric.isin(["secs", "leak_gm", "f0_rmse_cents"])].groupby(
                ["ref_mode", "encoder", "metric"], sort=False):
            if enc not in ("F0", encoders[0]):
                continue
            f = FMT[dict((m, kd) for m, _, kd in SPK + F0M)[k]]
            steps = sorted(t.step.unique())
            unit = 100 if kind != "from scratch" else 1000
            print(f"\n{mode} {ec.ENC_NAME.get(enc, enc)} {k} by step ({kind}, x{unit}):"
                  + "".join(f"{s // unit:>6}" for s in steps))
            for rn, g in t.groupby("run"):
                m = dict(zip(g.step, g["mean"]))
                print(f"  {rn:<16}" + " " * 14 + "".join(f"{f(m[s]):>6}" if s in m else "      " for s in steps))
    console_branches(tests, slopes, encoders[0] if encoders else "F0")
    sl = pd.DataFrame(slopes)
    sl = sl[sl.stratum == (tr.stratum.iloc[0] if len(tr) else "all")] if len(sl) else sl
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
