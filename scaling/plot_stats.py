"""Figures of the scaling study from the output of ``eval_stats`` (CPU).

    python -m scaling.plot_stats --stats .../eval/stats [--out .../eval/stats/figures] \
        [--encoder redimnet] [--ref_mode ref20] [--reading epoch_matched]

Writes PNG (200 dpi) and PDF; ``scaling`` and ``trajectory`` for the pooled stratum and again
for the gender-balanced mean (``scaling_balanced``: the main figure) and per set
(``scaling_popbutfy``, ...) when several sets were read together:

  scaling      metric against training singers (nested runs) and hours (F runs + N100), at the
               epoch-matched and final checkpoints, 95 % CI; seeds as open markers; the
               released checkpoint as a dashed line. The checkpoints are those of ``readings.json``
               (cooldown ends in the 66-singer study)
  trajectory   metric against training step for every run (needs the extra snapshots), one
               panel per family; the ring is the epoch-matched snapshot (CIs in trajectory.csv)
  gender       metric per run for female and male targets (and per corpus when PopBuTFy and
               NUS-48E are read together), 95 % CI
  finetune     runs fine-tuned from the release (R000, R100, + -s2): metric against fine-tuning
               step, and release / N000 / R000 / N100 / R100 side by side (if R checkpoints present)
  cooldown     cooldown branches ``<RUN>-cd<S>``: trunk snapshot S, middle and end of the branch
               (if present); the branch ends also appear as diamonds in ``scaling``

Means and CIs are the ones of ``points.csv`` / ``trajectory.csv`` (cluster bootstrap over target
singers); nothing is recomputed here.
"""
import argparse
import re
from pathlib import Path

import numpy as np

from scaling.common import SPLITS_DIR, read_json

NESTED = ["N000", "N010", "N025", "N050", "N075", "N100"]
FRACTION = ["F010", "F025", "F050", "F075", "N100"]
SEEDS = {"N010-s2": "N010", "N100-s2": "N100"}
FT = ["R000", "R100"]
FT_SEEDS = {"R000-s2": "R000", "R100-s2": "R100"}
CD_RE = re.compile(r"^(?P<base>.+)-cd(?P<S>\d+)_step(?P<step>\d+)$")
tag = lambda r, s: f"{r}_step{s:07d}"
METRICS = [("secs", "Target SECS (norm., %)", True), ("leak_gm", "Source leak (gender-matched, %)", True),
           ("idg", "Same-gender ID accuracy (%)", True), ("f0_rmse_cents", "F0 RMSE (cents)", False)]
# reference palette (dataviz skill, light): categorical slots 1-2, ordinal blue ramp from step 250
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e5e5e5", "#666666"
MARKERS = ["o", "s", "^", "D", "v", "P"]           # identity beside the ordinal color


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": TEXT, "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 100,
        "lines.linewidth": 1.6, "lines.markersize": 5.5, "pdf.fonttype": 42})
    return plt


def ramp(n):
    """n ordinal steps of the blue ramp, light to dark (more data = darker)."""
    idx = np.linspace(0, len(RAMP) - 1, n).round().astype(int)
    return [RAMP[i] for i in idx]


def enc_of(metric, encoder):
    return "F0" if metric.startswith("f0") or metric in ("fpc", "gross_err", "vuv_err") else encoder


def scale(metric, pct):
    return 100.0 if pct else 1.0


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    print("wrote", out / f"{name}.png")


def release_line(ax, P, metric, k, reading):
    r = P[(P.metric == metric) & (P.checkpoint == "release") & (P.reading == reading)]
    if len(r):
        v = float(r["mean"].iloc[0]) * k
        ax.axhline(v, color=REF, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate("release", (0, v), xycoords=("axes fraction", "data"), xytext=(3, 2),
                    textcoords="offset points", ha="left", va="bottom", color=TEXT2, fontsize=7.5)


def main_checkpoints(st, runs):
    """Reading -> run -> checkpoint, as eval_stats read them; second value: "trunk" or "cooldown"."""
    if (st / "readings.json").exists():
        r = read_json(st / "readings.json")
        return r["readings"], r["main"]
    return {"epoch_matched": {r: tag(r, v["epoch_matched_step"]) for r, v in runs.items()},
            "final": {r: tag(r, v["steps"]) for r, v in runs.items()}}, "trunk"


def cooldown_branches(P, runs):
    """name -> base run, start step S, steps, readings it starts from (as in eval_stats)."""
    found = {}
    for c in P.checkpoint.unique():
        m = CD_RE.match(str(c))
        if m and m["base"] in runs:
            b = found.setdefault(f"{m['base']}-cd{int(m['S'])}", dict(base=m["base"], S=int(m["S"]), steps=set()))
            b["steps"].add(int(m["step"]))
    for n, b in found.items():
        r = runs[b["base"]]
        b["steps"], b["trunk"] = sorted(b["steps"]), tag(b["base"], b["S"])
        planned = [p for ps in r.get("cooldowns", {}).values() for p in ps if p["from_step"] == b["S"]]
        b["at"] = planned[0]["readings"] if planned else \
            [x for x, s in (("epoch_matched", r["epoch_matched_step"]), ("final", r["steps"])) if s == b["S"]]
    return dict(sorted(found.items()))


def point(R, c, k):
    return (R.at[c, "mean"] * k, R.at[c, "lo"] * k, R.at[c, "hi"] * k) if c in R.index else None


def fig_scaling(plt, P, runs, ck, main_reading, out, encoder, mode, name="scaling"):
    br = cooldown_branches(P, runs) if main_reading == "trunk" else {}      # else the lines are the branch ends
    last = {int(c.rsplit("_step", 1)[1]) for c in ck["final"].values() if c}
    final_label = "final" + (f" ({last.pop() // 1000}k)" if len(last) == 1 else "")
    fams = [("nested", NESTED, "n_singers", "Training singers (log scale)"),
            ("fraction", FRACTION, "hours", "Training hours (log scale)")]
    fig, axes = plt.subplots(2, len(METRICS), figsize=(11.5, 5.6), squeeze=False)
    for i, (fam, members, xkey, xlab) in enumerate(fams):
        for j, (m, lab, pct) in enumerate(METRICS):
            ax, k = axes[i][j], scale(m, pct)
            Q = P[(P.metric == m) & (P.encoder == enc_of(m, encoder))]
            for reading, color, dx in (("epoch_matched", BLUE, -0.03), ("final", ORANGE, 0.03)):
                R = Q[Q.reading == reading].set_index("checkpoint")
                xs, ys, lo, hi = [], [], [], []
                for r in members:
                    c = ck[reading].get(r)
                    if c in R.index:
                        xs.append(runs[r][xkey] * 2 ** dx)
                        ys.append(R.at[c, "mean"] * k)
                        lo.append(R.at[c, "lo"] * k)
                        hi.append(R.at[c, "hi"] * k)
                if xs:
                    ys, lo, hi = map(np.array, (ys, lo, hi))
                    ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=color, marker="o", ms=5.5, lw=1.6,
                                elinewidth=1.0, capsize=0, zorder=3,
                                label={"epoch_matched": "epoch-matched", "final": final_label}[reading])
                for s, parent in SEEDS.items():          # second seed: open marker at the parent's x
                    c = ck[reading].get(s)
                    if parent in members and c in R.index:
                        ax.plot(runs[parent][xkey] * 2 ** dx, R.at[c, "mean"] * k, marker="o", ms=5.5,
                                mfc="white", mec=color, mew=1.4, ls="none", zorder=4)
                if fam == "nested":                      # end of the LR cooldown branch started here
                    C = Q[Q.reading == "cooldown"].set_index("checkpoint")
                    for n, b in br.items():
                        parent = SEEDS.get(b["base"], b["base"])
                        v = point(C, tag(n, b["steps"][-1]), k)
                        if reading in b["at"] and parent in members and v:
                            ax.plot(runs[parent][xkey] * 2 ** dx, v[0], marker="D", ms=5,
                                    mfc="white" if b["base"] in SEEDS else color, mec=color, mew=1.2,
                                    ls="none", zorder=5)
            release_line(ax, Q, m, k, "epoch_matched")
            ax.set_xscale("log", base=2)
            xt = [runs[r][xkey] for r in members]
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{x:.0f}" for x in xt])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(lab, loc="left")
            if j == 0:
                ax.set_ylabel({"nested": "Nested runs N000-N100", "fraction": "F runs + N100"}[fam])
            ax.set_xlabel(xlab)
    h, l = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], marker="o", mfc="white", mec=TEXT2, ls="none", ms=5.5))
    l.append("second seed")
    if br:
        h.append(Line2D([], [], marker="D", color=TEXT2, ls="none", ms=5))
        l.append("after LR cooldown")
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.03))
    avg = "gender-balanced mean" if "balanced" in mode else "mean over pairs"
    fig.suptitle(f"{mode}, {encoder} - {avg}, 95% CI over target singers", x=0.01, ha="left",
                 y=1.07, fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def fig_trajectory(plt, T, P, runs, out, encoder, mode, name="trajectory"):
    T = T[T.run.isin(NESTED + FRACTION + list(SEEDS))] if len(T) else T
    if T.empty or T.groupby("run").step.nunique().max() <= 2:
        print(f"{name}: no extra snapshots (two steps per run at most): skipped")
        return
    fams = [("Nested runs (more singers = darker)", NESTED), ("F runs + N100 (more hours = darker)", FRACTION)]
    fig, axes = plt.subplots(len(METRICS), 2, figsize=(10.5, 11.5), sharex=True, squeeze=False)
    for j, (title, members) in enumerate(fams):
        colors = dict(zip(members, ramp(len(members))))
        marks = dict(zip(members, MARKERS))
        for i, (m, lab, pct) in enumerate(METRICS):
            ax, k = axes[i][j], scale(m, pct)
            Q = T[(T.metric == m) & (T.encoder == enc_of(m, encoder))]
            for r in members + [s for s, p in SEEDS.items() if p in members]:
                g = Q[Q.run == r].sort_values("step")
                if g.empty:
                    continue
                base = SEEDS.get(r, r)
                c, mk = colors[base], marks[base]
                seed2 = r in SEEDS
                ax.plot(g.step / 1000, g["mean"] * k, color=c, ls=(0, (3, 2)) if seed2 else "-", lw=1.5,
                        marker=mk, ms=3.8, mfc="white" if seed2 else c, mec=c, mew=1.0, zorder=3,
                        label=r if i == 0 else None)
                em = runs[r]["epoch_matched_step"]
                e = g[g.step == em]
                if len(e):                       # ring around the epoch-matched snapshot
                    ax.plot(em / 1000, float(e["mean"].iloc[0]) * k, "o", ms=10, mfc="none", mec=c, mew=1.4,
                            zorder=4)
            release_line(ax, P[P.encoder == enc_of(m, encoder)], m, k, "epoch_matched")
            ax.set_xlim(0, 260)
            if i == 0:
                ax.set_title(title, loc="left", pad=28)
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7.5, handlelength=2.6,
                          columnspacing=1.0, borderaxespad=0.3)
            if j == 0:
                ax.set_ylabel(lab)
            if i == len(METRICS) - 1:
                ax.set_xlabel("Training step (k)")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=TEXT2, marker="o", ms=10, mfc="none", mew=1.4, ls="none"),
                Line2D([], [], color=REF, lw=1.0, ls=(0, (4, 3)))],
               ["epoch-matched snapshot", "release"], loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle(f"{mode}, {encoder} - mean over pairs (CIs: scaling figure / trajectory.csv); "
                 "dashed, open markers: second seed", x=0.01, ha="left", y=1.02, fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def fig_gender(plt, P, runs, ck, out, encoder, mode, reading):
    S = P[P.stratum.str.contains("tgt_")]
    if S.empty:
        print("gender: no target-gender strata in points.csv (eval_stats --strata all?): skipped")
        return
    groups = sorted({s.rsplit("tgt_", 1)[0] for s in S.stratum.unique()}, key=lambda g: (g != "", g))
    order = ["release"] + [r for r in NESTED + list(SEEDS) + FRACTION[:-1] if r in runs]
    order = [r for r in order if r == "release" or ck[reading].get(r) in set(S.checkpoint)]
    tag = lambda r: "release" if r == "release" else ck[reading][r]
    mets = METRICS[:3]
    fig, axes = plt.subplots(len(groups), len(mets), figsize=(12, 3.1 * len(groups) + 0.4), squeeze=False)
    for i, g in enumerate(groups):
        nt = {sx: int(S[S.stratum == f"{g}tgt_{sx}"].n_targets.max()) for sx in "FM"
              if (S.stratum == f"{g}tgt_{sx}").any()}
        row = {"": "all sets" if len(groups) > 1 else "all targets"}.get(g, g.rstrip(":"))
        for j, (m, lab, pct) in enumerate(mets):
            ax, k = axes[i][j], scale(m, pct)
            for sx, color, dx, name in (("F", BLUE, -0.17, "female targets"), ("M", ORANGE, 0.17, "male targets")):
                R = S[(S.stratum == f"{g}tgt_{sx}") & (S.metric == m) & (S.encoder == encoder)
                      & (S.reading == reading)].set_index("checkpoint")
                xs, ys, lo, hi = [], [], [], []
                for q, r in enumerate(order):
                    c = tag(r)
                    if c in R.index:
                        xs.append(q + dx)
                        ys.append(R.at[c, "mean"] * k)
                        lo.append(R.at[c, "lo"] * k)
                        hi.append(R.at[c, "hi"] * k)
                if xs:
                    ys, lo, hi = map(np.array, (ys, lo, hi))
                    ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=color, marker="o", ms=5, ls="none",
                                elinewidth=1.0, capsize=0, label=name, zorder=3)
            ax.axvline(0.5, color=GRID, lw=1.0)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=60, ha="right")
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(lab, loc="left")
            if j == 0:
                ax.set_ylabel(f"{row}\n({nt.get('F', 0)} F / {nt.get('M', 0)} M targets)")
    h, l = [], []
    for ax in axes[0]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0 + 0.06 / len(groups)))
    fig.suptitle(f"{mode}, {encoder}, {reading} - 95% CI over target singers", x=0.01, ha="left", fontsize=8,
                 color=TEXT2, y=1.0 + 0.06 / len(groups))
    fig.tight_layout()
    save(fig, out, "gender")
    plt.close(fig)


def fig_finetune(plt, T, P, runs, out, encoder, mode, reading, name="finetune"):
    ck = lambda r: "release" if r == "release" else tag(r, runs[r]["epoch_matched_step" if reading == "epoch_matched" else "steps"])
    have = [r for r in FT + list(FT_SEEDS) if r in runs and ck(r) in set(P.checkpoint)]
    if not have:
        print(f"{name}: no fine-tuned checkpoints in points.csv: skipped")
        return
    Tf = T[T.run.isin(FT + list(FT_SEEDS))] if len(T) else T
    ncol = 2 if len(Tf) else 1
    fig, axes = plt.subplots(len(METRICS), ncol, figsize=(4.6 * ncol + 1.2, 10.5), squeeze=False)
    colors = {"R000": RAMP[1], "R100": RAMP[4]}
    for i, (m, lab, pct) in enumerate(METRICS):
        k, enc = scale(m, pct), enc_of(m, encoder)
        if ncol == 2:                            # metric against fine-tuning step
            ax = axes[i][0]
            Q = Tf[(Tf.metric == m) & (Tf.encoder == enc)]
            for r in FT + list(FT_SEEDS):
                g = Q[Q.run == r].sort_values("step")
                if g.empty:
                    continue
                base = FT_SEEDS.get(r, r)
                c, seed2 = colors[base], r in FT_SEEDS
                ax.plot(g.step, g["mean"] * k, color=c, ls=(0, (3, 2)) if seed2 else "-", marker="os"[FT.index(base)],
                        ms=3.8, mfc="white" if seed2 else c, mec=c, mew=1.0, zorder=3, label=r if i == 0 else None)
                em = runs[r]["epoch_matched_step"]
                e = g[g.step == em]
                if len(e) and em != runs[r]["steps"]:
                    ax.plot(em, float(e["mean"].iloc[0]) * k, "o", ms=10, mfc="none", mec=c, mew=1.4, zorder=4)
            release_line(ax, P[P.encoder == enc], m, k, "epoch_matched")
            ax.set_xscale("log")
            ax.set_ylabel(lab)
            if i == 0:
                ax.set_title("Fine-tuned from the release, by step", loc="left", pad=22)
                ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=7.5, handlelength=2.6,
                          borderaxespad=0.2)
            if i == len(METRICS) - 1:
                ax.set_xlabel("Fine-tuning step (log scale)")
        ax = axes[i][ncol - 1]                   # side by side at the reading
        R = P[(P.metric == m) & (P.encoder == enc) & (P.reading == reading)].set_index("checkpoint")
        order = ["release", "N000", "R000", "N100", "R100"]
        for q, r in enumerate(order):
            color = REF if r == "release" else BLUE if r in FT else ORANGE
            for s2, dx in ((False, 0.0), (True, 0.18)):
                rr = r if not s2 else {"N100": "N100-s2", "R000": "R000-s2", "R100": "R100-s2"}.get(r)
                v = point(R, ck(rr), k) if rr and (rr == "release" or rr in runs) else None
                if v:
                    ax.errorbar(q + dx, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=color, marker="o", ms=5.5,
                                mfc="white" if s2 else color, mec=color, mew=1.3, elinewidth=1.0, capsize=0, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["release", "N000\nscratch", "R000\nfine-tuned", "N100\nscratch", "R100\nfine-tuned"])
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(order) - 0.3)
        if ncol == 1:
            ax.set_ylabel(lab)
        if i == 0:
            ax.set_title(f"At the {reading.replace('_', '-')} checkpoint", loc="left", pad=22)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=TEXT2, marker="o", ms=10, mfc="none", mew=1.4, ls="none"),
                Line2D([], [], color=REF, lw=1.0, ls=(0, (4, 3))),
                Line2D([], [], color=TEXT2, marker="o", mfc="white", mew=1.3, ls="none")],
               ["epoch-matched snapshot", "release", "second seed"], loc="upper right", ncol=3,
               bbox_to_anchor=(1.0, 1.03))
    avg = "gender-balanced mean" if "balanced" in mode else "mean over pairs"
    fig.suptitle(f"{mode}, {encoder} - {avg}, 95% CI over target singers (right)", x=0.01, ha="left",
                 y=1.03, fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def fig_cooldown(plt, P, runs, out, encoder, mode, name="cooldown"):
    br = cooldown_branches(P, runs)
    if not br:
        print(f"{name}: no cooldown branches in points.csv: skipped")
        return
    if not any(b["trunk"] in set(P.checkpoint) or len(b["steps"]) > 1 for b in br.values()):
        print(f"{name}: only the branch ends were converted: skipped")
        return
    fig, axes = plt.subplots(1, len(METRICS), figsize=(12.5, 3.6), squeeze=False)
    bases = sorted({SEEDS.get(b["base"], b["base"]) for b in br.values()}, key=lambda r: runs[r]["n_singers"])
    colors = dict(zip(bases, ramp(len(bases)) if len(bases) > 2 else [RAMP[1], RAMP[4]][:len(bases)]))
    for j, (m, lab, pct) in enumerate(METRICS):
        ax, k, enc = axes[0][j], scale(m, pct), enc_of(m, encoder)
        Q = P[(P.metric == m) & (P.encoder == enc)]
        C = Q[Q.reading == "cooldown"].set_index("checkpoint")
        for n, b in br.items():
            R = Q[Q.checkpoint == b["trunk"]].drop_duplicates("checkpoint").set_index("checkpoint")
            S, end = b["S"], b["steps"][-1]
            pts = [(0.0, point(R, b["trunk"], k))] + [((s - S) / (end - S), point(C, tag(n, s), k)) for s in b["steps"]]
            pts = [(x, v) for x, v in pts if v]
            if len(pts) < 2:
                continue
            parent, seed2 = SEEDS.get(b["base"], b["base"]), b["base"] in SEEDS
            final_branch = b["at"] == ["final"]
            c = colors[parent]
            xs = np.array([x for x, _ in pts]) + (0.02 if seed2 else 0) + (0.04 if final_branch else 0)
            ys, lo, hi = (np.array([v[i] for _, v in pts]) for i in range(3))
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], color=c, ls=(0, (3, 2)) if seed2 else ":" if final_branch else "-",
                        marker="s" if final_branch else "o", ms=4.5, mfc="white" if seed2 else c, mec=c, mew=1.2,
                        elinewidth=0.9, capsize=0, zorder=3,
                        label=f"{n} (from {S // 1000}k{', final' if final_branch else ''})" if j == 0 else None)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["trunk\n(LR 1.5e-4)", "middle", "end\n(LR 0)"])
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, loc="left")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=min(len(br), 3),
               bbox_to_anchor=(0.5, 1.12), fontsize=7.5)
    fig.suptitle(f"{mode}, {encoder} - LR cooldown branches (linear to 0); "
                 "95% CI over target singers", x=0.01, ha="left", y=1.18, fontsize=8, color=TEXT2)
    fig.tight_layout()
    save(fig, out, name)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True, help="output folder of eval_stats")
    ap.add_argument("--runs_json", default=str(SPLITS_DIR / "runs.json"))
    ap.add_argument("--encoder", default="redimnet")
    ap.add_argument("--ref_mode", default="ref20")
    ap.add_argument("--reading", default="epoch_matched", help="reading of the gender figure")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import pandas as pd
    st = Path(args.stats)
    out = Path(args.out) if args.out else st / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = {r: v for r, v in read_json(args.runs_json)["runs"].items() if not r.startswith("HT1")}
    ck, main_reading = main_checkpoints(st, runs)
    P = pd.read_csv(st / "points.csv")
    T = pd.read_csv(st / "trajectory.csv") if (st / "trajectory.csv").exists() else pd.DataFrame()
    for D in (P, T):
        if len(D) and "stratum" not in D:
            D["stratum"] = "all"
    P = P[P.ref_mode == args.ref_mode]
    T = T[T.ref_mode == args.ref_mode] if len(T) else T
    # pooled ("all") and, with several sets, each set ("popbutfy", "nus48e"); not the gender strata
    strata = ["all"] + sorted(s for s in P.stratum.unique() if s != "all" and "tgt_" not in s and ":" not in s)
    plt = style()
    for st_ in strata:
        sfx, lab = ("", args.ref_mode) if st_ == "all" else (f"_{st_}", f"{args.ref_mode}, {st_}")
        if st_ == "all" and len(strata) > 1:
            lab += ", all sets pooled"
        fig_scaling(plt, P[P.stratum == st_], runs, ck, main_reading, out, args.encoder, lab, "scaling" + sfx)
        Ts = T[T.stratum == st_] if len(T) else T     # trajectories exist only within one set
        if len(Ts):
            fig_trajectory(plt, Ts, P[P.stratum == st_], runs, out, args.encoder, lab, "trajectory" + sfx)
        fig_finetune(plt, Ts, P[P.stratum == st_], runs, out, args.encoder, lab, args.reading, "finetune" + sfx)
        fig_cooldown(plt, P[P.stratum == st_], runs, out, args.encoder, lab, "cooldown" + sfx)
    fig_gender(plt, P, runs, ck, out, args.encoder, args.ref_mode, args.reading)


if __name__ == "__main__":
    main()
