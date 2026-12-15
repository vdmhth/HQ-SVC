"""Add the fine-tuning runs (released Mandarin checkpoint -> English) to ``splits/runs.json``.

    python -m scaling.add_finetune_runs [--splits_dir scaling/splits]

The 12 from-scratch runs written by ``build_splits`` are left byte-for-byte unchanged (checked);
only the ``R*`` entries below are (re)written and ``SHA256SUMS`` is refreshed. A fine-tuning run
reuses the clip list of its base run and adds:

  init        the released checkpoint the weights start from (its sha256 is recorded by
              ``train`` in run_info.json and covered by the run fingerprint)
  optim       lr and a linear warm-up; the AdamW moments start from zero because the release
              holds weights only (no optimizer state)
  snapshots   a denser grid than the from-scratch runs: fine-tuning moves fastest early

Epoch bookkeeping follows ``build_splits``: R100 (the 49-singer clip list) is the reference,
and each run's ``epoch_matched_step`` is where it has seen as many epochs as R100 at the end.
"""
import argparse
import hashlib
import json
from pathlib import Path

from scaling.common import SPLITS_DIR, read_json, write_json_atomic

RELEASE_FILE = "250000_step_val_loss_0.50.pth"
FT_STEPS = 50_000                     # 1/5 of the from-scratch budget
FT_LR = 1.5e-4                        # the author's constant LR, i.e. the LR the release ended at
FT_WARMUP = 1_000                     # rebuilds the AdamW moments before full-size updates
FT_SNAPSHOT_EVERY = 5_000
FT_EARLY = [500, 1_000, 2_500]        # the first updates away from the release
EPOCH_FRACTIONS = [0.25, 0.5, 0.75, 1.0]
SEEDS = {1: 1234, 2: 4321}            # same seeds as the from-scratch runs
FT_RUNS = [("R000", "N000", 1), ("R000-s2", "N000", 2), ("R100", "N100", 1), ("R100-s2", "N100", 2)]
REFERENCE = "R100"
COPY = ("point", "singers", "n_singers", "n_singers_ms", "n_clips", "n_clips_ms", "hours", "hours_ms",
        "clips_file", "clips_sha256")


def finetune_runs(base_runs, batch):
    n_ref = base_runs[dict((n, b) for n, b, _ in FT_RUNS)[REFERENCE]]["n_clips"]
    e_star = FT_STEPS * batch / n_ref
    out = {}
    for name, base, si in FT_RUNS:
        b = base_runs[base]
        spe = b["n_clips"] / batch
        em = round(e_star * spe)
        out[name] = dict(name=name, kind="finetune", base_run=base, seed=SEEDS[si], seed_index=si,
                         **{k: b[k] for k in COPY},
                         init=dict(checkpoint=RELEASE_FILE, source="release (Mandarin, author)"),
                         optim=dict(lr=FT_LR, warmup_steps=FT_WARMUP),
                         steps=FT_STEPS, steps_per_epoch=round(spe, 3), epoch_matched_step=em,
                         epochs_at_end=round(FT_STEPS / spe, 2), E_star=round(e_star, 3),
                         snapshot_every=FT_SNAPSHOT_EVERY,
                         snapshot_steps=sorted(set(FT_EARLY) | set(range(FT_SNAPSHOT_EVERY, FT_STEPS + 1,
                                                                         FT_SNAPSHOT_EVERY))
                                               | {round(q * em) for q in EPOCH_FRACTIONS}),
                         full_snapshot_steps=sorted({em, FT_STEPS}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    args = ap.parse_args()
    d = Path(args.splits_dir)
    meta = read_json(d / "runs.json")
    scratch = {k: v for k, v in meta["runs"].items() if v["kind"] != "finetune"}
    before = json.dumps(scratch, sort_keys=True)
    ft = finetune_runs(scratch, meta["batch"])
    meta["runs"] = {**scratch, **ft}
    assert json.dumps({k: v for k, v in meta["runs"].items() if k in scratch}, sort_keys=True) == before
    write_json_atomic(d / "runs.json", meta)

    sums = [l.split("  ", 1) for l in (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l]
    new = hashlib.sha256((d / "runs.json").read_bytes()).hexdigest()
    (d / "SHA256SUMS").write_text("".join(f"{new if k == 'runs.json' else h}  {k}\n" for h, k in sums),
                                  encoding="utf-8")
    print("splits fingerprint (sha256 of SHA256SUMS):",
          hashlib.sha256((d / "SHA256SUMS").read_bytes()).hexdigest()[:16])
    for r in ft.values():
        print(f"{r['name']:8s} base {r['base_run']} seed {r['seed']} singers {r['n_singers']:2d} "
              f"clips {r['n_clips']:5d} epochs@end {r['epochs_at_end']:7.1f} em {r['epoch_matched_step']:6d} "
              f"snapshots {len(r['snapshot_steps'])} full {r['full_snapshot_steps']}")


if __name__ == "__main__":
    main()
