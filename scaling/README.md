# HQ-SVC data-scaling study: training code

Code to train the singer-count / data-hours scaling study of HQ-SVC on
GTSinger-EN + MultiSinger-EN. Everything specific to the study lives in `scaling/`.
The model (`utils/models/models_v2_beta.HQ_SVC`) and the feature extractors
(`utils/data_preprocessing.get_processed_file`) are the released HQ-SVC code, used
unchanged. `git diff main -- utils/` is empty.

## 66-singer study

The sections below describe the 46-singer study (its last commit is `d006cbd`). The code now retrains on the
66-singer MultiSinger-EN (29,081 lead-vocal clips, 48 kHz mono). Model, extractors, sampler and
batch are unchanged; what differs:

| | |
|---|---|
| Lists | `01_splits66` / `scaling.build_splits66`: reads `splits_v1` and, from the old splits, only the GTSinger-EN and PopBuTFy rows |
| Runs | `HT1` (50 training singers, no GTSinger-EN), `HT1-ft` (same clips from the release), and 10 scaling runs `N000`..`N100`, `F010`..`F075` with new lists (`runs.json` also lists `N010-s2` and `N100-s2`, which are not trained) |
| Features | `ms1`..`ms4` must be extracted again (about 9.5 GB each); the old `gt` and `pb` shards are reused |
| LR | constant 1.5e-4, then linear to 0; 250k updates in total, either 200k + 50k or 150k + 100k. `HT1` trains both from one trunk and its valid singers pick the schedule; the scaling runs use the same one |
| Readings | each scaling run is read at the end of its cooldown branches: `final` (250k updates) and `epoch_matched` (as many epochs as `N100`). `cooldowns` in `runs.json` lists the branches of both schedules |
| Dev | `HT1` is monitored on 40 clips of the 4 valid singers (`dev_clips_file`), the scaling runs on PopBuTFy |

Clips with `eval_ok = 0` are never used as dev clips. Near-silent clips
(`skip_clips.txt`, optional) are extracted but not trained on.

Order: `00_assets` (internet on), `01_splits66`, `02_preprocess` x 4, then

1. `03_train` with `COOLDOWN = "200k+50k"`, the schedule `HT1` picked: trunk and cooldown branches of
   one run are 250k to 290k updates, 7 to 7.5 h at 10.5 it/s (HT1); list one or two runs per notebook.
2. a session that stops before the end is continued with its output attached and `RESUME_FROM` set.
3. `06_infer`, in batches: attach the `03_train` outputs of the runs that are ready (it exports the
   branch ends itself, `04_export` is optional) and convert each run in one place only. The release
   is a batch of its own, `CKPTS = "release"`, done once.
4. `07_eval` with all the `06` outputs. The `05` outputs of the 46-singer study are reused.

`HT1` itself is tested with `08_ht1_convert`, straight from the `03_train` output: every pair of the
test set shared by the compared models, one reference clip per pair, for `HT1` and the release.

Run names are
shared with the earlier study, so never attach the outputs of both to one notebook.
`preprocess` stops when audio files are missing and lists clips whose length differs from
`clips.tsv` by more than 0.05 s.

## Recipe

| | |
|---|---|
| Model | released HQ-SVC (`HQ_SVC`, mode `[film_mlp, infonce, pred_f0]`, 59.98 M parameters), trained from scratch |
| Frozen components | FACodec (content `vq_post`, timbre `spk`), RMVPE (F0), NSF-HiFiGAN mel extractor |
| Losses | L_ddsp + L_diff + L_spk (supervised InfoNCE, tau = 0.1) + L_f0, unit weights |
| Optimiser | AdamW (0.9, 0.999), weight decay 0.01, eps 1e-8, **constant LR 1.5e-4**, no warm-up, no clipping |
| Batch | 64 = 16 singer slots x 4 clips (weighted P x K, below), crops of 62 frames (0.72 s) |
| Budget | 250,000 updates for every run (author's budget) |
| Numerics | fp32, cuDNN deterministic, TF32 off for matmul (PyTorch defaults of the author's setup) |

All values are in `config/train.yaml` and identical for every run. Only the clip list
and the seed differ between runs.

**Sampler.** Each slot draws a singer with probability proportional to its number of
clips, then 4 distinct clips of that singer, then a crop start uniformly over the whole
clip. In expectation every clip is used 64/N times per update, the same as uniform clip
sampling. Every anchor also has at least 3 positives for InfoNCE. Batch `t` is a pure
function of `(seed, t)`, so a resumed run sees exactly the batches of an uninterrupted
run.

**Training-path shape fix.** In the released `HQ_SVC.forward(infer=False)` the timbre
embedding is `[B, 1, 256]`. `infonce_loss` fails on it, and `f0_predictor` output is
broadcast into a B x B L1 loss. `scaling/model.py` applies the fix of upstream commit
`c6ff242` (squeeze the singleton axis) through a wrapper and a forward pre-hook.
Parameters and the inference path are unchanged.

**Same model as the author's training code.** The author's training workflow (branch
`train`, `configs/train_v2.0.0/facodec_film_mlp.yaml`) trains `ControlSVC_v1`, which
differs from `HQ_SVC` only in layer names and in 20 parameters that get no gradient in
this mode. `python -m scaling.tools.check_author_equivalence --author_repo <checkout of
train>` builds both, copies the author's initial weights into ours and compares one
training step: losses agree to 2.2e-7 and gradients to 1.2e-7 (float32 rounding). We
train `HQ_SVC` because the released checkpoint loads into it with strict key matching.

**Same updates as the author's training loop.** `python -m scaling.tools.check_author_loop
--author_repo <checkout of train>` runs a few updates with the author's unmodified
`train()` (its config, model, `get_data` crops and DataLoader collate) and with our
`make_optimizer` + `train_step` + feature bank, from the same weights on the same clips and
crop starts. The whole weight update agrees to a relative error of 2.8e-5, against 4.0e-2
for a negative control with the LR 1 % higher. The author's branch cannot train as
committed (e079d90): its loop transposes the target mel and commit `c6ff242` removed the
transpose back inside the model, so the first update fails on a shape mismatch. `HQ_SVC`
of `main` still has that line; the tool restores it on the author's side.

**Crop.** The author's loader uses `hop / 16000` as the mel frame length, so `wav_sec: 2`
becomes 62 frames (0.72 s), and the crop start only covers about the first third of each
clip. We keep 62 frames but draw the start uniformly over the whole clip, so that added
hours are actually seen. With 250k updates every frame of the largest run is seen about
48 times.

**Unused imports.** `utils/ddsp/vocoder.py`, `utils/data_preprocessing.py` and
`Amphion/.../melspec.py` import `fairseq`, `transformers` and `pyworld` at module level.
They exist for encoders HQ-SVC does not use. If an import fails, an empty module is
registered (`scaling/common.py: stub_unused_modules`) and the stubbed names are logged.

## Runs (`splits/runs.json`)

| Run | Training singers | Clips |
|---|---|---|
| `N000` … `N100` | GTSinger-EN (3) + nested MultiSinger-EN subsets (0/5/12/23/34/46 singers), singer order of the earlier FreeSVC study | all clips of those singers |
| `N010-s2`, `N100-s2` | as `N010`, `N100` | same, seed 4321 |
| `F010` … `F075` | GTSinger-EN + all 46 MultiSinger-EN singers | per singer, the first `max(4, round(f * n))` clips in a fixed hash order, `f` chosen so MultiSinger-EN hours match `N010` … `N075` |

Each run saves snapshots every 25k updates and at the **epoch-matched** step
`round(250000 * N_run / N_N100)`, plus 1/4, 1/2 and 3/4 of it. `N100` reaches E* epochs
after 250k updates, and every run reaches the same E* epochs at its epoch-matched step.
The snapshots at the epoch-matched step and at 250k keep the optimizer state, so they
can start the optional LR-cooldown branch (`--cooldown_from_step`; in `03_train`,
`COOLDOWN = "em"` or `"final"`: the LR decays linearly to 0 over 20 % of that step count). A
branch checks that it starts from the trunk's own snapshot (fingerprint), keeps snapshots at its
middle and end, and is exported as run `<RUN>-cd<S>` (e.g. `N010-cd71038_step0085246.pth`).

**Fine-tuning runs** (`python -m scaling.add_finetune_runs`, after `build_splits`; leaves the
12 runs above unchanged): `R000`, `R100` (+ `-s2`, seed 4321) start from the released Mandarin
checkpoint and train on the clip list of `N000` / `N100` for 50k updates. The release holds
weights only, so AdamW starts from zero moments; the LR is the author's 1.5e-4 after a 1k-step
linear warm-up. Snapshots at 500, 1k, 2.5k, every 5k, and the epoch-matched step (R100 is the
reference) with its 1/4, 1/2, 3/4. The sha256 of the start checkpoint is part of the run
fingerprint, and the dev losses of the start weights are logged as step 0 of `logs/val.jsonl`.

## Reproduce

All Kaggle notebooks are generated from the cell scripts in `kaggle/` with
`python scaling/kaggle/make_notebooks.py`.

1. **Assets** (`00_assets`, internet on): code at a fixed commit, the release's
   pretrained files from `shawnpi/HQ-SVC` (pinned revision, sha256 recorded), and wheels
   for `local-attention==1.9.3` and `einops==0.8.0`.
2. **Listing** (`01_listing`, once): `audio_listing.tsv` → save locally as
   `scaling/splits/listings/audio_listing.tsv`.
3. **Splits** (local, deterministic):
   ```bash
   python -m scaling.build_splits     # needs splits/freesvc_scaling_split.json
   python -m scaling.add_finetune_runs  # optional: the R* fine-tuning runs
   ```
   `freesvc_scaling_split.json` is the split of the earlier study (fingerprint
   `e57e16b7b6402aaa`): its nested singer subsets and its GTSinger-EN base file list
   (`base.files`, 4,827 singing files, 13.071 h) are reused unchanged.
   MultiSinger-EN = every file of `tcsinger_work/` (20,575 files, 55.07 h, 46 singers),
   the audio the earlier study trained on; per-singer file counts and hours are asserted
   against that split. `multisinger_en_manifest.csv` is a different segmentation of the
   same videos and only supplies display names. Writes
   `splits/clips.tsv`, `singers.tsv`, `runs.json`, `runs/*.txt` and `SHA256SUMS`.

   **Dataset-derived files are not in this repository** (`.gitignore`: `scaling/splits/`,
   `multisinger_en_manifest.csv`): the listing, the earlier split, the manifest and every
   generated split file. Put the inputs in `scaling/splits/` yourself, run the command above,
   and compare `splits/SHA256SUMS` with the hashes reported for the study. On Kaggle, upload
   the whole `scaling/splits/` folder as a private dataset (any name; found by its files) and attach
   it to `02_preprocess` and `03_train`; the notebooks copy it into the working repo. Every
   feature shard records the sha256 of `clips.tsv` and every run the sha256 of `clips.tsv`,
   `singers.tsv` and of its own clip list.
4. **Features** (`02_preprocess`, one notebook per shard `gt`, `ms1`…`ms4`, `pb`):
   ```bash
   python -m scaling.preprocess --shard ms1 --out features --pretrain_dir PRETRAIN \
       --root ms=... --root gt=... --root pb=...
   ```
   Stored as float32, exactly as `get_processed_file` returns them (about 6.5 GB per
   shard). At training time the feature bank is copied part by part into GPU memory
   (`--bank_device`, default `--device`; about 31 GB for `N100`).
5. **Environment check**: `python -m scaling.check_setup --pretrain_dir PRETRAIN`
   loads the released checkpoint with strict key matching and benchmarks the training step.
6. **Train** (`03_train`, one notebook per run):
   ```bash
   python -m scaling.train --run N010 --features FEATURE_DIRS... --pretrain_dir PRETRAIN \
       --out runs [--resume_from PREVIOUS_RUN_DIR] [--deadline_unix T]
   ```
   The run stops by itself before `--deadline_unix` (the notebook sets it 30 min before
   Kaggle's 12 h cap) and writes `latest.pt` every 30 min. Resuming restores model,
   optimizer and RNG states. On CPU, a resumed run matches an uninterrupted run exactly.

## Run directory

```
runs/<RUN>/run_info.json        spec, config, clip-list hash, fingerprint
runs/<RUN>/latest.pt            resume state
runs/<RUN>/snapshots/step_*.pt  fixed grid (model; + optimizer at full_snapshot_steps)
runs/<RUN>/logs/train.jsonl     mean losses every 100 updates
runs/<RUN>/logs/val.jsonl       fixed-noise losses on PopBuTFy dev windows (monitoring only)
runs/<RUN>/logs/sessions.jsonl  one line per session (environment, start/end step)
runs/<RUN>/STATUS.json          running | paused | done | failed
```

No checkpoint is selected on dev or test data. Comparisons use the fixed snapshot steps.

## Exported checkpoints

A snapshot wraps the weights (`{"model": state_dict, "step", ...}`). The inference loader
`load_hq_svc` expects a bare state_dict and loads it with `strict=False`, so a snapshot
passed as `model_path` loads nothing and runs with random weights, silently. Export first
(`04_export`, CPU):

```bash
python -m scaling.export_checkpoints --runs_root RUNS_PARENT [RUNS_PARENT ...] --out OUT \
    [--steps paper|final|epoch_matched|grid|all|25000,50000] [--raw_steps none|...] \
    [--only N010,N100] [--code_commit C]
```

`OUT/<RUN>/` keeps the run directory's layout: `run_info.json`, `STATUS.json` and `logs/`
(every file but `*.pt`), raw snapshots of `--raw_steps` under `snapshots/`, and the
inference checkpoints `<RUN>_stepXXXXXXX.pth`: a bare fp32 state_dict (289 tensors) for
`load_hq_svc(mode='infer', model_path=...)` with `configs/hq_svc_infer.yaml`. The `.json`
next to each records run, step, epochs, snapshot role, training data (singers, clip-list
hash, hours), config and sha256. Each file is loaded back through `load_hq_svc` and
compared tensor by tensor with its snapshot. `paper` (default) exports the epoch-matched
step and 250k of every run. FACodec, RMVPE and NSF-HiFiGAN still come from the HQ-SVC
release. `OUT/index.json` and `OUT/SHA256SUMS` list every `.pth` and raw snapshot.

On Kaggle, `04_export` takes the 12 training outputs as inputs (notebook outputs or
datasets made from them) and writes them to `/kaggle/working/<RUN>/`: its one output is
then the only checkpoint input the inference notebooks need. Versions of one notebook
that cannot be attached together can be listed in `SOURCES` (`owner/slug/versions/N`);
kagglehub fetches them. `latest.pt` and unlisted snapshots are left out (20 GB cap).

## Evaluation set and inference

The PopBuTFy test set of the FreeSVC study is reused pair for pair (`splits/pairs_infer.txt`,
not committed: 380 `report` pairs = 20 unseen singers x 19 targets, 16 `monitor` pairs),
so results can be compared pair by pair.

1. **`05_eval_pairs`** (CPU, once; `python -m scaling.eval_pairs`). Matches every clip of
   the old `inference_pack` back to its PopBuTFy file (duration filter + normalized
   cross-correlation), picks 20 reference clips per target singer (salted hash, round
   robin over the singer's songs, 2.5-15 s, voiced >= 30 %, never a training dev clip
   nor the singer's pack clips) and computes the Eq. 6 key of every pair,
   `clip(round(12 log2(F0_ref / F0_src)), -12, 12)`, from WORLD (DIO + StoneMask,
   16 kHz) median F0, once per reference mode. Output: `pairs_popbutfy.tsv`,
   `refs_popbutfy.tsv`, `clips_popbutfy.tsv`, `meta.json`.
2. **`06_infer`** (GPU; `python -m scaling.infer`). Follows `gradio_app.predict`:
   `get_processed_file` features, target timbre = mean FACodec timbre of the reference
   clips, source F0 x 2^(key/12), diffusion `dpm-solver`, speed-up 10, `k_step` 100,
   NSF-HiFiGAN. Deliberate differences: the Eq. 6 key instead of AUTO PITCH (no
   `pred_f0`), strict weight loading, and noise seeded per pair (same seed for every
   checkpoint), so checkpoints differ only by their weights. Reference modes: `ref20`
   (main) and `ref1` (the FreeSVC reference clip). Resumable; a resumed session reuses
   the saved timbre vectors and gives the same files.
   The FreeSVC pack holds its clips at 24 kHz: every source and `ref1` clip is replaced
   by the 44.1 kHz PopBuTFy audio it was matched to (match >= 0.99), so HQ-SVC gets its
   native input (`--input_audio pack` keeps the pack). A clip that is the whole file
   (duration within 50 ms) is read as it is; a clip cut from a longer file (the 10 s
   `ref1` clips) is cut again from the original at the cross-correlation peak (checked
   >= 0.99 at 16 kHz) into `infer/inputs/`.

```
infer/wavs/<checkpoint>/<ref_mode>/<split>/<source>__<target>.flac  16-bit, 44.1 kHz
infer/rows/<checkpoint>.jsonl   per (ref_mode, pair): wav sha256, key, seed, peak, clipping
infer/targets.npz               timbre vector of every (ref_mode, target singer)
infer/inputs/, inputs.json      segments cut from the originals, pack clip -> input mapping
```

Outputs are FLAC (`--format`; the same 16-bit samples as a wav, about half the size; the
first 22 checkpoints were converted to wav, which reads the same). `/kaggle/working` holds
about 20 GB: at `MAX_GB` (18) the session stops cleanly with state `full`; save it and run
again with that output attached (`SKIP_FROM = "auto"` finds it): conversions already there are
skipped and the timbre vectors are taken from it. The notebook writes one folder per test set,
`/kaggle/working/<popbutfy|nus48e>/infer/`.

Metrics are computed later from these files; per-pair raw values are kept so that the
PopBuTFy and NUS-48E sets can be merged without converting again.

**NUS-48E** (`05_eval_pairs_nus`, `python -m scaling.eval_pairs_nus`; GUIDELINES B5): 12
singers, 6 F + 6 M, against the 16 F / 4 M targets of PopBuTFy and mostly male training
data. No FreeSVC pack: the gender of each singer comes from the median WORLD F0 of its read
files (165 Hz, exactly 6 + 6 required); the sung files are cut into 3-10 s segments at
silences (written to `eval_pairs_nus48e/nus_clips/`, referred to as `ev:...`); per singer,
by a salted hash, 1 source song (11 segments), 2 bank songs (centroid, <= 20 clips) and 1
reference song (`ref20`, then other non-bank, non-source segments); every ordered pair of
singers with 3 source segments: 396 `report` pairs, `ref20` only. `06_infer` converts it in the same
session as PopBuTFy when its `05` output is attached.

## Metrics (`07_eval`)

Scored with the protocol of the FreeSVC scaling evaluation, ported unchanged into
`eval_common.py`: reference banks (other PopBuTFy recordings of every report singer,
songs containing its prompt or source excluded), calibration on the banks (12-clip
centroids, 20 splits: ceiling, floor, gender-matched floors), ReDimNet-b6 (vox2, `ft_lm`) and
ReDimNet2-b6 (`lm`) via torch.hub, WORLD F0 (16 kHz, 10 ms, 65-1100 Hz) against the source
transposed by the applied key.

- `eval_metrics` (GPU; offline with `--torch_hub`: the torch.hub cache of both encoders,
  code and weights, that `00_assets` saves in `assets/torch_hub/`) writes raw values per file and per pair:
  embeddings of every real clip and output, F0 contours, `calibration.json`,
  `centroids.npz` and `per_pair.tsv` (raw cosines, SECS, leakage pooled and gender-matched,
  same-gender ID, F0 metrics, output checks). Caches are keyed by wav sha256 and reused.
- `eval_stats` (CPU) reads one or more `per_pair.tsv` (e.g. PopBuTFy + NUS-48E) and writes
  `points.csv`, `slopes.csv`, `paired.csv`: 95 % cluster-bootstrap CIs over target singers,
  sign-flip tests with Holm per metric, slopes per doubling of training singers (nested
  runs) and of hours (F runs + N100), F vs N at matched hours, seed pairs, final vs
  epoch-matched, each run vs the release; every comparison at both reading points. Two
  primary comparisons, fixed before any score, form their own Holm family: N100 - N010 and
  the mean of F0xx - N0xx over the four matched-hours pairs. `last: 100 % vs 75 %`
  (N100 - N075) is one more planned test, because the 46-singer study scored 75 % above 100 %;
  read it next to the seed pair N100-s2 - N100. Column
  `stratum`: `balanced` (the main reading: mean per target, then per target gender, then of
  the two genders; 22 of the 32 targets are female), `all` (pooled over pairs), target gender
  (`tgt_F`, `tgt_M`) and, when several corpora are read, each corpus, its balanced mean and
  corpus x target gender (step readings and trajectory within one corpus).
  Rows found in several `per_pair.tsv` are kept once (the first file wins).
  Fine-tuned runs (R000, R100, + `-s2`) and cooldown branches (`<RUN>-cd<S>`) are read in
  their own Holm families (reading `finetune@...`, `cooldown`, `cooldown@...`), so the
  families of the 12 from-scratch runs keep their numbers: R100 - R000 (also as a slope),
  each R run - the from-scratch run on the same clips, (R100 - R000) - (N100 - N000), seeds,
  each vs the release; each cooldown end - its trunk snapshot, the N010 -> N100 gap before
  and after the cooldown and its change, the seed difference after the cooldown.
- `07_eval` scores every attached set in one run (PopBuTFy and NUS-48E, each with its own
  banks and calibration; `RESUME="auto"` reuses the caches of an earlier 07 output of the same
  set, whose `per_pair.tsv` also fills in checkpoints whose 06 output is not attached), then
  writes the joint statistics and figures to `/kaggle/working/stats/`. The inputs are listed
  in the notebook.
- `plot_stats` (CPU) draws `stats/figures/`: `scaling` (metric vs training singers and hours,
  epoch-matched and final, 95 % CI, release as a line), `trajectory` (metric vs training step
  of every run, epoch-matched snapshot ringed; needs the extra snapshots), `gender` (per run,
  female vs male targets, per corpus when two are read), `finetune` (R runs against
  fine-tuning step; release / N000 / R000 / N100 / R100 side by side), `cooldown` (trunk,
  middle and end of every cooldown branch; the branch ends are also diamonds in `scaling`).
  Locally on a downloaded result:
  `python -m scaling.plot_stats --stats eval/stats`.
- Every snapshot (trajectory over training steps): export the other 142 snapshots with
  `04_export` `STEPS="rest"` (all but the paper ones; about 34 GB, so two exports under the
  20 GB output limit, e.g. `ONLY="N000,N010,N010-s2,N025,N050,N075"` and
  `ONLY="N100,N100-s2,F010,F025,F050,F075"`), convert each with `06_infer`
  `CKPTS="exported"` (no second copy of the release) and `REF_MODES="ref20"`,
  `SPLITS="report"` (one export may need two 06 sessions: `SKIP_FROM`), then attach every
  06 output to `07_eval`. `eval_stats` then also reads
  the families at every common step (`step025k` ... `step225k`, same compute) and at 1/4,
  1/2, 3/4 of the epoch-matched step (`em_x0.25` ..., same epochs), and writes
  `trajectory.csv` (every checkpoint of every run against its step).
