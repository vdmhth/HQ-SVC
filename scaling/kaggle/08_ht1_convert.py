# %% [markdown]
# # HQ-SVC · 08 convert the HT1 test set (offline, GPU)
#
# Converts every pair of the shared HT1 test set with the trained `HT1` run (system `hqsvc`) and
# with the released checkpoint (system `hqsvc-release`). Scoring is done by the common notebook
# `6_score_ht1`; the scaling runs (HT2) keep using 04, 06 and 07.
#
# **Inputs:** the outputs of `00_assets`, of `5_prep_testset` (folder `ht1_testset/`) and of the
# `03_train` session that finished `HT1`. No 04_export, no splits, no lead audio.
# **Output:** `/kaggle/working/ht1_infer/` (format: `FORMAT.md` of the test set).
#
# * `COOLDOWN` is the schedule picked on the **validation** singers. The setup cell prints the
#   validation losses of both branches. Never pick it from test scores.
# * First run with `LIMIT = 4` (4 pairs per set), then `LIMIT = None`.
# * To continue a stopped session, or after the pair list changed, attach the earlier outputs of this
#   notebook and run again: pairs already converted with the same checkpoint are skipped. Give the
#   scoring notebook all these outputs.
#
# Inference is that of `06_infer` (same sampler, vocoder and F0 handling; the key of the table,
# noise seeded per pair), except that the timbre is that of the pair's single reference clip.
# Features do not depend on the checkpoint, so they are extracted once for both systems.

# %%
SYSTEMS = "hqsvc,hqsvc-release"  # hqsvc | hqsvc-release | both
COOLDOWN = "200k+50k"        # the schedule picked on the validation singers: "200k+50k" | "150k+100k"
LIMIT = None                 # pilot: e.g. 4 = the first 4 pairs of every set
SETS = None                  # None = every set the system is tested on; e.g. "A,B"
DEVICE = "cuda"

# %%
# <<nb_common>>

# %%
# inputs: everything is checked before the GPU does any work
import torch, yaml
from scaling.common import CONFIG_DIR, deadline_from_session
from scaling.infer import INFER, RELEASE_FILE, SR, load_model, set_numerics
from scaling.model import RELEASE_N_KEYS
assert DEVICE != "cuda" or torch.cuda.is_available(), "turn the GPU on"
DEADLINE = deadline_from_session(cap_h=12.0, safety_min=30.0)
OUT = Path("/kaggle/working/ht1_infer")
TESTSET = find_one("/kaggle/input/**/ht1_testset/testset.json").parent
sys.path.insert(0, str(TESTSET))
from ht1_io import SYSTEMS as ALLOWED, Job

systems = [s.strip() for s in SYSTEMS.split(",")]
assert set(systems) <= {"hqsvc", "hqsvc-release"}, systems
start, length = {"200k+50k": (200_000, 50_000), "150k+100k": (150_000, 100_000)}[COOLDOWN]
ckpt, settings = {}, {}
if "hqsvc" in systems:
    print("validation losses at the end of each branch (4 unseen singers; not the test set):")
    for p in sorted(glob.glob("/kaggle/input/**/runs/HT1/cooldown_*/logs/val.jsonl", recursive=True)):
        print(" ", Path(p).parent.parent.name, Path(p).read_text().splitlines()[-1])
    run = find_one(f"/kaggle/input/**/runs/HT1/cooldown_{start:07d}_{length}/run_info.json").parent
    status = json.loads((run / "STATUS.json").read_text())
    assert status["state"] == "done", f"{run} is not finished: {status}"
    info = json.loads((run / "run_info.json").read_text())
    ckpt["hqsvc"] = run / "snapshots" / f"step_{start + length:07d}.pt"
    settings["hqsvc"] = dict(run="HT1", cooldown=COOLDOWN, fingerprint=info["fingerprint"],
                             n_singers=info["run"]["n_singers"], n_clips=info["run"]["n_clips"])
    print("hqsvc:", ckpt["hqsvc"], settings["hqsvc"])
if "hqsvc-release" in systems:
    ckpt["hqsvc-release"], settings["hqsvc-release"] = PRETRAIN / RELEASE_FILE, {}
earlier = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/ht1_infer/infer_meta.json", recursive=True)})
print("earlier outputs:", earlier or "none")
code = json.loads((ASSETS / "manifest.json").read_text())["code"]
jobs = {}
for s in systems:
    allowed = ALLOWED[s].split(",")
    sets = ",".join(x for x in (SETS.split(",") if SETS else allowed) if x in allowed)
    if sets:
        jobs[s] = Job(TESTSET, OUT, s, ckpt[s], sets=sets, skip_from=earlier, limit=LIMIT, deadline=DEADLINE,
                      settings=dict(settings[s], infer=INFER, reference="one clip per pair", code=code))

# %%
# features, once per clip: sources (content, F0, volume) and references (timbre)
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from scaling.preprocess import ENCODER_SR, PREFETCHED, _load_pair, extract, load_extractors
cfg = yaml.safe_load((CONFIG_DIR / "train.yaml").read_text(encoding="utf-8"))
set_numerics(cfg["numerics"])
clips = sorted({p[k] for j in jobs.values() for p in j.todo for k in ("src", "ref")})
feats, t0 = {}, time.time()
if clips:
    ex, _ = load_extractors(PRETRAIN, DEVICE)
    with ThreadPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as pool:     # decode and resample ahead of the GPU
        ahead, rest = deque(), iter(clips)
        for path in clips:
            while len(ahead) < 32 and (q := next(rest, None)) is not None:
                ahead.append(pool.submit(_load_pair, q))
            PREFETCHED[(path, SR)], PREFETCHED[(path, ENCODER_SR)] = ahead.popleft().result()
            f = extract(ex, path)
            PREFETCHED.clear()
            assert f is not None, f"feature extraction failed: {path}"
            feats[path] = {k: torch.from_numpy(f[k]) for k in ("vq", "f0", "vol", "spk")}
            if len(feats) % 100 == 0:
                print(f"features {len(feats)}/{len(clips)}", flush=True)
print(f"features of {len(clips)} clips in {time.time() - t0:.0f} s")


# %%
def weights(system):
    """The model of one system; the bare weights of a training snapshot go through a file, as in 04_export."""
    if system == "hqsvc-release":
        return load_model(cfg["model"], ckpt[system], True, DEVICE)
    ck = torch.load(ckpt[system], map_location="cpu", weights_only=False)       # our own snapshot file
    assert ck["run"] == "HT1" and ck["step"] == start + length and ck["fingerprint"] == info["fingerprint"], ckpt[system]
    assert len(ck["model"]) == RELEASE_N_KEYS and info["config"]["model"] == cfg["model"], "another model configuration"
    torch.save(ck["model"], "/tmp/ht1.pth")
    return load_model(cfg["model"], "/tmp/ht1.pth", False, DEVICE)


@torch.no_grad()
def convert(model, src, ref, key, seed):
    f = feats[src]
    x, f0, vol = (f[k].unsqueeze(0).to(DEVICE) for k in ("vq", "f0", "vol"))
    f0 = f0 * 2 ** (key / 12)
    torch.manual_seed(seed)
    mel = model(x, f0, vol, feats[ref]["spk"].to(DEVICE), gt_spec=None, infer=True, use_tqdm=False,
                vocoder=ex["vocoder"], **INFER)
    return ex["vocoder"].infer(mel, f0).squeeze().float().cpu().numpy()


for s, job in jobs.items():
    model = weights(s) if job.todo else None
    for p in job:
        job.save(p, convert(model, p["src"], p["ref"], p["key"], p["seed"]), SR)
    job.close()
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# %%
print((OUT / "STATUS.json").read_text())
sh(f"wc -l {OUT}/rows/*.jsonl; du -sh {OUT}")
