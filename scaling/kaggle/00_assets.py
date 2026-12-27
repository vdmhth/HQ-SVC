# %% [markdown]
# # HQ-SVC scaling · 00 assets (internet ON, CPU)
#
# Downloads everything the offline notebooks need into `/kaggle/working/assets`:
# the code at a fixed commit, the pretrained files of the HQ-SVC release (FACodec,
# RMVPE, NSF-HiFiGAN, released checkpoint), two pure-Python wheels, a pyworld wheel built for
# this image, and the torch.hub cache of the two speaker encoders of 07_eval (ReDimNet-b6,
# ReDimNet2-b6: code and weights), so that 05-07 run offline. Save the version and attach its
# output to every other notebook as `hqsvc-scaling-assets`.

# %%
REPO_URL = "https://github.com/vdmhth/HQ-SVC.git"
REF = "main"                             # branch or tag to clone (use the release tag for paper runs)
HF_REPO = "shawnpi/HQ-SVC"
WHEELS = ["local-attention==1.9.3", "einops==0.8.0"]   # versions pinned in requirements.txt
PYWORLD = "pyworld==0.3.5"

# %%
import hashlib, json, shutil, subprocess
from pathlib import Path

OUT = Path("/kaggle/working/assets")
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True).stdout.strip()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# code
sh(f"git clone --depth 1 --branch {REF} {REPO_URL} {OUT}/HQ-SVC")
commit = sh(f"git -C {OUT}/HQ-SVC rev-parse HEAD")
shutil.rmtree(OUT / "HQ-SVC" / ".git")
(OUT / "HQ-SVC" / "COMMIT").write_text(commit + "\n")      # recorded by every session (common.git_info)
print("code commit", commit)

# wheels
sh(f"pip download --no-deps -d {OUT}/wheels " + " ".join(WHEELS))
# pyworld: WORLD F0 for the Eq. 6 transpose and the pitch metrics (eval only); compiled: a
# binary wheel from PyPI if there is one for this Python, else built here from the sdist
# (the offline notebooks run on the same image).
try:
    sh(f"pip download --no-deps --only-binary=:all: -d {OUT}/wheels {PYWORLD}")
except subprocess.CalledProcessError as e:
    print("no pyworld binary wheel on PyPI, building it:", e.stderr[-200:].strip())
    sh(f"pip wheel --no-deps -w {OUT}/wheels {PYWORLD}")
assert list((OUT / "wheels").glob("pyworld-*.whl")), "no pyworld wheel"
sh(f"pip install --no-index --no-deps --find-links {OUT}/wheels pyworld -q")
print("pyworld", sh("python -c 'import importlib.metadata as m; print(m.version(\"pyworld\"))'"))

# speaker encoders of 07_eval: torch.hub cache (repo code + weights), loaded offline with
# --torch_hub (scaling.eval_common.use_local_hub)
import sys
import torch
sys.path.insert(0, str(OUT / "HQ-SVC"))
from scaling.eval_common import ENC_HUB, hub_repo_dir, hub_weight_file
HUB = OUT / "torch_hub"
torch.hub.set_dir(str(HUB))
hub = {}
for name, h in ENC_HUB.items():
    owner, repo = h["repo"].split("/")
    tmp = HUB / f"_clone_{repo}"
    sh(f"git clone --depth 1 https://github.com/{h['repo']}.git {tmp}")    # default branch
    enc_commit = sh(f"git -C {tmp} rev-parse HEAD")
    shutil.rmtree(tmp / ".git")
    tmp.rename(HUB / f"{owner}_{repo}_{enc_commit[:12]}")
    d = hub_repo_dir(HUB, name)
    torch.hub.load(str(d), h["entry"], source="local", **h["kwargs"])     # downloads the weights
    w = HUB / "checkpoints" / hub_weight_file(name)
    hub[name] = dict(repo=h["repo"], dir=d.name, commit=enc_commit, weights=w.name, sha256=sha256(w))
    print(name, hub[name])
for p in list(HUB.rglob("__pycache__")):
    shutil.rmtree(p)

# pretrained files of the release
from huggingface_hub import HfApi, snapshot_download
rev = HfApi().model_info(HF_REPO).sha
snapshot_download(HF_REPO, revision=rev, allow_patterns=["utils/pretrain/*"], local_dir=str(OUT / "hf"))
shutil.move(str(OUT / "hf" / "utils" / "pretrain"), str(OUT / "pretrain"))
shutil.rmtree(OUT / "hf")
files = {str(p.relative_to(OUT / "pretrain")): sha256(p) for p in sorted((OUT / "pretrain").rglob("*")) if p.is_file()}
for k, v in files.items():
    print(f"{v[:16]}  {k}")
need = {"ns3_facodec_encoder_v2.bin", "ns3_facodec_decoder_v2.bin", "rmvpe/model.pt",
        "nsf_hifigan/model", "nsf_hifigan/config.json", "250000_step_val_loss_0.50.pth"}
assert need <= set(files), need - set(files)

(OUT / "manifest.json").write_text(json.dumps(dict(
    code={"repo": REPO_URL, "ref": REF, "commit": commit},
    hf={"repo": HF_REPO, "revision": rev, "sha256": files},
    wheels=sorted(p.name for p in (OUT / "wheels").iterdir()), torch_hub=hub), indent=2))
print(sh(f"du -sh {OUT}"))
