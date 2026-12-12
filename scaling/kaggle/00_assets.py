# %% [markdown]
# # HQ-SVC scaling · 00 assets (internet ON, CPU)
#
# Downloads everything the offline notebooks need into `/kaggle/working/assets`:
# the code at a fixed commit, the pretrained files of the HQ-SVC release (FACodec,
# RMVPE, NSF-HiFiGAN, released checkpoint) and two pure-Python wheels. Save the
# version and attach its output to every other notebook as `hqsvc-scaling-assets`.

# %%
REPO_URL = "https://github.com/vdmhth/HQ-SVC.git"
REF = "main"                       # branch or tag to clone (use the release tag for paper runs)
HF_REPO = "shawnpi/HQ-SVC"
WHEELS = ["local-attention==1.9.3", "einops==0.8.0"]   # versions pinned in requirements.txt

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
print("code commit", commit)

# wheels
sh(f"pip download --no-deps -d {OUT}/wheels " + " ".join(WHEELS))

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
    wheels=sorted(p.name for p in (OUT / "wheels").iterdir())), indent=2))
print(sh(f"du -sh {OUT}"))
