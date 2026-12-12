"""Environment check + speed benchmark (run first in every new Kaggle image).

1. builds the training model and loads the released checkpoint with strict key matching
   (proves the architecture is the released HQ-SVC);
2. runs ``--bench_steps`` training steps on random inputs of the real batch shape and
   reports it/s and peak GPU memory (used to plan sessions).

    python -m scaling.check_setup --pretrain_dir /kaggle/input/.../pretrain --bench_steps 50
"""
import argparse
import time

import torch
import yaml

from scaling.common import CONFIG_DIR, env_info, link_pretrain
from scaling.model import build_model, build_vocoder, load_release_strict, n_params, release_checkpoint
from scaling.train import LOSS_NAMES, forward_losses, set_numerics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain_dir", required=True)
    ap.add_argument("--config", default=str(CONFIG_DIR / "train.yaml"))
    ap.add_argument("--bench_steps", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    print(env_info())
    device = torch.device(args.device)
    set_numerics(cfg["numerics"])
    link_pretrain(args.pretrain_dir)

    model = build_model(cfg["model"], device)
    load_release_strict(model, release_checkpoint(args.pretrain_dir))
    print(f"[OK] released checkpoint loads strictly: {n_params(model) / 1e6:.2f} M parameters")
    if args.bench_steps <= 0:
        return

    torch.manual_seed(0)
    model = build_model(cfg["model"], device)
    vocoder = build_vocoder(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"])
    b, t = cfg["batch"]["P"] * cfg["batch"]["K"], cfg["batch"]["crop_frames"]
    x = dict(vq=torch.randn(b, t, 256, device=device), f0=torch.full((b, t), 220.0, device=device),
             vol=torch.full((b, t), 0.05, device=device), spk=torch.randn(b, 256, device=device),
             spk_id=torch.arange(b, device=device) // cfg["batch"]["K"],
             mel=torch.rand(b, t, 128, device=device) * 10 - 10)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(args.bench_steps + 5):
        if i == 5:                                   # warm-up excluded
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        losses = forward_losses(model, vocoder, x, cfg["k_step_max"])
        sum(losses).backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ips = args.bench_steps / (time.time() - t0)
    print(f"[bench] {ips:.2f} it/s at batch {b} x {t} frames -> 250k steps in {250_000 / ips / 3600:.1f} h")
    print("        losses:", {k: round(float(v), 4) for k, v in zip(LOSS_NAMES, losses)})
    if device.type == "cuda":
        print(f"        peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
