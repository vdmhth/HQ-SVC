"""Check that our training model equals the author's training model (CPU, ~1 min).

Our runs train ``HQ_SVC`` of branch ``main`` (the released class; it loads the released
checkpoint strictly) plus the shape fix in ``scaling/model.py``. The author's training
workflow (branch ``train``, ``configs/train_v2.0.0/facodec_film_mlp.yaml``) trains
``ControlSVC_v1``. This tool builds both from their own checkouts, copies the author's
initial weights into ours (four layers are renamed between the branches), runs the
training forward on one fixed batch and compares the six losses and all gradients.

    git worktree add ../HQ-SVC-train train        # author's training code (e079d90)
    python -m scaling.tools.check_author_equivalence --author_repo ../HQ-SVC-train

Each side runs in its own process because both checkouts use the package name ``utils``.
Modules that are imported but never called in this mode (fairseq, transformers,
pyworld, pytorch_msssim) are stubbed when absent; the stubs are printed. The mel
extractor is replaced by a fixed random projection (identical on both sides): the test
is about the model, not the vocoder.

Result on 2026-12-11 (torch 2.12 CPU): max |loss difference| 2.2e-7, max |gradient
difference| 1.2e-7 (float32 rounding). The author's class has 20 extra parameters
(``unit2ctrl.ca.*``, ``unit2ctrl.fusion.*``, ``unit2ctrl.style_head.*``) that receive no
gradient in this mode.
"""
import argparse
import importlib
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

MODE_AUTHOR = ["film_mlp", "infonce", "pred_f0", "no_style"]    # facodec_film_mlp.yaml
MODE_OURS = ["film_mlp", "infonce", "pred_f0"]                   # scaling/config/train.yaml
RENAME = {".f0_head.": ".f0_embed.", ".phase_head.": ".phase_embed.",
          ".volume_head.": ".volume_embed.", ".unit2ctrl.fuse.": ".unit2ctrl.film."}
LOSSES = ["ddsp", "diff", "spk", "mi", "style", "f0"]
TOL = 1e-5


def _import_with_stubs(module, attr):
    stubbed = []
    while True:
        try:
            return getattr(importlib.import_module(module), attr), stubbed
        except ModuleNotFoundError as e:
            if e.name in sys.modules or not e.name or e.name.split(".")[0] in ("utils", "scaling", "logger"):
                raise
            m = types.ModuleType(e.name)
            m.__getattr__ = lambda _a: object
            m.__path__ = []
            sys.modules[e.name] = m
            stubbed.append(e.name)


def _batch(torch):
    g = torch.Generator().manual_seed(11)
    B, T = 8, 62
    return dict(vq=torch.randn(B, T, 256, generator=g) * 3,
                f0=150 + 250 * torch.rand(B, T, generator=g),
                vol=torch.rand(B, T, generator=g) * 0.3,
                spk=torch.randn(B, 256, generator=g),            # = scaling/data.py shape
                mel=torch.randn(B, T, 128, generator=g) - 5,     # [B, T, 128]
                spk_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]))


class _Extractor:
    """Stand-in for vocoder.extract: frames of 512 samples -> 128 values."""

    def __init__(self, torch):
        self.W = torch.randn(512, 128, generator=torch.Generator().manual_seed(7)) / 512 ** 0.5

    def extract(self, wav):
        return wav.reshape(wav.shape[0], -1, 512) @ self.W


def side(which, repo, state_in, out):
    import os
    import torch
    sys.path[:0] = [repo, os.path.join(repo, "utils")]
    os.chdir(repo)
    from logger.utils import DotDict
    common = dict(use_tfm=True, guidance_scale=None, drop_rate=0.0, use_mi_loss=False, use_style_loss=False)
    if which == "author":
        cls, stubbed = _import_with_stubs("utils.models.models_v2_beta", "ControlSVC_v1")
        torch.manual_seed(0)
        model = cls(512, DotDict(mode=MODE_AUTHOR, encoder_out_channels=None, **common))
    else:
        from scaling.common import stub_unused_modules
        stubbed = stub_unused_modules()
        from scaling.model import build_model
        model = build_model(dict(mode=MODE_OURS, hop_size=512, **common), "cpu")
        src = torch.load(state_in, weights_only=False)
        ren = {_rename(k): v for k, v in src.items()}
        mine = model.state_dict()
        extra = sorted(k for k in ren if k not in mine)
        missing = sorted(k for k in mine if k not in ren)
        assert not missing, f"our parameters missing in the author's model: {missing}"
        model.load_state_dict({k: v for k, v in ren.items() if k in mine}, strict=True)
    x, voc = _batch(torch), _Extractor(torch)
    res = {}
    for train_mode in (False, True):
        model.train(train_mode)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(123)
        if which == "author":
            out_t = model(x["vq"], x["f0"], x["vol"], x["spk"], x["spk_id"], None, gt_spec=x["mel"],
                          infer=False, k_step=100, vocoder=voc, use_ssim_loss=False, use_ssa=False, facodec=None)
            ddsp, ssim, diff, spk, mi, style, f0 = out_t[:7]
            losses = [ddsp, diff, spk, mi, style, f0]
            others = float(ssim + sum(out_t[7:]))
        else:
            losses = list(model(x["vq"], x["f0"], x["vol"], x["spk"], spk_id=x["spk_id"],
                                gt_spec=x["mel"].transpose(1, 2), infer=False, k_step=100, vocoder=voc))
            others = 0.0
        sum(losses).backward()
        grads = {(_rename(k) if which == "author" else k): p.grad.detach().clone()
                 for k, p in model.named_parameters() if p.grad is not None}
        res[train_mode] = dict(losses=[float(l) for l in losses], others=others, grads=grads)
    payload = dict(stubbed=stubbed, res=res)
    if which == "author":
        torch.save(model.state_dict(), state_in)
    else:
        payload["extra_author_params"] = extra
    torch.save(payload, out)


def _rename(k):
    for a, b in RENAME.items():
        k = k.replace(a, b)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author_repo", required=True, help="checkout of branch 'train' (author's training code)")
    ap.add_argument("--ours_repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--_side", choices=["author", "ours"], help=argparse.SUPPRESS)
    ap.add_argument("--_state", help=argparse.SUPPRESS)
    ap.add_argument("--_out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._side:
        side(args._side, args.author_repo if args._side == "author" else args.ours_repo, args._state, args._out)
        return

    import torch
    with tempfile.TemporaryDirectory() as tmp:
        state, a_out, o_out = (str(Path(tmp) / n) for n in ("state.pt", "author.pt", "ours.pt"))
        for who, out in (("author", a_out), ("ours", o_out)):
            subprocess.run([sys.executable, "-m", "scaling.tools.check_author_equivalence",
                            "--author_repo", args.author_repo, "--ours_repo", args.ours_repo,
                            "--_side", who, "--_state", state, "--_out", out],
                           check=True, cwd=args.ours_repo)
        A, O = torch.load(a_out, weights_only=False), torch.load(o_out, weights_only=False)
    report = dict(stubbed_author=A["stubbed"], stubbed_ours=O["stubbed"],
                  author_params_not_in_ours=O["extra_author_params"])
    ok = True
    for tm in (False, True):
        a, o = A["res"][tm], O["res"][tm]
        dl = max(abs(x - y) for x, y in zip(a["losses"], o["losses"]))
        assert set(a["grads"]) == set(o["grads"]), set(a["grads"]) ^ set(o["grads"])
        dg = max((a["grads"][k] - o["grads"][k]).abs().max().item() for k in o["grads"])
        report["train" if tm else "eval"] = dict(losses_ours=dict(zip(LOSSES, o["losses"])),
                                                  author_other_losses=a["others"],
                                                  max_abs_loss_diff=dl, max_abs_grad_diff=dg)
        ok &= dl < TOL and dg < TOL and a["others"] == 0.0
    report["equivalent"] = ok
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
