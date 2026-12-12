"""Check that our training loop makes the same updates as the author's (CPU, ~2 min).

Runs a few updates twice from the same initial weights on the same clips and crops:

  author  the unmodified ``train()`` of ``train_v2.0.0_beta.py`` (branch ``train``) with its
          own config ``configs/train_v2.0.0/facodec_film_mlp.yaml``, its model
          ``ControlSVC_v1``, and batches made by its own ``StyleAudioDataset.get_data`` +
          the default collate of its DataLoader;
  ours    ``scaling.train.make_optimizer`` + ``scaling.train.train_step`` (the functions a
          real run calls), ``HQ_SVC`` of ``main``, and batches from ``scaling.data``
          (``WeightedPKStream`` + ``FeatureBank.gather``) under ``scaling/config/train.yaml``.

and compares the six losses of every update and all weights after the last update.

    git worktree add ../HQ-SVC-train train
    python -m scaling.tools.check_author_loop --author_repo ../HQ-SVC-train

What is held fixed on purpose (these are the intended differences, GUIDELINES 6.3 / 6.6):
the clips and crop starts of each batch are taken from our sampler and handed to the
author's ``get_data`` (its ``random.uniform`` is replaced by the planned start). The
torch RNG is reseeded before every forward on both sides, so the diffusion noise is
identical. The mel extractor is a fixed random projection (as in
check_author_equivalence). Only the author's side effects are disabled: the CAM++
speaker model used for validation, the tensorboard ``Saver`` and validation itself
(``steps_per_save = 0``).

The author's branch at e079d90 cannot train as committed: the loop transposes the
target mel to [B, 128, T], and commit c6ff242 removed the transpose back inside
``ControlSVC_v1.forward``, so ``mse_loss`` fails on the first update. The tool records
that failure, then restores the removed line (a forward pre-hook that transposes
``gt_spec`` back) for the comparison. ``HQ_SVC`` of ``main`` still has that line.

Weights are compared through the whole update dW = W_after - W_before: in the first
Adam steps each update is about lr * sign(grad), so a parameter whose gradient is ~0 can
flip sign under float32 rounding and differ by ~lr, while dW as a whole agrees. As a
negative control, our loop is also run with the LR 1 % higher.

Result on 2026-12-12 (torch 2.12 CPU, 3 updates, batch 8): the author's loop as committed
fails with "size of tensor a (128) must match the size of tensor b (62)"; with the line
restored, losses agree to 1.3e-6 (relative), ||dW_author - dW_ours|| / ||dW_ours|| =
2.8e-5 vs 4.0e-2 for the LR + 1 % control, and 3 of 60 M weights differ by more than 1e-6.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

from scaling.tools.check_author_equivalence import _Extractor, _import_with_stubs, _rename

SEED = 1234
P, K, CROP = 2, 4, 62
N_SINGERS, CLIPS_PER_SINGER = 3, 5
SEED_BASE = 10_000            # torch seed before forward k = SEED_BASE + k (both sides)
LOSS_RTOL = 1e-5             # float32 rounding of the forward
UPDATE_RTOL = 1e-3           # ||dW_author - dW_ours|| / ||dW_ours||, dW = weights after - before
CONTROL_LR_SCALE = 1.01      # negative control: our loop with the LR 1 % higher


# ---------------------------------------------------------------------------- fixture
def make_fixture(tmp, steps):
    """Random features in our part format + the batch plan from our sampler."""
    import numpy as np
    from scaling.data import FeatureBank, WeightedPKStream
    from scaling.preprocess import write_part
    rng = np.random.default_rng(0)
    ids, feats, spk_of = [], [], {}
    for s in range(N_SINGERS):
        for c in range(CLIPS_PER_SINGER):
            T = int(rng.integers(100, 220))
            cid = f"s{s}/c{c}"
            ids.append(cid)
            spk_of[cid] = s
            feats.append(dict(mel=rng.uniform(-10, 0, (T, 128)).astype(np.float32),
                              vq=(rng.normal(0, 3, (T, 256))).astype(np.float32),
                              f0=(220 * np.exp(rng.normal(0, 0.2, T))).astype(np.float32),
                              vol=rng.uniform(0, 0.3, T).astype(np.float32),
                              spk=rng.normal(0, 1, 256).astype(np.float32), voiced=1.0))
    fdir = Path(tmp) / "features"
    fdir.mkdir(parents=True)
    write_part(fdir / "part_00000.npz", ids, feats)
    bank = FeatureBank([fdir], ids, spk_of, device="cpu")
    stream = WeightedPKStream(bank, SEED, P, K, CROP)
    plan = []
    for t in range(steps):
        ci, st = stream.batch(t)
        plan.append([[bank.clip_ids[i], int(s)] for i, s in zip(ci, st)])
    json.dump(dict(ids=ids, spk_of=spk_of, plan=plan, features=str(fdir)),
              open(Path(tmp) / "fixture.json", "w"))


def _seed_hook(model):
    counter = {"k": 0}

    def hook(_m, _inp):
        import torch
        torch.manual_seed(SEED_BASE + counter["k"])
        counter["k"] += 1
    model.register_forward_pre_hook(hook)


def _record_hook(model, store):
    def hook(_m, _inp, out):
        if isinstance(out, tuple) and len(out) >= 6:
            store.append([float(v) for v in out])
    model.register_forward_hook(hook)


# ---------------------------------------------------------------------------- author side
def _load_author_train(repo):
    path = Path(repo) / "train_v2.0.0_beta.py"
    stubbed = []
    while True:
        spec = importlib.util.spec_from_file_location("author_train", path)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            return mod, stubbed
        except ModuleNotFoundError as e:
            top = (e.name or "").split(".")[0]
            if not e.name or e.name in sys.modules or top in ("utils", "scaling", "logger", "make_parser"):
                raise
            stub = types.ModuleType(e.name)
            stub.__getattr__ = lambda _a: object
            stub.__path__ = []
            sys.modules[e.name] = stub
            stubbed.append(e.name)


def author_side(repo, tmp, phase):
    import os
    import torch
    sys.path[:0] = [repo, os.path.join(repo, "utils")]
    os.chdir(repo)
    from logger.utils import load_config
    args = load_config(os.path.join(repo, "configs", "train_v2.0.0", "facodec_film_mlp.yaml"))
    assert args.model_name == "v2.0.0", args.model_name           # -> load_controlsvc_v1
    ControlSVC_v1, stubbed = _import_with_stubs("utils.models.models_v2_beta", "ControlSVC_v1")

    if phase == "init":
        torch.manual_seed(0)
        torch.save(ControlSVC_v1(args.hop_size, args).state_dict(), Path(tmp) / "init_author.pt")
        return

    saver_mod = types.ModuleType("logger.saver")      # tensorboard logger; replaced below anyway
    saver_mod.Saver = object
    sys.modules["logger.saver"] = saver_mod
    mod, stubbed_train = _load_author_train(repo)
    stubbed_train = stubbed_train + ["logger.saver (tensorboard)"]
    import utils.data_loader_beta as dl
    fx = json.load(open(Path(tmp) / "fixture.json"))
    with np_load(fx["features"]) as z:
        parts = {k: z[k] for k in z.files}
    offs = [0]
    for n in parts["lengths"]:
        offs.append(offs[-1] + int(n))
    row = {c: i for i, c in enumerate(str(x) for x in parts["clip_ids"])}

    def buffer(cid):                         # what StyleAudioDataset.__init__ stores per clip
        i = row[cid]
        a, b = offs[i], offs[i + 1]
        t = lambda k: torch.from_numpy(parts[k][a:b].copy())
        return dict(duration=(b - a) * args.hop_size / args.sample_rate, wav_44k=None, mel_44k=t("mel"),
                    vq_post=t("vq"), spk=torch.from_numpy(parts["spk"][i:i + 1].copy()), f0=t("f0"),
                    vol=t("vol"), text=None, style=None, spk_id=fx["spk_of"][cid])

    ds = object.__new__(dl.StyleAudioDataset)
    ds.__dict__.update(wav_sec=args.wav_sec, hop_size=args.hop_size, whole_audio=False,
                       sample_rate=args.sample_rate, nsf=bool(args.nsf), mode="train", use_text=args.use_text,
                       use_spk_id=args.use_spk_id, use_prompt_label=args.use_prompt_label,
                       categories={}, style_mapping={})
    frame_res = args.hop_size / 16000                # the author's crop arithmetic
    planned = []

    class PlannedRandom:                             # get_data draws idx_from = uniform(0, dur - 2.1)
        def uniform(self, _a, _b):
            return (planned.pop(0) + 0.5) * frame_res

        def __getattr__(self, name):
            import random
            return getattr(random, name)

    dl.random = PlannedRandom()
    batches = []
    for step in fx["plan"]:
        items = []
        for cid, start in step:
            planned.append(start)
            items.append(ds.get_data(f"fixture/audio/{cid}.wav", buffer(cid), "train"))
        batches.append(torch.utils.data.default_collate(items))
    assert batches[0]["mel_44k"].shape[1] == CROP, batches[0]["mel_44k"].shape

    class Saver:                                     # tensorboard logger -> no-op
        def __init__(self, *_a, initial_global_step=0, **_k):
            self.global_step = initial_global_step

        def global_step_increment(self):
            self.global_step += 1

        def log_value(self, *_a, **_k):
            pass

    init = torch.load(Path(tmp) / "init_author.pt", weights_only=False)
    holder = {}

    def load_controlsvc_v1(mode="train", model_path=None, device="cuda", hop_size=512, args=None):
        net = ControlSVC_v1(hop_size, args).to(device)
        net.load_state_dict(init, strict=True)
        net.train()
        _seed_hook(net)
        holder["losses"] = []
        _record_hook(net, holder["losses"])
        if holder.get("restore_transpose"):
            def back(_m, a, kw):                       # the line c6ff242 removed
                if kw.get("gt_spec") is not None and kw["gt_spec"].shape[1] == 128:
                    kw["gt_spec"] = kw["gt_spec"].permute(0, 2, 1)
                return a, kw
            net.register_forward_pre_hook(back, with_kwargs=True)
        holder["net"] = net
        return net

    mod.Saver = Saver
    mod.build_model = lambda *a, **k: (None, None, None)          # CAM++ for validation only
    mod.load_controlsvc_v1 = load_controlsvc_v1
    args.device, args.steps_per_save, args.ckpt_dir = "cpu", 0, str(Path(tmp) / "author_ckpt")
    vocoder = _Extractor(torch)

    out = dict(stubbed=sorted(set(stubbed + stubbed_train)))
    holder["restore_transpose"] = False
    args.max_steps = 1
    try:
        mod.train(vocoder, (batches[:1], []), 1, args)
        out["as_committed"] = "ran"
    except Exception as e:                                         # expected at e079d90
        out["as_committed"] = f"{type(e).__name__}: {e}"

    holder["restore_transpose"] = True
    args.max_steps = len(batches)
    mod.train(vocoder, (batches, []), 1, args)
    out["losses"] = holder["losses"]
    out["config"] = dict(lr=args.learning_rate, betas=[args.adam_b1, args.adam_b2], batch_size=args.batch_size,
                         k_step_max=args.k_step_max, mode=list(args.mode))
    torch.save(dict(out=out, state={_rename(k): v for k, v in holder["net"].state_dict().items()}),
               Path(tmp) / "author.pt")


def np_load(path):
    import numpy as np
    return np.load(Path(path) / "part_00000.npz")


# ---------------------------------------------------------------------------- our side
def ours_side(tmp, lr_scale=1.0, out_name="ours.pt"):
    import torch
    import yaml
    from scaling.common import CONFIG_DIR, stub_unused_modules
    from scaling.data import FeatureBank
    from scaling.model import build_model
    from scaling.train import make_optimizer, train_step
    stubbed = stub_unused_modules()
    cfg = yaml.safe_load(open(CONFIG_DIR / "train.yaml"))
    fx = json.load(open(Path(tmp) / "fixture.json"))
    model = build_model(cfg["model"], "cpu")
    init = {_rename(k): v for k, v in torch.load(Path(tmp) / "init_author.pt", weights_only=False).items()}
    mine = model.state_dict()
    model.load_state_dict({k: v for k, v in init.items() if k in mine}, strict=True)
    model.train()
    _seed_hook(model)
    opt = make_optimizer(model, cfg["optim"])
    bank = FeatureBank([fx["features"]], fx["ids"], fx["spk_of"], device="cpu")
    pos = {c: i for i, c in enumerate(bank.clip_ids)}
    voc, losses = _Extractor(torch), []
    for step in fx["plan"]:
        x = bank.gather([pos[c] for c, _ in step], [s for _, s in step], cfg["batch"]["crop_frames"], "cpu")
        ls, _ = train_step(model, opt, voc, x, cfg["k_step_max"], cfg["optim"]["lr"] * lr_scale)
        losses.append([float(v) for v in ls])
    torch.save(dict(out=dict(stubbed=stubbed, losses=losses,
                             config=dict(lr=cfg["optim"]["lr"], betas=cfg["optim"]["betas"],
                                         eps=cfg["optim"]["eps"], weight_decay=cfg["optim"]["weight_decay"],
                                         k_step_max=cfg["k_step_max"], mode=cfg["model"]["mode"])),
                    state=model.state_dict()), Path(tmp) / out_name)


# ---------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author_repo", required=True, help="checkout of branch 'train' (author's training code)")
    ap.add_argument("--ours_repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--_side", choices=["author-init", "author-train", "ours", "ours-control"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--_tmp", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._side == "ours":
        return ours_side(args._tmp)
    if args._side == "ours-control":
        return ours_side(args._tmp, CONTROL_LR_SCALE, "ours_control.pt")
    if args._side:
        return author_side(args.author_repo, args._tmp, args._side.split("-")[1])

    import torch
    with tempfile.TemporaryDirectory() as tmp:
        make_fixture(tmp, args.steps)
        for side in ("author-init", "ours", "ours-control", "author-train"):
            subprocess.run([sys.executable, "-m", "scaling.tools.check_author_loop", "--author_repo",
                            args.author_repo, "--ours_repo", args.ours_repo, "--_side", side, "--_tmp", tmp],
                           check=True, cwd=args.ours_repo)
        A = torch.load(Path(tmp) / "author.pt", weights_only=False)
        O = torch.load(Path(tmp) / "ours.pt", weights_only=False)
        C = torch.load(Path(tmp) / "ours_control.pt", weights_only=False)
        init = {_rename(k): v for k, v in torch.load(Path(tmp) / "init_author.pt", weights_only=False).items()}
    a_l, o_l = A["out"]["losses"], O["out"]["losses"]
    assert len(a_l) == len(o_l) == args.steps, (len(a_l), len(o_l))
    # author's tuple: ddsp, ssim, diff, spk, mi, style, f0, 3 x distill, ortho
    a_six = [[l[0], l[2], l[3], l[4], l[5], l[6]] for l in a_l]
    a_rest = max(abs(l[1]) + sum(abs(v) for v in l[7:]) for l in a_l)
    dl = max(abs(x - y) / max(abs(y), 1.0) for a, o in zip(a_six, o_l) for x, y in zip(a, o))
    keys = [k for k, v in O["state"].items() if v.is_floating_point()]
    d_ours = torch.cat([(O["state"][k] - init[k]).double().flatten() for k in keys])

    def update_err(X):
        d = torch.cat([(X["state"][k] - init[k]).double().flatten() for k in keys])
        return float((d - d_ours).norm() / d_ours.norm())

    err_author, err_control = update_err(A), update_err(C)
    dw = torch.cat([(A["state"][k] - O["state"][k]).abs().flatten() for k in keys])
    report = dict(
        steps=args.steps, batch=P * K, crop_frames=CROP,
        author_as_committed=A["out"]["as_committed"],
        author_config=A["out"]["config"], ours_config=O["out"]["config"],
        stubbed=dict(author=A["out"]["stubbed"], ours=O["out"]["stubbed"]),
        losses_ours=[dict(zip(["ddsp", "diff", "spk", "mi", "style", "f0"], l)) for l in o_l],
        author_other_losses_max=a_rest,
        max_rel_loss_diff=dl,
        update_rel_err_author_vs_ours=err_author,
        update_rel_err_control_vs_ours=err_control,
        weights_after_last_step=dict(max_abs_diff=float(dw.max()),
                                     fraction_abs_diff_above_1e6=float((dw > 1e-6).double().mean())))
    report["equivalent"] = bool(dl < LOSS_RTOL and err_author < UPDATE_RTOL and err_author < err_control / 10
                                and a_rest == 0.0)
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["equivalent"] else 1)


if __name__ == "__main__":
    main()
