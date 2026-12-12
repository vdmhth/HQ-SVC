"""Build the released HQ-SVC architecture (``utils.models.models_v2_beta.HQ_SVC``)."""
from pathlib import Path

import torch

from scaling.common import setup_repo_imports, stub_unused_modules

# keys present in the released checkpoint for modules the released class no longer has
RELEASE_UNUSED_PREFIXES = ("ddsp_model.unit2ctrl.ca.", "ddsp_model.unit2ctrl.fusion.")
RELEASE_N_UNUSED = 17
RELEASE_N_KEYS = 289


def _squeeze_time(x):
    return x.mean(dim=1) if x.dim() == 3 else x


def apply_training_shape_fix(model):
    """Training-path shape fix, identical to upstream commit c6ff242 (branch ``train``).

    In the released ``HQ_SVC.forward(infer=False)`` the timbre embedding has shape
    [B, 1, 256]. ``infonce_loss`` then fails ([B, 1, 256] @ [256, 1, B]) and
    ``f0_predictor`` returns [B, 1, 1], which ``get_f0_loss`` silently broadcasts against
    [B, 1] into a B x B loss. Upstream fixed both by averaging over dim 1 (a squeeze here).
    We apply the same fix without editing ``utils/``: a wrapper around ``infonce_loss`` and
    a forward pre-hook on ``f0_predictor``. Parameters and the inference path (2-D inputs)
    are unchanged.
    """
    import utils.models.models_v2_beta as mv
    if not getattr(mv.infonce_loss, "_scaling_fix", False):
        original = mv.infonce_loss

        def infonce_loss(spk_embeddings, spk_ids, temperature=0.1, supervised=True):
            return original(_squeeze_time(spk_embeddings), spk_ids, temperature, supervised)

        infonce_loss._scaling_fix = True
        mv.infonce_loss = infonce_loss
    if hasattr(model, "f0_predictor"):
        model.f0_predictor.register_forward_pre_hook(lambda _m, inp: (_squeeze_time(inp[0]),) + tuple(inp[1:]))
    return model


def build_model(model_cfg, device):
    setup_repo_imports()
    from logger.utils import DotDict
    from utils.models.models_v2_beta import HQ_SVC
    args = DotDict({k: v for k, v in model_cfg.items() if k != "hop_size"})
    model = HQ_SVC(model_cfg["hop_size"], args).to(device)
    return apply_training_shape_fix(model)


def build_vocoder(device):
    """Vocoder object of the repository; training only uses its mel extractor."""
    stub_unused_modules()
    setup_repo_imports()
    from utils.vocoder import Vocoder
    return Vocoder(vocoder_type="nsf-hifigan", vocoder_ckpt="utils/pretrain/nsf_hifigan/model", device=device)


def load_release_strict(model, ckpt_path):
    """Load the released checkpoint with strict key matching (architecture check)."""
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    unused = [k for k in sd if k.startswith(RELEASE_UNUSED_PREFIXES)]
    assert len(unused) == RELEASE_N_UNUSED, f"expected {RELEASE_N_UNUSED} unused keys, got {len(unused)}"
    sd = {k: v for k, v in sd.items() if k not in unused}
    model.load_state_dict(sd, strict=True)
    assert len(sd) == RELEASE_N_KEYS == len(model.state_dict()), (len(sd), len(model.state_dict()))
    return model


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def release_checkpoint(pretrain_dir):
    return Path(pretrain_dir) / "250000_step_val_loss_0.50.pth"
