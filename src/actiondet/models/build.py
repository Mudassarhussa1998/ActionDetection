"""Build the model from the `model:` section of a train config, and fetch pretrained weights."""
from __future__ import annotations

import urllib.request
from pathlib import Path

from actiondet.models.fusion import FuseMambaPose
from actiondet.models.ssm import set_scan_backend
from actiondet.models.videomamba import load_videomamba_pretrained
from actiondet.utils.common import get_logger, resolve

log = get_logger("model")
HF_BASE = "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/"
RGB_PRESETS = {"tiny": (192, 24), "small": (384, 24), "middle": (576, 32)}


def fetch_pretrained(name: str, cache_dir: str = "pretrained") -> Path:
    """Download an OpenGVLab VideoMamba checkpoint (by file name) into pretrained/ if missing."""
    dst = resolve(cache_dir) / name
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        log.info("downloading %s ...", name)
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(HF_BASE + name, tmp)
        tmp.replace(dst)
    return dst


def build_model(mcfg: dict, num_classes: int, data_clip: dict):
    set_scan_backend(mcfg.get("scan_backend", "auto"))
    dim, depth = RGB_PRESETS[mcfg.get("rgb_size", "tiny")]
    ckpt = bool(mcfg.get("grad_checkpoint", True))
    rgb = dict(img_size=data_clip["size"], num_frames=data_clip["num_frames"], patch=16,
               tubelet=int(mcfg.get("tubelet", 1)), dim=dim, depth=depth,
               drop_path=float(mcfg.get("drop_path", 0.1)), use_checkpoint=ckpt)
    pose = dict(num_frames=data_clip["num_frames"], max_persons=data_clip["max_persons"],
                dim=int(mcfg.get("pose_dim", 128)), depth=int(mcfg.get("pose_depth", depth)),
                drop_path=float(mcfg.get("drop_path", 0.1)), use_checkpoint=ckpt)
    model = FuseMambaPose(mcfg.get("mode", "rgb_pose"), num_classes, rgb, pose, float(mcfg.get("fc_drop", 0.5)))

    pre = mcfg.get("pretrained")
    if pre:
        path = Path(pre) if Path(pre).exists() else fetch_pretrained(pre)
        for name, branch in (("rgb", model.rgb), ("rgb_t", model.rgb_t)):
            if branch is not None:
                res = load_videomamba_pretrained(branch, str(path))
                log.info("loaded %s into %s branch (missing %d, unexpected %d)", path.name, name,
                         len(res["missing"]), len(res["unexpected"]))
                if res["missing"] or res["unexpected"]:
                    log.warning("missing: %s unexpected: %s", res["missing"][:5], res["unexpected"][:5])
    n = sum(p.numel() for p in model.parameters())
    log.info("model %s: %.2f M parameters", model.mode, n / 1e6)
    return model
