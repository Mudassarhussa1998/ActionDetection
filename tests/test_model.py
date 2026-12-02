"""Model + training tests on CPU with tiny dimensions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from actiondet.data import frames as frames_mod
from actiondet.data.manifest import build_manifest, write_manifest
from actiondet.models import build_model
from actiondet.models.fusion import FuseMambaPose
from actiondet.models.ssm import BiMamba, selective_scan_ref, selective_scan_torch
from actiondet.models.videomamba import RGBBranch, load_videomamba_pretrained
from actiondet.train import load_train_config, train

ROOT = Path(__file__).resolve().parents[1]
TINY_RGB = dict(img_size=32, num_frames=4, patch=16, tubelet=1, dim=32, depth=3, drop_path=0.1, use_checkpoint=True)
TINY_POSE = dict(num_frames=4, max_persons=2, dim=16, depth=3, drop_path=0.1, use_checkpoint=True)


@pytest.mark.parametrize("L,chunk", [(1, None), (17, None), (64, 7), (100, 100)])
def test_scan_matches_reference(L, chunk):
    torch.manual_seed(L)
    b, d, n = 2, 6, 4
    args = (torch.randn(b, d, L), torch.randn(b, d, L), -torch.rand(d, n) * 10, torch.randn(b, n, L),
            torch.randn(b, n, L), torch.randn(d), torch.randn(b, d, L), torch.randn(d), True)
    torch.testing.assert_close(selective_scan_torch(*args, chunk=chunk), selective_scan_ref(*args), atol=1e-4, rtol=1e-4)


def test_scan_stable_for_large_decay():
    b, d, n, L = 1, 4, 4, 50
    y = selective_scan_torch(torch.randn(b, d, L), torch.full((b, d, L), 20.0), -torch.full((d, n), 1e3),
                             torch.randn(b, n, L), torch.randn(b, n, L), delta_softplus=True)
    assert torch.isfinite(y).all()


def test_bimamba_is_bidirectional():
    torch.manual_seed(0)
    m = BiMamba(16).eval()
    x = torch.randn(1, 10, 16)
    x2 = x.clone()
    x2[:, -1] += 1.0  # changing the LAST token must affect the FIRST output (backward scan)
    assert not torch.allclose(m(x)[:, 0], m(x2)[:, 0])


@pytest.mark.parametrize("mode", ["rgb_pose", "rgb_rgb", "rgb", "pose"])
def test_modes_forward_backward(mode):
    torch.manual_seed(0)
    m = FuseMambaPose(mode, 3, TINY_RGB, TINY_POSE).train()
    video, pose = torch.randn(2, 3, 4, 32, 32), torch.rand(2, 4, 2, 17, 3)
    mask = torch.tensor([[[True, False]] * 4, [[True, True]] * 4])
    out = m(video=video, pose=pose, pose_mask=mask)
    assert out.shape == (2, 3)
    out.sum().backward()
    if m.gctf is not None:
        assert m.gctf.gates.grad is not None and m.gctf.gates.grad.abs().sum() > 0
        assert torch.allclose(m.gctf.gate_values(), torch.full((2,), 0.5))  # sigmoid(0) init, depth-1 gates


def test_gctf_changes_receiver_only():
    """With all gates -> +inf the receiver keeps its own CLS, i.e. fusion is switched off."""
    torch.manual_seed(0)
    m = FuseMambaPose("rgb_pose", 3, {**TINY_RGB, "drop_path": 0}, {**TINY_POSE, "drop_path": 0}, fc_drop=0).eval()
    video, pose, mask = torch.randn(1, 3, 4, 32, 32), torch.rand(1, 4, 2, 17, 3), torch.ones(1, 4, 2, dtype=torch.bool)
    with torch.no_grad():
        m.gctf.gates.fill_(30.0)
        cls_off = m.pose(pose, mask, fuse_fn=m.gctf.fuse_fn(m.rgb(video, collect_cls=True)[1]))[0]
        assert torch.allclose(cls_off, m.pose(pose, mask)[0], atol=1e-5)
        m.gctf.gates.fill_(0.0)
        cls_on = m.pose(pose, mask, fuse_fn=m.gctf.fuse_fn(m.rgb(video, collect_cls=True)[1]))[0]
        assert not torch.allclose(cls_on, cls_off, atol=1e-4)


def test_pretrained_loader_interpolates(tmp_path):
    src = RGBBranch(img_size=48, num_frames=8, dim=32, depth=2, use_checkpoint=False)
    sd = {k.replace("stack.", ""): v for k, v in src.state_dict().items()}
    sd["head.weight"] = torch.randn(400, 32)
    torch.save(sd, tmp_path / "vm.pth")
    dst = RGBBranch(img_size=32, num_frames=4, tubelet=2, dim=32, depth=2, use_checkpoint=False)
    res = load_videomamba_pretrained(dst, str(tmp_path / "vm.pth"))
    assert res == {"missing": [], "unexpected": []}
    assert dst.pos_embed.shape == (1, 5, 32) and dst.temporal_pos_embedding.shape == (1, 2, 32)
    torch.testing.assert_close(dst.stack.layers[1].mixer.A_log, src.stack.layers[1].mixer.A_log)


def test_real_pretrained_weights_load():
    p = ROOT / "pretrained" / "videomamba_t16_k400_f16_res224.pth"
    if not p.exists():
        pytest.skip("pretrained weights not downloaded")
    br = RGBBranch(img_size=160, num_frames=16, dim=192, depth=24, use_checkpoint=False)
    assert load_videomamba_pretrained(br, str(p)) == {"missing": [], "unexpected": []}


def _small_train_cfg(env, tmp_path, mode):
    cfg_data, tmp = env
    data_path = tmp_path / "data.yaml"
    d = {**cfg_data, "clip": {**cfg_data["clip"], "num_frames": 4, "size": 32, "max_persons": 2, "frame_stride": 1}}
    data_path.write_text(yaml.safe_dump({k: v for k, v in d.items() if not k.startswith("_")}))
    cfg = load_train_config(str(ROOT / "configs" / "train_rgb_pose_tiny.yaml"))
    cfg.update(data_config=str(data_path), output_dir=str(tmp_path / f"run_{mode}"))
    cfg["model"].update(mode=mode, pretrained=None, rgb_size="tiny", pose_dim=16, pose_depth=2, scan_backend="torch")
    cfg["train"].update(epochs=2, warmup_epochs=1, batch_size=4, accum_steps=2, num_workers=0, test_views=2,
                        log_every=1)
    return cfg


@pytest.fixture(scope="module")
def prepared(env):
    cfg, _ = env
    df = build_manifest(cfg)
    write_manifest(df, Path(cfg["paths"]["manifests"]))
    root = Path(cfg["paths"]["frames"])
    for r in frames_mod.unique_videos(df).itertuples():
        crop = (int(r.crop_x0), int(r.crop_x1)) if r.crop_x0 >= 0 else None
        frames_mod.extract_one(r.video_path, str(frames_mod.video_frame_dir(root, r.dataset, r.video_id)), crop,
                               64, 15, 90)
    return env


def test_train_end_to_end_and_resume(prepared, tmp_path, monkeypatch):
    import actiondet.models.build as mb

    monkeypatch.setitem(mb.RGB_PRESETS, "tiny", (32, 2))  # shrink the RGB branch for CPU speed
    cfg = _small_train_cfg(prepared, tmp_path, "rgb_pose")
    report = train(cfg, max_steps=3)
    out = Path(cfg["output_dir"])
    for f in ("last.pt", "best.pt", "metrics.csv", "test_report.json", "config.yaml", "train.log"):
        assert (out / f).exists(), f
    assert "test" in report and 0.0 <= report["test"]["acc"] <= 1.0
    m = pd.read_csv(out / "metrics.csv")
    assert {"train_loss", "val_macro_f1", "gate_mean"} <= set(m.columns)
    # resume: epochs 2 -> 3 continues from last.pt instead of restarting
    cfg["train"]["epochs"] = 3
    train(cfg)
    assert pd.read_csv(out / "metrics.csv")["epoch"].tolist()[-1] == 2
    # eval-only path
    rep = train(cfg, eval_only=True)
    assert json.loads((out / "test_report.json").read_text()).keys() == rep.keys()


def test_build_model_param_groups():
    from actiondet.train import param_groups

    import actiondet.models.build as mb

    old = mb.RGB_PRESETS["tiny"]
    mb.RGB_PRESETS["tiny"] = (32, 2)
    try:
        m = build_model({"mode": "rgb_pose", "pretrained": None, "pose_dim": 16, "pose_depth": 2}, 3,
                        {"size": 32, "num_frames": 4, "max_persons": 2})
    finally:
        mb.RGB_PRESETS["tiny"] = old
    groups = param_groups(m, {"lr_backbone": 1e-5, "lr_new": 1e-4, "weight_decay": 0.05})
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == sum(p.numel() for p in m.parameters())
    rgb_ids = {id(p) for p in m.rgb.parameters()}
    for g in groups:
        for p in g["params"]:
            assert g["lr"] == (1e-5 if id(p) in rgb_ids else 1e-4)
