from pathlib import Path

from actv2.utils.common import PROJECT_ROOT, load_config, resolve


def test_config_and_paths():
    cfg = load_config(PROJECT_ROOT / "configs" / "data.yaml")
    assert cfg["classes"] == ["normal", "violence", "fall"]
    assert resolve(cfg["paths"]["shared_raw"]).resolve() == (PROJECT_ROOT.parent / "ActionDetection" / "data" / "raw").resolve()
    assert all("root" in d and "enabled" in d for d in cfg["datasets"].values())
    assert cfg["pose"]["model"].startswith("yolo26")
    assert Path(resolve("x")).is_absolute()
