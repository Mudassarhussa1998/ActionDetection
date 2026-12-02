# ActionDetection

Real-time pose + action detection for CCTV (normal / violence / fall, plus rule-based running and loitering).
The model extends FuseMamba-VD (dual-branch VideoMamba + Gated Class Token Fusion) with a pose branch.

| Phase | Status | Docs |
|---|---|---|
| 1 Research | done | [docs/phase1_research.md](docs/phase1_research.md) |
| 2 Data pipeline | done | [docs/phase2_setup.md](docs/phase2_setup.md) |
| 3 Model + training | not started | |
| 4 Eval + real-time | not started | |

```
configs/data.yaml            all data settings (paths, datasets, frames, pose, clip, seed)
src/actiondet/data/
  adapters.py                per-dataset scanners + leakage-safe splits
  manifest.py                -> data/manifests/*.csv
  frames.py                  -> data/frames (JPEG @15 fps)
  dedup.py                   cross-dataset near-duplicate check
  pose.py                    YOLOv8-pose + ByteTrack -> data/pose/*.npz
  dataset.py                 PyTorch ClipDataset, balanced sampler, class weights
scripts/  check_env.py  download.py  visualize_sample.py
tests/    synthetic end-to-end tests (pytest -q)
```
