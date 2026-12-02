# ActionDetection

Real-time pose + action detection for CCTV (normal / violence / fall, plus rule-based running and loitering).
The model extends FuseMamba-VD (dual-branch VideoMamba + Gated Class Token Fusion) with a pose branch.

| Phase | Status | Docs |
|---|---|---|
| 1 Research | done | [docs/phase1_research.md](docs/phase1_research.md) |
| 2 Data pipeline | done | [docs/phase2_setup.md](docs/phase2_setup.md) |
| 3 Model + training | not started | |
| 4 Eval + real-time | not started | |

## Run on the training server (Windows, Quadro P4000)

One-time: install [Git for Windows](https://git-scm.com/download/win), Python 3.11 (tick "Add to PATH") and the latest NVIDIA driver.

```bash
git clone https://github.com/<your-account>/ActionDetection.git
cd ActionDetection
python run_phase2.py
```
`run_phase2.py` creates `.venv`, installs PyTorch for the GPU, downloads the public datasets and runs the whole data pipeline. Logs go to `logs/`.

To update after new commits:
```bash
git pull
python run_phase2.py
```
Every step is resumable, so finished work is skipped. Data, the virtual env and logs are never committed (see `.gitignore`).

## Layout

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
