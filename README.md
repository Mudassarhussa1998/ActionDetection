# ActionDetection

Real-time pose + action detection for CCTV (normal / violence / fall, plus rule-based running and loitering).
The model extends FuseMamba-VD (dual-branch VideoMamba + Gated Class Token Fusion) with a pose branch.

| Phase | Status | Docs |
|---|---|---|
| 1 Research | done | [docs/phase1_research.md](docs/phase1_research.md) |
| 2 Data pipeline | done | [docs/phase2_setup.md](docs/phase2_setup.md) |
| 3 Model + training | done (code) | [docs/phase3_training.md](docs/phase3_training.md) |
| 4 Eval + real-time | not started | |

## Run everything (one command)

```bash
py -3.11 run_all.py
```
Or double-click `RUN_ALL.bat` on Windows. It updates the code with `git pull`, sets up the environment, prepares the data (Phase 2), then benchmarks, trains and tests the model (Phase 3), and writes `logs/summary.txt`. Add `--ablations` to also train the baselines. It is safe to re-run at any time: it resumes where it stopped.

## Run on the training server (Windows, Quadro P4000)

One-time: install [Git for Windows](https://git-scm.com/download/win), Python 3.11 (tick "Add to PATH") and the latest NVIDIA driver.

```bash
git clone https://github.com/<your-account>/ActionDetection.git
cd ActionDetection
py -3.11 run_phase2.py
```
`run_phase2.py` creates `.venv`, installs PyTorch for the GPU, downloads the public datasets and runs the whole data pipeline. Logs go to `logs/`.

To update after new commits:
```bash
git pull
py -3.11 run_phase2.py
```
Every step is resumable, so finished work is skipped.

Phase 3 (training), after Phase 2 has finished:
```bash
py -3.11 run_phase3.py --steps check,benchmark   # measure speed/memory on this GPU first
py -3.11 run_phase3.py                           # train + test (resumable)
```
Data, the virtual env, weights, runs and logs are never committed (see `.gitignore`).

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
src/actiondet/models/
  ssm.py                     bidirectional Mamba + selective scan (CUDA or pure PyTorch)
  videomamba.py              RGB branch, pose branch, VideoMamba weight loader
  fusion.py                  GCTF + FuseMambaPose (modes rgb_pose / rgb_rgb / rgb / pose)
src/actiondet/train.py       training / evaluation loop
configs/train_*.yaml         proposed model + ablations
scripts/  check_env.py  download.py  visualize_sample.py  benchmark.py
tests/    synthetic end-to-end tests (pytest -q)
```
