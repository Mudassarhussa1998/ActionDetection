# Phase 2 — Setup & Run Guide (Windows PC with Quadro P4000)

## 1. One-time setup: WSL2 + CUDA

1. **Windows side:** install the latest NVIDIA **Quadro/RTX Enterprise driver** for the P4000 from nvidia.com.
   Do **not** install any NVIDIA driver inside Ubuntu; WSL2 uses the Windows driver.
2. **PowerShell (Admin):**
   ```powershell
   wsl --install -d Ubuntu-22.04
   ```
   Reboot, open "Ubuntu", and create your Linux user.
3. **Ubuntu:**
   ```bash
   sudo apt update && sudo apt install -y python3-venv python3-dev build-essential git ffmpeg unzip
   nvidia-smi        # must show the Quadro P4000
   ```
4. **Copy the project into the Linux filesystem**, e.g. `~/ActionDetection`. Don't use `/mnt/c/...`: disk I/O there is many times slower.
5. **Python env:**
   ```bash
   cd ~/ActionDetection
   python3 -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip
   # PyTorch with CUDA 12.6 wheels. ⚠️ the newest CUDA 12.8+/13 builds may have dropped Pascal (sm_61) kernels.
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   pip install -e .
   python scripts/check_env.py
   ```
   `check_env.py` must print `GPU Quadro P4000 ... compute capability 6.1`, and `sm_61` must appear in the "torch compiled for" list. If `sm_61` is missing, install an older torch (e.g. `pip install "torch<2.8" "torchvision<0.23" --index-url https://download.pytorch.org/whl/cu126`) and re-run.

## 2. Get the data

```bash
python scripts/download.py              # SURV, VioPeru, UR Fall (auto), RLVS (needs Kaggle token)
```
- **RLVS:** create a Kaggle API token (kaggle.com → Settings → API → Create New Token), save it to `~/.kaggle/kaggle.json`, run `chmod 600 ~/.kaggle/kaggle.json`, then re-run the script.
- **RWF-2000:** request access from the authors (link printed by the script). Place it at `data/raw/RWF-2000/{train,val}/{Fight,NonFight}/`.
  Until it arrives, set `datasets.rwf2000.enabled: false` in `configs/data.yaml`.
- **Le2i:** optional, disabled by default (see the comment in the config).

Expected disk use: under 30 GB including extracted frames.

## 3. Run the pipeline (in order)

```bash
python -m actiondet.data.manifest                      # 1. scan datasets -> data/manifests/*.csv + stats.txt
python -m actiondet.data.frames --workers 20           # 2. JPEG frames @15 fps, short side 256 (CPU, resumable)
python -m actiondet.data.dedup                         # 3. near-duplicate check test vs train -> dedup_pairs.csv
#    review data/manifests/dedup_pairs.csv (open the video pairs). If they are real duplicates:
python -m actiondet.data.dedup --write-exclude && python -m actiondet.data.manifest
python -m actiondet.data.pose --device 0               # 4. YOLOv8s-pose + ByteTrack on GPU (resumable)
python scripts/visualize_sample.py --split train --index 0 --out sample.jpg   # 5. look at a few samples
pytest -q                                              # synthetic end-to-end tests
```
To use more CPU during pose extraction, run 2 shards in parallel: `--shard 0/2` and `--shard 1/2` in two terminals.
All steps are resumable: re-running skips finished videos.

## 4. What you get

| Path | Content |
|---|---|
| `data/manifests/all.csv` | One row per sample: dataset, video, label, split (train/val/test/fp_eval), group, segment times |
| `data/manifests/stats.txt` | Counts per dataset × split × label (check class balance here) |
| `data/frames/<ds>/<video>/` | JPEG frames + `meta.json` |
| `data/pose/<ds>/<video>.npz` | Per frame, up to 20 persons: 17 keypoints, box, track ID (normalised coordinates) |

`actiondet.data.dataset.ClipDataset` returns:
- `video [3,16,160,160]`: the person-union crop, ImageNet-normalised
- `pose [16,4,17,3]`: top-4 tracks in crop coordinates
- `pose_mask [16,4]`
- `label`

`make_balanced_sampler` and `class_weights` handle class imbalance.

## 5. Leakage rules enforced in code
- Official test splits are kept (RWF-2000, VioPeru). RLVS, SURV and UR Fall get a seeded split grouped by source.
- Val is carved from train **by group**: every segment of a source video or sequence stays in one split. `check_no_leakage` asserts this every time the manifest is built.
- The dedup step flags test videos that look like train videos across datasets. Flipped copies are checked too.
- VioPeru's 87 false-positive clips go to `fp_eval` only and are never trained on.

## Known limitations / to verify on real data
- ByteTrack can switch a person's ID during a fall (seen on UR Fall). The pose branch gets up to 4 track slots, so the person is still covered, but they may appear in 2 slots.
- The RLVS and SURV splits are seeded 80/20. The paper's exact split files are not published, so per-dataset numbers will not match the paper exactly.
- The Le2i annotation format is assumed; the adapter stops with an error if it doesn't match.
