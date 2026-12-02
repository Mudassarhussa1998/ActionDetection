# Phase 3 — Model & Training

## Model: FuseMamba-Pose

```
video [3,16,160,160] -> RGB branch: VideoMamba-Tiny (24 bidirectional Mamba layers, d=192), spatial-first scan,
                        Kinetics-400 pretrained (OpenGVLab videomamba_t16_k400_f16_res224.pth)
                           | CLS token after every layer
                           v  GCTF: cls_pose <- g*cls_pose + (1-g)*Linear(cls_rgb), g = sigmoid(learned), per layer
pose  [16,4,17,3]   -> Pose branch: 24 Mamba layers, d=128. One token per (person, frame) = 17 joints x
                        (x, y, conf, dx, dy). Temporal-first order: each person's trajectory in turn
head: concat(CLS_rgb, CLS_pose) -> dropout 0.5 -> Linear -> {normal, violence, fall}
```
10.3 M parameters (RGB 6.9 M + pose 3.3 M + fusion and head).

| Config | What it is |
|---|---|
| `configs/train_rgb_pose_tiny.yaml` | **proposed** model |
| `configs/train_rgb_rgb_tiny.yaml` | paper's FuseMamba-VD design (RGB spatial + RGB temporal) at Tiny size |
| `configs/train_rgb_tiny.yaml` | RGB-only VideoMamba baseline |
| `configs/train_pose.yaml` | pose-only baseline (fast, privacy-friendly) |

## Faithfulness to the reference code
- The Mamba layer's parameter names and maths match OpenGVLab VideoMamba's bidirectional `Mamba` (`mamba_simple.py`). The official K400 weights load with **0 missing / 0 unexpected keys**.
- Position embeddings are bicubic-resized from 224 to 160.
- GCTF happens at the same point as in the FuseMamba-VD code: the receiver's CLS token is replaced before each layer > 0, using the source CLS from the previous layer. The gates start at sigmoid(0) = 0.5.

## Selective-scan backends (`model.scan_backend`)
| Backend | Where | Notes |
|---|---|---|
| `torch` | anywhere: Windows, **Quadro P4000 (Pascal)**, CPU | Pure PyTorch two-level scan. Exact: tests match a step-by-step reference to 1e-6, gradients too. Needs gradient checkpointing (on by default). |
| `cuda` | Linux + GPU with compute capability ≥ 7.0 | `pip install mamba-ssm`. Several times faster. VideoMamba's kernels are not built for Pascal (sm_61). |
| `auto` | default | `cuda` if available and supported, otherwise `torch` |

## Training recipe (`train:` section)
- **Optimiser:** AdamW, wd 0.05, cosine schedule with 3 warm-up epochs, 30 epochs, early stop after 8 epochs without val improvement.
- **Learning rates:** 3e-5 for the pretrained RGB branch, 3e-4 for the new modules (pose branch, GCTF, head).
- **Batch:** 4 × gradient accumulation 4 = 16 (the paper's batch size).
- **Loss and balance:** label smoothing 0.1; class-balanced sampler.
- **Mixed precision:** off on Pascal (no tensor cores); automatic fp16/bf16 on newer GPUs.
- **Checkpoint selection:** best epoch by **val macro-F1**.
- **Final test:** averages 4 temporal views per clip. It also reports the false-positive rate on VioPeru's 87 non-violent "false positive" clips.

## Run on the server
```bash
git pull
```
```bash
py -3.11 run_phase3.py --steps check,benchmark
```
Look at the printed step time, peak memory and projected hours. If memory is too high, lower the batch size and raise accumulation to keep the effective batch at 16:
```bash
py -3.11 run_phase3.py --set train.batch_size=2 train.accum_steps=8
```
Full run (resumable: re-run the same command after a restart):
```bash
py -3.11 run_phase3.py
```
Ablations:
```bash
py -3.11 run_phase3.py --config configs/train_pose.yaml
```
```bash
py -3.11 run_phase3.py --config configs/train_rgb_tiny.yaml
```

Outputs in `runs/<name>/`:
- `metrics.csv`: per-epoch loss, val accuracy / macro-F1 / per-class recall, gate mean, epoch time, GPU memory
- `best.pt`, `last.pt`
- `test_report.json`
- `train.log`

## Speed: measure first
CPU numbers on the M2 Mac are not representative. The P4000 has to be measured with `--steps benchmark`.
- If the projected time is too long, the options in order of impact are:
  1. `model.tubelet=2`: halves the RGB tokens.
  2. Smaller clips: `data_overrides: {clip: {size: 128}}`.
  3. Train `configs/train_pose.yaml` first.
  4. Rent a Linux GPU with ≥ 24 GB and use `scan_backend: cuda`.
- To change frames or size, re-run only the training. Frames and pose are already extracted at full resolution.
