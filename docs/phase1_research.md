# Phase 1 — Dataset & Technique Research

Date: 2026-12-02. Legend: ✅ link checked to return HTTP 200 on 2026-12-02 · ⚠️ unverified or conflicting · ❓ unknown.

---

## 1. Reference paper: FuseMamba-VD (arXiv 2506.03162, v3)

Full title: *FuseMamba-VD: Dual Branch VideoMamba with Gated Class Token Fusion for Violence Detection*. Authors: Senadeera, Rauf, Li, Kollias and Slabaugh (QMUL / QUB). Code: ✅ https://github.com/damith92/FuseMamba-VD. The repo has configs, YOLO-cropping tools and checkpoint loading, but no LICENSE file.

### Architecture
| Item | Detail |
|---|---|
| Backbone | 2 × VideoMamba-M (32 layers, d=576), each initialised from K-400 VideoMamba weights. Total **154.3 M params, 1912 GFLOPs** at 64×224². |
| Patch embed | 3D conv 1×16×16, so there is no temporal tubelet merge. Tokens = T·(H/16)·(W/16) + CLS. Spatial and temporal position embeddings are separate. |
| Branch 1 | **Spatial-first** ordering: all patches of frame 1, then frame 2, and so on. Bidirectional Mamba scan. |
| Branch 2 | **Temporal-first** ordering: the token sequence for one patch location across time, then the next location. Bidirectional scan. |
| GCTF | At **every** layer l: `g = sigmoid(σ_l)`, where σ_l ∈ R^d is a learned vector; `CLS2 ← g⊙CLS2 + (1−g)⊙CLS1`. Fusion is **one-way, B1→B2, CLS tokens only**. Fusing full hidden states drops accuracy to 76.2%. |
| Head | concat(CLS1, CLS2) ∈ R^2d → FC → classes. |
| Pre-crop | YOLOv8-m person detection. The frame is cropped to the union box of all people; if nobody is detected, the full frame is kept. |

### Preprocessing / training
| Item | Value |
|---|---|
| Clip | **64 frames, uniform sampling over the whole video, 224×224**. 32/32 frames reaches 95.74%, only 0.1 pt below 64/64. |
| Optimiser | AdamW (0.9, 0.999), wd 0.05, **LR 1.5e-5**, cosine schedule, 5 warm-up epochs, **55 epochs**, batch 16 |
| Loss / reg | Cross-entropy; dropout 0.5 |
| Augmentation | Inception crop (scale 0.08–1, ratio 0.75–1.33), colour jitter 0.4, RandAugment `rand-m7-n4-mstd0.5-inc1` |
| Not stated | GPU model for training, seeds, normalisation, drop-path |

### Data and leakage control
The merged set is **RWF-2000 + RLVS + SURV + VioPeru**. SURV is included in the merge, not only used for evaluation. Each dataset's official split is kept. Every train–test pair is then compared by cosine similarity of VideoMAE embeddings, and pairs scoring ≥0.75 are inspected by hand. This found 1 RLVS test video that duplicated an RWF training video. Final counts: **3,664 train / 915 test clips**, balanced V/NV.
DVD is split at source level (~80/20), giving 1,987 train / 661 test clips.

### Results
| Model | Params | GFLOPs | Merged top-1 | DVD top-1 |
|---|---|---|---|---|
| VideoMamba-M | 74 M | 806 | 92.90 | 72.47 |
| CUE-Net | 354 M | 5906 | 94.97 | 73.68 |
| **FuseMamba-VD** | 154 M | 1912 | **95.85** | **74.13** |

Per-dataset top-1: RWF 94.50, RLVS 99.75, VioPeru 89.23 (tied with prior best), SURV 96.67. On H100 the paper reports 343 FPS against CUE-Net's 73 FPS.
Caveats: single-run results; the DVD text claim ("baselines ≤71%") conflicts with the paper's own Table I; the column mapping in Table II is ambiguous. **The task is binary (violent / non-violent) only. The paper has no pose input and no multi-class output.**

---

## 2. Dataset comparison

| Dataset | Size | Labels | Res. / source | License / access | Link | CCTV fit | Pose |
|---|---|---|---|---|---|---|---|
| **RWF-2000** | 2,000 clips × 5 s, 30 fps | V / NV, video-level | YouTube CCTV, mixed res ⚠️ | No license file. Videos **withheld from GitHub "due to privacy"**; access by request. Owner forbids redistribution. | ✅ [GitHub](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection), ✅ [HF (SMIIP-lab)](https://huggingface.co/datasets/SMIIP-lab/RWF-2000) (gating ❓) | ★★★ | ✗ |
| **RLVS** | 2,000 (1k / 1k), ~5 s | V / NV | YouTube, mixed (phone, movie, CCTV) | Kaggle; license ❓ | ✅ [Kaggle](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset) | ★★ | ✗ |
| **SURV** (Surveillance Camera Fight) | 300 (150 / 150), 2 s | fight / non-fight | YouTube CCTV + CamNet | **MIT** | ✅ [GitHub](https://github.com/seymanurakti/fight-detection-surv-dataset) | ★★★ | ✗ |
| **VioPeru** | 280 (140 / 140) + 87 NV false-positive set, 5 s | V / NV | Real municipal CCTV (Apurímac, Peru) | No license file ❓ | ✅ [GitHub](https://github.com/hhuillcen/VioPeru) | ★★★ (best domain match) | ✗ |
| **DVD** | 500 videos, 2.7 M frames (preprint). FuseMamba-VD says 344 ⚠️ | frame-level V / NV | CCTV + mixed, long videos | "Released upon acceptance"; **public release not confirmed ⚠️** | [arXiv 2506.05372](https://arxiv.org/abs/2506.05372) | ★★★ | ✗ |
| **UCF-Crime** | 1,900 untrimmed videos, ~128 h | 13 anomaly classes (Fighting, Assault, Robbery…) + normal. Weak labels for train, temporal labels for test. | Real CCTV, low res (~320×240) | Research use | ✅ [CRCV](https://www.crcv.ucf.edu/projects/real-world/) | ★★★ | ✗ |
| XD-Violence | 4,754 videos, 217 h | 6 violent classes, weak labels, with audio | Movies / YouTube | Research use | ✅ [site](https://roc-ng.github.io/XD-Violence/) | ★ | ✗ |
| **CCTV-Fights** | 1,000 fight videos (280 CCTV), 7.2 GB | Frame-level fight segments | CCTV + mobile | Request via ROSE Lab; acknowledgement required | ✅ [ROSE](https://rose1.ntu.edu.sg/dataset/cctvFights/) | ★★★ (CCTV subset) | ✗ |
| UBI-Fights | 1,000 (216 fight / 784 normal), 80 h | Frame-level | Mostly CCTV | Request | ⚠️ [socia-lab](http://socia-lab.di.ubi.pt/EventDetection/) unreachable from here | ★★★ | ✗ |
| **CHAD** (Charlotte Anomaly) | 4 parking-lot cameras, ~1 M frames ⚠️ | Normal / anomaly (incl. fighting, falling ⚠️) | Real fixed CCTV, 1080p | ❓ | ✅ [GitHub](https://github.com/TeCSAR-UNCC/CHAD) | ★★★ | **✓ bbox + ID + pose** |
| UR Fall | 70 sequences (30 falls / 40 ADL) | fall / ADL | Kinect RGB-D 640×480, indoor | Research | ✅ [site](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) | ★ (low camera, indoor) | depth only |
| Le2i Fall | 191 videos (143 fall / 48 ADL) | fall / ADL | Fixed indoor camera 320×240 | Original host ⚠️ unverified | ⚠️ | ★★ | ✗ |
| VIRAT / MEVA | VIRAT ~29 h; MEVA much larger ⚠️ | Activities incl. walking, **running, loitering** (VIRAT), person/vehicle activities (MEVA) | Real outdoor CCTV, 1080p | Free with registration ⚠️ | ✅ [VIRAT](https://viratdata.org/), ✅ [MEVA](https://mevadata.org/) | ★★★ | ✗ |
| **NTU RGB+D 120** | 114,480 samples, 120 classes | Includes falling, punching, kicking, pushing, staggering | Lab, Kinect | Request; **non-commercial, no derivatives** | ✅ [ROSE](https://rose1.ntu.edu.sg/dataset/actionRecognition/) | ★ (lab) | **✓ 3D 25-joint** |
| Kinetics-400/700 | ~240 k / ~650 k × 10 s | 400 / 700 actions | YouTube | Annotations CC BY 4.0 ⚠️; videos under YouTube terms | ✅ [CVDF mirror](https://github.com/cvdfoundation/kinetics-dataset) | — (pretraining) | ✗ |
| COCO-Keypoints 2017 | ~250 k person instances | 17 keypoints | Flickr | Annotations CC BY 4.0; images under Flickr terms | ✅ [COCO](https://cocodataset.org/#keypoints-2017) | ★ | ✓ 2D |
| CrowdPose | 20 k images, 80 k persons | 14 keypoints, crowded scenes | Mixed | Research / non-commercial ⚠️ | ✅ [GitHub](https://github.com/Jeff-sjtu/CrowdPose) | ★★ (crowds) | ✓ 2D |

**Kinetics does not need to be downloaded.** K-400 VideoMamba checkpoints already exist (✅ [OpenGVLab/VideoMamba](https://github.com/OpenGVLab/VideoMamba)). For pose, pretrained RTMPose / YOLOv8-pose / ViTPose weights already include COCO training, and CrowdPose is only needed if we fine-tune pose for crowds.

**Licensing warning (important for a company):** almost all of these datasets are research-only, have no license file, or come from scraped YouTube video. Only SURV (MIT) is clean. **Commercial deployment of a model trained on them needs legal review.** The fallback is to train on in-house CCTV footage.

---

## 3. Recommended dataset combination

No single public dataset covers all 5 target classes. "Running" and "loitering" have almost no clean clip-level CCTV data, and loitering is a minutes-long behaviour that a 2–5 s clip classifier cannot see. Proposal:

| Class | Source | Method |
|---|---|---|
| normal / violence | RWF-2000 + RLVS + SURV + VioPeru (the paper's exact merge, so results are comparable), **+ CCTV-Fights CCTV subset** for train | Learned (dual-branch model) |
| fall | UR Fall + Le2i + CHAD fall events ⚠️, plus NTU-120 "falling" skeletons to pretrain the pose branch | Learned |
| running | Tracker speed (px/s ÷ bbox height) + VIRAT/MEVA running clips to tune the threshold | **Rule on tracks**; optional learned head later |
| loitering | Track dwell time in a zone > N s | **Rule on tracks** (not learnable from short clips) |

**Leakage-free split**
1. Keep each dataset's official train/test split.
2. Make val = 10% of train, **grouped by source video / camera** (never split the clips of one long video).
3. Cross-dataset de-duplication, as in the paper: compute VideoMAE (or CLIP) clip embeddings, flag train–test pairs with cosine ≥0.75 plus a perceptual-hash match, review them by hand, and drop the test copy.
4. Hold out **VioPeru test + CCTV-Fights CCTV test** as an extra *true-CCTV* report next to the merged test set.
5. Freeze the split as CSV manifests with SHA-1 hashes of the video files, and commit them.

**Class balance:** class-balanced sampler (inverse frequency), plus label-smoothed CE (focal loss as an ablation). Cap clips per source video. Add hard negatives to "normal": sports, hugging, dancing, crowds (the paper's documented failure mode). Report macro-F1 and per-class recall, not only accuracy.

---

## 4. Technique: dual-branch VideoMamba + pose

GCTF fuses **only CLS tokens**, so Branch 2 does not have to be an RGB VideoMamba. Any token-sequence model with a CLS token can be plugged in.

**Proposed (FuseMamba-Pose):**
- **Branch 1, RGB spatial-first VideoMamba-S** (24 layers, d=384, K-400 init) on the person-union crop from YOLOv8-pose boxes. This reuses the paper's cropping, now at zero extra cost.
- **Branch 2, pose temporal-first Mamba** (24 layers, d=192). The keypoints come from YOLOv8-pose / RTMPose (17 COCO joints). Input is the top-K=4 tracked people, embedded as (x, y, conf, Δx, Δy) per joint, with joint, person and time embeddings. Tokens are ordered temporal-first: for each person-joint, its trajectory over T frames. The branch is pretrained on NTU-120 skeletons converted to 2D-COCO layout and on our own extracted pose.
- **GCTF at every layer, B1→B2**, with a learned linear projection 384→192 because the dims differ (this deviates from the paper). Head: concat(CLS1, CLS2) → FC (multi-class).
- Ablation baseline: the paper's original RGB+RGB dual branch at the same backbone size.

| Option | Pros | Cons | Est. cost (16×224²) |
|---|---|---|---|
| **A. FuseMamba-Pose (proposed)** | One RGB branch (≈ half the paper's compute). Pose is robust to lighting and clothing and encodes falls well. Directly extends the paper. | Depends on pose quality at low resolution and under occlusion. Custom code. | RGB-S ≈ 26 M params + pose ≈ 5 M |
| B. Pose-only (PoseC3D / ST-GCN++ via [PySKL](https://github.com/kennymckormick/pyskl)) | Cheapest, privacy-friendly (no pixels kept), mature code | Misses context (weapons, objects). Fails when pose fails (tiny people, crowds). Weaker on RWF-style violence. | ~2–3 M params, <5 ms |
| C. RGB-only VideoMamba / paper's dual RGB | Proven 95.85% on the merged set | 154 M params / 1.9 TFLOPs at 64 frames is too heavy for multi-camera real-time. Weak fall signal. | VideoMamba-M ×2 |

Why A for real time: the pose detector already has to run for tracking, running and loitering, so its output is free input. Swapping the second RGB branch for a skeleton branch removes about 50% of the RGB FLOPs and adds signal the RGB branch lacks (body geometry for falls).

---

## 5. Real-time plan

| Item | Target |
|---|---|
| Pipeline | RTSP → decode (NVDEC) → **YOLOv8s-pose 640** every frame → ByteTrack → per-camera ring buffer → classifier on a sliding window → rules (running, loitering) → alerts |
| Window | **16 frames, stride 2 at 25–30 fps (~1.1 s)**. Classify every 8 frames, smooth with an EMA over 3 windows. The paper's 64-frame clips cover the whole 5 s video, so at 16 frames we expect a small accuracy drop to be measured. |
| Input | RGB crop 160² (also try 224²). Pose stays in normalised coordinates. |
| Latency budget (1080p, 1 camera) | decode 2 ms · pose + track ~8 ms/frame · classifier ~20 ms per window (amortised ~3 ms/frame) → **≤15 ms/frame, i.e. ≥25 FPS sustained; alert latency <1.5 s**. These are estimates for an RTX 3060/4060-class GPU at FP16 and will be measured in Phase 4. |
| Export | YOLOv8-pose → ONNX → TensorRT (well supported). ⚠️ **Mamba's selective scan is a custom CUDA kernel (`mamba_ssm`) with no clean ONNX path.** Plan: deploy the classifier with PyTorch + `torch.compile` / CUDA graphs first. TensorRT would need a plugin or a pure-PyTorch scan export, to be evaluated in Phase 4. |
| Edge target | Jetson Orin NX/AGX (CUDA, so mamba kernels build) ⚠️ to be validated |

### Your hardware (this machine)
**Apple M2, 8 GB unified memory, no NVIDIA GPU.** `mamba_ssm`'s fused selective-scan kernels are **CUDA-only**, so this Mac **cannot train** these models. It can run the data prep code (frame extraction, CPU pose extraction is slow) and small tests through a slow pure-PyTorch scan.

**Training needs a CUDA GPU (cloud or workstation):**
- **Minimum: 16 GB VRAM** (e.g. RTX 4080 / T4 16 GB / A4000) for the proposed RGB-S + pose model at 16×224², batch 8, AMP, gradient checkpointing.
- **Recommended: 24 GB** (RTX 4090 / A10G / L4) for batch 16 at 224².
- Reproducing the paper exactly (2× VideoMamba-M, 64 frames, batch 16) realistically needs **≥80 GB (A100/H100)** or heavy gradient accumulation.

These are estimates and will be measured in Phase 3.

### Training PC (provided by user)
Dell Precision 7820, Windows 11, 2× Xeon Silver 4214 (24 cores), 128 GB RAM, ~1 TB free, **NVIDIA Quadro P4000 8 GB** (Pascal, compute capability 6.1).
- **Data prep:** excellent. Plenty of CPU, RAM and disk for frame extraction and pose extraction.
- **Training on 8 GB Pascal:** possible only for a reduced model.
  - Plan: VideoMamba-**Ti** RGB branch (d=192) + pose branch, 16 frames at 160², batch 4, gradient checkpointing and accumulation to an effective batch of 16.
  - No tensor cores and slow FP16 on Pascal, so expect FP32 training, which is slow.
  - Pose-only PoseC3D / ST-GCN++ trains comfortably.
- **Environment:** use **WSL2 Ubuntu + CUDA**, because `mamba_ssm` targets Linux. Pascal (sm_61) support for the mamba kernels is ⚠️ to be verified in the first Phase 2 step; the fallback is a pure-PyTorch scan, which is slower but works.
- **Full-size model (VideoMamba-S or the paper's M):** rent a 24 GB+ cloud GPU only for the final training runs.
- **Inference:** YOLOv8s-pose with TensorRT on a P4000 is enough for 1–2 cameras in real time (estimate, measured in Phase 4).

---

## 6. Risks

| Risk | Mitigation |
|---|---|
| **Domain gap:** YouTube and phone clips vs your cameras | Hold-out evaluation on a true-CCTV set; collect and label 200–500 clips from your own cameras for fine-tuning and testing (the highest-value data you can add) |
| Low-res / tiny people → pose failure | Confidence-weighted joints. The RGB branch still works when pose drops (GCTF falls back on the gate). Evaluate at 160² and 112². Upscale person crops before pose. |
| Crowds / occlusion | Top-K person selection; CrowdPose fine-tune if needed |
| Class imbalance (violence and falls are rare in real deployment) | Balanced sampling for training. Calibrate thresholds on realistic base rates. Report precision at a fixed false-alarm rate (alarms per camera per day). |
| False positives (sports, play, hugging) | Hard-negative mining; VioPeru's 87-clip false-positive set |
| Weak or noisy labels (UCF-Crime, XD-Violence) | Exclude from supervised training; use only for evaluation or later MIL work |
| Dataset availability (RWF-2000 gated, DVD unreleased, UBI host unreachable) | Request access early; the plan works without DVD and UBI |
| **Licensing:** mostly research-only | Legal review before commercial use; in-house data |
| Privacy / ethics | Do not store raw pixels in the pose-only path. Blur faces in saved clips. Retention limits; human-in-the-loop alerts, no automated punitive action. Check GDPR/local CCTV law. Bias audit across lighting and skin tone where possible. Do not do identity recognition. |
| Mamba export / tooling immaturity | Fallback to a PoseC3D + X3D-S TensorRT pipeline if latency targets fail |

---

## 7. Final recommendation
1. **Data:** RWF-2000 + RLVS + SURV + VioPeru (the paper's merge, as a benchmark), + CCTV-Fights (CCTV subset) for violence. UR Fall + Le2i (+ CHAD if usable) for falls. NTU-120 skeletons to pretrain the pose branch. Running and loitering come from tracker rules, not training.
2. **Split:** official splits; val grouped by source; embedding + hash de-dup across datasets; separate true-CCTV hold-out.
3. **Model:** FuseMamba-Pose, i.e. a VideoMamba-S RGB spatial-first branch, a pose temporal-first Mamba branch, and per-layer GCTF (RGB→pose), multi-class head. Ablate against the paper's RGB+RGB and against PoseC3D.
4. **Real-time:** YOLOv8s-pose + ByteTrack every frame; 16-frame window at stride 2, classify every 8 frames; TensorRT for pose, PyTorch/CUDA-graphs for Mamba. Target ≥25 FPS per camera, <1.5 s alert latency.
5. **Compute:** a CUDA GPU with ≥16 GB (24 GB recommended). This M2 Mac is for data prep and code only.

**Open questions for you:** (a) Which GPU will you train on (cloud provider or local)? (b) Is this for commercial deployment, which affects dataset choice? (c) Can you supply footage from your own cameras for fine-tuning and testing?

Approve to start Phase 2 (data prep + training code)?
