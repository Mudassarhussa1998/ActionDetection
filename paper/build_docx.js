// Builds the Assignment 3 Word files from the V2 (SkelFormer) results.
//   node build_docx.js <figures_dir> <out_dir>      (needs the npm package "docx")
// All numbers come from paper/results.json (written by make_figures.py) and runs/step6.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber, TabStopType,
} = require("docx");

const FIG = process.argv[2];
const OUT = process.argv[3];
const FONT = "Times New Roman";
const PAGE_W = 11906, MARGIN = 1440, CONTENT_W = PAGE_W - 2 * MARGIN; // A4, 1 inch margins

// ---------------------------------------------------------------- text helpers
// inline markup: **bold**, *italic*, ^superscript^, ~subscript~
function runs(text, base0 = {}) {
  const base = { font: FONT, ...Object.fromEntries(Object.entries(base0).filter(([, v]) => v !== undefined)) };
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true }));
    else if (t.startsWith("*")) out.push(new TextRun({ ...base, text: t.slice(1, -1), italics: true }));
    else if (t.startsWith("^")) out.push(new TextRun({ ...base, text: t.slice(1, -1), superScript: true }));
    else out.push(new TextRun({ ...base, text: t.slice(1, -1), subScript: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}
const P = (text, opts = {}) => new Paragraph({ children: runs(text, opts.run || {}),
  alignment: opts.align ?? AlignmentType.JUSTIFIED, spacing: { after: opts.after ?? 120 }, ...(opts.para || {}) });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const bullets = (items, ref = "bullets") => items.map((t) => new Paragraph({ numbering: { reference: ref, level: 0 },
  children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 60 } }));
const numbered = (items) => items.map((t, i) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 60 },
  indent: { left: 540, hanging: 300 }, tabStops: [{ type: TabStopType.LEFT, position: 540 }],
  children: [new TextRun({ text: `${i + 1}.\t`, font: FONT }), ...runs(t)] }));
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });
const spacer = () => new Paragraph({ spacing: { after: 120 }, children: [] });

// ---------------------------------------------------------------- tables
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(header, rows, widthsPct, opts = {}) {
  const widths = widthsPct.map((p) => Math.round((p / 100) * CONTENT_W));
  widths[widths.length - 1] = CONTENT_W - widths.slice(0, -1).reduce((a, b) => a + b, 0);
  const size = opts.size ?? 18;
  const keepTogether = rows.length <= 12;   // keep short tables on one page
  const cell = (text, i, head, keep) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { fill: "E7E6E6", type: ShadingType.CLEAR } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ keepNext: keep, alignment: i === 0 || opts.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(text), { size, bold: head || undefined }) })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, cantSplit: true, children: header.map((h, i) => cell(h, i, true, keepTogether)) }),
      ...rows.map((r, k) => new TableRow({ cantSplit: true,
        children: r.map((c, i) => cell(c, i, false, keepTogether && k < rows.length - 1)) }))],
  });
}
const caption = (label, text) => new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 120, after: 80 }, keepNext: true,
  children: [new TextRun({ text: label + " ", bold: true, size: 20, font: FONT }), ...runs(text, { size: 20 })] });

// ---------------------------------------------------------------- figures
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, label, text, widthIn = 6.0) {
  const f = path.join(FIG, file);
  const { w, h } = pngSize(f);
  const W = Math.round(widthIn * 96), H = Math.round((W * h) / w);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(f), transformation: { width: W, height: H },
        altText: { title: label, description: text, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
      children: [new TextRun({ text: label + " ", bold: true, size: 20, font: FONT }), ...runs(text, { size: 20 })] }),
  ];
}

// ================================================================ MANUSCRIPT
const TITLE = "SkelFormer: A Lightweight Skeleton Transformer for Violence and Fall Detection in Surveillance Video";
const ABSTRACT = `Violence and fall detection in surveillance video can help security staff and carers respond sooner. Most recent violence detectors work on raw RGB frames and are large. FuseMamba-VD, the model we reproduced in earlier coursework, has 154.3 M parameters and only separates violent from non-violent clips. In this paper we test a much smaller alternative. SkelFormer is a transformer with 1.13 M parameters that receives only the 2D skeletons of the four most visible people in a 2.1 s window and labels the window as normal, violence or fall. Each block applies attention over time for every person and attention across the people in every frame, and the output does not depend on the order of the tracks. We trained the model on nine public datasets (17.5 h of video) with splits grouped by source to avoid leakage. On 2,137 test clips it reached 83.6% accuracy and a macro F1 of 0.824, and it recognised 98.0% of the falls. On the three datasets shared with FuseMamba-VD its binary accuracy was 85.9% (RLVS 89.0%, SURV 76.7%, VioPeru 73.2%), below both the published FuseMamba-VD results and our earlier RGB and pose model (93.6%). When the test videos were replayed as a camera stream, SkelFormer found more falls than the RGB and pose model (67% against 46%) with fewer false fall alarms, but it found fewer violent events (61% against 68%). The results suggest that skeletons are enough for fall detection, while violence in crowded CCTV scenes still needs appearance information.`;

function manuscript() {
  const c = [];
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: TITLE, bold: true, size: 32, font: FONT })] }));
  c.push(P("Muhammad Mudassar Hussain^1*^, Areej Fatima^1^, Faria Ahmad^1^", { align: AlignmentType.CENTER, after: 60 }));
  c.push(P("^1^Department of Computer Science, Faculty of Computing and AI, Air University, Islamabad, Pakistan", { align: AlignmentType.CENTER, after: 60, run: { size: 20 } }));
  c.push(P("*Corresponding author. E-mail: [CORRESPONDING AUTHOR E-MAIL]", { align: AlignmentType.CENTER, after: 240, run: { size: 20 } }));

  c.push(H1("Abstract"));
  c.push(P(ABSTRACT));
  c.push(P("**Keywords:** Violence detection; Fall detection; Skeleton-based action recognition; Transformer; Video surveillance; Pose estimation", { after: 200 }));

  // 1 Introduction
  c.push(H1("1 Introduction"));
  c.push(P(`Surveillance cameras are now common in streets, campuses, hospitals and care homes, but most of the recorded video is never watched live. A fight or a fall is therefore often noticed only after some delay. Automatic recognition of these events is useful, but it is also difficult. CCTV video often has a low resolution and is recorded from high or distant viewpoints, people occlude each other, and the lighting changes during the day. In addition, many normal activities such as hugging, sport or children playing contain fast movements that look similar to fighting in a short clip [1, 2].`));
  c.push(P(`Most recent work on violence detection uses RGB video networks. 3D convolutional networks such as SlowFast [3] learn local motion patterns. Video transformers such as Video Swin [4] and UniFormerV2 [5] model a longer context, although the cost of attention grows quadratically with the number of tokens. State space models such as Mamba [6] and VideoMamba [7] process long sequences at linear cost. FuseMamba-VD [2] builds on VideoMamba. It reads the video tokens in two orders, spatial first and temporal first, in two separate branches, and at every layer it passes the class token of the spatial branch into the temporal branch through a gate (Gated Class Token Fusion). The authors report 95.85% top-1 accuracy on a combined set of RWF-2000 [1], RLVS [8], SURV [9] and VioPeru [10], which is higher than the earlier CUE-Net [11].`));
  c.push(P(`In Assignment 2 and the lab project we reproduced FuseMamba-VD and built a variant, FuseMamba-Pose, in which one of the two RGB branches was replaced by a skeleton branch. That model was already about 15 times smaller than FuseMamba-VD. It still needed RGB frames and a VideoMamba backbone, however, and it recognised falls poorly because few fall clips were available for training. Body skeletons from a pose detector are a much smaller input. They describe the posture of each person and how people move relative to each other, which is useful both for fights [12] and for falls, and they contain no faces or clothing. Skeleton models such as ST-GCN [13] and PoseC3D [14] are also much smaller than RGB video networks.`));
  c.push(P(`This leads to the question studied in this paper: how much accuracy is lost, and what is gained, when a surveillance model sees only the tracked skeletons of the people in the scene? To answer it we designed a small transformer [15], trained it on nine datasets, and compared it with the published FuseMamba-VD results and with our FuseMamba-Pose model on the same test videos. The main contributions are as follows.`, { after: 60 }));
  c.push(...numbered([
    `We propose SkelFormer, a transformer with 1.13 M parameters that classifies 2.1 s skeleton windows as normal, violence or fall. Attention is applied over time for each person and across people in each frame, and the read-out does not depend on the order of the people.`,
    `We build a benchmark from nine public datasets (17.5 h of video) with splits grouped by video, scene or subject, and we keep 87 videos that only resemble violence aside as a separate false-alarm test.`,
    `We evaluate the model on single windows, on whole clips, on the binary task used by FuseMamba-VD and on a simulated live stream. We also test the effect of the window length with McNemar's test and compare the alarms of SkelFormer and FuseMamba-Pose on the same videos.`,
  ]));
  c.push(P(`The rest of the paper is organised as follows. Section 2 reviews related work and Section 3 describes the method. Section 4 gives the datasets and the training setup, and Section 5 presents the results. Section 6 discusses strengths, limitations and ethical issues, and Section 7 concludes the paper.`, { para: { spacing: { before: 120, after: 120 } } }));

  // 2 Related work
  c.push(H1("2 Related work"));
  c.push(H2("2.1 RGB-based violence detection"));
  c.push(P(`Sudhakaran and Lanz [16] combined a CNN with a convolutional LSTM applied to frame differences. They tested it on the Hockey and Movies datasets [17], which contain sport and film scenes rather than surveillance footage. Cheng et al. [1] collected RWF-2000, a set of 2,000 clips from real surveillance cameras, and proposed a two-stream 3D CNN in which optical flow gates the RGB stream. Optical flow improved the accuracy but is expensive to compute. CUE-Net [11] first crops the region around the people and then applies an enhanced UniFormerV2 with efficient additive attention. It achieved the best published results on RWF-2000 and RLVS, but with 354 M parameters and 5,906 GFLOPs.`));
  c.push(H2("2.2 State space models and FuseMamba-VD"));
  c.push(P(`Mamba [6] is a state space model whose parameters depend on the input, which allows it to select what to keep from a long sequence. Vision Mamba [18] and VideoMamba [7] apply bidirectional Mamba blocks to image and video patches, and VideoMamba is pre-trained on Kinetics-400 [19]. FuseMamba-VD [2] was the first state space model designed for violence detection. Its ablation study showed that passing the class token in one direction, from the spatial to the temporal branch, gave the best result. The model is evaluated with top-1 accuracy and class-wise F1. On the DVD dataset [22] its accuracy falls to 74.13%.`));
  c.push(H2("2.3 Skeleton-based recognition"));
  c.push(P(`ST-GCN [13] treats the body joints as the nodes of a graph that is connected in space and time. PoseC3D [14] stacks 2D heatmaps of the joints into a volume, classifies it with a 3D CNN, and showed that 2D poses from a detector are a robust input. For violence, SPIL [12] treats the joints of all people in a frame as a point cloud and learns the interactions between them. Transformers [15] suit skeleton data well, because attention can link any two people or any two time steps. When attention is split into a part over time and a part over people, the cost stays small.`));
  c.push(H2("2.4 Datasets and evaluation"));
  c.push(P(`UCF-Crime [20] and XD-Violence [21] provide labels for whole videos and are mostly used for anomaly detection. RWF-2000, RLVS, SURV and VioPeru give one label per short clip and are used for clip classification, usually with accuracy and class-wise F1. DVD [22] has frame-level labels on long real-world videos, and all models tested in [2] lose about 20 points of accuracy on it. For falls, UR Fall [23] and Le2i [24] contain staged falls and daily activities recorded indoors.`));
  c.push(H2("2.5 Comparison and research gap"));
  c.push(P(`Table 1 compares the studies that are closest to ours. The most accurate violence models are large, use RGB input and solve a two-class problem. Skeleton models are small, but they have seldom been tested on surveillance violence and falls together, and they have not been compared with a recent state space model on the same videos. Our study addresses this gap.`));
  c.push(caption("Table 1", "Comparison of related studies. The parameter and GFLOP figures for CUE-Net and FuseMamba-VD are those reported in [2]."));
  c.push(table(["Study", "Method and input", "Data", "Measures", "Main finding"], [
    ["Sudhakaran and Lanz 2017 [16]", "CNN with ConvLSTM on frame differences (RGB)", "Hockey, Movies, Violent-Flows", "Accuracy", "Motion cues help; data are not from surveillance"],
    ["Cheng et al. 2021 [1]", "Flow-gated two-stream 3D CNN (RGB and flow)", "RWF-2000 (new)", "Accuracy", "First real CCTV benchmark; flow is costly"],
    ["Su et al. 2020 [12]", "Interaction learning on skeleton point clouds", "Hockey, Crowd, RWF-2000", "Accuracy", "Skeletons can model fighting interactions"],
    ["Duan et al. 2022 [14]", "3D CNN on stacked 2D pose heatmaps", "NTU RGB+D, Kinetics and others", "Top-1", "2D poses from a detector are robust"],
    ["Senadeera et al. 2024 [11]", "Person crop, UniFormerV2 and additive attention (RGB)", "RWF-2000, RLVS", "Accuracy", "Previous best; 354 M parameters"],
    ["Li et al. 2024 [7]", "Bidirectional Mamba over video patches (RGB)", "Kinetics-400, SSv2 and others", "Top-1", "Video backbone with linear cost"],
    ["Senadeera et al. 2025 [2]", "Two VideoMamba branches with GCTF (RGB)", "RWF, RLVS, SURV, VioPeru; DVD", "Top-1, class F1", "95.85% combined, 74.13% on DVD; 154.3 M parameters"],
    ["Kollias et al. 2025 [22]", "Benchmark with frame-level labels", "DVD (new)", "Top-1", "Large drop on long untrimmed video"],
    ["This work", "Skeleton transformer with time and people attention, 3 classes", "9 datasets (Table 2)", "Accuracy, macro F1, class P/R/F1, false alarms, streaming", "83.6% clip accuracy with 1.13 M parameters; also detects falls"],
  ], [17, 25, 20, 14, 24], { size: 16 }));
  c.push(spacer());

  // 3 Method
  c.push(H1("3 Method"));
  c.push(P(`Figure 1 gives an overview of the system. Each video is resampled to 15 frames per second. A pose detector and a tracker give 17 COCO keypoints for every person. A window with the four main people over 32 frames (2.1 s) is passed to SkelFormer. For live alarms, the predicted probability is combined with a simple check on the poses.`));
  c.push(...figure("fig1_pipeline.png", "Fig. 1", "Overview of the SkelFormer pipeline: pose estimation and tracking, skeleton windows of the four main people, the transformer with attention over time and over people, the read-out, and the alarm logic.", 6.3));
  c.push(H2("3.1 Problem definition"));
  c.push(P(`An input window is a tensor X of size K × T × 17 × 5, with K = 4 people and T = 32 frames, together with a binary mask M of size K × T that marks the frames in which each person is visible. Every keypoint has five features. The x and y coordinates are centred on the scene and divided by the median body height, so the size of a person in the image does not matter, while the relative positions of the people and the vertical direction are kept. The other three features are the keypoint confidence and the velocities v~x~ and v~y~ between consecutive frames. The model predicts one of three labels: normal, violence or fall.`));
  c.push(H2("3.2 Pose estimation, tracking and person selection"));
  c.push(P(`We extract poses with YOLO26s-pose [29] at an input size of 640 pixels and a confidence threshold of 0.25, and we track people with BoT-SORT [30] because it kept the track identities more stable. In each window we keep the four tracks with the highest score *presence × √(mean box area)*. In other words, we keep the people who are visible for the longest time and appear largest in the image.`));
  c.push(H2("3.3 SkelFormer"));
  c.push(P(`A small layer (linear with GELU) maps the five features of each keypoint to 16 values. The 17 joint vectors of a person are concatenated and projected to d = 128 dimensions with layer normalisation, which gives one token for each person in each frame. A learned temporal position embedding is then added. We do not add a person embedding, so the people are treated as an unordered set.`));
  c.push(P(`Each of the four blocks uses pre-normalisation and has three parts. First, temporal self-attention runs over the 32 tokens of each person, so the block can follow how each body moves. Second, social self-attention runs over the four people in each frame, so the block can relate people who are close to or touching each other. Third, an MLP with a hidden size of 4d is applied. Attention uses 4 heads and a dropout rate of 0.1, and absent people and frames are masked out.`));
  c.push(P(`For the output, the tokens of each person are averaged over the frames in which that person is visible. The resulting person vectors are pooled with both the mean and the maximum over the visible people. The two pooled vectors are concatenated (256 values) and passed to an MLP with layers of 256, 128 and 3 units. The maximum lets a single falling person or a pair of fighting people dominate the decision, and the mean keeps information about the whole scene. Because both pooling operations are symmetric, the order of the tracks has no effect on the output.`));
  c.push(P(`SkelFormer has 1.13 M parameters. This is 137 times fewer than FuseMamba-VD (154.3 M) and 9 times fewer than FuseMamba-Pose (10.26 M). On a Quadro P4000 GPU one window is classified in 10.2 ms, while the pose detector needs about 22 ms per frame on the same GPU.`));
  c.push(H2("3.4 From probabilities to alarms"));
  c.push(P(`In live use a decision is made every 0.5 s on the most recent 2.1 s of video. An alarm is raised only when the class probability is above a threshold chosen on the validation set and a pose rule is also met. For violence, at least two people must be close together. For a fall, the hip must drop by at least 0.25 body heights within 1 s, which separates a fall from lying down on a bed. The same alarm is not repeated within 10 s.`));

  // 4 Data and setup
  c.push(H1("4 Datasets and experimental setup"));
  c.push(H2("4.1 Datasets"));
  c.push(P(`Table 2 lists the nine datasets. Violent clips come from RLVS [8], SURV [9], VioPeru [10], UBI-Fights [25] and the punch and kick classes of HMDB51 [26]. Falls come from UR Fall [23], Le2i [24], CAUCAFall [27] and GMDCSA24 [28]. Normal activity comes from all nine datasets. It includes difficult negatives such as hugging, shaking hands, dancing and sitting from HMDB51, and long normal surveillance videos from UBI-Fights. The 87 non-violent "false positive" videos of VioPeru were not used for training and serve as a separate look-alike test set. RWF-2000 [1] is released only after a signed request, and we did not receive access in time. We also removed the fall class of HMDB51 from all splits. These are movie clips, and in a first run only 17% of them were recognised, because many are close-ups or stunts whose skeletons do not resemble real falls.`));
  c.push(caption("Table 2", "Number of segments per dataset and split (normal / violence / fall) and hours of video. Long segments are cut into 10 s chunks, with at most three chunks per segment. The HMDB51 falls (62, 32 and 42 segments) are excluded."));
  c.push(table(["Dataset", "Train", "Validation", "Test", "Hours"], [
    ["CAUCAFall [27]", "70 / 0 / 36", "8 / 0 / 4", "20 / 0 / 10", "0.28"],
    ["GMDCSA24 [28]", "92 / 0 / 56", "12 / 0 / 6", "30 / 0 / 15", "0.35"],
    ["HMDB51 [26]", "2,106 / 139 / 0", "172 / 43 / 0", "593 / 74 / 0", "2.96"],
    ["Le2i [24]", "73 / 0 / 69", "8 / 0 / 8", "60 / 0 / 19", "0.34"],
    ["RLVS [8]", "722 / 722 / 0", "80 / 82 / 0", "200 / 200 / 0", "2.75"],
    ["SURV [9]", "108 / 108 / 0", "12 / 12 / 0", "30 / 30 / 0", "0.18"],
    ["UBI-Fights [25]", "2,141 / 622 / 0", "239 / 69 / 0", "630 / 155 / 0", "9.99"],
    ["UR Fall [23]", "37 / 0 / 22", "3 / 0 / 2", "9 / 0 / 6", "0.10"],
    ["VioPeru [10]", "101 / 101 / 0", "11 / 11 / 0", "28 / 28 / 0", "0.51"],
    ["**Total**", "**5,450 / 1,692 / 183**", "**545 / 217 / 20**", "**1,600 / 487 / 50**", "**17.46**"],
  ], [22, 22, 18, 22, 16], { size: 17 }));
  c.push(P("In addition, VioPeru provides 87 look-alike videos (normal) that are used only for the false-alarm test.", { run: { size: 18 }, after: 160 }));
  c.push(H2("4.2 Splits and leakage control"));
  c.push(P(`For VioPeru we kept the official training and test split. The other datasets were split with a fixed random seed, stratified by label and grouped by source, so that no source appears on both sides. The groups are subjects for CAUCAFall and GMDCSA24, scenes for Le2i, recording sequences for UR Fall, source films for HMDB51, and videos for RLVS, SURV and UBI-Fights (about 80% for training and 20% for testing). From each training set, 10% was held out for validation with the same grouping. RLVS and SURV have no official split, so our test sets for them differ from those used in [2]. The per-dataset comparison with FuseMamba-VD is therefore only approximate.`));
  c.push(H2("4.3 Training"));
  c.push(P(`Each epoch draws 24,000 windows. Every class receives the same number of windows, and within a class each dataset receives a share proportional to the square root of its size. This prevents the small indoor fall datasets from being outweighed by UBI-Fights. HMDB51 receives half of its normal share. A random window is cut from each sampled segment. The augmentations are a left and right mirror with the joints swapped, scaling between 0.85 and 1.15, rotation of up to 10 degrees, Gaussian noise of 0.01 body heights, random removal of 5% of the joints to imitate occlusion, and a speed change between 0.8 and 1.25 times. The rotation is kept small because the vertical direction matters for falls. We evaluate an exponential moving average of the weights and keep the epoch with the best validation macro F1. Table 3 lists the other settings.`));
  c.push(caption("Table 3", "Training settings of FuseMamba-VD [2] and SkelFormer."));
  c.push(table(["Setting", "FuseMamba-VD [2]", "SkelFormer (ours)"], [
    ["Input", "RGB, 64 frames, 224 × 224", "Skeletons, 4 people × 32 frames (2.1 s)"],
    ["Parameters", "154.3 M", "1.13 M"],
    ["Classes", "2 (violent, non-violent)", "3 (normal, violence, fall)"],
    ["Pre-training", "VideoMamba-M on Kinetics-400", "None (trained from scratch)"],
    ["Optimiser", "AdamW, weight decay 0.05", "AdamW [31], weight decay 0.05"],
    ["Learning rate", "1.5 × 10^-5^, cosine, 5 warm-up epochs", "1 × 10^-3^, cosine, 3 warm-up epochs"],
    ["Epochs and batch size", "55 epochs, batch 16", "Up to 60 epochs (early stopping, patience 12), batch 128"],
    ["Regularisation", "Dropout 0.5, RandAugment", "Dropout 0.1, label smoothing 0.1, EMA 0.999, gradient clipping 1.0"],
    ["Hardware", "NVIDIA H100 (speed test)", "One Quadro P4000 (8 GB), about 95 s per epoch"],
  ], [22, 36, 42], { size: 17 }));
  c.push(spacer());
  c.push(H2("4.4 Evaluation measures"));
  c.push(P(`We report accuracy, macro F1, balanced accuracy and the precision (P), recall (R) and F1 of each class, at two levels. At window level, every 2.1 s window counts separately, with a new window every 0.5 s as in live use. At clip level, the class probabilities of all windows of a clip are averaged. To compare with FuseMamba-VD, we reduce the task to violent against non-violent clips, where normal and fall both count as non-violent, and report top-1 accuracy as in [2]. On the look-alike set we report the false-alarm rate, which is the share of videos predicted as violence or fall. Two runs are compared with an exact McNemar test [32] on whether each clip was classified correctly. Finally, in the streaming test the test videos are replayed as if they came from a camera and alarms are raised as described in Section 3.4. Here we report the share of labelled events that were detected, the median delay after the start of the event, and the number of false alarms per hour of normal video.`));

  // 5 Results
  c.push(H1("5 Results"));
  c.push(H2("5.1 Overall three-class results"));
  c.push(P(`Table 4 summarises the test results. On 2,137 test clips SkelFormer reached 83.6% accuracy and a macro F1 of 0.824. Falls were recognised very reliably, with a recall of 98.0% and an F1 of 90.7%. Normal activity reached an F1 of 88.7%. Violence was harder, with a recall of 74.1% and a precision of 62.6%. At window level, where every 2.1 s decision counts on its own, the accuracy was 80.5% and the violence precision fell to 47.3%, because short moments of fast normal movement were often taken for fighting. Figure 2 shows that falls were almost never confused with violence (one clip). Most errors were between normal and violence: 216 normal clips were predicted as violent and 125 violent clips as normal.`));
  c.push(caption("Table 4", "Test results in %. Run 1 used 16-frame (1.1 s) windows and kept the HMDB51 falls. The main run used 32-frame (2.1 s) windows without the HMDB51 falls."));
  c.push(table(["Measure", "Windows, run 1", "Windows, main", "Clips, run 1", "Clips, main"], [
    ["Samples", "22,402", "18,216", "2,179", "2,137"],
    ["Accuracy", "75.89", "80.51", "79.30", "**83.58**"],
    ["Macro F1", "66.32", "74.23", "73.10", "**82.44**"],
    ["Balanced accuracy", "75.67", "80.96", "74.94", "**86.04**"],
    ["Normal P / R / F1", "93.1 / 76.1 / 83.8", "92.5 / 82.9 / 87.4", "93.8 / 78.9 / 85.7", "91.6 / 86.0 / 88.7"],
    ["Violence P / R / F1", "42.9 / 75.1 / 54.6", "47.3 / 69.0 / 56.1", "54.0 / 84.0 / 65.8", "62.6 / 74.1 / 67.9"],
    ["Fall P / R / F1", "50.5 / 75.9 / 60.7", "70.0 / 91.0 / 79.1", "75.0 / 62.0 / 67.9", "84.5 / 98.0 / 90.7"],
  ], [24, 19, 19, 19, 19], { size: 17 }));
  c.push(spacer());
  c.push(...figure("fig2_confusion.png", "Fig. 2", "Clip-level confusion matrix of SkelFormer on 2,137 test clips. The colour shows the share of each true class.", 3.2));
  c.push(H2("5.2 Effect of the window length"));
  c.push(P(`Our first run used 16-frame (1.1 s) windows and still included the HMDB51 movie falls. With 2.1 s windows and without these falls, the clip accuracy on the 2,137 clips evaluated by both runs rose from 80.5% to 83.6%. The main model was right on 127 clips where run 1 was wrong, and wrong on 62 clips where run 1 was right. The exact McNemar test gives p = 2.6 × 10^-6^, so the difference is significant. The fall F1 increased from 67.9% to 90.7%, which suggests that a fall needs more than one second of context to be separated from sitting down or bending over.`));
  c.push(H2("5.3 Results per dataset"));
  c.push(P(`Figure 3 shows the clip accuracy on each dataset. The four fall datasets, recorded indoors with one or two people, reached between 86.7% and 100%. The violence datasets were harder: RLVS 88.8%, HMDB51 87.1%, UBI-Fights 76.7%, SURV 75.0% and VioPeru 73.2%. Violence recall was high on RLVS (92.5%) and SURV (83.3%) but only 58.7% on UBI-Fights and 60.7% on VioPeru. These two datasets contain distant, crowded and low-resolution CCTV views, in which the pose detector often misses people or merges two people into one.`));
  c.push(...figure("fig4_per_dataset.png", "Fig. 3", "Three-class clip accuracy of SkelFormer on each test dataset (n is the number of test clips).", 5.2));
  c.push(H2("5.4 Comparison with FuseMamba-VD and FuseMamba-Pose"));
  c.push(P(`Table 5 and Figure 4 compare the binary accuracy on the three datasets that SkelFormer shares with FuseMamba-VD. SkelFormer is 10.8 points below the published FuseMamba-VD result on RLVS, 20.0 points below on SURV and 16.0 points below on VioPeru. Compared with our FuseMamba-Pose model, which was tested on the same clips, the gaps are 8.8, 6.7 and 1.8 points. Over the 516 clips of the three datasets SkelFormer reaches 85.9%, against 93.6% for FuseMamba-Pose. The gap is smallest on VioPeru, where the low resolution also affects the RGB models, and largest on RLVS. RLVS consists of YouTube clips that often show clear visual cues such as weapons, blood or close-up hits, and a skeleton does not carry this information. This loss in accuracy is the price of a model that is 137 times smaller and never sees the image itself.`));
  c.push(caption("Table 5", "Binary accuracy (violent against non-violent, %) on the datasets shared with FuseMamba-VD. The FuseMamba-VD values are taken from [2], which used different RLVS and SURV splits. FuseMamba-Pose and SkelFormer were tested on our splits."));
  c.push(table(["Dataset", "Clips", "FuseMamba-VD [2]", "FuseMamba-Pose", "SkelFormer"], [
    ["RLVS", "400", "99.75", "97.75", "89.00"],
    ["SURV", "60", "96.67", "83.33", "76.67"],
    ["VioPeru", "56", "89.23", "75.00", "73.21"],
    ["Three datasets together", "516", "n/a", "93.60", "85.85"],
    ["Combined set with RWF-2000", "915", "95.85", "n/a", "n/a"],
    ["Input", "", "RGB", "RGB and skeletons", "Skeletons"],
    ["Parameters", "", "154.3 M", "10.26 M", "**1.13 M**"],
  ], [30, 10, 20, 20, 20], { size: 17 }));
  c.push(spacer());
  c.push(...figure("fig3_vs_paper.png", "Fig. 4", "Binary accuracy on the datasets shared with FuseMamba-VD: published FuseMamba-VD results, our FuseMamba-Pose and SkelFormer.", 5.2));
  c.push(H2("5.5 False alarms on look-alike videos"));
  c.push(P(`On the 87 look-alike videos (hugging, playing and crowds), SkelFormer predicted violence or fall for 18 videos (20.7%) at clip level and for 124 of 522 windows (23.8%). FuseMamba-Pose, evaluated in the same way, flagged 26 of the 87 videos (29.9%). Even without any alarm rules, the skeleton model therefore produced somewhat fewer false alarms of this kind.`));
  c.push(H2("5.6 Streaming evaluation"));
  c.push(P(`Table 6 compares the two models when the same test videos are replayed as a stream. For both models the thresholds were chosen on the validation set in the same way. For SkelFormer the violence threshold is 0.75, and the fall threshold is 0.5 together with the hip drop rule. SkelFormer detected more falls than FuseMamba-Pose (67.3% against 46.0%), detected them earlier (1.4 s against 1.6 s) and gave fewer false fall alarms (3.4 against 10.3 per hour). It raised no violence alarm on the 87 look-alike videos, while FuseMamba-Pose raised 7. On the other hand, it detected fewer violent events (61.3% against 68.3%), although it raised the alarm sooner (2.1 s against 2.7 s).`));
  c.push(P(`Over all of its own test datasets, SkelFormer detected 67.3% of the falls with 0.7 false fall alarms per hour. For violence it detected 68.5% of the events on RLVS but only 21.9% on UBI-Fights and 17.9% on VioPeru, and it produced 18.2 false violence alarms per hour, mostly on UBI-Fights and HMDB51.`));
  c.push(caption("Table 6", "Streaming test on the same videos for both models: detected events out of labelled events, median delay after the start of the event, and false alarms per hour of normal video."));
  c.push(table(["Measure", "FuseMamba-Pose (RGB and pose)", "SkelFormer (pose only)"], [
    ["Violent events detected", "**166 / 243 (68.3%)**", "146 / 238 (61.3%)"],
    ["Violence delay (s)", "2.67", "**2.13**"],
    ["False violence alarms per hour", "**6.8**", "8.6"],
    ["Falls detected", "23 / 50 (46.0%)", "**33 / 49 (67.3%)**"],
    ["Fall delay (s)", "1.63", "**1.43**"],
    ["False fall alarms per hour", "10.3", "**3.4**"],
    ["Violence alarms on 87 look-alike videos", "7", "**0**"],
    ["Parameters", "10.26 M", "**1.13 M**"],
  ], [40, 30, 30], { size: 17 }));
  c.push(spacer());
  c.push(H2("5.7 Training behaviour"));
  c.push(P(`Figure 5 shows the training history. The validation macro F1 rose quickly and reached its maximum of 0.731 (window level) in epoch 6. After that it stayed almost constant while the training loss continued to fall, and early stopping ended training after 19 epochs. The validation recall for falls stayed above 0.93 throughout, while the recall for violence rose slowly to about 0.71. This agrees with the test results, where falls were learned well from skeletons and violence was not.`));
  c.push(...figure("fig5_training.png", "Fig. 5", "Training loss, validation macro F1 and validation recall for violence and fall in each epoch (window level). The dotted line marks the selected epoch.", 5.4));

  // 6 Discussion
  c.push(H1("6 Discussion"));
  c.push(H2("6.1 Strengths"));
  c.push(P(`The main strength of SkelFormer is its size. With 1.13 M parameters and 10.2 ms per window, it trains in about 95 s per epoch on an 8 GB GPU and can run on an ordinary laptop. It recognises falls well, with a clip recall of 98.0% over four fall datasets, and in the streaming test it gave fewer false fall alarms than the RGB and pose model. It also flagged fewer of the look-alike videos (20.7% against 29.9% at clip level, and none in streaming). Because the classifier never receives image pixels, only keypoints have to be stored or sent over a network, which is better for privacy. Finally, the evaluation is broad. It covers nine datasets with grouped splits, a separate look-alike set, a significance test for the window length and a streaming comparison on the same videos.`));
  c.push(H2("6.2 Limitations"));
  c.push(P(`The most important limitation is the accuracy for violence. On the shared datasets the binary accuracy was 85.9%, clearly below FuseMamba-Pose (93.6%) and the published FuseMamba-VD results, and the violence precision at window level was only 47.3%. The model is weakest on crowded and distant CCTV. On UBI-Fights and VioPeru the clip-level violence recall was only about 59% to 61%, and in streaming it was much lower, because the pose detector misses or merges small people who overlap. Some information is simply not present in a skeleton, for example weapons, blood or the force of a hit.`));
  c.push(P(`The comparison with FuseMamba-VD is also only approximate, since we did not use RWF-2000 or DVD and our RLVS and SURV splits differ from those in [2]. All results come from a single training run, and some test sets are small (60 clips for SURV, 56 for VioPeru and 15 for UR Fall), so their accuracies are uncertain. Lastly, the separation of falls from lying down depends on the hip drop rule and not on the model alone.`));
  c.push(H2("6.3 Possible improvements"));
  c.push(P(`Several improvements follow from these limitations. RWF-2000 should be added to the training data and DVD to the test data. A light appearance feature, such as a small embedding of the image region around people who are close together, could be added to the skeleton model without making it large. A pose model with a higher input resolution, or splitting the image into tiles, may help with distant CCTV views. More hard negatives (sport, hugging, crowds) and more surveillance violence would also help, as would pre-training the skeleton encoder on a large action dataset. Finally, the experiments should be repeated with several random seeds and reported with confidence intervals.`));
  c.push(H2("6.4 Ethical, societal and application considerations"));
  c.push(P(`Fall and violence detection can shorten the time until help arrives, for example when an older person falls while alone at home. It also raises concerns. Surveillance affects the privacy of everyone in view of the camera. A skeleton-only classifier reduces what has to be processed, but the camera still records people, so data minimisation, limited retention and clear signs are still needed. False alarms take up the time of operators and may lead to wrongful suspicion, while missed events can be serious in safety settings. For this reason we report both look-alike false alarms and recall.`));
  c.push(P(`Most of the training videos come from YouTube and from a small number of countries, so the performance may differ for other populations, clothing, body types and camera setups. A real deployment would need local testing, a human check of every alert and compliance with data protection law. The system should support human judgement and not replace it.`));

  // 7 Conclusion
  c.push(H1("7 Conclusion and future work"));
  c.push(P(`This paper examined what a surveillance action model loses and gains when it sees only skeletons. SkelFormer, a transformer with 1.13 M parameters trained on nine datasets, recognised falls very reliably (98.0% clip recall), is 137 times smaller than FuseMamba-VD, and raised fewer false alarms on look-alike scenes than our RGB and pose model. It was clearly weaker for violence, especially in crowded and distant CCTV. Its binary accuracy was 7.8 points below our RGB and pose model on the three shared datasets, and between 10.8 and 20.0 points below the published FuseMamba-VD results on the individual datasets. We conclude that skeletons are a strong and compact basis for fall detection and a useful first stage for violence detection, but that reliable violence recognition still needs appearance information. In future work we will add RWF-2000 and DVD to the benchmark and combine the skeleton model with a light appearance feature.`));

  // Declarations
  c.push(H1("Statements and Declarations"));
  [
    "**Funding.** No funding was received for this work.",
    "**Competing interests.** The authors have no competing interests to declare.",
    "**Ethics approval and consent to participate.** Not applicable. Only publicly released research datasets were used, and no new recordings of people were made.",
    "**Consent for publication.** Not applicable.",
    "**Data availability.** All datasets are available from their original publishers [8, 9, 10, 23, 24, 25, 26, 27, 28]. The split lists, predictions and evaluation outputs are available in the code repository.",
    "**Code availability.** SkelFormer: https://github.com/Mudassarhussa1998/ActionDetection/tree/v2-skelformer. FuseMamba-Pose: https://github.com/Mudassarhussa1998/ActionDetection [33].",
    "**Author contributions.** [AUTHOR CONTRIBUTIONS, for example: M.M.H. designed and trained the model; A.F. prepared the data and ran the evaluation; F.A. reviewed the literature and wrote the first draft. All authors read and approved the final manuscript.]",
    "**Use of AI-assisted tools.** During this work the authors used Claude (Anthropic), an AI assistant, to help write and edit the text of the manuscript and to write scripts for the figures and the document layout. All experiments were run with the authors' own code and data, and every reported number comes from these runs. The authors reviewed and edited all content and take full responsibility for it.",
  ].forEach((t) => c.push(P(t, { after: 80, align: AlignmentType.LEFT })));
  c.push(H2("Acknowledgements"));
  c.push(P("The authors thank Qadeer Yasin, instructor of the Deep Learning course (CS-455) at Air University, for guidance during this project."));

  // References
  c.push(H1("References"));
  const refs = [
    "Cheng, M., Cai, K., Li, M.: RWF-2000: An open large scale video database for violence detection. In: Proc. 25th Int. Conf. Pattern Recognition (ICPR), pp. 4183-4190 (2021)",
    "Senadeera, D.C., Rauf, A., Li, S., Kollias, D., Slabaugh, G.: FuseMamba-VD: Dual branch VideoMamba with gated class token fusion for violence detection. arXiv:2506.03162 (2025). Accepted at IEEE AVSS 2026. https://doi.org/10.48550/arXiv.2506.03162",
    "Feichtenhofer, C., Fan, H., Malik, J., He, K.: SlowFast networks for video recognition. In: Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), pp. 6202-6211 (2019)",
    "Liu, Z., Ning, J., Cao, Y., Wei, Y., Zhang, Z., Lin, S., Hu, H.: Video Swin Transformer. In: Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), pp. 3202-3211 (2022)",
    "Li, K., Wang, Y., He, Y., Li, Y., Wang, Y., Wang, L., Qiao, Y.: UniFormerV2: Unlocking the potential of image ViTs for video understanding. In: Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), pp. 1632-1643 (2023)",
    "Gu, A., Dao, T.: Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752 (2023)",
    "Li, K., Li, X., Wang, Y., He, Y., Wang, Y., Wang, L., Qiao, Y.: VideoMamba: State space model for efficient video understanding. In: Computer Vision, ECCV 2024, pp. 237-255. Springer, Cham (2024)",
    "Soliman, M.M., Kamal, M.H., Nashed, M.A.E.M., Mostafa, Y.M., Chawky, B.S., Khattab, D.: Violence recognition from videos using deep learning techniques. In: Proc. 9th Int. Conf. Intelligent Computing and Information Systems (ICICIS), pp. 80-85 (2019)",
    "Aktı, Ş., Tataroğlu, G.A., Ekenel, H.K.: Vision-based fight detection from surveillance cameras. In: Proc. 9th Int. Conf. Image Processing Theory, Tools and Applications (IPTA), pp. 1-6 (2019)",
    "Huillcen Baca, H.A., Palomino Valdivia, F.L., Gutierrez Caceres, J.C.: Efficient human violence recognition for surveillance in real time. Sensors 24(2), 668 (2024)",
    "Senadeera, D.C., Yang, X., Kollias, D., Slabaugh, G.: CUE-Net: Violence detection video analytics with spatial cropping, enhanced UniformerV2 and modified efficient additive attention. In: Proc. IEEE/CVF CVPR Workshops, pp. 4888-4897 (2024)",
    "Su, Y., Lin, G., Zhu, J., Wu, Q.: Human interaction learning on 3D skeleton point clouds for video violence recognition. In: Computer Vision, ECCV 2020, pp. 74-90. Springer, Cham (2020)",
    "Yan, S., Xiong, Y., Lin, D.: Spatial temporal graph convolutional networks for skeleton-based action recognition. In: Proc. AAAI Conf. Artificial Intelligence, vol. 32 (2018)",
    "Duan, H., Zhao, Y., Chen, K., Lin, D., Dai, B.: Revisiting skeleton-based action recognition. In: Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), pp. 2969-2978 (2022)",
    "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N., Kaiser, Ł., Polosukhin, I.: Attention is all you need. In: Advances in Neural Information Processing Systems 30, pp. 5998-6008 (2017)",
    "Sudhakaran, S., Lanz, O.: Learning to detect violent videos using convolutional long short-term memory. In: Proc. 14th IEEE Int. Conf. Advanced Video and Signal Based Surveillance (AVSS), pp. 1-6 (2017)",
    "Bermejo Nievas, E., Deniz Suarez, O., Bueno García, G., Sukthankar, R.: Violence detection in video using computer vision techniques. In: Computer Analysis of Images and Patterns (CAIP), pp. 332-339. Springer, Berlin (2011)",
    "Zhu, L., Liao, B., Zhang, Q., Wang, X., Liu, W., Wang, X.: Vision Mamba: Efficient visual representation learning with bidirectional state space model. In: Proc. 41st Int. Conf. Machine Learning (ICML) (2024)",
    "Kay, W., Carreira, J., Simonyan, K., Zhang, B., Hillier, C., Vijayanarasimhan, S., Viola, F., Green, T., Back, T., Natsev, P., Suleyman, M., Zisserman, A.: The Kinetics human action video dataset. arXiv:1705.06950 (2017)",
    "Sultani, W., Chen, C., Shah, M.: Real-world anomaly detection in surveillance videos. In: Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), pp. 6479-6488 (2018)",
    "Wu, P., Liu, J., Shi, Y., Sun, Y., Shao, F., Wu, Z., Yang, Z.: Not only look, but also listen: Learning multimodal violence detection under weak supervision. In: Computer Vision, ECCV 2020, pp. 322-339. Springer, Cham (2020)",
    "Kollias, D., Senadeera, D.C., Zheng, J., Yadav, K.K.K., Slabaugh, G., Awais, M., Yang, X.: DVD: A comprehensive dataset for advancing violence detection in real-world scenarios. arXiv:2506.05372 (2025)",
    "Kwolek, B., Kepski, M.: Human fall detection on embedded platform using depth maps and wireless accelerometer. Computer Methods and Programs in Biomedicine 117(3), 489-501 (2014)",
    "Charfi, I., Mitéran, J., Dubois, J., Atri, M., Tourki, R.: Optimized spatio-temporal descriptors for real-time fall detection: comparison of support vector machine and Adaboost-based classification. Journal of Electronic Imaging 22(4), 041106 (2013)",
    "Degardin, B., Proença, H.: Iterative weak/self-supervised classification framework for abnormal events detection. Pattern Recognition Letters 145, 50-57 (2021)",
    "Kuehne, H., Jhuang, H., Garrote, E., Poggio, T., Serre, T.: HMDB: A large video database for human motion recognition. In: Proc. IEEE Int. Conf. Computer Vision (ICCV), pp. 2556-2563 (2011)",
    "[AUTHORS]: CAUCAFall: fall detection dataset in uncontrolled environments. Mendeley Data, version 5. https://doi.org/10.17632/7w7fccy7ky [complete the authors from the dataset page]",
    "[AUTHORS]: GMDCSA24: fall detection video dataset. Zenodo record 13354453 (2024). https://doi.org/10.5281/zenodo.13354453 [complete the authors from the dataset page]",
    "Jocher, G., Qiu, J.: Ultralytics YOLO (YOLO26 pose models). https://github.com/ultralytics/ultralytics (2025)",
    "Aharon, N., Orfaig, R., Bobrovsky, B.Z.: BoT-SORT: Robust associations multi-pedestrian tracking. arXiv:2206.14651 (2022)",
    "Loshchilov, I., Hutter, F.: Decoupled weight decay regularization. In: Int. Conf. Learning Representations (ICLR) (2019)",
    "McNemar, Q.: Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12(2), 153-157 (1947)",
    "Hussain, M.M., Fatima, A., Ahmad, F.: FuseMamba-Pose and SkelFormer: code, configurations and evaluation scripts. https://github.com/Mudassarhussa1998/ActionDetection (2026)",
  ];
  refs.forEach((r, i) => c.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 60 },
    indent: { left: 440, hanging: 440 }, tabStops: [{ type: TabStopType.LEFT, position: 440 }],
    children: [new TextRun({ text: `${i + 1}.\t`, size: 20, font: FONT }), ...runs(r, { size: 20 })] })));
  return c;
}

// ================================================================ ASSIGNMENT REPORT
function report() {
  const c = [];
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 120 },
    children: [new TextRun({ text: "AIR UNIVERSITY ISLAMABAD", bold: true, size: 32, font: FONT })] }));
  c.push(P("Department of Computer Science, Faculty of Computing and AI", { align: AlignmentType.CENTER }));
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 240, after: 120 },
    children: [new TextRun({ text: "Deep Learning (CS-455), Assignment 03", bold: true, size: 28, font: FONT })] }));
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 360 },
    children: [new TextRun({ text: "Research Article Writing and Submission", size: 26, font: FONT })] }));
  c.push(table(["Field", "Details"], [
    ["Course", "CS-455 Deep Learning"],
    ["Semester and section", "Fall 2026, BSCS-VII-B (Shift-II)"],
    ["Instructor", "Qadeer Yasin"],
    ["Group number", "21"],
    ["Student 1", "Muhammad Mudassar Hussain (233000)"],
    ["Student 2", "Areej Fatima (232525)"],
    ["Student 3", "Faria Ahmad (232486)"],
    ["Topic (same as Assignment 2 and the lab project)", "Violence and fall detection in surveillance video. Reproduced study: FuseMamba-VD (Senadeera et al., 2025)"],
    ["Manuscript title", TITLE],
    ["Selected venue", "Signal, Image and Video Processing (Springer Nature)"],
    ["Submission ID and date", "[SUBMISSION ID], [DATE]"],
    ["Code repository", "SkelFormer: https://github.com/Mudassarhussa1998/ActionDetection/tree/v2-skelformer. FuseMamba-Pose: https://github.com/Mudassarhussa1998/ActionDetection"],
  ], [32, 68], { size: 20, leftAll: true }));
  c.push(pageBreak());

  c.push(H1("Contents"));
  c.push(...numbered([
    "Part (a): Venue analysis",
    "Part (b): Manuscript format analysis",
    "Parts (c) to (f): Summary of the analysis and its place in the manuscript",
    "Submission package and evidence",
    "Appendix: Full manuscript",
  ]));

  // (a)
  c.push(H1("Part (a): Venue analysis (5 marks)"));
  c.push(H2("Candidate venues"));
  c.push(P(`We considered three Springer Nature journals that publish work on video analysis and recognition. All three use the same author template, so the manuscript would not need to be reformatted if it had to be sent to the second choice. The indexing status of the selected journal has to be confirmed in the official databases on the day of submission, as described below.`));
  c.push(table(["Venue", "Fit with our paper", "Considerations"], [
    ["Signal, Image and Video Processing (SIViP)", "Image and video processing, analysis and recognition, with experimental evaluation", "Broad scope and regular research articles. Hybrid journal; the subscription route has no publication fee (to be confirmed)"],
    ["Journal of Real-Time Image Processing", "Real-time image and video systems; our model needs 10 ms per window", "Expects a focus on real-time implementation, while our paper mainly studies accuracy"],
    ["The Visual Computer", "Computer vision and graphics, including action recognition", "Wider graphics scope; kept as the backup choice"],
  ], [30, 38, 32], { size: 18, leftAll: true }));
  c.push(spacer());
  c.push(H2("Selected venue"));
  c.push(table(["Item", "Details"], [
    ["Venue name", "Signal, Image and Video Processing (SIViP)"],
    ["Publisher", "Springer Nature (Springer London)"],
    ["Official URL", "https://link.springer.com/journal/11760"],
    ["ISSN", "Print 1863-1703, online 1863-1711 (to be confirmed on the MJL entry)"],
    ["Scope", "Theory and applications of signal, image and video processing, including video analysis, pattern recognition and computer vision"],
    ["Reason for selection", "Our paper is an experimental video recognition study with a clear comparison to a reproduced method. It fits the scope of the journal, follows the Springer Nature template, and can be submitted without a fee on the subscription route."],
    ["Web of Science (MJL) status", "[Copy from https://mjl.clarivate.com: index name, for example Science Citation Index Expanded, and the date checked]"],
    ["Scopus status", "[Copy from https://www.scopus.com/sources: coverage years, active status and the date checked]"],
    ["Evidence", "Screenshots in Figures E-1 (MJL) and E-2 (Scopus)"],
  ], [28, 72], { size: 18, leftAll: true }));
  c.push(spacer());
  c.push(H2("Verification procedure"));
  c.push(...numbered([
    "Open https://mjl.clarivate.com/, search for the title \"Signal Image and Video Processing\", and record the Web of Science Core Collection index and the ISSN.",
    "Open https://www.scopus.com/sources, search for the same title, and check that its coverage is active and not discontinued.",
    "Take full-window screenshots of both pages with the URL and date visible, and insert them as Figures E-1 and E-2.",
    "If either database does not list the journal as active, do not submit to it. Use the backup venue and repeat the checks.",
  ]));

  // (b)
  c.push(H1("Part (b): Manuscript format analysis (5 marks)"));
  c.push(P(`SIViP follows the standard Springer Nature author guidelines, which are linked from the "Submission guidelines" page of the journal. The table below lists each requirement and how our manuscript meets it. Items marked "confirm" must be checked against the live guidelines before upload.`));
  c.push(table(["Requirement (Springer Nature guidelines)", "How the manuscript meets it"], [
    ["Template: Springer Nature LaTeX or Word template; an editable source file is required", "The manuscript is an editable Word file that follows the order of the template. A LaTeX version (sn-jnl) is also available."],
    ["Title page: concise title, all author names and affiliations, e-mail of the corresponding author (ORCID recommended)", "Title, three authors, affiliation and corresponding author line on page 1 (e-mail and ORCIDs to be added)"],
    ["Abstract: 150 to 250 words without references (confirm)", "One paragraph of about 250 words without citations"],
    ["Keywords: 4 to 6", "Six keywords"],
    ["Sections: Introduction, Methods, Results, Discussion, Conclusion (structure flexible for research articles)", "Introduction, Related work, Method, Datasets and setup, Results, Discussion, Conclusion"],
    ["Statements and Declarations: competing interests and funding are mandatory; data and code availability, ethics and author contributions", "All included under \"Statements and Declarations\""],
    ["Use of AI tools must be disclosed, and AI tools cannot be authors", "An AI tools statement is included (to be completed by the authors)"],
    ["Reference style: Springer numbered or author and year, depending on the journal (confirm)", "Numbered in order of citation: Author, Initials: Title. Journal Volume(Issue), pages (Year)"],
    ["Figures: high resolution (at least 300 dpi), numbered, with captions, also uploaded as separate files", "Five figures at 300 dpi, numbered Fig. 1 to Fig. 5 with captions; PNG files supplied separately"],
    ["Tables: editable (not images), numbered, with captions above", "Six editable Word tables with captions above"],
    ["Length limit (confirm on the guidelines page)", "About 5,500 words including references"],
  ], [48, 52], { size: 18, leftAll: true }));
  c.push(spacer());

  // (c)-(f)
  c.push(H1("Parts (c) to (f): Summary of the analysis"));
  c.push(P("The full analysis for these parts is in the manuscript (Appendix). This section summarises the main points and shows where each part is answered."));
  c.push(H2("(c) Literature analysis (10 marks)"));
  c.push(P(`We reviewed RGB violence detectors (ConvLSTM, flow-gated RWF-2000 network, CUE-Net), state space video models (Mamba, Vision Mamba, VideoMamba, FuseMamba-VD), skeleton models (ST-GCN, PoseC3D, SPIL) and the main datasets (RWF-2000, RLVS, SURV, VioPeru, UCF-Crime, XD-Violence, DVD, UR Fall, Le2i). Table 1 of the manuscript compares nine studies by method, data, measures and findings. The review shows that the best violence models are large, use RGB input and only separate two classes, while small skeleton models have not been tested on surveillance violence and falls together. This gap defines our research question and contributions (manuscript Sections 1 and 2).`));
  c.push(H2("(d) Method and results analysis (10 marks)"));
  c.push(P(`Our method, SkelFormer, classifies 2.1 s skeleton windows of the four main people as normal, violence or fall with 1.13 M parameters. It was trained on nine datasets (17.5 h of video) with grouped splits. On 2,137 test clips it reached 83.6% accuracy, 0.824 macro F1 and 98.0% fall recall. Compared with the reproduced study, its binary accuracy on RLVS, SURV and VioPeru (89.0%, 76.7% and 73.2%) is below the published FuseMamba-VD results (99.75%, 96.67% and 89.23%) and below our FuseMamba-Pose model. In a streaming test it detected more falls and gave fewer false alarms than FuseMamba-Pose, but detected fewer violent events. Details are in manuscript Sections 3 to 5, Tables 2 to 6 and Figures 1 to 5.`));
  c.push(H2("(e) Strengths, limitations and improvements (10 marks)"));
  c.push(P(`The strengths are the small size and speed of the model, its strong fall recognition, fewer false alarms on look-alike videos and better privacy, since no image pixels reach the classifier. The limitations are the lower violence accuracy, especially on crowded and distant CCTV, the missing RWF-2000 and DVD experiments, the use of a single training run and the dependence on a hip drop rule for falls. Realistic improvements and the ethical and societal issues (privacy, false alarms, dataset bias and the need for human review) are discussed in manuscript Section 6.`));
  c.push(H2("(f) Manuscript preparation (10 marks)"));
  c.push(P(`The manuscript in the Appendix contains all required components: title, authors, affiliation and corresponding author, abstract and keywords, introduction and research problem, related work, method and architecture, datasets and setup, results and comparison, discussion, conclusion, Statements and Declarations, and 33 numbered references in Springer style.`));
  c.push(table(["Part", "Requirement", "Manuscript section"], [
    ["(c) Literature analysis", "Recent studies compared by method, data, measures and findings; research problem and contribution", "Sections 1 and 2, Table 1"],
    ["(d) Method and results analysis", "Dataset, method, architecture, setup and results with tables and figures; comparison with the reproduced study", "Sections 3 to 5, Tables 2 to 6, Figures 1 to 5 (comparison in Section 5.4)"],
    ["(e) Strengths, limitations and improvements", "Strengths and limitations, improvements, ethical and societal aspects", "Sections 6.1 to 6.4"],
    ["(f) Manuscript preparation", "Complete article in the venue format with declarations and references", "Whole manuscript (Appendix)"],
  ], [26, 44, 30], { size: 18, leftAll: true }));
  c.push(spacer());

  // evidence
  c.push(H1("Submission package and evidence"));
  c.push(table(["Item", "Status or file"], [
    ["Final manuscript (PDF and editable source)", "SkelFormer_Manuscript_SIViP.pdf and .docx"],
    ["Exact PDF generated by the journal system", "[file name]"],
    ["Submission screenshot (venue, title, submission ID, date) or confirmation e-mail", "[insert as Figure E-3]"],
    ["Web of Science MJL screenshot", "[insert as Figure E-1]"],
    ["Scopus Sources screenshot", "[insert as Figure E-2]"],
    ["Author guidelines and template link", "https://link.springer.com/journal/11760 (Submission guidelines)"],
    ["Code repository", "https://github.com/Mudassarhussa1998/ActionDetection/tree/v2-skelformer"],
    ["File name for Google Classroom", "Deep Learning_CS455_Assignment3_21_ViolenceDetection.pdf"],
  ], [55, 45], { size: 18, leftAll: true }));
  c.push(P("Figure E-1. [Screenshot of the Web of Science Master Journal List entry]", { align: AlignmentType.CENTER, para: { spacing: { before: 400, after: 400 } } }));
  c.push(P("Figure E-2. [Screenshot of the Scopus Sources entry]", { align: AlignmentType.CENTER, para: { spacing: { before: 400, after: 400 } } }));
  c.push(P("Figure E-3. [Screenshot of the submission confirmation or the confirmation e-mail]", { align: AlignmentType.CENTER, para: { spacing: { before: 400, after: 400 } } }));
  c.push(pageBreak());
  c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: "Appendix: Manuscript as submitted", bold: true, size: 28, font: FONT })] }));
  return c;
}

// ================================================================ document setup
function doc(children) {
  return new Document({
    creator: "Muhammad Mudassar Hussain, Areej Fatima, Faria Ahmad",
    title: TITLE,
    styles: {
      default: {
        document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276 } } },
        heading1: { run: { font: FONT, size: 26, bold: true, color: "000000" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true } },
        heading2: { run: { font: FONT, size: 23, bold: true, color: "000000" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true } },
      },
    },
    numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { run: { font: FONT }, paragraph: { indent: { left: 540, hanging: 300 } } } }] }] },
    sections: [{
      properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, font: FONT })] })] }) },
      children,
    }],
  });
}

(async () => {
  const words = ABSTRACT.split(/\s+/).length;
  if (words > 250) throw new Error(`abstract has ${words} words`);
  console.log("abstract words:", words);
  const files = {
    "SkelFormer_Manuscript_SIViP.docx": manuscript(),
    "Deep Learning_CS455_Assignment3_21_ViolenceDetection.docx": [...report(), ...manuscript()],
  };
  for (const [name, children] of Object.entries(files)) {
    const buf = await Packer.toBuffer(doc(children));
    fs.writeFileSync(path.join(OUT, name), buf);
    console.log("wrote", name, buf.length, "bytes");
  }
})();
