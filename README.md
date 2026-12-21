# SkatingEVA: judge-referenced evaluation of figure-skating jump GOE

This repository contains the evaluation protocol, labels, splits, and saved predictions for the paper

> **SkatingEVA: What Can Automatic Evaluation Distinguish in Figure-Skating Jumps? A Judge-Referenced Analysis of Grade of Execution**<br>
> Yihan Wang, Ryota Tanaka, Keisuke Fujii (under review)

![Overview of SkatingEVA](assets/overview.png)

*Overview of SkatingEVA.*

- **(a) Stage 1.** VIFSS pose embeddings and audio features train a BiGRU motion encoder and an LSTM music encoder with a symmetric InfoNCE loss.
- **(b) Stage 2.** The encoders are fine-tuned with three heads: jump type, synchronization score, and GOE. The clip-level GOE predictions of an element are averaged into one element score. Like each held-out judge, this score is compared with the trimmed mean of the other eight judges.

With these files you can reproduce every model number in the paper's main results (Tables 2–4), the DanceMVP ablations (Table C1), and the program-disjoint results (Table D1), and you can evaluate your own GOE predictions with the same protocol.

## Contents

| Path | Content |
|---|---|
| `data/elements.csv` | 1,072 judged jump elements (734 Singles, 338 two-jump Combos) of 188 skaters from 11 competition segments. For each element: its protocol identity (segment, starting number, element number, element code), the integer grades of all nine judges, the normalized target, a pseudonymous skater ID, and the starting number. |
| `data/clips.csv` | The 1,410 jump clips that make up these elements, identified by the VPD video name and frame range, with their jump type and element key. |
| `data/vifss_pose_embeddings.npz` | The 36-dimensional VIFSS pose embeddings used as model input, one float32 array of shape (frames, 36) per clip, keyed by `clip_name`. NaN marks a frame without a detection (one frame in total). The embeddings were computed with the initial version of the VIFSS encoder (<https://github.com/ryota-skating/VIFSS>). Their detector and 2D pose estimator differ from the VIFSS pipeline: Faster R-CNN (R50-FPN, COCO) and ViTPose-B (256x192, COCO), whereas VIFSS uses YOLOv8 and DWPose. |
| `splits/skater_disjoint.json` | Five skater-disjoint splits (seeds 41–45), used for all main results. All programs of a skater are on the same side. |
| `splits/program_disjoint.json` | Five program-disjoint splits (seeds 41–45), used in the appendix. |
| `predictions/skater_disjoint.csv` | Clip-level validation predictions on each skater-disjoint split for the 17 models in the paper: four SkatingEVA variants, MUSDL, CoRe, DanceMVP and its three-task variant, and nine DanceMVP ablations. |
| `predictions/program_disjoint.csv` | Clip-level validation predictions on the program-disjoint splits for the eight main models. |
| `evaluate.py` | Judge-referenced evaluation script. |
| `tools/extract_music_features.py` | The extractor of the 549-dimensional music features (87 frames per clip) used in the paper; input is the MP4 of one annotated clip. |
| `expected_output/` | Output of `evaluate.py` on the released predictions. |

## Target and judge-referenced protocol

The target of element *e* is the trimmed mean of the nine judges' grades (dropping the single highest and lowest grade) divided by the maximum grade (3 for the ±3 scale up to 2017/18, 5 for the ±5 scale from 2018/19). The target lies in [−1, 1]. It is not the official GOE in points: no base-value factor is applied.

Each model is also compared with a single judge, using the same reference for both. For judge *j*, the reference r<sub>e,j</sub> is the trimmed mean of the other eight judges' grades, divided by the maximum grade. All judge-referenced metrics are averaged over the nine judges:

- **MSE_j**: mean squared error against r<sub>e,j</sub>.
- **AUC-neg**: separation of elements with r<sub>e,j</sub> < 0 from those with r<sub>e,j</sub> ≥ 0.
- **rho_neg** and **rho_nonneg**: Spearman correlation within elements with negative grades and within elements with non-negative grades, respectively.

Two references are evaluated in the same way:

- **Single judge**: judge *j*'s own grade is the prediction.
- **Starting order (no video)**: a least-squares line on the skater's relative starting position (starting number − 1) / (max starting number − 1), fitted on the training elements of each split. In the short program, the starting order is drawn within blocks formed from the skaters' prior ranking.

The columns MSE9, r9, and rho9 are computed against the nine-judge target.

## Usage

```bash
pip install -r requirements.txt
python evaluate.py                    # skater-disjoint splits (main results)
python evaluate.py --splits program   # program-disjoint splits (appendix)
python evaluate.py --pred my_predictions.csv
```

A prediction file has the columns `model, seed, clip_name, element_key, goe_pred`:

- `goe_pred` must be on the normalized target scale.
- The clip predictions of an element are averaged.
- Every validation element of every seed must be predicted.

You can also give one row per element, with any `clip_name`.

The released predictions reproduce the paper:

```
python evaluate.py | diff - expected_output/skater_disjoint.txt
```

## Data sources

The clips, frame ranges, and jump types come from the public figure-skating annotations of VPD (<https://github.com/jhong93/vpd>). The YouTube identifiers of the 11 source broadcasts are listed in the E2E-Spot repository (<https://github.com/jhong93/spot>).

We derived the GOE labels from the public ISU "Judges Details per Skater" protocols. Each clip was matched to a protocol element by aligning the jump types in temporal order; GOE values were not used for the matching. The labels were then audited against the protocols, as described in the paper.

Skater IDs are pseudonymous. They identify the same skater across competitions, which the skater-disjoint splits require.

This repository does not include:

- **Broadcast videos.** We do not redistribute them.
- **Music features.** They can be recomputed from the clip MP4s with `tools/extract_music_features.py`, which needs `librosa`, `moviepy` (1.x), and FFmpeg in addition to `requirements.txt`.

## Model names

| Name in files | Name in the paper |
|---|---|
| `full` | full (motion + music; jump classification, synchronization, GOE) |
| `cls_goe` | cls_goe (motion + music; classification and GOE) |
| `motion_goe` | motion_goe (motion only, Stage-1 initialized) |
| `motion_goe_scratch` | motion_goe_scratch (motion only, trained from scratch) |
| `musdl` | MUSDL (multi-judge variant) |
| `core` | CoRe |
| `dancemvp` | DanceMVP, GOE only |
| `dmvp_mt` | DanceMVP, three tasks |
| `dmvp_*` (others) | DanceMVP ablations (Appendix) |

## License

The code is released under the MIT License (see `LICENSE`). The labels and splits are provided for research use.

## Citation

The citation will be added when the paper is published.
