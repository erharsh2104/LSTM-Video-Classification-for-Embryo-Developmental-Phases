# Embryo Developmental Phase Classification (MobileNetV2 + Attention-LSTM)

Classifies each frame of a time-lapse embryo video into one of 16 developmental phases (tPB2 → tHB). A frozen ImageNet **MobileNetV2** turns each frame into a feature vector. A 2-layer **LSTM with attention pooling** reads a sliding window of 10 consecutive frames and predicts the phase of the last frame. Training uses a **combined loss**: class-weighted cross-entropy plus an ordinal phase-distance penalty.

> Source notebook: `Dlmi_Assigt (1).ipynb` (run on Kaggle, Tesla T4 GPU, PyTorch)

---

## Table of Contents
1. [Highlights](#highlights)
2. [Architecture Diagram](#architecture-diagram)
3. [Pipeline Overview](#pipeline-overview)
4. [Dataset](#dataset)
5. [Model Details](#model-details)
6. [Loss Function](#loss-function)
7. [Training Setup](#training-setup)
8. [Results](#results)
9. [Project Structure](#project-structure)
10. [How to Run](#how-to-run)
11. [Known Limitations and Future Work](#known-limitations-and-future-work)

---

## Highlights

| Item | Value |
|---|---|
| Task | 16-class embryo phase classification from video frames |
| Backbone | MobileNetV2 (ImageNet, **frozen**), 1280-d features |
| Temporal model | 2-layer LSTM (hidden 512) + soft attention pooling |
| Sequence length | 10 consecutive frames, label = phase of the last frame |
| Loss | Weighted CE (effective-number weights) + 1.5 × ordinal distance loss |
| Imbalance handling | `WeightedRandomSampler` + class-balanced loss weights |
| Split | By **video** (70/15/15) to prevent leakage |
| Trainable params | 8,424,976 |
| **Test accuracy** | **57.18%** (macro F1 0.49, weighted F1 0.59) |

---

## Architecture Diagram

### End-to-end model

```mermaid
flowchart LR
    A["Video frames<br/>(10 consecutive)<br/>224×224×3"] --> B["MobileNetV2<br/>(frozen, ImageNet)"]
    B --> C["Feature sequence<br/>(10 × 1280)"]
    C --> D["LSTM<br/>2 layers, hidden=512<br/>dropout 0.3"]
    D --> E["Hidden states<br/>(10 × 512)"]
    E --> F["Attention Pooling<br/>Linear(512→1) + softmax"]
    F --> G["Context vector<br/>(512)"]
    G --> H["Classifier head<br/>LayerNorm → Dropout(0.3)<br/>→ Linear(512→256) → ReLU<br/>→ Dropout(0.15) → Linear(256→16)"]
    H --> I["Logits (16)<br/>phase of last frame"]
```

### Data and training pipeline

```mermaid
flowchart TD
    subgraph DATA["1. Data preparation"]
        I1["Frame images<br/>704 video folders"] --> M["Parse RUN index → frame number<br/>Map to phase via CSV ranges"]
        I2["Annotation CSVs<br/>phase, start_frame, end_frame"] --> M
        M --> S["Subset: 400 videos<br/>169,630 labelled frames"]
    end

    subgraph FEAT["2. Feature extraction (one-time)"]
        S --> N["MobileNetV2 (frozen)<br/>batch = 64"]
        N --> CACHE[("Feature cache<br/>{path: 1280-d tensor}")]
    end

    subgraph SEQ["3. Sequence building"]
        CACHE --> W["Sliding window (len 10)<br/>166,030 sequences"]
        W --> SP["Video-wise split<br/>Train 280 / Val 60 / Test 60 videos"]
    end

    subgraph TRAIN["4. Training"]
        SP --> DL["DataLoader<br/>WeightedRandomSampler (train)"]
        DL --> MODEL["EmbryoLSTM"]
        MODEL --> LOSS["CombinedLoss<br/>WCE + 1.5 · Ordinal"]
        LOSS --> OPT["Adam + ReduceLROnPlateau<br/>Early stopping (patience 7)"]
        OPT --> MODEL
    end

    subgraph EVAL["5. Evaluation"]
        MODEL --> T["Test set"]
        T --> R["Accuracy, classification report,<br/>confusion matrix"]
    end
```

### Loss composition

```mermaid
flowchart LR
    L["Logits (B×16)"] --> CE["Weighted Cross-Entropy<br/>(class-balanced weights)"]
    L --> SM["Softmax"] --> ER["Expected rank<br/>Σ p_c · o_c"]
    ER --> OD["Ordinal distance<br/>((r̂ − r_true)/(C−1))²"]
    CE --> SUM(("+"))
    OD -- "× λ = 1.5" --> SUM
    SUM --> TOTAL["Total loss"]
```

---

## Pipeline Overview

1. **Data preparation.** Read per-video annotation CSVs (`phase, start_frame, end_frame`). Extract the frame number from each filename (`...RUN<N>.jpeg`) and label each frame by the phase range containing that number. Frames outside any range are dropped (25,603 frames).
2. **Feature extraction.** Pass every frame through a frozen MobileNetV2 (classifier removed). Cache the 1280-d vectors in memory. The notebook took about 31 minutes on a T4 for 169,630 frames. After that, LSTM epochs take about 14 s each.
3. **Sequence building.** Slide a window of 10 frames over each video. The target is the label of the last frame.
4. **Video-wise split.** Shuffle videos (seed 42) and split 70/15/15, so no video appears in more than one split.
5. **Training.** Adam with `ReduceLROnPlateau` (×0.5, patience 3), gradient clipping (max-norm 1.0), early stopping on validation loss, and restoration of the best weights.
6. **Evaluation.** Test accuracy, per-class precision/recall/F1, and a confusion matrix.

---

## Dataset

- **Source (Kaggle):** `abhishekbuddiga06/embryo-dataset`
  - `embryo_dataset/`: 704 video folders of per-frame JPEGs (e.g. `AA83-7/D2013.01.28_S0717_I132_WELL7_RUN1.jpeg`)
  - `embryo_dataset_annotations/`: 704 CSVs (e.g. `AA83-7_phases.csv`) with columns `phase, start_frame, end_frame`
- **Used:** a random subset of 400 videos (`MAX_VIDEOS = 400`, seed 42), giving 169,630 labelled frames and 166,030 sequences.

### Phase order (ordinal ranks)

| Rank | Phase | Meaning | Rank | Phase | Meaning |
|---|---|---|---|---|---|
| 0 | tPB2 | 2nd polar body extrusion | 8 | t7 | 7-cell |
| 1 | tPNa | Pronuclei appearance | 9 | t8 | 8-cell |
| 2 | tPNf | Pronuclei fading | 10 | t9+ | 9+ cells |
| 3 | t2 | 2-cell | 11 | tM | Morula |
| 4 | t3 | 3-cell | 12 | tSB | Start of blastulation |
| 5 | t4 | 4-cell | 13 | tB | Blastocyst |
| 6 | t5 | 5-cell | 14 | tEB | Expanded blastocyst |
| 7 | t6 | 6-cell | 15 | tHB | Hatching blastocyst |

### Split

| Split | Videos | Sequences |
|---|---|---|
| Train | 280 | 114,613 |
| Val | 60 | 26,040 |
| Test | 60 | 25,377 |

---

## Model Details

**`EmbryoLSTM`**: 8,424,976 trainable parameters, plus about 3.5M frozen in the MobileNetV2 backbone.

| Component | Configuration | Params |
|---|---|---|
| LSTM | input 1280, hidden 512, 2 layers, dropout 0.3, `batch_first` | 5,773,312 |
| AttentionPool | `Linear(512, 1)` → softmax over time → weighted sum | 513 |
| Classifier | LayerNorm(512) → Dropout(0.3) → Linear(512, 256) → ReLU → Dropout(0.15) → Linear(256, 16) | 136,464 |

Attention pooling replaces "last time-step only", so the model can weight the most informative frames in the window.

---

## Loss Function

**Total loss = L_WCE + λ · L_ord**, with λ = 1.5

- **L_WCE** is cross-entropy with class-balanced weights from the effective number of samples (Cui et al., 2019, β = 0.999). It counters the heavy class imbalance.
- **L_ord** is the ordinal distance loss:

  `L_ord = mean( ((Σ_c p_c · o_c − o_true) / (C − 1))² )`

  where `p_c` is the softmax probability and `o_c` is the biological rank of class `c`. It penalises predictions that land far from the true phase on the developmental timeline. Confusing t4 with t5 costs less than confusing t4 with tEB.

---

## Training Setup

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam (lr 1e-3, weight decay 1e-5) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 3) |
| Batch size | 128 |
| Max epochs / patience | 20 / 7 (stopped at epoch 17) |
| Gradient clipping | max-norm 1.0 |
| Sampling | `WeightedRandomSampler` (inverse class frequency) |
| Seed | 42 |

---

## Results

**Test accuracy: 57.18%**, up 12.76 points from the 44.42% baseline. Best validation accuracy was about 59.4% (epoch 10).

| Phase | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| tPB2 | 0.35 | 0.71 | 0.47 | 285 |
| tPNa | 0.88 | 0.72 | 0.79 | 3370 |
| tPNf | 0.58 | 0.74 | 0.65 | 526 |
| t2 | 0.68 | 0.74 | 0.71 | 2497 |
| t3 | 0.27 | 0.31 | 0.29 | 468 |
| t4 | 0.59 | 0.51 | 0.55 | 2306 |
| t5 | 0.19 | 0.24 | 0.21 | 689 |
| t6 | 0.14 | 0.22 | 0.17 | 719 |
| t7 | 0.11 | 0.10 | 0.10 | 963 |
| t8 | 0.55 | 0.44 | 0.49 | 2657 |
| t9+ | 0.72 | 0.64 | 0.68 | 4601 |
| tM | 0.46 | 0.59 | 0.52 | 1508 |
| tSB | 0.49 | 0.53 | 0.51 | 1628 |
| tB | 0.38 | 0.53 | 0.44 | 980 |
| tEB | 0.81 | 0.70 | 0.75 | 2178 |
| tHB | 0.50 | 0.50 | 0.50 | 2 |
| **Macro avg** | **0.48** | **0.51** | **0.49** | 25,377 |
| **Weighted avg** | **0.61** | **0.57** | **0.59** | 25,377 |

**Observations**
- The strongest phases are tPNa, tEB, t2 and t9+: visually distinct, or with many samples.
- The weakest are the intermediate cleavage stages (t5, t6, t7, t3), which look alike and last only a few frames.
- Training accuracy reaches about 92% while validation stays near 59%, a large generalisation gap (see below).
- tHB has only 2 test samples, so its score is not meaningful.

---

## Project Structure

```
.
├── README.md
└── Dlmi_Assigt (1).ipynb      # full pipeline
    ├── Setup & imports
    ├── Configuration (paths, phase order, hyperparameters)
    ├── Explore dataset structure
    ├── 1. Data preparation (annotations → frame labels)
    ├── 2. CNN feature extraction (frozen MobileNetV2)
    ├── 3. Sequence building & video-wise split
    ├── 4. SequenceDataset & DataLoaders
    ├── 5. EmbryoLSTM model (LSTM + AttentionPool + classifier)
    ├── 6. Custom loss (weighted CE + ordinal distance)
    ├── 7. Training with early stopping
    ├── 8. Evaluation (report, confusion matrix, curves)
    └── 9. Final summary
```

Expected data layout:

```
<IMAGE_DIR>/<video_name>/*.jpeg        # frames, named ...RUN<frame_number>.jpeg
<ANNOT_DIR>/<video_name>_phases.csv    # rows: phase,start_frame,end_frame (no header)
```

---

## How to Run

1. Open the notebook on **Kaggle** (GPU enabled) and attach the dataset `abhishekbuddiga06/embryo-dataset`. Or run locally and edit `IMAGE_DIR` and `ANNOT_DIR` in the Configuration cell.
2. Install dependencies:
   ```powershell
   pip install torch torchvision torchsummary scikit-learn pandas numpy pillow matplotlib seaborn
   ```
3. Run all cells top to bottom. Feature extraction is the slow step (about 30 minutes for 400 videos on a T4).
4. To use all videos, set `MAX_VIDEOS = None`.

Key configuration values are in the Configuration cell: `SEQ_LEN`, `HIDDEN_DIM`, `NUM_LSTM_LAYERS`, `LAMBDA_ORD`, `LR`, `EPOCHS`, `PATIENCE`.

---

## Known Limitations and Future Work

- **Overfitting.** Train accuracy of about 92% against validation of about 59%. Try stronger regularisation, fewer LSTM parameters, or feature-level augmentation.
- **Frozen, ImageNet-only features.** ImageNet features are not tuned to embryo morphology. Fine-tuning the last MobileNetV2 blocks, or using a domain-specific backbone, should help the cleavage stages (t3–t7).
- **Short temporal context.** A window of 10 frames cannot see long-range progression. Longer windows, frame subsampling, or a bidirectional LSTM / Transformer could help. Phases are monotonic in time, so a monotonic decoder (e.g. Viterbi or CRF over phase order) could clean up the predictions.
- **Subset only.** Only 400 of 704 videos were used.
- **Data-handling details.** `get_frame_label` iterates over DataFrame rows per frame, which is slow, and could be vectorised. The `SEQ_LEN` comments in the notebook say 5, but the value used is 10.
- **Rare class.** tHB has too few samples to evaluate or learn reliably.
