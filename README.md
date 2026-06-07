# TAAC 2026 · Tencent Advertising Algorithm Competition — PCVR Prediction (Improved)

> A heavily improved version of the official **PCVRHyFormer baseline** for ad conversion-rate (pCVR) prediction.
> On top of the RankMixer / HyFormer backbone, it stacks a full suite of **industrial-grade recommendation techniques** (hashed embeddings, DCN-v2, SE-Net, DIN, time-aware modeling, EMA, two-stage training, etc.), together with time-distribution-aware sample weighting and multiple loss functions.

---

## 🎯 Goal

This project targets the **TAAC 2026 challenge: "Towards Unifying Sequence Modeling and Feature Interaction for Large-scale Recommendation"**, which addresses a long-standing split in recommendation research.

Recommender systems power both large-scale content platforms (feeds, short videos) and digital advertising (CTR/CVR prediction), directly shaping user experience, engagement, and revenue. Operating under massive traffic and strict latency constraints, they make billions of real-time decisions daily. Over the past two decades, the field has progressed along two largely independent branches:

- **Feature interaction models** — modeling high-dimensional, multi-field categorical and contextual features.
- **Sequential models** — capturing the temporal dynamics of user behavior via embedding-based retrieval and Transformer-style ranking.

Their separation has created structural bottlenecks in industrial systems: shallow cross-paradigm interaction, inconsistent optimization objectives, limited scalability, and growing hardware/engineering complexity that worsen as sequence lengths and model scale grow.

**The task:** develop a **unified tokenization scheme** and a **homogeneous, stackable backbone** that jointly models sequential user behaviors and non-sequential multi-field features within a single architecture for **CVR prediction**. Submissions are ranked by a single **AUC (ROC)** metric.

Accordingly, our model treats both the user behavior sequences and the non-sequential user/item features as a shared token space, fused by a stackable HyFormer + RankMixer backbone — so that sequence modeling and feature interaction happen together rather than in separate towers. The improvements documented below extend this unified backbone with stronger feature crossing, time-aware modeling, and training/scaling techniques.

---

## 🏆 Leaderboard Result

![Leaderboard](training/assets/leaderboard.jpg)

> 📑 See [`training/ABLATION.md`](training/ABLATION.md) for the full ablation study (per-experiment AUC, what worked and what didn't). Inference takes ~65 minutes per run; training is ~26 min/epoch with AMP.

---

## 🗂️ Repository Layout

```
.
├── baseline/                # The original official baseline (reference point)
├── training/                # Improved training code (this work)
│   ├── model.py             # Backbone + all new modules (PCVRHyFormer, etc.)
│   ├── dataset.py           # Data loading / time feature engineering / sampling / weighting
│   ├── train.py             # Training entry, 80+ configurable switches
│   ├── trainer.py           # Training loop: EMA / schedulers / two-stage / re-init
│   ├── sample_weights.py    # Time-distribution-aware sample weighting utilities
│   ├── ns_groups.json       # NS grouping example
│   ├── ns_group_improved.json  # Improved semantic feature grouping
│   ├── run.sh               # Multiple training configurations
│   ├── ABLATION.md          # Full ablation study
│   └── assets/              # Leaderboard screenshot, etc.
├── inference/               # Inference / submission code
├── reference/               # Reference papers (HyFormer, InterFormer, OneTrans)
├── analysis_output/         # Dataset analysis artifacts
├── exploration.ipynb        # Dataset exploration notebook
├── column_dictionary.md     # Inferred dataset column dictionary
├── feature_usage.md         # Which features the model consumes
├── hyperpar_tuning.md       # Hyperparameter tuning guide
└── model_architecture.md    # PCVRHyFormer architecture walkthrough
```

---

## 📦 Code Size: `training/` vs. `baseline/`

| File | Original Baseline | This Work (`training/`) | Notes |
|------|------------------:|------------------------:|-------|
| `model.py`   | 1,714 | **4,394** | 14+ new model modules |
| `dataset.py` |   763 | **1,935** | time feature engineering / sampling / weighting |
| `train.py`   |   368 | **1,398** | 80+ configurable training switches |
| `trainer.py` |   528 | **1,194** | EMA / two-stage / schedulers |
| `sample_weights.py` | — | **190** | new: time-distribution sample weighting |
| `ns_group_improved.json` | — | **24** | new: semantics-based feature grouping |

---

## 🚀 Improvements Overview

### 1. Model Architecture (New Modules)

| Module | Purpose |
|--------|---------|
| **HashedEmbedding** | Multi-hash embedding layer to mitigate collisions for ultra-high-cardinality features |
| **FrequentHashEmbedding** | Dedicated hash embeddings for frequent features, with multiple tiers (tier3 / tier4 small-but-frequent) |
| **CrossNet (DCN-v2)** | Low-rank cross network for explicit feature crossing, stackable on NS tokens |
| **SeqFieldSENet** | Field-level SE-Net gating, squeeze-and-excitation reweighting over sequence fields |
| **Seq Field DCN** | DCN crossing over sequence fields, with optional low-rank factorization |
| **UserSparseDensePairResidual** | Paired residual fusion of user sparse IDs and dense values (fid 62–66) |
| **DenseFiLMEmbeddingModulator** | FiLM-style affine modulation of embeddings by dense values |
| **DenseGroupProjector / QuantileTrendEncoder** | Grouped projection and quantile-trend encoding of dense features |
| **DIN-style pooling** | DIN target-attention pooling / FiLM pooling / SENet pooling over query-sequence |
| **Pre-Transformer DIN Fusion** | Target-attention sequence fusion before entering the Transformer |
| **User-Item Fusion Token** | User-item cross fusion token |
| **DiceActivation** | Dice adaptive activation from DIN |
| **Binary-presence / weighted user int embeddings** | Binary-presence and value-weighted user integer embeddings |

### 2. Time-Aware Modeling

| Component | Purpose |
|-----------|---------|
| **HSTURelativeTimeBias** | HSTU-style relative time bias injected into attention |
| **StrongTimeResidual** | Strong time-residual channel to model temporal drift |
| **Sequence time features** | `--use_seq_time_feats`: time deltas / gaps / span buckets |
| **sin/cos cyclical encoding** | `--use_seq_time_sincos_feats`: cyclical encoding of hour / weekday |
| **Item time features** | `--use_item_time_feats`: item-side time features, optionally sharing embeddings |
| **User hour / weekday features** | `--use_user_hour_int_feature` / `--use_user_weekday_int_feature` |
| **RoPE positional encoding** | `--use_rope` rotary positional encoding |

### 3. Training Tricks

| Trick | Flag |
|-------|------|
| **BF16 mixed precision** | `--use_amp_bf16` |
| **torch.compile acceleration** | `--torch_compile` |
| **EMA (exponential moving average)** | `--ema_decay 0.999`, validation uses smoothed weights |
| **Dense LR cosine warmup** | `--dense_lr_scheduler cosine_warmup` + peak/min multipliers |
| **Periodic sparse-embedding re-init** | `--reinit_sparse_epochs 1 2 3`, mitigates overfitting of high-cardinality features |
| **Two-stage training** | `--stage2_enable`: full-data training → switch to last N days, drop LR to 1/10 for fine-tuning, mitigating train/test temporal drift |
| **Weight decay** | `--weight_decay` AdamW regularization |

### 4. Loss Functions & Sample Weighting

| Method | Flag |
|--------|------|
| **Weighted BCE** | `--bce_pos_weight 7.3333` (class imbalance) |
| **Focal Loss** | `--loss_type focal` + `--focal_alpha/--focal_gamma` |
| **Pairwise Ranking Loss** | `--pairwise_lambda`: `loss = BCE + λ·pairwise_rank` |
| **Label Smoothing** | `--label_smoothing` |
| **Time-distribution sample weighting** | `sample_weights.py`: exponential half-life vs. test-set time + weekend/late-night/evening multipliers |
| **Loss reweighting** | `--reweight_loss`: extra loss multipliers for late-night / specific-day samples |

### 5. Data & Sampling

| Strategy | Flag |
|----------|------|
| **Chronological split** | `--chronological_split`: time-based train/val split closer to online evaluation |
| **Positive-enriched sampling** | `--positive_enriched_sampling --target_pos_ratio` |
| **Configurable sequence lengths** | `--seq_max_lens seq_a:64,seq_b:64,seq_c:128,seq_d:128` |
| **Sequence list dropout** | `--seq_list_dropout_rate` sequence regularization |
| **Separate missing embeddings** | `--separate_missing_embeddings` distinguish missing vs. zero values |

### 6. Embedding Engineering

| Strategy | Flag |
|----------|------|
| **Over-threshold hashed embeddings** | `--use_hashed_embeddings_over_threshold` + bucket/num_hashes config |
| **Multi-tier frequent hashing** | `--use_frequent_hash_seq_embeddings` / tier3 / tier4 |
| **Adaptive dims for small/medium cardinality** | `--use_small_cardinality_emb_dims` / `--use_medium_cardinality_emb_dims` |
| **Dense normalization** | `--use_dense_norm --dense_norm_clip` |

### 7. NS Feature Grouping

Added **`training/ns_group_improved.json`**: based on semantic guesses from `column_dictionary.md`, it regroups user/item integer features (5 user groups + 6 item groups) and deliberately drops constant-template features (fid 89/90/91), fitting feature semantics better than the original example grouping.

---

## ▶️ Quick Start

```bash
cd training
bash run.sh
```

`run.sh` ships several built-in configurations:

- **Default**: RankMixer NS tokenizer + EMA + cosine warmup + binary-presence features
- **Weighted BCE**: `--bce_pos_weight` + BF16 + adjusted sequence lengths + sparse re-init
- **Compiled**: `--use_amp_bf16 --torch_compile`
- **Two-stage**: full-data training, then low-LR fine-tuning on the last 2 days

A typical single command:

```bash
python3 -u train.py \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 --item_ns_tokens 2 --num_queries 2 \
    --chronological_split \
    --use_amp_bf16 \
    --ema_decay 0.999 \
    --dense_lr_scheduler cosine_warmup \
    --use_temporal_sample_weight \
    --loss_type bce --bce_pos_weight 7.3333
```

For inference / submission, see the scripts under `inference/`.

---

## 💡 Key Design Decisions

- **Time-distribution alignment**: train and test sets exhibit temporal drift, addressed via "chronological split + time-based sample weighting + two-stage recent-data fine-tuning".
- **High-cardinality features**: multi-hash embeddings replace direct lookup / zero-padding to reduce collisions and control parameter count; frequent features are handled in separate tiers.
- **Explicit feature crossing**: DCN-v2 / SE-Net / DIN introduce explicit crossing and reweighting over NS tokens and sequence fields.
- **Stable convergence**: EMA + cosine warmup + label smoothing + periodic sparse-embedding re-init improve convergence stability and generalization.

---

> Note: this repo is a personal set of experiments improving the official baseline. Some tricks gained little or even hurt the score; the final kept combination is the one validated to be effective offline/online.
