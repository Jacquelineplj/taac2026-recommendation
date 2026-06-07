# Ablation Study

This document records the experiments run while improving the official baseline. It is a
faithful, cleaned-up version of the raw experiment log.

## Setup & Legend

- **Inference time**: ~65 minutes per full inference run.
- **Training speed**: ~26 minutes / epoch after enabling AMP.
- **Metrics**: where two numbers are logged for a run they are recorded as
  **`Test AUC` / `Valid AUC`**. The chronological *resplit* (see Phase 3) makes the
  validation set much harder/realistic, which is why `Valid AUC` drops from ~0.86 to ~0.82
  after resplit while `Test AUC` stays roughly stable. Single-number rows after the resplit
  are the **`Valid AUC`** used for model selection.
- **Symbols**: ✅ clear gain · ⚠️ distribution mismatch / unstable · ❌ did not work · — not recorded.

---

## Phase 1 — Initial experiments (random split)

| Config | Test AUC | Valid AUC | Note |
|--------|---------:|----------:|------|
| **baseline** | 0.8123 | 0.8621 | reference |
| focal loss + default params | 0.8107 | 0.8617 | no gain |
| default group token | 0.808 | 0.8619 | no gain |
| custom group token | 0.807 | 0.8606 | no gain |
| BCE weighted loss | 0.8122 | 0.8621 | neutral |
| baseline − `user_int_feats_89~91` | 0.809 | 0.8614 | slight drop |
| **baseline + timestamp** | **0.8179** | **0.8637** | ✅ biggest single gain |
| + embedding table: skip re-init for cardinality < 10000 | — | 0.8607 | |
| + embedding table: skip re-init for cardinality < 1000 | — | 0.8615 | |
| + embedding table: skip re-init for cardinality < 10 | — | — | ❌ |
| re-init sparse only at first epoch | — | — | ❌ collapses hard at epoch 2 |
| baseline + timestamp + skip1200000 + sparse_lr 0.08 | 0.8200 | 0.8641 | ✅ |
| &nbsp;&nbsp;+ dense_norm | 0.814 | 0.8644 | valid ↑ |
| &nbsp;&nbsp;+ item_time_embedding | — | 0.8644 | ⚠️ time distribution differs, not working |
| &nbsp;&nbsp;+ big-table hashing | 0.8115 | 0.8653 | ⚠️ distribution mismatch |
| &nbsp;&nbsp;+ timestamp → sin/cos (`use_seq_time_sincos_feats`) | — | — | tried |
| baseline + timestamp + per_token_ffn | 0.82287 | 0.8639 | epoch 6 (peaked ~0.8644) |

**Exploration backlog (no fixed numbers):**

- baseline + timestamp + item_time_embedding + per_token_ffn
- Re-design custom group tokens (rankmixer cut: 0.8116 / 0.8621; plus self-defined tokens)
- Loss tuning / hyperparameter search
- Exploit feature-to-feature correspondences
- Change head dimension → 0.804 (drop)
- Verify timestamp correctness
- Fix the `LongerEncoder` bug

---

## Phase 2 — AMP enabled (~26 min/epoch)

| Config | Test AUC | Valid AUC | Note |
|--------|---------:|----------:|------|
| baseline | 0.8081 | 0.8606 | AMP baseline |
| scale | — | — | tried |

---

## Phase 3 — AMP + chronological resplit

> The resplit aligns validation with the online/test time distribution, so `Valid AUC`
> drops to ~0.82 and becomes a more trustworthy selection metric.

| Config | Test AUC | Valid AUC | Note |
|--------|---------:|----------:|------|
| baseline | 0.801 | 0.822 | new reference |
| sparse_lr = 0.03 | 0.802 | 0.822 | |
| sparse_lr = 0.08 | — | 0.823 | ✅ small gain |
| reweighted 60 | — | 0.822 | neutral |
| **emb_skip_threshold = 1200000** | — | **0.824** | ✅ |
| positive-enriched sampling | — | — | ❌ completely not working |
| bce_weight = 2 | — | — | ❌ |

---

## Phase 4 — AMP + resplit + compile + rebatch

| Config | Valid AUC | Note |
|--------|----------:|------|
| baseline | 0.820 | compile + rebatch baseline |

---

## Phase 5 — AMP + resplit + rebatch (main exploration)

| Config | Valid AUC | Note |
|--------|----------:|------|
| baseline | 0.822 | reference |
| **dense transform** | **0.825** | ✅ |
| softmax reweight | 0.821 | |
| normalized softmax reweight | 0.822 | |
| token map | 0.822 | |
| improved group | 0.822 | |
| mine item-side information | 0.822 | |
| **unshared per-token FFN** | **0.825** | ✅ |
| SENet | 0.8217 | |
| DCN | 0.822 | |
| **bigger dense token** | **0.825** | ✅ |
| scale up | — | tried |
| Longer encoder | 0.822 | |
| learning-rate annealing | 0.823 | ✅ small gain |
| hashed embedding on big table + dropout | 0.822 | |
| frequent → normal emb, rare → hashed emb | — | idea / direction |
| `use_mean_pool_output_tokens` | 0.820 | drop |
| modified mean-pooling module | — | ⚠️ not working yet |
| `--use_query_seq_senet_pooling --use_query_context_film_pooling` | — | tried |
| reweighted loss | — | ⚠️ helps val, not test |
| DIN token | 0.823 | ✅ small gain |
| DIN query | 0.822 | |
| log transform | 0.823 | ✅ small gain |
| sequence dropout | — | test AUC ~unchanged |
| **`user_int_feats_89/90/91` embedding handling** | **0.8246** | ✅ best in this phase |

---

## Takeaways

- **Adding the timestamp feature** was the single most reliable gain (Phase 1).
- **Chronological resplit** was essential: it made the offline validation metric trustworthy
  and exposed that several "gains" under the random split (e.g. item-time embeddings, big-table
  hashing) were actually distribution-mismatch artifacts.
- Consistent small gains came from: **dense transform**, **unshared per-token FFN**, **bigger
  dense token**, **LR annealing**, **DIN token / log transform**, **higher `emb_skip_threshold`**,
  and **dedicated handling of `user_int_feats_89/90/91`**.
- Things that did **not** work: positive-enriched sampling, `bce_weight=2`, re-init only at the
  first epoch, skipping re-init for very small cardinality (<10), shrinking head dimension, and
  several reweighting schemes that only moved the validation metric.
