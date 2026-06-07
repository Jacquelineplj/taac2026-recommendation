# PCVRHyFormer Tuning Guide (AUC-oriented)

## 1. Goal & Prerequisites

This document focuses on how, under the current implementation, to improve validation AUC by tuning hyperparameters.
Before starting, confirm:

- The validation split is stable (currently a tail split by row group)
- The training config is not a local debug config (e.g. tiny batch, 2 epochs)
- Comparison experiments only change a few parameters, to avoid conclusions interfering with each other

---

## 2. Key structures in the current implementation (affect tuning strategy)

- The main model parameter entry point is in `code/model.py`: `d_model`, `emb_dim`, `num_hyformer_blocks`, `num_heads`, `seq_encoder_type`, `hidden_mult`, `dropout_rate`, `num_queries`, etc.
- `num_hyformer_blocks` determines how many `MultiSeqHyFormerBlock`s are stacked; each layer contains:
  - A Sequence Encoder per sequence domain
  - Cross-Attention
  - RankMixer Query Boosting
- The optimizer in `code/trainer.py` is dual-path:
  - sparse parameters: `Adagrad(sparse_lr)`
  - dense parameters: `AdamW(lr)`
- When `rank_mixer_mode=full`, there is a hard constraint:
  - `T = num_queries * num_sequences + num_ns`
  - `d_model % T == 0` must hold

---

## 3. Parameter priority (by potential AUC gain / cost-effectiveness)

### [A] First priority (most recommended to sweep first)
1. `d_model`
2. `emb_dim`
3. `hidden_mult`

Reason: together they determine representation power and FFN capacity; they are "overall ceiling" parameters.

Suggested ranges (example):
- `d_model`: 64 -> 96 -> 128 (try 160/192 if resources allow)
- `emb_dim`: in sync with `d_model` (or set to `d_model/2`)
- `hidden_mult`: 4 -> 6 -> 8

---

### [B] Second priority (structural depth and sequence modeling)
1. `num_hyformer_blocks`
2. `seq_encoder_type` (`transformer` / `longer`)
3. `seq_top_k` (when `longer`)

Suggested ranges:
- `num_hyformer_blocks`: 2 -> 3 -> 4
- `seq_encoder_type`:
  - baseline: `transformer`
  - comparison: `longer` + `top_k` in {50, 100, 200}

---

### [C] Third priority (token granularity and information routing)
1. `num_queries`
2. `user_ns_tokens` / `item_ns_tokens`
3. `rank_mixer_mode`

Suggested ranges:
- `num_queries`: 1 -> 2 -> 4
- `user_ns_tokens` / `item_ns_tokens`: local search around current values (±1~2)

Note:
- Under `rankmixer`, the token count is determined by `user_ns_tokens/item_ns_tokens`
- Groups affect the concatenation order and the chunk mixing scheme

---

### [D] Stability co-tuning (must accompany capacity changes)
1. `lr` (dense AdamW)
2. `sparse_lr` (sparse Adagrad)
3. `dropout_rate`
4. `loss_type` (`bce` vs `focal`)

Suggested ranges:
- `lr`: `5e-5`, `1e-4`, `2e-4`
- `sparse_lr`: `0.02`, `0.05`, `0.1`
- `dropout_rate`: `0.01`, `0.03`, `0.05`, `0.1`
- `loss_type`: compare `bce` with `focal(alpha,gamma)`

---

## 4. On "Transformer layers / HyFormer layers / Dense dimension"

- **HyFormer layers**: correspond to `num_hyformer_blocks`
- **Transformer layers**: this implementation has no separate parameter to "stack N TransformerEncoders inside each block"; depth is still mainly provided by `num_hyformer_blocks`
- **Dense dimension**:
  - main width: `d_model`
  - FFN internal dimension: `d_model * hidden_mult`
  - the classifier head also depends on `d_model`

---

## 5. Recommended experiment order (save compute, prioritize lowering per-round time)

### Step 0: Fix a reliable baseline
- Do not use the extreme small local-debug config (e.g. `num_epochs=2`, too-small batch, too-short sequences)
- Record baseline AUC, logloss, training duration

### Step 1: Do a low-cost stability search first (priority)
- First sweep `lr / sparse_lr / dropout_rate / loss_type` (and `pos_weight` of `bce_weighted`)
- Goal: first obtain a "stable convergence + reproducible" config on a small-capacity model
- Reason: these parameters have little effect on per-round time, so more runs fit per unit time

### Step 2: Small-range capacity scan (avoid a heavy grid from the start)
- Sweep `d_model`: `64 -> 96 -> 128` (try larger if resources are ample)
- Keep `emb_dim` in sync with `d_model` first, fix `hidden_mult` at `4` first
- Goal: quickly locate the capacity "sweet spot", avoiding a full `d_model x emb_dim x hidden_mult` grid at once

### Step 3: Depth and sequence-encoding strategy
- Sweep `num_hyformer_blocks` around the best point from Step 2
- Then compare `transformer` vs `longer(top_k)`

### Step 4: Token granularity fine-tuning
- Sweep `num_queries` and `user_ns_tokens/item_ns_tokens`

### Step 5: Stability finalization
- Do one small-range co-tune on the current best structure: `dropout + lr/sparse_lr + loss_type`
- Check for instability such as NaN, oscillation, or premature early stopping

### Extra note: why not sweep `d_model` comprehensively first
- Increasing `d_model` simultaneously scales up attention and FFN compute, usually significantly increasing per-round training time and memory
- Starting with a large-capacity grid easily burns a lot of budget on "slow experiments"
- A more cost-effective approach: first determine the optimization and regularization ranges on a small model, then scale up capacity over a small range

---

## 6. Relationship between NS groups and the current training config (key)

If the run parameters are:
- `--ns_tokenizer_type rankmixer`
- `--ns_groups_json ""`

then `code/ns_groups.json` is not read, and it degrades to the default grouping (each feature its own group).

Meaning:
- Under the `group` tokenizer: close to "each feature -> 1 token"
- Under the `rankmixer` tokenizer: the final token count is still determined by `user_ns_tokens/item_ns_tokens`; groups mainly affect concatenation order and information mixing

---

## 7. NS grouping suggestions based on current semantic guesses (can be A/B tested)

Your judgments in `column_dictionary.md` are valuable for the following:

- `user_int_feats_89/90/91` may be "constant templates" -> recommend a "remove / separate group" comparison experiment
- `62~66` are aligned with dense and have hierarchical semantics -> recommend placing them semantically adjacent
- `92~109` are highly sparse and low cardinality -> not recommended to put all in one big group; can split into medium-sparse / extremely-sparse groups by coverage

On the item side, it is recommended to separate the highly-missing creative details (`83/84/85`) from the backbone information to reduce contamination.

---

## 8. Evaluation and logging suggestions

Record unified fields for each experiment:

- Structure parameters: `d_model, emb_dim, hidden_mult, num_hyformer_blocks, num_queries`
- Token parameters: `ns_tokenizer_type, user_ns_tokens, item_ns_tokens, groups version`
- Optimization parameters: `lr, sparse_lr, dropout_rate, loss_type`
- Results: best valid AUC, corresponding step/epoch, logloss, training duration, stability (NaN/oscillation)

It is recommended to change only 1~2 main variables each time for easier attribution.

---

## 9. One-sentence execution strategy

First obtain stable convergence on a small model using optimization and regularization parameters, then scale up capacity over a small range (mainly `d_model`), then tune depth and sequence strategy, and finally do one stability finalization to land the gains reliably.

---

## 10. Full table of hyperparameters used by the current model (by code entry point)

Note: the following parameters come from `code/train.py` and take effect in `code/model.py`, `code/dataset.py`, and `code/trainer.py`. Default values follow the current code.

### 10.1 Data and split (`get_pcvr_data`)

- `batch_size` (default `256`): batch size for training and validation.
- `valid_ratio` (default `0.1`): the fraction of row-group tails allocated to the validation set.
- `train_ratio` (default `1.0`): the fraction of training row groups used (the first N%).
- `num_workers` (default `16`): number of training DataLoader workers.
- `buffer_batches` (default `20`): the row-level shuffle buffer window for the training set (in number of batches).
- `seed` (default `42`): random seed.
- `seq_max_lens` (default `"seq_a:256,seq_b:256,seq_c:512,seq_d:512"`): max truncation length per sequence domain.

### 10.2 Backbone structure (`PCVRHyFormer`)

- `d_model` (default `64`): backbone hidden dimension (the most core capacity parameter).
- `emb_dim` (default `64`): categorical feature embedding dimension.
- `num_hyformer_blocks` (default `2`): number of stacked MultiSeqHyFormerBlocks (the main depth parameter).
- `num_heads` (default `4`): number of attention heads (must satisfy `d_model % num_heads == 0`).
- `hidden_mult` (default `4`): FFN expansion factor (internal dim is `d_model * hidden_mult`).
- `dropout_rate` (default `0.01`): dropout for the backbone and classifier head.
- `num_queries` (default `1`): number of query tokens per sequence domain.
- `seq_encoder_type` (default `transformer`): sequence encoder type: `swiglu` / `transformer` / `longer`.
- `seq_top_k` (default `50`): keep the most recent top-k behaviors in `longer` mode.
- `seq_causal` (default `False`): whether `longer`-mode attention uses a causal mask.
- `rank_mixer_mode` (default `full`): `full` / `ffn_only` / `none`.
- `use_rope` (default `False`): whether to enable RoPE.
- `rope_base` (default `10000.0`): RoPE frequency base.
- `action_num` (default `1`): output dimension (1 for binary-classification logit).
- `use_time_buckets` (default on): whether to inject time-bucket embeddings.

### 10.3 NS tokenizer and grouping

- `ns_tokenizer_type` (default `rankmixer`): `group` or `rankmixer`.
- `ns_groups_json` (default `code/ns_groups.json`): NS grouping config file; if empty or missing, falls back to "each feature its own group".
- `user_ns_tokens` (default `0`): user token count under `rankmixer` (0 = auto-use number of user groups).
- `item_ns_tokens` (default `0`): item token count under `rankmixer` (0 = auto-use number of item groups).

### 10.4 Embedding-related controls

- `emb_skip_threshold` (default `0`): ultra-high-cardinality categorical features above the threshold get no embedding (zero vector).
- `seq_id_threshold` (default `10000`): sequence-side large-vocab features are treated as id features and get extra dropout.

### 10.5 Training optimization and loss (`PCVRHyFormerRankingTrainer`)

- `lr` (default `1e-4`): AdamW learning rate for dense parameters.
- `sparse_lr` (default `0.05`): Adagrad learning rate for sparse embedding parameters.
- `sparse_weight_decay` (default `0.0`): weight decay for sparse parameters.
- `loss_type` (default `bce`): `bce` or `focal`.
- `focal_alpha` (default `0.1`): focal loss alpha.
- `focal_gamma` (default `2.0`): focal loss gamma.
- `num_epochs` (default `999`): max number of training epochs (usually terminated early by early stopping).
- `patience` (default `5`): early-stopping patience.
- `eval_every_n_steps` (default `0`): evaluate every N steps (0 means evaluate only at the end of each epoch).
- `reinit_sparse_after_epoch` (default `1`): from epoch N onward, rebuild high-cardinality embeddings at the end of each round (cold restart).
- `reinit_cardinality_threshold` (default `0`): rebuild threshold (0 means rebuild no embedding).

### 10.6 Constraints and couplings (read before tuning)

- When `rank_mixer_mode=full`, `d_model % T == 0` must hold, where `T = num_queries * num_sequences + num_ns`.
- Increasing `num_queries` / `user_ns_tokens` / `item_ns_tokens` changes `T`, which may break the equation above.
- Increasing `d_model` usually requires co-tuning `lr`, `dropout_rate`, `hidden_mult` to avoid instability or overfitting.
- `seq_top_k` only takes effect when `seq_encoder_type=longer`; other encoders ignore this parameter.
