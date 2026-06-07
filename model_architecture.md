# PCVRHyFormer Model Architecture

This document describes the main modules, forward pass, and tensor shapes of PCVRHyFormer in `baseline/model.py`.

## Notation

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `D` | `d_model`, the token dimension of the backbone |
| `E` | `emb_dim`, the embedding dimension of each categorical feature |
| `H` | `num_heads`, the number of attention heads |
| `Dh` | the dimension of a single attention head, `Dh = d_model / num_heads` |
| `S` | the number of sequence domains, `S = len(seq_domains)` |
| `L_i` | the padded/truncated sequence length of the `i`-th sequence domain |
| `F_i` | the number of side-info features of the `i`-th sequence domain, excluding the timestamp fid |
| `Nq` | `num_queries`, the number of query tokens generated per sequence domain |
| `Nns` | the total number of non-sequence tokens, i.e. `model.num_ns` |
| `T` | the total number of RankMixer input tokens, `T = Nq * S + Nns` |
| `M` | `hidden_mult`, the FFN hidden-layer expansion factor |
| `A` | `action_num`, the classifier output dimension |
| `K` | `seq_top_k`, the compressed length used by `LongerEncoder` |

Constraints that must hold:

- `d_model % num_heads == 0`, so `Dh` must be an integer.
- When `rank_mixer_mode == "full"`, `d_model % T == 0` is required.
- `hidden_mult` controls the FFN intermediate-layer width: `hidden_dim = d_model * hidden_mult`.

## Input

The model receives a `ModelInput`:

| Field | Shape | Description |
|---|---:|---|
| `user_int_feats` | `(B, user_int_dim)` | Concatenated user categorical features; multi-value features occupy multiple columns. |
| `item_int_feats` | `(B, item_int_dim)` | Concatenated item categorical features. |
| `user_dense_feats` | `(B, user_dense_dim)` | Concatenated user dense features. |
| `item_dense_feats` | `(B, item_dense_dim)` | Item dense features, usually `(B, 0)` in the current data. |
| `seq_data[domain_i]` | `(B, F_i, L_i)` | Side-info ids of the `i`-th sequence domain; the timestamp fid is not here. |
| `seq_lens[domain_i]` | `(B,)` | The valid sequence length before padding. |
| `seq_time_buckets[domain_i]` | `(B, L_i)` | Relative time bucket ids. |
| `seq_timestamps[domain_i]` | `(B, L_i)` | The raw Unix timestamp at each position; padding positions are `0`. |

## Non-Sequence Tokenization

User and item categorical features are first turned into non-sequence tokens, i.e. NS tokens. The code supports two tokenizers: `GroupNSTokenizer` and `RankMixerNSTokenizer`.

### Embedding of a single categorical feature

For a categorical feature with vocab size `vs`:

- The embedding table has shape `(vs + 1, emb_dim)`, where id `0` is padding.
- A single-value feature, after lookup, is `(B, emb_dim)`.
- For a multi-value feature with original length `R`, the lookup gives `(B, R, emb_dim)`, then mean pooling over the non-zero ids yields `(B, emb_dim)`.
- If `vs <= 0` or `vs > emb_skip_threshold`, no embedding table is created, and at forward time an all-zero `(B, emb_dim)` vector is used instead.

### `GroupNSTokenizer`

Assume a group has `G_g` features:

1. Each feature is first turned into `(B, emb_dim)`.
2. All feature embeddings in the group are concatenated:

```text
cat_emb_g: (B, G_g * emb_dim)
```

3. Through group projection:

```text
Linear(G_g * emb_dim, d_model) + LayerNorm(d_model)
```

4. Yielding one group token:

```text
(B, 1, d_model)
```

After concatenating all group tokens:

```text
user_ns: (B, num_user_groups, d_model)
item_ns: (B, num_item_groups, d_model)
```

### `RankMixerNSTokenizer`

The current `run.sh` uses `ns_tokenizer_type=rankmixer`.

Let:

```text
G_total = sum(len(group) for group in groups)
```

1. All feature embeddings are concatenated in group order:

```text
cat_emb: (B, G_total * emb_dim)
```

2. To split evenly into `num_ns_tokens` parts, pad first:

```text
chunk_dim = ceil(G_total * emb_dim / num_ns_tokens)
padded_total_dim = chunk_dim * num_ns_tokens
cat_emb_padded: (B, padded_total_dim)
```

3. Split along the last dimension into `num_ns_tokens` chunks:

```text
chunk_j: (B, chunk_dim)
```

4. Each chunk is projected independently to `d_model`:

```text
Linear(chunk_dim, d_model) + LayerNorm(d_model)
token_j: (B, 1, d_model)
```

5. Final output:

```text
(B, num_ns_tokens, d_model)
```

## Dense Feature Token

If dense features exist, they are projected into a separate token.

User dense:

```text
user_dense_feats: (B, user_dense_dim)
user_dense_proj: Linear(user_dense_dim, d_model) + LayerNorm(d_model)
user_dense_tok: (B, 1, d_model)
```

Item dense, analogously:

```text
item_dense_tok: (B, 1, d_model)
```

Finally all NS tokens are concatenated:

```text
ns_tokens = concat(user_ns, optional user_dense_tok, item_ns, optional item_dense_tok)
ns_tokens: (B, Nns, d_model)
```

where:

```text
Nns = num_user_ns + has_user_dense + num_item_ns + has_item_dense
```

## Sequence Tokenization

For the `i`-th sequence domain:

```text
seq_i: (B, F_i, L_i)
```

Each side-info feature is looked up into:

```text
(B, L_i, emb_dim)
```

If a sequence feature satisfies `vs <= 0` or `vs > emb_skip_threshold`, no embedding table is created and it contributes an all-zero tensor:

```text
(B, L_i, emb_dim)
```

If `vs > seq_id_threshold` and the model is in training mode, extra dropout is applied to that feature's embedding:

```text
dropout rate = 2 * dropout_rate
```

If `use_seq_time_feats=True`, two absolute-time features are also derived from `seq_timestamps`:

```text
hour_ids: (B, L_i) -> hour embedding: (B, L_i, emb_dim)
wday_ids: (B, L_i) -> weekday embedding: (B, L_i, emb_dim)
```

Then all sequence feature embeddings are concatenated:

```text
cat_emb_i: (B, L_i, F_i * emb_dim)
```

If `use_seq_time_feats` is enabled:

```text
cat_emb_i: (B, L_i, (F_i + 2) * emb_dim)
```

Then projected to `d_model`:

```text
seq_proj_i: Linear((F_i + optional 2) * emb_dim, d_model) + LayerNorm(d_model)
token_emb_i: (B, L_i, d_model)
```

If `num_time_buckets > 0`, a relative time bucket embedding is added after projection:

```text
time_embedding(seq_time_buckets_i): (B, L_i, d_model)
seq_tokens_i = token_emb_i + time_embedding(...)
```

Final sequence tokens:

```text
seq_tokens_i: (B, L_i, d_model)
seq_mask_i: (B, L_i)
```

Note: `time_embedding` is additive injection, not concat, so it does not change the last dimension.

## Query Generation

`MultiSeqQueryGenerator` generates `num_queries` query tokens for each sequence domain.

For the `i`-th sequence domain:

1. Flatten the NS tokens:

```text
ns_flat: (B, Nns * d_model)
```

2. Mean pool over the valid sequence tokens:

```text
seq_pooled_i: (B, d_model)
```

3. Concatenate global information:

```text
global_info_i: (B, (Nns + 1) * d_model)
```

4. Each query token is generated by an independent FFN:

```text
Linear((Nns + 1) * d_model, d_model * hidden_mult)
SiLU
Linear(d_model * hidden_mult, d_model)
LayerNorm(d_model)
```

5. Stacking yields:

```text
q_tokens_i: (B, num_queries, d_model)
```

The query tokens of all sequence domains form:

```text
q_tokens_list: List[(B, num_queries, d_model)], length S
```

## MultiSeqHyFormerBlock

The model stacks `num_hyformer_blocks` `MultiSeqHyFormerBlock`s.

The input to each block is:

```text
q_tokens_list: List[(B, Nq, D)], length S
ns_tokens: (B, Nns, D)
seq_tokens_list: List[(B, L_i, D)], length S
seq_padding_masks: List[(B, L_i)], length S
```

### 1. Sequence Evolution

Each sequence domain has an independent encoder.

#### `seq_encoder_type="swiglu"`

Input and output shapes are unchanged:

```text
(B, L_i, D) -> (B, L_i, D)
```

Internal FFN:

```text
Linear(D, 2 * D * hidden_mult)
chunk -> two (B, L_i, D * hidden_mult)
SwiGLU -> (B, L_i, D * hidden_mult)
Linear(D * hidden_mult, D)
```

#### `seq_encoder_type="transformer"`

Input and output shapes are unchanged:

```text
(B, L_i, D) -> (B, L_i, D)
```

Inside multi-head attention:

```text
After Q, K, V projection: (B, L_i, D)
After splitting heads: (B, num_heads, L_i, Dh)
Attention output: (B, num_heads, L_i, Dh)
After merging heads: (B, L_i, D)
```

FFN:

```text
Linear(D, D * hidden_mult)
GELU
Linear(D * hidden_mult, D)
```

#### `seq_encoder_type="longer"`

If `L_i > seq_top_k`, the most recent `K = seq_top_k` valid tokens are selected for compression:

```text
input: (B, L_i, D)
top_k query tokens: (B, K, D)
cross-attn K/V: (B, L_i, D)
output: (B, K, D)
new mask: (B, K)
```

If `L_i <= seq_top_k`, plain self-attention is used:

```text
input: (B, L_i, D)
output: (B, L_i, D)
```

After compression, subsequent blocks usually keep operating on length `K`.

### 2. Query Decoding

Each domain has an independent cross-attention:

```text
query: q_tokens_i -> (B, Nq, D)
key/value: encoded seq_i -> (B, L_i', D)
output decoded_q_i: (B, Nq, D)
```

where `L_i'` may be the original `L_i` or `seq_top_k`.

### 3. Token Fusion

Concatenate all decoded query tokens and the NS tokens:

```text
combined = concat(decoded_q_1, ..., decoded_q_S, ns_tokens)
combined: (B, Nq * S + Nns, D)
```

Define:

```text
T = Nq * S + Nns
```

Therefore:

```text
combined: (B, T, D)
```

### 4. RankMixerBlock

`rank_mixer_mode` controls the behavior of this layer.

#### `rank_mixer_mode="full"`

Requires:

```text
D % T == 0
d_sub = D / T
```

Token mixing is a parameter-free reshape/transpose:

```text
(B, T, D)
-> view to (B, T, T, d_sub)
-> swap the token axis and the subspace axis
-> view back to (B, T, D)
```

Then a shared per-token FFN:

```text
LayerNorm(D)
Linear(D, D * hidden_mult)
GELU
Dropout
Linear(D * hidden_mult, D)
residual + LayerNorm(D)
```

Output:

```text
boosted: (B, T, D)
```

#### `rank_mixer_mode="ffn_only"`

Skips token mixing, keeping only the shared FFN:

```text
(B, T, D) -> (B, T, D)
```

#### `rank_mixer_mode="none"`

A plain identity mapping:

```text
(B, T, D) -> (B, T, D)
```

### 5. Split Back

Split the boosted tokens back into each sequence domain's query tokens and the NS tokens:

```text
next_q_tokens_i: (B, Nq, D)
next_ns_tokens: (B, Nns, D)
next_seq_tokens_i: (B, L_i', D)
```

These outputs serve as the input to the next `MultiSeqHyFormerBlock`.

## Output Layer

After all HyFormer blocks finish:

1. Concatenate all final query tokens:

```text
all_q: (B, Nq * S, D)
```

2. Flatten:

```text
flat_q: (B, Nq * S * D)
```

3. Output projection:

```text
Linear(Nq * S * D, D) + LayerNorm(D)
output: (B, D)
```

4. Classifier:

```text
Linear(D, D)
LayerNorm(D)
SiLU
Dropout(dropout_rate)
Linear(D, action_num)
```

Final logits:

```text
logits: (B, action_num)
```

Under the default binary-classification config:

```text
action_num = 1
logits: (B, 1)
```

## Current `run.sh` Configuration Example

The current `baseline/run.sh` uses:

```text
ns_tokenizer_type = rankmixer
user_ns_tokens = 5
item_ns_tokens = 2
num_queries = 2
seq_max_lens = seq_a:64, seq_b:64, seq_c:128, seq_d:128
emb_skip_threshold = 1000000
```

Default model hyperparameters:

```text
d_model = 64
emb_dim = 64
num_hyformer_blocks = 2
num_heads = 4
hidden_mult = 4
seq_encoder_type = transformer
action_num = 1
use_time_buckets = True
use_seq_time_feats = True
```

So the main dimensions are:

```text
S = 4
Nq = 2
Nns = 5 user NS + 1 user dense + 2 item NS = 8
T = Nq * S + Nns = 2 * 4 + 8 = 16
D = 64
Dh = 64 / 4 = 16
D * hidden_mult = 64 * 4 = 256
```

The default `rank_mixer_mode="full"`, therefore:

```text
d_sub = D / T = 64 / 16 = 4
```

The pre-projection dimension of each sequence domain:

| Domain | side-info feature count `F_i` | `L_i` in `run.sh` | projection input dim when `use_seq_time_feats=True` |
|---|---:|---:|---:|
| `seq_a` | 8 | 64 | `(8 + 2) * emb_dim = 10 * 64 = 640` |
| `seq_b` | 13 | 64 | `(13 + 2) * emb_dim = 15 * 64 = 960` |
| `seq_c` | 11 | 128 | `(11 + 2) * emb_dim = 13 * 64 = 832` |
| `seq_d` | 9 | 128 | `(9 + 2) * emb_dim = 11 * 64 = 704` |

After sequence projection, all domains become `d_model=64`:

```text
seq_a tokens: (B, 64, 64)
seq_b tokens: (B, 64, 64)
seq_c tokens: (B, 128, 64)
seq_d tokens: (B, 128, 64)
```

Query generation output:

```text
q_tokens per domain: (B, 2, 64)
total query tokens: (B, 8, 64)
ns_tokens: (B, 8, 64)
RankMixer input: (B, 16, 64)
```

Final output head:

```text
all_q: (B, 8, 64)
flat_q: (B, 512)
output: (B, 64)
logits: (B, 1)
```
