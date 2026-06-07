# Training Feature Usage (current `code/` backbone)

This document is based on the current implementation of `code/train.py`, `code/dataset.py`, `code/model.py`, and `data/schema.json`, and explains:

- which features the model actually uses now
- which columns currently do not enter the model
- how timestamp information is currently used

---

## 1. Overview: which features the model consumes

The current training input comes from four blocks defined by the schema:

- `user_int` (categorical, including scalar and multi-value)
- `item_int` (categorical, including scalar and multi-value)
- `user_dense` (dense vector)
- `seq` (4 behavior sequence domains, each composed of side-info + ts columns)

Corresponding code paths:

- Data loading: `_load_schema()`, `_convert_batch()` in `code/dataset.py`
- Assembling model input: `_make_model_input()` in `code/trainer.py`
- Forward consumption: `forward()` in `code/model.py`

---

## 2. Used features (by group)

## 2.1 User Int (all used per schema)

From `user_int` in `data/schema.json`, 44 fids total (including multi-value expansion dimensions):

`[1,3,4,15,48,49,50,51,52,53,54,55,56,57,58,59,60,62,63,64,65,66,80,82,86,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109]`

Usage:

- Enter the `user_int_feats` tensor
- Go through `user_ns_tokenizer` (`group` or `rankmixer`) for embedding + aggregation -> NS tokens

---

## 2.2 Item Int (all used per schema)

From `item_int` in `data/schema.json`, 14 fids total:

`[5,6,7,8,9,10,11,12,13,16,81,83,84,85]`

Usage:

- Enter the `item_int_feats` tensor
- Go through `item_ns_tokenizer` for embedding + aggregation -> NS tokens

---

## 2.3 User Dense (all used per schema)

From `user_dense` in `data/schema.json`, 10 fids total:

`[61,62,63,64,65,66,87,89,90,91]`

Usage:

- First concatenated into one large vector `user_dense_feats`
- Projected via `user_dense_proj` into 1 dense NS token

---

## 2.4 Sequence (all 4 domains used)

Each domain is split into:

- side-info categorical sequence features (used for sequence token embedding)
- ts_fid time column (not directly embedded as id, but used for time buckets)

Per schema:

- `seq_a`: `ts_fid=39`, features: `[38,39,40,41,42,43,44,45,46]`
- `seq_b`: `ts_fid=67`, features: `[67,68,69,70,71,72,73,74,75,76,77,78,79,88]`
- `seq_c`: `ts_fid=27`, features: `[27,28,29,30,31,32,33,34,35,36,37,47]`
- `seq_d`: `ts_fid=26`, features: `[17,18,19,20,21,22,23,24,25,26]`

Usage:

- side-info features participate in the embedding + concat + projection of `_embed_seq_domain()`
- the time column enters `*_time_bucket`, then is added to the sequence token via `time_embedding`

---

## 2.5 Label column

- The training label comes from `label_type == 2` (binary classification)
- i.e. `label_type` is used

---

## 3. Columns not entering the model currently

Under the current `code/` backbone implementation, the following columns are not used as model input features:

- `label_time`: not read into feature construction
- `item_id` (top-level sample column): does not directly enter model input (unlike `domain_c_seq_47`)
- `user_id`: read in the dataset and returned with the batch, but `trainer._make_model_input()` does not consume it
- `timestamp` (top-level sample time): not directly used as a model feature input; only used for time-delta bucket computation (see next section)

Note:

- `timestamp` is "indirectly used", not "directly fed into the model embedding / MLP".

---

## 4. How timestamp information is currently used (focus)

## 4.1 Usage pipeline

1. Read the sample-level `timestamp` (the current sample time)
2. Read each sequence domain's time column `ts_fid` (historical behavior time)
3. Compute the time delta `time_diff = max(timestamp - seq_ts, 0)`
4. Use `BUCKET_BOUNDARIES` to discretize the time delta into bucket ids (0 is padding, 1..64 are valid buckets)
5. Feed the bucket ids into `time_embedding` and add to the sequence token

In other words: time information does not enter the model directly as a continuous value, but participates in sequence modeling as a "relative time-delta bucket embedding".

---

## 4.2 Key implementation details

- Boundaries are fixed by `BUCKET_BOUNDARIES`, `NUM_TIME_BUCKETS = len(boundaries)+1` (currently 65)
- Exceeding the max boundary (about 1 year) is truncated to the last bucket (upper-bound folding)
- For positions where the sequence time is empty or padding, the time bucket id = 0 (the embedding is padding too)
- Whether it is enabled is controlled by `--use_time_buckets / --no_time_buckets`

---

## 4.3 The meaning and limitations of this time modeling

Pros:

- Uses relative time (recency) rather than absolute time, generalizes more stably
- Discrete buckets make it easy for the model to learn nonlinear time decay
- Low cost, simple implementation

Limitations:

- Loses absolute-time semantics (e.g. hour/weekday/holiday/season)
- Resolution after bucketing is limited by the boundary design
- Long time deltas beyond the upper bound are all merged, reducing fine-grained discrimination

---

## 5. Conclusion (can be noted directly)

- The current model's **core learnable features** are: `user_int + item_int + user_dense + 4-domain sequences (side-info) + relative time buckets`
- The key columns **not directly used as model input** are: `label_time / item_id / user_id`
- The role of the top-level `timestamp` is to "construct relative time-delta buckets", not to be fed to the model as a numeric feature directly
