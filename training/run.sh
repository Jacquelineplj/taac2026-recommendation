#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ---- Active config: RankMixer NS tokenizer (no ns_groups.json required) ----
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --use_binary_presence_user_int_features \
    --binary_presence_user_int_fids 89,90,91 \
    --dense_lr_scheduler cosine_warmup \
    --dense_lr_warmup_epochs 0.5 \
    --dense_lr_schedule_epochs 8 \
    --dense_lr_peak_mult 2.0 \
    --dense_lr_min_mult 0.05 \
    --ema_decay 0.999 \
    --num_workers 8 \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json ----
# Uses feature grouping from ns_groups.json (7 user groups + 4 item groups).
# With d_model=64 and num_ns=12 (7 user_int + 1 user_dense + 4 item_int),
# only num_queries=1 satisfies d_model % T == 0 (T = num_queries*4 + num_ns).
# To switch, comment out the block above and uncomment the block below.
#
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type group \
    --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
    --num_queries 1 \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --chronological_split \
    --use_seq_time_feats \
    "$@"

# ---- Alternative config: GroupNSTokenizer driven by ns_groups.json with weighted bce----
POS_WEIGHT=7.3333

python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --bce_pos_weight "${POS_WEIGHT}" \
    --drop_user_int_fids 89,90,91 \
    --seq_max_lens seq_a:64,seq_b:64,seq_c:128,seq_d:128 \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --reinit_sparse_epochs 1 2 3 \
    --use_amp_bf16 \
    --chronological_split \
    "$@"

python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --chronological_split \
    --use_amp_bf16 \
    --torch_compile \
    "$@"

# ---- Two-stage training: full data + recent-data fine-tune ----
# Stage 1: standard training on all data (with per-epoch embedding reset).
# Stage 2: switch to the most-recent N days, drop LR to 1/10, keep EMA.
# Aims to mitigate temporal drift between train and test distributions.
python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --emb_skip_threshold 1000000 \
    --num_workers 8 \
    --chronological_split \
    --ema_decay 0.999 \
    --stage2_enable \
    --stage2_recent_days 2.0 \
    --stage2_epochs 2 \
    --stage2_lr_mult 0.1 \
    --stage2_patience 2 \
    "$@"