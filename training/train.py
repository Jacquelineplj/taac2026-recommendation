"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import (
    FeatureSchema,
    get_pcvr_data,
    NUM_TIME_BUCKETS,
    PCVRParquetDataset,
    ROW_LEVEL_CHRONOLOGICAL_SPLIT_TIMESTAMP,
    TIER2_HIGH_SEQ_ID_CONFIG,
    TIER3_FREQUENT_HASH_CONFIG,
    TIER4_SMALL_FREQUENT_HASH_CONFIG,
    build_frequent_seq_id_maps,
    build_hashed_low_freq_id_maps,
)
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer
from sample_weights import test_start_h, TZ_OFFSET_SEC


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def parse_int_list(value: str) -> List[int]:
    """Parse a comma-separated integer list."""
    return [int(token.strip()) for token in value.split(',') if token.strip()]


def build_user_int_dense_weight_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    weighted_fids: List[int],
) -> Dict[int, Tuple[int, int]]:
    """Map user-int feature indices to aligned user-dense slices."""
    return build_user_int_dense_aligned_specs(
        user_int_schema,
        user_dense_schema,
        weighted_fids,
        label="Weighted",
    )


def build_user_int_dense_aligned_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    aligned_fids: List[int],
    label: str,
) -> Dict[int, Tuple[int, int]]:
    """Map user-int feature indices to aligned user-dense slices."""
    user_fid_to_idx = {
        fid: idx for idx, (fid, _, _) in enumerate(user_int_schema.entries)
    }
    user_int_fid_to_shape = {
        fid: (offset, length) for fid, offset, length in user_int_schema.entries
    }
    user_dense_fid_to_shape = {
        fid: (offset, length) for fid, offset, length in user_dense_schema.entries
    }

    aligned_specs: Dict[int, Tuple[int, int]] = {}
    for fid in aligned_fids:
        if fid not in user_fid_to_idx:
            logging.warning(f"{label} user-int fid {fid} not found; skipping")
            continue
        if fid not in user_dense_fid_to_shape:
            logging.warning(f"Aligned user-dense fid {fid} not found; skipping")
            continue

        _, int_length = user_int_fid_to_shape[fid]
        dense_offset, dense_length = user_dense_fid_to_shape[fid]
        if int_length != dense_length:
            logging.warning(
                f"Aligned fid {fid} length mismatch: "
                f"user_int length={int_length}, user_dense length={dense_length}; skipping")
            continue

        aligned_specs[user_fid_to_idx[fid]] = (dense_offset, dense_length)

    return aligned_specs


def build_user_sparse_dense_pair_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    user_int_vocab_sizes: List[int],
    fids: List[int],
) -> List[Tuple[int, int, int, int, int]]:
    """Build paired sparse-id/float-value specs from FeatureSchema offsets.

    Returns:
        List of (fid, vocab_size, int_offset, dense_offset, length).
    """
    specs: List[Tuple[int, int, int, int, int]] = []
    for fid in fids:
        int_offset, int_length = user_int_schema.get_offset_length(fid)
        dense_offset, dense_length = user_dense_schema.get_offset_length(fid)
        if int_length != dense_length:
            raise ValueError(
                f"Paired user fid {fid} has mismatched lengths: "
                f"user_int={int_length}, user_dense={dense_length}"
            )
        vs = max(user_int_vocab_sizes[int_offset:int_offset + int_length])
        specs.append((fid, vs, int_offset, dense_offset, int_length))
    return specs


def build_stage2_train_loader(
    args: argparse.Namespace,
    pcvr_dataset: "PCVRParquetDataset",
    seq_max_lens: Dict[str, int],
    drop_user_int_fids: List[int],
    drop_item_int_fids: Optional[List[int]] = None,
) -> "torch.utils.data.DataLoader":
    """Construct a Stage 2 fine-tune DataLoader covering the most-recent
    ``--stage2_recent_days`` days of *training* rows.

    Window upper bound = end-of-hour for ``(--stage2_anchor_day,
    --stage2_anchor_hour)`` inclusive (default = test anchor). Concretely,
    the half-open interval ``[upper - recent_days, upper)`` where ``upper``
    is the first second of the *next* hour after the anchor, so the entire
    anchor hour is included. When ``--chronological_split`` is on, the
    upper bound is additionally clamped to
    ``ROW_LEVEL_CHRONOLOGICAL_SPLIT_TIMESTAMP`` so Stage 2 never reads the
    held-out validation rows.

    All other dataset knobs (schema, seq_max_lens, drop_user_int_fids,
    positive_enriched_sampling, temporal_sample_weight, etc.) are inherited
    from Stage 1 args so the data layout the model sees is identical.
    """
    anchor_day = (
        args.stage2_anchor_day
        if args.stage2_anchor_day is not None
        else args.temporal_sw_test_anchor_day
    )
    anchor_hour = (
        args.stage2_anchor_hour
        if args.stage2_anchor_hour is not None
        else args.temporal_sw_test_anchor_hour
    )
    # Anchor is the LAST second of (anchor_day, anchor_hour) — i.e. the hour
    # is fully included. timestamp_filter='ge_lt' is half-open [lower, upper),
    # so upper_ts = end-of-hour + 1 = start of the next hour. anchor_day/hour
    # are Beijing-time buckets, so subtract TZ_OFFSET_SEC to get UTC epoch ts.
    anchor_ts_inclusive_end = (
        int(anchor_day) * 86400 + (int(anchor_hour) + 1) * 3600 - 1
        - TZ_OFFSET_SEC
    )
    window_seconds = int(args.stage2_recent_days * 86400)
    upper_ts = anchor_ts_inclusive_end + 1
    lower_ts = upper_ts - window_seconds

    if args.chronological_split:
        # Never let Stage 2 leak validation rows; clamp to the train/valid
        # split boundary used by chronological_split.
        upper_ts = min(upper_ts, ROW_LEVEL_CHRONOLOGICAL_SPLIT_TIMESTAMP)
        if lower_ts >= upper_ts:
            raise ValueError(
                f"Stage 2 window collapses: lower={lower_ts}, upper={upper_ts}. "
                "Reduce --stage2_recent_days or adjust --stage2_anchor_day/hour.")

    logging.info(
        f"Stage 2 window: ts in [{lower_ts}, {upper_ts}) "
        f"(anchor_day={anchor_day}, anchor_hour={anchor_hour} inclusive, "
        f"i.e. through {anchor_ts_inclusive_end}; "
        f"recent_days={args.stage2_recent_days})"
    )

    stage2_dataset = PCVRParquetDataset(
        parquet_path=args.data_dir,
        schema_path=args.schema_path or os.path.join(args.data_dir, 'schema.json'),
        batch_size=args.batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=True,
        buffer_batches=args.buffer_batches,
        row_groups=pcvr_dataset._rg_list,
        clip_vocab=True,
        drop_user_int_fids=drop_user_int_fids,
        drop_item_int_fids=drop_item_int_fids,
        positive_enriched_sampling=args.positive_enriched_sampling,
        target_pos_ratio=args.target_pos_ratio,
        timestamp_split=lower_ts,
        timestamp_filter='ge_lt',
        timestamp_upper=upper_ts,
        use_user_hour_int_feature=args.use_user_hour_int_feature,
        user_hour_fid=args.user_hour_fid,
        use_user_weekday_int_feature=args.use_user_weekday_int_feature,
        user_weekday_fid=args.user_weekday_fid,
        # Stage 2 intentionally drops temporal sample weighting: the data is
        # already restricted to the recent window, so per-sample reweight
        # would re-introduce the dilution problem we are trying to avoid.
        use_temporal_sample_weight=False,
        reweight_loss=False,
    )
    use_cuda = torch.cuda.is_available()
    loader_kw: Dict[str, object] = {}
    if args.num_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 2
    return torch.utils.data.DataLoader(
        stage2_dataset, batch_size=None,
        num_workers=args.num_workers, pin_memory=use_cuda, **loader_kw,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay (L2 regularization) for dense AdamW')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')
    parser.add_argument('--use_amp_bf16', action='store_true', default=False,
                        help='Enable CUDA AMP autocast with bfloat16 for faster training')
    parser.add_argument('--torch_compile', action='store_true', default=False,
                        help='Enable torch.compile with the fastest preset used by this baseline')
    parser.add_argument('--torch_compile_mode', type=str, default='reduce-overhead',
                        choices=['default', 'reduce-overhead', 'max-autotune'],
                        help='torch.compile mode. reduce-overhead is the default '
                             'because this baseline usually runs only a few epochs.')
    parser.add_argument('--profile_train_timing', action='store_true', default=False,
                        help='Enable detailed per-step CUDA timing. Disabled by default '
                             'because synchronize() slows normal training.')
    parser.add_argument('--clear_cuda_cache_after_eval', action='store_true', default=False,
                        help='Call torch.cuda.empty_cache() after evaluation. Disabled '
                             'by default to keep the CUDA allocator cache warm.')
    parser.add_argument('--train_scalar_log_interval', type=int, default=100,
                        help='Write TensorBoard train loss every N steps '
                             '(0 disables per-step train scalar logging).')
    parser.add_argument('--dense_lr_scheduler', type=str, default='none',
                        choices=['none', 'cosine_warmup'],
                        help='Learning-rate scheduler for dense AdamW parameters')
    parser.add_argument('--dense_lr_warmup_epochs', type=float, default=0.5,
                        help='Warmup length in epochs for --dense_lr_scheduler=cosine_warmup')
    parser.add_argument('--dense_lr_schedule_epochs', type=float, default=8.0,
                        help='Total schedule length in epochs for --dense_lr_scheduler=cosine_warmup')
    parser.add_argument('--dense_lr_peak_mult', type=float, default=2.0,
                        help='Peak dense LR multiplier relative to --lr')
    parser.add_argument('--dense_lr_min_mult', type=float, default=0.05,
                        help='Final dense LR multiplier relative to --lr')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--chronological_split', action='store_true', default=False,
                        help='Sort Row Groups by timestamp before splitting train/validation')
    parser.add_argument('--split_timestamp_col', type=str, default='timestamp',
                        help='Timestamp column used by --chronological_split')
    parser.add_argument('--positive_enriched_sampling', action='store_true', default=False,
                        help='Enable positive-enriched sampling for train batches')
    parser.add_argument('--target_pos_ratio', type=float, default=0.2,
                        help='Target positive label fraction per train batch '
                             'when --positive_enriched_sampling is enabled')
    parser.add_argument('--log_dataset_timestamp_stats', action='store_true', default=False,
                        help='Log dataset timestamp ranges/day counts. Disabled by default '
                             'because it scans timestamps and adds per-batch stats work.')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')
    parser.add_argument('--seq_list_dropout_rate', type=float, default=0.0,
                        help='Train-time per-position probability of dropping '
                             'valid sequence-list elements before sequence encoding')
    parser.add_argument('--separate_missing_embeddings',
                        action='store_true', default=False,
                        help='Keep padding at id 0 but map missing values in '
                             'multi-value user/item sparse features, sequence '
                             'side-info, and sequence timestamp bucket/hour/'
                             'weekday features to dedicated trainable ids')
    parser.add_argument('--drop_item_int_fids', type=str, default='',
                        help='Comma-separated item_int feature ids to drop')
    parser.add_argument('--drop_user_int_fids', type=str, default='',
                        help='Comma-separated user_int feature ids to ignore at runtime, '
                             'e.g. 89,90,91. Does not modify schema.json.')
    parser.add_argument('--use_user_hour_int_feature',
                        action='store_true', default=False,
                        help='Append a runtime user_int feature derived from '
                             'row-level timestamp hour-of-day')
    parser.add_argument('--user_hour_fid', type=int, default=110,
                        help='Feature id assigned to --use_user_hour_int_feature')
    parser.add_argument('--user_hour_emb_dim', type=int, default=16,
                        help='Embedding dimension for --use_user_hour_int_feature')
    parser.add_argument('--use_user_weekday_int_feature',
                        action='store_true', default=False,
                        help='Append a runtime user_int feature derived from '
                             'row-level timestamp ISO weekday (Beijing time). '
                             'When combined with --use_user_hour_int_feature, '
                             'the two are merged into one user NS group so they '
                             'project to a single user NS token.')
    parser.add_argument('--user_weekday_fid', type=int, default=111,
                        help='Feature id assigned to --use_user_weekday_int_feature')
    parser.add_argument('--user_weekday_emb_dim', type=int, default=8,
                        help='Embedding dimension for --use_user_weekday_int_feature')
    parser.add_argument('--use_temporal_sample_weight',
                        action='store_true', default=False,
                        help='Attach train-only per-sample weights from row timestamp '
                             '(see baseline/sample_weights.py); validation stays unweighted')
    parser.add_argument('--temporal_sw_half_life_h', type=float, default=24.0,
                        help='Hours half-life for temporal decay (--use_temporal_sample_weight)')
    parser.add_argument('--temporal_sw_weekend_mult', type=float, default=2.0,
                        help='Weight multiplier for weekend (--use_temporal_sample_weight)')
    parser.add_argument('--temporal_sw_late_night_mult', type=float, default=2.0,
                        help='Weight multiplier for 22h–02h (--use_temporal_sample_weight)')
    parser.add_argument('--temporal_sw_evening_mult', type=float, default=1.3,
                        help='Weight multiplier for 18h–21h (--use_temporal_sample_weight)')
    parser.add_argument('--temporal_sw_clip_max', type=float, default=10.0,
                        help='Upper clip after batch mean-normalization of weights')
    parser.add_argument('--temporal_sw_dow_anchor_day', type=int, default=20530,
                        help='Unix day indexing for weekday (20530=Tuesday in contest encoding)')
    parser.add_argument('--temporal_sw_test_anchor_day', type=int, default=20534,
                        help='Inference-anchor unix day for decay term')
    parser.add_argument('--temporal_sw_test_anchor_hour', type=int, default=23,
                        help='Inference-anchor hour [0–23] for decay term')
    parser.add_argument('--temporal_sw_normalize', type=str, default='global',
                        choices=['batch', 'global'],
                        help='When --use_temporal_sample_weight: batch = divide by each '
                             'batch raw-mean; global = divide by training-set mean '
                             '(one parquet scan at startup unless --temporal_sw_global_mean)')
    parser.add_argument('--temporal_sw_global_mean', type=float, default=None,
                        help='When set with --temporal_sw_normalize=global, use this raw-weight '
                             'mean as denominator and skip the training-data scan')
    parser.add_argument('--reweight_loss', action='store_true', default=False,
                        help='Hour/day boosts (1.2 at 22–23 & 0–2, 1.2 when unix_day matches '
                             '--temporal_sw_test_anchor_day), stacked multiplicatively. '
                             'Can be used alone (no temporal weights, **no divide-by-mean**) or '
                             'with --use_temporal_sample_weight (then temporal mean-norm unchanged)')
    parser.add_argument('--use_binary_presence_user_int_features',
                        action='store_true', default=False,
                        help='Represent selected multi-value user_int fids as binary '
                             'presence embeddings: empty=0, non-empty=1')
    parser.add_argument('--binary_presence_user_int_fids', type=str, default='89,90,91',
                        help='Comma-separated user_int fids used by '
                             '--use_binary_presence_user_int_features')
    parser.add_argument('--use_weighted_user_int_embeddings',
                        action='store_true', default=False,
                        help='Use transformed aligned user_dense values as softmax '
                             'weights with learnable temperature when pooling '
                             'selected multi-value user_int embeddings')
    parser.add_argument('--weighted_user_int_fids', type=str, default='62,63,64,65,66',
                        help='Comma-separated user_int fids whose aligned user_dense '
                             'columns are used as embedding pooling weights')
    parser.add_argument('--use_film_user_int_dense_fusion',
                        action='store_true', default=False,
                        help='Use aligned log user_dense values to FiLM-modulate '
                             'selected multi-value user_int embeddings before pooling')
    parser.add_argument('--film_user_int_fids', type=str, default='62,63,64,65,66',
                        help='Comma-separated user_int fids whose aligned user_dense '
                             'columns are used for FiLM embedding modulation')
    parser.add_argument('--use_user_sparse_dense_pair_residual',
                        action='store_true', default=False,
                        help='Add v9-style sparse-dense pair residual to user dense '
                             'token: embedding × sign(x)*log1p(|x|) / mask_count')
    parser.add_argument('--pair_residual_fids', type=str, default='62,63,64,65,66',
                        help='Comma-separated user fids for sparse-dense pair residual')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--use_small_cardinality_emb_dims',
                        action='store_true', default=False,
                        help='Use smaller per-fid embedding dimensions for '
                             'known low-cardinality sparse features '
                             '(e.g. 3-5 ids -> 4 dims, 6-8 ids -> 8 dims)')
    parser.add_argument('--use_medium_cardinality_emb_dims',
                        action='store_true', default=False,
                        help='Use tuned per-fid embedding dimensions for '
                             'medium-cardinality user/item/seq id features '
                             '(see MEDIUM_CARDINALITY_EMB_DIM_BY_FID in model.py)')
    parser.add_argument('--use_dense_norm', action='store_true', default=False,
                        help='Apply smooth clipping plus learnable affine to dense '
                             'features before dense-token projection')
    parser.add_argument('--dense_norm_clip', type=float, default=3.0,
                        help='Clip scale for --use_dense_norm: '
                             'x / sqrt(1 + (x / clip)^2)')
    parser.add_argument('--use_dense_group_projector',
                        action='store_true', default=False,
                        help='Route user_dense fids 62-66 through aligned '
                             'user_int FiLM fusion, then replace the single '
                             'user dense token with two semantic dense tokens '
                             '(61,87 and 89,90,91)')
    parser.add_argument('--log_user_dense_62_66',
                        action='store_true', default=False,
                        help='Apply log1p(clamp(x, min=0)) to user_dense fids '
                             '62-66 before model consumption')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--use_residual_branch_scale',
                        action='store_true', default=False,
                        help='Insert a learnable per-channel scale on each '
                             'residual branch output: x + gamma * F(LN(x))')
    parser.add_argument('--residual_branch_scale_init', type=float, default=1e-4,
                        help='Initial gamma value for --use_residual_branch_scale')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rank_mixer_unshared_ffn',
                        action='store_true', default=False,
                        help='Use independent per-token FFN parameters inside '
                             'RankMixerBlock instead of sharing one FFN across tokens')
    parser.add_argument('--use_mean_pool_output_tokens',
                        action='store_true', default=False,
                        help='Use masked mean pooling over final query, NS, and '
                             'sequence tokens as the output representation')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')
    parser.add_argument('--use_hstu_temporal_bias', action='store_true', default=False,
                        help='Add HSTU-style bucketed relative temporal bias to attention scores')
    parser.add_argument('--use_strong_time_residual', action='store_true', default=False,
                        help='Add Strong Time Residual: logit += y_t * MLP([h; z_t; h*z_t; |h-z_t|])')
    parser.add_argument('--time_residual_y_t_init', type=float, default=0.05,
                        help='Initial value for y_t scaling factor in Strong Time Residual')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce',
                        choices=['bce', 'bce_weighted', 'focal', 'bce_pairwise'],
                        help='Loss type: bce = plain BCEWithLogits, '
                             'bce_weighted = BCEWithLogits with pos_weight '
                             '(see --bce_pos_weight), focal = Focal Loss, '
                             'bce_pairwise = BCE + batch pairwise ranking loss')
    parser.add_argument('--bce_pos_weight', type=float, default=1.0,
                        help='Positive-class weight for BCEWithLogits '
                             '(only used when --loss_type=bce_weighted; '
                             'typical heuristic: num_neg / num_pos; must be > 0)')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--label_smoothing', type=float, default=0.0,
                        help='Label smoothing epsilon: y\' = y*(1-eps) + 0.5*eps '
                             '(0 = no smoothing)')
    parser.add_argument('--pairwise_lambda', type=float, default=0.05,
                        help='Weight for batch pairwise ranking loss '
                             '(effective only when --loss_type=bce_pairwise)')

    # EMA (Exponential Moving Average).
    parser.add_argument('--ema_decay', type=float, default=0.0,
                        help='EMA decay rate for model parameters '
                             '(0 = disabled, typical value: 0.999)')

    # ---- Two-stage training (recent-data fine-tuning) ----
    # Stage 1: full data, normal schedule (existing behavior).
    # Stage 2: switch the train loader to "last N days" using timestamp_filter='ge',
    # shrink LR (no warmup), disable sparse re-init, keep EMA running.
    parser.add_argument('--stage2_enable', action='store_true', default=False,
                        help='After Stage 1 finishes, run a Stage 2 fine-tune on '
                             'the most-recent --stage2_recent_days days of training data')
    parser.add_argument('--stage2_recent_days', type=float, default=2.0,
                        help='Stage 2 window length in days, anchored at '
                             '(--stage2_anchor_day,--stage2_anchor_hour) - recent_days')
    parser.add_argument('--stage2_anchor_day', type=int, default=None,
                        help='Unix-day end-anchor for the Stage 2 window. '
                             'Defaults to --temporal_sw_test_anchor_day '
                             '(i.e. the test-day anchor)')
    parser.add_argument('--stage2_anchor_hour', type=int, default=None,
                        help='Hour [0-23] end-anchor for the Stage 2 window. '
                             'Defaults to --temporal_sw_test_anchor_hour')
    parser.add_argument('--stage2_epochs', type=int, default=2,
                        help='Number of Stage 2 fine-tune epochs')
    parser.add_argument('--stage2_lr_mult', type=float, default=0.1,
                        help='Multiplier applied to dense and sparse LRs at the '
                             'start of Stage 2 (e.g. 0.1 = 1/10 of Stage 1 LR)')
    parser.add_argument('--stage2_patience', type=int, default=2,
                        help='Early-stopping patience inside Stage 2')
    parser.add_argument('--stage2_reinit_sparse', action='store_true', default=False,
                        help='Whether to keep doing sparse Embedding re-init across '
                             'Stage 2 epochs. Default off: Stage 2 should fine-tune, '
                             'not cold-restart')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting). Ignored when '
                             '--reinit_sparse_epochs is provided.')
    parser.add_argument('--reinit_sparse_epochs', type=str, nargs='*', default=None,
                        help='Epoch list for sparse Embedding re-initialization, '
                             'e.g. "--reinit_sparse_epochs 1 3 5" or '
                             '"--reinit_sparse_epochs 1,3,5". When provided, '
                             're-init runs only at the end of these epochs.')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = reset all Embeddings with '
                             'vocab_size > 0)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--use_hashed_embeddings_over_threshold',
                        action='store_true', default=False,
                        help='When --emb_skip_threshold is > 0, features whose '
                             'vocab_size exceeds it use a fixed-size hashed '
                             'Embedding instead of being skipped.')
    parser.add_argument('--hash_embedding_bucket_size', type=int, default=300_000,
                        help='Bucket size for --use_hashed_embeddings_over_threshold')
    parser.add_argument('--hash_embedding_num_hashes', '--hash_embedding_numhash',
                        dest='hash_embedding_num_hashes', type=int, default=4,
                        help='Number of independent hash tables for hashed Embeddings '
                             '(each table is hash_embedding_bucket_size × '
                             'hash_embedding_per_hash_dim when per_hash_dim > 0)')
    parser.add_argument('--hash_embedding_per_hash_dim', type=int, default=16,
                        help='Per-hash-table embedding width when > 0 (requires '
                             'num_hashes > 1); tables are concatenated then linearly '
                             'projected to each feature emb_dim. Use 0 for the legacy '
                             'single shared table (emb_dim must be divisible by '
                             'num_hashes).')
    parser.add_argument('--hashed_embedding_fids', type=int, nargs='*', default=None,
                        help='Explicit list of feature IDs that should use hashed '
                             'Embedding (e.g. --hashed_embedding_fids 34 36 38). '
                             'When set, these fids use HashedEmbedding regardless of '
                             'vocab size; all other fids use normal Embedding.')
    parser.add_argument('--hashed_low_freq_threshold', type=int, default=5,
                        help='Inside hashed_embedding_fids, raw ids whose training '
                             'count is strictly less than this threshold are routed '
                             'to a dedicated per-feature "unknown" bucket instead of '
                             'the hashed buckets. Set to 0 to disable.')
    parser.add_argument('--hash_embedding_dropout_rate', type=float, default=0.5,
                        help='Train-time dropout rate applied only to hashed '
                             'Embedding outputs created by '
                             '--use_hashed_embeddings_over_threshold')
    parser.add_argument(
        '--defer_frequent_hash_tail_projection',
        action='store_true',
        default=False,
        help='FrequentHashEmbedding: run the multi-hash tower without an inner '
             'Linear to hash_dim; concatenate hash tables first, then apply a '
             'single Linear to main_dim only when concat width != main_dim. '
             'Uses --hash_embedding_num_hashes and --hash_embedding_per_hash_dim '
             'for the tail (same as hashed id embeddings). When disabled, '
             'behavior matches the legacy path (always Linear(hash_dim, main_dim) '
             'after a single-hash tower).',
    )
    parser.add_argument('--use_frequent_hash_seq_embeddings',
                        action='store_true', default=False,
                        help='Enable training-split frequent-id hybrid embeddings '
                             'for hardcoded high-cardinality sequence features. '
                             'When disabled, no id-frequency scan is run and the '
                             'original embedding construction logic is used.')
    parser.add_argument('--use_tier3_frequent_hash_embeddings',
                        action='store_true', default=False,
                        help='Enable training-split frequent-id hybrid embeddings '
                             'for hardcoded Tier 3 item_int and sequence features.')
    parser.add_argument('--use_tier4_small_frequent_hash_embeddings',
                        action='store_true', default=False,
                        help='Enable training-split frequent-id hybrid embeddings '
                             'for hardcoded Tier 4 small item_int and sequence features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')
    parser.add_argument('--use_seq_time_feats', action='store_true', default=False,
                        help='Add hour-of-day and weekday embeddings from per-position sequence timestamps')
    parser.add_argument('--no_seq_time_feats', dest='use_seq_time_feats', action='store_false',
                        help='Disable hour-of-day and weekday timestamp side-info embeddings')
    parser.add_argument('--use_seq_time_sincos_feats',
                        action='store_true', default=False,
                        help='Add projected 4-dim cyclical timestamp features '
                             '(hour sin/cos, weekday sin/cos) to sequence tokens')
    parser.add_argument('--use_item_time_feats', action='store_true', default=False,
                        help='Add hour-of-day and weekday embeddings from row-level '
                             'timestamp to item sparse embeddings')
    parser.add_argument('--no_item_time_feats', dest='use_item_time_feats', action='store_false',
                        help='Disable item timestamp side-info embeddings')
    parser.add_argument('--share_item_seq_time_embeddings',
                        action='store_true', default=False,
                        help='Reuse seq hour/weekday embedding tables for item '
                             'timestamp side-info embeddings')
    parser.add_argument('--use_seq_field_senet', action='store_true', default=False,
                        help='Per sequence position, apply shared-parameter field-wise '
                             'SENet on side-info embeddings before concat+projection')
    parser.add_argument('--seq_field_senet_reduction', type=int, default=4,
                        help='SENet bottleneck: hidden_dim = max(4, num_fields // r)')
    parser.add_argument('--use_seq_field_dcn', action='store_true', default=False,
                        help='Apply DCN/CrossNet on per-position sequence side-info '
                             'embeddings before projection to d_model')
    parser.add_argument('--seq_field_dcn_layers', type=int, default=2,
                        help='Number of CrossNet layers for --use_seq_field_dcn')
    parser.add_argument('--seq_field_dcn_low_rank', type=int, default=0,
                        help='Low-rank size for sequence CrossNet; 0 uses full-rank layers')
    parser.add_argument('--use_action_type_as_seq_bias',
                        action='store_true', default=False,
                        help='Route action-type fids (40/68/28/17) out of the '
                             'seq feature concatenation; each is projected to '
                             'd_model and added onto the seq token embedding. '
                             'Requires all enabled domains to contain at least '
                             'one of these fids.')
    parser.add_argument('--use_query_seq_senet_pooling',
                        action='store_true', default=False,
                        help='Use position-wise SENet scores with masked softmax '
                             'instead of mean pooling when summarizing sequence '
                             'tokens for query generation')
    parser.add_argument('--query_seq_senet_reduction', type=int, default=4,
                        help='Query sequence SENet bottleneck: '
                             'hidden_dim = max(4, d_model // r)')
    parser.add_argument('--use_query_context_film_pooling',
                        action='store_true', default=False,
                        help='Condition query sequence SENet pooling on projected '
                             'user/item NS+dense contexts via FiLM. Requires '
                             '--use_query_seq_senet_pooling')
    parser.add_argument('--use_query_seq_din_pooling',
                        action='store_true', default=False,
                        help='Use item-token-conditioned DIN attention pooling '
                             'instead of mean pooling when summarizing sequence '
                             'tokens for query generation')
    parser.add_argument('--query_seq_din_hidden_mult', type=int, default=2,
                        help='DIN pooling MLP hidden multiplier relative to d_model')
    parser.add_argument('--use_pre_transformer_seq_din_fusion',
                        action='store_true', default=False,
                        help='DIN-pool each sequence before the block sequence '
                             'encoder with item context, then gate-fuse the '
                             'interest vector with cross-attended query tokens')
    parser.add_argument('--pre_transformer_seq_din_hidden_mult',
                        type=int, default=2,
                        help='Pre-transformer DIN fusion MLP hidden multiplier '
                             'relative to d_model')
    parser.add_argument('--use_user_item_fusion_token',
                        action='store_true', default=False,
                        help='Append one extra token (concat all ns_tokens then '
                             'Linear-project to d_model) that participates only '
                             'in the token mixer. Does not enter query_generator.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')
    # DCN-v2 cross network on NS tokens
    parser.add_argument('--num_cross_layers', type=int, default=0,
                        help='Number of DCN-v2 cross layers applied to NS tokens '
                             'before query generation (0 = disabled)')
    parser.add_argument('--cross_low_rank', type=int, default=0,
                        help='Low-rank factorization rank for cross layer W matrix '
                             '(0 = full rank)')
    parser.add_argument('--cross_dropout', type=float, default=0.1,
                        help='Dropout rate inside cross layers (default 0.1)')

    args = parser.parse_args()

    if args.reinit_sparse_epochs is not None:
        try:
            args.reinit_sparse_epochs = sorted({
                int(epoch)
                for token in args.reinit_sparse_epochs
                for epoch in token.split(',')
                if epoch.strip()
            })
        except ValueError:
            parser.error('--reinit_sparse_epochs must contain integer epoch numbers')
        if any(epoch < 1 for epoch in args.reinit_sparse_epochs):
            parser.error('--reinit_sparse_epochs must contain positive epoch numbers')

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    if args.loss_type == 'bce_weighted' and args.bce_pos_weight <= 0:
        parser.error('--bce_pos_weight must be > 0 when --loss_type=bce_weighted')
    if args.dense_lr_scheduler == 'cosine_warmup':
        if args.dense_lr_warmup_epochs < 0:
            parser.error('--dense_lr_warmup_epochs must be >= 0')
        if args.dense_lr_schedule_epochs <= 0:
            parser.error('--dense_lr_schedule_epochs must be > 0')
        if args.dense_lr_warmup_epochs >= args.dense_lr_schedule_epochs:
            parser.error('--dense_lr_warmup_epochs must be < --dense_lr_schedule_epochs')
        if args.dense_lr_peak_mult <= 0:
            parser.error('--dense_lr_peak_mult must be > 0')
        if args.dense_lr_min_mult < 0:
            parser.error('--dense_lr_min_mult must be >= 0')
    if not 0.0 <= args.target_pos_ratio <= 1.0:
        parser.error('--target_pos_ratio must be in [0, 1]')
    if not 0.0 <= args.seq_list_dropout_rate <= 1.0:
        parser.error('--seq_list_dropout_rate must be in [0, 1]')
    if args.use_weighted_user_int_embeddings and args.use_film_user_int_dense_fusion:
        parser.error(
            '--use_weighted_user_int_embeddings and '
            '--use_film_user_int_dense_fusion are mutually exclusive')
    if args.use_dense_group_projector:
        if not args.use_weighted_user_int_embeddings:
            args.use_film_user_int_dense_fusion = True
            if not args.film_user_int_fids:
                args.film_user_int_fids = '62,63,64,65,66'
    if args.d_model % args.num_heads != 0:
        parser.error('--d_model must be divisible by --num_heads')
    if args.use_small_cardinality_emb_dims and args.use_seq_field_senet:
        parser.error(
            '--use_small_cardinality_emb_dims is incompatible with '
            '--use_seq_field_senet because sequence field SENet requires '
            'equal per-field embedding dims')
    if args.use_medium_cardinality_emb_dims and args.use_seq_field_senet:
        parser.error(
            '--use_medium_cardinality_emb_dims is incompatible with '
            '--use_seq_field_senet because sequence field SENet requires '
            'equal per-field embedding dims')
    if args.use_hashed_embeddings_over_threshold and args.emb_skip_threshold <= 0:
        parser.error('--use_hashed_embeddings_over_threshold requires --emb_skip_threshold > 0')
    if (
        (
            args.use_frequent_hash_seq_embeddings
            or args.use_tier3_frequent_hash_embeddings
            or args.use_tier4_small_frequent_hash_embeddings
        )
        and args.use_seq_field_senet
    ):
        parser.error(
            'frequent-hash embedding switches are incompatible with '
            '--use_seq_field_senet because hybrid sequence fields use '
            'hardcoded per-field embedding dimensions')
    if args.hash_embedding_bucket_size <= 0:
        parser.error('--hash_embedding_bucket_size must be > 0')
    if args.hash_embedding_per_hash_dim < 0:
        parser.error('--hash_embedding_per_hash_dim must be >= 0')
    if args.hash_embedding_num_hashes <= 0:
        parser.error('--hash_embedding_num_hashes must be > 0')
    if int(args.hash_embedding_per_hash_dim) > 0:
        if args.hash_embedding_num_hashes <= 1:
            parser.error(
                '--hash_embedding_per_hash_dim > 0 requires '
                '--hash_embedding_num_hashes > 1')
    elif args.emb_dim % args.hash_embedding_num_hashes != 0:
        parser.error('--emb_dim must be divisible by --hash_embedding_num_hashes '
                     'when --hash_embedding_per_hash_dim is 0 (legacy hashed layout)')
    if (
        args.use_frequent_hash_seq_embeddings
        or args.use_tier3_frequent_hash_embeddings
        or args.use_tier4_small_frequent_hash_embeddings
    ):
        configured_hash_dims = []
        if args.use_frequent_hash_seq_embeddings:
            configured_hash_dims.extend(
                int(cfg['hash_dim']) for cfg in TIER2_HIGH_SEQ_ID_CONFIG.values())
        if args.use_tier3_frequent_hash_embeddings:
            configured_hash_dims.extend(
                int(cfg['hash_dim']) for cfg in TIER3_FREQUENT_HASH_CONFIG.values())
        if args.use_tier4_small_frequent_hash_embeddings:
            configured_hash_dims.extend(
                int(cfg['hash_dim']) for cfg in TIER4_SMALL_FREQUENT_HASH_CONFIG.values())
        for dim in sorted(set(configured_hash_dims)):
            if args.emb_dim < dim:
                parser.error(
                    '--emb_dim must be >= hardcoded frequent-hash hash dims '
                    f'when frequent-hash embeddings are enabled (got {args.emb_dim})')
    if not 0.0 <= args.hash_embedding_dropout_rate <= 1.0:
        parser.error('--hash_embedding_dropout_rate must be in [0, 1]')
    if args.query_seq_din_hidden_mult <= 0:
        parser.error('--query_seq_din_hidden_mult must be > 0')
    if args.pre_transformer_seq_din_hidden_mult <= 0:
        parser.error('--pre_transformer_seq_din_hidden_mult must be > 0')
    if args.use_user_hour_int_feature:
        if args.user_hour_fid <= 0:
            parser.error('--user_hour_fid must be > 0')
        if args.user_hour_emb_dim <= 0:
            parser.error('--user_hour_emb_dim must be > 0')
    if args.use_user_weekday_int_feature:
        if args.user_weekday_fid <= 0:
            parser.error('--user_weekday_fid must be > 0')
        if args.user_weekday_emb_dim <= 0:
            parser.error('--user_weekday_emb_dim must be > 0')
    if (
        args.use_user_hour_int_feature
        and args.use_user_weekday_int_feature
        and args.user_hour_fid == args.user_weekday_fid
    ):
        parser.error('--user_hour_fid and --user_weekday_fid must differ')
    if args.use_query_seq_din_pooling and args.use_query_seq_senet_pooling:
        parser.error(
            '--use_query_seq_din_pooling and --use_query_seq_senet_pooling '
            'are mutually exclusive')
    if args.stage2_enable:
        if args.stage2_recent_days <= 0:
            parser.error('--stage2_recent_days must be > 0')
        if args.stage2_epochs <= 0:
            parser.error('--stage2_epochs must be > 0')
        if args.stage2_lr_mult <= 0:
            parser.error('--stage2_lr_mult must be > 0')
        if args.stage2_patience < 1:
            parser.error('--stage2_patience must be >= 1')
        if args.stage2_anchor_hour is not None and not 0 <= args.stage2_anchor_hour <= 23:
            parser.error('--stage2_anchor_hour must be in [0, 23]')
    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")
    if args.use_dense_group_projector:
        logging.info(
            f"Dense group projector enabled; using configured d_model={args.d_model}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    drop_user_int_fids = []
    if args.drop_user_int_fids:
        drop_user_int_fids = parse_int_list(args.drop_user_int_fids)
        logging.info(f"Drop user_int fids: {drop_user_int_fids}")

    drop_item_int_fids = []
    if args.drop_item_int_fids:
        drop_item_int_fids = parse_int_list(args.drop_item_int_fids)
        logging.info(f"Drop item_int fids: {drop_item_int_fids}")

    if args.use_temporal_sample_weight:
        tst = test_start_h(
            args.temporal_sw_test_anchor_day,
            args.temporal_sw_test_anchor_hour,
        )
        logging.info(
            "Temporal sample weights: train batches only; TEST_START_H=%s, "
            "dow_anchor_day=%s, half_life_h=%s, weekend_mult=%s, "
            "late_night_mult=%s, evening_mult=%s, clip_max=%s, normalize=%s, "
            "reweight_loss=%s",
            tst,
            args.temporal_sw_dow_anchor_day,
            args.temporal_sw_half_life_h,
            args.temporal_sw_weekend_mult,
            args.temporal_sw_late_night_mult,
            args.temporal_sw_evening_mult,
            args.temporal_sw_clip_max,
            args.temporal_sw_normalize,
            args.reweight_loss,
        )
    elif args.reweight_loss:
        logging.info(
            "reweight_loss-only sample weights: train batches, no temporal decay, "
            "no divide-by-mean (boost_unix_day=%s, hour/day mult defaults 1.2)",
            args.temporal_sw_test_anchor_day,
        )

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
        seq_list_dropout_rate=args.seq_list_dropout_rate,
        separate_missing_embeddings=args.separate_missing_embeddings,
        drop_user_int_fids=drop_user_int_fids,
        drop_item_int_fids=drop_item_int_fids,
        chronological_split=args.chronological_split,
        split_timestamp_col=args.split_timestamp_col,
        positive_enriched_sampling=args.positive_enriched_sampling,
        target_pos_ratio=args.target_pos_ratio,
        log_dataset_timestamp_stats=args.log_dataset_timestamp_stats,
        use_user_hour_int_feature=args.use_user_hour_int_feature,
        user_hour_fid=args.user_hour_fid,
        use_user_weekday_int_feature=args.use_user_weekday_int_feature,
        user_weekday_fid=args.user_weekday_fid,
        use_temporal_sample_weight=args.use_temporal_sample_weight,
        temporal_sw_half_life_h=args.temporal_sw_half_life_h,
        temporal_sw_weekend_mult=args.temporal_sw_weekend_mult,
        temporal_sw_late_night_mult=args.temporal_sw_late_night_mult,
        temporal_sw_evening_mult=args.temporal_sw_evening_mult,
        temporal_sw_clip_max=args.temporal_sw_clip_max,
        temporal_sw_dow_anchor_day=args.temporal_sw_dow_anchor_day,
        temporal_sw_test_anchor_day=args.temporal_sw_test_anchor_day,
        temporal_sw_test_anchor_hour=args.temporal_sw_test_anchor_hour,
        temporal_sw_normalize=args.temporal_sw_normalize,
        temporal_sw_global_mean_override=args.temporal_sw_global_mean,
        reweight_loss=args.reweight_loss,
    )

    frequent_seq_id_maps: Optional[Dict[str, object]] = None
    frequent_id_maps_path: Optional[str] = None
    frequent_hash_config: Dict[Tuple[str, int], Dict[str, int]] = {}
    if args.use_frequent_hash_seq_embeddings:
        frequent_hash_config.update(TIER2_HIGH_SEQ_ID_CONFIG)
    if args.use_tier3_frequent_hash_embeddings:
        frequent_hash_config.update(TIER3_FREQUENT_HASH_CONFIG)
    if args.use_tier4_small_frequent_hash_embeddings:
        frequent_hash_config.update(TIER4_SMALL_FREQUENT_HASH_CONFIG)
    if frequent_hash_config:
        frequent_seq_id_maps = build_frequent_seq_id_maps(
            schema_path=schema_path,
            row_groups=pcvr_dataset._rg_list,
            timestamp_col=args.split_timestamp_col,
            timestamp_split=pcvr_dataset.timestamp_split,
            timestamp_filter=pcvr_dataset.timestamp_filter,
            config=frequent_hash_config,
        )
        frequent_id_maps_path = os.path.join(args.ckpt_dir, 'frequent_id_maps.json')
        with open(frequent_id_maps_path, 'w') as f:
            json.dump(frequent_seq_id_maps, f)
        logging.info(f"Wrote frequent-id maps to {frequent_id_maps_path}")

    hashed_low_freq_id_maps: Optional[Dict[str, object]] = None
    hashed_low_freq_id_maps_path: Optional[str] = None
    if args.hashed_embedding_fids and int(args.hashed_low_freq_threshold) > 0:
        hashed_low_freq_id_maps = build_hashed_low_freq_id_maps(
            schema_path=schema_path,
            row_groups=pcvr_dataset._rg_list,
            timestamp_col=args.split_timestamp_col,
            timestamp_split=pcvr_dataset.timestamp_split,
            timestamp_filter=pcvr_dataset.timestamp_filter,
            hashed_embedding_fids=args.hashed_embedding_fids,
            low_freq_threshold=int(args.hashed_low_freq_threshold),
        )
        hashed_low_freq_id_maps_path = os.path.join(
            args.ckpt_dir, 'hashed_low_freq_id_maps.json')
        with open(hashed_low_freq_id_maps_path, 'w') as f:
            json.dump(hashed_low_freq_id_maps, f)
        logging.info(
            f"Wrote hashed low-freq id maps to {hashed_low_freq_id_maps_path}")

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        missing_user_fids = sorted({
            f for fids in ns_groups_cfg['user_ns_groups'].values()
            for f in fids if f not in user_fid_to_idx
        })
        if missing_user_fids:
            logging.info(f"Ignoring NS group user fids absent from runtime schema: {missing_user_fids}")
        user_ns_groups = [
            [user_fid_to_idx[f] for f in fids if f in user_fid_to_idx]
            for fids in ns_groups_cfg['user_ns_groups'].values()
        ]
        user_ns_groups = [g for g in user_ns_groups if g]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    user_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)
    }
    user_hour_idx: Optional[int] = None
    user_weekday_idx: Optional[int] = None
    if args.use_user_hour_int_feature:
        user_hour_idx = user_fid_to_idx.get(args.user_hour_fid)
        if user_hour_idx is None:
            raise ValueError(
                f"user_hour_fid={args.user_hour_fid} missing from runtime user_int schema")
    if args.use_user_weekday_int_feature:
        user_weekday_idx = user_fid_to_idx.get(args.user_weekday_fid)
        if user_weekday_idx is None:
            raise ValueError(
                f"user_weekday_fid={args.user_weekday_fid} missing from runtime user_int schema")
    if user_hour_idx is not None and user_weekday_idx is not None:
        # Merge hour + weekday into a single NS group so the tokenizer
        # projects them to one user NS token.
        already_present = any(
            user_hour_idx in group or user_weekday_idx in group
            for group in user_ns_groups
        )
        if not already_present:
            user_ns_groups.append([user_hour_idx, user_weekday_idx])
            logging.info(
                "Added merged user NS group for runtime user-hour+weekday: "
                f"fids=({args.user_hour_fid}, {args.user_weekday_fid}), "
                f"indices=({user_hour_idx}, {user_weekday_idx})")
    elif user_hour_idx is not None:
        if not any(user_hour_idx in group for group in user_ns_groups):
            user_ns_groups.append([user_hour_idx])
            logging.info(
                "Added singleton user NS group for runtime user-hour feature: "
                f"fid={args.user_hour_fid}, idx={user_hour_idx}")
    elif user_weekday_idx is not None:
        if not any(user_weekday_idx in group for group in user_ns_groups):
            user_ns_groups.append([user_weekday_idx])
            logging.info(
                "Added singleton user NS group for runtime user-weekday feature: "
                f"fid={args.user_weekday_fid}, idx={user_weekday_idx}")

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)
    binary_presence_user_int_indices: List[int] = []
    if args.use_binary_presence_user_int_features:
        binary_presence_fids = parse_int_list(args.binary_presence_user_int_fids)
        user_fid_to_idx = {
            fid: idx for idx, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)
        }
        missing_binary_presence_fids = [
            fid for fid in binary_presence_fids if fid not in user_fid_to_idx
        ]
        if missing_binary_presence_fids:
            logging.warning(
                "Binary-presence user_int fids not found; skipping: "
                f"{missing_binary_presence_fids}")
        binary_presence_user_int_indices = [
            user_fid_to_idx[fid] for fid in binary_presence_fids if fid in user_fid_to_idx
        ]
        logging.info(
            "Binary-presence user_int embeddings enabled for "
            f"{len(binary_presence_user_int_indices)} fids: {binary_presence_fids}")
    user_int_dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None
    if args.use_weighted_user_int_embeddings:
        weighted_fids = parse_int_list(args.weighted_user_int_fids)
        user_int_dense_weight_specs = build_user_int_dense_aligned_specs(
            pcvr_dataset.user_int_schema,
            pcvr_dataset.user_dense_schema,
            weighted_fids,
            label="Weighted",
        )
        logging.info(
            "Weighted user-int embedding pooling enabled for "
            f"{len(user_int_dense_weight_specs)} fids: {weighted_fids}")
    user_int_dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None
    if args.use_film_user_int_dense_fusion:
        film_fids = parse_int_list(args.film_user_int_fids)
        user_int_dense_film_specs = build_user_int_dense_aligned_specs(
            pcvr_dataset.user_int_schema,
            pcvr_dataset.user_dense_schema,
            film_fids,
            label="FiLM",
        )
        logging.info(
            "FiLM user-int dense fusion enabled for "
            f"{len(user_int_dense_film_specs)} fids: {film_fids}")

    user_sparse_dense_pair_specs = None
    if args.use_user_sparse_dense_pair_residual:
        pair_fids = parse_int_list(args.pair_residual_fids)
        user_sparse_dense_pair_specs = build_user_sparse_dense_pair_specs(
            pcvr_dataset.user_int_schema,
            pcvr_dataset.user_dense_schema,
            pcvr_dataset.user_int_vocab_sizes,
            pair_fids,
        )
        logging.info(
            "User sparse-dense pair residual enabled for "
            f"{len(user_sparse_dense_pair_specs)} fids: {pair_fids}")

    user_int_emb_dim_overrides: Dict[int, int] = {}
    if args.use_user_hour_int_feature:
        user_int_emb_dim_overrides[args.user_hour_fid] = args.user_hour_emb_dim
    if args.use_user_weekday_int_feature:
        user_int_emb_dim_overrides[args.user_weekday_fid] = args.user_weekday_emb_dim

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_int_feature_ids": pcvr_dataset.user_int_schema.feature_ids,
        "item_int_feature_ids": pcvr_dataset.item_int_schema.feature_ids,
        "seq_feature_ids": pcvr_dataset.sideinfo_fids,
        "frequent_seq_id_maps": frequent_seq_id_maps,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "user_int_emb_dim_overrides": user_int_emb_dim_overrides,
        "user_int_dense_weight_specs": user_int_dense_weight_specs,
        "user_int_dense_film_specs": user_int_dense_film_specs,
        "user_sparse_dense_pair_specs": user_sparse_dense_pair_specs,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": (
            NUM_TIME_BUCKETS + int(args.separate_missing_embeddings)
            if args.use_time_buckets else 0
        ),
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rank_mixer_unshared_ffn": args.use_rank_mixer_unshared_ffn,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "use_hstu_temporal_bias": args.use_hstu_temporal_bias,
        "use_strong_time_residual": args.use_strong_time_residual,
        "time_residual_y_t_init": args.time_residual_y_t_init,
        "emb_skip_threshold": args.emb_skip_threshold,
        "use_small_cardinality_emb_dims": args.use_small_cardinality_emb_dims,
        "use_medium_cardinality_emb_dims": args.use_medium_cardinality_emb_dims,
        "use_hashed_embeddings_over_threshold": args.use_hashed_embeddings_over_threshold,
        "hash_embedding_bucket_size": args.hash_embedding_bucket_size,
        "hash_embedding_num_hashes": args.hash_embedding_num_hashes,
        "hash_embedding_per_hash_dim": args.hash_embedding_per_hash_dim,
        "hashed_embedding_fids": args.hashed_embedding_fids,
        "hashed_low_freq_id_maps": hashed_low_freq_id_maps,
        "hash_embedding_dropout_rate": args.hash_embedding_dropout_rate,
        "defer_frequent_hash_tail_projection": args.defer_frequent_hash_tail_projection,
        "seq_id_threshold": args.seq_id_threshold,
        "use_seq_time_feats": args.use_seq_time_feats,
        "use_seq_time_sincos_feats": args.use_seq_time_sincos_feats,
        "use_item_time_feats": args.use_item_time_feats,
        "share_item_seq_time_embeddings": args.share_item_seq_time_embeddings,
        "separate_missing_embeddings": args.separate_missing_embeddings,
        "binary_presence_user_int_indices": binary_presence_user_int_indices,
        "use_seq_field_senet": args.use_seq_field_senet,
        "seq_field_senet_reduction": args.seq_field_senet_reduction,
        "use_seq_field_dcn": args.use_seq_field_dcn,
        "seq_field_dcn_layers": args.seq_field_dcn_layers,
        "seq_field_dcn_low_rank": args.seq_field_dcn_low_rank,
        "use_action_type_as_seq_bias": args.use_action_type_as_seq_bias,
        "use_query_seq_senet_pooling": args.use_query_seq_senet_pooling,
        "query_seq_senet_reduction": args.query_seq_senet_reduction,
        "use_query_context_film_pooling": args.use_query_context_film_pooling,
        "use_query_seq_din_pooling": args.use_query_seq_din_pooling,
        "query_seq_din_hidden_mult": args.query_seq_din_hidden_mult,
        "use_pre_transformer_seq_din_fusion": args.use_pre_transformer_seq_din_fusion,
        "pre_transformer_seq_din_hidden_mult": args.pre_transformer_seq_din_hidden_mult,
        "use_user_item_fusion_token": args.use_user_item_fusion_token,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "num_cross_layers": args.num_cross_layers,
        "cross_low_rank": args.cross_low_rank,
        "cross_dropout": args.cross_dropout,
        "use_mean_pool_output_tokens": args.use_mean_pool_output_tokens,
        "use_dense_norm": args.use_dense_norm,
        "dense_norm_clip": args.dense_norm_clip,
        "use_dense_group_projector": args.use_dense_group_projector,
        "user_dense_feature_specs": pcvr_dataset.user_dense_schema.entries,
        "log_user_dense_62_66": args.log_user_dense_62_66,
        "use_residual_branch_scale": args.use_residual_branch_scale,
        "residual_branch_scale_init": args.residual_branch_scale_init,
        "user_dense_feature_dims": [
            length for _, _, length in pcvr_dataset.user_dense_schema.entries
        ],
        "item_dense_feature_dims": [
            length for _, _, length in pcvr_dataset.item_dense_schema.entries
        ],
    }

    model = PCVRHyFormer(**model_args).to(args.device)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = model.num_ns
    T = args.num_queries * num_sequences + num_ns + (
        1 if args.use_user_item_fusion_token else 0)
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}, use_user_item_fusion_token={args.use_user_item_fusion_token}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    train_config = dict(vars(args))
    if frequent_id_maps_path:
        train_config['frequent_id_maps_json'] = os.path.basename(frequent_id_maps_path)
    if hashed_low_freq_id_maps_path:
        train_config['hashed_low_freq_id_maps_json'] = os.path.basename(
            hashed_low_freq_id_maps_path)

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        bce_pos_weight=args.bce_pos_weight,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        label_smoothing=args.label_smoothing,
        pairwise_lambda=args.pairwise_lambda,
        sparse_lr=args.sparse_lr,
        dense_weight_decay=args.weight_decay,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_sparse_epochs=args.reinit_sparse_epochs,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        train_config=train_config,
        frequent_id_maps_path=frequent_id_maps_path,
        hashed_low_freq_id_maps_path=hashed_low_freq_id_maps_path,
        use_amp_bf16=args.use_amp_bf16,
        torch_compile=args.torch_compile,
        torch_compile_mode=None if args.torch_compile_mode == 'default' else args.torch_compile_mode,
        profile_train_timing=args.profile_train_timing,
        clear_cuda_cache_after_eval=args.clear_cuda_cache_after_eval,
        train_scalar_log_interval=args.train_scalar_log_interval,
        log_dataset_timestamp_stats=args.log_dataset_timestamp_stats,
        dense_lr_scheduler=args.dense_lr_scheduler,
        dense_lr_warmup_epochs=args.dense_lr_warmup_epochs,
        dense_lr_schedule_epochs=args.dense_lr_schedule_epochs,
        dense_lr_peak_mult=args.dense_lr_peak_mult,
        dense_lr_min_mult=args.dense_lr_min_mult,
        ema_decay=args.ema_decay,
    )

    trainer.train()

    if args.stage2_enable:
        logging.info(
            f"Stage 2 fine-tune enabled: recent_days={args.stage2_recent_days}, "
            f"epochs={args.stage2_epochs}, lr_mult={args.stage2_lr_mult}, "
            f"patience={args.stage2_patience}, "
            f"keep_sparse_reinit={args.stage2_reinit_sparse}")
        stage2_loader = build_stage2_train_loader(
            args=args,
            pcvr_dataset=pcvr_dataset,
            seq_max_lens=seq_max_lens,
            drop_user_int_fids=drop_user_int_fids,
            drop_item_int_fids=drop_item_int_fids,
        )
        trainer.finetune(
            train_loader=stage2_loader,
            num_epochs=args.stage2_epochs,
            lr_mult=args.stage2_lr_mult,
            patience=args.stage2_patience,
            keep_sparse_reinit=args.stage2_reinit_sparse,
            stage_label='stage2',
        )

    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
