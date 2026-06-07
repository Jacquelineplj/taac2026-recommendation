"""PCVRHyFormer inference script (uploaded by the contestant into the
evaluation container).

Model construction mirrors ``train.py``: we rebuild the model from
``schema.json`` + ``ns_groups.json`` + ``train_config.json``. All model
hyperparameters are resolved first from the ckpt directory's
``train_config.json`` (written by ``trainer.py`` when saving a checkpoint),
falling back to ``_FALLBACK_MODEL_CFG`` below (which must stay consistent
with the CLI defaults in ``train.py``).

Only the Parquet data format is supported.

Environment variables:
    MODEL_OUTPUT_PATH  Checkpoint directory (``global_step`` sub-dir with ``model.pt``).
    EVAL_DATA_PATH     Test data directory (*.parquet + schema.json).
    EVAL_RESULT_PATH   Directory for the generated ``predictions.json``.

The same flags may be passed as ``--model_output_path``, ``--eval_data_path``,
and ``--eval_result_path``. Most structural CLI options merge into loaded
``train_config``. By default we do **not** merge user-dense-related switches
(weighted / FiLM / grouped projector) so a reused ``train.py`` line cannot
desync NS-token behavior from the checkpoint. Use
``--force_infer_train_config_overrides`` to merge those too. Training-only
options such as ``--sparse_lr`` are accepted and ignored. Unknown flags warn
and are skipped.
"""

import os
import json
import argparse
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FeatureSchema, PCVRParquetDataset, NUM_TIME_BUCKETS, TZ_OFFSET_SEC
from model import PCVRHyFormer, ModelInput


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)


# Fallback values used only when ``train_config.json`` is missing from the
# ckpt directory.
#
# These MUST match the argparse defaults in ``train.py``; otherwise once the
# fallback path is actually taken the built model will shape-mismatch the
# saved state_dict.
#
# Special note on ``num_time_buckets``: this value is strictly determined by
# ``dataset.BUCKET_BOUNDARIES`` and is NOT an independent hyperparameter.
# When the feature is enabled we therefore use the constant exposed by the
# dataset module; ``0`` means disabled.
_FALLBACK_MODEL_CFG = {
    'd_model': 64,
    'emb_dim': 64,
    'num_queries': 1,
    'num_hyformer_blocks': 2,
    'num_heads': 4,
    'seq_encoder_type': 'transformer',
    'hidden_mult': 4,
    'dropout_rate': 0.01,
    'seq_top_k': 50,
    'seq_causal': False,
    'action_num': 1,
    'num_time_buckets': NUM_TIME_BUCKETS,
    'rank_mixer_mode': 'full',
    'use_rank_mixer_unshared_ffn': False,
    'use_rope': False,
    'rope_base': 10000.0,
    'emb_skip_threshold': 0,
    'use_large_vocab_emb_dim': False,
    'large_vocab_emb_threshold': 1000,
    'large_vocab_emb_dim': 32,
    'use_small_cardinality_emb_dims': False,
    'use_medium_cardinality_emb_dims': False,
    'defer_frequent_hash_tail_projection': False,
    'use_hashed_embeddings_over_threshold': False,
    'hash_embedding_bucket_size': 100_000,
    'hash_embedding_num_hashes': 2,
    'hash_embedding_per_hash_dim': 8,
    'hashed_embedding_fids': None,
    'hash_embedding_dropout_rate': 0.5,
    'seq_id_threshold': 10000,
    'use_seq_time_feats': False,
    'use_seq_time_sincos_feats': False,
    'use_item_time_feats': False,
    'share_item_seq_time_embeddings': False,
    'separate_missing_embeddings': False,
    'use_user_hour_int_feature': False,
    'user_hour_fid': 110,
    'user_hour_emb_dim': 16,
    'use_user_weekday_int_feature': False,
    'user_weekday_fid': 111,
    'user_weekday_emb_dim': 8,
    'use_binary_presence_user_int_features': False,
    'binary_presence_user_int_fids': '89,90,91',
    'ns_tokenizer_type': 'rankmixer',
    'user_ns_tokens': 0,
    'item_ns_tokens': 0,
    'num_cross_layers': 0,
    'cross_low_rank': 0,
    'cross_dropout': 0.1,
    'use_user_item_fusion_token': False,
    'use_mean_pool_output_tokens': False,
    'use_dense_norm': False,
    'dense_norm_clip': 3.0,
    'use_dense_group_projector': False,
    'user_dense_feature_specs': None,
    'user_dense_feature_dims': None,
    'item_dense_feature_dims': None,
    'log_user_dense_62_66': False,
    'use_residual_branch_scale': False,
    'residual_branch_scale_init': 1e-4,
    'use_seq_field_senet': False,
    'seq_field_senet_reduction': 4,
    'use_seq_field_dcn': False,
    'seq_field_dcn_layers': 2,
    'seq_field_dcn_low_rank': 0,
    'use_action_type_as_seq_bias': False,
    'use_query_seq_senet_pooling': False,
    'query_seq_senet_reduction': 4,
    'use_query_context_film_pooling': False,
    'use_query_seq_din_pooling': False,
    'query_seq_din_hidden_mult': 2,
    'use_mixer_seq_din_token': False,
    'mixer_seq_din_hidden_mult': 2,
    'mixer_seq_din_num_tokens': 1,
    'use_pre_transformer_seq_din_fusion': False,
    'pre_transformer_seq_din_hidden_mult': 2,
    'use_query_seq_din_full_sequence': False,
    'use_hstu_temporal_bias': False,
    'use_strong_time_residual': False,
    'time_residual_y_t_init': 0.05,
}

_FALLBACK_SEQ_MAX_LENS = 'seq_a:256,seq_b:256,seq_c:512,seq_d:512'
_FALLBACK_BATCH_SIZE = 256
_FALLBACK_NUM_WORKERS = 16
_FALLBACK_DIN_FULL_SEQ_MAX_LEN = 2048

# CLI flags that reshape grouped dense tokens / FiLM paths; they must match the
# checkpoint. (``use_weighted_user_int_embeddings`` alone does not change
# ``user_dense_proj`` width in this baseline — that matches ``baseline/model.py``.)
_SHAPE_SENSITIVE_USER_DENSE_KEYS = frozenset({
    'use_weighted_user_int_embeddings',
    'use_film_user_int_dense_fusion',
    'weighted_user_int_fids',
    'film_user_int_fids',
    'use_dense_group_projector',
    'use_user_sparse_dense_pair_residual',
    'pair_residual_fids',
})


# Hyperparameter keys used to build the model. Everything else in
# ``train_config.json`` is ignored when constructing ``PCVRHyFormer``.
_MODEL_CFG_KEYS = list(_FALLBACK_MODEL_CFG.keys())


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build ``feature_specs = [(vocab_size, offset, length), ...]`` in the
    order of ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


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


def build_user_int_dense_weight_specs(
    user_int_schema: FeatureSchema,
    user_dense_schema: FeatureSchema,
    weighted_fids: List[int],
) -> Dict[int, Tuple[int, int]]:
    """Map weighted user-int feature indices to aligned user-dense slices."""
    return build_user_int_dense_aligned_specs(
        user_int_schema,
        user_dense_schema,
        weighted_fids,
        label="Weighted",
    )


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


def _parse_seq_max_lens(sml_str: str) -> Dict[str, int]:
    """Parse a string like ``'seq_a:256,seq_b:256,...'`` into a dict."""
    seq_max_lens: Dict[str, int] = {}
    for pair in sml_str.split(','):
        k, v = pair.split(':')
        seq_max_lens[k.strip()] = int(v.strip())
    return seq_max_lens


def _parse_int_fids(value: Any) -> List[int]:
    """Parse comma-separated or list-valued fid config from train_config.json."""
    if value is None:
        return []
    if isinstance(value, str):
        return [int(fid.strip()) for fid in value.split(',') if fid.strip()]
    if isinstance(value, (list, tuple)):
        return [int(fid) for fid in value]
    return []


def load_train_config(model_dir: str) -> Dict[str, Any]:
    """Load ``train_config.json`` from the ckpt directory.

    Returns an empty dict (which triggers fallback resolution) if the file is
    not present.
    """
    train_config_path = os.path.join(model_dir, 'train_config.json')
    if os.path.exists(train_config_path):
        with open(train_config_path, 'r') as f:
            cfg = json.load(f)
        logging.info(f"Loaded train_config from {train_config_path}")
        return cfg
    logging.warning(
        f"train_config.json not found in {model_dir}, "
        f"falling back to hardcoded defaults. "
        f"Shape mismatch may occur if training used non-default hyperparameters.")
    return {}


def load_frequent_seq_id_maps(
    model_dir: str,
    train_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Load training-split frequent-id maps saved next to the checkpoint."""
    if not (
        train_config.get('use_frequent_hash_seq_embeddings', False)
        or train_config.get('use_tier3_frequent_hash_embeddings', False)
        or train_config.get('use_tier4_small_frequent_hash_embeddings', False)
    ):
        return {}

    map_name = train_config.get('frequent_id_maps_json', 'frequent_id_maps.json')
    candidates = []
    if map_name:
        candidates.append(
            map_name if os.path.isabs(map_name) else os.path.join(model_dir, map_name))
    candidates.append(os.path.join(model_dir, 'frequent_id_maps.json'))

    for path in candidates:
        if path and os.path.exists(path):
            with open(path, 'r') as f:
                maps = json.load(f)
            logging.info(f"Loaded frequent-id maps from {path}")
            return maps

    raise FileNotFoundError(
        "train_config enables frequent hash embeddings, but "
        f"no frequent_id_maps.json was found under {model_dir}")


def load_hashed_low_freq_id_maps(
    model_dir: str,
    train_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Load training-split low-frequency-id maps for hashed_embedding_fids.

    Returns an empty dict when the checkpoint doesn't ship one. We don't
    require the map (older checkpoints simply hash every id), so missing
    files are non-fatal.
    """
    map_name = train_config.get(
        'hashed_low_freq_id_maps_json', 'hashed_low_freq_id_maps.json')
    candidates = []
    if map_name:
        candidates.append(
            map_name if os.path.isabs(map_name) else os.path.join(model_dir, map_name))
    candidates.append(os.path.join(model_dir, 'hashed_low_freq_id_maps.json'))

    for path in candidates:
        if path and os.path.exists(path):
            with open(path, 'r') as f:
                maps = json.load(f)
            logging.info(f"Loaded hashed low-freq id maps from {path}")
            return maps

    return {}


def resolve_model_cfg(train_config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract model hyperparameters from ``train_config``; missing keys fall
    back to ``_FALLBACK_MODEL_CFG``.

    Special handling for ``num_time_buckets``: it is not exposed on the CLI
    as an independent hyperparameter; the bucket count is uniquely determined
    by the length of ``dataset.BUCKET_BOUNDARIES``. Resolution order:

      1) ``train_config`` contains ``num_time_buckets`` directly (legacy ckpt)
         -> use that value;
      2) ``train_config`` contains ``use_time_buckets`` (new-style training)
         -> derive from ``NUM_TIME_BUCKETS`` plus the optional missing bucket;
      3) neither is present -> fall back to ``_FALLBACK_MODEL_CFG[...]``.
    """
    cfg: Dict[str, Any] = {}
    for key in _MODEL_CFG_KEYS:
        if key == 'num_time_buckets':
            if 'num_time_buckets' in train_config:
                cfg[key] = train_config['num_time_buckets']
            elif 'use_time_buckets' in train_config:
                extra_missing_bucket = int(
                    bool(train_config.get('separate_missing_embeddings', False)))
                cfg[key] = (
                    NUM_TIME_BUCKETS + extra_missing_bucket
                    if train_config['use_time_buckets'] else 0
                )
            else:
                cfg[key] = _FALLBACK_MODEL_CFG[key]
                logging.warning(
                    f"train_config missing both 'num_time_buckets' and 'use_time_buckets', "
                    f"using fallback = {cfg[key]}")
            continue

        if key in train_config:
            cfg[key] = train_config[key]
        else:
            cfg[key] = _FALLBACK_MODEL_CFG[key]
            logging.warning(
                f"train_config missing '{key}', using fallback = {cfg[key]}")
    return cfg


def build_model(
    dataset: PCVRParquetDataset,
    model_cfg: Dict[str, Any],
    ns_groups_json: Optional[str] = None,
    frequent_seq_id_maps: Optional[Dict[str, Any]] = None,
    user_int_dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None,
    user_int_dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None,
    user_sparse_dense_pair_specs: Optional[List[Tuple[int, int, int, int, int]]] = None,
    device: str = 'cpu',
) -> PCVRHyFormer:
    """Construct a ``PCVRHyFormer`` from the dataset schema, an NS-groups JSON,
    and a resolved ``model_cfg`` dict.

    Args:
        dataset: a ``PCVRParquetDataset`` providing the feature schema.
        model_cfg: resolved model hyperparameters, typically the output of
            ``resolve_model_cfg``.
        ns_groups_json: path to the NS-groups JSON file, or ``None`` / empty
            string to disable it (each feature becomes its own singleton group).
        device: torch device.
    """
    use_user_hour_int_feature = bool(
        model_cfg.get('use_user_hour_int_feature', False)
    )
    user_hour_fid = int(model_cfg.get('user_hour_fid', 110))
    use_user_weekday_int_feature = bool(
        model_cfg.get('use_user_weekday_int_feature', False)
    )
    user_weekday_fid = int(model_cfg.get('user_weekday_fid', 111))

    # NS grouping. The JSON schema uses *fid* (feature id) values; convert
    # them to positional indices into ``user_int_schema.entries`` /
    # ``item_int_schema.entries`` so ``GroupNSTokenizer`` /
    # ``RankMixerNSTokenizer`` can index ``feature_specs`` directly. This is
    # the same conversion ``train.py`` performs when loading the JSON; doing
    # it here keeps infer.py symmetric with training.
    user_ns_groups: List[List[int]]
    item_ns_groups: List[List[int]]
    if ns_groups_json and os.path.exists(ns_groups_json):
        logging.info(f"Loading NS groups from {ns_groups_json}")
        with open(ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
        }
        item_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)
        }
        try:
            missing_user_fids = sorted({
                f for fids in ns_groups_cfg['user_ns_groups'].values()
                for f in fids if f not in user_fid_to_idx
            })
            if missing_user_fids:
                logging.info(
                    "Ignoring NS group user fids absent from runtime schema: "
                    f"{missing_user_fids}")
            user_ns_groups = [
                [user_fid_to_idx[f] for f in fids if f in user_fid_to_idx]
                for fids in ns_groups_cfg['user_ns_groups'].values()
            ]
            user_ns_groups = [g for g in user_ns_groups if g]
            item_ns_groups = [
                [item_fid_to_idx[f] for f in fids]
                for fids in ns_groups_cfg['item_ns_groups'].values()
            ]
        except KeyError as exc:
            raise KeyError(
                f"NS-groups JSON references fid {exc.args[0]} which is not "
                f"present in the checkpoint's schema.json. The ns_groups.json "
                f"and schema.json must come from the same training run."
            ) from exc
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]

    user_fid_to_idx = {
        fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
    }
    user_hour_idx: Optional[int] = None
    user_weekday_idx: Optional[int] = None
    if use_user_hour_int_feature:
        user_hour_idx = user_fid_to_idx.get(user_hour_fid)
        if user_hour_idx is None:
            raise ValueError(
                f"user_hour_fid={user_hour_fid} missing from runtime user_int schema")
    if use_user_weekday_int_feature:
        user_weekday_idx = user_fid_to_idx.get(user_weekday_fid)
        if user_weekday_idx is None:
            raise ValueError(
                f"user_weekday_fid={user_weekday_fid} missing from runtime user_int schema")
    if user_hour_idx is not None and user_weekday_idx is not None:
        already_present = any(
            user_hour_idx in group or user_weekday_idx in group
            for group in user_ns_groups
        )
        if not already_present:
            user_ns_groups.append([user_hour_idx, user_weekday_idx])
            logging.info(
                "Added merged user NS group for runtime user-hour+weekday: "
                f"fids=({user_hour_fid}, {user_weekday_fid}), "
                f"indices=({user_hour_idx}, {user_weekday_idx})")
    elif user_hour_idx is not None:
        if not any(user_hour_idx in group for group in user_ns_groups):
            user_ns_groups.append([user_hour_idx])
            logging.info(
                "Added singleton user NS group for runtime user-hour feature: "
                f"fid={user_hour_fid}, idx={user_hour_idx}")
    elif user_weekday_idx is not None:
        if not any(user_weekday_idx in group for group in user_ns_groups):
            user_ns_groups.append([user_weekday_idx])
            logging.info(
                "Added singleton user NS group for runtime user-weekday feature: "
                f"fid={user_weekday_fid}, idx={user_weekday_idx}")

    # Feature specs.
    user_int_feature_specs = build_feature_specs(
        dataset.user_int_schema, dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        dataset.item_int_schema, dataset.item_int_vocab_sizes)

    # Older train_config.json files store only CLI args, while training passes
    # dense feature group lengths from schema when constructing the model.
    model_cfg = dict(model_cfg)
    use_user_hour_int_feature = bool(
        model_cfg.pop('use_user_hour_int_feature', False)
    )
    user_hour_fid = int(model_cfg.pop('user_hour_fid', 110))
    user_hour_emb_dim = int(model_cfg.pop('user_hour_emb_dim', 16))
    use_user_weekday_int_feature = bool(
        model_cfg.pop('use_user_weekday_int_feature', False)
    )
    user_weekday_fid = int(model_cfg.pop('user_weekday_fid', 111))
    user_weekday_emb_dim = int(model_cfg.pop('user_weekday_emb_dim', 8))
    user_int_emb_dim_overrides: Dict[int, int] = {}
    if use_user_hour_int_feature:
        if user_hour_emb_dim <= 0:
            raise ValueError("user_hour_emb_dim must be > 0")
        user_int_emb_dim_overrides[user_hour_fid] = user_hour_emb_dim
    if use_user_weekday_int_feature:
        if user_weekday_emb_dim <= 0:
            raise ValueError("user_weekday_emb_dim must be > 0")
        user_int_emb_dim_overrides[user_weekday_fid] = user_weekday_emb_dim
    if user_int_emb_dim_overrides:
        model_cfg['user_int_emb_dim_overrides'] = user_int_emb_dim_overrides
    if model_cfg.get('user_dense_feature_dims') is None:
        model_cfg['user_dense_feature_dims'] = [
            length for _, _, length in dataset.user_dense_schema.entries
        ]
    if model_cfg.get('item_dense_feature_dims') is None:
        model_cfg['item_dense_feature_dims'] = [
            length for _, _, length in dataset.item_dense_schema.entries
        ]
    if model_cfg.get('user_dense_feature_specs') is None:
        model_cfg['user_dense_feature_specs'] = dataset.user_dense_schema.entries
    use_binary_presence = bool(
        model_cfg.pop('use_binary_presence_user_int_features', False)
    )
    binary_presence_fids = _parse_int_fids(
        model_cfg.pop('binary_presence_user_int_fids', '89,90,91')
    )
    if use_binary_presence:
        user_fid_to_idx = {
            fid: idx for idx, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
        }
        missing_binary_presence_fids = [
            fid for fid in binary_presence_fids if fid not in user_fid_to_idx
        ]
        if missing_binary_presence_fids:
            logging.warning(
                "Binary-presence user_int fids not found; skipping: "
                f"{missing_binary_presence_fids}")
        model_cfg['binary_presence_user_int_indices'] = [
            user_fid_to_idx[fid]
            for fid in binary_presence_fids
            if fid in user_fid_to_idx
        ]

    logging.info(f"Building PCVRHyFormer with cfg: {model_cfg}")
    model = PCVRHyFormer(
        user_int_feature_specs=user_int_feature_specs,
        item_int_feature_specs=item_int_feature_specs,
        user_dense_dim=dataset.user_dense_schema.total_dim,
        item_dense_dim=dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=dataset.seq_domain_vocab_sizes,
        user_int_feature_ids=dataset.user_int_schema.feature_ids,
        item_int_feature_ids=dataset.item_int_schema.feature_ids,
        seq_feature_ids=dataset.sideinfo_fids,
        frequent_seq_id_maps=frequent_seq_id_maps,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        user_int_dense_weight_specs=user_int_dense_weight_specs,
        user_int_dense_film_specs=user_int_dense_film_specs,
        user_sparse_dense_pair_specs=user_sparse_dense_pair_specs,
        **model_cfg,
    ).to(device)

    return model


def load_model_state_strict(
    model: nn.Module,
    ckpt_path: str,
    device: str,
) -> None:
    """Strictly load ``state_dict``; any missing/unexpected key fails fast
    with a diagnostic message.
    """
    state_dict = torch.load(ckpt_path, map_location=device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        logging.error(
            "Failed to load state_dict in strict mode. This usually means the "
            "model constructed by build_model does NOT match the checkpoint. "
            "Check that train_config.json in the ckpt dir is present and matches "
            "the training hyperparameters.")
        raise e


def get_ckpt_path(model_dir: Optional[str] = None) -> Optional[str]:
    """Locate the first ``*.pt`` file inside the checkpoint directory.

    Uses ``model_dir`` when provided, otherwise ``$MODEL_OUTPUT_PATH``.
    """
    ckpt_path = model_dir or os.environ.get("MODEL_OUTPUT_PATH")
    if not ckpt_path:
        return None
    for item in os.listdir(ckpt_path):
        if item.endswith(".pt"):
            return os.path.join(ckpt_path, item)
    return None


def _batch_to_model_input(
    batch: Dict[str, Any],
    device: str,
) -> ModelInput:
    """Convert a batch dict to ``ModelInput``, handling dynamic seq domains."""
    device_batch: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            device_batch[k] = v.to(device, non_blocking=True)
        else:
            device_batch[k] = v

    seq_domains = device_batch['_seq_domains']
    seq_data: Dict[str, torch.Tensor] = {}
    seq_lens: Dict[str, torch.Tensor] = {}
    seq_time_buckets: Dict[str, torch.Tensor] = {}
    seq_timestamps: Dict[str, torch.Tensor] = {}
    din_seq_data: Dict[str, torch.Tensor] = {}
    din_seq_lens: Dict[str, torch.Tensor] = {}
    din_seq_time_buckets: Dict[str, torch.Tensor] = {}
    din_seq_timestamps: Dict[str, torch.Tensor] = {}
    for domain in seq_domains:
        seq_data[domain] = device_batch[domain]
        seq_lens[domain] = device_batch[f'{domain}_len']
        B, _, L = device_batch[domain].shape
        seq_time_buckets[domain] = device_batch.get(
            f'{domain}_time_bucket',
            torch.zeros(B, L, dtype=torch.long, device=device))
        seq_timestamps[domain] = device_batch.get(
            f'{domain}_timestamp',
            torch.zeros(B, L, dtype=torch.long, device=device))
        din_key = f'{domain}_din_full'
        if din_key in device_batch:
            din_seq_data[domain] = device_batch[din_key]
            din_seq_lens[domain] = device_batch[f'{domain}_din_full_len']
            _, _, din_l = device_batch[din_key].shape
            din_seq_time_buckets[domain] = device_batch.get(
                f'{domain}_din_full_time_bucket',
                torch.zeros(B, din_l, dtype=torch.long, device=device))
            din_seq_timestamps[domain] = device_batch.get(
                f'{domain}_din_full_timestamp',
                torch.zeros(B, din_l, dtype=torch.long, device=device))

    return ModelInput(
        user_int_feats=device_batch['user_int_feats'],
        item_int_feats=device_batch['item_int_feats'],
        user_dense_feats=device_batch['user_dense_feats'],
        item_dense_feats=device_batch['item_dense_feats'],
        item_timestamps=device_batch.get(
            'timestamp',
            torch.zeros(
                device_batch['item_int_feats'].shape[0],
                dtype=torch.long,
                device=device)),
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_time_buckets,
        seq_timestamps=seq_timestamps,
        din_seq_data=din_seq_data or None,
        din_seq_lens=din_seq_lens or None,
        din_seq_time_buckets=din_seq_time_buckets or None,
        din_seq_timestamps=din_seq_timestamps or None,
    )


def _batch_timestamp_range(batch: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    timestamps = batch.get('timestamp')
    if not isinstance(timestamps, torch.Tensor) or timestamps.numel() == 0:
        return None
    valid_timestamps = timestamps[timestamps > 0]
    if valid_timestamps.numel() == 0:
        return None
    return int(valid_timestamps.min().item()), int(valid_timestamps.max().item())


def _merge_timestamp_range(
    old_range: Optional[Tuple[int, int]],
    new_range: Optional[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    if new_range is None:
        return old_range
    if old_range is None:
        return new_range
    return min(old_range[0], new_range[0]), max(old_range[1], new_range[1])


def _format_timestamp(timestamp: int) -> str:
    local_ts = int(timestamp) + TZ_OFFSET_SEC
    day = local_ts // 86400
    hour = (local_ts % 86400) // 3600
    return f"{day} day- {hour}h"


def _format_timestamp_range(
    timestamp_range: Optional[Tuple[int, int]],
) -> List[str]:
    if timestamp_range is None:
        return []
    return [
        _format_timestamp(timestamp_range[0]),
        _format_timestamp(timestamp_range[1]),
    ]


def _merge_day_counts_from_batch(
    day_counts: Dict[int, int],
    batch: Dict[str, Any],
) -> None:
    timestamps = batch.get('timestamp')
    if not isinstance(timestamps, torch.Tensor) or timestamps.numel() == 0:
        return
    valid_timestamps = timestamps[timestamps > 0]
    if valid_timestamps.numel() == 0:
        return

    days = torch.div(
        valid_timestamps + TZ_OFFSET_SEC, 86400, rounding_mode='floor')
    unique_days, counts = torch.unique(days, sorted=True, return_counts=True)
    for day, count in zip(unique_days.tolist(), counts.tolist()):
        day_counts[int(day)] = day_counts.get(int(day), 0) + int(count)


def _format_day_counts(day_counts: Dict[int, int]) -> List[str]:
    return [
        f"{day} day: {count}"
        for day, count in sorted(day_counts.items())
    ]


def _build_infer_arg_parser() -> argparse.ArgumentParser:
    """CLI flags aligned with ``baseline/train.py`` for shared ``run.sh`` fragments.

    Path variables default to env vars; structural flags use ``argparse.SUPPRESS``
    so omitted options keep ``train_config.json`` values. Training-only options
    such as ``--sparse_lr`` are accepted and ignored so the same argument list
    can be appended after ``"$@"``.
    """
    parser = argparse.ArgumentParser(
        description='PCVRHyFormer inference (Parquet). '
                    'Paths: env MODEL_OUTPUT_PATH / EVAL_DATA_PATH / EVAL_RESULT_PATH '
                    'or the --*_path flags below.',
    )
    parser.add_argument(
        '--model_output_path', type=str, default=None,
        help='Checkpoint directory (overrides env MODEL_OUTPUT_PATH)')
    parser.add_argument(
        '--eval_data_path', type=str, default=None,
        help='Test data directory (overrides env EVAL_DATA_PATH)')
    parser.add_argument(
        '--eval_result_path', type=str, default=None,
        help='Directory for predictions.json (overrides env EVAL_RESULT_PATH)')

    parser.add_argument(
        '--ns_tokenizer_type', type=str, default=argparse.SUPPRESS,
        choices=['group', 'rankmixer'])
    parser.add_argument('--user_ns_tokens', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--item_ns_tokens', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--num_queries', type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        '--ns_groups_json', type=str, default=argparse.SUPPRESS,
        help='NS groups JSON path; empty string forces per-feature singleton groups')
    parser.add_argument('--emb_skip_threshold', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--num_workers', type=int, default=argparse.SUPPRESS)
    parser.add_argument(
        '--use_seq_time_feats', dest='use_seq_time_feats',
        action='store_true', default=argparse.SUPPRESS)
    parser.add_argument(
        '--no_seq_time_feats', dest='use_seq_time_feats',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--use_rank_mixer_unshared_ffn', dest='use_rank_mixer_unshared_ffn',
        action='store_true', default=argparse.SUPPRESS)
    parser.add_argument(
        '--no_rank_mixer_unshared_ffn', dest='use_rank_mixer_unshared_ffn',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--log_user_dense_62_66', dest='log_user_dense_62_66',
        action='store_true', default=argparse.SUPPRESS)
    parser.add_argument(
        '--no_log_user_dense_62_66', dest='log_user_dense_62_66',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--use_weighted_user_int_embeddings', dest='use_weighted_user_int_embeddings',
        action='store_true', default=argparse.SUPPRESS)
    parser.add_argument(
        '--no_weighted_user_int_embeddings', dest='use_weighted_user_int_embeddings',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--weighted_user_int_fids', type=str, default=argparse.SUPPRESS,
        help='Comma-separated user_int fids (same semantics as train.py)')
    parser.add_argument(
        '--use_user_sparse_dense_pair_residual',
        dest='use_user_sparse_dense_pair_residual',
        action='store_true', default=argparse.SUPPRESS)
    parser.add_argument(
        '--no_user_sparse_dense_pair_residual',
        dest='use_user_sparse_dense_pair_residual',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--pair_residual_fids', type=str, default=argparse.SUPPRESS,
        help='Comma-separated user fids for sparse-dense pair residual')
    parser.add_argument(
        '--hashed_embedding_fids', type=int, nargs='*', default=argparse.SUPPRESS,
        help='Explicit list of feature IDs forced to use hashed Embedding '
             '(same semantics as train.py)')
    parser.add_argument(
        '--num_cross_layers', type=int, default=argparse.SUPPRESS,
        help='Number of DCN-v2 cross layers applied to NS tokens')
    parser.add_argument(
        '--cross_low_rank', type=int, default=argparse.SUPPRESS,
        help='Low-rank factorization rank for DCN-v2 cross layer W')
    parser.add_argument(
        '--cross_dropout', type=float, default=argparse.SUPPRESS,
        help='Dropout rate inside DCN-v2 cross layers')
    parser.add_argument(
        '--use_user_item_fusion_token',
        dest='use_user_item_fusion_token',
        action='store_true', default=argparse.SUPPRESS,
        help='Append one user+item fusion token that only participates in '
             'the token mixer')
    parser.add_argument(
        '--no_user_item_fusion_token',
        dest='use_user_item_fusion_token',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--use_action_type_as_seq_bias',
        dest='use_action_type_as_seq_bias',
        action='store_true', default=argparse.SUPPRESS,
        help='Route action-type fids (40/68/28/17) out of the seq feature '
             'concatenation; each is projected to d_model and added onto the '
             'seq token embedding.')
    parser.add_argument(
        '--no_action_type_as_seq_bias',
        dest='use_action_type_as_seq_bias',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--use_pre_transformer_seq_din_fusion',
        dest='use_pre_transformer_seq_din_fusion',
        action='store_true', default=argparse.SUPPRESS,
        help='DIN-pool each sequence before the block sequence encoder with '
             'item context, then gate-fuse the interest vector with '
             'cross-attended query tokens')
    parser.add_argument(
        '--no_pre_transformer_seq_din_fusion',
        dest='use_pre_transformer_seq_din_fusion',
        action='store_false', default=argparse.SUPPRESS)
    parser.add_argument(
        '--pre_transformer_seq_din_hidden_mult',
        type=int, default=argparse.SUPPRESS,
        help='Pre-transformer DIN fusion MLP hidden multiplier relative to d_model')

    parser.add_argument(
        '--sparse_lr', type=float, default=argparse.SUPPRESS,
        help='Ignored at inference; accepted for compatibility with train.py')
    parser.add_argument(
        '--force_infer_train_config_overrides',
        action='store_true',
        default=False,
        help='Apply all parsed CLI flags into train_config.json values, including '
             'user-dense / FiLM / grouped-projector switches (default: skip those '
             'so a shared train.sh snippet cannot break checkpoint shape).')
    return parser


def _apply_infer_cli_overrides(
    train_config: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Merge parsed CLI overrides into ``train_config`` (in place)."""
    skip = {
        'model_output_path', 'eval_data_path', 'eval_result_path',
        'sparse_lr',  # training-only; swallow for shared shell snippets
        'force_infer_train_config_overrides',
    }
    applied = []
    force = bool(getattr(args, 'force_infer_train_config_overrides', False))
    ignored_shape_sensitive: List[str] = []
    for key, value in vars(args).items():
        if key in skip:
            continue
        if (
            not force
            and key in _SHAPE_SENSITIVE_USER_DENSE_KEYS
        ):
            ignored_shape_sensitive.append(key)
            continue
        train_config[key] = value
        applied.append(key)
    if ignored_shape_sensitive:
        logging.info(
            'Ignoring inference CLI overrides for user-dense-shaped keys %s; '
            'using checkpoint train_config.json. Pass '
            '--force_infer_train_config_overrides to apply them.',
            sorted(set(ignored_shape_sensitive)))
    if applied:
        logging.info(
            'Inference CLI overrides applied to train_config: %s',
            sorted(applied))


def main() -> None:
    parser = _build_infer_arg_parser()
    args, unknown_argv = parser.parse_known_args()
    if unknown_argv:
        logging.warning(
            'Ignoring CLI args not defined for inference (train-only or typo): %s',
            unknown_argv)

    model_dir = args.model_output_path or os.environ.get('MODEL_OUTPUT_PATH')
    data_dir = args.eval_data_path or os.environ.get('EVAL_DATA_PATH')
    result_dir = args.eval_result_path or os.environ.get('EVAL_RESULT_PATH')

    if not model_dir:
        raise ValueError(
            'Checkpoint directory missing: set MODEL_OUTPUT_PATH or --model_output_path')
    if not data_dir:
        raise ValueError(
            'Eval data directory missing: set EVAL_DATA_PATH or --eval_data_path')
    if not result_dir:
        raise ValueError(
            'Result directory missing: set EVAL_RESULT_PATH or --eval_result_path')

    os.makedirs(result_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # ---- Schema: prefer the one from model_dir (to exactly match training);
    #      fall back to the one in data_dir if missing. ----
    schema_path = os.path.join(model_dir, 'schema.json')
    if not os.path.exists(schema_path):
        schema_path = os.path.join(data_dir, 'schema.json')
    logging.info(f"Using schema: {schema_path}")

    # ---- Load train_config.json (single source of truth for all hyperparams) ----
    train_config = load_train_config(model_dir)
    _apply_infer_cli_overrides(train_config, args)
    frequent_seq_id_maps = load_frequent_seq_id_maps(model_dir, train_config)
    hashed_low_freq_id_maps = load_hashed_low_freq_id_maps(model_dir, train_config)

    # ---- Parse seq_max_lens ----
    sml_str = train_config.get('seq_max_lens', _FALLBACK_SEQ_MAX_LENS)
    seq_max_lens = _parse_seq_max_lens(sml_str)
    logging.info(f"seq_max_lens: {seq_max_lens}")

    drop_user_int_fids = _parse_int_fids(train_config.get('drop_user_int_fids', ''))
    logging.info(f"drop_user_int_fids: {drop_user_int_fids}")
    use_user_hour_int_feature = bool(
        train_config.get('use_user_hour_int_feature', False)
    )
    user_hour_fid = int(train_config.get('user_hour_fid', 110))
    use_user_weekday_int_feature = bool(
        train_config.get('use_user_weekday_int_feature', False)
    )
    user_weekday_fid = int(train_config.get('user_weekday_fid', 111))
    logging.info(
        "use_user_hour_int_feature=%s, user_hour_fid=%s, "
        "use_user_weekday_int_feature=%s, user_weekday_fid=%s",
        use_user_hour_int_feature,
        user_hour_fid,
        use_user_weekday_int_feature,
        user_weekday_fid,
    )

    # ---- Data loading: reuse batch_size / num_workers from training config ----
    batch_size = int(train_config.get('batch_size', _FALLBACK_BATCH_SIZE))
    num_workers = int(train_config.get('num_workers', _FALLBACK_NUM_WORKERS))
    return_din_full_seq = bool(
        train_config.get('use_query_seq_din_full_sequence', False)
    )
    din_full_seq_max_len = int(train_config.get(
        'query_seq_din_full_seq_max_len',
        _FALLBACK_DIN_FULL_SEQ_MAX_LEN,
    ))

    test_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        is_training=False,
        drop_user_int_fids=drop_user_int_fids,
        separate_missing_embeddings=bool(
            train_config.get('separate_missing_embeddings', False)),
        use_user_hour_int_feature=use_user_hour_int_feature,
        user_hour_fid=user_hour_fid,
        use_user_weekday_int_feature=use_user_weekday_int_feature,
        user_weekday_fid=user_weekday_fid,
        return_din_full_seq=return_din_full_seq,
        din_full_seq_max_len=din_full_seq_max_len,
    )
    total_test_samples = test_dataset.num_rows
    logging.info(f"Total test samples: {total_test_samples}")

    # ---- Build model: every structural hyperparameter is resolved from train_config ----
    model_cfg = resolve_model_cfg(train_config)
    if hashed_low_freq_id_maps:
        model_cfg['hashed_low_freq_id_maps'] = hashed_low_freq_id_maps
    user_int_dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None
    user_int_dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None
    if (
        train_config.get('use_weighted_user_int_embeddings', False)
        and train_config.get('use_film_user_int_dense_fusion', False)
    ):
        raise ValueError(
            "use_weighted_user_int_embeddings and "
            "use_film_user_int_dense_fusion are mutually exclusive")
    if train_config.get('use_weighted_user_int_embeddings', False):
        weighted_fids = _parse_int_fids(
            train_config.get('weighted_user_int_fids', '62,63,64,65,66'))
        user_int_dense_weight_specs = build_user_int_dense_weight_specs(
            test_dataset.user_int_schema,
            test_dataset.user_dense_schema,
            weighted_fids,
        )
        logging.info(
            "Weighted user-int embedding pooling enabled for "
            f"{len(user_int_dense_weight_specs)} fids: {weighted_fids}")
    if train_config.get('use_film_user_int_dense_fusion', False):
        film_fids = _parse_int_fids(
            train_config.get('film_user_int_fids', '62,63,64,65,66'))
        user_int_dense_film_specs = build_user_int_dense_aligned_specs(
            test_dataset.user_int_schema,
            test_dataset.user_dense_schema,
            film_fids,
            label="FiLM",
        )
        logging.info(
            "FiLM user-int dense fusion enabled for "
            f"{len(user_int_dense_film_specs)} fids: {film_fids}")

    user_sparse_dense_pair_specs: Optional[List[Tuple[int, int, int, int, int]]] = None
    if train_config.get('use_user_sparse_dense_pair_residual', False):
        pair_fids = _parse_int_fids(
            train_config.get('pair_residual_fids', '62,63,64,65,66'))
        user_sparse_dense_pair_specs = build_user_sparse_dense_pair_specs(
            test_dataset.user_int_schema,
            test_dataset.user_dense_schema,
            test_dataset.user_int_vocab_sizes,
            pair_fids,
        )
        logging.info(
            "User sparse-dense pair residual enabled for "
            f"{len(user_sparse_dense_pair_specs)} fids: {pair_fids}")

    # ns_groups_json also comes from training config (e.g. run.sh may have
    # passed an empty string to disable it). When trainer.py has copied the
    # JSON into the ckpt dir, train_config records just the basename, so try
    # resolving against ``model_dir`` first before honoring the raw (possibly
    # absolute) path as a fallback.
    ns_groups_json = train_config.get('ns_groups_json', None)
    if ns_groups_json:
        local_candidate = os.path.join(model_dir, os.path.basename(ns_groups_json))
        if os.path.exists(local_candidate):
            ns_groups_json = local_candidate

    model = build_model(
        test_dataset,
        model_cfg=model_cfg,
        ns_groups_json=ns_groups_json,
        frequent_seq_id_maps=frequent_seq_id_maps,
        user_int_dense_weight_specs=user_int_dense_weight_specs,
        user_int_dense_film_specs=user_int_dense_film_specs,
        user_sparse_dense_pair_specs=user_sparse_dense_pair_specs,
        device=device,
    )

    # ---- Strictly load weights ----
    ckpt_path = get_ckpt_path(model_dir)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"No *.pt file found under MODEL_OUTPUT_PATH={model_dir!r}. "
            f"The directory contains: {os.listdir(model_dir) if model_dir and os.path.isdir(model_dir) else 'N/A'}. "
            "This typically means the training job wrote only the sidecar "
            "files (schema.json / train_config.json) for this step but did "
            "not persist model.pt — a symptom of a race between "
            "_remove_old_best_dirs and EarlyStopping.save_checkpoint."
        )
    logging.info(f"Loading checkpoint from {ckpt_path}")
    load_model_state_strict(model, ckpt_path, device)
    model.eval()
    logging.info("Model loaded successfully")

    loader_kwargs: Dict[str, Any] = dict(
        batch_size=None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    if num_workers > 0:
        loader_kwargs['prefetch_factor'] = 2
    test_loader = DataLoader(test_dataset, **loader_kwargs)

    all_probs = []
    all_user_ids = []
    infer_timestamp_range: Optional[Tuple[int, int]] = None
    infer_day_counts: Dict[int, int] = {}
    logging.info("Starting inference...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            infer_timestamp_range = _merge_timestamp_range(
                infer_timestamp_range,
                _batch_timestamp_range(batch),
            )
            _merge_day_counts_from_batch(infer_day_counts, batch)

            model_input = _batch_to_model_input(batch, device)
            user_ids = batch.get('user_id', [])

            logits, _ = model.predict(model_input)
            logits = logits.squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_user_ids.extend(user_ids)

            if (batch_idx + 1) % 100 == 0:
                logging.info(f"  Processed {(batch_idx + 1) * batch_size} samples")

    logging.info(f"Inference complete: {len(all_probs)} predictions")
    logging.info(
        "Inference dataset timestamp range: "
        f"{_format_timestamp_range(infer_timestamp_range)}"
    )
    logging.info(
        "Inference dataset day counts: "
        f"{_format_day_counts(infer_day_counts)}"
    )

    predictions = {
        "predictions": dict(zip(all_user_ids, all_probs)),
    }

    # ---- Save predictions.json ----
    output_path = os.path.join(result_dir, 'predictions.json')
    with open(output_path, 'w') as f:
        json.dump(predictions, f)
    logging.info(f"Saved {len(all_probs)} predictions to {output_path}")


if __name__ == "__main__":
    main()
