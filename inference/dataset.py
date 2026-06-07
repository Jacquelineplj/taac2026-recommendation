"""PCVR Parquet dataset module (performance-tuned).

Reads raw multi-column Parquet directly and obtains feature metadata from
``schema.json``.

Optimizations:
- Pre-allocated numpy buffers to eliminate ``np.zeros`` + ``np.stack`` overhead.
- Fused padding loop over sequence domains that writes directly into a 3D buffer.
- Pre-computed column-index lookup to avoid per-row string lookups.
- ``file_system`` tensor-sharing strategy to work around ``/dev/shm`` exhaustion
  when using many DataLoader workers.
"""

import os
import logging
import random
import json
import gc

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.multiprocessing
from torch.utils.data import IterableDataset, DataLoader
from typing import Any, Dict, Iterator, List, Optional, Tuple

# numpy.typing is available since numpy >= 1.20; on older numpy fall back to a
# no-op shim so that forward-referenced annotations like ``npt.NDArray[np.int64]``
# keep working as plain strings without raising at import time.
try:
    import numpy.typing as npt  # noqa: F401
except ImportError:  # pragma: no cover
    class _NptFallback:  # type: ignore[no-redef]
        NDArray = Any

    npt = _NptFallback()  # type: ignore[assignment]


# Bucketize day/hour in Beijing time (UTC+8) — competition data is logged in CST.
TZ_OFFSET_SEC = 8 * 3600


# ─────────────────────────── Feature Schema ──────────────────────────────────


class FeatureSchema:
    """Records ``(feature_id, offset, length)`` for each feature so downstream
    code can locate the segment of the flattened tensor that belongs to a
    specific feature id.

    For int features:
      - int_value: length = 1
      - int_array: length = array length
      - int_array_and_float_array: int part length
    For dense features:
      - float_value: length = 1
      - float_array: length = array length
      - int_array_and_float_array: float part length
    """

    def __init__(self) -> None:
        # Ordered list of (feature_id, offset, length).
        self.entries: List[Tuple[int, int, int]] = []
        self.total_dim: int = 0
        # Quick lookup from fid to its (offset, length).
        self._fid_to_entry: Dict[int, Tuple[int, int]] = {}

    def add(self, feature_id: int, length: int) -> None:
        """Append a feature to the schema."""
        offset = self.total_dim
        self.entries.append((feature_id, offset, length))
        self._fid_to_entry[feature_id] = (offset, length)
        self.total_dim += length

    def get_offset_length(self, feature_id: int) -> Tuple[int, int]:
        """Get ``(offset, length)`` for a feature_id."""
        return self._fid_to_entry[feature_id]

    @property
    def feature_ids(self) -> List[int]:
        """Return all feature_ids in their insertion order."""
        return [fid for fid, _, _ in self.entries]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a plain dict (for JSON dumping)."""
        return {
            'entries': self.entries,
            'total_dim': self.total_dim,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FeatureSchema':
        """Reconstruct a :class:`FeatureSchema` from its dict form."""
        schema = cls()
        for fid, offset, length in d['entries']:
            schema.entries.append((fid, offset, length))
            schema._fid_to_entry[fid] = (offset, length)
        schema.total_dim = d['total_dim']
        return schema

    def __repr__(self) -> str:
        lines = [f"FeatureSchema(total_dim={self.total_dim}, features=["]
        for fid, offset, length in self.entries:
            lines.append(f"  fid={fid}: offset={offset}, length={length}")
        lines.append("])")
        return "\n".join(lines)

# Use filesystem-based tensor sharing (instead of /dev/shm) to avoid running
# out of shared memory when many DataLoader workers are active.
torch.multiprocessing.set_sharing_strategy('file_system')

# Time-delta bucket boundaries (64 edges -> 65 buckets: 0=padding, 1..64).
BUCKET_BOUNDARIES = np.array([
    5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60,
    120, 180, 240, 300, 360, 420, 480, 540, 600,
    900, 1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300, 3600,
    5400, 7200, 9000, 10800, 12600, 14400, 16200, 18000, 19800, 21600,
    32400, 43200, 54000, 64800, 75600, 86400,
    172800, 259200, 345600, 432000, 518400, 604800,
    1123200, 1641600, 2160000, 2592000,
    4320000, 6048000, 7776000,
    11664000, 15552000,
    31536000,
], dtype=np.int64)

# Total number of time-bucket embedding slots (= number of boundaries + 1, with
# padding=0 included).
#
# This constant is uniquely determined by the length of BUCKET_BOUNDARIES; on
# the model side, ``nn.Embedding(num_embeddings=NUM_TIME_BUCKETS)`` must match
# this value exactly, otherwise an IndexError may be raised at runtime.
#
# That is why ``train.py`` / ``infer.py`` only expose the boolean flag
# ``--use_time_buckets`` and derive the concrete bucket count from here.
NUM_TIME_BUCKETS = len(BUCKET_BOUNDARIES) + 1
USER_HOUR_INT_VOCAB_SIZE = 24
USER_WEEKDAY_INT_VOCAB_SIZE = 8

# Fixed row-level chronological split boundary derived from the 90/10 split:
# valid_start_timestamp=1774220924 for valid_ratio=0.1.
ROW_LEVEL_CHRONOLOGICAL_SPLIT_TIMESTAMP = 1774220924


def _scatter_list_to_padded(
    offsets: "npt.NDArray",
    values: "npt.NDArray",
    B: int,
    max_len: int,
    dtype: np.dtype,
) -> Tuple["npt.NDArray", "npt.NDArray[np.int64]"]:
    """Vectorized scatter from Arrow ListArray flat storage into a padded 2D array.

    Given ``offsets`` (length >= B+1) and a flat ``values`` array, produces a
    ``(B, max_len)`` padded array where row *i* contains
    ``values[offsets[i] : offsets[i] + min(offsets[i+1]-offsets[i], max_len)]``.

    Returns:
        ``(padded, lengths)`` — *padded* has shape ``(B, max_len)`` with the
        given ``dtype``; *lengths* has shape ``(B,)`` with dtype ``int64``.
    """
    raw_lens = (offsets[1:B + 1] - offsets[:B]).astype(np.intp)
    use_lens = np.minimum(raw_lens, max_len)
    use_lens[use_lens < 0] = 0
    total = int(use_lens.sum())

    padded = np.zeros((B, max_len), dtype=dtype)
    lengths = use_lens.astype(np.int64)

    if total > 0:
        row_idx = np.repeat(np.arange(B, dtype=np.intp), use_lens)
        cumlen = np.cumsum(use_lens)
        col_idx = np.arange(total, dtype=np.intp) - np.repeat(cumlen - use_lens, use_lens)
        val_idx = np.repeat(offsets[:B].astype(np.intp), use_lens) + col_idx
        padded[row_idx, col_idx] = values[val_idx]

    return padded, lengths


class PCVRParquetDataset(IterableDataset):
    """PCVR dataset that reads raw multi-column Parquet directly.

    - int features: scalar or list (multi-hot); values <= 0 are mapped to 0 (padding).
    - dense features: ``list<float>``, variable-length padded up to ``max_dim``.
    - sequence features: ``list<int64>``, grouped by domain; includes side-info
      columns and an optional timestamp column (used for time-bucketing).
    - label: mapped from ``label_type == 2``.
    """

    def __init__(
        self,
        parquet_path: str,
        schema_path: str,
        batch_size: int = 256,
        seq_max_lens: Optional[Dict[str, int]] = None,
        shuffle: bool = True,
        buffer_batches: int = 20,
        row_group_range: Optional[Tuple[int, int]] = None,
        row_groups: Optional[List[Tuple[str, int, int]]] = None,
        clip_vocab: bool = True,
        is_training: bool = True,
        drop_user_int_fids: Optional[List[int]] = None,
        return_din_full_seq: bool = False,
        din_full_seq_max_len: int = 1024,
        positive_enriched_sampling: bool = False,
        target_pos_ratio: float = 0.2,
        timestamp_split: Optional[int] = None,
        timestamp_filter: Optional[str] = None,
        separate_missing_embeddings: bool = False,
        use_user_hour_int_feature: bool = False,
        user_hour_fid: int = 110,
        use_user_weekday_int_feature: bool = False,
        user_weekday_fid: int = 111,
    ) -> None:
        """
        Args:
            parquet_path: either a directory containing ``*.parquet`` files or
                a single parquet file path.
            schema_path: path of the schema JSON describing feature layouts.
            batch_size: fixed batch size used for the pre-allocated buffers.
            seq_max_lens: optional per-domain override of sequence truncation,
                e.g. ``{'seq_d': 256}``. Domains not listed fall back to the
                schema default of 256.
            shuffle: whether to shuffle within a ``buffer_batches``-sized window.
            buffer_batches: shuffle buffer size in units of batches.
            row_group_range: ``(start, end)`` slice of Row Groups; ``None`` to
                use all Row Groups.
            row_groups: explicit list of ``(file_path, row_group_idx, num_rows)``
                to read. When provided, ``row_group_range`` is ignored.
            clip_vocab: if True, clip out-of-bound ids to 0; if False, raise.
            is_training: if True, derive ``label`` from ``label_type == 2``;
                if False, return an all-zeros label column.
            drop_user_int_fids: user_int feature ids to ignore at training time
                without modifying the source schema JSON.
            return_din_full_seq: if True, also return batch-dynamic full
                sequence tensors for DIN query pooling.
            din_full_seq_max_len: maximum DIN full-sequence length; 0 means
                uncapped.
            positive_enriched_sampling: if True, rebuild train batches from the
                shuffle buffer to approach ``target_pos_ratio`` positives.
            target_pos_ratio: desired positive fraction per sampled train batch.
            timestamp_split: optional row-level split timestamp.
            timestamp_filter: if set, either ``'lt'`` to keep rows before
                ``timestamp_split`` or ``'ge'`` to keep rows at/after it.
            separate_missing_embeddings: if True, list-valued sparse features
                keep padding at 0 but map in-list missing values (<=0) to a
                per-feature trainable embedding slot at ``vocab_size + 1``.
            use_user_hour_int_feature: if True, append a runtime-only
                user_int feature derived from row-level ``timestamp``.
            user_hour_fid: feature id assigned to the derived hour feature.
            use_user_weekday_int_feature: if True, append a runtime-only
                user_int feature derived from row-level ``timestamp``
                encoding the weekday (Mon=1..Sun=7).
            user_weekday_fid: feature id assigned to the derived weekday feature.
        """
        super().__init__()
        if not 0.0 <= target_pos_ratio <= 1.0:
            raise ValueError("target_pos_ratio must be in [0, 1]")
        if timestamp_filter not in (None, 'lt', 'ge'):
            raise ValueError("timestamp_filter must be one of None, 'lt', or 'ge'")
        if timestamp_filter is not None and timestamp_split is None:
            raise ValueError("timestamp_split is required when timestamp_filter is set")

        # Accept either a directory or a single file path.
        if os.path.isdir(parquet_path):
            import glob
            files = sorted(glob.glob(os.path.join(parquet_path, '*.parquet')))
            if not files:
                raise FileNotFoundError(f"No .parquet files in {parquet_path}")
            self._parquet_files = files
        else:
            self._parquet_files = [parquet_path]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.buffer_batches = buffer_batches
        self.clip_vocab = clip_vocab
        self.is_training = is_training
        self.drop_user_int_fids = set(drop_user_int_fids or [])
        self.return_din_full_seq = bool(return_din_full_seq)
        self.din_full_seq_max_len = int(din_full_seq_max_len)
        if self.din_full_seq_max_len < 0:
            raise ValueError("din_full_seq_max_len must be >= 0")
        self.positive_enriched_sampling = positive_enriched_sampling
        self.target_pos_ratio = target_pos_ratio
        self.timestamp_split = timestamp_split
        self.timestamp_filter = timestamp_filter
        self.separate_missing_embeddings = bool(separate_missing_embeddings)
        self.use_user_hour_int_feature = bool(use_user_hour_int_feature)
        self.user_hour_fid = int(user_hour_fid)
        if self.use_user_hour_int_feature and self.user_hour_fid <= 0:
            raise ValueError("user_hour_fid must be > 0")
        if self.use_user_hour_int_feature and self.user_hour_fid in self.drop_user_int_fids:
            raise ValueError("drop_user_int_fids must not include user_hour_fid")
        self._user_hour_offset: Optional[int] = None
        self.use_user_weekday_int_feature = bool(use_user_weekday_int_feature)
        self.user_weekday_fid = int(user_weekday_fid)
        if self.use_user_weekday_int_feature and self.user_weekday_fid <= 0:
            raise ValueError("user_weekday_fid must be > 0")
        if self.use_user_weekday_int_feature and self.user_weekday_fid in self.drop_user_int_fids:
            raise ValueError("drop_user_int_fids must not include user_weekday_fid")
        if (self.use_user_weekday_int_feature and self.use_user_hour_int_feature
                and self.user_weekday_fid == self.user_hour_fid):
            raise ValueError("user_weekday_fid must differ from user_hour_fid")
        self._user_weekday_offset: Optional[int] = None
        # Out-of-bound statistics:
        #   {(group, col_idx): {'count': N, 'max': M, 'min_oob': M, 'vocab': V}}
        self._oob_stats: Dict[Tuple[str, int], Dict[str, int]] = {}

        # Build the list of Row Groups.
        if row_groups is not None:
            self._rg_list = list(row_groups)
        else:
            self._rg_list = []
            for f in self._parquet_files:
                pf = pq.ParquetFile(f)
                for i in range(pf.metadata.num_row_groups):
                    self._rg_list.append((f, i, pf.metadata.row_group(i).num_rows))

            if row_group_range is not None:
                start, end = row_group_range
                self._rg_list = self._rg_list[start:end]

        self.num_rows = sum(r[2] for r in self._rg_list)

        # Load schema.json.
        self._load_schema(schema_path, seq_max_lens or {})

        # ---- Pre-compute column index lookup ----
        pf = pq.ParquetFile(self._parquet_files[0])
        schema_names = pf.schema_arrow.names
        self._col_idx = {name: i for i, name in enumerate(schema_names)}

        # ---- Pre-allocate numpy buffers ----
        B = batch_size
        self._buf_user_int = np.zeros((B, self.user_int_schema.total_dim), dtype=np.int64)
        self._buf_item_int = np.zeros((B, self.item_int_schema.total_dim), dtype=np.int64)
        self._buf_user_dense = np.zeros((B, self.user_dense_schema.total_dim), dtype=np.float32)
        self._buf_seq = {}
        self._buf_seq_tb = {}
        self._buf_seq_ts = {}
        self._buf_seq_lens = {}
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            n_feats = len(self.sideinfo_fids[domain])
            self._buf_seq[domain] = np.zeros((B, n_feats, max_len), dtype=np.int64)
            self._buf_seq_tb[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_ts[domain] = np.zeros((B, max_len), dtype=np.int64)
            self._buf_seq_lens[domain] = np.zeros(B, dtype=np.int64)

        # ---- Pre-compute (col_idx, offset, vocab_size) plans for int columns ----
        self._user_int_plan = []  # [(col_idx, dim, offset, vocab_size), ...]
        offset = 0
        for fid, vs, dim in self._user_int_cols:
            ci = self._col_idx.get(f'user_int_feats_{fid}')
            self._user_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._item_int_plan = []
        offset = 0
        for fid, vs, dim in self._item_int_cols:
            ci = self._col_idx.get(f'item_int_feats_{fid}')
            self._item_int_plan.append((ci, dim, offset, vs))
            offset += dim

        self._user_dense_plan = []
        offset = 0
        for fid, dim in self._user_dense_cols:
            ci = self._col_idx.get(f'user_dense_feats_{fid}')
            self._user_dense_plan.append((ci, dim, offset))
            offset += dim

        # Sequence column plan: {domain: ([(col_idx, feat_slot, vocab_size), ...], ts_col_idx)}
        self._seq_plan = {}
        for domain in self.seq_domains:
            prefix = self._seq_prefix[domain]
            sideinfo_fids = self.sideinfo_fids[domain]
            ts_fid = self.ts_fids[domain]
            side_plan = []
            for slot, fid in enumerate(sideinfo_fids):
                ci = self._col_idx.get(f'{prefix}_{fid}')
                vs = self.seq_vocab_sizes[domain][fid]
                side_plan.append((ci, slot, vs))
            ts_ci = self._col_idx.get(f'{prefix}_{ts_fid}') if ts_fid is not None else None
            self._seq_plan[domain] = (side_plan, ts_ci)

        logging.info(
            f"PCVRParquetDataset: {self.num_rows} rows from "
            f"{len(self._parquet_files)} file(s), batch_size={batch_size}, "
            f"buffer_batches={buffer_batches}, shuffle={shuffle}, "
            f"separate_missing_embeddings={self.separate_missing_embeddings}, "
            f"positive_enriched_sampling={positive_enriched_sampling}, "
            f"target_pos_ratio={target_pos_ratio}, "
            f"timestamp_filter={timestamp_filter}, "
            f"timestamp_split={timestamp_split}")

    def _load_schema(self, schema_path: str, seq_max_lens: Dict[str, int]) -> None:
        """Populate per-group schema information from ``schema_path``."""
        with open(schema_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)

        # ---- user_int: [[fid, vocab_size, dim], ...] ----
        self._user_int_cols: List[List[int]] = [
            col for col in raw['user_int'] if col[0] not in self.drop_user_int_fids
        ]
        dropped_user_int = sorted(
            fid for fid, _, _ in raw['user_int'] if fid in self.drop_user_int_fids
        )
        if dropped_user_int:
            logging.info(f"Dropping user_int fids at runtime: {dropped_user_int}")
        self.user_int_schema: FeatureSchema = FeatureSchema()
        self.user_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._user_int_cols:
            self.user_int_schema.add(fid, dim)
            self.user_int_vocab_sizes.extend([vs] * dim)
        if self.use_user_hour_int_feature:
            if self.user_hour_fid in self.user_int_schema.feature_ids:
                raise ValueError(
                    f"user_hour_fid={self.user_hour_fid} already exists in user_int schema")
            self._user_hour_offset = self.user_int_schema.total_dim
            self.user_int_schema.add(self.user_hour_fid, 1)
            self.user_int_vocab_sizes.append(USER_HOUR_INT_VOCAB_SIZE)
            logging.info(
                "Appending runtime user-hour int feature: "
                f"fid={self.user_hour_fid}, vocab={USER_HOUR_INT_VOCAB_SIZE}, "
                f"offset={self._user_hour_offset}")
        if self.use_user_weekday_int_feature:
            if self.user_weekday_fid in self.user_int_schema.feature_ids:
                raise ValueError(
                    f"user_weekday_fid={self.user_weekday_fid} already exists in user_int schema")
            self._user_weekday_offset = self.user_int_schema.total_dim
            self.user_int_schema.add(self.user_weekday_fid, 1)
            self.user_int_vocab_sizes.append(USER_WEEKDAY_INT_VOCAB_SIZE)
            logging.info(
                "Appending runtime user-weekday int feature: "
                f"fid={self.user_weekday_fid}, vocab={USER_WEEKDAY_INT_VOCAB_SIZE}, "
                f"offset={self._user_weekday_offset}")

        # ---- item_int ----
        self._item_int_cols: List[List[int]] = raw['item_int']
        self.item_int_schema: FeatureSchema = FeatureSchema()
        self.item_int_vocab_sizes: List[int] = []
        for fid, vs, dim in self._item_int_cols:
            self.item_int_schema.add(fid, dim)
            self.item_int_vocab_sizes.extend([vs] * dim)

        # ---- user_dense: [[fid, dim], ...] ----
        self._user_dense_cols: List[List[int]] = raw['user_dense']
        self.user_dense_schema: FeatureSchema = FeatureSchema()
        for fid, dim in self._user_dense_cols:
            self.user_dense_schema.add(fid, dim)

        # ---- item_dense (empty) ----
        self.item_dense_schema: FeatureSchema = FeatureSchema()

        # ---- sequence domains ----
        self._seq_cfg: Dict[str, Dict[str, Any]] = raw['seq']
        self.seq_domains: List[str] = sorted(self._seq_cfg.keys())
        self.seq_feature_ids: Dict[str, List[int]] = {}
        self.seq_vocab_sizes: Dict[str, Dict[int, int]] = {}
        self.seq_domain_vocab_sizes: Dict[str, List[int]] = {}
        self.ts_fids: Dict[str, Optional[int]] = {}
        self.sideinfo_fids: Dict[str, List[int]] = {}
        self._seq_prefix: Dict[str, str] = {}
        self._seq_maxlen: Dict[str, int] = {}

        for domain in self.seq_domains:
            cfg = self._seq_cfg[domain]
            self._seq_prefix[domain] = cfg['prefix']
            ts_fid = cfg['ts_fid']
            self.ts_fids[domain] = ts_fid

            all_fids = [fid for fid, vs in cfg['features']]
            self.seq_feature_ids[domain] = all_fids
            self.seq_vocab_sizes[domain] = {fid: vs for fid, vs in cfg['features']}

            sideinfo = [fid for fid in all_fids if fid != ts_fid]
            self.sideinfo_fids[domain] = sideinfo
            self.seq_domain_vocab_sizes[domain] = [
                self.seq_vocab_sizes[domain][fid] for fid in sideinfo
            ]

            # max_len: from seq_max_lens arg; unspecified domains fall back to 256.
            self._seq_maxlen[domain] = seq_max_lens.get(domain, 256)

    def __len__(self) -> int:
        # Ceiling per Row Group; this is an upper bound on the true batch count.
        return sum((n + self.batch_size - 1) // self.batch_size
                   for _, _, n in self._rg_list)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        worker_info = torch.utils.data.get_worker_info()
        rg_list = self._rg_list
        if worker_info is not None and worker_info.num_workers > 1:
            rg_list = [rg for i, rg in enumerate(rg_list)
                       if i % worker_info.num_workers == worker_info.id]

        buffer: List[Dict[str, Any]] = []
        pending_batch: Optional[Dict[str, Any]] = None
        rebatch_after_filter = self.timestamp_filter is not None
        use_buffer = (
            (self.shuffle and self.buffer_batches > 1)
            or self.positive_enriched_sampling
        )
        flush_batches = max(1, self.buffer_batches)
        for file_path, rg_idx, _ in rg_list:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=self.batch_size, row_groups=[rg_idx]):
                batch_dict = self._convert_batch(batch)
                batch_dict = self._apply_timestamp_filter(batch_dict)
                if batch_dict is None:
                    continue
                if use_buffer:
                    buffer.append(batch_dict)
                    if len(buffer) >= flush_batches:
                        if rebatch_after_filter:
                            pending_batch = yield from self._flush_rebatched_buffer(
                                buffer, pending_batch, final=False)
                        else:
                            yield from self._flush_buffer(buffer)
                        buffer = []
                else:
                    if rebatch_after_filter:
                        buffer.append(batch_dict)
                        pending_batch = yield from self._flush_rebatched_buffer(
                            buffer, pending_batch, final=False)
                        buffer = []
                    else:
                        yield batch_dict

        if buffer:
            if rebatch_after_filter:
                pending_batch = yield from self._flush_rebatched_buffer(
                    buffer, pending_batch, final=False)
            else:
                yield from self._flush_buffer(buffer)
        if rebatch_after_filter and pending_batch is not None:
            yield from self._flush_rebatched_buffer(
                [], pending_batch, final=True)

        del buffer
        gc.collect()

    def _apply_timestamp_filter(
        self,
        batch: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Filter a converted batch by row-level timestamp split."""
        if self.timestamp_filter is None:
            return batch

        timestamps = batch['timestamp']
        if self.timestamp_filter == 'lt':
            mask = timestamps < self.timestamp_split
        else:
            mask = timestamps >= self.timestamp_split

        if not bool(mask.any()):
            return None

        filtered: Dict[str, Any] = {}
        row_count = timestamps.shape[0]
        idx_list = mask.nonzero(as_tuple=False).view(-1).tolist()
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.shape[:1] == (row_count,):
                filtered[key] = value[mask]
            elif key == 'user_id' and isinstance(value, list) and len(value) == row_count:
                filtered[key] = [value[i] for i in idx_list]
            else:
                filtered[key] = value
        return filtered

    def _flush_buffer(
        self, buffer: List[Dict[str, Any]]
    ) -> Iterator[Dict[str, Any]]:
        """Concatenate the buffered batches, shuffle at the row level, then
        re-slice and yield batch-sized chunks.
        """
        merged, row_list_values, static_list_values, non_tensor_keys = self._merge_batches(buffer)
        total_rows = merged['label'].shape[0]

        if self.positive_enriched_sampling and self.is_training:
            yield from self._flush_positive_enriched_buffer(
                merged, row_list_values, static_list_values, non_tensor_keys)
            del merged
            buffer.clear()
            return

        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        for i in range(0, total_rows, self.batch_size):
            end = min(i + self.batch_size, total_rows)
            yield self._take_rows(
                merged, row_list_values, static_list_values,
                non_tensor_keys, rand_idx[i:end])
        del merged
        buffer.clear()

    def _merge_batches(
        self,
        buffer: List[Dict[str, Any]],
    ) -> Tuple[
        Dict[str, torch.Tensor],
        Dict[str, List[Any]],
        Dict[str, Any],
        Dict[str, Any],
    ]:
        """Merge row batches while keeping row-level and static list values separate."""
        merged: Dict[str, torch.Tensor] = {}
        list_values: Dict[str, List[Any]] = {}
        non_tensor_keys: Dict[str, Any] = {}
        for k in buffer[0].keys():
            if isinstance(buffer[0][k], torch.Tensor):
                merged[k] = self._cat_maybe_pad_batch_tensors(
                    [b[k] for b in buffer])
            elif k == 'user_id' and isinstance(buffer[0][k], list):
                values: List[Any] = []
                for b in buffer:
                    values.extend(b[k])
                list_values[k] = values
            else:
                non_tensor_keys[k] = buffer[0][k]
        total_rows = merged['label'].shape[0]
        row_list_values = {
            k: v for k, v in list_values.items() if len(v) == total_rows
        }
        static_list_values = {
            k: buffer[0][k] for k, v in list_values.items() if len(v) != total_rows
        }
        return merged, row_list_values, static_list_values, non_tensor_keys

    @staticmethod
    def _cat_maybe_pad_batch_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
        """Concatenate tensors, padding dynamic non-batch dimensions if needed."""
        if not tensors:
            raise ValueError("Cannot concatenate an empty tensor list")
        first_shape = tensors[0].shape[1:]
        if all(t.shape[1:] == first_shape for t in tensors):
            return torch.cat(tensors, dim=0)

        if any(t.dim() != tensors[0].dim() for t in tensors):
            raise ValueError("Cannot merge tensors with different ranks")

        max_shape = tuple(
            max(t.shape[dim] for t in tensors)
            for dim in range(1, tensors[0].dim())
        )
        padded_tensors = []
        for tensor in tensors:
            padded = tensor.new_zeros((tensor.shape[0], *max_shape))
            slices = (slice(None),) + tuple(
                slice(0, size) for size in tensor.shape[1:])
            padded[slices] = tensor
            padded_tensors.append(padded)
        return torch.cat(padded_tensors, dim=0)

    def _flush_rebatched_buffer(
        self,
        buffer: List[Dict[str, Any]],
        pending_batch: Optional[Dict[str, Any]],
        final: bool,
    ) -> Iterator[Dict[str, Any]]:
        """Yield full batches after row-level filtering and carry any remainder."""
        work_buffer: List[Dict[str, Any]] = []
        if pending_batch is not None:
            work_buffer.append(pending_batch)
        work_buffer.extend(buffer)
        if not work_buffer:
            return None

        merged, row_list_values, static_list_values, non_tensor_keys = self._merge_batches(work_buffer)
        total_rows = merged['label'].shape[0]
        rand_idx = torch.randperm(total_rows) if self.shuffle else torch.arange(total_rows)
        full_rows = (total_rows // self.batch_size) * self.batch_size

        if self.positive_enriched_sampling and self.is_training and full_rows > 0:
            yield from self._yield_positive_enriched_fixed_batches(
                merged, row_list_values, static_list_values,
                non_tensor_keys, full_rows // self.batch_size)
        else:
            for i in range(0, full_rows, self.batch_size):
                yield self._take_rows(
                    merged, row_list_values, static_list_values,
                    non_tensor_keys, rand_idx[i:i + self.batch_size])

        remainder_rows = total_rows - full_rows
        if remainder_rows > 0:
            remainder_idx = rand_idx[full_rows:]
            remainder = self._take_rows(
                merged, row_list_values, static_list_values,
                non_tensor_keys, remainder_idx)
            if final:
                yield remainder
                remainder = None
        else:
            remainder = None

        del merged
        buffer.clear()
        return remainder

    def _flush_positive_enriched_buffer(
        self,
        merged: Dict[str, torch.Tensor],
        row_list_values: Dict[str, List[Any]],
        static_list_values: Dict[str, Any],
        non_tensor_keys: Dict[str, Any],
    ) -> Iterator[Dict[str, Any]]:
        """Yield batches with an approximately fixed positive label fraction.

        Sampling is local to the shuffle buffer. Positives are sampled with
        replacement when they are scarce, which enriches batches without
        requiring a full-dataset index.
        """
        labels = merged['label'].view(-1)
        total_rows = labels.shape[0]
        pos_idx = torch.nonzero(labels > 0, as_tuple=False).view(-1)
        neg_idx = torch.nonzero(labels <= 0, as_tuple=False).view(-1)
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            rand_idx = torch.randperm(total_rows)
            for i in range(0, total_rows, self.batch_size):
                end = min(i + self.batch_size, total_rows)
                yield self._take_rows(
                    merged, row_list_values, static_list_values,
                    non_tensor_keys, rand_idx[i:end])
            return

        num_batches = (total_rows + self.batch_size - 1) // self.batch_size
        desired_pos = int(round(self.batch_size * self.target_pos_ratio))
        desired_pos = min(max(desired_pos, 0), self.batch_size)

        for batch_idx in range(num_batches):
            cur_batch_size = (
                self.batch_size
                if batch_idx < num_batches - 1
                else total_rows - self.batch_size * (num_batches - 1)
            )
            cur_pos = min(desired_pos, cur_batch_size)
            cur_neg = cur_batch_size - cur_pos

            sampled_parts = []
            if cur_pos > 0:
                sampled_parts.append(pos_idx[
                    torch.randint(pos_idx.numel(), (cur_pos,))
                ])
            if cur_neg > 0:
                sampled_parts.append(neg_idx[
                    torch.randint(neg_idx.numel(), (cur_neg,))
                ])

            sampled_idx = torch.cat(sampled_parts, dim=0)
            sampled_idx = sampled_idx[torch.randperm(sampled_idx.numel())]
            yield self._take_rows(
                merged, row_list_values, static_list_values,
                non_tensor_keys, sampled_idx)

    def _yield_positive_enriched_fixed_batches(
        self,
        merged: Dict[str, torch.Tensor],
        row_list_values: Dict[str, List[Any]],
        static_list_values: Dict[str, Any],
        non_tensor_keys: Dict[str, Any],
        num_batches: int,
    ) -> Iterator[Dict[str, Any]]:
        """Yield fixed-size positive-enriched batches from a merged row buffer."""
        labels = merged['label'].view(-1)
        total_rows = labels.shape[0]
        if num_batches <= 0:
            return

        pos_idx = torch.nonzero(labels > 0, as_tuple=False).view(-1)
        neg_idx = torch.nonzero(labels <= 0, as_tuple=False).view(-1)
        if pos_idx.numel() == 0 or neg_idx.numel() == 0:
            rand_idx = torch.randperm(total_rows)
            for i in range(num_batches):
                start = i * self.batch_size
                end = start + self.batch_size
                yield self._take_rows(
                    merged, row_list_values, static_list_values,
                    non_tensor_keys, rand_idx[start:end])
            return

        desired_pos = int(round(self.batch_size * self.target_pos_ratio))
        desired_pos = min(max(desired_pos, 0), self.batch_size)
        desired_neg = self.batch_size - desired_pos

        for _ in range(num_batches):
            sampled_parts = []
            if desired_pos > 0:
                sampled_parts.append(pos_idx[
                    torch.randint(pos_idx.numel(), (desired_pos,))
                ])
            if desired_neg > 0:
                sampled_parts.append(neg_idx[
                    torch.randint(neg_idx.numel(), (desired_neg,))
                ])
            sampled_idx = torch.cat(sampled_parts, dim=0)
            sampled_idx = sampled_idx[torch.randperm(sampled_idx.numel())]
            yield self._take_rows(
                merged, row_list_values, static_list_values,
                non_tensor_keys, sampled_idx)

    def _take_rows(
        self,
        merged: Dict[str, torch.Tensor],
        row_list_values: Dict[str, List[Any]],
        static_list_values: Dict[str, Any],
        non_tensor_keys: Dict[str, Any],
        row_idx: torch.Tensor,
    ) -> Dict[str, Any]:
        batch: Dict[str, Any] = {k: v[row_idx] for k, v in merged.items()}
        idx_list = row_idx.tolist()
        batch.update({
            k: [v[j] for j in idx_list]
            for k, v in row_list_values.items()
        })
        batch.update(static_list_values)
        batch.update(non_tensor_keys)
        return batch

    # ---- Helpers ----

    def _record_oob(
        self,
        group: str,
        col_idx: int,
        arr: "npt.NDArray[np.int64]",
        vocab_size: int,
        ignore_value: Optional[int] = None,
        ignore_mask: Optional["npt.NDArray[np.bool_]"] = None,
    ) -> None:
        """Record out-of-bound indices and (optionally) clip them to 0,
        without printing to the console.
        """
        oob_mask = arr >= vocab_size
        if ignore_value is not None:
            oob_mask &= arr != ignore_value
        if ignore_mask is not None:
            oob_mask &= ~ignore_mask
        if not oob_mask.any():
            return
        key = (group, col_idx)
        oob_vals = arr[oob_mask]
        n = int(oob_mask.sum())
        mx = int(oob_vals.max())
        mn = int(oob_vals.min())
        if key in self._oob_stats:
            s = self._oob_stats[key]
            s['count'] += n
            s['max'] = max(s['max'], mx)
            s['min_oob'] = min(s['min_oob'], mn)
        else:
            self._oob_stats[key] = {
                'count': n, 'max': mx, 'min_oob': mn, 'vocab': vocab_size,
            }
        if self.clip_vocab:
            arr[oob_mask] = 0
        else:
            raise ValueError(
                f"{group} col_idx={col_idx}: {n} values out of range "
                f"[0, {vocab_size}), actual=[{mn}, {mx}]. "
                f"Use clip_vocab=True to clip or fix schema.json")

    def dump_oob_stats(self, path: Optional[str] = None) -> None:
        """Dump out-of-bound statistics to a file if ``path`` is provided,
        otherwise to ``logging.info``.
        """
        if not self._oob_stats:
            logging.info("No out-of-bound values detected.")
            return
        lines = ["=== Out-of-Bound Stats ==="]
        for (group, ci), s in sorted(self._oob_stats.items()):
            direction = "TOO_HIGH" if s['min_oob'] >= s['vocab'] else "TOO_LOW"
            lines.append(
                f"  {group} col_idx={ci}: vocab={s['vocab']}, "
                f"oob_count={s['count']}, range=[{s['min_oob']}, {s['max']}], "
                f"{direction}")
        msg = "\n".join(lines)
        if path:
            with open(path, 'w') as f:
                f.write(msg + "\n")
            logging.info(f"OOB stats written to {path}")
        else:
            logging.info(msg)

    def _pad_varlen_int_column(
        self,
        arrow_col: "pa.ListArray",
        max_len: int,
        B: int,
    ) -> Tuple["npt.NDArray[np.int64]", "npt.NDArray[np.int64]"]:
        """Pad an Arrow ``ListArray`` of ints to shape ``[B, max_len]``.

        Raw values are scattered into a zero-padded matrix. Value remapping is
        handled by callers because the missing id depends on each feature's
        vocab size.

        Returns:
            A tuple ``(padded, lengths)`` where ``padded`` has shape
            ``[B, max_len]`` and ``lengths`` has shape ``[B]``.
        """
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded, lengths = _scatter_list_to_padded(offsets, values, B, max_len, np.int64)
        return padded, lengths

    @staticmethod
    def _valid_position_mask(
        lengths: "npt.NDArray[np.int64]",
        max_len: int,
    ) -> "npt.NDArray[np.bool_]":
        return np.arange(max_len).reshape(1, -1) < lengths.reshape(-1, 1)

    def _map_padded_sparse_values(
        self,
        padded: "npt.NDArray[np.int64]",
        lengths: "npt.NDArray[np.int64]",
        vocab_size: int,
    ) -> Tuple[Optional[int], Optional["npt.NDArray[np.bool_]"]]:
        """Map in-list missing values separately while leaving padding at 0."""
        if vocab_size <= 0:
            padded[:] = 0
            return None, None

        if not self.separate_missing_embeddings:
            padded[padded <= 0] = 0
            return None, None

        valid = self._valid_position_mask(lengths, padded.shape[1])
        missing_mask = valid & (padded <= 0)
        missing_id = int(vocab_size) + 1
        padded[missing_mask] = missing_id
        padded[(~valid) & (padded <= 0)] = 0
        return missing_id, missing_mask

    # Backwards-compatible alias kept for bench_raw_dataset.py and other
    # external callers that pre-date the rename. New code should call
    # `_pad_varlen_int_column` directly.
    _pad_varlen_column = _pad_varlen_int_column

    def _pad_varlen_float_column(
        self,
        arrow_col: "pa.ListArray",
        max_dim: int,
        B: int,
    ) -> "npt.NDArray[np.float32]":
        """Pad an Arrow ``ListArray<float>`` to shape ``[B, max_dim]``."""
        offsets = arrow_col.offsets.to_numpy()
        values = arrow_col.values.to_numpy()

        padded, _ = _scatter_list_to_padded(offsets, values, B, max_dim, np.float32)
        return padded

    def _convert_batch(self, batch: "pa.RecordBatch") -> Dict[str, Any]:
        """Convert an Arrow RecordBatch into a training-ready dict of tensors."""
        B = batch.num_rows

        # ---- meta ----
        timestamps = batch.column(self._col_idx['timestamp']).to_numpy().astype(np.int64)
        if self.is_training:
            labels = (batch.column(self._col_idx['label_type']).fill_null(0)
                      .to_numpy(zero_copy_only=False).astype(np.int64) == 2).astype(np.int64)
        else:
            labels = np.zeros(B, dtype=np.int64)
        user_ids = batch.column(self._col_idx['user_id']).to_pylist()

        # ---- user_int: write into pre-allocated buffer ----
        # Note: null -> 0 (via fill_null), -1 -> 0 (via arr<=0); missing values
        # are treated the same as padding. Features with vs==0 have no vocab
        # information and are forced to 0 on the dataset side so that the
        # model's 1-slot Embedding (created for vs=0) is never indexed out of
        # range.
        user_int = self._buf_user_int[:B]
        user_int[:] = 0
        for ci, dim, offset, vs in self._user_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('user_int', ci, arr, vs)
                else:
                    arr[:] = 0
                user_int[:, offset] = arr
            else:
                padded, lengths = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    _, missing_mask = self._map_padded_sparse_values(padded, lengths, vs)
                    self._record_oob('user_int', ci, padded, vs, ignore_mask=missing_mask)
                else:
                    padded[:] = 0
                user_int[:, offset:offset + dim] = padded
        if self._user_hour_offset is not None or self._user_weekday_offset is not None:
            valid_ts = timestamps > 0
            ts_local = timestamps + TZ_OFFSET_SEC
        if self._user_hour_offset is not None:
            hour_ids = np.zeros(B, dtype=np.int64)
            hour_ids[valid_ts] = ((ts_local[valid_ts] % 86400) // 3600) + 1
            user_int[:, self._user_hour_offset] = hour_ids
        if self._user_weekday_offset is not None:
            wday_ids = np.zeros(B, dtype=np.int64)
            day_idx = ts_local[valid_ts] // 86400
            wday_ids[valid_ts] = ((day_idx + 4) % 7) + 1
            user_int[:, self._user_weekday_offset] = wday_ids

        # ---- item_int ----
        item_int = self._buf_item_int[:B]
        item_int[:] = 0
        for ci, dim, offset, vs in self._item_int_plan:
            col = batch.column(ci)
            if dim == 1:
                arr = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
                arr[arr <= 0] = 0
                if vs > 0:
                    self._record_oob('item_int', ci, arr, vs)
                else:
                    arr[:] = 0
                item_int[:, offset] = arr
            else:
                padded, lengths = self._pad_varlen_int_column(col, dim, B)
                if vs > 0:
                    _, missing_mask = self._map_padded_sparse_values(padded, lengths, vs)
                    self._record_oob('item_int', ci, padded, vs, ignore_mask=missing_mask)
                else:
                    padded[:] = 0
                item_int[:, offset:offset + dim] = padded

        # ---- user_dense ----
        user_dense = self._buf_user_dense[:B]
        user_dense[:] = 0
        for ci, dim, offset in self._user_dense_plan:
            col = batch.column(ci)
            padded = self._pad_varlen_float_column(col, dim, B)
            user_dense[:, offset:offset + dim] = padded

        result = {
            'user_int_feats': torch.from_numpy(user_int.copy()),
            'user_dense_feats': torch.from_numpy(user_dense.copy()),
            'item_int_feats': torch.from_numpy(item_int.copy()),
            'item_dense_feats': torch.zeros(B, 0, dtype=torch.float32),
            'label': torch.from_numpy(labels),
            'timestamp': torch.from_numpy(timestamps),
            'user_id': user_ids,
            '_seq_domains': self.seq_domains,
        }

        # ---- Sequence features: fused padding directly into the 3D buffer ----
        for domain in self.seq_domains:
            max_len = self._seq_maxlen[domain]
            side_plan, ts_ci = self._seq_plan[domain]

            # Write directly into the pre-allocated 3D buffer.
            out = self._buf_seq[domain][:B]
            out[:] = 0
            lengths = self._buf_seq_lens[domain][:B]
            lengths[:] = 0

            # Fused path: first collect (offsets, values, vocab_size, col_idx)
            # for every side-info column, then fill the buffer in a single pass.
            col_data = []
            for ci, slot, vs in side_plan:
                col = batch.column(ci)
                col_data.append((col.offsets.to_numpy(), col.values.to_numpy(), vs, ci))

            for c, (offs, vals, vs, ci) in enumerate(col_data):
                padded_c, lens_c = _scatter_list_to_padded(offs, vals, B, max_len, np.int64)
                out[:, c, :] = padded_c
                np.maximum(lengths, lens_c, out=lengths)

            # Check out-of-bound values per feature's vocab_size.
            # vs==0 means no vocab info; force the whole slice to 0 so that
            # the model's 1-slot Embedding is never indexed out of range.
            for c, (offs, _, vs, ci) in enumerate(col_data):
                slice_c = out[:, c, :]
                if vs > 0:
                    lens_c = np.minimum(
                        (offs[1:B + 1] - offs[:B]).astype(np.int64),
                        max_len,
                    )
                    _, missing_mask = self._map_padded_sparse_values(slice_c, lens_c, vs)
                    self._record_oob(
                        f'seq_{domain}', ci, slice_c, vs, ignore_mask=missing_mask)
                else:
                    slice_c[:] = 0

            result[domain] = torch.from_numpy(out.copy())
            result[f'{domain}_len'] = torch.from_numpy(lengths.copy())

            # Time bucketing.
            time_bucket = self._buf_seq_tb[domain][:B]
            time_bucket[:] = 0
            seq_timestamp = self._buf_seq_ts[domain][:B]
            seq_timestamp[:] = 0
            if ts_ci is not None:
                ts_col = batch.column(ts_ci)
                ts_offs = ts_col.offsets.to_numpy()
                ts_vals = ts_col.values.to_numpy()
                # Pad timestamps into shape (B, max_len).
                ts_padded, ts_lens = _scatter_list_to_padded(
                    ts_offs, ts_vals, B, max_len, np.int64)
                ts_valid = self._valid_position_mask(ts_lens, max_len)
                ts_missing = ts_valid & (ts_padded <= 0)
                seq_timestamp[:] = ts_padded
                if self.separate_missing_embeddings:
                    seq_timestamp[ts_missing] = -1
                    seq_timestamp[~ts_valid] = 0

                ts_expanded = timestamps.reshape(-1, 1)
                time_diff = np.maximum(ts_expanded - np.maximum(ts_padded, 0), 0)
                # np.searchsorted returns values in [0, len(BUCKET_BOUNDARIES)].
                # After +1 the nominal range is [1, len(BUCKET_BOUNDARIES)+1];
                # the upper bound only appears when time_diff exceeds the
                # largest boundary (~1 year) and would index past
                # nn.Embedding(NUM_TIME_BUCKETS=len(BUCKET_BOUNDARIES)+1).
                # Clip raw result to [0, len(BUCKET_BOUNDARIES)-1] so the final
                # bucket id (after +1) stays within [1, len(BUCKET_BOUNDARIES)]
                # and is always a valid Embedding index. Time-diffs beyond the
                # largest boundary collapse into the last bucket.
                raw_buckets = np.clip(
                    np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                    0, len(BUCKET_BOUNDARIES) - 1,
                )
                buckets = raw_buckets.reshape(B, max_len) + 1
                if self.separate_missing_embeddings:
                    buckets[~ts_valid] = 0
                    buckets[ts_missing] = NUM_TIME_BUCKETS
                else:
                    buckets[ts_padded == 0] = 0
                time_bucket[:] = buckets

            result[f'{domain}_time_bucket'] = torch.from_numpy(time_bucket.copy())
            result[f'{domain}_timestamp'] = torch.from_numpy(seq_timestamp.copy())

            if self.return_din_full_seq:
                raw_lens = np.zeros(B, dtype=np.int64)
                for offs, _, _, _ in col_data:
                    lens_c = (offs[1:B + 1] - offs[:B]).astype(np.int64)
                    np.maximum(raw_lens, lens_c, out=raw_lens)
                full_max_len = max(1, int(raw_lens.max(initial=0)))
                if self.din_full_seq_max_len > 0:
                    full_max_len = min(full_max_len, self.din_full_seq_max_len)

                full_seq = np.zeros((B, len(side_plan), full_max_len), dtype=np.int64)
                full_lengths = np.zeros(B, dtype=np.int64)
                for c, (offs, vals, vs, ci) in enumerate(col_data):
                    padded_c, lens_c = _scatter_list_to_padded(
                        offs, vals, B, full_max_len, np.int64)
                    full_seq[:, c, :] = padded_c
                    np.maximum(full_lengths, lens_c, out=full_lengths)

                for c, (offs, _, vs, ci) in enumerate(col_data):
                    slice_c = full_seq[:, c, :]
                    if vs > 0:
                        lens_c = np.minimum(
                            (offs[1:B + 1] - offs[:B]).astype(np.int64),
                            full_max_len,
                        )
                        _, missing_mask = self._map_padded_sparse_values(
                            slice_c, lens_c, vs)
                        self._record_oob(
                            f'din_full_seq_{domain}', ci, slice_c, vs,
                            ignore_mask=missing_mask)
                    else:
                        slice_c[:] = 0

                full_timestamp = np.zeros((B, full_max_len), dtype=np.int64)
                full_time_bucket = np.zeros((B, full_max_len), dtype=np.int64)
                if ts_ci is not None:
                    ts_col = batch.column(ts_ci)
                    ts_offs = ts_col.offsets.to_numpy()
                    ts_vals = ts_col.values.to_numpy()
                    full_timestamp, full_ts_lens = _scatter_list_to_padded(
                        ts_offs, ts_vals, B, full_max_len, np.int64)
                    full_ts_valid = self._valid_position_mask(full_ts_lens, full_max_len)
                    full_ts_missing = full_ts_valid & (full_timestamp <= 0)
                    if self.separate_missing_embeddings:
                        full_timestamp[full_ts_missing] = -1
                        full_timestamp[~full_ts_valid] = 0

                    ts_expanded = timestamps.reshape(-1, 1)
                    time_diff = np.maximum(
                        ts_expanded - np.maximum(full_timestamp, 0), 0)
                    raw_buckets = np.clip(
                        np.searchsorted(BUCKET_BOUNDARIES, time_diff.ravel()),
                        0, len(BUCKET_BOUNDARIES) - 1,
                    )
                    full_time_bucket = raw_buckets.reshape(B, full_max_len) + 1
                    if self.separate_missing_embeddings:
                        full_time_bucket[~full_ts_valid] = 0
                        full_time_bucket[full_ts_missing] = NUM_TIME_BUCKETS
                    else:
                        full_time_bucket[full_timestamp == 0] = 0

                result[f'{domain}_din_full'] = torch.from_numpy(full_seq.copy())
                result[f'{domain}_din_full_len'] = torch.from_numpy(full_lengths.copy())
                result[f'{domain}_din_full_time_bucket'] = torch.from_numpy(
                    full_time_bucket.copy())
                result[f'{domain}_din_full_timestamp'] = torch.from_numpy(
                    full_timestamp.copy())

        return result


def get_pcvr_data(
    data_dir: str,
    schema_path: str,
    batch_size: int = 256,
    valid_ratio: float = 0.1,
    train_ratio: float = 1.0,
    num_workers: int = 16,
    buffer_batches: int = 20,
    shuffle_train: bool = True,
    seed: int = 42,
    clip_vocab: bool = True,
    seq_max_lens: Optional[Dict[str, int]] = None,
    drop_user_int_fids: Optional[List[int]] = None,
    return_din_full_seq: bool = False,
    din_full_seq_max_len: int = 1024,
    chronological_split: bool = False,
    split_timestamp_col: str = 'timestamp',
    positive_enriched_sampling: bool = False,
    target_pos_ratio: float = 0.2,
    log_dataset_timestamp_stats: bool = False,
    separate_missing_embeddings: bool = False,
    use_user_hour_int_feature: bool = False,
    user_hour_fid: int = 110,
    use_user_weekday_int_feature: bool = False,
    user_weekday_fid: int = 111,
    **kwargs: Any,
) -> Tuple[DataLoader, DataLoader, PCVRParquetDataset]:
    """Create train / valid DataLoaders from raw multi-column Parquet files.

    By default, validation is taken from the tail of Row Groups in file order.
    When ``chronological_split`` is True, the split is enforced at row level:
    train keeps rows before the validation-start timestamp and validation keeps
    rows at/after that timestamp.

    Returns:
        A tuple ``(train_loader, valid_loader, train_dataset)``. The third
        element is returned so the caller can access the feature schema
        (``user_int_schema``, ``item_int_schema``, ...) needed to construct
        the model.
    """
    random.seed(seed)

    import glob as _glob
    pq_files = sorted(_glob.glob(os.path.join(data_dir, '*.parquet')))

    rg_info = []
    for f in pq_files:
        pf = pq.ParquetFile(f)
        for i in range(pf.metadata.num_row_groups):
            rg_info.append((f, i, pf.metadata.row_group(i).num_rows))
    total_rgs = len(rg_info)
    if total_rgs == 0:
        raise FileNotFoundError(f"No parquet Row Groups found in {data_dir}")

    def _timestamp_values(parquet_path: str, row_group_idx: int) -> "npt.NDArray":
        pf = pq.ParquetFile(parquet_path)
        if split_timestamp_col not in pf.schema_arrow.names:
            raise KeyError(
                f"timestamp column '{split_timestamp_col}' not found in {parquet_path}")

        table = pf.read_row_group(row_group_idx, columns=[split_timestamp_col])
        values = table.column(split_timestamp_col).combine_chunks().drop_null().to_numpy(
            zero_copy_only=False)
        if np.issubdtype(values.dtype, np.floating):
            values = values[~np.isnan(values)]
        return values[values > 0]

    def _format_timestamp(timestamp: int) -> str:
        local_ts = int(timestamp) + TZ_OFFSET_SEC
        day = local_ts // 86400
        hour = (local_ts % 86400) // 3600
        return f"{day} day- {hour}h"

    def _summarize_timestamps(
        row_groups: List[Tuple[str, int, int]],
        timestamp_split: Optional[int] = None,
        timestamp_filter: Optional[str] = None,
    ) -> Tuple[Optional[Tuple[int, int]], Dict[int, int]]:
        timestamp_range: Optional[Tuple[int, int]] = None
        day_counts: Dict[int, int] = {}
        for parquet_path, row_group_idx, _ in row_groups:
            values = _timestamp_values(parquet_path, row_group_idx)
            if timestamp_filter == 'lt':
                values = values[values < timestamp_split]
            elif timestamp_filter == 'ge':
                values = values[values >= timestamp_split]
            if len(values) == 0:
                continue

            cur_range = (int(values.min()), int(values.max()))
            if timestamp_range is None:
                timestamp_range = cur_range
            else:
                timestamp_range = (
                    min(timestamp_range[0], cur_range[0]),
                    max(timestamp_range[1], cur_range[1]),
                )

            days, counts = np.unique(
                (values + TZ_OFFSET_SEC) // 86400, return_counts=True)
            for day, count in zip(days.tolist(), counts.tolist()):
                day = int(day)
                day_counts[day] = day_counts.get(day, 0) + int(count)

        return timestamp_range, day_counts

    def _log_timestamp_summary(
        label: str,
        row_groups: List[Tuple[str, int, int]],
        timestamp_split: Optional[int] = None,
        timestamp_filter: Optional[str] = None,
    ) -> int:
        timestamp_range, day_counts = _summarize_timestamps(
            row_groups, timestamp_split, timestamp_filter)
        formatted_range = [] if timestamp_range is None else [
            _format_timestamp(timestamp_range[0]),
            _format_timestamp(timestamp_range[1]),
        ]
        logging.info(f"{label} dataset timestamp range: {formatted_range}")
        logging.info(
            f"{label} dataset day counts: "
            f"{dict(sorted(day_counts.items()))}")
        return sum(day_counts.values())

    if chronological_split:
        row_level_split_ts = ROW_LEVEL_CHRONOLOGICAL_SPLIT_TIMESTAMP
        train_rgs = rg_info
        valid_rgs = rg_info
        train_timestamp_filter = 'lt'
        valid_timestamp_filter = 'ge'
        logging.info(
            "Using fixed row-level chronological split timestamp: "
            f"{split_timestamp_col}={row_level_split_ts} "
            f"({_format_timestamp(row_level_split_ts)})")
        logging.info(
            "Row-level chronological split filter: "
            f"train keeps {split_timestamp_col} < {row_level_split_ts}, "
            f"valid keeps {split_timestamp_col} >= {row_level_split_ts}")
        logging.info(
            "Using row-level chronological split; all Row Groups are scanned "
            "by both train and validation datasets with timestamp filters")
        if train_ratio < 1.0:
            logging.info(
                "train_ratio is ignored when chronological_split uses row-level "
                "timestamp filtering")
    else:
        row_level_split_ts = None
        train_timestamp_filter = None
        valid_timestamp_filter = None
        n_valid_rgs = max(1, int(total_rgs * valid_ratio))
        split_idx = total_rgs - n_valid_rgs
        train_rgs = rg_info[:split_idx]
        valid_rgs = rg_info[split_idx:]

        # train_ratio: use only the first N% of the training Row Groups.
        if train_ratio < 1.0:
            n_train_rgs = max(1, int(len(train_rgs) * train_ratio))
            train_rgs = train_rgs[:n_train_rgs]
            logging.info(f"train_ratio={train_ratio}: using {len(train_rgs)} train Row Groups")

    train_rows = sum(r[2] for r in train_rgs)
    valid_rows = sum(r[2] for r in valid_rgs)

    logging.info(f"Row Group split: {len(train_rgs)} train-source ({train_rows} rows), "
                 f"{len(valid_rgs)} valid-source ({valid_rows} rows), "
                 f"chronological_split={chronological_split}")
    logging.info(
        f"Positive-enriched sampling: enabled={positive_enriched_sampling}, "
        f"target_pos_ratio={target_pos_ratio}")
    if log_dataset_timestamp_stats:
        train_effective_rows = _log_timestamp_summary(
            "Train", train_rgs, row_level_split_ts, train_timestamp_filter)
        valid_effective_rows = _log_timestamp_summary(
            "Valid", valid_rgs, row_level_split_ts, valid_timestamp_filter)
        if not chronological_split:
            train_effective_rows = train_rows
            valid_effective_rows = valid_rows
        logging.info(
            "Effective dataset sample counts after split: "
            f"train={train_effective_rows}, valid={valid_effective_rows}, "
            f"total={train_effective_rows + valid_effective_rows}")

    train_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=shuffle_train,
        buffer_batches=buffer_batches,
        row_groups=train_rgs,
        clip_vocab=clip_vocab,
        drop_user_int_fids=drop_user_int_fids,
        return_din_full_seq=return_din_full_seq,
        din_full_seq_max_len=din_full_seq_max_len,
        positive_enriched_sampling=positive_enriched_sampling,
        target_pos_ratio=target_pos_ratio,
        timestamp_split=row_level_split_ts,
        timestamp_filter=train_timestamp_filter,
        separate_missing_embeddings=separate_missing_embeddings,
        use_user_hour_int_feature=use_user_hour_int_feature,
        user_hour_fid=user_hour_fid,
        use_user_weekday_int_feature=use_user_weekday_int_feature,
        user_weekday_fid=user_weekday_fid,
    )

    use_cuda = torch.cuda.is_available()
    _train_kw = {}
    if num_workers > 0:
        _train_kw['persistent_workers'] = True
        _train_kw['prefetch_factor'] = 2

    train_loader = DataLoader(
        train_dataset, batch_size=None,
        num_workers=num_workers, pin_memory=use_cuda, **_train_kw,
    )

    valid_dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_groups=valid_rgs,
        clip_vocab=clip_vocab,
        drop_user_int_fids=drop_user_int_fids,
        return_din_full_seq=return_din_full_seq,
        din_full_seq_max_len=din_full_seq_max_len,
        timestamp_split=row_level_split_ts,
        timestamp_filter=valid_timestamp_filter,
        separate_missing_embeddings=separate_missing_embeddings,
        use_user_hour_int_feature=use_user_hour_int_feature,
        user_hour_fid=user_hour_fid,
        use_user_weekday_int_feature=use_user_weekday_int_feature,
        user_weekday_fid=user_weekday_fid,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=None,
        num_workers=0, pin_memory=use_cuda,
    )

    logging.info(f"Parquet train: {train_rows} rows, valid: {valid_rows} rows, "
                 f"batch_size={batch_size}, buffer_batches={buffer_batches}")

    return train_loader, valid_loader, train_dataset
