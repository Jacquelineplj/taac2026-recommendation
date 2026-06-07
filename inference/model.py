"""PCVRHyFormer: A hybrid transformer model for post-click conversion rate prediction."""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, List, NamedTuple, Set, Tuple, Optional, Union

# Bucketize day/hour in Beijing time (UTC+8) — competition data is logged in CST.
TZ_OFFSET_SEC = 8 * 3600


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    item_timestamps: torch.Tensor  # [B] row-level Unix seconds, 0 for padding/missing
    seq_data: dict        # {domain: tensor [B, S, L]}
    seq_lens: dict        # {domain: tensor [B]}
    seq_time_buckets: dict  # {domain: tensor [B, L]}
    seq_timestamps: dict  # {domain: tensor [B, L]} Unix seconds, 0 for padding
    din_seq_data: Optional[dict] = None
    din_seq_lens: Optional[dict] = None
    din_seq_time_buckets: Optional[dict] = None
    din_seq_timestamps: Optional[dict] = None


class SimpleDenseNorm(nn.Module):
    """Smooth clip dense features, followed by a learnable affine transform."""

    def __init__(self, dim: int, clip_scale: float = 3.0) -> None:
        super().__init__()
        self.clip_scale = float(clip_scale)
        self.scale = nn.Parameter(torch.ones(1, dim))
        self.bias = nn.Parameter(torch.zeros(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        clip = torch.as_tensor(self.clip_scale, dtype=x.dtype, device=x.device)
        x = x / torch.sqrt(1.0 + (x / clip) ** 2)
        return self.scale.to(dtype=x.dtype) * x + self.bias.to(dtype=x.dtype)


class DenseFiLMEmbeddingModulator(nn.Module):
    """Generate FiLM parameters from per-position embedding+dense inputs."""

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        hidden_dim = max(16, int(emb_dim) * 2)
        self.net = nn.Sequential(
            nn.LayerNorm(int(emb_dim) + 1),
            nn.Linear(int(emb_dim) + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, int(emb_dim) * 2),
        )
        final_linear = self.net[-1]
        nn.init.zeros_(final_linear.weight)
        nn.init.zeros_(final_linear.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma_delta, beta = self.net(x).chunk(2, dim=-1)
        return gamma_delta, beta


class UserSparseDensePairResidual(nn.Module):
    """Builds a residual vector from paired user sparse ids and dense values.

    For each paired feature, weights the embedding by sign(x) * log1p(|x|)
    of the aligned dense value, mean-pools over non-padding positions,
    then projects the concatenated result to d_model.
    """

    def __init__(
        self,
        pair_specs: List[Tuple[int, int, int, int, int]],
        emb_dim: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.pair_specs = pair_specs
        self.emb_dim = emb_dim
        self.embs = nn.ModuleList([
            nn.Embedding(int(vs) + 1, emb_dim, padding_idx=0)
            for _, vs, _, _, _ in pair_specs
        ])
        self.proj = nn.Sequential(
            nn.Linear(len(pair_specs) * emb_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        user_int_feats: torch.Tensor,
        user_dense_feats: torch.Tensor,
    ) -> torch.Tensor:
        pooled = []
        for emb, (_, _, int_offset, dense_offset, length) in zip(self.embs, self.pair_specs):
            ids = user_int_feats[:, int_offset:int_offset + length].long()
            values = user_dense_feats[:, dense_offset:dense_offset + length]
            weights = torch.log1p(values.abs()) * values.sign()
            mask = (ids != 0).to(values.dtype)

            emb_all = emb(ids)
            weighted = emb_all * weights.unsqueeze(-1) * mask.unsqueeze(-1)
            count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled.append(weighted.sum(dim=1) / count)

        return F.silu(self.proj(torch.cat(pooled, dim=-1)))


class FeaturewiseDenseNorm(nn.Module):
    """Apply dense normalization per feature group, then once globally."""

    def __init__(self, feature_dims: List[int], clip_scale: float = 3.0) -> None:
        super().__init__()
        self.feature_dims = list(feature_dims)
        total_dim = sum(self.feature_dims)
        self.feature_norms = nn.ModuleList([
            SimpleDenseNorm(dim, clip_scale)
            for dim in self.feature_dims
        ])
        self.global_norm = SimpleDenseNorm(total_dim, clip_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, self.feature_dims, dim=-1)
        normed_chunks = [
            norm(chunk)
            for norm, chunk in zip(self.feature_norms, chunks)
        ]
        return self.global_norm(torch.cat(normed_chunks, dim=-1))


class HashedEmbedding(nn.Module):
    """Hashed id embedding with optional missing-id bucket and split hash tables."""

    _MULTIPLIERS = (1000003, 1000033, 1000037, 1000039)
    _OFFSETS = (9176, 17239, 104729, 1299709)

    def __init__(
        self,
        bucket_size: int,
        emb_dim: int,
        num_hashes: int = 2,
        padding_idx: int = 0,
        missing_idx: Optional[int] = None,
        per_hash_dim: Optional[int] = None,
        suppress_tail_projection: bool = False,
        low_freq_ids: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        if bucket_size <= 0:
            raise ValueError("bucket_size must be > 0")
        if num_hashes <= 0:
            raise ValueError("num_hashes must be > 0")
        self.bucket_size = int(bucket_size)
        self.num_hashes = int(num_hashes)
        self.emb_dim = int(emb_dim)
        self.padding_idx = int(padding_idx)
        self.suppress_tail_projection = bool(suppress_tail_projection)
        self.missing_idx = None if missing_idx is None else int(missing_idx)
        self.missing_bucket_idx = self.bucket_size + 1 if self.missing_idx is not None else None
        low_freq_sorted = sorted({int(x) for x in (low_freq_ids or []) if int(x) > 0})
        self.use_low_freq_unknown = len(low_freq_sorted) > 0
        if self.use_low_freq_unknown:
            # Place the low-freq unknown slot right after the missing slot (if any).
            base = self.bucket_size + 1 + (1 if self.missing_idx is not None else 0)
            self.unknown_idx = base
            self.num_rows = base + 1
        else:
            self.unknown_idx = None
            self.num_rows = (
                self.bucket_size + 2 if self.missing_idx is not None else self.bucket_size + 1
            )
        self.register_buffer(
            'low_freq_ids',
            torch.tensor(low_freq_sorted, dtype=torch.long),
            persistent=False,
        )
        self.per_hash_dim: Optional[int] = (
            int(per_hash_dim) if per_hash_dim is not None and int(per_hash_dim) > 0 else None
        )
        self.embeddings: Optional[nn.ModuleList] = None
        self.embedding: Optional[nn.Embedding] = None
        self.out_proj: nn.Module

        if self.num_hashes == 1:
            self.embedding = nn.Embedding(
                self.num_rows,
                self.emb_dim,
                padding_idx=self.padding_idx,
            )
            self.embeddings = None
            self.out_proj = nn.Identity()
            self.hash_emb_dim = self.emb_dim
            self.concat_output_dim = int(self.emb_dim)
        elif self.per_hash_dim is not None:
            internal = self.per_hash_dim * self.num_hashes
            self.embeddings = nn.ModuleList([
                nn.Embedding(
                    self.num_rows,
                    self.per_hash_dim,
                    padding_idx=self.padding_idx,
                )
                for _ in range(self.num_hashes)
            ])
            self.embedding = None
            self.hash_emb_dim = self.per_hash_dim
            self.concat_output_dim = int(internal)
            if self.suppress_tail_projection:
                self.out_proj = nn.Identity()
            else:
                self.out_proj = (
                    nn.Linear(internal, self.emb_dim, bias=False)
                    if internal != self.emb_dim
                    else nn.Identity()
                )
        else:
            if self.emb_dim % self.num_hashes != 0:
                raise ValueError("emb_dim must be divisible by num_hashes")
            self.hash_emb_dim = self.emb_dim // self.num_hashes
            self.embedding = nn.Embedding(
                self.num_rows,
                self.hash_emb_dim,
                padding_idx=self.padding_idx,
            )
            self.embeddings = None
            self.out_proj = nn.Identity()
            self.concat_output_dim = int(self.emb_dim)

    @property
    def weight(self) -> torch.nn.Parameter:
        if self.embedding is not None:
            return self.embedding.weight
        assert self.embeddings is not None
        return self.embeddings[0].weight

    def reset_parameters(self) -> None:
        if self.embedding is not None:
            nn.init.zeros_(self.embedding.weight.data)
        if self.embeddings is not None:
            for emb in self.embeddings:
                nn.init.zeros_(emb.weight.data)
        if isinstance(self.out_proj, nn.Linear):
            nn.init.xavier_normal_(self.out_proj.weight.data)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.long()
        is_low_freq: Optional[torch.Tensor] = None
        if self.use_low_freq_unknown and self.low_freq_ids.numel() > 0:
            lf = self.low_freq_ids.to(device=ids.device)
            positions = torch.searchsorted(lf, ids)
            safe_positions = positions.clamp(max=lf.numel() - 1)
            is_low_freq = (
                (ids > 0)
                & (positions < lf.numel())
                & (lf[safe_positions] == ids)
            )
        hashed_embs = []
        for i in range(self.num_hashes):
            mult = self._MULTIPLIERS[i % len(self._MULTIPLIERS)]
            offset = self._OFFSETS[i % len(self._OFFSETS)] + i * 15485863
            hashed = torch.remainder(ids * mult + offset, self.bucket_size) + 1
            hashed = hashed.masked_fill(ids == self.padding_idx, self.padding_idx)
            if self.missing_idx is not None and self.missing_bucket_idx is not None:
                hashed = hashed.masked_fill(ids == self.missing_idx, self.missing_bucket_idx)
            if is_low_freq is not None and self.unknown_idx is not None:
                hashed = torch.where(
                    is_low_freq,
                    torch.full_like(hashed, self.unknown_idx),
                    hashed,
                )
            if self.embeddings is not None:
                hashed_embs.append(self.embeddings[i](hashed))
            else:
                assert self.embedding is not None
                hashed_embs.append(self.embedding(hashed))
        out = torch.cat(hashed_embs, dim=-1)
        return self.out_proj(out)


class FrequentHashEmbedding(nn.Module):
    """Use a compact main table for frequent raw ids and hash the long tail."""

    def __init__(
        self,
        frequent_ids: List[int],
        main_dim: int,
        hash_bucket_size: int,
        hash_dim: int,
        padding_idx: int = 0,
        defer_hash_tail_projection: bool = False,
        frequent_hash_num_hashes: int = 1,
        frequent_hash_per_hash_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        frequent_ids = sorted({int(raw_id) for raw_id in frequent_ids if int(raw_id) > 0})
        if main_dim <= 0:
            raise ValueError("main_dim must be > 0")
        if hash_dim <= 0:
            raise ValueError("hash_dim must be > 0")
        self.main_dim = int(main_dim)
        self.hash_dim = int(hash_dim)
        self.padding_idx = int(padding_idx)
        self.defer_hash_tail_projection = bool(defer_hash_tail_projection)
        self.register_buffer(
            "frequent_ids",
            torch.tensor(frequent_ids, dtype=torch.long),
            persistent=True,
        )
        self.main_embedding = nn.Embedding(
            len(frequent_ids) + 1,
            self.main_dim,
            padding_idx=self.padding_idx,
        )
        if self.defer_hash_tail_projection:
            nh = max(1, int(frequent_hash_num_hashes))
            ph: Optional[int] = None
            if nh > 1 and frequent_hash_per_hash_dim is not None:
                ph_i = int(frequent_hash_per_hash_dim)
                if ph_i > 0:
                    ph = ph_i
            self.hash_embedding = HashedEmbedding(
                bucket_size=int(hash_bucket_size),
                emb_dim=int(hash_dim),
                num_hashes=nh,
                padding_idx=self.padding_idx,
                per_hash_dim=ph,
                suppress_tail_projection=True,
            )
            cdim = int(self.hash_embedding.concat_output_dim)
            self.hash_project = (
                nn.Linear(cdim, self.main_dim, bias=False)
                if cdim != self.main_dim
                else nn.Identity()
            )
        else:
            self.hash_embedding = HashedEmbedding(
                bucket_size=int(hash_bucket_size),
                emb_dim=self.hash_dim,
                num_hashes=1,
                padding_idx=self.padding_idx,
                per_hash_dim=None,
                suppress_tail_projection=False,
            )
            self.hash_project = nn.Linear(self.hash_dim, self.main_dim, bias=False)

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.main_embedding.weight

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.main_embedding.weight.data)
        self.main_embedding.weight.data[0, :] = 0
        self.hash_embedding.reset_parameters()
        if isinstance(self.hash_project, nn.Linear):
            nn.init.xavier_normal_(self.hash_project.weight.data)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.long()
        frequent_ids = self.frequent_ids.to(device=ids.device)
        if frequent_ids.numel() > 0:
            positions = torch.searchsorted(frequent_ids, ids)
            safe_positions = positions.clamp(max=frequent_ids.numel() - 1)
            matched = (
                (ids > 0)
                & (positions < frequent_ids.numel())
                & (frequent_ids[safe_positions] == ids)
            )
            main_ids = torch.where(
                matched,
                safe_positions + 1,
                torch.zeros_like(safe_positions),
            )
        else:
            matched = torch.zeros_like(ids, dtype=torch.bool)
            main_ids = torch.zeros_like(ids)

        main_emb = self.main_embedding(main_ids)
        hash_emb = self.hash_project(self.hash_embedding(ids))
        out = torch.where(matched.unsqueeze(-1), main_emb, hash_emb)
        return out.masked_fill((ids == self.padding_idx).unsqueeze(-1), 0.0)


def _embedding_dim_for_vocab(
    vocab_size: int,
    emb_dim: int,
    use_large_vocab_emb_dim: bool,
    large_vocab_emb_threshold: int,
    large_vocab_emb_dim: int,
) -> int:
    """Return the per-feature embedding dim, shrinking large vocab tables."""
    if use_large_vocab_emb_dim and int(vocab_size) > int(large_vocab_emb_threshold):
        return int(large_vocab_emb_dim)
    return int(emb_dim)


SMALL_CARDINALITY_EMB_DIM_BY_FID: Dict[int, int] = {
    1: 8,
    17: 4,
    32: 8,
    33: 4,
    49: 4,
    50: 4,
    58: 4,
    60: 4,
    81: 4,
    89: 8,
    90: 4,
    91: 4,
    92: 4,
    94: 8,
    108: 8,
    109: 4,
}
SMALL_CARDINALITY_EMB_DIM_BY_FID.update({fid: 4 for fid in range(95, 108)})

MEDIUM_CARDINALITY_EMB_DIM_BY_FID: Dict[int, int] = {
    9: 16,
    10: 24,
    13: 8,
    15: 40,
    21: 48,
    25: 8,
    28: 16,
    30: 32,
    35: 48,
    40: 8,
    41: 8,
    46: 8,
    48: 24,
    53: 32,
    54: 48,
    55: 16,
    56: 40,
    57: 24,
    59: 8,
    62: 8,
    63: 16,
    64: 16,
    65: 32,
    66: 40,
    68: 8,
    70: 32,
    75: 16,
    77: 24,
    78: 48,
    79: 56,
    80: 8,
    82: 16,
    83: 16,
    93: 16,
}


# fids representing action types in seq. When use_action_type_as_seq_bias is on,
# these are excluded from the seq projection input and instead projected to
# d_model and added onto the projected seq token embedding.
ACTION_TYPE_FIDS: Tuple[int, ...] = (40, 68, 28, 17)


def _per_fid_cardinality_override_dim(
    fid: Optional[int],
    use_small_cardinality_emb_dims: bool,
    use_medium_cardinality_emb_dims: bool,
) -> Optional[int]:
    if fid is None:
        return None
    if use_small_cardinality_emb_dims and fid in SMALL_CARDINALITY_EMB_DIM_BY_FID:
        return SMALL_CARDINALITY_EMB_DIM_BY_FID[fid]
    if use_medium_cardinality_emb_dims and fid in MEDIUM_CARDINALITY_EMB_DIM_BY_FID:
        return MEDIUM_CARDINALITY_EMB_DIM_BY_FID[fid]
    return None


def _embedding_dim_for_feature(
    vocab_size: int,
    emb_dim: int,
    use_large_vocab_emb_dim: bool,
    large_vocab_emb_threshold: int,
    large_vocab_emb_dim: int,
    emb_dim_override: Optional[int] = None,
) -> int:
    """Return per-feature embedding dim, allowing explicit fid overrides."""
    if emb_dim_override is not None:
        if int(emb_dim_override) <= 0:
            raise ValueError("emb_dim_override must be > 0")
        return int(emb_dim_override)
    return _embedding_dim_for_vocab(
        vocab_size,
        emb_dim,
        use_large_vocab_emb_dim,
        large_vocab_emb_threshold,
        large_vocab_emb_dim,
    )


class ResidualBranchScale(nn.Module):
    """Learnable diagonal scale applied to a residual branch output."""

    def __init__(self, d_model: int, init_value: float = 1e-4) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.full((d_model,), float(init_value)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale.to(dtype=x.dtype, device=x.device)


class QuantileTrendEncoder(nn.Module):
    """Encode three 10-dim rank/quantile vectors into one NS token."""

    def __init__(self, d_model: int, mid_dim: Optional[int] = None) -> None:
        super().__init__()
        mid_dim = mid_dim or max(8, d_model // 2)
        self.conv1 = nn.Conv1d(3, mid_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(mid_dim, d_model, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.norm = nn.LayerNorm(d_model)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.shape[0], 3, 10)
        x = F.silu(self.conv1(x))
        x = self.conv2(x)
        x = self.pool(x).squeeze(-1)
        return self.norm(x)


class DenseGroupProjector(nn.Module):
    """Project semantic dense feature groups into multiple NS tokens."""

    EMB_FIDS = (61, 87)
    STAT_FIDS = (62, 63, 64, 65, 66)
    QUANTILE_FIDS = (89, 90, 91)

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        d_model: int,
        stat_clip: float = 18_000_000.0,
        stat_input_is_logged: bool = False,
        include_stat_group: bool = True,
    ) -> None:
        super().__init__()
        self.feature_specs = {
            fid: (offset, length) for fid, offset, length in feature_specs
        }
        self.stat_clip = float(stat_clip)
        self.stat_input_is_logged = bool(stat_input_is_logged)
        self.include_stat_group = bool(include_stat_group)

        emb_dim = self._group_dim(self.EMB_FIDS)
        stat_dim = self._group_dim(self.STAT_FIDS)
        quantile_dim = self._group_dim(self.QUANTILE_FIDS)
        if emb_dim <= 0 or (self.include_stat_group and stat_dim <= 0) or quantile_dim != 30:
            raise ValueError(
                "DenseGroupProjector expects dense fids 61,87; "
                "optionally 62-66; and 89-91 with total quantile dim 30, got "
                f"emb_dim={emb_dim}, stat_dim={stat_dim}, quantile_dim={quantile_dim}")

        self.emb_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
        )
        if self.include_stat_group:
            self.stat_proj = nn.Sequential(
                nn.Linear(stat_dim, d_model),
                nn.LayerNorm(d_model),
            )
        self.quantile_encoder = QuantileTrendEncoder(d_model)

    def _group_dim(self, fids: Tuple[int, ...]) -> int:
        return sum(self.feature_specs[fid][1] for fid in fids if fid in self.feature_specs)

    def _slice(self, x: torch.Tensor, fid: int) -> torch.Tensor:
        offset, length = self.feature_specs[fid]
        return x[:, offset:offset + length]

    def _concat_group(self, x: torch.Tensor, fids: Tuple[int, ...]) -> torch.Tensor:
        return torch.cat([self._slice(x, fid) for fid in fids], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb_chunks = [
            F.normalize(self._slice(x, fid), p=2, dim=-1, eps=1e-6)
            for fid in self.EMB_FIDS
        ]
        emb_tok = F.silu(self.emb_proj(torch.cat(emb_chunks, dim=-1)))

        quantile_x = self._concat_group(x, self.QUANTILE_FIDS)
        quantile_tok = F.silu(self.quantile_encoder(quantile_x))

        tokens = [emb_tok]
        if self.include_stat_group:
            stat_x = self._concat_group(x, self.STAT_FIDS)
            if not self.stat_input_is_logged:
                stat_x = torch.log1p(stat_x.clamp(min=0.0, max=self.stat_clip))
            tokens.append(F.silu(self.stat_proj(stat_x)))
        tokens.append(quantile_tok)

        return torch.stack(tokens, dim=1)


def _dense_fid_slices(
    feature_specs: Optional[List[Tuple[int, int, int]]],
    fids: Tuple[int, ...],
) -> List[Tuple[int, int]]:
    if not feature_specs:
        return []
    wanted = set(fids)
    return [
        (offset, length)
        for fid, offset, length in feature_specs
        if fid in wanted
    ]


def _log_transform_dense_slices(
    x: torch.Tensor,
    slices: List[Tuple[int, int]],
) -> torch.Tensor:
    if not slices:
        return x
    x = x.clone()
    for offset, length in slices:
        x[:, offset:offset + length] = torch.log1p(
            x[:, offset:offset + length].clamp(min=0.0))
    return x


def _drop_dense_slices(
    x: torch.Tensor,
    slices: List[Tuple[int, int]],
) -> torch.Tensor:
    if not slices:
        return x
    excluded = {
        idx
        for offset, length in slices
        for idx in range(offset, offset + length)
    }
    keep_indices = [
        idx for idx in range(x.shape[1])
        if idx not in excluded
    ]
    return x[:, keep_indices]


def _pool_int_feature_embedding(
    int_feats: torch.Tensor,
    dense_feats: Optional[torch.Tensor],
    emb_layer: nn.Module,
    offset: int,
    length: int,
    dense_weight_spec: Optional[Tuple[int, int]],
    dense_weight_log_tau: Optional[torch.Tensor] = None,
    dense_weight_norm: Optional[nn.Module] = None,
    dense_film_spec: Optional[Tuple[int, int]] = None,
    dense_film_modulator: Optional[DenseFiLMEmbeddingModulator] = None,
) -> torch.Tensor:
    """Embed one int feature, optionally using aligned dense values before pooling."""
    if length == 1:
        return emb_layer(int_feats[:, offset].long())

    vals = int_feats[:, offset:offset + length].long()
    emb_all = emb_layer(vals)
    mask = (vals != 0).to(dtype=emb_all.dtype)
    mean_count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean_emb = (emb_all * mask.unsqueeze(-1)).sum(dim=1) / mean_count

    if (
        dense_feats is not None
        and dense_film_spec is not None
        and dense_film_modulator is not None
    ):
        dense_offset, dense_length = dense_film_spec
        if dense_length == length:
            dense_values = dense_feats[:, dense_offset:dense_offset + dense_length]
            dense_values = dense_values.to(dtype=emb_all.dtype)
            dense_values = torch.log1p(dense_values.clamp(min=0.0))
            dense_values = dense_values * mask
            film_input = torch.cat([emb_all, dense_values.unsqueeze(-1)], dim=-1)
            gamma_delta, beta = dense_film_modulator(film_input)
            modulated_emb = emb_all * (1.0 + gamma_delta) + beta
            return (modulated_emb * mask.unsqueeze(-1)).sum(dim=1) / mean_count

    if dense_feats is None or dense_weight_spec is None:
        return mean_emb

    dense_offset, dense_length = dense_weight_spec
    if dense_length != length:
        return mean_emb

    scores = dense_feats[:, dense_offset:dense_offset + dense_length].to(dtype=emb_all.dtype)
    if dense_weight_norm is not None:
        scores = dense_weight_norm(scores)
    if dense_weight_log_tau is None:
        tau = torch.ones((), dtype=emb_all.dtype, device=emb_all.device)
    else:
        tau = F.softplus(dense_weight_log_tau).to(dtype=emb_all.dtype, device=emb_all.device)
        tau = tau.clamp(min=1e-4)
    scores = scores / tau

    valid = vals != 0
    scores = scores.masked_fill(~valid, -torch.finfo(scores.dtype).max)
    weights = torch.softmax(scores, dim=1).to(dtype=emb_all.dtype) * mask
    weight_sum = weights.sum(dim=1, keepdim=True)
    weighted_emb = (emb_all * (weights / weight_sum.clamp(min=1e-6)).unsqueeze(-1)).sum(dim=1)
    use_weighted = (weight_sum > 0).to(dtype=emb_all.dtype)
    return weighted_emb * use_weighted + mean_emb * (1.0 - use_weighted)


def _presence_int_feature_embedding(
    int_feats: torch.Tensor,
    emb_layer: nn.Embedding,
    offset: int,
    length: int,
) -> torch.Tensor:
    """Embed whether an int feature has any non-zero value."""
    vals = int_feats[:, offset:offset + length]
    ids = (vals != 0).any(dim=1).long()
    return emb_layer(ids)


def _frequent_feature_entry(
    frequent_id_maps: Optional[Dict[str, Any]],
    feature_group: str,
    fid: Optional[int],
) -> Optional[Dict[str, Any]]:
    if frequent_id_maps is None or fid is None:
        return None
    features = frequent_id_maps.get('features', frequent_id_maps)
    entry = (
        features.get(f"{feature_group}:{int(fid)}")
        if isinstance(features, dict) else None
    )
    return entry if isinstance(entry, dict) else None


def _hashed_low_freq_ids_for(
    hashed_low_freq_id_maps: Optional[Dict[str, Any]],
    feature_group: str,
    fid: Optional[int],
) -> List[int]:
    """Return the list of low-frequency ids for (feature_group, fid), or []."""
    if hashed_low_freq_id_maps is None or fid is None:
        return []
    features = hashed_low_freq_id_maps.get('features', hashed_low_freq_id_maps)
    if not isinstance(features, dict):
        return []
    entry = features.get(f"{feature_group}:{int(fid)}")
    if not isinstance(entry, dict):
        return []
    raw_ids = entry.get('ids', [])
    if not isinstance(raw_ids, list):
        return []
    return [int(x) for x in raw_ids if int(x) > 0]


# ═══════════════════════════════════════════════════════════════════════════════
# Rotary Position Embedding (RoPE)
# ═══════════════════════════════════════════════════════════════════════════════


class RotaryEmbedding(nn.Module):
    """Precomputes and caches RoPE cos/sin values.

    Attributes:
        dim: Rotary embedding dimension.
        max_seq_len: Maximum sequence length for cache.
        base: Base frequency for rotary encoding.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inv_freq: (dim // 2,)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)

        # Precompute cache
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, dim)
        self.register_buffer('cos_cached', emb.cos().unsqueeze(0), persistent=False)  # (1, seq_len, dim)
        self.register_buffer('sin_cached', emb.sin().unsqueeze(0), persistent=False)  # (1, seq_len, dim)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes cos/sin values for the given sequence length.

        Returns pre-computed slices from the cache. The cache is built once
        in __init__ with max_seq_len; no runtime expansion is performed so
        that the forward pass remains compatible with torch.compile().
        """
        cos = self.cos_cached[:, :seq_len, :].to(device)
        sin = self.sin_cached[:, :seq_len, :].to(device)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Swaps and negates the first and second halves of the last dimension."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rope_to_tensor(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies Rotary Position Embedding to a single tensor.

    Args:
        x: (B, num_heads, L, head_dim)
        cos: (1, L_max, head_dim) or (B, L, head_dim) for batch-specific positions.
        sin: Same shape as cos.

    Returns:
        Rotated tensor of shape (B, num_heads, L, head_dim).
    """
    L = x.shape[2]
    cos_ = cos[:, :L, :].unsqueeze(1)  # (*, 1, L, head_dim)
    sin_ = sin[:, :L, :].unsqueeze(1)
    return x * cos_ + rotate_half(x) * sin_


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Basic Components
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLU(nn.Module):
    """SwiGLU activation: x1 * SiLU(x2)."""

    def __init__(self, d_model: int, hidden_mult: int = 4) -> None:
        super().__init__()
        hidden_dim = d_model * hidden_mult
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x


# ═══════════════════════════════════════════════════════════════════════════════
# HSTU-Style Relative Temporal Attention Bias
# ═══════════════════════════════════════════════════════════════════════════════

# Bucket boundaries copied from dataset.py to avoid circular import.
HSTU_BUCKET_BOUNDARIES = [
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
]
NUM_HSTU_BUCKETS = len(HSTU_BUCKET_BOUNDARIES) + 2  # 0=padding, 1..65=buckets


class HSTURelativeTimeBias(nn.Module):
    """HSTU-style bucketed temporal attention bias, shared across heads."""

    def __init__(self, num_buckets: int):
        super().__init__()
        self.bias_embedding = nn.Embedding(num_buckets, 1, padding_idx=0)
        nn.init.zeros_(self.bias_embedding.weight)

    def forward(self, bucket_ids: torch.Tensor) -> torch.Tensor:
        """Lookup bias from bucket ids.

        Args:
            bucket_ids: (B, Lq, Lk) for self-attn, or (B, Lk) for cross-attn.

        Returns:
            (B, 1, Lq, Lk) or (B, 1, 1, Lk) bias tensor.
        """
        bias = self.bias_embedding(bucket_ids).squeeze(-1)
        if bias.dim() == 2:  # cross-attn: (B, Lk) -> (B, 1, 1, Lk)
            return bias.unsqueeze(1).unsqueeze(1)
        return bias.unsqueeze(1)  # self-attn: (B, Lq, Lk) -> (B, 1, Lq, Lk)


def compute_pairwise_time_buckets(
    q_timestamps: torch.Tensor,
    k_timestamps: torch.Tensor,
    bucket_boundaries: torch.Tensor,
) -> torch.Tensor:
    """Compute bucketed |q_ts[i] - k_ts[j]| for pairwise temporal bias.

    Args:
        q_timestamps: (B, Lq) int64.
        k_timestamps: (B, Lk) int64.
        bucket_boundaries: (num_bounds,) float32 sorted.

    Returns:
        (B, Lq, Lk) int64 bucket IDs. 0 = padding.
    """
    abs_diff = (q_timestamps.float().unsqueeze(2)
                - k_timestamps.float().unsqueeze(1)).abs()
    bucket_ids = torch.bucketize(abs_diff, bucket_boundaries) + 1
    padding_mask = (q_timestamps == 0).unsqueeze(2) | (k_timestamps == 0).unsqueeze(1)
    bucket_ids.masked_fill_(padding_mask, 0)
    return bucket_ids


def compute_cross_time_buckets(
    item_timestamps: torch.Tensor,
    seq_timestamps: torch.Tensor,
    bucket_boundaries: torch.Tensor,
) -> torch.Tensor:
    """Compute cross-attn time buckets: (current_ts - seq_ts).

    Args:
        item_timestamps: (B,) current sample timestamps.
        seq_timestamps: (B, L) sequence timestamps.
        bucket_boundaries: (num_bounds,) float32 sorted.

    Returns:
        (B, L) int64 bucket IDs. 0 = padding.
    """
    diff = (item_timestamps.float().unsqueeze(1)
            - seq_timestamps.float()).clamp(min=0)
    bucket_ids = torch.bucketize(diff, bucket_boundaries) + 1
    bucket_ids.masked_fill_(seq_timestamps == 0, 0)
    return bucket_ids


class RoPEMultiheadAttention(nn.Module):
    """Multi-head attention with Rotary Position Embedding support.

    Manually projects Q/K/V and reshapes for multi-head, then injects RoPE
    after projection and before dot-product. Uses F.scaled_dot_product_attention
    for efficient computation.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        rope_on_q: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope_on_q = rope_on_q
        self.dropout = dropout

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.W_g = nn.Linear(d_model, d_model)

        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, 1.0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        q_rope_cos: Optional[torch.Tensor] = None,
        q_rope_sin: Optional[torch.Tensor] = None,
        need_weights: bool = False,
        temporal_bias: Optional[torch.Tensor] = None,
    ) -> tuple:
        """Computes multi-head attention with optional RoPE.

        Args:
            query: (B, Lq, D)
            key: (B, Lk, D)
            value: (B, Lk, D)
            key_padding_mask: (B, Lk), True indicates padding positions.
            attn_mask: (Lq, Lk) or (B*num_heads, Lq, Lk), additive mask.
            rope_cos: (1, L, head_dim), RoPE for KV side (also used for Q
                unless q_rope_* is provided).
            rope_sin: Same shape as rope_cos.
            q_rope_cos: (B, Lq, head_dim) or (1, Lq, head_dim), Q-specific
                RoPE for cross-attention with gathered positions.
            q_rope_sin: Same shape as q_rope_cos.
            need_weights: Compatibility parameter, not used.
            temporal_bias: (B, 1, Lq, Lk) or (B, 1, 1, Lk), HSTU temporal
                attention bias added to scores. When present, masks use float
                format (0/-inf) instead of bool.

        Returns:
            Tuple of (output, None).
        """
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        # 1. Linear projection
        Q = self.W_q(query)  # (B, Lq, D)
        K = self.W_k(key)    # (B, Lk, D)
        V = self.W_v(value)  # (B, Lk, D)

        # 2. Reshape to (B, num_heads, L, head_dim)
        Q = Q.view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. Apply RoPE independently to Q and K
        if rope_cos is not None and rope_sin is not None:
            # K always uses rope_cos/rope_sin (KV-side positional encoding)
            K = apply_rope_to_tensor(K, rope_cos, rope_sin)

            if self.rope_on_q:
                # Q side: prefer dedicated q_rope_cos/sin (top_k positions in LongerEncoder cross-attn)
                q_cos = q_rope_cos if q_rope_cos is not None else rope_cos
                q_sin = q_rope_sin if q_rope_sin is not None else rope_sin
                Q = apply_rope_to_tensor(Q, q_cos, q_sin)

        # 4. Convert key_padding_mask to SDPA format
        # When temporal_bias is present, use float masks (0/-inf) so bias can
        # be added arithmetically; otherwise keep bool masks for efficiency.
        use_float_mask = temporal_bias is not None

        sdpa_attn_mask = None
        if key_padding_mask is not None:
            if use_float_mask:
                float_mask = torch.zeros(B, 1, 1, Lk, device=query.device, dtype=query.dtype)
                float_mask.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
                sdpa_attn_mask = float_mask.expand(B, self.num_heads, Lq, Lk)
            else:
                # key_padding_mask: (B, Lk), True = padding
                # SDPA expects (B, 1, 1, Lk) bool mask, True = attend
                sdpa_attn_mask = ~key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
                sdpa_attn_mask = sdpa_attn_mask.expand(B, self.num_heads, Lq, Lk)

        if attn_mask is not None:
            if use_float_mask:
                float_attn = attn_mask.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
                if sdpa_attn_mask is not None:
                    sdpa_attn_mask = sdpa_attn_mask + float_attn
                else:
                    sdpa_attn_mask = float_attn
            else:
                # attn_mask: additive float mask (Lq, Lk), -inf means do not attend
                # Convert to bool: positions that are not -inf are True
                bool_attn = (attn_mask == 0)  # (Lq, Lk)
                bool_attn = bool_attn.unsqueeze(0).unsqueeze(0).expand(B, self.num_heads, Lq, Lk)
                if sdpa_attn_mask is not None:
                    sdpa_attn_mask = sdpa_attn_mask & bool_attn
                else:
                    sdpa_attn_mask = bool_attn

        # Add temporal bias to attention scores
        if temporal_bias is not None:
            tb = temporal_bias.expand(B, self.num_heads, Lq, Lk)
            if sdpa_attn_mask is not None:
                sdpa_attn_mask = sdpa_attn_mask + tb
            else:
                sdpa_attn_mask = tb

        # 5. Scaled Dot-Product Attention
        dropout_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=sdpa_attn_mask,
            dropout_p=dropout_p,
        )  # (B, num_heads, Lq, head_dim)

        # Replace NaN from all-padding softmax with 0 (zero vectors preserve original input via residual)
        out = torch.nan_to_num(out, nan=0.0)

        # 6. Reshape back and output projection
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        G = self.W_g(query)
        out = out * torch.sigmoid(G)
        out = self.W_o(out)

        return out, None


class CrossAttention(nn.Module):
    """Cross-attention module.

    Query comes from global tokens (Q tokens), Key/Value comes from sequence
    tokens. Only applies RoPE to KV side (rope_on_q=False).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        ln_mode: str = 'pre',
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.ln_mode = ln_mode
        self.residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )

        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=False,
        )

        if ln_mode in ['pre', 'post']:
            self.norm_q = nn.LayerNorm(d_model)
            self.norm_kv = nn.LayerNorm(d_model)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        temporal_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Computes cross-attention between query tokens and sequence tokens.

        Args:
            query: (B, Nq, D), query tokens.
            key_value: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), KV-side RoPE cosine values.
            rope_sin: (1, L, head_dim), KV-side RoPE sine values.
            temporal_bias: Optional HSTU temporal bias for attention scores.

        Returns:
            Output tensor of shape (B, Nq, D).
        """
        residual = query

        if self.ln_mode == 'pre':
            query = self.norm_q(query)
            key_value = self.norm_kv(key_value)

        out, _ = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            temporal_bias=temporal_bias,
        )

        if self.residual_scale is not None:
            out = self.residual_scale(out)
        out = residual + out

        if self.ln_mode == 'post':
            out = self.norm_q(out)

        return out


class RankMixerBlock(nn.Module):
    """HyFormer Query Boosting block.

    Performs three steps:
    1. Token Mixing: Parameter-free tensor reshaping.
    2. Per-token FFN: Shared-parameter feedforward network.
    3. Residual connection: Q_boost = Q + Q_e.

    Constraint: d_model must be divisible by n_total in 'full' mode.
    """

    def __init__(
        self,
        d_model: int,
        n_total: int,  # T = Nq + Nns
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mode: str = 'full',  # 'full' | 'ffn_only' | 'none'
        use_unshared_ffn: bool = False,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.T = n_total
        self.D = d_model
        self.mode = mode
        self.use_unshared_ffn = bool(use_unshared_ffn)
        self.residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale and mode != 'none' else None
        )

        if mode == 'none':
            # Pure identity mapping, no submodules created
            return

        if mode == 'full':
            if d_model % n_total != 0:
                raise ValueError(
                    f"d_model={d_model} must be divisible by T={n_total} for token mixing."
                )
            self.d_sub = d_model // n_total

        # Per-token FFN used by both 'full' and 'ffn_only'. By default all
        # tokens share parameters; optionally each token gets an independent FFN.
        if self.use_unshared_ffn:
            self.token_ffns = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * hidden_mult),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * hidden_mult, d_model),
                )
                for _ in range(n_total)
            ])
        else:
            self.norm = nn.LayerNorm(d_model)
            self.fc1 = nn.Linear(d_model, d_model * hidden_mult)
            self.fc2 = nn.Linear(d_model * hidden_mult, d_model)
            self.dropout = nn.Dropout(dropout)
        # Post-LN after residual to stabilize stacked block outputs
        self.post_norm = nn.LayerNorm(d_model)

    def token_mixing(self, Q: torch.Tensor) -> torch.Tensor:
        """Performs parameter-free token mixing via reshape and transpose.

        Steps:
        1. Splits channels into T subspaces: (B, T, D) -> (B, T, T, d_sub).
        2. Swaps token and subspace axes: (B, token, h, d_sub) -> (B, h, token, d_sub).
        3. Flattens back: (B, T, D).

        Args:
            Q: (B, T, D)

        Returns:
            Mixed tensor of shape (B, T, D).
        """
        B, T, D = Q.shape

        # (B, T, D) -> (B, T, T, d_sub)
        Q_split = Q.view(B, T, self.T, self.d_sub)

        # (B, token, h, d_sub) -> (B, h, token, d_sub)
        Q_rewired = Q_split.transpose(1, 2).contiguous()

        # (B, T, T, d_sub) -> (B, T, D)
        Q_hat = Q_rewired.view(B, T, D)
        return Q_hat

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        """Applies query boosting: token mixing, FFN, and residual connection.

        Args:
            Q: (B, T, D) where T = Nq + Nns.

        Returns:
            Boosted tensor of shape (B, T, D).
        """
        if self.mode == 'none':
            return Q

        # Token Mixing (parameter-free rewire) or identity
        if self.mode == 'full':
            Q_hat = self.token_mixing(Q)
        else:  # 'ffn_only'
            Q_hat = Q

        # Per-token FFN
        if self.use_unshared_ffn:
            Q_e = torch.stack([
                ffn(Q_hat[:, i, :])
                for i, ffn in enumerate(self.token_ffns)
            ], dim=1)
        else:
            x = self.norm(Q_hat)
            x = self.fc1(x)
            x = F.gelu(x)
            x = self.dropout(x)
            Q_e = self.fc2(x)

        # Residual from original Q
        if self.residual_scale is not None:
            Q_e = self.residual_scale(Q_e)
            return Q + Q_e
        Q_boost = Q + Q_e
        Q_boost = self.post_norm(Q_boost)
        return Q_boost


class DiceActivation(nn.Module):
    """DIN-style Dice activation over the last dimension."""

    def __init__(self, input_dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(input_dim, eps=eps)
        self.alpha = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        x_flat = x.reshape(-1, original_shape[-1])
        prob = torch.sigmoid(self.bn(x_flat)).view(original_shape)
        return prob * x + (1.0 - prob) * self.alpha * x


class MultiSeqQueryGenerator(nn.Module):
    """Multi-sequence query generation module.

    Generates Q tokens independently for each sequence:
    For each sequence i:
        GlobalInfo_i = Concat(F1..FM, Pool(Seq_i))
        Q_i = [FFN_{i,1}(GlobalInfo_i), ..., FFN_{i,N}(GlobalInfo_i)]
    """

    def __init__(
        self,
        d_model: int,
        num_ns: int,
        num_queries: int,
        num_sequences: int,
        hidden_mult: int = 4,
        use_seq_senet_pooling: bool = False,
        seq_senet_reduction: int = 4,
        use_query_context_film_pooling: bool = False,
        num_user_context_tokens: int = 0,
        num_item_context_tokens: int = 0,
        use_query_seq_din_pooling: bool = False,
        query_seq_din_hidden_mult: int = 2,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.num_sequences = num_sequences
        self.d_model = d_model
        self.use_seq_senet_pooling = bool(use_seq_senet_pooling)
        self.use_query_context_film_pooling = bool(use_query_context_film_pooling)
        self.use_query_seq_din_pooling = bool(use_query_seq_din_pooling)
        self.num_user_context_tokens = int(num_user_context_tokens)
        self.num_item_context_tokens = int(num_item_context_tokens)
        if self.use_query_seq_din_pooling and self.use_seq_senet_pooling:
            raise ValueError(
                "use_query_seq_din_pooling and use_seq_senet_pooling are "
                "mutually exclusive")
        if self.use_query_seq_din_pooling:
            if self.num_item_context_tokens <= 0:
                raise ValueError(
                    "num_item_context_tokens must be positive when "
                    "use_query_seq_din_pooling=True")
            if query_seq_din_hidden_mult <= 0:
                raise ValueError("query_seq_din_hidden_mult must be > 0")
        if self.use_query_context_film_pooling:
            if not self.use_seq_senet_pooling:
                raise ValueError(
                    "use_query_context_film_pooling requires "
                    "use_seq_senet_pooling=True")
            if self.num_user_context_tokens <= 0 or self.num_item_context_tokens <= 0:
                raise ValueError(
                    "num_user_context_tokens and num_item_context_tokens must be "
                    "positive when use_query_context_film_pooling=True")
            if self.num_user_context_tokens + self.num_item_context_tokens > num_ns:
                raise ValueError(
                    "Context token counts exceed total number of NS tokens")

        global_info_dim = (num_ns + 1) * d_model

        # LayerNorm on global_info to prevent gradient explosion from large-dim concat
        self.global_info_norm = nn.LayerNorm(global_info_dim)

        # Each sequence has N independent FFNs
        self.query_ffns_per_seq = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(global_info_dim, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                for _ in range(num_queries)
            ])
            for _ in range(num_sequences)
        ])

        if self.use_seq_senet_pooling:
            reduction = max(1, int(seq_senet_reduction))
            hidden_dim = max(4, d_model // reduction)
            self.query_seq_senet_scorers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_sequences)
            ])

            if self.use_query_context_film_pooling:
                self.user_context_proj = nn.Sequential(
                    nn.LayerNorm(self.num_user_context_tokens * d_model),
                    nn.Linear(self.num_user_context_tokens * d_model, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                self.item_context_proj = nn.Sequential(
                    nn.LayerNorm(self.num_item_context_tokens * d_model),
                    nn.Linear(self.num_item_context_tokens * d_model, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                self.query_context_proj = nn.Sequential(
                    nn.LayerNorm(3 * d_model),
                    nn.Linear(3 * d_model, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(d_model * hidden_mult, d_model),
                    nn.LayerNorm(d_model),
                )
                self.query_context_films = nn.ModuleList([
                    nn.Sequential(
                        nn.LayerNorm(3 * d_model),
                        nn.Linear(3 * d_model, d_model * hidden_mult),
                        nn.SiLU(),
                        nn.Linear(d_model * hidden_mult, 2 * d_model),
                    )
                    for _ in range(num_sequences)
                ])

        if self.use_query_seq_din_pooling:
            din_hidden_dim = max(16, d_model * int(query_seq_din_hidden_mult))
            self.din_item_context_proj = nn.Sequential(
                nn.LayerNorm(self.num_item_context_tokens * d_model),
                nn.Linear(self.num_item_context_tokens * d_model, d_model * hidden_mult),
                nn.SiLU(),
                nn.Linear(d_model * hidden_mult, d_model),
                nn.LayerNorm(d_model),
            )
            self.query_seq_din_scorers = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(4 * d_model),
                    nn.Linear(4 * d_model, din_hidden_dim),
                    DiceActivation(din_hidden_dim),
                    nn.Linear(din_hidden_dim, din_hidden_dim // 2),
                    DiceActivation(din_hidden_dim // 2),
                    nn.Linear(din_hidden_dim // 2, 1),
                )
                for _ in range(num_sequences)
            ])

    def _build_query_context(self, ns_tokens: torch.Tensor) -> Optional[torch.Tensor]:
        """Builds a user-item context vector for context-conditioned pooling."""
        if not self.use_query_context_film_pooling:
            return None

        B = ns_tokens.shape[0]
        user_end = self.num_user_context_tokens
        item_end = user_end + self.num_item_context_tokens
        user_tokens = ns_tokens[:, :user_end, :]
        item_tokens = ns_tokens[:, user_end:item_end, :]

        user_ctx = self.user_context_proj(user_tokens.reshape(B, -1))
        item_ctx = self.item_context_proj(item_tokens.reshape(B, -1))
        context = torch.cat([user_ctx, item_ctx, user_ctx * item_ctx], dim=-1)
        return self.query_context_proj(context)

    def _build_din_item_context(self, ns_tokens: torch.Tensor) -> Optional[torch.Tensor]:
        """Builds the target item vector used by DIN sequence pooling."""
        if not self.use_query_seq_din_pooling:
            return None

        B = ns_tokens.shape[0]
        user_end = self.num_user_context_tokens
        item_end = user_end + self.num_item_context_tokens
        item_tokens = ns_tokens[:, user_end:item_end, :]
        return self.din_item_context_proj(item_tokens.reshape(B, -1))

    def _pool_sequence(
        self,
        seq_tokens: torch.Tensor,
        seq_padding_mask: torch.Tensor,
        seq_idx: int,
        query_context: Optional[torch.Tensor] = None,
        din_item_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pool sequence tokens for query generation."""
        valid_mask = ~seq_padding_mask  # True = valid
        if self.use_query_seq_din_pooling:
            if din_item_context is None:
                raise ValueError(
                    "din_item_context is required for DIN sequence pooling")
            item_query = din_item_context.unsqueeze(1).expand_as(seq_tokens)
            din_input = torch.cat(
                [
                    seq_tokens,
                    item_query,
                    seq_tokens - item_query,
                    seq_tokens * item_query,
                ],
                dim=-1,
            )
            scores = self.query_seq_din_scorers[seq_idx](din_input).squeeze(-1)
            scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1)
            weights = weights * valid_mask.to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            return (seq_tokens * weights.unsqueeze(-1)).sum(dim=1)

        if self.use_seq_senet_pooling:
            seq_for_score = seq_tokens
            if self.use_query_context_film_pooling:
                if query_context is None:
                    raise ValueError(
                        "query_context is required for context-conditioned pooling")
                context_tokens = query_context.unsqueeze(1).expand_as(seq_tokens)
                film_input = torch.cat(
                    [seq_tokens, context_tokens, seq_tokens * context_tokens],
                    dim=-1)
                gamma, beta = self.query_context_films[seq_idx](
                    film_input).chunk(2, dim=-1)
                seq_for_score = seq_tokens * (1.0 + gamma) + beta

            scores = self.query_seq_senet_scorers[seq_idx](seq_for_score).squeeze(-1)
            scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=1)
            weights = weights * valid_mask.to(dtype=weights.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            return (seq_tokens * weights.unsqueeze(-1)).sum(dim=1)

        valid_mask_expanded = valid_mask.unsqueeze(-1).float()  # (B, L_i, 1)
        seq_sum = (seq_tokens * valid_mask_expanded).sum(dim=1)  # (B, D)
        seq_count = valid_mask_expanded.sum(dim=1).clamp(min=1)  # (B, 1)
        return seq_sum / seq_count

    def forward(
        self,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        din_seq_tokens_list: Optional[list] = None,
        din_seq_padding_masks: Optional[list] = None,
    ) -> list:
        """Generates query tokens for each sequence.

        Args:
            ns_tokens: (B, M, D), shared NS tokens.
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S. True
                indicates padding.

        Returns:
            List of (B, Nq, D) query token tensors, length S.
        """
        B = ns_tokens.shape[0]
        ns_flat = ns_tokens.view(B, -1)  # (B, M*D)
        query_context = self._build_query_context(ns_tokens)
        din_item_context = self._build_din_item_context(ns_tokens)

        q_tokens_list = []
        for i in range(self.num_sequences):
            pool_seq_tokens = seq_tokens_list[i]
            pool_seq_mask = seq_padding_masks[i]
            if self.use_query_seq_din_pooling and din_seq_tokens_list is not None:
                if din_seq_padding_masks is None:
                    raise ValueError(
                        "din_seq_padding_masks is required with din_seq_tokens_list")
                pool_seq_tokens = din_seq_tokens_list[i]
                pool_seq_mask = din_seq_padding_masks[i]
            seq_pooled = self._pool_sequence(
                pool_seq_tokens, pool_seq_mask, i,
                query_context, din_item_context)  # (B, D)

            # GlobalInfo_i = Concat(NS_flat, seq_pooled_i)
            global_info = torch.cat([ns_flat, seq_pooled], dim=-1)  # (B, (M+1)*D)
            global_info = self.global_info_norm(global_info)

            # Generate N query tokens
            queries = [ffn(global_info) for ffn in self.query_ffns_per_seq[i]]
            q_tokens = torch.stack(queries, dim=1)  # (B, Nq, D)
            q_tokens_list.append(q_tokens)

        return q_tokens_list


# ═══════════════════════════════════════════════════════════════════════════════
# Sequence Encoders
# ═══════════════════════════════════════════════════════════════════════════════


class SwiGLUEncoder(nn.Module):
    """Efficient attention-free sequence encoder.

    Structure: x + Dropout(SwiGLU(LN(x))).
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.swiglu = SwiGLU(d_model, hidden_mult)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Applies the SwiGLU encoder with residual connection.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding. Not used by
                this encoder variant.
            **kwargs: Absorbs rope_cos/rope_sin, temporal bias params, etc.

        Returns:
            Tuple of (output, key_padding_mask, timestamps_passthrough).
        """
        residual = x
        x = self.norm(x)
        x = self.swiglu(x)
        x = self.dropout(x)
        if self.residual_scale is not None:
            x = self.residual_scale(x)
        x = residual + x
        return x, key_padding_mask, kwargs.get('seq_timestamps')


class TransformerEncoder(nn.Module):
    """High-capacity sequence encoder with self-attention and RoPE.

    Structure: Standard Transformer Encoder Layer (Pre-LN).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn_residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )
        self.ffn_residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )

        self.self_attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        seq_timestamps: Optional[torch.Tensor] = None,
        temporal_bias_module: Optional[nn.Module] = None,
        bucket_boundaries: Optional[torch.Tensor] = None,
        precomputed_temporal_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Applies one Transformer encoder layer.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding positions.
            rope_cos: (1, L, head_dim), RoPE cosine values.
            rope_sin: (1, L, head_dim), RoPE sine values.
            seq_timestamps: (B, L), raw timestamps for temporal bias.
            temporal_bias_module: HSTURelativeTimeBias module.
            bucket_boundaries: (num_bounds,) sorted bucket boundaries.
            precomputed_temporal_bias: (B, 1, Lq, Lk) precomputed bias tensor.
                When provided, skips internal bucket computation.

        Returns:
            Tuple of (output, key_padding_mask, timestamps_passthrough).
        """
        # Use precomputed temporal bias if available, otherwise compute
        tb = precomputed_temporal_bias
        if tb is None and temporal_bias_module is not None and seq_timestamps is not None:
            pw_buckets = compute_pairwise_time_buckets(
                seq_timestamps, seq_timestamps, bucket_boundaries)
            tb = temporal_bias_module(pw_buckets)

        # Self-Attention (Pre-LN) with RoPE
        residual = x
        x = self.norm1(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=key_padding_mask,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            temporal_bias=tb,
        )
        if self.attn_residual_scale is not None:
            x = self.attn_residual_scale(x)
        x = residual + x

        # FFN (Pre-LN)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        if self.ffn_residual_scale is not None:
            x = self.ffn_residual_scale(x)
        x = residual + x

        return x, key_padding_mask, seq_timestamps

class LongerEncoder(nn.Module):
    """Top-K compressed sequence encoder.

    Adapts behavior based on input length:
    - L > top_k (first MultiSeqHyFormerBlock): Cross Attention.
      Q = latest top_k tokens, K/V = all seq tokens -> output (B, top_k, D).
    - L <= top_k (subsequent MultiSeqHyFormerBlocks): Self Attention.
      Q = K = V = top_k tokens -> output (B, top_k, D).

    Causal mask is only applied among top_k tokens (self-attention layers);
    the first cross-attention layer does not use a causal mask since Q and K
    have different lengths.

    Returns (output, new_key_padding_mask) so downstream can update the mask.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        top_k: int = 50,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        causal: bool = False,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.causal = causal
        self.attn_residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )
        self.ffn_residual_scale = (
            ResidualBranchScale(d_model, residual_branch_scale_init)
            if use_residual_branch_scale else None
        )

        # Pre-LN for attention
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        # Shared RoPEMHA for both cross and self attention
        self.attn = RoPEMultiheadAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            rope_on_q=True,
        )

        # FFN (Pre-LN + residual)
        self.ffn_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * hidden_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout)
        )

    def _gather_top_k(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        timestamps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Selects the latest top_k valid tokens from each sample.

        Args:
            x: (B, L, D)
            key_padding_mask: (B, L), True indicates padding.
            timestamps: (B, L), optional raw timestamps to gather alongside.

        Returns:
            top_k_tokens: (B, top_k, D)
            new_padding_mask: (B, top_k), True indicates padding.
            position_indices: (B, top_k), original position index for each
                selected token, used for Q-side RoPE.
            top_k_timestamps: (B, top_k) or None if timestamps is None.
        """
        B, L, D = x.shape
        device = x.device

        # Valid lengths per sample
        valid_len = (~key_padding_mask).sum(dim=1)  # (B,)

        # Input sequences are ordered newest-to-oldest and right-padded, so the
        # latest top-k valid tokens are the leftmost positions.
        actual_k = torch.clamp(valid_len, max=self.top_k)  # (B,)

        # Build gather indices: (B, top_k)
        offsets = torch.arange(self.top_k, device=device).unsqueeze(0).expand(B, -1)  # (B, top_k)
        indices = offsets
        indices = torch.clamp(indices, min=0, max=L - 1)

        # Gather: (B, top_k, D)
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, D)  # (B, top_k, D)
        top_k_tokens = torch.gather(x, dim=1, index=indices_expanded)

        # New padding mask preserves the dataset convention: valid tokens on
        # the left, padding on the right.
        pos_indices = torch.arange(self.top_k, device=device).unsqueeze(0)  # (1, top_k)
        new_padding_mask = pos_indices >= actual_k.unsqueeze(1)  # (B, top_k)

        # Zero out tokens at padding positions
        top_k_tokens = top_k_tokens * (~new_padding_mask).unsqueeze(-1).float()

        # position_indices for Q-side RoPE
        position_indices = indices  # (B, top_k)

        # Gather timestamps with the same indices
        top_k_ts = None
        if timestamps is not None:
            top_k_ts = torch.gather(timestamps, 1, indices)
            top_k_ts = top_k_ts * (~new_padding_mask).long()

        return top_k_tokens, new_padding_mask, position_indices, top_k_ts

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        seq_timestamps: Optional[torch.Tensor] = None,
        temporal_bias_module: Optional[nn.Module] = None,
        bucket_boundaries: Optional[torch.Tensor] = None,
        precomputed_temporal_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Applies the LongerEncoder with adaptive cross/self attention.

        Args:
            x: (B, L, D), sequence tokens.
            key_padding_mask: (B, L), True indicates padding.
            rope_cos: (1, L, head_dim), RoPE cosine values (length must cover
                original sequence length L).
            rope_sin: (1, L, head_dim), RoPE sine values.
            seq_timestamps: (B, L), raw timestamps for temporal bias.
            temporal_bias_module: HSTURelativeTimeBias module.
            bucket_boundaries: (num_bounds,) sorted bucket boundaries.
            precomputed_temporal_bias: (B, 1, Lq, Lk) precomputed bias tensor.
                When provided, skips internal bucket computation for self-attn path.

        Returns:
            output: (B, top_k, D), compressed sequence.
            new_key_padding_mask: (B, top_k), updated padding mask.
            new_timestamps: (B, top_k) or None, compressed timestamps.
        """
        B, L, D = x.shape
        new_timestamps = None

        if L > self.top_k:
            # === Cross Attention mode (first MultiSeqHyFormerBlock) ===
            # 1. Extract latest top_k tokens as query
            q, new_mask, q_pos_indices, top_k_ts = self._gather_top_k(
                x, key_padding_mask, timestamps=seq_timestamps)
            new_timestamps = top_k_ts

            # 2. Pre-LN
            q_normed = self.norm_q(q)
            kv_normed = self.norm_kv(x)

            # 3. Build Q-side RoPE cos/sin by gathering from global cos/sin at top_k positions
            q_rope_cos = None
            q_rope_sin = None
            if rope_cos is not None and rope_sin is not None:
                # rope_cos: (1, L_max, head_dim), q_pos_indices: (B, top_k)
                head_dim = rope_cos.shape[2]
                # Expand to batch dimension
                cos_expanded = rope_cos.expand(B, -1, -1)  # (B, L_max, head_dim)
                sin_expanded = rope_sin.expand(B, -1, -1)
                idx = q_pos_indices.unsqueeze(-1).expand(-1, -1, head_dim)  # (B, top_k, head_dim)
                q_rope_cos = torch.gather(cos_expanded, 1, idx)  # (B, top_k, head_dim)
                q_rope_sin = torch.gather(sin_expanded, 1, idx)

            # 4. Compute temporal bias for cross-attention (top_k Q vs full L K)
            tb = None
            if temporal_bias_module is not None and seq_timestamps is not None and top_k_ts is not None:
                pw_buckets = compute_pairwise_time_buckets(
                    top_k_ts, seq_timestamps, bucket_boundaries)
                tb = temporal_bias_module(pw_buckets)

            # 5. Cross Attention (no causal mask since Q and K have different lengths)
            attn_out, _ = self.attn(
                query=q_normed,
                key=kv_normed,
                value=kv_normed,
                key_padding_mask=key_padding_mask,  # Original (B, L) mask
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                q_rope_cos=q_rope_cos,
                q_rope_sin=q_rope_sin,
                temporal_bias=tb,
            )
            if self.attn_residual_scale is not None:
                attn_out = self.attn_residual_scale(attn_out)
            out = q + attn_out  # Residual based on q
        else:
            # === Self Attention mode (subsequent MultiSeqHyFormerBlocks) ===
            new_mask = key_padding_mask
            new_timestamps = seq_timestamps

            # Pre-LN (Q and KV share norm_q)
            x_normed = self.norm_q(x)

            # Causal mask
            attn_mask = None
            if self.causal:
                # Sequences are ordered newest-to-oldest. For causal attention,
                # older queries must not see newer keys on their left.
                attn_mask = torch.tril(
                    torch.full((L, L), float("-inf"), device=x.device),
                    diagonal=-1,
                )

            # Use precomputed temporal bias if available, otherwise compute
            tb = precomputed_temporal_bias
            if tb is None and temporal_bias_module is not None and seq_timestamps is not None:
                pw_buckets = compute_pairwise_time_buckets(
                    seq_timestamps, seq_timestamps, bucket_boundaries)
                tb = temporal_bias_module(pw_buckets)

            attn_out, _ = self.attn(
                query=x_normed,
                key=x_normed,
                value=x_normed,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                temporal_bias=tb,
            )
            if self.attn_residual_scale is not None:
                attn_out = self.attn_residual_scale(attn_out)
            out = x + attn_out

        # FFN (Pre-LN + residual)
        residual = out
        out = self.ffn_norm(out)
        out = self.ffn(out)
        if self.ffn_residual_scale is not None:
            out = self.ffn_residual_scale(out)
        out = residual + out

        return out, new_mask, new_timestamps


def create_sequence_encoder(
    encoder_type: str,
    d_model: int,
    num_heads: int = 4,
    hidden_mult: int = 4,
    dropout: float = 0.0,
    top_k: int = 50,
    causal: bool = False,
    use_residual_branch_scale: bool = False,
    residual_branch_scale_init: float = 1e-4,
) -> nn.Module:
    """Creates a sequence encoder of the specified type.

    Args:
        encoder_type: One of 'swiglu', 'transformer', or 'longer'.
        d_model: Model dimension.
        num_heads: Number of attention heads (used by transformer/longer).
        hidden_mult: FFN expansion multiplier.
        dropout: Dropout rate.
        top_k: Compression length for LongerEncoder (only used by longer).
        causal: Whether to use causal mask in LongerEncoder (only used by
            longer).

    Returns:
        A sequence encoder module.
    """
    if encoder_type == 'swiglu':
        return SwiGLUEncoder(
            d_model, hidden_mult, dropout,
            use_residual_branch_scale=use_residual_branch_scale,
            residual_branch_scale_init=residual_branch_scale_init,
        )
    elif encoder_type == 'transformer':
        return TransformerEncoder(
            d_model, num_heads, hidden_mult, dropout,
            use_residual_branch_scale=use_residual_branch_scale,
            residual_branch_scale_init=residual_branch_scale_init,
        )
    elif encoder_type == 'longer':
        return LongerEncoder(
            d_model, num_heads, top_k, hidden_mult, dropout, causal,
            use_residual_branch_scale=use_residual_branch_scale,
            residual_branch_scale_init=residual_branch_scale_init,
        )
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")


# ═══════════════════════════════════════════════════════════════════════════════
# HyFormer Blocks
# ═══════════════════════════════════════════════════════════════════════════════


class MultiSeqHyFormerBlock(nn.Module):
    """Multi-sequence HyFormer block.

    Each of the S sequences independently performs Sequence Evolution and
    Query Decoding, then all Q tokens and shared NS tokens are merged for
    joint Query Boosting.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_queries: int,
        num_ns: int,
        num_sequences: int,
        seq_encoder_type: str = 'swiglu',
        hidden_mult: int = 4,
        dropout: float = 0.0,
        top_k: int = 50,
        causal: bool = False,
        rank_mixer_mode: str = 'full',
        use_rank_mixer_unshared_ffn: bool = False,
        num_user_context_tokens: int = 0,
        num_item_context_tokens: int = 0,
        use_mixer_seq_din_token: bool = False,
        mixer_seq_din_hidden_mult: int = 2,
        mixer_seq_din_num_tokens: int = 1,
        use_pre_transformer_seq_din_fusion: bool = False,
        pre_transformer_seq_din_hidden_mult: int = 2,
        pre_transformer_seq_din_target_idx: int = -1,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
        use_user_item_fusion_token: bool = False,
    ) -> None:
        super().__init__()
        self.num_sequences = num_sequences
        self.num_queries = num_queries
        self.num_ns = num_ns
        self.num_user_context_tokens = int(num_user_context_tokens)
        self.num_item_context_tokens = int(num_item_context_tokens)
        self.use_mixer_seq_din_token = bool(use_mixer_seq_din_token)
        self.mixer_seq_din_num_tokens = int(mixer_seq_din_num_tokens)
        self.use_pre_transformer_seq_din_fusion = bool(
            use_pre_transformer_seq_din_fusion)
        self.pre_transformer_seq_din_target_idx = int(
            pre_transformer_seq_din_target_idx)
        self.use_user_item_fusion_token = bool(use_user_item_fusion_token)
        if self.use_mixer_seq_din_token:
            if self.num_item_context_tokens <= 0:
                raise ValueError(
                    "num_item_context_tokens must be positive when "
                    "use_mixer_seq_din_token=True")
            if mixer_seq_din_hidden_mult <= 0:
                raise ValueError("mixer_seq_din_hidden_mult must be > 0")
            if self.mixer_seq_din_num_tokens <= 0:
                raise ValueError("mixer_seq_din_num_tokens must be > 0")
        if self.use_pre_transformer_seq_din_fusion:
            if self.num_item_context_tokens <= 0:
                raise ValueError(
                    "num_item_context_tokens must be positive when "
                    "use_pre_transformer_seq_din_fusion=True")
            if pre_transformer_seq_din_hidden_mult <= 0:
                raise ValueError(
                    "pre_transformer_seq_din_hidden_mult must be > 0")
            if not (0 <= self.pre_transformer_seq_din_target_idx
                    < self.num_sequences):
                raise ValueError(
                    "pre_transformer_seq_din_target_idx must be a valid "
                    "sequence index when use_pre_transformer_seq_din_fusion=True"
                )

        # Independent sequence encoder per sequence
        self.seq_encoders = nn.ModuleList([
            create_sequence_encoder(
                encoder_type=seq_encoder_type,
                d_model=d_model,
                num_heads=num_heads,
                hidden_mult=hidden_mult,
                dropout=dropout,
                top_k=top_k,
                causal=causal,
                use_residual_branch_scale=use_residual_branch_scale,
                residual_branch_scale_init=residual_branch_scale_init,
            )
            for _ in range(num_sequences)
        ])

        # Independent cross-attention per sequence
        self.cross_attns = nn.ModuleList([
            CrossAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                ln_mode='pre',
                use_residual_branch_scale=use_residual_branch_scale,
                residual_branch_scale_init=residual_branch_scale_init,
            )
            for _ in range(num_sequences)
        ])

        if self.use_mixer_seq_din_token:
            din_hidden_dim = max(16, d_model * int(mixer_seq_din_hidden_mult))
            self.mixer_din_item_context_proj = nn.Sequential(
                nn.LayerNorm(self.num_item_context_tokens * d_model),
                nn.Linear(self.num_item_context_tokens * d_model, d_model * hidden_mult),
                nn.SiLU(),
                nn.Linear(d_model * hidden_mult, d_model),
                nn.LayerNorm(d_model),
            )
            self.mixer_seq_din_scorers = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(4 * d_model),
                    nn.Linear(4 * d_model, din_hidden_dim),
                    DiceActivation(din_hidden_dim),
                    nn.Linear(din_hidden_dim, din_hidden_dim // 2),
                    DiceActivation(din_hidden_dim // 2),
                    nn.Linear(din_hidden_dim // 2, 1),
                )
                for _ in range(num_sequences)
            ])
            self.mixer_seq_din_output_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * hidden_mult),
                    nn.SiLU(),
                    nn.Linear(
                        d_model * hidden_mult,
                        d_model * self.mixer_seq_din_num_tokens,
                    ),
                    nn.LayerNorm(d_model * self.mixer_seq_din_num_tokens),
                )
                for _ in range(num_sequences)
            ])

        if self.use_pre_transformer_seq_din_fusion:
            din_hidden_dim = max(
                16, d_model * int(pre_transformer_seq_din_hidden_mult))
            self.pre_transformer_din_item_context_proj = nn.Sequential(
                nn.LayerNorm(self.num_item_context_tokens * d_model),
                nn.Linear(self.num_item_context_tokens * d_model, d_model * hidden_mult),
                nn.SiLU(),
                nn.Linear(d_model * hidden_mult, d_model),
                nn.LayerNorm(d_model),
            )
            self.pre_transformer_seq_din_scorer = nn.Sequential(
                nn.LayerNorm(4 * d_model),
                nn.Linear(4 * d_model, din_hidden_dim),
                DiceActivation(din_hidden_dim),
                nn.Linear(din_hidden_dim, din_hidden_dim // 2),
                DiceActivation(din_hidden_dim // 2),
                nn.Linear(din_hidden_dim // 2, 1),
            )
            self.pre_transformer_seq_din_interest_mlp = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * hidden_mult),
                nn.SiLU(),
                nn.Linear(d_model * hidden_mult, d_model),
                nn.LayerNorm(d_model),
            )

        # Optional user-item fusion token: concat all ns tokens then project
        # back to D. Only participates in the mixer; not propagated as ns.
        if self.use_user_item_fusion_token:
            self.user_item_fusion_proj = nn.Sequential(
                nn.LayerNorm(num_ns * d_model),
                nn.Linear(num_ns * d_model, d_model),
                nn.LayerNorm(d_model),
            )

        # RankMixer: input token count = Nq * S + optional DIN tokens + Nns
        # (+1 if user-item fusion token enabled, +1 if pre-transformer DIN
        # token enabled)
        mixer_extra_tokens = (
            num_sequences * self.mixer_seq_din_num_tokens
            if self.use_mixer_seq_din_token else 0
        )
        n_total = num_queries * num_sequences + mixer_extra_tokens + num_ns
        if self.use_user_item_fusion_token:
            n_total += 1
        if self.use_pre_transformer_seq_din_fusion:
            n_total += 1
        self.mixer = RankMixerBlock(
            d_model=d_model,
            n_total=n_total,
            hidden_mult=hidden_mult,
            dropout=dropout,
            mode=rank_mixer_mode,
            use_unshared_ffn=use_rank_mixer_unshared_ffn,
            use_residual_branch_scale=use_residual_branch_scale,
            residual_branch_scale_init=residual_branch_scale_init,
        )

    def _build_mixer_din_item_context(self, ns_tokens: torch.Tensor) -> torch.Tensor:
        """Builds the item vector used by block-level DIN mixer tokens."""
        B = ns_tokens.shape[0]
        user_end = self.num_user_context_tokens
        item_end = user_end + self.num_item_context_tokens
        item_tokens = ns_tokens[:, user_end:item_end, :]
        return self.mixer_din_item_context_proj(item_tokens.reshape(B, -1))

    def _build_pre_transformer_din_item_context(
        self, ns_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Builds the item vector for pre-transformer DIN query fusion."""
        B = ns_tokens.shape[0]
        user_end = self.num_user_context_tokens
        item_end = user_end + self.num_item_context_tokens
        item_tokens = ns_tokens[:, user_end:item_end, :]
        return self.pre_transformer_din_item_context_proj(item_tokens.reshape(B, -1))

    def _pool_mixer_seq_din_token(
        self,
        seq_tokens: torch.Tensor,
        seq_padding_mask: torch.Tensor,
        seq_idx: int,
        item_context: torch.Tensor,
    ) -> torch.Tensor:
        """DIN-pool attention-evolved sequence tokens into one mixer token."""
        valid_mask = ~seq_padding_mask
        item_query = item_context.unsqueeze(1).expand_as(seq_tokens)
        din_input = torch.cat(
            [
                seq_tokens,
                item_query,
                seq_tokens - item_query,
                seq_tokens * item_query,
            ],
            dim=-1,
        )
        scores = self.mixer_seq_din_scorers[seq_idx](din_input).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        weights = weights * valid_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (seq_tokens * weights.unsqueeze(-1)).sum(dim=1)
        pooled = self.mixer_seq_din_output_mlps[seq_idx](pooled)
        return pooled.view(
            pooled.shape[0], self.mixer_seq_din_num_tokens, seq_tokens.shape[-1])

    def _pool_pre_transformer_seq_interest(
        self,
        seq_tokens: torch.Tensor,
        seq_padding_mask: torch.Tensor,
        item_context: torch.Tensor,
    ) -> torch.Tensor:
        """DIN-pool raw target-sequence tokens against the item context."""
        valid_mask = ~seq_padding_mask
        item_query = item_context.unsqueeze(1).expand_as(seq_tokens)
        din_input = torch.cat(
            [
                seq_tokens,
                item_query,
                seq_tokens - item_query,
                seq_tokens * item_query,
            ],
            dim=-1,
        )
        scores = self.pre_transformer_seq_din_scorer(din_input).squeeze(-1)
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        weights = weights * valid_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (seq_tokens * weights.unsqueeze(-1)).sum(dim=1)
        return self.pre_transformer_seq_din_interest_mlp(pooled)

    def forward(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_padding_masks: list,
        rope_cos_list: Optional[List[torch.Tensor]] = None,
        rope_sin_list: Optional[List[torch.Tensor]] = None,
        seq_timestamps_list: Optional[List[torch.Tensor]] = None,
        cross_time_buckets_list: Optional[List[torch.Tensor]] = None,
        seq_temporal_bias: Optional[nn.Module] = None,
        cross_temporal_bias: Optional[nn.Module] = None,
        bucket_boundaries: Optional[torch.Tensor] = None,
        precomputed_seq_biases: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[list, torch.Tensor, list, list, Optional[list]]:
        """Processes one multi-sequence HyFormer block step.

        Args:
            q_tokens_list: List of (B, Nq, D) tensors, length S.
            ns_tokens: (B, Nns, D)
            seq_tokens_list: List of (B, L_i, D) tensors, length S.
            seq_padding_masks: List of (B, L_i) masks, length S.
            rope_cos_list: List of (1, L_i, head_dim) tensors, length S.
            rope_sin_list: List of (1, L_i, head_dim) tensors, length S.
            seq_timestamps_list: List of (B, L_i) timestamps, length S.
            cross_time_buckets_list: List of (B, L_i) cross-attn time buckets.
            seq_temporal_bias: HSTURelativeTimeBias for self/LongerEncoder attn.
            cross_temporal_bias: HSTURelativeTimeBias for cross-attn.
            bucket_boundaries: (num_bounds,) sorted bucket boundaries.
            precomputed_seq_biases: List of (B, 1, L_i, L_i) precomputed self-attn
                temporal bias tensors, length S. When provided, skips internal
                bucket computation in seq_encoders.

        Returns:
            (next_q_list, next_ns, next_seq_list, next_masks, next_timestamps)
        """
        S = self.num_sequences
        Nq = self.num_queries

        # 1. Independent Sequence Evolution per sequence
        next_seqs = []
        next_masks = []
        next_timestamps = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            ts = seq_timestamps_list[i] if seq_timestamps_list is not None else None
            pre_tb = precomputed_seq_biases[i] if precomputed_seq_biases is not None else None
            next_seq_i, mask_i, next_ts_i = self.seq_encoders[i](
                seq_tokens_list[i], seq_padding_masks[i],
                rope_cos=rc, rope_sin=rs,
                seq_timestamps=ts,
                temporal_bias_module=seq_temporal_bias,
                bucket_boundaries=bucket_boundaries,
                precomputed_temporal_bias=pre_tb,
            )
            next_seqs.append(next_seq_i)
            next_masks.append(mask_i)
            next_timestamps.append(next_ts_i)

        # 2. Independent Query Decoding per sequence
        decoded_qs = []
        for i in range(S):
            rc = rope_cos_list[i] if rope_cos_list is not None else None
            rs = rope_sin_list[i] if rope_sin_list is not None else None
            # Cross-attention temporal bias from pre-computed buckets
            tb = None
            if cross_temporal_bias is not None and cross_time_buckets_list is not None:
                tb = cross_temporal_bias(cross_time_buckets_list[i])
            decoded_q_i = self.cross_attns[i](
                q_tokens_list[i], next_seqs[i], next_masks[i],
                rope_cos=rc, rope_sin=rs,
                temporal_bias=tb,
            )
            decoded_qs.append(decoded_q_i)

        mixer_din_tokens = []
        if self.use_mixer_seq_din_token:
            item_context = self._build_mixer_din_item_context(ns_tokens)
            mixer_din_tokens = [
                self._pool_mixer_seq_din_token(
                    next_seqs[i], next_masks[i], i, item_context)
                for i in range(S)
            ]

        # 3. Token Fusion: decoded Q + optional DIN sequence tokens + NS tokens
        #    Optionally append one user+item fusion token (concat all ns then
        #    project to D) that only participates in the mixer.
        #    Optionally append a single pre-transformer DIN interest token
        #    built by pooling the target sequence's raw tokens against the
        #    item context; it also only participates in the mixer.
        parts = decoded_qs + mixer_din_tokens + [ns_tokens]
        if self.use_user_item_fusion_token:
            B_ns = ns_tokens.shape[0]
            fusion_tok = self.user_item_fusion_proj(
                ns_tokens.reshape(B_ns, -1)
            ).unsqueeze(1)  # (B, 1, D)
            parts.append(fusion_tok)
        if self.use_pre_transformer_seq_din_fusion:
            tgt = self.pre_transformer_seq_din_target_idx
            item_context = self._build_pre_transformer_din_item_context(ns_tokens)
            interest = self._pool_pre_transformer_seq_interest(
                seq_tokens_list[tgt],
                seq_padding_masks[tgt],
                item_context,
            )  # (B, D)
            parts.append(interest.unsqueeze(1))  # (B, 1, D)
        combined = torch.cat(parts, dim=1)

        # 4. Query Boosting
        boosted = self.mixer(combined)

        # 5. Split back into per-sequence Q and NS; DIN/fusion tokens are auxiliary.
        next_q_list = []
        offset = 0
        for i in range(S):
            next_q_list.append(boosted[:, offset:offset + Nq, :])
            offset += Nq
        if self.use_mixer_seq_din_token:
            offset += S * self.mixer_seq_din_num_tokens
        next_ns = boosted[:, offset:offset + self.num_ns, :]

        return next_q_list, next_ns, next_seqs, next_masks, next_timestamps


# ═══════════════════════════════════════════════════════════════════════════════
# PCVRHyFormer Main Model
# ═══════════════════════════════════════════════════════════════════════════════


class GroupNSTokenizer(nn.Module):
    """NS tokenizer used by ns_tokenizer_type='group'.

    Groups discrete features by fid, applies shared embedding with mean
    pooling per multi-valued feature, then projects each group to a single
    NS token (one token per group).
    """

    def __init__(self, feature_specs: List[Tuple[int, int, int]],
                 groups: List[List[int]], emb_dim: int, d_model: int,
                 emb_skip_threshold: int = 0,
                 use_hashed_embeddings_over_threshold: bool = False,
                 hash_embedding_bucket_size: int = 100_000,
                 hash_embedding_num_hashes: int = 2,
                 hash_embedding_per_hash_dim: int = 8,
                 hash_embedding_dropout_rate: float = 0.5,
                 hashed_embedding_fids: Optional[Set[int]] = None,
                 hashed_low_freq_id_maps: Optional[Dict[str, Any]] = None,
                 num_extra_embeddings: int = 0,
                 dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None,
                 dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None,
                 binary_presence_feature_indices: Optional[List[int]] = None,
                 dense_weight_norm_clip: float = 3.0,
                 use_large_vocab_emb_dim: bool = False,
                 large_vocab_emb_threshold: int = 1000,
                 large_vocab_emb_dim: int = 32,
                 use_small_cardinality_emb_dims: bool = False,
                 use_medium_cardinality_emb_dims: bool = False,
                 defer_frequent_hash_tail_projection: bool = False,
                 frequent_hash_num_hashes: int = 1,
                 frequent_hash_per_hash_dim: Optional[int] = None,
                 frequent_id_maps: Optional[Dict[str, Any]] = None,
                 feature_group: str = 'user_int',
                 feature_ids: Optional[List[int]] = None,
                 feature_emb_dim_overrides: Optional[Dict[int, int]] = None,
                 separate_missing_embeddings: bool = False) -> None:
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.feature_group = feature_group
        self.frequent_id_maps = dict(frequent_id_maps or {})
        self.hashed_low_freq_id_maps = dict(hashed_low_freq_id_maps or {})
        self.feature_ids = list(feature_ids or [])
        self.feature_emb_dim_overrides = {
            int(fid): int(dim)
            for fid, dim in (feature_emb_dim_overrides or {}).items()
        }
        for fid, dim in self.feature_emb_dim_overrides.items():
            if dim <= 0:
                raise ValueError(
                    f"Embedding dim override for fid {fid} must be > 0")
        if self.feature_ids and len(self.feature_ids) != len(feature_specs):
            raise ValueError("feature_ids must match feature_specs length")
        self.binary_presence_feature_indices = set(binary_presence_feature_indices or [])
        self.defer_frequent_hash_tail_projection = bool(defer_frequent_hash_tail_projection)
        self.frequent_hash_num_hashes = int(frequent_hash_num_hashes)
        self.frequent_hash_per_hash_dim = (
            int(frequent_hash_per_hash_dim)
            if frequent_hash_per_hash_dim is not None and int(frequent_hash_per_hash_dim) > 0
            else None
        )
        self.emb_dims = []
        for fid_idx, (vs, _, _) in enumerate(feature_specs):
            fid = self.feature_ids[fid_idx] if self.feature_ids else None
            frequent_entry = _frequent_feature_entry(
                self.frequent_id_maps, self.feature_group, fid)
            explicit_dim = (
                self.feature_emb_dim_overrides.get(fid)
                if fid is not None else None
            )
            cardinality_override = _per_fid_cardinality_override_dim(
                fid,
                use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims,
            )
            if explicit_dim is not None:
                self.emb_dims.append(_embedding_dim_for_feature(
                    vs,
                    emb_dim,
                    use_large_vocab_emb_dim,
                    large_vocab_emb_threshold,
                    large_vocab_emb_dim,
                    explicit_dim,
                ))
            elif fid_idx in self.binary_presence_feature_indices or frequent_entry is None:
                self.emb_dims.append(_embedding_dim_for_feature(
                    vs,
                    emb_dim,
                    use_large_vocab_emb_dim,
                    large_vocab_emb_threshold,
                    large_vocab_emb_dim,
                    explicit_dim if explicit_dim is not None else cardinality_override,
                ))
            else:
                self.emb_dims.append(int(frequent_entry['main_dim']))
        self.emb_skip_threshold = emb_skip_threshold
        self.use_hashed_embeddings_over_threshold = use_hashed_embeddings_over_threshold
        self.hashed_embedding_fids = set(hashed_embedding_fids) if hashed_embedding_fids else set()
        self.hash_embedding_dropout = nn.Dropout(float(hash_embedding_dropout_rate))
        self.separate_missing_embeddings = bool(separate_missing_embeddings)
        self.num_extra_embeddings = int(num_extra_embeddings)
        self.dense_weight_specs = dense_weight_specs or {}
        self.dense_film_specs = dense_film_specs or {}
        tau_init = math.log(math.exp(1.0) - 1.0)
        self.dense_weight_log_taus = nn.ParameterDict({
            str(fid_idx): nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))
            for fid_idx in self.dense_weight_specs
        })
        self.dense_weight_norms = nn.ModuleDict({
            str(fid_idx): SimpleDenseNorm(length, dense_weight_norm_clip)
            for fid_idx, (_, length) in self.dense_weight_specs.items()
        })
        self.dense_film_modulators = nn.ModuleDict({
            str(fid_idx): DenseFiLMEmbeddingModulator(self.emb_dims[fid_idx])
            for fid_idx in self.dense_film_specs
        })

        # One embedding table per fid. High-cardinality features can either be
        # skipped or mapped into a fixed-size hashed table.
        embs = []
        for fid_idx, (vs, offset, length) in enumerate(feature_specs):
            fid = self.feature_ids[fid_idx] if self.feature_ids else None
            frequent_entry = _frequent_feature_entry(
                self.frequent_id_maps, self.feature_group, fid)
            fid_emb_dim = self.emb_dims[fid_idx]
            no_vocab = int(vs) <= 0
            missing_idx = int(vs) + 1 if self.separate_missing_embeddings and length > 1 else None
            use_hash_by_fid = (
                fid is not None and fid in self.hashed_embedding_fids
            )
            use_hash = use_hash_by_fid or (
                use_hashed_embeddings_over_threshold
                and emb_skip_threshold > 0
                and int(vs) > emb_skip_threshold
            )
            if fid_idx in self.binary_presence_feature_indices:
                embs.append(nn.Embedding(2, fid_emb_dim, padding_idx=0))
            elif no_vocab:
                embs.append(None)
            elif frequent_entry is not None:
                embs.append(FrequentHashEmbedding(
                    frequent_ids=frequent_entry.get('ids', []),
                    main_dim=fid_emb_dim,
                    hash_bucket_size=int(frequent_entry['hash_bucket_size']),
                    hash_dim=int(frequent_entry['hash_dim']),
                    padding_idx=0,
                    defer_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                    frequent_hash_num_hashes=self.frequent_hash_num_hashes,
                    frequent_hash_per_hash_dim=self.frequent_hash_per_hash_dim,
                ))
            elif use_hash:
                ph = (
                    hash_embedding_per_hash_dim
                    if hash_embedding_num_hashes > 1 and hash_embedding_per_hash_dim > 0
                    else None
                )
                embs.append(HashedEmbedding(
                    hash_embedding_bucket_size,
                    fid_emb_dim,
                    hash_embedding_num_hashes,
                    padding_idx=0,
                    missing_idx=missing_idx,
                    per_hash_dim=ph,
                    low_freq_ids=_hashed_low_freq_ids_for(
                        self.hashed_low_freq_id_maps, self.feature_group, fid),
                ))
            elif emb_skip_threshold > 0 and int(vs) > emb_skip_threshold:
                embs.append(None)
            else:
                num_embeddings = int(vs) + (2 if missing_idx is not None else 1)
                embs.append(nn.Embedding(num_embeddings, fid_emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Per-group projection supports per-fid embedding dimensions.
        self.group_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    sum(self.emb_dims[fid_idx] for fid_idx in group)
                    + self.num_extra_embeddings * emb_dim,
                    d_model,
                ),
                nn.LayerNorm(d_model),
            )
            for group in groups
        ])

    def forward(
        self,
        int_feats: torch.Tensor,
        dense_feats: Optional[torch.Tensor] = None,
        extra_embs: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Embeds and projects grouped discrete features into NS tokens.

        Args:
            int_feats: (B, total_int_dim), concatenated integer features.

        Returns:
            Tokens of shape (B, num_groups, D).
        """
        tokens = []
        extra_embs = extra_embs or []
        if len(extra_embs) != self.num_extra_embeddings:
            raise ValueError(
                f"Expected {self.num_extra_embeddings} extra embeddings, "
                f"got {len(extra_embs)}")
        for group, proj in zip(self.groups, self.group_projs):
            fid_embs = []
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    # Filtered high-cardinality feature: output zero vector
                    fid_emb = int_feats.new_zeros(
                        int_feats.shape[0], self.emb_dims[fid_idx],
                        dtype=torch.float)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if fid_idx in self.binary_presence_feature_indices:
                        fid_emb = _presence_int_feature_embedding(
                            int_feats, emb_layer, offset, length)
                    else:
                        fid_emb = _pool_int_feature_embedding(
                            int_feats=int_feats,
                            dense_feats=dense_feats,
                            emb_layer=emb_layer,
                            offset=offset,
                            length=length,
                            dense_weight_spec=self.dense_weight_specs.get(fid_idx),
                            dense_weight_log_tau=(
                                self.dense_weight_log_taus[str(fid_idx)]
                                if str(fid_idx) in self.dense_weight_log_taus else None
                            ),
                            dense_weight_norm=(
                                self.dense_weight_norms[str(fid_idx)]
                                if str(fid_idx) in self.dense_weight_norms else None
                            ),
                            dense_film_spec=self.dense_film_specs.get(fid_idx),
                            dense_film_modulator=(
                                self.dense_film_modulators[str(fid_idx)]
                                if str(fid_idx) in self.dense_film_modulators else None
                            ),
                        )
                        if isinstance(emb_layer, HashedEmbedding):
                            fid_emb = self.hash_embedding_dropout(fid_emb)
                fid_embs.append(fid_emb)
            cat_emb = torch.cat(fid_embs + extra_embs, dim=-1)
            tokens.append(F.silu(proj(cat_emb)).unsqueeze(1))  # (B, 1, D)
        return torch.cat(tokens, dim=1)  # (B, num_groups, D)


class RankMixerNSTokenizer(nn.Module):
    """NS Tokenizer following the RankMixer paper's approach.

    All group embedding vectors are concatenated into a single long vector,
    then equally split into num_ns_tokens segments, each projected to d_model.
    This allows num_ns_tokens to be chosen freely (independent of group count).
    """

    def __init__(
        self,
        feature_specs: List[Tuple[int, int, int]],
        groups: List[List[int]],
        emb_dim: int,
        d_model: int,
        num_ns_tokens: int,
        emb_skip_threshold: int = 0,
        use_large_vocab_emb_dim: bool = False,
        large_vocab_emb_threshold: int = 1000,
        large_vocab_emb_dim: int = 32,
        use_hashed_embeddings_over_threshold: bool = False,
        hash_embedding_bucket_size: int = 100_000,
        hash_embedding_num_hashes: int = 2,
        hash_embedding_per_hash_dim: int = 8,
        hash_embedding_dropout_rate: float = 0.5,
        hashed_embedding_fids: Optional[Set[int]] = None,
        hashed_low_freq_id_maps: Optional[Dict[str, Any]] = None,
        num_extra_embeddings: int = 0,
        dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None,
        dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None,
        binary_presence_feature_indices: Optional[List[int]] = None,
        dense_weight_norm_clip: float = 3.0,
        separate_missing_embeddings: bool = False,
        use_small_cardinality_emb_dims: bool = False,
        use_medium_cardinality_emb_dims: bool = False,
        defer_frequent_hash_tail_projection: bool = False,
        frequent_hash_num_hashes: int = 1,
        frequent_hash_per_hash_dim: Optional[int] = None,
        frequent_id_maps: Optional[Dict[str, Any]] = None,
        feature_group: str = 'user_int',
        feature_ids: Optional[List[int]] = None,
        feature_emb_dim_overrides: Optional[Dict[int, int]] = None,
    ) -> None:
        """Initializes RankMixerNSTokenizer.

        Args:
            feature_specs: [(vocab_size, offset, length), ...] per feature.
            groups: List of feature index groups (defines semantic ordering).
            emb_dim: Embedding dimension per feature.
            d_model: Output token dimension.
            num_ns_tokens: Number of NS tokens to produce (T segments).
            emb_skip_threshold: Skip embedding for features with vocab > threshold.
        """
        super().__init__()
        self.feature_specs = feature_specs
        self.groups = groups
        self.emb_dim = emb_dim
        self.feature_group = feature_group
        self.frequent_id_maps = dict(frequent_id_maps or {})
        self.hashed_low_freq_id_maps = dict(hashed_low_freq_id_maps or {})
        self.feature_ids = list(feature_ids or [])
        self.feature_emb_dim_overrides = {
            int(fid): int(dim)
            for fid, dim in (feature_emb_dim_overrides or {}).items()
        }
        for fid, dim in self.feature_emb_dim_overrides.items():
            if dim <= 0:
                raise ValueError(
                    f"Embedding dim override for fid {fid} must be > 0")
        if self.feature_ids and len(self.feature_ids) != len(feature_specs):
            raise ValueError("feature_ids must match feature_specs length")
        self.binary_presence_feature_indices = set(binary_presence_feature_indices or [])
        self.defer_frequent_hash_tail_projection = bool(defer_frequent_hash_tail_projection)
        self.frequent_hash_num_hashes = int(frequent_hash_num_hashes)
        self.frequent_hash_per_hash_dim = (
            int(frequent_hash_per_hash_dim)
            if frequent_hash_per_hash_dim is not None and int(frequent_hash_per_hash_dim) > 0
            else None
        )
        self.emb_dims = []
        for fid_idx, (vs, _, _) in enumerate(feature_specs):
            fid = self.feature_ids[fid_idx] if self.feature_ids else None
            frequent_entry = _frequent_feature_entry(
                self.frequent_id_maps, self.feature_group, fid)
            explicit_dim = (
                self.feature_emb_dim_overrides.get(fid)
                if fid is not None else None
            )
            cardinality_override = _per_fid_cardinality_override_dim(
                fid,
                use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims,
            )
            if explicit_dim is not None:
                self.emb_dims.append(_embedding_dim_for_feature(
                    vs,
                    emb_dim,
                    use_large_vocab_emb_dim,
                    large_vocab_emb_threshold,
                    large_vocab_emb_dim,
                    explicit_dim,
                ))
            elif fid_idx in self.binary_presence_feature_indices or frequent_entry is None:
                self.emb_dims.append(_embedding_dim_for_feature(
                    vs,
                    emb_dim,
                    use_large_vocab_emb_dim,
                    large_vocab_emb_threshold,
                    large_vocab_emb_dim,
                    explicit_dim if explicit_dim is not None else cardinality_override,
                ))
            else:
                self.emb_dims.append(int(frequent_entry['main_dim']))
        self.num_ns_tokens = num_ns_tokens
        self.emb_skip_threshold = emb_skip_threshold
        self.use_large_vocab_emb_dim = bool(use_large_vocab_emb_dim)
        self.large_vocab_emb_threshold = int(large_vocab_emb_threshold)
        self.large_vocab_emb_dim = int(large_vocab_emb_dim)
        self.use_hashed_embeddings_over_threshold = use_hashed_embeddings_over_threshold
        self.hashed_embedding_fids = set(hashed_embedding_fids) if hashed_embedding_fids else set()
        self.hash_embedding_dropout = nn.Dropout(float(hash_embedding_dropout_rate))
        self.separate_missing_embeddings = bool(separate_missing_embeddings)
        self.num_extra_embeddings = int(num_extra_embeddings)
        self.dense_weight_specs = dense_weight_specs or {}
        self.dense_film_specs = dense_film_specs or {}
        tau_init = math.log(math.exp(1.0) - 1.0)
        self.dense_weight_log_taus = nn.ParameterDict({
            str(fid_idx): nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))
            for fid_idx in self.dense_weight_specs
        })
        self.dense_weight_norms = nn.ModuleDict({
            str(fid_idx): SimpleDenseNorm(length, dense_weight_norm_clip)
            for fid_idx, (_, length) in self.dense_weight_specs.items()
        })
        self.dense_film_modulators = nn.ModuleDict({
            str(fid_idx): DenseFiLMEmbeddingModulator(self.emb_dims[fid_idx])
            for fid_idx in self.dense_film_specs
        })

        # One embedding table per fid. High-cardinality features can either be
        # skipped or mapped into a fixed-size hashed table.
        embs = []
        for fid_idx, (vs, offset, length) in enumerate(feature_specs):
            fid = self.feature_ids[fid_idx] if self.feature_ids else None
            frequent_entry = _frequent_feature_entry(
                self.frequent_id_maps, self.feature_group, fid)
            fid_emb_dim = self.emb_dims[fid_idx]
            no_vocab = int(vs) <= 0
            missing_idx = int(vs) + 1 if self.separate_missing_embeddings and length > 1 else None
            use_hash_by_fid = (
                fid is not None and fid in self.hashed_embedding_fids
            )
            use_hash = use_hash_by_fid or (
                use_hashed_embeddings_over_threshold
                and emb_skip_threshold > 0
                and int(vs) > emb_skip_threshold
            )
            if fid_idx in self.binary_presence_feature_indices:
                embs.append(nn.Embedding(2, fid_emb_dim, padding_idx=0))
            elif no_vocab:
                embs.append(None)
            elif frequent_entry is not None:
                embs.append(FrequentHashEmbedding(
                    frequent_ids=frequent_entry.get('ids', []),
                    main_dim=fid_emb_dim,
                    hash_bucket_size=int(frequent_entry['hash_bucket_size']),
                    hash_dim=int(frequent_entry['hash_dim']),
                    padding_idx=0,
                    defer_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                    frequent_hash_num_hashes=self.frequent_hash_num_hashes,
                    frequent_hash_per_hash_dim=self.frequent_hash_per_hash_dim,
                ))
            elif use_hash:
                ph = (
                    hash_embedding_per_hash_dim
                    if hash_embedding_num_hashes > 1 and hash_embedding_per_hash_dim > 0
                    else None
                )
                embs.append(HashedEmbedding(
                    hash_embedding_bucket_size,
                    fid_emb_dim,
                    hash_embedding_num_hashes,
                    padding_idx=0,
                    missing_idx=missing_idx,
                    per_hash_dim=ph,
                    low_freq_ids=_hashed_low_freq_ids_for(
                        self.hashed_low_freq_id_maps, self.feature_group, fid),
                ))
            elif emb_skip_threshold > 0 and int(vs) > emb_skip_threshold:
                embs.append(None)
            else:
                num_embeddings = int(vs) + (2 if missing_idx is not None else 1)
                embs.append(nn.Embedding(num_embeddings, fid_emb_dim, padding_idx=0))
        self.embs = nn.ModuleList([e for e in embs if e is not None])
        # Map from fid index to position in self.embs (or -1 if filtered)
        self._emb_index = []
        real_idx = 0
        for e in embs:
            if e is not None:
                self._emb_index.append(real_idx)
                real_idx += 1
            else:
                self._emb_index.append(-1)

        # Compute total embedding dim: sum of all fids across all groups
        total_num_fids = sum(len(g) for g in groups) + self.num_extra_embeddings
        total_emb_dim = (
            sum(self.emb_dims[fid_idx] for group in groups for fid_idx in group)
            + self.num_extra_embeddings * emb_dim
        )

        # Pad total_emb_dim to be divisible by num_ns_tokens
        self.chunk_dim = math.ceil(total_emb_dim / num_ns_tokens)
        self.padded_total_dim = self.chunk_dim * num_ns_tokens
        self._pad_size = self.padded_total_dim - total_emb_dim

        # Per-chunk projection: chunk_dim -> d_model with LayerNorm
        self.token_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.chunk_dim, d_model),
                nn.LayerNorm(d_model),
            )
            for _ in range(num_ns_tokens)
        ])

        logging.info(
            f"RankMixerNSTokenizer: {total_num_fids} fids, "
            f"total_emb_dim={total_emb_dim}, chunk_dim={self.chunk_dim}, "
            f"num_ns_tokens={num_ns_tokens}, pad={self._pad_size}"
        )

    def forward(
        self,
        int_feats: torch.Tensor,
        dense_feats: Optional[torch.Tensor] = None,
        extra_embs: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Embeds all features, concatenates, splits, and projects.

        Args:
            int_feats: (B, total_int_dim) concatenated integer features.

        Returns:
            (B, num_ns_tokens, d_model) tensor.
        """
        # 1. Embed all fids in group order → flat cat
        all_embs = []
        extra_embs = extra_embs or []
        if len(extra_embs) != self.num_extra_embeddings:
            raise ValueError(
                f"Expected {self.num_extra_embeddings} extra embeddings, "
                f"got {len(extra_embs)}")
        for group in self.groups:
            for fid_idx in group:
                vs, offset, length = self.feature_specs[fid_idx]
                emb_real_idx = self._emb_index[fid_idx]
                if emb_real_idx == -1:
                    fid_emb = int_feats.new_zeros(
                        int_feats.shape[0], self.emb_dims[fid_idx],
                        dtype=torch.float)
                else:
                    emb_layer = self.embs[emb_real_idx]
                    if fid_idx in self.binary_presence_feature_indices:
                        fid_emb = _presence_int_feature_embedding(
                            int_feats, emb_layer, offset, length)
                    else:
                        fid_emb = _pool_int_feature_embedding(
                            int_feats=int_feats,
                            dense_feats=dense_feats,
                            emb_layer=emb_layer,
                            offset=offset,
                            length=length,
                            dense_weight_spec=self.dense_weight_specs.get(fid_idx),
                            dense_weight_log_tau=(
                                self.dense_weight_log_taus[str(fid_idx)]
                                if str(fid_idx) in self.dense_weight_log_taus else None
                            ),
                            dense_weight_norm=(
                                self.dense_weight_norms[str(fid_idx)]
                                if str(fid_idx) in self.dense_weight_norms else None
                            ),
                            dense_film_spec=self.dense_film_specs.get(fid_idx),
                            dense_film_modulator=(
                                self.dense_film_modulators[str(fid_idx)]
                                if str(fid_idx) in self.dense_film_modulators else None
                            ),
                        )
                        if isinstance(emb_layer, HashedEmbedding):
                            fid_emb = self.hash_embedding_dropout(fid_emb)
                all_embs.append(fid_emb)
        all_embs.extend(extra_embs)

        cat_emb = torch.cat(all_embs, dim=-1)  # (B, total_emb_dim)

        # 2. Pad if needed
        if self._pad_size > 0:
            cat_emb = F.pad(cat_emb, (0, self._pad_size))  # (B, padded_total_dim)

        # 3. Split into num_ns_tokens chunks and project each
        chunks = cat_emb.split(self.chunk_dim, dim=-1)  # list of (B, chunk_dim)
        tokens = []
        for chunk, proj in zip(chunks, self.token_projs):
            tokens.append(F.silu(proj(chunk)).unsqueeze(1))  # (B, 1, d_model)

        return torch.cat(tokens, dim=1)  # (B, num_ns_tokens, d_model)


class SeqFieldSENet(nn.Module):
    """Field-wise squeeze-excitation on sequence side-info embeddings.

    Input (B, L, F, E): F fields share one SENet (FCs apply on the last dim F).
    Per sequence position, reweights each field embedding; parameters are shared
    across all positions. Uses 2 * sigmoid so the identity start is near 1.0 when
    fc2 is zero-initialized.
    """

    def __init__(self, num_fields: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(4, num_fields // reduction)
        self.fc1 = nn.Linear(num_fields, hidden)
        self.fc2 = nn.Linear(hidden, num_fields)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.mean(dim=-1)
        z = F.relu(self.fc1(z))
        z = self.fc2(z)
        return 2.0 * torch.sigmoid(z)


class StrongTimeResidual(nn.Module):
    """Adds a gated time-context residual directly to the final logit.

    Computes z_t from per-domain masked-mean time embeddings,
    then logit += y_t * MLP([h; z_t; h*z_t; |h-z_t|]).
    """

    def __init__(self, d_model: int, action_num: int, y_t_init: float = 0.05):
        super().__init__()
        self.time_context_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.interaction_mlp = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, action_num),
        )
        self.y_t = nn.Parameter(torch.tensor(y_t_init))
        nn.init.normal_(self.interaction_mlp[-1].weight, std=0.01)
        nn.init.constant_(self.interaction_mlp[-1].bias, 0.05)

    def forward(self, h: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """h: (B, D) model output, z_t: (B, D) time context -> (B, action_num)"""
        z_t = self.time_context_mlp(z_t)
        interaction = torch.cat([h, z_t, h * z_t, (h - z_t).abs()], dim=-1)
        return self.y_t * self.interaction_mlp(interaction)


class CrossNet(nn.Module):
    """DCN-v2 cross network with per-layer dropout and a learnable output gate.

    Each cross layer: x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
    After all layers: output = sigmoid(gate) * cross_out + (1 - sigmoid(gate)) * x_0
    """

    def __init__(
        self,
        in_features: int,
        num_layers: int,
        low_rank: int = 0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.low_rank = low_rank

        if low_rank > 0:
            self.U = nn.ParameterList([
                nn.Parameter(torch.empty(in_features, low_rank))
                for _ in range(num_layers)
            ])
            self.V = nn.ParameterList([
                nn.Parameter(torch.empty(low_rank, in_features))
                for _ in range(num_layers)
            ])
            for u, v in zip(self.U, self.V):
                nn.init.xavier_normal_(u)
                nn.init.xavier_normal_(v)
        else:
            self.W = nn.ParameterList([
                nn.Parameter(torch.empty(in_features, in_features))
                for _ in range(num_layers)
            ])
            for w in self.W:
                nn.init.xavier_normal_(w)

        self.bias = nn.ParameterList([
            nn.Parameter(torch.zeros(in_features))
            for _ in range(num_layers)
        ])

        self.drop = nn.Dropout(dropout) if dropout > 0 else None

        # Learnable gate initialized to -2 so sigmoid(-2)≈0.12,
        # meaning the model starts close to baseline and gradually
        # learns how much cross information to blend in.
        self.gate = nn.Parameter(torch.full((in_features,), -2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for i in range(self.num_layers):
            if self.low_rank > 0:
                vx = xl @ self.V[i].t()
                uvx = vx @ self.U[i].t()
            else:
                uvx = xl @ self.W[i].t()
            xl = x0 * (uvx + self.bias[i]) + xl
            if self.drop is not None:
                xl = self.drop(xl)
        g = torch.sigmoid(self.gate)
        return g * xl + (1 - g) * x0


class PCVRHyFormer(nn.Module):
    """PCVRHyFormer model for post-click conversion rate prediction.

    Combines MultiSeqHyFormerBlock and MultiSeqQueryGenerator to process
    multiple input sequences with non-sequence features.
    """

    def __init__(
        self,
        # Data schema
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: "dict[str, List[int]]",  # {domain: [vocab_size_per_fid, ...]}
        # NS grouping config (grouped by fid index)
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        user_int_feature_ids: Optional[List[int]] = None,
        item_int_feature_ids: Optional[List[int]] = None,
        seq_feature_ids: Optional[Dict[str, List[int]]] = None,
        frequent_seq_id_maps: Optional[Dict[str, Any]] = None,
        user_int_emb_dim_overrides: Optional[Dict[int, int]] = None,
        user_int_dense_weight_specs: Optional[Dict[int, Tuple[int, int]]] = None,
        user_int_dense_film_specs: Optional[Dict[int, Tuple[int, int]]] = None,
        user_sparse_dense_pair_specs: Optional[List[Tuple[int, int, int, int, int]]] = None,
        # Model hyperparameters
        d_model: int = 64,
        emb_dim: int = 64,
        num_queries: int = 1,
        num_hyformer_blocks: int = 2,
        num_heads: int = 4,
        seq_encoder_type: str = 'transformer',
        hidden_mult: int = 4,
        dropout_rate: float = 0.01,
        seq_top_k: int = 50,
        seq_causal: bool = False,
        action_num: int = 1,
        num_time_buckets: int = 65,
        rank_mixer_mode: str = 'full',
        use_rank_mixer_unshared_ffn: bool = False,
        use_rope: bool = False,
        rope_base: float = 10000.0,
        emb_skip_threshold: int = 0,
        use_large_vocab_emb_dim: bool = False,
        large_vocab_emb_threshold: int = 1000,
        large_vocab_emb_dim: int = 32,
        use_small_cardinality_emb_dims: bool = False,
        use_medium_cardinality_emb_dims: bool = False,
        defer_frequent_hash_tail_projection: bool = False,
        use_hashed_embeddings_over_threshold: bool = False,
        hash_embedding_bucket_size: int = 100_000,
        hash_embedding_num_hashes: int = 2,
        hash_embedding_per_hash_dim: int = 8,
        hashed_embedding_fids: Optional[List[int]] = None,
        hashed_low_freq_id_maps: Optional[Dict[str, Any]] = None,
        hash_embedding_dropout_rate: float = 0.5,
        seq_id_threshold: int = 10000,
        use_seq_time_feats: bool = False,
        use_seq_time_sincos_feats: bool = False,
        use_item_time_feats: bool = False,
        share_item_seq_time_embeddings: bool = False,
        binary_presence_user_int_indices: Optional[List[int]] = None,
        # NS tokenizer variant
        ns_tokenizer_type: str = 'rankmixer',
        user_ns_tokens: int = 0,
        item_ns_tokens: int = 0,
        # DCN-v2 cross network on NS tokens
        num_cross_layers: int = 0,
        cross_low_rank: int = 0,
        cross_dropout: float = 0.1,
        use_mean_pool_output_tokens: bool = False,
        use_dense_norm: bool = False,
        dense_norm_clip: float = 3.0,
        use_dense_group_projector: bool = False,
        user_dense_feature_specs: Optional[List[Tuple[int, int, int]]] = None,
        user_dense_feature_dims: Optional[List[int]] = None,
        item_dense_feature_dims: Optional[List[int]] = None,
        log_user_dense_62_66: bool = False,
        use_residual_branch_scale: bool = False,
        residual_branch_scale_init: float = 1e-4,
        use_seq_field_senet: bool = False,
        seq_field_senet_reduction: int = 4,
        use_seq_field_dcn: bool = False,
        seq_field_dcn_layers: int = 2,
        seq_field_dcn_low_rank: int = 0,
        # When True, fids in ACTION_TYPE_FIDS (40/68/28/17) are routed out of
        # the seq feature concatenation and instead projected to d_model and
        # added onto the per-position seq token embedding.
        use_action_type_as_seq_bias: bool = False,
        use_query_seq_senet_pooling: bool = False,
        query_seq_senet_reduction: int = 4,
        use_query_context_film_pooling: bool = False,
        use_query_seq_din_pooling: bool = False,
        query_seq_din_hidden_mult: int = 2,
        use_mixer_seq_din_token: bool = False,
        mixer_seq_din_hidden_mult: int = 2,
        mixer_seq_din_num_tokens: int = 1,
        use_pre_transformer_seq_din_fusion: bool = False,
        pre_transformer_seq_din_hidden_mult: int = 2,
        use_query_seq_din_full_sequence: bool = False,
        separate_missing_embeddings: bool = False,
        # User+item fusion token (only enters token mixer, not query_generator)
        use_user_item_fusion_token: bool = False,
        # HSTU temporal bias
        use_hstu_temporal_bias: bool = False,
        # Strong Time Residual
        use_strong_time_residual: bool = False,
        time_residual_y_t_init: float = 0.05,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.emb_dim = emb_dim
        self.action_num = action_num
        self.num_queries = num_queries
        self.seq_domains = sorted(seq_vocab_sizes.keys())  # deterministic order
        self.num_sequences = len(self.seq_domains)
        self.num_time_buckets = num_time_buckets
        self.rank_mixer_mode = rank_mixer_mode
        self.use_rope = use_rope
        self.emb_skip_threshold = emb_skip_threshold
        self.use_large_vocab_emb_dim = bool(use_large_vocab_emb_dim)
        self.large_vocab_emb_threshold = int(large_vocab_emb_threshold)
        self.large_vocab_emb_dim = int(large_vocab_emb_dim)
        self.use_small_cardinality_emb_dims = bool(use_small_cardinality_emb_dims)
        self.use_medium_cardinality_emb_dims = bool(use_medium_cardinality_emb_dims)
        self.defer_frequent_hash_tail_projection = bool(defer_frequent_hash_tail_projection)
        self.use_hashed_embeddings_over_threshold = use_hashed_embeddings_over_threshold
        self.hash_embedding_bucket_size = hash_embedding_bucket_size
        self.hash_embedding_num_hashes = hash_embedding_num_hashes
        self.hash_embedding_per_hash_dim = int(hash_embedding_per_hash_dim)
        self.hashed_embedding_fids = set(hashed_embedding_fids) if hashed_embedding_fids else set()
        self.hashed_low_freq_id_maps = dict(hashed_low_freq_id_maps or {})
        self.hash_embedding_dropout_rate = float(hash_embedding_dropout_rate)
        self.seq_id_threshold = seq_id_threshold
        self.use_seq_time_feats = use_seq_time_feats
        self.use_seq_time_sincos_feats = use_seq_time_sincos_feats
        self.use_item_time_feats = use_item_time_feats
        self.separate_missing_embeddings = bool(separate_missing_embeddings)
        self.share_item_seq_time_embeddings = (
            bool(share_item_seq_time_embeddings) and use_item_time_feats
        )
        self.binary_presence_user_int_indices = list(binary_presence_user_int_indices or [])
        self.user_int_feature_ids = list(user_int_feature_ids or [])
        self.item_int_feature_ids = list(item_int_feature_ids or [])
        self.seq_feature_ids = dict(seq_feature_ids or {})
        self.frequent_seq_id_maps = dict(frequent_seq_id_maps or {})
        self.user_int_emb_dim_overrides = {
            int(fid): int(dim)
            for fid, dim in (user_int_emb_dim_overrides or {}).items()
        }
        self.ns_tokenizer_type = ns_tokenizer_type
        self.use_mean_pool_output_tokens = bool(use_mean_pool_output_tokens)
        self.use_dense_norm = use_dense_norm
        self.use_dense_group_projector = use_dense_group_projector
        self.log_user_dense_62_66 = bool(log_user_dense_62_66)
        self.user_dense_log_slices = _dense_fid_slices(
            user_dense_feature_specs, (62, 63, 64, 65, 66)
        ) if self.log_user_dense_62_66 else []
        self.use_user_int_dense_film = bool(user_int_dense_film_specs)
        # Match ``baseline/model.py``: only FiLM-aligned dense columns are dropped
        # before ``user_dense_proj``. Weighted user_int pooling still reads those
        # dense slices inside the NS tokenizer, but the main dense token keeps the
        # full ``user_dense_dim`` (e.g. 918) linear — same as checkpoints from
        # ``baseline/train.py``.
        self.user_dense_token_exclude_slices = sorted(set(
            user_int_dense_film_specs.values()
        )) if user_int_dense_film_specs else []
        self.use_residual_branch_scale = use_residual_branch_scale
        self.use_seq_field_senet = use_seq_field_senet
        self.seq_field_senet_reduction = seq_field_senet_reduction
        self.use_seq_field_dcn = use_seq_field_dcn
        self.seq_field_dcn_layers = seq_field_dcn_layers
        self.seq_field_dcn_low_rank = seq_field_dcn_low_rank
        self.use_action_type_as_seq_bias = bool(use_action_type_as_seq_bias)
        self.use_query_seq_senet_pooling = bool(use_query_seq_senet_pooling)
        self.query_seq_senet_reduction = query_seq_senet_reduction
        self.use_query_context_film_pooling = bool(use_query_context_film_pooling)
        self.use_query_seq_din_pooling = bool(use_query_seq_din_pooling)
        self.query_seq_din_hidden_mult = int(query_seq_din_hidden_mult)
        self.use_mixer_seq_din_token = bool(use_mixer_seq_din_token)
        self.mixer_seq_din_hidden_mult = int(mixer_seq_din_hidden_mult)
        self.mixer_seq_din_num_tokens = int(mixer_seq_din_num_tokens)
        self.use_pre_transformer_seq_din_fusion = bool(
            use_pre_transformer_seq_din_fusion)
        self.pre_transformer_seq_din_hidden_mult = int(
            pre_transformer_seq_din_hidden_mult)
        if self.use_pre_transformer_seq_din_fusion:
            if 'seq_c' not in self.seq_domains:
                raise ValueError(
                    "use_pre_transformer_seq_din_fusion requires a 'seq_c' "
                    f"sequence domain (got {self.seq_domains})")
            self.pre_transformer_seq_din_target_idx = self.seq_domains.index('seq_c')
        else:
            self.pre_transformer_seq_din_target_idx = -1
        self.use_query_seq_din_full_sequence = bool(use_query_seq_din_full_sequence)
        if self.use_query_seq_din_full_sequence and not self.use_query_seq_din_pooling:
            raise ValueError(
                "use_query_seq_din_full_sequence requires "
                "use_query_seq_din_pooling=True")

        # ================== HSTU Temporal Bias ==================
        self.use_hstu_temporal_bias = use_hstu_temporal_bias
        if use_hstu_temporal_bias:
            self.seq_temporal_bias = HSTURelativeTimeBias(NUM_HSTU_BUCKETS)
            self.cross_temporal_bias = HSTURelativeTimeBias(NUM_HSTU_BUCKETS)
            self.register_buffer(
                'bucket_boundaries',
                torch.tensor(HSTU_BUCKET_BOUNDARIES, dtype=torch.float32))
        else:
            self.seq_temporal_bias = None
            self.cross_temporal_bias = None

        # ================== NS Tokens Construction ==================

        if ns_tokenizer_type == 'group':
            # Original: one NS token per group
            self.user_ns_tokenizer = GroupNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                use_hashed_embeddings_over_threshold=use_hashed_embeddings_over_threshold,
                hash_embedding_bucket_size=hash_embedding_bucket_size,
                hash_embedding_num_hashes=hash_embedding_num_hashes,
                hash_embedding_per_hash_dim=self.hash_embedding_per_hash_dim,
                hash_embedding_dropout_rate=hash_embedding_dropout_rate,
                hashed_embedding_fids=self.hashed_embedding_fids,
                hashed_low_freq_id_maps=self.hashed_low_freq_id_maps,
                dense_weight_specs=user_int_dense_weight_specs,
                dense_film_specs=user_int_dense_film_specs,
                binary_presence_feature_indices=self.binary_presence_user_int_indices,
                dense_weight_norm_clip=dense_norm_clip,
                use_large_vocab_emb_dim=self.use_large_vocab_emb_dim,
                large_vocab_emb_threshold=self.large_vocab_emb_threshold,
                large_vocab_emb_dim=self.large_vocab_emb_dim,
                use_small_cardinality_emb_dims=self.use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims=self.use_medium_cardinality_emb_dims,
                defer_frequent_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                frequent_hash_num_hashes=self.hash_embedding_num_hashes,
                frequent_hash_per_hash_dim=self.hash_embedding_per_hash_dim,
                frequent_id_maps=self.frequent_seq_id_maps,
                feature_group='user_int',
                feature_ids=self.user_int_feature_ids,
                feature_emb_dim_overrides=self.user_int_emb_dim_overrides,
                separate_missing_embeddings=self.separate_missing_embeddings,
            )
            num_user_ns = len(user_ns_groups)

            self.item_ns_tokenizer = GroupNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                emb_skip_threshold=emb_skip_threshold,
                use_hashed_embeddings_over_threshold=use_hashed_embeddings_over_threshold,
                hash_embedding_bucket_size=hash_embedding_bucket_size,
                hash_embedding_num_hashes=hash_embedding_num_hashes,
                hash_embedding_per_hash_dim=self.hash_embedding_per_hash_dim,
                hash_embedding_dropout_rate=hash_embedding_dropout_rate,
                hashed_embedding_fids=self.hashed_embedding_fids,
                hashed_low_freq_id_maps=self.hashed_low_freq_id_maps,
                num_extra_embeddings=2 if use_item_time_feats else 0,
                use_large_vocab_emb_dim=self.use_large_vocab_emb_dim,
                large_vocab_emb_threshold=self.large_vocab_emb_threshold,
                large_vocab_emb_dim=self.large_vocab_emb_dim,
                use_small_cardinality_emb_dims=self.use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims=self.use_medium_cardinality_emb_dims,
                defer_frequent_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                frequent_hash_num_hashes=self.hash_embedding_num_hashes,
                frequent_hash_per_hash_dim=self.hash_embedding_per_hash_dim,
                frequent_id_maps=self.frequent_seq_id_maps,
                feature_group='item_int',
                feature_ids=self.item_int_feature_ids,
                separate_missing_embeddings=self.separate_missing_embeddings,
            )
            num_item_ns = len(item_ns_groups)
        elif ns_tokenizer_type == 'rankmixer':
            # RankMixer paper style: all embeddings cat → split → project
            # 0 means auto: fall back to group count
            if user_ns_tokens <= 0:
                user_ns_tokens = len(user_ns_groups)
            if item_ns_tokens <= 0:
                item_ns_tokens = len(item_ns_groups)
            self.user_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=user_int_feature_specs,
                groups=user_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=user_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                use_hashed_embeddings_over_threshold=use_hashed_embeddings_over_threshold,
                hash_embedding_bucket_size=hash_embedding_bucket_size,
                hash_embedding_num_hashes=hash_embedding_num_hashes,
                hash_embedding_per_hash_dim=self.hash_embedding_per_hash_dim,
                hash_embedding_dropout_rate=hash_embedding_dropout_rate,
                hashed_embedding_fids=self.hashed_embedding_fids,
                hashed_low_freq_id_maps=self.hashed_low_freq_id_maps,
                dense_weight_specs=user_int_dense_weight_specs,
                dense_film_specs=user_int_dense_film_specs,
                binary_presence_feature_indices=self.binary_presence_user_int_indices,
                dense_weight_norm_clip=dense_norm_clip,
                use_large_vocab_emb_dim=self.use_large_vocab_emb_dim,
                large_vocab_emb_threshold=self.large_vocab_emb_threshold,
                large_vocab_emb_dim=self.large_vocab_emb_dim,
                use_small_cardinality_emb_dims=self.use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims=self.use_medium_cardinality_emb_dims,
                defer_frequent_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                frequent_hash_num_hashes=self.hash_embedding_num_hashes,
                frequent_hash_per_hash_dim=self.hash_embedding_per_hash_dim,
                frequent_id_maps=self.frequent_seq_id_maps,
                feature_group='user_int',
                feature_ids=self.user_int_feature_ids,
                feature_emb_dim_overrides=self.user_int_emb_dim_overrides,
                separate_missing_embeddings=self.separate_missing_embeddings,
            )
            num_user_ns = user_ns_tokens

            self.item_ns_tokenizer = RankMixerNSTokenizer(
                feature_specs=item_int_feature_specs,
                groups=item_ns_groups,
                emb_dim=emb_dim,
                d_model=d_model,
                num_ns_tokens=item_ns_tokens,
                emb_skip_threshold=emb_skip_threshold,
                use_hashed_embeddings_over_threshold=use_hashed_embeddings_over_threshold,
                hash_embedding_bucket_size=hash_embedding_bucket_size,
                hash_embedding_num_hashes=hash_embedding_num_hashes,
                hash_embedding_per_hash_dim=self.hash_embedding_per_hash_dim,
                hash_embedding_dropout_rate=hash_embedding_dropout_rate,
                hashed_embedding_fids=self.hashed_embedding_fids,
                hashed_low_freq_id_maps=self.hashed_low_freq_id_maps,
                num_extra_embeddings=2 if use_item_time_feats else 0,
                use_large_vocab_emb_dim=self.use_large_vocab_emb_dim,
                large_vocab_emb_threshold=self.large_vocab_emb_threshold,
                large_vocab_emb_dim=self.large_vocab_emb_dim,
                use_small_cardinality_emb_dims=self.use_small_cardinality_emb_dims,
                use_medium_cardinality_emb_dims=self.use_medium_cardinality_emb_dims,
                defer_frequent_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                frequent_hash_num_hashes=self.hash_embedding_num_hashes,
                frequent_hash_per_hash_dim=self.hash_embedding_per_hash_dim,
                frequent_id_maps=self.frequent_seq_id_maps,
                feature_group='item_int',
                feature_ids=self.item_int_feature_ids,
                separate_missing_embeddings=self.separate_missing_embeddings,
            )
            num_item_ns = item_ns_tokens
        else:
            raise ValueError(f"Unknown ns_tokenizer_type: {ns_tokenizer_type}")

        # User dense feature projection (if available)
        self.has_user_dense = user_dense_dim > 0
        if self.has_user_dense:
            user_dense_token_dim = user_dense_dim - sum(
                length for _, length in self.user_dense_token_exclude_slices
            )
            if user_dense_token_dim <= 0:
                self.has_user_dense = False
                self.num_user_dense_tokens = 0
            else:
                if self.user_dense_token_exclude_slices and user_dense_feature_specs:
                    excluded_slices = set(self.user_dense_token_exclude_slices)
                    user_dense_feature_dims = [
                        length
                        for _, offset, length in user_dense_feature_specs
                        if (offset, length) not in excluded_slices
                    ]
                else:
                    user_dense_feature_dims = user_dense_feature_dims or [user_dense_token_dim]
                self.user_dense_norm = (
                    FeaturewiseDenseNorm(user_dense_feature_dims, dense_norm_clip)
                    if use_dense_norm else nn.Identity()
                )
            if self.has_user_dense and use_dense_group_projector:
                if user_dense_feature_specs is None:
                    raise ValueError(
                        "user_dense_feature_specs is required when "
                        "use_dense_group_projector=True")
                include_stat_group = not self.user_dense_token_exclude_slices
                self.user_dense_projector = DenseGroupProjector(
                    user_dense_feature_specs,
                    d_model,
                    stat_input_is_logged=self.log_user_dense_62_66,
                    include_stat_group=include_stat_group,
                )
                self.num_user_dense_tokens = 3 if include_stat_group else 2
            elif self.has_user_dense:
                self.user_dense_proj = nn.Sequential(
                    nn.Linear(user_dense_token_dim, d_model),
                    nn.LayerNorm(d_model),
                )
                self.num_user_dense_tokens = 1
        else:
            self.num_user_dense_tokens = 0

        # User sparse-dense pair residual (v9-style)
        self.user_sparse_dense_pair_residual: Optional[UserSparseDensePairResidual] = None
        if user_sparse_dense_pair_specs and self.has_user_dense:
            self.user_sparse_dense_pair_residual = UserSparseDensePairResidual(
                pair_specs=user_sparse_dense_pair_specs,
                emb_dim=emb_dim,
                d_model=d_model,
            )

        # Item dense feature projection (if available)
        self.has_item_dense = item_dense_dim > 0
        if self.has_item_dense:
            item_dense_feature_dims = item_dense_feature_dims or [item_dense_dim]
            self.item_dense_norm = (
                FeaturewiseDenseNorm(item_dense_feature_dims, dense_norm_clip)
                if use_dense_norm else nn.Identity()
            )
            self.item_dense_proj = nn.Sequential(
                nn.Linear(item_dense_dim, d_model),
                nn.LayerNorm(d_model),
            )

        # Total NS token count
        self.num_user_ns = num_user_ns
        self.num_item_ns = num_item_ns
        self.num_user_context_tokens = num_user_ns + self.num_user_dense_tokens
        self.num_item_context_tokens = num_item_ns + (1 if self.has_item_dense else 0)
        self.num_ns = (num_user_ns + self.num_user_dense_tokens
                       + num_item_ns + (1 if self.has_item_dense else 0))

        # ================== DCN-v2 Cross Network (optional) ==================
        self.num_cross_layers = num_cross_layers
        if num_cross_layers > 0:
            cross_dim = self.num_ns * d_model
            self.cross_net = CrossNet(
                in_features=cross_dim,
                num_layers=num_cross_layers,
                low_rank=cross_low_rank,
                dropout=cross_dropout,
            )
            self.cross_ln = nn.LayerNorm(d_model)
            logging.info(f"CrossNet: {num_cross_layers} layers, dim={cross_dim}, "
                         f"low_rank={cross_low_rank}, dropout={cross_dropout}")

        # ================== Check d_model % T == 0 constraint (full mode only) ==================
        self.use_user_item_fusion_token = bool(use_user_item_fusion_token)
        mixer_extra_tokens = (
            self.num_sequences * self.mixer_seq_din_num_tokens
            if self.use_mixer_seq_din_token else 0
        )
        T = num_queries * self.num_sequences + mixer_extra_tokens + self.num_ns
        if self.use_user_item_fusion_token:
            T += 1
        if self.use_pre_transformer_seq_din_fusion:
            T += 1
        if rank_mixer_mode == 'full' and d_model % T != 0:
            valid_T_values = [t for t in range(1, d_model + 1) if d_model % t == 0]
            extras = []
            if self.use_user_item_fusion_token:
                extras.append("+1 fusion token")
            if self.use_pre_transformer_seq_din_fusion:
                extras.append("+1 pre-transformer DIN token")
            extra = f" ({', '.join(extras)})" if extras else ""
            raise ValueError(
                f"d_model={d_model} must be divisible by "
                f"T=num_queries*num_sequences+mixer_extra_tokens+num_ns{extra}="
                f"{num_queries}*{self.num_sequences}+{mixer_extra_tokens}+{self.num_ns}={T}. "
                f"Valid T values for d_model={d_model}: {valid_T_values}"
            )

        # ================== Seq Tokens Embedding ==================
        # seq_id_threshold decides which features inside the seq tokenizer are
        # treated as id features (they receive extra dropout). It is fully
        # independent of emb_skip_threshold (which skips or hashes Embeddings).
        self.seq_id_emb_dropout = nn.Dropout(dropout_rate * 2)
        self.hash_embedding_dropout = nn.Dropout(self.hash_embedding_dropout_rate)

        def _frequent_seq_entry(domain: str, fid: int) -> Optional[Dict[str, Any]]:
            features = self.frequent_seq_id_maps.get('features', self.frequent_seq_id_maps)
            entry = features.get(f"{domain}:{int(fid)}") if isinstance(features, dict) else None
            return entry if isinstance(entry, dict) else None

        def _make_seq_embs(
            domain: str,
            vocab_sizes,
            feature_ids: Optional[List[int]] = None,
        ):
            """Create embedding list, returning None for features skipped via
            emb_skip_threshold or with no vocab info (vs<=0)."""
            embs_raw = []
            emb_dims = []
            feature_ids = list(feature_ids or [])
            if feature_ids and len(feature_ids) != len(vocab_sizes):
                raise ValueError("seq feature_ids must match vocab_sizes length")
            for pos_idx, vs in enumerate(vocab_sizes):
                fid = feature_ids[pos_idx] if feature_ids else None
                frequent_entry = (
                    _frequent_seq_entry(domain, fid)
                    if fid is not None else None
                )
                fid_emb_dim = (
                    int(frequent_entry['main_dim'])
                    if frequent_entry is not None else
                    _embedding_dim_for_feature(
                        vs,
                        emb_dim,
                        self.use_large_vocab_emb_dim,
                        self.large_vocab_emb_threshold,
                        self.large_vocab_emb_dim,
                        _per_fid_cardinality_override_dim(
                            fid,
                            self.use_small_cardinality_emb_dims,
                            self.use_medium_cardinality_emb_dims,
                        ),
                    )
                )
                emb_dims.append(fid_emb_dim)
                no_vocab = int(vs) <= 0
                missing_idx = int(vs) + 1 if self.separate_missing_embeddings and int(vs) > 0 else None
                use_hash_by_fid = (
                    fid is not None and fid in self.hashed_embedding_fids
                )
                use_hash = use_hash_by_fid or (
                    use_hashed_embeddings_over_threshold
                    and emb_skip_threshold > 0
                    and int(vs) > emb_skip_threshold
                )
                if no_vocab:
                    embs_raw.append(None)
                elif frequent_entry is not None:
                    embs_raw.append(FrequentHashEmbedding(
                        frequent_ids=frequent_entry.get('ids', []),
                        main_dim=fid_emb_dim,
                        hash_bucket_size=int(frequent_entry['hash_bucket_size']),
                        hash_dim=int(frequent_entry['hash_dim']),
                        padding_idx=0,
                        defer_hash_tail_projection=self.defer_frequent_hash_tail_projection,
                        frequent_hash_num_hashes=self.hash_embedding_num_hashes,
                        frequent_hash_per_hash_dim=self.hash_embedding_per_hash_dim,
                    ))
                elif use_hash:
                    ph = (
                        self.hash_embedding_per_hash_dim
                        if hash_embedding_num_hashes > 1
                        and self.hash_embedding_per_hash_dim > 0
                        else None
                    )
                    embs_raw.append(HashedEmbedding(
                        hash_embedding_bucket_size,
                        fid_emb_dim,
                        hash_embedding_num_hashes,
                        padding_idx=0,
                        missing_idx=missing_idx,
                        per_hash_dim=ph,
                        low_freq_ids=_hashed_low_freq_ids_for(
                            self.hashed_low_freq_id_maps, domain, fid),
                    ))
                elif emb_skip_threshold > 0 and int(vs) > emb_skip_threshold:
                    embs_raw.append(None)
                else:
                    num_embeddings = int(vs) + (2 if missing_idx is not None else 1)
                    embs_raw.append(nn.Embedding(num_embeddings, fid_emb_dim, padding_idx=0))
            module_list = nn.ModuleList([e for e in embs_raw if e is not None])
            # Map from position index to real index in module_list (-1 if skipped)
            index_map = []
            real_idx = 0
            for e in embs_raw:
                if e is not None:
                    index_map.append(real_idx)
                    real_idx += 1
                else:
                    index_map.append(-1)
            is_id = [int(vs) > seq_id_threshold for vs in vocab_sizes]
            return module_list, index_map, is_id, emb_dims

        # ================== Dynamic Sequence Embeddings ==================
        self._seq_embs = nn.ModuleDict()
        self._seq_emb_index = {}    # domain -> index_map
        self._seq_is_id = {}        # domain -> is_id list
        self._seq_emb_dims = {}     # domain -> per-position embedding dims
        self._seq_vocab_sizes = {}  # domain -> vocab_sizes list
        self._seq_proj = nn.ModuleDict()
        self._seq_field_dcn: Optional[nn.ModuleDict] = (
            nn.ModuleDict() if use_seq_field_dcn else None
        )
        # domain -> list of position indices whose fid is an action-type fid
        self._seq_action_type_positions: Dict[str, List[int]] = {}
        # domain -> ModuleList of Linear(fid_emb_dim, d_model), aligned with
        # _seq_action_type_positions
        self._seq_action_type_proj: Optional[nn.ModuleDict] = (
            nn.ModuleDict() if self.use_action_type_as_seq_bias else None
        )

        action_type_fid_set = set(ACTION_TYPE_FIDS)

        for domain in self.seq_domains:
            vs = seq_vocab_sizes[domain]
            embs, idx_map, is_id, seq_emb_dims = _make_seq_embs(
                domain,
                vs,
                self.seq_feature_ids.get(domain),
            )
            self._seq_embs[domain] = embs
            self._seq_emb_index[domain] = idx_map
            self._seq_is_id[domain] = is_id
            self._seq_emb_dims[domain] = seq_emb_dims
            self._seq_vocab_sizes[domain] = vs

            # Identify action-type positions for this domain.
            domain_fids = list(self.seq_feature_ids.get(domain, []))
            action_positions: List[int] = []
            if self.use_action_type_as_seq_bias and domain_fids:
                for pos_idx, fid in enumerate(domain_fids):
                    if int(fid) in action_type_fid_set:
                        if idx_map[pos_idx] == -1:
                            raise ValueError(
                                f"use_action_type_as_seq_bias=True but "
                                f"fid={fid} in domain={domain} has no "
                                f"embedding (skipped/no-vocab)."
                            )
                        action_positions.append(pos_idx)
                if not action_positions:
                    raise ValueError(
                        f"use_action_type_as_seq_bias=True but domain "
                        f"'{domain}' contains none of "
                        f"ACTION_TYPE_FIDS={ACTION_TYPE_FIDS}."
                    )
            self._seq_action_type_positions[domain] = action_positions

            # Exclude action-type fid dims from the proj input.
            excluded_dim = sum(seq_emb_dims[p] for p in action_positions)
            seq_cat_dim = sum(seq_emb_dims) - excluded_dim + (
                2 * emb_dim if use_seq_time_feats else 0
            )
            self._seq_proj[domain] = nn.Sequential(
                nn.Linear(seq_cat_dim, d_model),
                nn.LayerNorm(d_model),
            )
            if self._seq_field_dcn is not None:
                self._seq_field_dcn[domain] = CrossNet(
                    seq_cat_dim,
                    num_layers=seq_field_dcn_layers,
                    low_rank=seq_field_dcn_low_rank,
                )

            # Per-fid lightweight projection (small_dim -> d_model).
            if self._seq_action_type_proj is not None:
                self._seq_action_type_proj[domain] = nn.ModuleList([
                    nn.Linear(seq_emb_dims[p], d_model) for p in action_positions
                ])

        self._seq_field_senet: Optional[nn.ModuleDict] = None
        if use_seq_field_senet:
            self._seq_field_senet = nn.ModuleDict()
            for domain in self.seq_domains:
                vs = seq_vocab_sizes[domain]
                num_fields = (
                    len(vs)
                    - len(self._seq_action_type_positions.get(domain, []))
                    + (2 if use_seq_time_feats else 0)
                )
                self._seq_field_senet[domain] = SeqFieldSENet(
                    num_fields, seq_field_senet_reduction)

        # ================== Time Interval Bucket Embedding (optional) ==================
        if num_time_buckets > 0:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)

        # ================== Absolute Timestamp Side-info Embeddings (optional) ==================
        if use_seq_time_feats or self.share_item_seq_time_embeddings:
            self.seq_hour_embedding = nn.Embedding(
                26 if self.separate_missing_embeddings else 25,
                emb_dim,
                padding_idx=0,
            )
            self.seq_wday_embedding = nn.Embedding(
                9 if self.separate_missing_embeddings else 8,
                emb_dim,
                padding_idx=0,
            )

        # ================== Sequence Timestamp Sin/Cos Projection (optional) ==================
        if use_seq_time_sincos_feats:
            self.seq_time_sincos_proj = nn.Linear(4, d_model, bias=False)

        # ================== Item Timestamp Side-info Embeddings (optional) ==================
        if use_item_time_feats:
            if self.share_item_seq_time_embeddings:
                self.item_hour_embedding = self.seq_hour_embedding
                self.item_wday_embedding = self.seq_wday_embedding
            else:
                self.item_hour_embedding = nn.Embedding(
                    26 if self.separate_missing_embeddings else 25,
                    emb_dim,
                    padding_idx=0,
                )
                self.item_wday_embedding = nn.Embedding(
                    9 if self.separate_missing_embeddings else 8,
                    emb_dim,
                    padding_idx=0,
                )

        # ================== HyFormer Components ==================
        # MultiSeqQueryGenerator
        self.query_generator = MultiSeqQueryGenerator(
            d_model=d_model,
            num_ns=self.num_ns,
            num_queries=num_queries,
            num_sequences=self.num_sequences,
            hidden_mult=hidden_mult,
            use_seq_senet_pooling=use_query_seq_senet_pooling,
            seq_senet_reduction=query_seq_senet_reduction,
            use_query_context_film_pooling=use_query_context_film_pooling,
            num_user_context_tokens=self.num_user_context_tokens,
            num_item_context_tokens=self.num_item_context_tokens,
            use_query_seq_din_pooling=use_query_seq_din_pooling,
            query_seq_din_hidden_mult=query_seq_din_hidden_mult,
        )

        # MultiSeqHyFormerBlock stack
        self.blocks = nn.ModuleList([
            MultiSeqHyFormerBlock(
                d_model=d_model,
                num_heads=num_heads,
                num_queries=num_queries,
                num_ns=self.num_ns,
                num_sequences=self.num_sequences,
                seq_encoder_type=seq_encoder_type,
                hidden_mult=hidden_mult,
                dropout=dropout_rate,
                top_k=seq_top_k,
                causal=seq_causal,
                rank_mixer_mode=rank_mixer_mode,
                use_rank_mixer_unshared_ffn=use_rank_mixer_unshared_ffn,
                num_user_context_tokens=self.num_user_context_tokens,
                num_item_context_tokens=self.num_item_context_tokens,
                use_mixer_seq_din_token=use_mixer_seq_din_token,
                mixer_seq_din_hidden_mult=mixer_seq_din_hidden_mult,
                mixer_seq_din_num_tokens=mixer_seq_din_num_tokens,
                use_pre_transformer_seq_din_fusion=use_pre_transformer_seq_din_fusion,
                pre_transformer_seq_din_hidden_mult=pre_transformer_seq_din_hidden_mult,
                pre_transformer_seq_din_target_idx=self.pre_transformer_seq_din_target_idx,
                use_residual_branch_scale=use_residual_branch_scale,
                residual_branch_scale_init=residual_branch_scale_init,
                use_user_item_fusion_token=self.use_user_item_fusion_token,
            )
            for _ in range(num_hyformer_blocks)
        ])

        # ================== RoPE ==================
        if use_rope:
            head_dim = d_model // num_heads
            self.rotary_emb = RotaryEmbedding(dim=head_dim, base=rope_base)
        else:
            self.rotary_emb = None

        # Output projection
        output_num_tokens = 1 if self.use_mean_pool_output_tokens else num_queries * self.num_sequences
        self.output_proj = nn.Sequential(
            nn.Linear(output_num_tokens * d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Dropout
        self.emb_dropout = nn.Dropout(dropout_rate)

        # Classifier
        self.clsfier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, action_num)
        )

        # Strong Time Residual
        self.use_strong_time_residual = use_strong_time_residual
        if use_strong_time_residual:
            self.strong_time_residual = StrongTimeResidual(
                d_model, action_num, time_residual_y_t_init)

        # Initialize parameters
        self._init_params()

        # Log emb_skip_threshold filtering / hashing stats
        if emb_skip_threshold > 0:
            def _count_filtered(vocab_sizes, emb_index):
                filtered = sum(1 for idx in emb_index if idx == -1)
                return filtered, len(vocab_sizes)
            def _count_hashed(modules):
                return sum(1 for module in modules if isinstance(module, HashedEmbedding))
            def _count_hybrid(modules):
                return sum(1 for module in modules if isinstance(module, FrequentHashEmbedding))
            for domain in self.seq_domains:
                f, t = _count_filtered(self._seq_vocab_sizes[domain], self._seq_emb_index[domain])
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {domain} skipped {f}/{t} features")
                h = _count_hashed(self._seq_embs[domain])
                if h > 0:
                    logging.info(
                        f"emb_skip_threshold={emb_skip_threshold}: {domain} hashed {h}/{t} features "
                        f"(bucket_size={hash_embedding_bucket_size}, num_hashes={hash_embedding_num_hashes})")
                hybrid = _count_hybrid(self._seq_embs[domain])
                if hybrid > 0:
                    logging.info(f"FrequentHashEmbedding: {domain} hybridized {hybrid}/{t} features")
            for name, tokenizer in [
                ("user_ns", self.user_ns_tokenizer),
                ("item_ns", self.item_ns_tokenizer),
            ]:
                f = sum(1 for idx in tokenizer._emb_index if idx == -1)
                t = len(tokenizer._emb_index)
                if f > 0:
                    logging.info(f"emb_skip_threshold={emb_skip_threshold}: {name} skipped {f}/{t} features")
                h = _count_hashed(tokenizer.embs)
                if h > 0:
                    logging.info(
                        f"emb_skip_threshold={emb_skip_threshold}: {name} hashed {h}/{t} features "
                        f"(bucket_size={hash_embedding_bucket_size}, num_hashes={hash_embedding_num_hashes})")

    def _init_params(self) -> None:
        """Applies Xavier initialization to all embedding weights."""
        for domain in self.seq_domains:
            for emb in self._seq_embs[domain]:
                if isinstance(emb, FrequentHashEmbedding):
                    emb.reset_parameters()
                    continue
                if isinstance(emb, HashedEmbedding):
                    emb.reset_parameters()
                    continue
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        for tokenizer in [self.user_ns_tokenizer, self.item_ns_tokenizer]:
            for emb in tokenizer.embs:
                if isinstance(emb, FrequentHashEmbedding):
                    emb.reset_parameters()
                    continue
                if isinstance(emb, HashedEmbedding):
                    emb.reset_parameters()
                    continue
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.user_sparse_dense_pair_residual is not None:
            for emb in self.user_sparse_dense_pair_residual.embs:
                nn.init.xavier_normal_(emb.weight.data)
                emb.weight.data[0, :] = 0

        if self.num_time_buckets > 0:
            nn.init.xavier_normal_(self.time_embedding.weight.data)
            self.time_embedding.weight.data[0, :] = 0

        if self.use_seq_time_feats or self.share_item_seq_time_embeddings:
            nn.init.xavier_normal_(self.seq_hour_embedding.weight.data)
            self.seq_hour_embedding.weight.data[0, :] = 0
            nn.init.xavier_normal_(self.seq_wday_embedding.weight.data)
            self.seq_wday_embedding.weight.data[0, :] = 0

        if self.use_item_time_feats and not self.share_item_seq_time_embeddings:
            nn.init.xavier_normal_(self.item_hour_embedding.weight.data)
            self.item_hour_embedding.weight.data[0, :] = 0
            nn.init.xavier_normal_(self.item_wday_embedding.weight.data)
            self.item_wday_embedding.weight.data[0, :] = 0

        if self.use_seq_time_sincos_feats:
            nn.init.xavier_normal_(self.seq_time_sincos_proj.weight.data)

        if self.query_generator.use_seq_senet_pooling:
            for scorer in self.query_generator.query_seq_senet_scorers:
                nn.init.xavier_normal_(scorer[0].weight.data)
                nn.init.zeros_(scorer[0].bias.data)
                nn.init.zeros_(scorer[2].weight.data)
                nn.init.zeros_(scorer[2].bias.data)
            if self.query_generator.use_query_context_film_pooling:
                for film in self.query_generator.query_context_films:
                    nn.init.xavier_normal_(film[1].weight.data)
                    nn.init.zeros_(film[1].bias.data)
                    nn.init.zeros_(film[3].weight.data)
                    nn.init.zeros_(film[3].bias.data)
        if self.query_generator.use_query_seq_din_pooling:
            for scorer in self.query_generator.query_seq_din_scorers:
                nn.init.xavier_normal_(scorer[1].weight.data)
                nn.init.zeros_(scorer[1].bias.data)
                nn.init.xavier_normal_(scorer[3].weight.data)
                nn.init.zeros_(scorer[3].bias.data)
                nn.init.zeros_(scorer[5].weight.data)
                nn.init.zeros_(scorer[5].bias.data)
        if self.use_mixer_seq_din_token:
            for block in self.blocks:
                for scorer in block.mixer_seq_din_scorers:
                    nn.init.xavier_normal_(scorer[1].weight.data)
                    nn.init.zeros_(scorer[1].bias.data)
                    nn.init.xavier_normal_(scorer[3].weight.data)
                    nn.init.zeros_(scorer[3].bias.data)
                    nn.init.zeros_(scorer[5].weight.data)
                    nn.init.zeros_(scorer[5].bias.data)
        if self.use_pre_transformer_seq_din_fusion:
            for block in self.blocks:
                scorer = block.pre_transformer_seq_din_scorer
                nn.init.xavier_normal_(scorer[1].weight.data)
                nn.init.zeros_(scorer[1].bias.data)
                nn.init.xavier_normal_(scorer[3].weight.data)
                nn.init.zeros_(scorer[3].bias.data)
                nn.init.zeros_(scorer[5].weight.data)
                nn.init.zeros_(scorer[5].bias.data)
                interest_mlp = block.pre_transformer_seq_din_interest_mlp
                nn.init.xavier_normal_(interest_mlp[1].weight.data)
                nn.init.zeros_(interest_mlp[1].bias.data)
                nn.init.xavier_normal_(interest_mlp[3].weight.data)
                nn.init.zeros_(interest_mlp[3].bias.data)

    def reinit_high_cardinality_params(
        self, cardinality_threshold: int = 10000
    ) -> "set[int]":
        """Reinitializes only high-cardinality embeddings.

        Time bucket, hour-of-day, and weekday embeddings are always preserved
        because they are low-cardinality time side features.

        Args:
            cardinality_threshold: Only embeddings with vocab_size exceeding
                this value are reinitialized.

        Returns:
            A set of data_ptr() values for reinitialized parameters.
        """
        reinit_count = 0
        skip_count = 0
        reinit_ptrs = set()

        def _maybe_reinit_embedding(emb: nn.Embedding, vocab_size: int) -> None:
            nonlocal reinit_count, skip_count
            if int(vocab_size) > cardinality_threshold:
                if isinstance(emb, FrequentHashEmbedding):
                    emb.reset_parameters()
                    reinit_ptrs.add(emb.main_embedding.weight.data_ptr())
                    reinit_ptrs.add(emb.hash_embedding.weight.data_ptr())
                    if isinstance(emb.hash_project, nn.Linear):
                        reinit_ptrs.add(emb.hash_project.weight.data_ptr())
                elif isinstance(emb, HashedEmbedding):
                    emb.reset_parameters()
                    reinit_ptrs.add(emb.weight.data_ptr())
                else:
                    nn.init.xavier_normal_(emb.weight.data)
                    emb.weight.data[0, :] = 0
                    reinit_ptrs.add(emb.weight.data_ptr())
                reinit_count += 1
            else:
                skip_count += 1

        for emb_list, vocab_sizes, emb_index in [
            (self._seq_embs[d], self._seq_vocab_sizes[d], self._seq_emb_index[d])
            for d in self.seq_domains
        ]:
            for i, vs in enumerate(vocab_sizes):
                real_idx = emb_index[i]
                if real_idx == -1:
                    # Skipped by emb_skip_threshold, no embedding to reinit
                    continue
                emb = emb_list[real_idx]
                _maybe_reinit_embedding(emb, int(vs))

        for tokenizer, specs in [
            (self.user_ns_tokenizer, self.user_ns_tokenizer.feature_specs),
            (self.item_ns_tokenizer, self.item_ns_tokenizer.feature_specs),
        ]:
            for i, (vs, offset, length) in enumerate(specs):
                real_idx = tokenizer._emb_index[i]
                if real_idx == -1:
                    continue
                emb = tokenizer.embs[real_idx]
                _maybe_reinit_embedding(emb, int(vs))

        if self.user_sparse_dense_pair_residual is not None:
            for emb, (_, vs, _, _, _) in zip(
                self.user_sparse_dense_pair_residual.embs,
                self.user_sparse_dense_pair_residual.pair_specs,
            ):
                _maybe_reinit_embedding(emb, int(vs))

        if self.num_time_buckets > 0:
            skip_count += 1
        if self.use_seq_time_feats or self.share_item_seq_time_embeddings:
            # Preserve time side-feature embeddings regardless of the
            # cardinality threshold; they should learn continuously across epochs.
            skip_count += 2
        if self.use_item_time_feats and not self.share_item_seq_time_embeddings:
            skip_count += 2

        logging.info(f"Re-initialized {reinit_count} high-cardinality Embeddings "
                     f"(vocab>{cardinality_threshold}), kept {skip_count}")
        return reinit_ptrs

    def get_sparse_params(self) -> List[nn.Parameter]:
        """Returns all embedding table parameters (optimized with Adagrad)."""
        sparse_params = set()
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                sparse_params.add(module.weight.data_ptr())
        return [p for p in self.parameters() if p.data_ptr() in sparse_params]

    def get_dense_params(self) -> List[nn.Parameter]:
        """Returns all non-embedding parameters (optimized with AdamW)."""
        sparse_ptrs = {p.data_ptr() for p in self.get_sparse_params()}
        return [p for p in self.parameters() if p.data_ptr() not in sparse_ptrs]

    def _embed_seq_domain(
        self,
        seq: torch.Tensor,
        sideinfo_embs: nn.ModuleList,
        proj: nn.Module,
        is_id: List[bool],
        emb_index: List[int],
        emb_dims: List[int],
        time_bucket_ids: torch.Tensor,
        timestamps: torch.Tensor,
        field_senet: Optional[nn.Module] = None,
        field_dcn: Optional[nn.Module] = None,
        action_type_positions: Optional[List[int]] = None,
        action_type_proj: Optional[nn.ModuleList] = None,
    ) -> torch.Tensor:
        """Embeds a sequence domain by concatenating sideinfo embeddings and projecting to d_model.

        When ``action_type_positions``/``action_type_proj`` are provided, the
        embeddings at those positions are NOT concatenated into the projection
        input. Instead each is independently projected to ``d_model`` and the
        results are summed into the projected token embedding.
        """
        B, S, L = seq.shape
        action_positions_set = (
            set(action_type_positions) if action_type_positions else set()
        )
        emb_list = []
        action_emb_list: List[torch.Tensor] = []
        for i in range(S):
            real_idx = emb_index[i] if i < len(emb_index) else -1
            if real_idx == -1:
                # Feature skipped by emb_skip_threshold: output zero vector
                if i in action_positions_set:
                    # Should not happen (init guards against this), but stay
                    # safe by emitting a zero d_model bias.
                    action_emb_list.append(
                        seq.new_zeros(B, L, self.d_model, dtype=torch.float))
                else:
                    emb_list.append(
                        seq.new_zeros(B, L, emb_dims[i], dtype=torch.float))
            else:
                emb = sideinfo_embs[real_idx]
                e = emb(seq[:, i, :])  # (B, L, emb_dim)
                if isinstance(emb, HashedEmbedding):
                    e = self.hash_embedding_dropout(e)
                elif is_id[i] and self.training:
                    e = self.seq_id_emb_dropout(e)
                if i in action_positions_set:
                    action_emb_list.append(e)
                else:
                    emb_list.append(e)
        if self.use_seq_time_feats:
            hour_ids, wday_ids = self._make_time_feat_ids(timestamps)
            emb_list.append(self.seq_hour_embedding(hour_ids))
            emb_list.append(self.seq_wday_embedding(wday_ids))
        if field_senet is not None:
            x = torch.stack(emb_list, dim=2)
            w = field_senet(x)
            x = x * w.unsqueeze(-1)
            cat_emb = x.reshape(B, L, -1)
        else:
            cat_emb = torch.cat(emb_list, dim=-1)  # (B, L, (S + optional hour/wday)*emb_dim)
        if field_dcn is not None:
            cat_emb = field_dcn(cat_emb)
        token_emb = F.gelu(proj(cat_emb))  # (B, L, D)

        if action_type_proj is not None and action_emb_list:
            bias = action_type_proj[0](action_emb_list[0])
            for k in range(1, len(action_emb_list)):
                bias = bias + action_type_proj[k](action_emb_list[k])
            token_emb = token_emb + bias

        if self.use_seq_time_sincos_feats:
            token_emb = token_emb + self.seq_time_sincos_proj(
                self._make_time_sincos_feats(timestamps).to(dtype=token_emb.dtype))

        # Add time bucket embedding (all-zero ids produce zero vectors via padding_idx=0)
        if self.num_time_buckets > 0:
            token_emb = token_emb + self.time_embedding(time_bucket_ids)

        return token_emb

    def _make_time_feat_ids(self, ts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert per-position Unix seconds to hour and weekday ids.

        Padding timestamps stay at 0; real values use 1-based ids. When
        enabled, in-sequence missing timestamps (negative values) use dedicated
        ids: hour=25, weekday=8.
        """
        valid = ts > 0
        missing = (ts < 0) if self.separate_missing_embeddings else None
        ts = ts.to(dtype=torch.long, device=ts.device)
        ts_local = ts + TZ_OFFSET_SEC

        hour_ids = torch.div(
            torch.remainder(ts_local, 86400), 3600, rounding_mode="floor") + 1
        day_idx = torch.div(ts_local, 86400, rounding_mode="floor")
        wday_ids = torch.remainder(day_idx + 4, 7) + 1

        hour_ids = hour_ids.masked_fill(~valid, 0)
        wday_ids = wday_ids.masked_fill(~valid, 0)
        if missing is not None:
            hour_ids = hour_ids.masked_fill(missing, 25)
            wday_ids = wday_ids.masked_fill(missing, 8)
        return hour_ids, wday_ids

    def _make_time_sincos_feats(self, ts: torch.Tensor) -> torch.Tensor:
        """Convert Unix seconds to hour/week cyclical features.

        Returns ``[..., 4]`` as hour_sin, hour_cos, wday_sin, wday_cos.
        Padding timestamps stay all-zero so they add nothing to token embeddings.
        """
        valid = ts > 0
        ts = ts.to(dtype=torch.long, device=ts.device)
        ts_local = ts + TZ_OFFSET_SEC
        two_pi = 2.0 * math.pi

        hour_f = torch.remainder(ts_local, 86400).to(dtype=torch.float32) / 3600.0
        hour_angle = hour_f * (two_pi / 24.0)
        hour_sin = torch.sin(hour_angle)
        hour_cos = torch.cos(hour_angle)

        day_idx = torch.div(ts_local, 86400, rounding_mode="floor")
        wday = torch.remainder(day_idx + 4, 7).to(dtype=torch.float32)
        wday_angle = wday * (two_pi / 7.0)
        wday_sin = torch.sin(wday_angle)
        wday_cos = torch.cos(wday_angle)

        feats = torch.stack([hour_sin, hour_cos, wday_sin, wday_cos], dim=-1)
        return feats * valid.unsqueeze(-1).to(dtype=feats.dtype)

    def _make_item_time_embs(self, timestamps: torch.Tensor) -> List[torch.Tensor]:
        """Build row-level item hour and weekday embeddings."""
        if not self.use_item_time_feats:
            return []
        hour_ids, wday_ids = self._make_time_feat_ids(timestamps)
        return [
            self.item_hour_embedding(hour_ids),
            self.item_wday_embedding(wday_ids),
        ]

    def _compute_time_context(
        self, inputs: ModelInput, seq_masks_list: list
    ) -> torch.Tensor:
        """Compute z_t: per-domain masked_mean(time_emb) -> avg valid domains."""
        domain_reps = []
        for i, domain in enumerate(self.seq_domains):
            time_bucket_ids = inputs.seq_time_buckets[domain]  # (B, L)
            time_emb = self.time_embedding(time_bucket_ids)    # (B, L, D)
            mask = ~seq_masks_list[i]  # True = valid (invert padding mask)
            mask_f = mask.unsqueeze(-1).to(dtype=time_emb.dtype)
            masked_sum = (time_emb * mask_f).sum(dim=1)        # (B, D)
            count = mask_f.sum(dim=1).clamp(min=1.0)           # (B, 1)
            domain_reps.append(masked_sum / count)
        z_t = torch.stack(domain_reps, dim=0).mean(dim=0)      # (B, D)
        return z_t

    def _make_padding_mask(
        self, seq_len: torch.Tensor, max_len: int
    ) -> torch.Tensor:
        """Generates a padding mask from sequence lengths."""
        device = seq_len.device
        idx = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
        return idx >= seq_len.unsqueeze(1)  # (B, max_len)

    def _build_din_full_sequence_tokens(
        self,
        inputs: ModelInput,
    ) -> Tuple[Optional[list], Optional[list]]:
        """Embed the optional full-sequence copy used only for DIN pooling."""
        if not self.use_query_seq_din_full_sequence:
            return None, None
        if (
            inputs.din_seq_data is None
            or inputs.din_seq_lens is None
            or inputs.din_seq_time_buckets is None
            or inputs.din_seq_timestamps is None
        ):
            raise ValueError("DIN full-sequence pooling requires din_seq_* inputs")

        din_seq_tokens_list = []
        din_seq_masks_list = []
        for domain in self.seq_domains:
            fs = (
                self._seq_field_senet[domain]
                if self._seq_field_senet is not None else None)
            fd = (
                self._seq_field_dcn[domain]
                if self._seq_field_dcn is not None else None)
            tokens = self._embed_seq_domain(
                inputs.din_seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                inputs.din_seq_time_buckets[domain],
                inputs.din_seq_timestamps[domain],
                field_senet=fs,
                field_dcn=fd,
                action_type_positions=self._seq_action_type_positions.get(domain),
                action_type_proj=(
                    self._seq_action_type_proj[domain]
                    if self._seq_action_type_proj is not None else None
                ))
            din_seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(
                inputs.din_seq_lens[domain],
                inputs.din_seq_data[domain].shape[2])
            din_seq_masks_list.append(mask)
        return din_seq_tokens_list, din_seq_masks_list

    def _run_multi_seq_blocks(
        self,
        q_tokens_list: list,
        ns_tokens: torch.Tensor,
        seq_tokens_list: list,
        seq_masks_list: list,
        apply_dropout: bool = True,
        seq_timestamps_list: Optional[List[torch.Tensor]] = None,
        cross_time_buckets_list: Optional[List[torch.Tensor]] = None,
        item_timestamps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs the multi-sequence block stack with dropout and output projection."""
        if apply_dropout:
            q_tokens_list = [self.emb_dropout(q) for q in q_tokens_list]
            ns_tokens = self.emb_dropout(ns_tokens)
            seq_tokens_list = [self.emb_dropout(s) for s in seq_tokens_list]

        curr_qs = q_tokens_list
        curr_ns = ns_tokens
        curr_seqs = seq_tokens_list
        curr_masks = seq_masks_list
        curr_timestamps = seq_timestamps_list
        curr_cross_buckets = cross_time_buckets_list

        # Precompute self-attention temporal biases (reused across blocks when
        # timestamps don't change). Avoids redundant bucketize + embedding lookup.
        cached_seq_biases = None
        if self.use_hstu_temporal_bias and curr_timestamps is not None:
            cached_seq_biases = [
                self.seq_temporal_bias(
                    compute_pairwise_time_buckets(ts, ts, self.bucket_boundaries)
                ) for ts in curr_timestamps
            ]

        for block in self.blocks:
            # Precompute RoPE cos/sin for each sequence
            rope_cos_list = None
            rope_sin_list = None
            if self.rotary_emb is not None:
                rope_cos_list = []
                rope_sin_list = []
                device = curr_seqs[0].device
                for seq_i in curr_seqs:
                    seq_len = seq_i.shape[1]
                    cos, sin = self.rotary_emb(seq_len, device)
                    rope_cos_list.append(cos)
                    rope_sin_list.append(sin)

            curr_qs, curr_ns, curr_seqs, curr_masks, new_timestamps = block(
                q_tokens_list=curr_qs,
                ns_tokens=curr_ns,
                seq_tokens_list=curr_seqs,
                seq_padding_masks=curr_masks,
                rope_cos_list=rope_cos_list,
                rope_sin_list=rope_sin_list,
                seq_timestamps_list=curr_timestamps,
                cross_time_buckets_list=curr_cross_buckets,
                seq_temporal_bias=self.seq_temporal_bias if self.use_hstu_temporal_bias else None,
                cross_temporal_bias=self.cross_temporal_bias if self.use_hstu_temporal_bias else None,
                bucket_boundaries=self.bucket_boundaries if self.use_hstu_temporal_bias else None,
                precomputed_seq_biases=cached_seq_biases,
            )

            # After LongerEncoder compression, timestamps may have changed
            # length — recompute cross-attn time buckets and self-attn biases.
            if new_timestamps is not None and new_timestamps[0] is not None:
                curr_timestamps = new_timestamps
                if self.use_hstu_temporal_bias:
                    # Invalidate and recompute cached biases for new lengths
                    cached_seq_biases = [
                        self.seq_temporal_bias(
                            compute_pairwise_time_buckets(
                                ts, ts, self.bucket_boundaries)
                        ) for ts in new_timestamps
                    ]
                    if item_timestamps is not None:
                        curr_cross_buckets = [
                            compute_cross_time_buckets(
                                item_timestamps, ts, self.bucket_boundaries)
                            for ts in new_timestamps
                        ]

        if self.use_mean_pool_output_tokens:
            q_tokens = torch.cat(curr_qs, dim=1)
            all_tokens = torch.cat([q_tokens, curr_ns] + curr_seqs, dim=1)
            q_mask = torch.ones(
                q_tokens.shape[:2], dtype=torch.bool, device=q_tokens.device)
            ns_mask = torch.ones(
                curr_ns.shape[:2], dtype=torch.bool, device=curr_ns.device)
            seq_valid_masks = [~mask for mask in curr_masks]
            valid_mask = torch.cat([q_mask, ns_mask] + seq_valid_masks, dim=1)
            weights = valid_mask.to(dtype=all_tokens.dtype).unsqueeze(-1)
            output = (all_tokens * weights).sum(dim=1)
            output = output / weights.sum(dim=1).clamp(min=1.0)
        else:
            B = curr_qs[0].shape[0]
            output_tokens = torch.cat(curr_qs, dim=1)  # (B, Nq*S, D)
            output = output_tokens.view(B, -1)
        output = self.output_proj(output)  # (B, D)

        return output

    def forward(self, inputs: ModelInput) -> torch.Tensor:
        """Runs the forward pass of the PCVRHyFormer model."""
        user_dense_feats = _log_transform_dense_slices(
            inputs.user_dense_feats, self.user_dense_log_slices)
        user_int_dense_feats = (
            inputs.user_dense_feats if self.use_user_int_dense_film else user_dense_feats
        )

        # 1. NS tokens: grouped projection
        user_ns = self.user_ns_tokenizer(
            inputs.user_int_feats,
            user_int_dense_feats,
        )   # (B, num_user_groups, D)
        item_extra_embs = self._make_item_time_embs(inputs.item_timestamps)
        item_ns = self.item_ns_tokenizer(
            inputs.item_int_feats,
            extra_embs=item_extra_embs,
        )   # (B, num_item_groups, D)

        ns_parts = [user_ns]
        if self.has_user_dense:
            if self.use_dense_group_projector:
                user_dense_toks = self.user_dense_projector(
                    user_dense_feats)  # (B, num_user_dense_tokens, D)
            else:
                user_dense_token_feats = _drop_dense_slices(
                    user_dense_feats, self.user_dense_token_exclude_slices)
                normalized_user_dense_feats = self.user_dense_norm(user_dense_token_feats)
                user_dense_toks = F.silu(
                    self.user_dense_proj(normalized_user_dense_feats)).unsqueeze(1)  # (B, 1, D)
            if self.user_sparse_dense_pair_residual is not None:
                pair_res = self.user_sparse_dense_pair_residual(
                    inputs.user_int_feats, user_dense_feats)  # (B, D)
                user_dense_toks = user_dense_toks + pair_res.unsqueeze(1)
            ns_parts.append(user_dense_toks)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_feats = self.item_dense_norm(inputs.item_dense_feats)
            item_dense_tok = F.silu(self.item_dense_proj(item_dense_feats)).unsqueeze(1)  # (B, 1, D)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)  # (B, num_ns, D)

        if self.num_cross_layers > 0:
            B_ns = ns_tokens.shape[0]
            ns_flat = ns_tokens.view(B_ns, -1)
            ns_flat = self.cross_net(ns_flat)
            ns_tokens = self.cross_ln(ns_flat.view(B_ns, self.num_ns, self.d_model))

        # 2. Embed each sequence domain (dynamic)
        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            fs = (
                self._seq_field_senet[domain]
                if self._seq_field_senet is not None else None)
            fd = (
                self._seq_field_dcn[domain]
                if self._seq_field_dcn is not None else None)
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                self._seq_emb_dims[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_timestamps[domain],
                field_senet=fs,
                field_dcn=fd,
                action_type_positions=self._seq_action_type_positions.get(domain),
                action_type_proj=(
                    self._seq_action_type_proj[domain]
                    if self._seq_action_type_proj is not None else None
                ))
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        din_seq_tokens_list, din_seq_masks_list = self._build_din_full_sequence_tokens(
            inputs)

        # 3. Generate independent Q tokens per sequence via MultiSeqQueryGenerator
        q_tokens_list = self.query_generator(
            ns_tokens,
            seq_tokens_list,
            seq_masks_list,
            din_seq_tokens_list=din_seq_tokens_list,
            din_seq_padding_masks=din_seq_masks_list,
        )

        # 4. Collect temporal bias data
        seq_timestamps_list = None
        cross_time_buckets_list = None
        item_ts = None
        if self.use_hstu_temporal_bias:
            seq_timestamps_list = [inputs.seq_timestamps[d] for d in self.seq_domains]
            cross_time_buckets_list = [inputs.seq_time_buckets[d] for d in self.seq_domains]
            item_ts = inputs.item_timestamps

        # 5. Dropout + MultiSeqHyFormerBlock stack + output projection
        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=self.training,
            seq_timestamps_list=seq_timestamps_list,
            cross_time_buckets_list=cross_time_buckets_list,
            item_timestamps=item_ts,
        )

        # 6. Classifier
        logits = self.clsfier(output)  # (B, action_num)

        # 7. Strong Time Residual
        if self.use_strong_time_residual:
            z_t = self._compute_time_context(inputs, seq_masks_list)
            logits = logits + self.strong_time_residual(output, z_t)

        return logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs inference without dropout, returning both logits and embeddings."""
        # Reuses forward logic but without dropout
        user_dense_feats = _log_transform_dense_slices(
            inputs.user_dense_feats, self.user_dense_log_slices)
        user_int_dense_feats = (
            inputs.user_dense_feats if self.use_user_int_dense_film else user_dense_feats
        )

        user_ns = self.user_ns_tokenizer(
            inputs.user_int_feats,
            user_int_dense_feats,
        )
        item_extra_embs = self._make_item_time_embs(inputs.item_timestamps)
        item_ns = self.item_ns_tokenizer(
            inputs.item_int_feats,
            extra_embs=item_extra_embs,
        )

        ns_parts = [user_ns]
        if self.has_user_dense:
            if self.use_dense_group_projector:
                user_dense_toks = self.user_dense_projector(
                    user_dense_feats)
            else:
                user_dense_feats_token = _drop_dense_slices(
                    user_dense_feats, self.user_dense_token_exclude_slices)
                user_dense_feats_token = self.user_dense_norm(user_dense_feats_token)
                user_dense_toks = F.silu(
                    self.user_dense_proj(user_dense_feats_token)).unsqueeze(1)
            if self.user_sparse_dense_pair_residual is not None:
                pair_res = self.user_sparse_dense_pair_residual(
                    inputs.user_int_feats, inputs.user_dense_feats)
                user_dense_toks = user_dense_toks + pair_res.unsqueeze(1)
            ns_parts.append(user_dense_toks)
        ns_parts.append(item_ns)
        if self.has_item_dense:
            item_dense_feats = self.item_dense_norm(inputs.item_dense_feats)
            item_dense_tok = F.silu(self.item_dense_proj(item_dense_feats)).unsqueeze(1)
            ns_parts.append(item_dense_tok)

        ns_tokens = torch.cat(ns_parts, dim=1)

        if self.num_cross_layers > 0:
            B_ns = ns_tokens.shape[0]
            ns_flat = ns_tokens.view(B_ns, -1)
            ns_flat = self.cross_net(ns_flat)
            ns_tokens = self.cross_ln(ns_flat.view(B_ns, self.num_ns, self.d_model))

        seq_tokens_list = []
        seq_masks_list = []
        for domain in self.seq_domains:
            fs = (
                self._seq_field_senet[domain]
                if self._seq_field_senet is not None else None)
            fd = (
                self._seq_field_dcn[domain]
                if self._seq_field_dcn is not None else None)
            tokens = self._embed_seq_domain(
                inputs.seq_data[domain],
                self._seq_embs[domain], self._seq_proj[domain],
                self._seq_is_id[domain], self._seq_emb_index[domain],
                self._seq_emb_dims[domain],
                inputs.seq_time_buckets[domain],
                inputs.seq_timestamps[domain],
                field_senet=fs,
                field_dcn=fd,
                action_type_positions=self._seq_action_type_positions.get(domain),
                action_type_proj=(
                    self._seq_action_type_proj[domain]
                    if self._seq_action_type_proj is not None else None
                ))
            seq_tokens_list.append(tokens)
            mask = self._make_padding_mask(inputs.seq_lens[domain], inputs.seq_data[domain].shape[2])
            seq_masks_list.append(mask)

        din_seq_tokens_list, din_seq_masks_list = self._build_din_full_sequence_tokens(
            inputs)

        q_tokens_list = self.query_generator(
            ns_tokens,
            seq_tokens_list,
            seq_masks_list,
            din_seq_tokens_list=din_seq_tokens_list,
            din_seq_padding_masks=din_seq_masks_list,
        )

        # Collect temporal bias data
        seq_timestamps_list = None
        cross_time_buckets_list = None
        item_ts = None
        if self.use_hstu_temporal_bias:
            seq_timestamps_list = [inputs.seq_timestamps[d] for d in self.seq_domains]
            cross_time_buckets_list = [inputs.seq_time_buckets[d] for d in self.seq_domains]
            item_ts = inputs.item_timestamps

        output = self._run_multi_seq_blocks(
            q_tokens_list, ns_tokens, seq_tokens_list, seq_masks_list,
            apply_dropout=False,
            seq_timestamps_list=seq_timestamps_list,
            cross_time_buckets_list=cross_time_buckets_list,
            item_timestamps=item_ts,
        )

        logits = self.clsfier(output)

        if self.use_strong_time_residual:
            z_t = self._compute_time_context(inputs, seq_masks_list)
            logits = logits + self.strong_time_residual(output, z_t)

        return logits, output
