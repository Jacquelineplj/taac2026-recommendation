"""Time-distribution sample weights for training (vs inference cutoff)."""

from typing import Optional

import numpy as np

# Bucketize day/hour in Beijing time (UTC+8) — competition data is logged in CST.
TZ_OFFSET_SEC = 8 * 3600

# Optional extra loss reweighting (--reweight_loss): multipliers stack on raw weight.
REWEIGHT_LOSS_HOUR_MULT_DEFAULT = 1.2
REWEIGHT_LOSS_DAY_MULT_DEFAULT = 1.2


def test_start_h(test_anchor_day: int, test_anchor_hour: int) -> int:
    return int(test_anchor_day) * 24 + int(test_anchor_hour)


def compute_sample_weight(
    unix_day: int,
    hour: int,
    half_life_h: float = 24.0,
    weekend_mult: float = 2.0,
    late_night_mult: float = 2.0,
    evening_mult: float = 1.3,
    dow_anchor_day: int = 20530,
    test_anchor_day: int = 20534,
    test_anchor_hour: int = 23,
) -> float:
    test_h = test_start_h(test_anchor_day, test_anchor_hour)
    dist_h = test_h - (unix_day * 24 + hour)
    w_time = float(np.exp(-np.log(2) * dist_h / half_life_h))

    dow = (unix_day - dow_anchor_day + 1) % 7
    w_day = weekend_mult if dow >= 5 else 1.0

    if hour >= 22 or hour <= 2:
        w_hour = late_night_mult
    elif hour >= 18:
        w_hour = evening_mult
    else:
        w_hour = 1.0

    return w_time * w_day * w_hour


def compute_reweight_only_sample_weights_for_batch(
    timestamps: np.ndarray,
    hour_mult: float = REWEIGHT_LOSS_HOUR_MULT_DEFAULT,
    day_mult: float = REWEIGHT_LOSS_DAY_MULT_DEFAULT,
    boost_unix_day: int = 20534,
) -> np.ndarray:
    """Per-row weights from hour/day boosts only (base 1.0). No divide-by-mean.

    Valid rows ``timestamp > 0``: multiply stacked boosts for hours in
    22–23 / 0–2 and ``unix_day == boost_unix_day``. Invalid timestamps use 1.0.
    """
    ts = timestamps.astype(np.int64, copy=False)
    ts_local = ts + TZ_OFFSET_SEC
    unix_day = ts_local // 86400
    hour = (ts_local % 86400) // 3600
    bo = int(boost_unix_day)
    hw = float(hour_mult)
    dw = float(day_mult)

    hour_boost = np.where(
        (hour >= 22) | (hour <= 2), np.float64(hw), 1.0)
    day_boost = np.where(unix_day == bo, np.float64(dw), 1.0)
    w = (hour_boost * day_boost).astype(np.float64)
    w = np.where(ts > 0, w, 1.0)
    return w.astype(np.float32)


def normalize_weights(
    weights: np.ndarray,
    clip_max: float = 10.0,
    mean_denominator: Optional[float] = None,
) -> np.ndarray:
    """Scale weights by ``mean_denominator`` when set (global dataset mean),
    otherwise by ``weights.mean()`` (per-batch normalization). Invalid or
    non-positive denominators yield all-ones.
    """
    w = weights.astype(np.float64, copy=True)
    denom = (
        float(mean_denominator)
        if mean_denominator is not None
        else float(w.mean())
    )
    if denom <= 0.0:
        return np.ones_like(weights, dtype=np.float32)
    w = w / denom
    return np.clip(w, 0.0, clip_max).astype(np.float32)


def compute_raw_sample_weights_for_batch(
    timestamps: np.ndarray,
    half_life_h: float = 24.0,
    weekend_mult: float = 2.0,
    late_night_mult: float = 2.0,
    evening_mult: float = 1.3,
    dow_anchor_day: int = 20530,
    test_anchor_day: int = 20534,
    test_anchor_hour: int = 23,
    reweight_loss: bool = False,
    reweight_loss_hour_mult: float = REWEIGHT_LOSS_HOUR_MULT_DEFAULT,
    reweight_loss_day_mult: float = REWEIGHT_LOSS_DAY_MULT_DEFAULT,
    reweight_loss_boost_unix_day: int = 20534,
) -> np.ndarray:
    """Unnormalized temporal weights shaped like ``timestamps``.

    Rows with ``timestamp <= 0`` use raw weight ``1.0`` (neutral), matching
    the training dataset convention before normalization.
    """
    ts = timestamps.astype(np.int64, copy=False)
    ts_local = ts + TZ_OFFSET_SEC
    unix_day = ts_local // 86400
    hour = (ts_local % 86400) // 3600

    test_h = float(test_start_h(test_anchor_day, test_anchor_hour))
    dist_h = test_h - (
        unix_day.astype(np.float64) * 24.0 + hour.astype(np.float64))
    w_time = np.exp(-np.log(2.0) * dist_h / float(half_life_h))

    dow = (unix_day - dow_anchor_day + 1) % 7
    w_day = np.where(dow >= 5, np.float64(weekend_mult), 1.0)

    night = (hour >= 22) | (hour <= 2)
    eve = (~night) & (hour >= 18)
    w_hour = np.where(
        night,
        np.float64(late_night_mult),
        np.where(eve, np.float64(evening_mult), 1.0),
    ).astype(np.float64)

    w = (w_time * w_day * w_hour).astype(np.float64)

    invalid = ts <= 0
    if np.any(invalid):
        w = w.copy()
        w[invalid] = 1.0

    if reweight_loss:
        hw = float(reweight_loss_hour_mult)
        dw = float(reweight_loss_day_mult)
        bo = int(reweight_loss_boost_unix_day)
        hour_boost = np.where(
            (hour >= 22) | (hour <= 2), np.float64(hw), 1.0)
        day_boost = np.where(unix_day == bo, np.float64(dw), 1.0)
        stack = hour_boost * day_boost
        w = np.where(ts > 0, w * stack, w)

    return w


def compute_sample_weights_for_batch(
    timestamps: np.ndarray,
    half_life_h: float = 24.0,
    weekend_mult: float = 2.0,
    late_night_mult: float = 2.0,
    evening_mult: float = 1.3,
    dow_anchor_day: int = 20530,
    test_anchor_day: int = 20534,
    test_anchor_hour: int = 23,
    clip_max: float = 10.0,
    mean_denominator: Optional[float] = None,
    reweight_loss: bool = False,
    reweight_loss_hour_mult: float = REWEIGHT_LOSS_HOUR_MULT_DEFAULT,
    reweight_loss_day_mult: float = REWEIGHT_LOSS_DAY_MULT_DEFAULT,
    reweight_loss_boost_unix_day: int = 20534,
) -> np.ndarray:
    """Vectorized normalized weights for a batch of epoch-second timestamps.

    ``mean_denominator``: when ``None``, divide each batch by its mean; when
    set (e.g. global training-set mean raw weight), divide by that value.
    """
    w = compute_raw_sample_weights_for_batch(
        timestamps,
        half_life_h=half_life_h,
        weekend_mult=weekend_mult,
        late_night_mult=late_night_mult,
        evening_mult=evening_mult,
        dow_anchor_day=dow_anchor_day,
        test_anchor_day=test_anchor_day,
        test_anchor_hour=test_anchor_hour,
        reweight_loss=reweight_loss,
        reweight_loss_hour_mult=reweight_loss_hour_mult,
        reweight_loss_day_mult=reweight_loss_day_mult,
        reweight_loss_boost_unix_day=reweight_loss_boost_unix_day,
    )
    return normalize_weights(w, clip_max=clip_max, mean_denominator=mean_denominator)
