"""Feature extraction, missing sentinel isolation, and extreme-scale robust encoding."""

from __future__ import annotations

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Mapping, Sequence

from feedhorn_pol_rnk.dish_catalog.contracts import FeedCandidate, ObservationTask

from .contracts import BandProfile, BandProfileRegistry, EncodedFeedVector, EncoderScaleState, FEATURE_NAMES

DEFAULT_SENTINELS = (-999.0, -9999.0, 999999.0)
SCALE_CLIP_BOUND = 12.0


def load_band_registry(config_path: Path | None = None) -> BandProfileRegistry:
    path = config_path or (Path(__file__).resolve().parents[3] / "config" / "band_profiles.json")
    if not path.is_file():
        return BandProfileRegistry("band-enc-default", DEFAULT_SENTINELS, 1e6, {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    bands = {
        code: BandProfile(
            band_code=code, nominal_freq_ghz=float(e["nominal_freq_ghz"]),
            min_freq_ghz=float(e["min_freq_ghz"]), max_freq_ghz=float(e["max_freq_ghz"]),
            xpol_floor_db=float(e["xpol_floor_db"]), nominal_tsys_k=float(e["nominal_tsys_k"]),
            vswr_target=float(e["vswr_target"]),
        )
        for code, e in payload.get("bands", {}).items()
    }
    return BandProfileRegistry(
        encoder_version=str(payload.get("encoder_version", "band-enc-2026.11")),
        missing_sentinels=tuple(float(v) for v in payload.get("missing_sentinels", DEFAULT_SENTINELS)),
        extreme_abs_threshold=float(payload.get("extreme_abs_threshold", 1e6)),
        bands=bands,
    )


def is_missing_or_sentinel(value: float | None, sentinels: Sequence[float] = DEFAULT_SENTINELS) -> bool:
    if value is None or not math.isfinite(value):
        return True
    return any(abs(value - marker) <= 1e-9 for marker in sentinels)


def compress_extreme_scalar(value: float, threshold: float = 1e6) -> tuple[float, bool]:
    abs_v = abs(value)
    if abs_v == 0.0:
        return 0.0, False
    if abs_v < 1e-30:
        return math.copysign(1e-30, value), True
    if abs_v > threshold:
        excess = math.log10(abs_v) - math.log10(threshold)
        return math.copysign(threshold * (1.0 + math.log1p(excess)), value), True
    return value, False


def _pol_match_score(task_pol: str, cand_pol: str) -> float:
    if task_pol == cand_pol:
        return 1.0
    return 0.5 if "DUAL_STOKES" in (task_pol, cand_pol) else 0.0


def extract_raw_features(
    candidate: FeedCandidate,
    task: ObservationTask,
    registry: BandProfileRegistry,
) -> tuple[tuple[float, ...], tuple[bool, ...], int, int]:
    profile = registry.get_band(task.band_code)
    sent, thresh = registry.missing_sentinels, registry.extreme_abs_threshold
    raw_vals: list[float] = []
    valid_flags: list[bool] = []
    sentinel_hits = extreme_hits = 0

    def _push(val: float | None) -> None:
        nonlocal sentinel_hits, extreme_hits
        if is_missing_or_sentinel(val, sent):
            sentinel_hits += 1
            raw_vals.append(0.0)
            valid_flags.append(False)
            return
        assert val is not None
        safe_v, clamped = compress_extreme_scalar(val, thresh)
        extreme_hits += int(clamped)
        raw_vals.append(safe_v)
        valid_flags.append(True)

    if is_missing_or_sentinel(candidate.center_freq_ghz, sent) or is_missing_or_sentinel(candidate.bandwidth_ghz, sent):
        _push(None)
    else:
        assert candidate.center_freq_ghz is not None and candidate.bandwidth_ghz is not None
        cf, c1 = compress_extreme_scalar(candidate.center_freq_ghz, thresh)
        bw, c2 = compress_extreme_scalar(abs(candidate.bandwidth_ghz), thresh)
        fm, c3 = compress_extreme_scalar(abs(cf - task.target_freq_ghz) / max(bw, 1e-12), thresh)
        extreme_hits += int(c1 or c2 or c3)
        raw_vals.append(-fm)
        valid_flags.append(True)

    _push(None if is_missing_or_sentinel(candidate.xpol_db, sent) else float(candidate.xpol_db) - profile.xpol_floor_db)

    if is_missing_or_sentinel(candidate.sys_temp_k, sent) or is_missing_or_sentinel(candidate.aperture_eff, sent):
        _push(None)
    else:
        assert candidate.sys_temp_k is not None and candidate.aperture_eff is not None
        ts, c1 = compress_extreme_scalar(max(candidate.sys_temp_k, 1e-12), thresh)
        ef, c2 = compress_extreme_scalar(candidate.aperture_eff, thresh)
        ratio, c3 = compress_extreme_scalar((ef * profile.nominal_tsys_k) / max(ts, 1e-12), thresh)
        extreme_hits += int(c1 or c2 or c3)
        raw_vals.append(ratio)
        valid_flags.append(True)

    _push(None if is_missing_or_sentinel(candidate.vswr, sent) else -max(0.0, float(candidate.vswr) - profile.vswr_target))
    _push(candidate.gain_dbi)
    raw_vals.append(_pol_match_score(task.pol_mode, candidate.pol_mode))
    valid_flags.append(True)
    return tuple(raw_vals), tuple(valid_flags), sentinel_hits, extreme_hits


class BandEncoderService:
    """Fits versioned calibration scalers and encodes feedhorn feature batches."""

    def __init__(self, registry: BandProfileRegistry | None = None) -> None:
        self._registry = registry or load_band_registry()

    @property
    def encoder_version(self) -> str:
        return self._registry.encoder_version

    def fit_scale_state(
        self,
        tasks: Mapping[str, ObservationTask],
        reference_candidates: Sequence[FeedCandidate],
    ) -> EncoderScaleState:
        dim = len(FEATURE_NAMES)
        cols: list[list[Decimal]] = [[] for _ in range(dim)]
        cal_count = 0
        for item in reference_candidates:
            task = tasks.get(item.task_id)
            if task is None or item.is_padding:
                continue
            raw_vec, mask, _, _ = extract_raw_features(item, task, self._registry)
            cal_count += 1
            for idx in range(dim):
                if mask[idx]:
                    cols[idx].append(Decimal(str(raw_vec[idx])))

        means, stds, zero_flags = [], [], []
        with localcontext() as ctx:
            ctx.prec = 50
            for vals in cols:
                if not vals:
                    means.append(0.0)
                    stds.append(1.0)
                    zero_flags.append(True)
                    continue
                n_dec = Decimal(len(vals))
                anchor = vals[0]
                shifted = [v - anchor for v in vals]
                m_shift = sum(shifted, Decimal(0)) / n_dec
                mean_dec = anchor + m_shift
                var_dec = sum((s - m_shift) * (s - m_shift) for s in shifted) / n_dec
                std_dec = var_dec.sqrt() if var_dec > Decimal(0) else Decimal(0)
                is_zero = std_dec < Decimal("1e-15")
                means.append(float(mean_dec))
                stds.append(1.0 if is_zero else float(std_dec))
                zero_flags.append(is_zero)
        return EncoderScaleState(
            self._registry.encoder_version, FEATURE_NAMES,
            tuple(means), tuple(stds), tuple(zero_flags), cal_count,
        )

    def encode_candidates(
        self,
        tasks: Mapping[str, ObservationTask],
        candidates: Sequence[FeedCandidate],
        scale_state: EncoderScaleState,
    ) -> tuple[EncodedFeedVector, ...]:
        if scale_state.encoder_version != self._registry.encoder_version:
            raise ValueError(f"encoder version mismatch: {scale_state.encoder_version} != {self._registry.encoder_version}")
        encoded: list[EncodedFeedVector] = []
        for item in candidates:
            task = tasks.get(item.task_id)
            if task is None:
                continue
            raw_vec, mask, sent_hits, ext_hits = extract_raw_features(item, task, self._registry)
            scaled = tuple(
                0.0 if (not mask[i] or scale_state.zero_var_flags[i])
                else max(-SCALE_CLIP_BOUND, min(SCALE_CLIP_BOUND, (raw_vec[i] - scale_state.means[i]) / scale_state.stds[i]))
                for i in range(len(raw_vec))
            )
            encoded.append(
                EncodedFeedVector(
                    candidate_id=item.candidate_id, task_id=item.task_id, station_code=item.station_code,
                    horn_id=item.horn_id, shard_id=item.shard_id, band_code=task.band_code,
                    is_mmwave_rare=task.is_mmwave_rare, encoder_version=scale_state.encoder_version,
                    raw_features=raw_vec, scaled_features=scaled, valid_mask=mask,
                    sentinel_hits=sent_hits, extreme_clamped_hits=ext_hits,
                    base_weight=item.weight, relevance_grade=item.relevance_grade,
                    sys_temp_k_raw=item.sys_temp_k, xpol_db_raw=item.xpol_db, vswr_raw=item.vswr,
                )
            )
        return tuple(encoded)
