"""Contracts for versioned feedhorn spectral-polarization feature encoding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

FEATURE_NAMES: tuple[str, ...] = (
    "freq_mismatch_rel", "xpol_margin_db", "tsys_inv_eff",
    "vswr_penalty", "gain_dbi_scaled", "pol_alignment_score",
)


@dataclass(frozen=True)
class BandProfile:
    band_code: str
    nominal_freq_ghz: float
    min_freq_ghz: float
    max_freq_ghz: float
    xpol_floor_db: float
    nominal_tsys_k: float
    vswr_target: float


@dataclass(frozen=True)
class BandProfileRegistry:
    encoder_version: str
    missing_sentinels: tuple[float, ...]
    extreme_abs_threshold: float
    bands: Mapping[str, BandProfile]

    def get_band(self, band_code: str) -> BandProfile:
        if band_code in self.bands:
            return self.bands[band_code]
        return BandProfile(band_code, 10.0, 1.0, 100.0, 25.0, 50.0, 1.3)


@dataclass(frozen=True)
class EncoderScaleState:
    encoder_version: str
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_var_flags: tuple[bool, ...]
    calibration_count: int


@dataclass(frozen=True)
class EncodedFeedVector:
    candidate_id: str
    task_id: str
    station_code: str
    horn_id: str
    shard_id: str
    band_code: str
    is_mmwave_rare: bool
    encoder_version: str
    raw_features: tuple[float, ...]
    scaled_features: tuple[float, ...]
    valid_mask: tuple[bool, ...]
    sentinel_hits: int
    extreme_clamped_hits: int
    base_weight: float
    relevance_grade: float
    sys_temp_k_raw: float | None
    xpol_db_raw: float | None
    vswr_raw: float | None

    def missing_ratio(self) -> float:
        return 1.0 if not self.valid_mask else sum(not f for f in self.valid_mask) / len(self.valid_mask)
