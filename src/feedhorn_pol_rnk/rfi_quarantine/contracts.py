"""Data contracts for radio frequency interference quarantine and mmWave protection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class QuarantinePolicy:
    """Physical telemetry limits and shard corruption thresholds."""

    max_sys_temp_k_standard: float
    max_sys_temp_k_mmwave: float
    quarantine_sys_temp_k: float
    min_xpol_db_standard: float
    min_xpol_db_mmwave: float
    quarantine_xpol_db: float
    max_vswr_standard: float
    max_vswr_mmwave: float
    quarantine_vswr: float
    max_rfi_mad_z: float
    downweight_factor: float
    rare_mmwave_min_weight: float
    rare_mmwave_bands: frozenset[str]
    corrupt_shard_ratio_threshold: float

    def is_rare_band(self, band_code: str, explicit_flag: bool) -> bool:
        return explicit_flag or band_code.upper() in self.rare_mmwave_bands


@dataclass(frozen=True)
class QuarantineDecision:
    """Per-candidate effective weight adjustment and physical audit tag."""

    candidate_id: str
    task_id: str
    shard_id: str
    status: str  # CLEAN | DOWNWEIGHTED | QUARANTINED | RARE_PRESERVED
    original_weight: float
    effective_weight: float
    reason: str
    is_rare_mmwave: bool


@dataclass(frozen=True)
class ShardHealthSummary:
    """Aggregated corruption ratio and verdict for a single subarray shard."""

    shard_id: str
    total_candidates: int
    flagged_candidates: int
    corruption_ratio: float
    shard_quarantined: bool


@dataclass(frozen=True)
class QuarantineReport:
    """Complete RFI triage report for a batch of encoded feedhorn vectors."""

    decisions: tuple[QuarantineDecision, ...]
    weight_map: Mapping[str, float]
    shard_summaries: tuple[ShardHealthSummary, ...]
    quarantined_count: int
    downweighted_count: int
    rare_preserved_count: int
    clean_count: int

    def effective_weight_for(self, candidate_id: str, fallback: float = 0.0) -> float:
        return self.weight_map.get(candidate_id, fallback)
