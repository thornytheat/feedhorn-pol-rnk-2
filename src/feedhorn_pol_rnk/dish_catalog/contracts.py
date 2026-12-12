"""Data contracts for radio array observation tasks and feedhorn candidate slots."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

VALID_POL_MODES = frozenset({"LP_HV", "CP_LR", "DUAL_STOKES"})


@dataclass(frozen=True)
class ObservationTask:
    task_id: str
    band_code: str
    target_freq_ghz: float
    pol_mode: str
    window_start_mjd: float
    window_end_mjd: float
    is_mmwave_rare: bool = False
    epoch_gen: str = "RG-2026-v1"

    def validate(self) -> None:
        if not self.task_id.strip() or not self.band_code.strip():
            raise ValueError("task_id and band_code must be non-empty")
        if self.target_freq_ghz <= 0.0:
            raise ValueError("target_freq_ghz must be positive")
        if self.pol_mode not in VALID_POL_MODES:
            raise ValueError(f"unsupported pol_mode: {self.pol_mode}")
        if self.window_end_mjd < self.window_start_mjd:
            raise ValueError("window_end_mjd must be >= window_start_mjd")


@dataclass(frozen=True)
class FeedCandidate:
    candidate_id: str
    task_id: str
    station_code: str
    horn_id: str
    center_freq_ghz: float | None
    bandwidth_ghz: float | None
    xpol_db: float | None
    sys_temp_k: float | None
    vswr: float | None
    aperture_eff: float | None
    gain_dbi: float | None
    pol_mode: str
    obs_mjd: float
    weight: float = 1.0
    is_padding: bool = False
    relevance_grade: float = 0.0
    shard_id: str = "subarray-default"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "FeedCandidate":
        def _opt(key: str) -> float | None:
            val = raw.get(key)
            return None if val is None or val == "" else float(val)

        return cls(
            candidate_id=str(raw.get("candidate_id", "")), task_id=str(raw.get("task_id", "")),
            station_code=str(raw.get("station_code", "")), horn_id=str(raw.get("horn_id", "")),
            center_freq_ghz=_opt("center_freq_ghz"), bandwidth_ghz=_opt("bandwidth_ghz"),
            xpol_db=_opt("xpol_db"), sys_temp_k=_opt("sys_temp_k"), vswr=_opt("vswr"),
            aperture_eff=_opt("aperture_eff"), gain_dbi=_opt("gain_dbi"),
            pol_mode=str(raw.get("pol_mode", "LP_HV")), obs_mjd=float(raw.get("obs_mjd", 0.0)),
            weight=float(raw.get("weight", 1.0)), is_padding=bool(raw.get("is_padding", False)),
            relevance_grade=float(raw.get("relevance_grade", 0.0)),
            shard_id=str(raw.get("shard_id", "subarray-default")),
        )


@dataclass(frozen=True)
class FeedSlotAudit:
    total_received: int
    valid_count: int
    masked_padding_count: int
    clipped_early_count: int
    clipped_future_count: int
    orphan_task_count: int
    active_mask: tuple[bool, ...]
    dropped_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BatchPartitionPlan:
    mode: str
    canonical_order: tuple[FeedCandidate, ...]
    slices: tuple[tuple[FeedCandidate, ...], ...]
    slice_keys: tuple[str, ...]
    audit: FeedSlotAudit

    def active_count(self) -> int:
        return len(self.canonical_order)

    def slice_sizes(self) -> tuple[int, ...]:
        return tuple(len(chunk) for chunk in self.slices)


def build_task_index(tasks: Sequence[ObservationTask]) -> dict[str, ObservationTask]:
    index: dict[str, ObservationTask] = {}
    for task in tasks:
        task.validate()
        if task.task_id in index:
            raise ValueError(f"duplicate task_id: {task.task_id}")
        index[task.task_id] = task
    return index
