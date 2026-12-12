"""Ingestion, window boundary clipping, padding masking, and canonical sharding."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from .contracts import BatchPartitionPlan, FeedCandidate, FeedSlotAudit, ObservationTask, build_task_index


def canonical_candidate_key(item: FeedCandidate) -> tuple[str, str, str, str]:
    return (item.task_id.strip(), item.station_code.strip(), item.horn_id.strip(), item.candidate_id.strip())


def _is_inactive_slot(item: FeedCandidate) -> bool:
    if item.is_padding:
        return True
    if not (item.candidate_id.strip() and item.horn_id.strip() and item.station_code.strip()):
        return True
    return (not math.isfinite(item.weight)) or item.weight <= 0.0 or (not math.isfinite(item.obs_mjd))


def mask_empty_and_padding_slots(
    candidates: Sequence[FeedCandidate],
) -> tuple[tuple[FeedCandidate, ...], tuple[bool, ...], int]:
    kept, mask, masked = [], [], 0
    for item in candidates:
        active = not _is_inactive_slot(item)
        mask.append(active)
        if active:
            kept.append(item)
        else:
            masked += 1
    return tuple(kept), tuple(mask), masked


def clip_candidates_to_window(
    candidates: Sequence[FeedCandidate],
    task_map: Mapping[str, ObservationTask],
) -> tuple[tuple[FeedCandidate, ...], int, int, int, tuple[str, ...]]:
    kept, dropped = [], []
    early_cnt = future_cnt = orphan_cnt = 0
    for item in candidates:
        task = task_map.get(item.task_id)
        if task is None:
            orphan_cnt += 1
            dropped.append(item.candidate_id)
        elif item.obs_mjd < task.window_start_mjd:
            early_cnt += 1
            dropped.append(item.candidate_id)
        elif item.obs_mjd > task.window_end_mjd:
            future_cnt += 1
            dropped.append(item.candidate_id)
        else:
            kept.append(item)
    return tuple(kept), early_cnt, future_cnt, orphan_cnt, tuple(dropped)


def partition_into_microbatches(
    candidates: Sequence[FeedCandidate],
    batch_size: int,
) -> tuple[tuple[tuple[FeedCandidate, ...], ...], tuple[str, ...]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    ordered = tuple(sorted(candidates, key=canonical_candidate_key))
    slices = tuple(ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size))
    keys = tuple(f"mb-{idx:04d}" for idx in range(len(slices)))
    return slices, keys


def partition_into_station_shards(
    candidates: Sequence[FeedCandidate],
) -> tuple[tuple[tuple[FeedCandidate, ...], ...], tuple[str, ...]]:
    buckets: dict[str, list[FeedCandidate]] = {}
    for item in sorted(candidates, key=canonical_candidate_key):
        shard_key = item.shard_id.strip() or item.station_code.strip()
        buckets.setdefault(shard_key, []).append(item)
    keys = tuple(sorted(buckets))
    return tuple(tuple(buckets[k]) for k in keys), keys


class DishCatalogService:
    """Ingests radio station candidate streams and produces clean canonical batch plans."""

    def __init__(self, strict_dedup: bool = True) -> None:
        self._strict_dedup = strict_dedup

    def prepare_batch(
        self,
        tasks: Sequence[ObservationTask],
        candidates: Sequence[FeedCandidate],
        batch_size: int = 8,
        mode: str = "micro_batch",
    ) -> BatchPartitionPlan:
        task_map = build_task_index(tasks)
        active_list, active_mask, dropped_ids = [], [], []
        seen_ids: set[tuple[str, str]] = set()
        masked_cnt = early_cnt = future_cnt = orphan_cnt = 0

        for item in candidates:
            if _is_inactive_slot(item):
                masked_cnt += 1
                active_mask.append(False)
                if item.candidate_id:
                    dropped_ids.append(item.candidate_id)
                continue
            task = task_map.get(item.task_id)
            if task is None:
                orphan_cnt += 1
            elif item.obs_mjd < task.window_start_mjd:
                early_cnt += 1
            elif item.obs_mjd > task.window_end_mjd:
                future_cnt += 1
            else:
                dedup_key = (item.task_id, item.candidate_id)
                if self._strict_dedup and dedup_key in seen_ids:
                    masked_cnt += 1
                else:
                    seen_ids.add(dedup_key)
                    active_mask.append(True)
                    active_list.append(item)
                    continue
            active_mask.append(False)
            dropped_ids.append(item.candidate_id)

        canonical = tuple(sorted(active_list, key=canonical_candidate_key))
        if mode == "single_record":
            slices, slice_keys = partition_into_microbatches(canonical, 1)
        elif mode == "full_batch":
            slices, slice_keys = partition_into_microbatches(canonical, max(1, len(canonical)))
        elif mode == "sharded_merge":
            slices, slice_keys = partition_into_station_shards(canonical)
        elif mode == "micro_batch":
            slices, slice_keys = partition_into_microbatches(canonical, batch_size)
        else:
            raise ValueError(f"unsupported partition mode: {mode}")

        audit = FeedSlotAudit(
            total_received=len(candidates), valid_count=len(canonical),
            masked_padding_count=masked_cnt, clipped_early_count=early_cnt,
            clipped_future_count=future_cnt, orphan_task_count=orphan_cnt,
            active_mask=tuple(active_mask), dropped_ids=tuple(dropped_ids),
        )
        return BatchPartitionPlan(mode, canonical, slices, slice_keys, audit)

    def build_padded_twin(self, candidates: Iterable[FeedCandidate], pad_slots: int = 3) -> tuple[FeedCandidate, ...]:
        base = list(candidates)
        if not base or pad_slots <= 0:
            return tuple(base)
        ref = base[0]
        for idx in range(pad_slots):
            base.append(
                FeedCandidate(
                    candidate_id=f"pad-slot-{idx:03d}", task_id=ref.task_id,
                    station_code=ref.station_code, horn_id="",
                    center_freq_ghz=None, bandwidth_ghz=None, xpol_db=None,
                    sys_temp_k=None, vswr=None, aperture_eff=None, gain_dbi=None,
                    pol_mode=ref.pol_mode, obs_mjd=ref.obs_mjd, weight=0.0,
                    is_padding=True, relevance_grade=0.0, shard_id=ref.shard_id,
                )
            )
        return tuple(base)
