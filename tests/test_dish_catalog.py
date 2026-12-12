"""Unit tests for dish_catalog ingestion, window clipping, masking, and sharding."""

from __future__ import annotations

import unittest

from feedhorn_pol_rnk.dish_catalog import (
    DishCatalogService,
    FeedCandidate,
    ObservationTask,
    canonical_candidate_key,
    clip_candidates_to_window,
    mask_empty_and_padding_slots,
    partition_into_microbatches,
    partition_into_station_shards,
)


def _sample_task(task_id: str = "OBS-L-01") -> ObservationTask:
    return ObservationTask(
        task_id=task_id,
        band_code="L",
        target_freq_ghz=1.42,
        pol_mode="LP_HV",
        window_start_mjd=60600.0,
        window_end_mjd=60601.0,
    )


def _sample_cand(
    cid: str,
    task_id: str = "OBS-L-01",
    station: str = "ANT-01",
    horn: str = "FH-L-01",
    obs_mjd: float = 60600.5,
    weight: float = 1.0,
    is_padding: bool = False,
    shard_id: str = "subarray-01",
) -> FeedCandidate:
    return FeedCandidate(
        candidate_id=cid,
        task_id=task_id,
        station_code=station,
        horn_id=horn,
        center_freq_ghz=1.42,
        bandwidth_ghz=0.35,
        xpol_db=30.0,
        sys_temp_k=28.0,
        vswr=1.18,
        aperture_eff=0.72,
        gain_dbi=44.5,
        pol_mode="LP_HV",
        obs_mjd=obs_mjd,
        weight=weight,
        is_padding=is_padding,
        shard_id=shard_id,
    )


class TestDishCatalog(unittest.TestCase):
    def test_observation_window_clips_future_and_early_candidates(self) -> None:
        task = _sample_task()
        cands = [
            _sample_cand("C-EARLY", obs_mjd=60599.99),
            _sample_cand("C-START", obs_mjd=60600.0),
            _sample_cand("C-END", obs_mjd=60601.0),
            _sample_cand("C-FUTURE", obs_mjd=60601.01),
            _sample_cand("C-ORPHAN", task_id="OBS-UNKNOWN", obs_mjd=60600.5),
        ]
        kept, early, future, orphan, dropped = clip_candidates_to_window(cands, {task.task_id: task})
        self.assertEqual([c.candidate_id for c in kept], ["C-START", "C-END"])
        self.assertEqual(early, 1)
        self.assertEqual(future, 1)
        self.assertEqual(orphan, 1)
        self.assertEqual(set(dropped), {"C-EARLY", "C-FUTURE", "C-ORPHAN"})

    def test_padding_and_empty_slots_are_masked_out(self) -> None:
        cands = [
            _sample_cand("C-VALID-1"),
            _sample_cand("C-PAD", is_padding=True),
            _sample_cand("C-NOHORN", horn=""),
            _sample_cand("C-ZERO-W", weight=0.0),
            _sample_cand("C-NEG-W", weight=-0.5),
            _sample_cand("C-VALID-2", horn="FH-L-02"),
        ]
        kept, mask, masked_count = mask_empty_and_padding_slots(cands)
        self.assertEqual([c.candidate_id for c in kept], ["C-VALID-1", "C-VALID-2"])
        self.assertEqual(mask, (True, False, False, False, False, True))
        self.assertEqual(masked_count, 4)

    def test_canonical_order_independent_of_arrival_permutation(self) -> None:
        svc = DishCatalogService()
        task = _sample_task()
        items = [
            _sample_cand("C-3", station="ANT-02", horn="FH-L-03"),
            _sample_cand("C-1", station="ANT-01", horn="FH-L-01"),
            _sample_cand("C-2", station="ANT-01", horn="FH-L-02"),
        ]
        plan_a = svc.prepare_batch([task], items, batch_size=2, mode="micro_batch")
        plan_b = svc.prepare_batch([task], list(reversed(items)), batch_size=2, mode="micro_batch")
        self.assertEqual(
            [canonical_candidate_key(c) for c in plan_a.canonical_order],
            [canonical_candidate_key(c) for c in plan_b.canonical_order],
        )
        self.assertEqual(plan_a.slice_sizes(), (2, 1))

    def test_padded_twin_yields_identical_active_order(self) -> None:
        svc = DishCatalogService()
        task = _sample_task()
        base = [_sample_cand("C-1"), _sample_cand("C-2", horn="FH-L-02")]
        padded = svc.build_padded_twin(base, pad_slots=5)
        plan_clean = svc.prepare_batch([task], base, batch_size=2)
        plan_pad = svc.prepare_batch([task], padded, batch_size=2)
        self.assertEqual(plan_clean.canonical_order, plan_pad.canonical_order)
        self.assertEqual(plan_pad.audit.masked_padding_count, 5)
        self.assertEqual(plan_pad.audit.valid_count, 2)

    def test_station_shard_partitioning_groups_deterministically(self) -> None:
        items = [
            _sample_cand("C-1", shard_id="subarray-02"),
            _sample_cand("C-2", shard_id="subarray-01"),
            _sample_cand("C-3", shard_id="subarray-02", horn="FH-L-02"),
        ]
        slices, keys = partition_into_station_shards(items)
        self.assertEqual(keys, ("subarray-01", "subarray-02"))
        self.assertEqual(len(slices[0]), 1)
        self.assertEqual(len(slices[1]), 2)

    def test_duplicate_candidate_dedup_and_invalid_batch_size(self) -> None:
        svc = DishCatalogService(strict_dedup=True)
        task = _sample_task()
        dup_items = [_sample_cand("C-DUP"), _sample_cand("C-DUP")]
        plan = svc.prepare_batch([task], dup_items, batch_size=2)
        self.assertEqual(plan.audit.valid_count, 1)
        self.assertEqual(plan.audit.masked_padding_count, 1)
        with self.assertRaises(ValueError):
            partition_into_microbatches(dup_items, batch_size=0)


if __name__ == "__main__":
    unittest.main()
