"""Unit tests for rfi_quarantine burst isolation, physical bounds, and mmWave protection."""

from __future__ import annotations

import unittest

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector
from feedhorn_pol_rnk.rfi_quarantine import (
    RfiQuarantineService,
    compute_robust_mad_scale,
    load_quarantine_policy,
)


def _vec(
    cid: str,
    band: str = "C",
    tsys: float | None = 36.0,
    xpol: float | None = 30.0,
    vswr: float | None = 1.2,
    shard: str = "subarray-01",
    is_rare: bool = False,
    weight: float = 1.0,
) -> EncodedFeedVector:
    return EncodedFeedVector(
        candidate_id=cid,
        task_id="OBS-Q-01",
        station_code="ANT-01",
        horn_id=f"FH-{cid}",
        shard_id=shard,
        band_code=band,
        is_mmwave_rare=is_rare,
        encoder_version="band-enc-2026.11",
        raw_features=(0.0,) * 6,
        scaled_features=(0.0,) * 6,
        valid_mask=(True,) * 6,
        sentinel_hits=0,
        extreme_clamped_hits=0,
        base_weight=weight,
        relevance_grade=1.0,
        sys_temp_k_raw=tsys,
        xpol_db_raw=xpol,
        vswr_raw=vswr,
    )


class TestRfiQuarantine(unittest.TestCase):
    def test_load_policy_reads_physical_bounds_config(self) -> None:
        pol = load_quarantine_policy()
        self.assertGreater(pol.quarantine_sys_temp_k, pol.max_sys_temp_k_mmwave)
        self.assertIn("W", pol.rare_mmwave_bands)
        self.assertIn("Q", pol.rare_mmwave_bands)

    def test_hard_rfi_burst_and_vswr_fault_are_quarantined(self) -> None:
        svc = RfiQuarantineService()
        vecs = [
            _vec("C-OK-1", tsys=35.0, xpol=31.0, vswr=1.15, shard="subarray-01"),
            _vec("C-OK-2", tsys=38.0, xpol=30.0, vswr=1.22, shard="subarray-01"),
            _vec("C-BURST", tsys=5200.0, xpol=28.0, vswr=1.25, shard="subarray-02"),
            _vec("C-VSWR", tsys=40.0, xpol=29.0, vswr=8.5, shard="subarray-03"),
            _vec("C-XPOL", tsys=40.0, xpol=3.5, vswr=1.2, shard="subarray-04"),
        ]
        report = svc.evaluate_batch(vecs)
        self.assertEqual(report.effective_weight_for("C-BURST"), 0.0)
        self.assertEqual(report.effective_weight_for("C-VSWR"), 0.0)
        self.assertEqual(report.effective_weight_for("C-XPOL"), 0.0)
        self.assertEqual(report.effective_weight_for("C-OK-1"), 1.0)
        self.assertEqual(report.quarantined_count, 3)

    def test_corrupted_station_shard_isolates_sibling_candidates(self) -> None:
        svc = RfiQuarantineService()
        vecs = [
            _vec("C-GOOD-1", shard="subarray-clean", tsys=34.0),
            _vec("C-GOOD-2", shard="subarray-clean", tsys=36.0),
            _vec("C-BAD-1", shard="subarray-bad", tsys=4800.0),
            _vec("C-BAD-2", shard="subarray-bad", vswr=9.0),
            _vec("C-BAD-SIBLING", shard="subarray-bad", tsys=35.0),
        ]
        report = svc.evaluate_batch(vecs)
        bad_summary = next(s for s in report.shard_summaries if s.shard_id == "subarray-bad")
        self.assertTrue(bad_summary.shard_quarantined)
        self.assertEqual(report.effective_weight_for("C-BAD-SIBLING"), 0.0)
        self.assertEqual(report.effective_weight_for("C-GOOD-1"), 1.0)

    def test_rare_mmwave_high_tsys_task_is_preserved_not_pruned(self) -> None:
        svc = RfiQuarantineService()
        vecs = [
            _vec("C-STD-1", band="L", tsys=28.0),
            _vec("C-STD-2", band="L", tsys=30.0),
            _vec("C-STD-3", band="L", tsys=29.0),
            _vec("C-STD-4", band="L", tsys=31.0),
            _vec("C-W-RARE", band="W", tsys=560.0, xpol=22.0, vswr=1.5, is_rare=True, shard="subarray-mmw"),
        ]
        report = svc.evaluate_batch(vecs)
        dec = next(d for d in report.decisions if d.candidate_id == "C-W-RARE")
        self.assertEqual(dec.status, "RARE_PRESERVED")
        self.assertGreaterEqual(dec.effective_weight, svc.policy.rare_mmwave_min_weight)
        self.assertEqual(report.rare_preserved_count, 1)

    def test_moderate_non_rare_elevation_is_downweighted_not_dropped(self) -> None:
        svc = RfiQuarantineService()
        vecs = [
            _vec("C-NORM-1", band="X", tsys=42.0),
            _vec("C-NORM-2", band="X", tsys=44.0),
            _vec("C-WARN", band="X", tsys=520.0, xpol=29.0, vswr=1.3),
        ]
        report = svc.evaluate_batch(vecs)
        dec = next(d for d in report.decisions if d.candidate_id == "C-WARN")
        self.assertEqual(dec.status, "DOWNWEIGHTED")
        self.assertAlmostEqual(dec.effective_weight, svc.policy.downweight_factor)

    def test_robust_mad_scale_resists_single_extreme_spike(self) -> None:
        med, scale = compute_robust_mad_scale([30.0, 31.0, 29.0, 30.5, 31.5, 90000.0])
        self.assertAlmostEqual(med, 30.75, places=2)
        self.assertLess(scale, 5.0)


if __name__ == "__main__":
    unittest.main()
