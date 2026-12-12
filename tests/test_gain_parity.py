"""Unit tests for gain_parity five-state equivalence, ranking metrics, and benchmarks."""

from __future__ import annotations

import unittest
from decimal import Decimal

from feedhorn_pol_rnk.dish_catalog import DishCatalogService
from feedhorn_pol_rnk.gain_parity import (
    GainParityService,
    compute_kendall_concordance,
    compute_ndcg_at_k,
    generate_synthetic_array_workload,
)
from feedhorn_pol_rnk.pol_ranker.contracts import RankedFeedCandidate


def _ranked_item(cid: str, rank: int, score: str) -> RankedFeedCandidate:
    return RankedFeedCandidate(
        task_id="OBS-0000",
        rank_position=rank,
        candidate_id=cid,
        station_code="ANT-01",
        horn_id=f"FH-{cid}",
        shard_id="subarray-01",
        score=Decimal(score),
        match_prob=Decimal(score),
        effective_weight=1.0,
        rule_generation="RG-2026-v1",
    )


class TestGainParity(unittest.TestCase):
    def test_five_state_parity_is_exact_across_all_topologies(self) -> None:
        tasks, candidates = generate_synthetic_array_workload(candidate_count=36, seed=1417)
        svc = GainParityService()
        report = svc.verify_five_state_parity(tasks=tasks, candidates=candidates, micro_batch_size=4)
        self.assertTrue(report.all_modes_equivalent)
        self.assertEqual(len(report.modes_checked), 5)
        self.assertEqual(report.max_weight_diff, Decimal(0))
        self.assertEqual(report.max_bias_diff, Decimal(0))
        self.assertEqual(report.max_score_diff, Decimal(0))
        self.assertTrue(report.moment_digests_identical)
        self.assertTrue(report.order_identical)

    def test_five_state_parity_remains_exact_with_injected_padding_slots(self) -> None:
        tasks, candidates = generate_synthetic_array_workload(candidate_count=24, seed=77)
        padded = DishCatalogService().build_padded_twin(candidates, pad_slots=6)
        svc = GainParityService()
        clean_rep = svc.verify_five_state_parity(tasks=tasks, candidates=candidates, micro_batch_size=3)
        pad_rep = svc.verify_five_state_parity(tasks=tasks, candidates=padded, micro_batch_size=3)
        self.assertTrue(clean_rep.all_modes_equivalent)
        self.assertTrue(pad_rep.all_modes_equivalent)
        self.assertEqual(clean_rep.digests[0].weights_after, pad_rep.digests[0].weights_after)
        self.assertEqual(clean_rep.digests[0].moment_digest, pad_rep.digests[0].moment_digest)

    def test_ndcg_at_k_distinguishes_ideal_and_inverted_rankings(self) -> None:
        rel = {"C-1": 1.0, "C-2": 0.5, "C-3": 0.0}
        ideal = compute_ndcg_at_k(["C-1", "C-2", "C-3"], rel, k=3)
        inverted = compute_ndcg_at_k(["C-3", "C-2", "C-1"], rel, k=3)
        self.assertAlmostEqual(ideal, 1.0, places=6)
        self.assertLess(inverted, ideal)

    def test_kendall_concordance_handles_identical_and_reversed_orders(self) -> None:
        self.assertAlmostEqual(compute_kendall_concordance(["A", "B", "C", "D"], ["A", "B", "C", "D"]), 1.0)
        self.assertAlmostEqual(compute_kendall_concordance(["A", "B", "C", "D"], ["D", "C", "B", "A"]), -1.0)

    def test_reconcile_rankings_reports_residuals_and_mismatches(self) -> None:
        svc = GainParityService()
        base = {"OBS-0000": (_ranked_item("C-1", 1, "0.85"), _ranked_item("C-2", 2, "0.60"))}
        same = {"OBS-0000": (_ranked_item("C-1", 1, "0.85"), _ranked_item("C-2", 2, "0.60"))}
        flipped = {"OBS-0000": (_ranked_item("C-2", 1, "0.70"), _ranked_item("C-1", 2, "0.65"))}
        rel = {"C-1": 1.0, "C-2": 0.2}

        ok_rep = svc.reconcile_rankings(base, same, rel)
        self.assertTrue(ok_rep.order_exact_match)
        self.assertEqual(ok_rep.max_score_residual, Decimal("0.00"))
        self.assertAlmostEqual(ok_rep.kendall_tau, 1.0)

        diff_rep = svc.reconcile_rankings(base, flipped, rel)
        self.assertFalse(diff_rep.order_exact_match)
        self.assertEqual(diff_rep.mismatched_tasks, ("OBS-0000",))
        self.assertEqual(diff_rep.max_score_residual, Decimal("0.20"))

    def test_benchmark_reports_positive_throughput_p95_and_tracemalloc_memory(self) -> None:
        svc = GainParityService()
        metrics = svc.run_benchmark(candidate_count=120, batch_size=24)
        self.assertEqual(metrics.candidate_count, 120)
        self.assertGreater(metrics.throughput_candidates_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_ms, metrics.p50_ms)
        self.assertGreater(metrics.peak_kb, 0.0)
        self.assertLess(metrics.linear_scale_ratio, 8.0)


if __name__ == "__main__":
    unittest.main()
