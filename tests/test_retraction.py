"""Integration tests for shard retraction: clean-run parity, monotonic versions, and replay safety."""

from __future__ import annotations

import unittest
from decimal import Decimal

from feedhorn_pol_rnk.array_ledger import ArrayLedgerService, LedgerConflictError
from feedhorn_pol_rnk.dish_catalog.contracts import FeedCandidate
from feedhorn_pol_rnk.gain_parity.service import generate_synthetic_array_workload
from feedhorn_pol_rnk.pipeline import ArrayRankingPipeline


def _retag(candidates, shard_id: str):
    return [FeedCandidate(**{**c.__dict__, "shard_id": shard_id}) for c in candidates]


class TestRetractionPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks, base = generate_synthetic_array_workload(candidate_count=36, seed=99)
        self.clean_a = _retag(base[:4], "shard-a")
        self.faulty = _retag(base[4:8], "shard-faulty")
        self.clean_b = _retag(base[8:12], "shard-b")

    def _pipeline_with_all_batches(self) -> ArrayRankingPipeline:
        pipe = ArrayRankingPipeline(db_path=":memory:")
        pipe.align_and_commit(self.tasks, self.clean_a, "batch-a", "commit-a", batch_size=3)
        pipe.align_and_commit(self.tasks, self.faulty, "batch-faulty", "commit-faulty", batch_size=3)
        pipe.align_and_commit(self.tasks, self.clean_b, "batch-b", "commit-b", batch_size=3)
        return pipe

    def test_retraction_matches_clean_run_and_keeps_later_batch(self) -> None:
        dirty = self._pipeline_with_all_batches()
        clean = ArrayRankingPipeline(db_path=":memory:")
        try:
            clean.align_and_commit(self.tasks, self.clean_a, "batch-a", "commit-a", batch_size=3)
            clean.align_and_commit(self.tasks, self.clean_b, "batch-b", "commit-b", batch_size=3)

            dirty.retract_shard("shard-faulty", reason="late_faulty_shard")

            # In-memory ranker and on-disk ledger both converge on the clean run.
            clean_w = clean.ranker.snapshot().weights
            self.assertEqual(dirty.ranker.snapshot().weights, clean_w)
            self.assertEqual(dirty.ranker.snapshot().bias, clean.ranker.snapshot().bias)
            active = dirty.ledger.get_active_rule()
            assert active is not None
            self.assertEqual(active.weights, clean_w)

            # Later clean batch survives; retracted batch is not counted active.
            overview = dirty.ledger.overview()
            self.assertEqual(overview.total_commits, 3)
            self.assertEqual(overview.active_commits, 2)
            self.assertEqual(overview.retracted_commits, 1)
        finally:
            dirty.close()
            clean.close()

    def test_version_monotonic_and_next_commit_succeeds_after_retraction(self) -> None:
        pipe = self._pipeline_with_all_batches()
        try:
            before = pipe.ledger.get_active_rule()
            assert before is not None
            receipt = pipe.retract_shard("shard-faulty")
            restored = pipe.ledger.get_active_rule()
            assert restored is not None
            self.assertGreater(restored.version_num, before.version_num)
            self.assertEqual(receipt.restored_version_num, restored.version_num)

            result = pipe.align_and_commit(self.tasks, self.clean_b[:2], "batch-c", "commit-c", batch_size=3)
            self.assertEqual(result.ledger_version, restored.version_num + 1)
            self.assertFalse(result.idempotent_replay)
        finally:
            pipe.close()

    def test_retrying_a_retracted_commit_key_is_rejected(self) -> None:
        pipe = self._pipeline_with_all_batches()
        try:
            pipe.retract_shard("shard-faulty")
            with self.assertRaises(LedgerConflictError):
                pipe.align_and_commit(self.tasks, self.faulty, "batch-faulty", "commit-faulty", batch_size=3)
        finally:
            pipe.close()

    def test_retraction_rebases_every_touched_generation(self) -> None:
        pipe = ArrayRankingPipeline(db_path=":memory:")
        try:
            pipe.align_and_commit(self.tasks, self.clean_a, "g1-a", "g1-a", batch_size=3)
            pipe.align_and_commit(self.tasks, self.faulty, "g1-faulty", "g1-faulty", batch_size=3)
            bad_commit_gen = pipe.ledger.get_active_rule().rule_gen
            pipe.switch_rule_generation("RG-2026-v2")
            pipe.align_and_commit(self.tasks, self.clean_b, "g2-b", "g2-b", batch_size=3)
            gen2_before = pipe.ledger.get_rule("RG-2026-v2")
            assert gen2_before is not None

            receipt = pipe.retract_shard("shard-faulty")
            touched = {gen for gen, _, _ in receipt.restored_generations}
            self.assertIn(bad_commit_gen, touched)
            # The untouched active generation is not rolled back.
            gen2_after = pipe.ledger.get_rule("RG-2026-v2")
            assert gen2_after is not None
            self.assertEqual(gen2_after.weights, gen2_before.weights)
            self.assertEqual(
                pipe.ranker.snapshot().weights, gen2_after.weights,
                "in-memory ranker must follow the active ledger generation",
            )
        finally:
            pipe.close()

    def test_repeated_retraction_is_idempotent(self) -> None:
        pipe = self._pipeline_with_all_batches()
        try:
            first = pipe.retract_shard("shard-faulty")
            weights_after_first = pipe.ranker.snapshot().weights
            second = pipe.retract_shard("shard-faulty")
            self.assertEqual(second.retracted_commits, ())
            self.assertEqual(second.restored_generations, ())
            self.assertEqual(pipe.ranker.snapshot().weights, weights_after_first)
            self.assertEqual(first.restored_rule_gen, second.restored_rule_gen or first.restored_rule_gen)
        finally:
            pipe.close()


class TestRetractionLedgerOnly(unittest.TestCase):
    """Ledger-level guarantees that must hold without any pipeline replay support."""

    def test_retraction_without_payloads_keeps_later_deltas(self) -> None:
        from feedhorn_pol_rnk.pol_ranker.contracts import DEFAULT_RANKER_WEIGHTS, RankerStateSnapshot

        w = DEFAULT_RANKER_WEIGHTS
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(
                RankerStateSnapshot("RG-2026-v1", "band-enc-2026.11", w, Decimal("0"), 0, 0)
            )
            step = lambda d: tuple(x + Decimal(d) for x in w)  # noqa: E731
            ledger.commit_batch_update("ck-a", "b-a", "RG-2026-v1", 1, step("0.10"), Decimal("0.10"), ["shard-a"], 5)
            ledger.commit_batch_update("ck-f", "b-f", "RG-2026-v1", 2, step("0.60"), Decimal("0.60"), ["shard-f"], 5)
            ledger.commit_batch_update("ck-b", "b-b", "RG-2026-v1", 3, step("0.62"), Decimal("0.62"), ["shard-b"], 5)

            ledger.retract_shard("shard-f")
            restored = ledger.get_rule("RG-2026-v1")
            assert restored is not None
            # The damage is removed without discarding the later clean step.
            self.assertEqual(restored.weights, step("0.12"))
            self.assertEqual(restored.bias, Decimal("0.12"))
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
