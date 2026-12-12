"""Unit tests for array_ledger SQLite WAL persistence, idempotency, locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from feedhorn_pol_rnk.array_ledger import (
    ArrayLedgerService,
    LedgerConflictError,
    OptimisticLockError,
)
from feedhorn_pol_rnk.pol_ranker.contracts import DEFAULT_RANKER_WEIGHTS, RankerStateSnapshot


def _snap(rule_gen: str = "RG-2026-v1", bias: str = "0.0") -> RankerStateSnapshot:
    return RankerStateSnapshot(
        rule_generation=rule_gen,
        encoder_version="band-enc-2026.11",
        weights=DEFAULT_RANKER_WEIGHTS,
        bias=Decimal(bias),
        step_count=0,
        purge_count=0,
    )


class TestArrayLedger(unittest.TestCase):
    def test_wal_file_initialization_and_active_rule_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "ledger.sqlite3"
            ledger = ArrayLedgerService(db_file)
            try:
                rec = ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
                self.assertEqual(rec.rule_gen, "RG-2026-v1")
                self.assertEqual(rec.version_num, 1)
                self.assertTrue(rec.active)
                active = ledger.get_active_rule()
                self.assertIsNotNone(active)
                assert active is not None
                self.assertEqual(active.rule_gen, "RG-2026-v1")
            finally:
                ledger.close()

    def test_idempotent_commit_replays_without_double_increment(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            new_w = tuple(w + Decimal("0.01") for w in DEFAULT_RANKER_WEIGHTS)
            first = ledger.commit_batch_update(
                commit_key="ck-001",
                batch_id="batch-001",
                rule_gen="RG-2026-v1",
                expected_version=1,
                new_weights=new_w,
                new_bias=Decimal("0.02"),
                shard_ids=["subarray-01"],
                candidate_count=12,
            )
            replay = ledger.commit_batch_update(
                commit_key="ck-001",
                batch_id="batch-001",
                rule_gen="RG-2026-v1",
                expected_version=1,
                new_weights=new_w,
                new_bias=Decimal("0.02"),
                shard_ids=["subarray-01"],
                candidate_count=12,
            )
            self.assertFalse(first.idempotent_replay)
            self.assertTrue(replay.idempotent_replay)
            self.assertEqual(first.version_num, 2)
            self.assertEqual(replay.version_num, 2)
            self.assertEqual(first.checkpoint_id, replay.checkpoint_id)
        finally:
            ledger.close()

    def test_commit_key_with_conflicting_payload_raises_conflict_error(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            new_w = tuple(w + Decimal("0.01") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update(
                commit_key="ck-conflict",
                batch_id="batch-1",
                rule_gen="RG-2026-v1",
                expected_version=1,
                new_weights=new_w,
                new_bias=Decimal("0.01"),
                shard_ids=["subarray-01"],
                candidate_count=10,
            )
            with self.assertRaises(LedgerConflictError):
                ledger.commit_batch_update(
                    commit_key="ck-conflict",
                    batch_id="batch-1",
                    rule_gen="RG-2026-v1",
                    expected_version=1,
                    new_weights=new_w,
                    new_bias=Decimal("0.99"),
                    shard_ids=["subarray-01"],
                    candidate_count=10,
                )
        finally:
            ledger.close()

    def test_stale_expected_version_triggers_optimistic_lock_error(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            w_step1 = tuple(w + Decimal("0.01") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update(
                commit_key="ck-v2",
                batch_id="b-v2",
                rule_gen="RG-2026-v1",
                expected_version=1,
                new_weights=w_step1,
                new_bias=Decimal("0.01"),
                shard_ids=["subarray-01"],
                candidate_count=8,
            )
            with self.assertRaises(OptimisticLockError):
                ledger.commit_batch_update(
                    commit_key="ck-stale",
                    batch_id="b-stale",
                    rule_gen="RG-2026-v1",
                    expected_version=1,
                    new_weights=w_step1,
                    new_bias=Decimal("0.02"),
                    shard_ids=["subarray-02"],
                    candidate_count=8,
                )
        finally:
            ledger.close()

    def test_retract_faulty_shard_rolls_back_weights_to_prior_clean_checkpoint(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            w_clean = tuple(w + Decimal("0.02") for w in DEFAULT_RANKER_WEIGHTS)
            w_bad = tuple(w + Decimal("0.50") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update(
                commit_key="ck-clean",
                batch_id="b-clean",
                rule_gen="RG-2026-v1",
                expected_version=1,
                new_weights=w_clean,
                new_bias=Decimal("0.05"),
                shard_ids=["subarray-clean"],
                candidate_count=10,
            )
            ledger.commit_batch_update(
                commit_key="ck-bad",
                batch_id="b-bad",
                rule_gen="RG-2026-v1",
                expected_version=2,
                new_weights=w_bad,
                new_bias=Decimal("0.88"),
                shard_ids=["subarray-faulty"],
                candidate_count=6,
            )
            retract = ledger.retract_shard("subarray-faulty", reason="corrupt_calibration")
            self.assertEqual(retract.retracted_commits, ("ck-bad",))
            # The rollback is published under a fresh, strictly increasing version.
            self.assertEqual(retract.restored_version_num, 4)

            restored_rule = ledger.get_rule("RG-2026-v1")
            assert restored_rule is not None
            self.assertEqual(restored_rule.weights, w_clean)
            self.assertEqual(restored_rule.bias, Decimal("0.05"))
            self.assertEqual(restored_rule.version_num, 4)
        finally:
            ledger.close()

    def test_overview_and_checkpoint_history_reflect_commits_and_retractions(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            ledger.register_rule_generation(_snap("RG-2026-v2", bias="0.1"), activate=True)
            w2 = tuple(w + Decimal("0.03") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update(
                commit_key="ck-r2",
                batch_id="b-r2",
                rule_gen="RG-2026-v2",
                expected_version=1,
                new_weights=w2,
                new_bias=Decimal("0.12"),
                shard_ids=["subarray-03"],
                candidate_count=14,
            )
            ov = ledger.overview()
            self.assertEqual(ov.total_commits, 1)
            self.assertEqual(ov.active_commits, 1)
            self.assertEqual(ov.retracted_commits, 0)
            self.assertIsNotNone(ov.active_rule)
            assert ov.active_rule is not None
            self.assertEqual(ov.active_rule.rule_gen, "RG-2026-v2")
            self.assertEqual(len(ledger.list_checkpoints("RG-2026-v2")), 2)
        finally:
            ledger.close()


    def test_retraction_preserves_later_clean_commits_and_keeps_versions_monotonic(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            w_clean1 = tuple(w + Decimal("0.10") for w in DEFAULT_RANKER_WEIGHTS)
            w_bad = tuple(w + Decimal("0.60") for w in DEFAULT_RANKER_WEIGHTS)
            w_clean2 = tuple(w + Decimal("0.62") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update("ck-a", "b-a", "RG-2026-v1", 1, w_clean1, Decimal("0.10"), ["shard-clean-a"], 5)
            ledger.commit_batch_update("ck-bad", "b-bad", "RG-2026-v1", 2, w_bad, Decimal("0.60"), ["shard-bad"], 5)
            ledger.commit_batch_update("ck-b", "b-b", "RG-2026-v1", 3, w_clean2, Decimal("0.62"), ["shard-clean-b"], 5)

            before = ledger.get_rule("RG-2026-v1")
            assert before is not None
            high_water_before = before.version_num

            retract = ledger.retract_shard("shard-bad", reason="late_faulty")
            self.assertEqual(retract.retracted_commits, ("ck-bad",))

            restored = ledger.get_rule("RG-2026-v1")
            assert restored is not None
            # Surviving clean batch ck-b is preserved: its optimizer step
            # (w_clean2 - w_bad = +0.02) is replayed on top of the clean-a state.
            expected_w = tuple(w + Decimal("0.12") for w in DEFAULT_RANKER_WEIGHTS)
            self.assertEqual(restored.weights, expected_w)
            self.assertEqual(restored.bias, Decimal("0.12"))
            # ...and is distinguishable from the pre-damage state, so the later
            # clean batch's contribution was not wiped out.
            self.assertNotEqual(restored.weights, w_clean1)
            self.assertEqual(retract.restored_version_num, restored.version_num)

            # Future commits keep advancing from the new version without collision.
            nxt = ledger.commit_batch_update(
                "ck-c", "b-c", "RG-2026-v1", restored.version_num,
                tuple(w + Decimal("0.63") for w in DEFAULT_RANKER_WEIGHTS),
                Decimal("0.63"), ["shard-clean-c"], 5,
            )
            self.assertEqual(nxt.version_num, restored.version_num + 1)
        finally:
            ledger.close()

    def test_retracting_commit_then_retrying_same_key_does_not_succeed(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            w_bad = tuple(w + Decimal("0.60") for w in DEFAULT_RANKER_WEIGHTS)
            ledger.commit_batch_update("ck-bad", "b-bad", "RG-2026-v1", 1, w_bad, Decimal("0.60"), ["shard-bad"], 5)
            ledger.retract_shard("shard-bad")
            with self.assertRaises(LedgerConflictError):
                ledger.commit_batch_update(
                    "ck-bad", "b-bad", "RG-2026-v1", 2, w_bad, Decimal("0.60"), ["shard-bad"], 5,
                )
            self.assertEqual(ledger.get_rule("RG-2026-v1").version_num, 3)
        finally:
            ledger.close()

    def test_retraction_crosses_rule_generations_and_rebases_each(self) -> None:
        ledger = ArrayLedgerService(":memory:")
        try:
            ledger.register_rule_generation(_snap("RG-2026-v1"), activate=True)
            ledger.commit_batch_update(
                "old-bad", "b1", "RG-2026-v1", 1,
                tuple(w + Decimal("0.5") for w in DEFAULT_RANKER_WEIGHTS),
                Decimal("0.5"), ["shared-bad"], 5,
            )
            ledger.register_rule_generation(_snap("RG-2026-v2", bias="0.1"), activate=True)
            ledger.commit_batch_update(
                "new-bad", "b2", "RG-2026-v2", 1,
                tuple(w + Decimal("0.7") for w in DEFAULT_RANKER_WEIGHTS),
                Decimal("0.7"), ["shared-bad"], 5,
            )
            ledger.commit_batch_update(
                "new-clean", "b3", "RG-2026-v2", 2,
                tuple(w + Decimal("0.71") for w in DEFAULT_RANKER_WEIGHTS),
                Decimal("0.71"), ["clean"], 5,
            )

            retract = ledger.retract_shard("shared-bad")
            touched = {gen for gen, _, _ in retract.restored_generations}
            self.assertEqual(touched, {"RG-2026-v1", "RG-2026-v2"})

            old = ledger.get_rule("RG-2026-v1")
            new = ledger.get_rule("RG-2026-v2")
            assert old is not None and new is not None
            # Both generations rolled back; neither is skipped.
            self.assertEqual(old.weights, DEFAULT_RANKER_WEIGHTS)
            self.assertEqual(old.bias, Decimal("0"))
            # The active generation keeps its later clean commit.
            self.assertEqual(new.weights, tuple(w + Decimal("0.01") for w in DEFAULT_RANKER_WEIGHTS))
            self.assertEqual(new.bias, Decimal("0.11"))
        finally:
            ledger.close()


if __name__ == "__main__":
    unittest.main()
