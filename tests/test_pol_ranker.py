"""Unit tests for pol_ranker batch-invariant gradient accumulation and rule locking."""

from __future__ import annotations

import unittest
from decimal import Decimal

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector
from feedhorn_pol_rnk.pol_ranker import (
    PolRankerService,
    RankerConfig,
    RuleGenerationMismatchError,
    bounded_logistic_prob,
    clip_gradient_l2,
)


def _vec(
    cid: str,
    feats: tuple[float, ...],
    rel: float = 1.0,
    horn: str | None = None,
    enc_ver: str = "band-enc-2026.11",
    weight: float = 1.0,
) -> EncodedFeedVector:
    return EncodedFeedVector(
        candidate_id=cid,
        task_id="OBS-R-01",
        station_code="ANT-01",
        horn_id=horn or f"FH-{cid}",
        shard_id="subarray-01",
        band_code="X",
        is_mmwave_rare=False,
        encoder_version=enc_ver,
        raw_features=feats,
        scaled_features=feats,
        valid_mask=(True,) * len(feats),
        sentinel_hits=0,
        extreme_clamped_hits=0,
        base_weight=weight,
        relevance_grade=rel,
        sys_temp_k_raw=40.0,
        xpol_db_raw=32.0,
        vswr_raw=1.15,
    )


class TestPolRanker(unittest.TestCase):
    def test_single_micro_and_full_batch_steps_produce_identical_weights(self) -> None:
        vecs = [
            _vec("C-1", (0.8, 1.1, 0.6, 0.4, 0.5, 1.0), rel=1.0),
            _vec("C-2", (-0.6, -0.4, -0.2, -0.5, -0.3, 0.0), rel=0.0),
            _vec("C-3", (0.2, 0.7, 0.3, 0.1, 0.4, 0.5), rel=0.75),
            _vec("C-4", (-0.9, 0.1, -0.7, -0.2, 0.0, 0.0), rel=0.0),
            _vec("C-5", (1.2, 0.9, 0.8, 0.6, 0.9, 1.0), rel=1.0),
        ]
        cfg = RankerConfig(learning_rate=Decimal("0.2"), l2_reg=Decimal("0.02"), max_grad_norm=Decimal("5.0"))

        r_full = PolRankerService(config=cfg)
        r_full.accumulate_microbatch(vecs, shard_key="full")
        out_full = r_full.apply_accumulated_step()

        r_micro = PolRankerService(config=cfg)
        r_micro.accumulate_microbatch(vecs[:2], shard_key="mb-0")
        r_micro.accumulate_microbatch(vecs[2:4], shard_key="mb-1")
        r_micro.accumulate_microbatch(vecs[4:], shard_key="mb-2")
        out_micro = r_micro.apply_accumulated_step()

        r_single = PolRankerService(config=cfg)
        for idx, item in enumerate(vecs):
            r_single.accumulate_microbatch([item], shard_key=f"s-{idx}")
        out_single = r_single.apply_accumulated_step()

        self.assertEqual(out_full.weights_after, out_micro.weights_after)
        self.assertEqual(out_full.weights_after, out_single.weights_after)
        self.assertEqual(out_full.bias_after, out_micro.bias_after)
        self.assertEqual(out_full.bias_after, out_single.bias_after)

    def test_rule_generation_switch_purges_pending_accumulators(self) -> None:
        ranker = PolRankerService(rule_generation="RG-2026-v1")
        ranker.accumulate_microbatch([_vec("C-1", (0.5, 0.5, 0.5, 0.5, 0.5, 1.0))], shard_key="stale")
        self.assertEqual(ranker.pending_shard_count, 1)

        snap = ranker.switch_rule_generation("RG-2026-v2")
        self.assertEqual(snap.rule_generation, "RG-2026-v2")
        self.assertEqual(snap.purge_count, 1)
        self.assertEqual(ranker.pending_shard_count, 0)

        empty_receipt = ranker.apply_accumulated_step()
        self.assertEqual(empty_receipt.active_candidates, 0)

    def test_generation_and_encoder_mismatch_raises_error(self) -> None:
        ranker = PolRankerService(rule_generation="RG-2026-v1", encoder_version="band-enc-2026.11")
        with self.assertRaises(RuleGenerationMismatchError):
            ranker.accumulate_microbatch(
                [_vec("C-1", (0.1,) * 6)],
                expected_rule_generation="RG-2026-v9",
            )
        with self.assertRaises(RuleGenerationMismatchError):
            ranker.accumulate_microbatch([_vec("C-2", (0.1,) * 6, enc_ver="band-enc-old")])

    def test_gradient_clipping_caps_l2_norm(self) -> None:
        g_vec = [Decimal("3.0"), Decimal("4.0")]
        clipped_g, clipped_b, raw_norm, clip_norm, was_clipped = clip_gradient_l2(
            g_vec, Decimal("0.0"), max_norm=Decimal("2.5")
        )
        self.assertTrue(was_clipped)
        self.assertEqual(raw_norm, Decimal("5.0"))
        self.assertEqual(clip_norm, Decimal("2.5"))
        self.assertEqual(clipped_g[0], Decimal("1.5"))
        self.assertEqual(clipped_g[1], Decimal("2.0"))
        self.assertEqual(clipped_b, Decimal("0.0"))

    def test_bounded_logistic_prob_handles_extreme_logits_without_overflow(self) -> None:
        p_pos = bounded_logistic_prob(Decimal("1e9"))
        p_neg = bounded_logistic_prob(Decimal("-1e9"))
        self.assertGreater(p_pos, Decimal("0.999999"))
        self.assertLess(p_neg, Decimal("1e-12"))

    def test_score_and_rank_uses_deterministic_tie_breaking(self) -> None:
        ranker = PolRankerService()
        tied = [
            _vec("C-B", (0.5, 0.5, 0.5, 0.5, 0.5, 1.0), horn="FH-02"),
            _vec("C-A", (0.5, 0.5, 0.5, 0.5, 0.5, 1.0), horn="FH-01"),
            _vec("C-LOW", (-1.5, -1.5, -1.5, -1.5, -1.5, 0.0), horn="FH-00"),
        ]
        ranked = ranker.score_and_rank(tied)["OBS-R-01"]
        self.assertEqual([r.horn_id for r in ranked], ["FH-01", "FH-02", "FH-00"])
        self.assertEqual([r.rank_position for r in ranked], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
