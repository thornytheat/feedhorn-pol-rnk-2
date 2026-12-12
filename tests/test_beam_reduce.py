"""Unit tests for beam_reduce high-precision shifted moments and shard merge invariance."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector
from feedhorn_pol_rnk.beam_reduce import (
    BeamReduceService,
    GradientShardAccumulator,
    merge_gradient_shards,
    merge_shard_summaries,
    reduce_scalar_series,
)


def _encoded_vec(
    cid: str,
    features: tuple[float, ...],
    shard: str = "subarray-01",
    weight: float = 1.0,
) -> EncodedFeedVector:
    return EncodedFeedVector(
        candidate_id=cid,
        task_id="OBS-001",
        station_code="ANT-01",
        horn_id=f"FH-{cid}",
        shard_id=shard,
        band_code="C",
        is_mmwave_rare=False,
        encoder_version="band-enc-2026.11",
        raw_features=features,
        scaled_features=features,
        valid_mask=(True,) * len(features),
        sentinel_hits=0,
        extreme_clamped_hits=0,
        base_weight=weight,
        relevance_grade=1.0,
        sys_temp_k_raw=36.0,
        xpol_db_raw=31.0,
        vswr_raw=1.2,
    )


class TestBeamReduce(unittest.TestCase):
    def test_large_offset_1e9_plus_delta_resists_cancellation(self) -> None:
        base = Decimal("1000000000")
        deltas = [Decimal("1"), Decimal("2"), Decimal("3"), Decimal("4")]
        series = [base + d for d in deltas]
        mean, var = reduce_scalar_series(series)
        self.assertEqual(mean, base + Decimal("2.5"))
        self.assertEqual(var, Decimal("1.25"))

    def test_single_micro_full_shuffled_and_sharded_reductions_match_exactly(self) -> None:
        svc = BeamReduceService()
        base = 1_000_000_000.0
        vecs = [
            _encoded_vec(f"C-{i:02d}", (base + i * 0.25, -0.5 + i * 0.1, 2.0 + (i % 3) * 0.3), shard=f"s-{i % 3}")
            for i in range(1, 13)
        ]

        res_full = svc.finalize_moments([svc.summarize_shard(vecs, shard_key="full")])
        res_single = svc.finalize_moments([svc.summarize_shard([v], shard_key=v.candidate_id) for v in vecs])
        micro_slices = [vecs[i : i + 3] for i in range(0, len(vecs), 3)]
        res_micro = svc.finalize_moments(
            [svc.summarize_shard(chunk, shard_key=f"mb-{idx}") for idx, chunk in enumerate(micro_slices)]
        )

        shuffled = list(vecs)
        random.Random(42).shuffle(shuffled)
        res_shuf = svc.finalize_moments([svc.summarize_shard(shuffled, shard_key="shuf")])

        by_shard: dict[str, list[EncodedFeedVector]] = {}
        for v in shuffled:
            by_shard.setdefault(v.shard_id, []).append(v)
        res_sharded = svc.finalize_moments(
            [svc.summarize_shard(items, shard_key=sk) for sk, items in by_shard.items()]
        )

        for other in (res_single, res_micro, res_shuf, res_sharded):
            self.assertEqual(res_full.canonical_digest, other.canonical_digest)
            self.assertEqual(res_full.means, other.means)
            self.assertEqual(res_full.variances, other.variances)

    def test_zero_weight_entries_are_excluded_from_moments(self) -> None:
        svc = BeamReduceService()
        v1 = _encoded_vec("C-1", (1.0, 2.0), weight=1.0)
        v2 = _encoded_vec("C-2", (3.0, 4.0), weight=1.0)
        v_pad = _encoded_vec("C-ZERO", (99999.0, -99999.0), weight=0.0)
        clean = svc.finalize_moments([svc.summarize_shard([v1, v2], shard_key="clean")])
        with_zero = svc.finalize_moments([svc.summarize_shard([v1, v2, v_pad], shard_key="pad")])
        self.assertEqual(clean.means, with_zero.means)
        self.assertEqual(clean.variances, with_zero.variances)
        self.assertEqual(with_zero.active_count, 2)

    def test_merge_shard_summaries_is_associative_and_commutative(self) -> None:
        svc = BeamReduceService()
        s1 = svc.summarize_shard([_encoded_vec("C-1", (10.0, 1.0))], shard_key="s1")
        s2 = svc.summarize_shard([_encoded_vec("C-2", (20.0, 4.0))], shard_key="s2")
        s3 = svc.summarize_shard([_encoded_vec("C-3", (30.0, 9.0))], shard_key="s3")

        left_tree = svc.finalize_moments([merge_shard_summaries([s1, s2]), s3])
        right_tree = svc.finalize_moments([s1, merge_shard_summaries([s3, s2])])
        self.assertEqual(left_tree.means, right_tree.means)
        self.assertEqual(left_tree.variances, right_tree.variances)
        self.assertEqual(left_tree.canonical_digest, right_tree.canonical_digest)

    def test_merge_gradient_shards_is_order_independent(self) -> None:
        g1 = GradientShardAccumulator(
            shard_key="s-a",
            active_count=2,
            weight_sum=Decimal("2.0"),
            grad_vector=(Decimal("0.1"), Decimal("-0.2")),
            bias_grad=Decimal("0.05"),
            weighted_loss=Decimal("0.8"),
        )
        g2 = GradientShardAccumulator(
            shard_key="s-b",
            active_count=3,
            weight_sum=Decimal("1.5"),
            grad_vector=(Decimal("0.3"), Decimal("0.4")),
            bias_grad=Decimal("-0.02"),
            weighted_loss=Decimal("0.6"),
        )
        m1 = merge_gradient_shards([g1, g2], feature_dim=2)
        m2 = merge_gradient_shards([g2, g1], feature_dim=2)
        self.assertEqual(m1.grad_vector, m2.grad_vector)
        self.assertEqual(m1.bias_grad, m2.bias_grad)
        self.assertEqual(m1.weight_sum, Decimal("3.5"))

    def test_empty_shard_reduction_returns_zero_moments(self) -> None:
        svc = BeamReduceService()
        empty = svc.summarize_shard([], shard_key="empty")
        res = svc.finalize_moments([empty])
        self.assertEqual(res.active_count, 0)
        self.assertEqual(res.weight_sum, Decimal(0))
        self.assertEqual(res.means_as_float(), ())


if __name__ == "__main__":
    unittest.main()
