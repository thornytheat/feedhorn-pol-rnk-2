"""Order-invariant subarray reduction using canonical sorting and Decimal(prec=50)."""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from typing import Mapping, Sequence

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector
from feedhorn_pol_rnk.rfi_quarantine.contracts import QuarantineReport

from .contracts import DECIMAL_PRECISION, GradientShardAccumulator, MomentReductionResult, ShardMomentSummary


def _to_dec(value: float | int | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _canonical_vec_key(vec: EncodedFeedVector) -> tuple[str, str, str, str]:
    return (vec.task_id, vec.station_code, vec.horn_id, vec.candidate_id)


def _shift_summary_to_anchor(
    summary: ShardMomentSummary,
    target_anchors: tuple[Decimal, ...],
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]]:
    if summary.is_empty():
        zeros = tuple(Decimal(0) for _ in target_anchors)
        return zeros, zeros
    w_sum = summary.weight_sum
    new_s1, new_s2 = [], []
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for i in range(summary.feature_dim):
            delta = summary.anchors[i] - target_anchors[i]
            s1, s2 = summary.shifted_sum[i], summary.shifted_sq_sum[i]
            new_s1.append(s1 + w_sum * delta)
            new_s2.append(s2 + (Decimal(2) * delta * s1) + (w_sum * delta * delta))
    return tuple(new_s1), tuple(new_s2)


def merge_shard_summaries(summaries: Sequence[ShardMomentSummary]) -> ShardMomentSummary:
    non_empty = sorted((s for s in summaries if not s.is_empty()), key=lambda s: s.shard_key)
    if not non_empty:
        dim = summaries[0].feature_dim if summaries else 0
        zeros = tuple(Decimal(0) for _ in range(dim))
        return ShardMomentSummary("merged-empty", dim, 0, Decimal(0), zeros, zeros, zeros)

    dim = non_empty[0].feature_dim
    anchors = tuple(min(s.anchors[i] for s in non_empty) for i in range(dim))
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        tot_cnt, tot_w = 0, Decimal(0)
        acc_s1, acc_s2 = [Decimal(0)] * dim, [Decimal(0)] * dim
        for shard in non_empty:
            if shard.feature_dim != dim:
                raise ValueError(f"feature_dim mismatch: {shard.feature_dim} != {dim}")
            s1_re, s2_re = _shift_summary_to_anchor(shard, anchors)
            tot_cnt += shard.active_count
            tot_w += shard.weight_sum
            for i in range(dim):
                acc_s1[i] += s1_re[i]
                acc_s2[i] += s2_re[i]
    return ShardMomentSummary(
        "merged:" + ",".join(s.shard_key for s in non_empty),
        dim, tot_cnt, tot_w, anchors, tuple(acc_s1), tuple(acc_s2),
    )


def merge_gradient_shards(shards: Sequence[GradientShardAccumulator], feature_dim: int) -> GradientShardAccumulator:
    non_empty = sorted((s for s in shards if not s.is_empty()), key=lambda s: s.shard_key)
    zeros = tuple(Decimal(0) for _ in range(feature_dim))
    if not non_empty:
        return GradientShardAccumulator("grad-empty", 0, Decimal(0), zeros, Decimal(0), Decimal(0))
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        tot_cnt, tot_w, tot_bias, tot_loss = 0, Decimal(0), Decimal(0), Decimal(0)
        tot_grad = [Decimal(0)] * feature_dim
        for shard in non_empty:
            if len(shard.grad_vector) != feature_dim:
                raise ValueError("gradient dimension mismatch during shard merge")
            tot_cnt += shard.active_count
            tot_w += shard.weight_sum
            tot_bias += shard.bias_grad
            tot_loss += shard.weighted_loss
            for i in range(feature_dim):
                tot_grad[i] += shard.grad_vector[i]
    return GradientShardAccumulator(
        "grad-merged:" + ",".join(s.shard_key for s in non_empty),
        tot_cnt, tot_w, tuple(tot_grad), tot_bias, tot_loss,
    )


def reduce_scalar_series(
    values: Sequence[float | Decimal],
    weights: Sequence[float | Decimal] | None = None,
) -> tuple[Decimal, Decimal]:
    if not values:
        return Decimal(0), Decimal(0)
    dec_vals = [_to_dec(v) for v in values]
    dec_w = [_to_dec(w) for w in weights] if weights is not None else [Decimal(1)] * len(dec_vals)
    if len(dec_w) != len(dec_vals):
        raise ValueError("weights length must match values length")
    pairs = sorted(((v, w) for v, w in zip(dec_vals, dec_w) if w > Decimal(0)), key=lambda p: (p[0], p[1]))
    if not pairs:
        return Decimal(0), Decimal(0)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        anchor = pairs[0][0]
        w_sum = s1 = s2 = Decimal(0)
        for val, wt in pairs:
            dx = val - anchor
            w_sum += wt
            s1 += wt * dx
            s2 += wt * dx * dx
        m_shift = s1 / w_sum
        var_raw = (s2 / w_sum) - (m_shift * m_shift)
        return anchor + m_shift, (var_raw if var_raw > Decimal(0) else Decimal(0))


class BeamReduceService:
    """Produces batch-size and shard-topology invariant statistical reductions."""

    def summarize_shard(
        self,
        encoded_vectors: Sequence[EncodedFeedVector],
        weights_by_id: Mapping[str, float] | QuarantineReport | None = None,
        shard_key: str = "shard-0",
        use_raw_features: bool = False,
    ) -> ShardMomentSummary:
        ordered = sorted(encoded_vectors, key=_canonical_vec_key)
        if not ordered:
            return ShardMomentSummary(shard_key, 0, 0, Decimal(0), (), (), ())
        dim = len(ordered[0].scaled_features)
        active_items: list[tuple[tuple[Decimal, ...], Decimal]] = []
        for vec in ordered:
            if isinstance(weights_by_id, QuarantineReport):
                eff_w = weights_by_id.effective_weight_for(vec.candidate_id, vec.base_weight)
            elif weights_by_id is not None:
                eff_w = weights_by_id.get(vec.candidate_id, vec.base_weight)
            else:
                eff_w = vec.base_weight
            wt = _to_dec(eff_w)
            if wt > Decimal(0):
                feats = vec.raw_features if use_raw_features else vec.scaled_features
                active_items.append((tuple(_to_dec(v) for v in feats), wt))

        if not active_items:
            zeros = tuple(Decimal(0) for _ in range(dim))
            return ShardMomentSummary(shard_key, dim, 0, Decimal(0), zeros, zeros, zeros)

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            anchors = tuple(min(row[0][i] for row in active_items) for i in range(dim))
            w_sum = Decimal(0)
            s1, s2 = [Decimal(0)] * dim, [Decimal(0)] * dim
            for vec_dec, wt in active_items:
                w_sum += wt
                for i in range(dim):
                    dx = vec_dec[i] - anchors[i]
                    s1[i] += wt * dx
                    s2[i] += wt * dx * dx
        return ShardMomentSummary(shard_key, dim, len(active_items), w_sum, anchors, tuple(s1), tuple(s2))

    def finalize_moments(self, summaries: Sequence[ShardMomentSummary]) -> MomentReductionResult:
        merged = merge_shard_summaries(summaries)
        dim = merged.feature_dim
        if merged.is_empty():
            zeros = tuple(Decimal(0) for _ in range(dim))
            return MomentReductionResult(0, Decimal(0), zeros, zeros, zeros, len(summaries), hashlib.sha256(b"empty").hexdigest()[:16])

        means, variances, stds = [], [], []
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for i in range(dim):
                m_shift = merged.shifted_sum[i] / merged.weight_sum
                var_v = (merged.shifted_sq_sum[i] / merged.weight_sum) - (m_shift * m_shift)
                var_v = var_v if var_v > Decimal(0) else Decimal(0)
                means.append(merged.anchors[i] + m_shift)
                variances.append(var_v)
                stds.append(var_v.sqrt() if var_v > Decimal(0) else Decimal(0))

        payload = "|".join(f"{m.quantize(Decimal('1e-18'))}:{v.quantize(Decimal('1e-18'))}" for m, v in zip(means, variances))
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        non_empty_cnt = sum(1 for s in summaries if not s.is_empty())
        return MomentReductionResult(merged.active_count, merged.weight_sum, tuple(means), tuple(variances), tuple(stds), non_empty_cnt, digest)
