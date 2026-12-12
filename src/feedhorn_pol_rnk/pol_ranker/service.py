"""Generation-locked reranker with batch-invariant gradient accumulation and clipping."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Mapping, Sequence

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector
from feedhorn_pol_rnk.beam_reduce.contracts import DECIMAL_PRECISION, GradientShardAccumulator
from feedhorn_pol_rnk.beam_reduce.service import merge_gradient_shards

from .contracts import (
    DEFAULT_RANKER_WEIGHTS, RankedFeedCandidate, RankerConfig, RankerStateSnapshot, RankerUpdateReceipt,
)


class RuleGenerationMismatchError(ValueError):
    """Raised when vectors or updates target an inactive rule or encoder generation."""


def bounded_logistic_prob(logit: Decimal, clip_bound: Decimal = Decimal("30.0")) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        z = max(-clip_bound, min(clip_bound, logit))
        if z >= Decimal(0):
            return Decimal(1) / (Decimal(1) + (-z).exp())
        ez = z.exp()
        return ez / (Decimal(1) + ez)


def _binary_cross_entropy(logit: Decimal, target: Decimal, clip_bound: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        z = max(-clip_bound, min(clip_bound, logit))
        if z >= Decimal(0):
            return z - target * z + (Decimal(1) + (-z).exp()).ln()
        return -target * z + (Decimal(1) + z.exp()).ln()


def clip_gradient_l2(
    grad_vec: Sequence[Decimal],
    bias_grad: Decimal,
    max_norm: Decimal,
) -> tuple[tuple[Decimal, ...], Decimal, Decimal, Decimal, bool]:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        sq = sum(g * g for g in grad_vec) + bias_grad * bias_grad
        norm = sq.sqrt() if sq > Decimal(0) else Decimal(0)
        if norm <= max_norm or norm == Decimal(0):
            return tuple(grad_vec), bias_grad, norm, norm, False
        scale = max_norm / norm
        return tuple(g * scale for g in grad_vec), bias_grad * scale, norm, max_norm, True


class PolRankerService:
    """Maintains generation-locked reranker weights and invariant micro-batch accumulators."""

    def __init__(
        self,
        rule_generation: str = "RG-2026-v1",
        encoder_version: str = "band-enc-2026.11",
        initial_weights: Sequence[Decimal | float | str] | None = None,
        initial_bias: Decimal | float | str = Decimal("0.0"),
        config: RankerConfig | None = None,
    ) -> None:
        self._rule_generation = rule_generation
        self._encoder_version = encoder_version
        self._config = config or RankerConfig()
        raw_w = initial_weights if initial_weights is not None else DEFAULT_RANKER_WEIGHTS
        self._weights: tuple[Decimal, ...] = tuple(Decimal(str(w)) for w in raw_w)
        self._bias: Decimal = Decimal(str(initial_bias))
        self._step_count = 0
        self._purge_count = 0
        self._pending_shards: list[GradientShardAccumulator] = []

    @property
    def rule_generation(self) -> str:
        return self._rule_generation

    @property
    def pending_shard_count(self) -> int:
        return len(self._pending_shards)

    def snapshot(self) -> RankerStateSnapshot:
        return RankerStateSnapshot(
            self._rule_generation, self._encoder_version, self._weights,
            self._bias, self._step_count, self._purge_count,
        )

    def restore_snapshot(self, snap: RankerStateSnapshot) -> None:
        self._rule_generation = snap.rule_generation
        self._encoder_version = snap.encoder_version
        self._weights = tuple(snap.weights)
        self._bias = snap.bias
        self._step_count = snap.step_count
        self._pending_shards.clear()

    def switch_rule_generation(
        self,
        new_rule_generation: str,
        new_encoder_version: str | None = None,
        reset_weights: Sequence[Decimal | float | str] | None = None,
        reset_bias: Decimal | float | str | None = None,
    ) -> RankerStateSnapshot:
        if not new_rule_generation.strip():
            raise ValueError("new_rule_generation must be non-empty")
        self._rule_generation = new_rule_generation.strip()
        if new_encoder_version is not None:
            self._encoder_version = new_encoder_version.strip()
        if reset_weights is not None:
            if len(reset_weights) != len(self._weights):
                raise ValueError("reset_weights length mismatch")
            self._weights = tuple(Decimal(str(w)) for w in reset_weights)
        if reset_bias is not None:
            self._bias = Decimal(str(reset_bias))
        self._pending_shards.clear()
        self._step_count = 0
        self._purge_count += 1
        return self.snapshot()

    def _validate_vector(self, vec: EncodedFeedVector) -> None:
        if vec.encoder_version != self._encoder_version:
            raise RuleGenerationMismatchError(
                f"vector encoder_version={vec.encoder_version} != active {self._encoder_version}"
            )
        if len(vec.scaled_features) != len(self._weights):
            raise ValueError("feature dimension mismatch")

    def compute_shard_gradient(
        self,
        encoded_vectors: Sequence[EncodedFeedVector],
        effective_weights: Mapping[str, float] | None = None,
        shard_key: str = "shard-0",
    ) -> GradientShardAccumulator:
        ordered = sorted(encoded_vectors, key=lambda v: (v.task_id, v.station_code, v.horn_id, v.candidate_id))
        dim = len(self._weights)
        grad_sum = [Decimal(0)] * dim
        bias_sum = loss_sum = weight_sum = Decimal(0)
        active_cnt = 0

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for vec in ordered:
                self._validate_vector(vec)
                eff_w = effective_weights.get(vec.candidate_id, vec.base_weight) if effective_weights is not None else vec.base_weight
                wt = Decimal(str(eff_w))
                if wt <= Decimal(0):
                    continue
                x_dec = tuple(Decimal(str(v)) for v in vec.scaled_features)
                logit = self._bias + sum(w * x for w, x in zip(self._weights, x_dec))
                prob = bounded_logistic_prob(logit, self._config.logit_clip)
                target = max(Decimal(0), min(Decimal(1), Decimal(str(vec.relevance_grade))))
                err = prob - target
                weight_sum += wt
                active_cnt += 1
                bias_sum += wt * err
                loss_sum += wt * _binary_cross_entropy(logit, target, self._config.logit_clip)
                for idx in range(dim):
                    grad_sum[idx] += wt * err * x_dec[idx]
        return GradientShardAccumulator(shard_key, active_cnt, weight_sum, tuple(grad_sum), bias_sum, loss_sum)

    def accumulate_microbatch(
        self,
        encoded_vectors: Sequence[EncodedFeedVector],
        effective_weights: Mapping[str, float] | None = None,
        shard_key: str = "mb-0",
        expected_rule_generation: str | None = None,
    ) -> GradientShardAccumulator:
        if expected_rule_generation is not None and expected_rule_generation != self._rule_generation:
            raise RuleGenerationMismatchError(
                f"expected rule_generation={expected_rule_generation}, active={self._rule_generation}"
            )
        acc = self.compute_shard_gradient(encoded_vectors, effective_weights, shard_key=shard_key)
        self._pending_shards.append(acc)
        return acc

    def apply_accumulated_step(
        self,
        external_shards: Sequence[GradientShardAccumulator] | None = None,
    ) -> RankerUpdateReceipt:
        shards = list(external_shards) if external_shards is not None else list(self._pending_shards)
        if external_shards is None:
            self._pending_shards.clear()
        dim = len(self._weights)
        merged = merge_gradient_shards(shards, feature_dim=dim)
        if merged.is_empty():
            return RankerUpdateReceipt(
                self._rule_generation, self._encoder_version, self._step_count, 0,
                Decimal(0), Decimal(0), Decimal(0), Decimal(0), False, self._weights, self._bias,
            )

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            avg_grads = [(merged.grad_vector[i] / merged.weight_sum) + (self._config.l2_reg * self._weights[i]) for i in range(dim)]
            avg_bias = merged.bias_grad / merged.weight_sum
            mean_loss = merged.weighted_loss / merged.weight_sum
            cg, cb, raw_norm, clip_norm, was_clipped = clip_gradient_l2(avg_grads, avg_bias, self._config.max_grad_norm)
            lr, q = self._config.learning_rate, self._config.score_quantize
            new_w = tuple((w - lr * g).quantize(q) for w, g in zip(self._weights, cg))
            new_b = (self._bias - lr * cb).quantize(q)

        self._weights, self._bias = new_w, new_b
        self._step_count += 1
        return RankerUpdateReceipt(
            self._rule_generation, self._encoder_version, self._step_count, merged.active_count,
            merged.weight_sum, mean_loss, raw_norm, clip_norm, was_clipped, new_w, new_b,
        )

    def score_and_rank(
        self,
        encoded_vectors: Sequence[EncodedFeedVector],
        effective_weights: Mapping[str, float] | None = None,
    ) -> dict[str, tuple[RankedFeedCandidate, ...]]:
        grouped: dict[str, list[tuple[EncodedFeedVector, Decimal, Decimal, float]]] = {}
        q = self._config.score_quantize
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            for vec in encoded_vectors:
                self._validate_vector(vec)
                eff_w = effective_weights.get(vec.candidate_id, vec.base_weight) if effective_weights is not None else vec.base_weight
                x_dec = tuple(Decimal(str(v)) for v in vec.scaled_features)
                logit = self._bias + sum(w * x for w, x in zip(self._weights, x_dec))
                prob = bounded_logistic_prob(logit, self._config.logit_clip)
                score = (prob * Decimal(str(eff_w))).quantize(q)
                grouped.setdefault(vec.task_id, []).append((vec, score, prob.quantize(q), eff_w))

        result: dict[str, tuple[RankedFeedCandidate, ...]] = {}
        for tid in sorted(grouped):
            rows = sorted(grouped[tid], key=lambda item: (-item[1], item[0].horn_id, item[0].station_code, item[0].candidate_id))
            result[tid] = tuple(
                RankedFeedCandidate(
                    tid, pos, vec.candidate_id, vec.station_code, vec.horn_id,
                    vec.shard_id, score, prob, eff_w, self._rule_generation,
                )
                for pos, (vec, score, prob, eff_w) in enumerate(rows, start=1)
            )
        return result
