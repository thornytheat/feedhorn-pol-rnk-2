"""Contracts for exact anchor-shifted subarray moment and gradient reductions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

DECIMAL_PRECISION = 50


@dataclass(frozen=True)
class ShardMomentSummary:
    """Associative anchor-shifted first and second moment summary for one shard."""

    shard_key: str
    feature_dim: int
    active_count: int
    weight_sum: Decimal
    anchors: tuple[Decimal, ...]
    shifted_sum: tuple[Decimal, ...]
    shifted_sq_sum: tuple[Decimal, ...]

    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_sum <= Decimal(0)


@dataclass(frozen=True)
class MomentReductionResult:
    """Finalized weighted means, centered variances, and checksum across merged shards."""

    active_count: int
    weight_sum: Decimal
    means: tuple[Decimal, ...]
    variances: tuple[Decimal, ...]
    stds: tuple[Decimal, ...]
    shard_count: int
    canonical_digest: str

    def means_as_float(self) -> tuple[float, ...]:
        return tuple(float(m) for m in self.means)

    def variances_as_float(self) -> tuple[float, ...]:
        return tuple(float(v) for v in self.variances)


@dataclass(frozen=True)
class GradientShardAccumulator:
    """High-precision weighted gradient and loss sum for a single micro-batch or shard."""

    shard_key: str
    active_count: int
    weight_sum: Decimal
    grad_vector: tuple[Decimal, ...]
    bias_grad: Decimal
    weighted_loss: Decimal

    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_sum <= Decimal(0)
