"""Deterministic multi-subarray shard reduction with high-precision shifted moments."""

from .contracts import DECIMAL_PRECISION, GradientShardAccumulator, MomentReductionResult, ShardMomentSummary
from .service import BeamReduceService, merge_gradient_shards, merge_shard_summaries, reduce_scalar_series

__all__ = [
    "BeamReduceService", "DECIMAL_PRECISION", "GradientShardAccumulator",
    "MomentReductionResult", "ShardMomentSummary",
    "merge_gradient_shards", "merge_shard_summaries", "reduce_scalar_series",
]
