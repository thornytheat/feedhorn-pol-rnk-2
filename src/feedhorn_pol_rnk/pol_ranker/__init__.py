"""Rule-generation-locked feedhorn polarization reranker with batch-invariant updates."""

from .contracts import (
    DEFAULT_RANKER_WEIGHTS, RankedFeedCandidate, RankerConfig, RankerStateSnapshot, RankerUpdateReceipt,
)
from .service import PolRankerService, RuleGenerationMismatchError, bounded_logistic_prob, clip_gradient_l2

__all__ = [
    "DEFAULT_RANKER_WEIGHTS", "PolRankerService", "RankedFeedCandidate", "RankerConfig",
    "RankerStateSnapshot", "RankerUpdateReceipt", "RuleGenerationMismatchError",
    "bounded_logistic_prob", "clip_gradient_l2",
]
