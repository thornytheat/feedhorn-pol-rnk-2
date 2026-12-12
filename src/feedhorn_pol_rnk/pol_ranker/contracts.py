"""Contracts for generation-locked feedhorn polarization scoring and gradient steps."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

DEFAULT_RANKER_WEIGHTS: tuple[Decimal, ...] = (
    Decimal("0.42"),
    Decimal("0.36"),
    Decimal("0.31"),
    Decimal("0.28"),
    Decimal("0.24"),
    Decimal("0.45"),
)


@dataclass(frozen=True)
class RankerConfig:
    """Hyperparameters for batch-invariant regularized reranker optimization."""

    learning_rate: Decimal = Decimal("0.15")
    l2_reg: Decimal = Decimal("0.01")
    max_grad_norm: Decimal = Decimal("2.5")
    logit_clip: Decimal = Decimal("30.0")
    score_quantize: Decimal = Decimal("1e-12")


@dataclass(frozen=True)
class RankerStateSnapshot:
    """Immutable point-in-time snapshot of generation-locked reranker weights."""

    rule_generation: str
    encoder_version: str
    weights: tuple[Decimal, ...]
    bias: Decimal
    step_count: int
    purge_count: int

    def weights_as_strings(self) -> list[str]:
        return [str(w) for w in self.weights]

    def weights_as_floats(self) -> tuple[float, ...]:
        return tuple(float(w) for w in self.weights)


@dataclass(frozen=True)
class RankedFeedCandidate:
    """Deterministic scored and ranked feedhorn candidate output."""

    task_id: str
    rank_position: int
    candidate_id: str
    station_code: str
    horn_id: str
    shard_id: str
    score: Decimal
    match_prob: Decimal
    effective_weight: float
    rule_generation: str

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "rank_position": self.rank_position,
            "candidate_id": self.candidate_id,
            "station_code": self.station_code,
            "horn_id": self.horn_id,
            "shard_id": self.shard_id,
            "score": float(self.score),
            "match_prob": float(self.match_prob),
            "effective_weight": self.effective_weight,
            "rule_generation": self.rule_generation,
        }


@dataclass(frozen=True)
class RankerUpdateReceipt:
    """Audit record returned after applying one batch-invariant optimizer step."""

    rule_generation: str
    encoder_version: str
    step_count: int
    active_candidates: int
    total_weight: Decimal
    mean_loss: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    weights_after: tuple[Decimal, ...]
    bias_after: Decimal
