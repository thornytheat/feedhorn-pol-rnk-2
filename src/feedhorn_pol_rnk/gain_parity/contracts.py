"""Contracts for ranking reconciliation, five-state equivalence, and runtime benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class RankingParityReport:
    """Reconciliation metrics comparing baseline and candidate ranked candidate lists."""

    task_count: int
    ndcg_at_k: float
    kendall_tau: float
    max_score_residual: Decimal
    order_exact_match: bool
    mismatched_tasks: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "task_count": self.task_count,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "kendall_tau": round(self.kendall_tau, 6),
            "max_score_residual": str(self.max_score_residual),
            "order_exact_match": self.order_exact_match,
            "mismatched_tasks": list(self.mismatched_tasks),
        }


@dataclass(frozen=True)
class ModeExecutionDigest:
    """Deterministic fingerprint captured for one batch execution topology."""

    mode_name: str
    slice_count: int
    moment_digest: str
    weights_after: tuple[Decimal, ...]
    bias_after: Decimal
    top_horns_by_task: tuple[tuple[str, tuple[str, ...]], ...]
    scores_by_candidate: tuple[tuple[str, Decimal], ...]


@dataclass(frozen=True)
class FiveStateParityReport:
    """Equivalence report across single, micro-batch, full, shuffled, and sharded runs."""

    all_modes_equivalent: bool
    modes_checked: tuple[str, ...]
    max_weight_diff: Decimal
    max_bias_diff: Decimal
    max_score_diff: Decimal
    moment_digests_identical: bool
    order_identical: bool
    digests: tuple[ModeExecutionDigest, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "all_modes_equivalent": self.all_modes_equivalent,
            "modes_checked": list(self.modes_checked),
            "max_weight_diff": str(self.max_weight_diff),
            "max_bias_diff": str(self.max_bias_diff),
            "max_score_diff": str(self.max_score_diff),
            "moment_digests_identical": self.moment_digests_identical,
            "order_identical": self.order_identical,
            "mode_slices": {d.mode_name: d.slice_count for d in self.digests},
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Throughput, per-batch latency percentiles, and peak tracemalloc footprint."""

    candidate_count: int
    batch_size: int
    batch_count: int
    elapsed_ms: float
    throughput_candidates_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    linear_scale_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_count": self.candidate_count,
            "batch_size": self.batch_size,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_candidates_per_sec": round(self.throughput_candidates_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4),
            "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "linear_scale_ratio": round(self.linear_scale_ratio, 3),
        }
