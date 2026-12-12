"""Pre/post-batch ranking reconciliation, five-state parity verification, and benchmarks."""

from .contracts import BenchmarkMetrics, FiveStateParityReport, ModeExecutionDigest, RankingParityReport
from .service import (
    GainParityService,
    compute_kendall_concordance,
    compute_ndcg_at_k,
    generate_synthetic_array_workload,
)

__all__ = [
    "BenchmarkMetrics", "FiveStateParityReport", "GainParityService",
    "ModeExecutionDigest", "RankingParityReport",
    "compute_kendall_concordance", "compute_ndcg_at_k", "generate_synthetic_array_workload",
]
