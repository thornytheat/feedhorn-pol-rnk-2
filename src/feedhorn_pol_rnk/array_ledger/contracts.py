"""Data contracts and domain exceptions for the SQLite WAL ranking ledger."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class LedgerConflictError(RuntimeError):
    """Raised when an idempotency key is reused with an incompatible payload checksum.

    Also raised when a client retries a commit key whose commit has already been
    retracted: a withdrawn commit must never be silently replayed as a success.
    """


class OptimisticLockError(RuntimeError):
    """Raised when a weight checkpoint update presents a stale optimistic lock version."""


@dataclass(frozen=True)
class RuleGenerationRecord:
    """Stored rule generation header and current active weight state."""

    rule_gen: str
    encoder_version: str
    weights: tuple[Decimal, ...]
    bias: Decimal
    version_num: int
    active: bool
    created_at: str


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Receipt returned on fresh or idempotently replayed batch commit."""

    commit_key: str
    batch_id: str
    rule_gen: str
    version_num: int
    checkpoint_id: int
    candidate_count: int
    shard_ids: tuple[str, ...]
    checksum: str
    idempotent_replay: bool
    status: str


@dataclass(frozen=True)
class WeightCheckpointRecord:
    """Point-in-time persisted checkpoint snapshot for rollback and auditing."""

    checkpoint_id: int
    rule_gen: str
    version_num: int
    weights: tuple[Decimal, ...]
    bias: Decimal
    commit_key: str
    created_at: str


@dataclass(frozen=True)
class ShardRetractReceipt:
    """Audit outcome of retracting a late-arriving or faulty subarray shard.

    ``restored_*`` fields describe the active generation (or the first touched
    generation when no generation is active); ``restored_generations`` lists
    every ``(rule_gen, checkpoint_id, version_num)`` rebased by this retraction.
    """

    shard_id: str
    reason: str
    retracted_commits: tuple[str, ...]
    restored_checkpoint_id: int | None
    restored_version_num: int | None
    restored_rule_gen: str | None
    restored_generations: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class LedgerOverview:
    """Summary payload for operational ledger inspection endpoints."""

    active_rule: RuleGenerationRecord | None
    total_commits: int
    active_commits: int
    retracted_commits: int
    total_checkpoints: int
    recent_commits: tuple[dict[str, object], ...]
