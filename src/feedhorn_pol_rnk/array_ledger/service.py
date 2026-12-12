"""SQLite WAL ledger persistence with idempotent commits, optimistic locks, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

from feedhorn_pol_rnk.pol_ranker.contracts import RankerStateSnapshot

from .contracts import (
    BatchCommitReceipt, LedgerConflictError, LedgerOverview, OptimisticLockError,
    RuleGenerationRecord, ShardRetractReceipt, WeightCheckpointRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS rule_generations ("
    "rule_gen TEXT PRIMARY KEY, encoder_version TEXT NOT NULL, weights_json TEXT NOT NULL, "
    "bias_str TEXT NOT NULL, version_num INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS batch_commits ("
    "commit_key TEXT PRIMARY KEY, batch_id TEXT NOT NULL, rule_gen TEXT NOT NULL, version_num INTEGER NOT NULL, "
    "checkpoint_id INTEGER NOT NULL, shard_ids_json TEXT NOT NULL, candidate_count INTEGER NOT NULL, "
    "delta_weights_json TEXT, delta_bias_str TEXT, "
    "checksum TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'COMMITTED', created_at TEXT NOT NULL, "
    "FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen));"
    "CREATE TABLE IF NOT EXISTS weight_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_gen TEXT NOT NULL, version_num INTEGER NOT NULL, "
    "weights_json TEXT NOT NULL, bias_str TEXT NOT NULL, commit_key TEXT NOT NULL, created_at TEXT NOT NULL, "
    "FOREIGN KEY (rule_gen) REFERENCES rule_generations(rule_gen));"
    "CREATE TABLE IF NOT EXISTS shard_receipts ("
    "shard_id TEXT NOT NULL, commit_key TEXT NOT NULL, rule_gen TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ACTIVE', "
    "retracted_reason TEXT, retracted_at TEXT, PRIMARY KEY (shard_id, commit_key), "
    "FOREIGN KEY (commit_key) REFERENCES batch_commits(commit_key));"
    "CREATE TABLE IF NOT EXISTS batch_payloads ("
    "commit_key TEXT PRIMARY KEY, payload_json TEXT NOT NULL, created_at TEXT NOT NULL, "
    "FOREIGN KEY (commit_key) REFERENCES batch_commits(commit_key));"
    "CREATE INDEX IF NOT EXISTS idx_checkpoints_rule ON weight_checkpoints(rule_gen, checkpoint_id);"
    "CREATE INDEX IF NOT EXISTS idx_commits_rule ON batch_commits(rule_gen, version_num);"
    "CREATE INDEX IF NOT EXISTS idx_shard_status ON shard_receipts(shard_id, status);"
)

RETRACT_CHECKPOINT_PREFIX = "retract:"
REPLAY_CHECKPOINT_PREFIX = "replay:"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_commit_checksum(
    batch_id: str,
    rule_gen: str,
    shard_ids: Sequence[str],
    candidate_count: int,
    weights: Sequence[Decimal],
    bias: Decimal,
    payload_fingerprint: str | None = None,
) -> str:
    doc: dict[str, object] = {
        "batch_id": batch_id, "rule_gen": rule_gen,
        "shard_ids": sorted(shard_ids), "candidate_count": candidate_count,
    }
    if payload_fingerprint is not None:
        doc["payload_fingerprint"] = payload_fingerprint
    else:
        doc["weights"] = [str(w) for w in weights]
        doc["bias"] = str(bias)
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class ArrayLedgerService:
    """Manages SQLite WAL schema, rule generations, checkpoints, and shard retractions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Additive migration for ledgers created before per-commit deltas existed."""
        cols = {row["name"] for row in self._conn.execute("PRAGMA table_info(batch_commits)").fetchall()}
        for col, decl in (("delta_weights_json", "TEXT"), ("delta_bias_str", "TEXT")):
            if col not in cols:
                self._conn.execute(f"ALTER TABLE batch_commits ADD COLUMN {col} {decl}")

    def close(self) -> None:
        self._conn.close()

    def register_rule_generation(self, snapshot: RankerStateSnapshot, activate: bool = True) -> RuleGenerationRecord:
        now = _utc_now()
        w_json, b_str = json.dumps(snapshot.weights_as_strings()), str(snapshot.bias)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if activate:
                self._conn.execute("UPDATE rule_generations SET active = 0")
            existing = self._conn.execute(
                "SELECT * FROM rule_generations WHERE rule_gen = ?", (snapshot.rule_generation,)
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    "INSERT INTO rule_generations (rule_gen, encoder_version, weights_json, bias_str, version_num, active, created_at) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (snapshot.rule_generation, snapshot.encoder_version, w_json, b_str, int(activate), now),
                )
                self._conn.execute(
                    "INSERT INTO weight_checkpoints (rule_gen, version_num, weights_json, bias_str, commit_key, created_at) "
                    "VALUES (?, 1, ?, ?, ?, ?)",
                    (snapshot.rule_generation, w_json, b_str, f"init:{snapshot.rule_generation}", now),
                )
            elif activate:
                self._conn.execute("UPDATE rule_generations SET active = 1 WHERE rule_gen = ?", (snapshot.rule_generation,))
            row = self._conn.execute("SELECT * FROM rule_generations WHERE rule_gen = ?", (snapshot.rule_generation,)).fetchone()
            self._conn.execute("COMMIT")
            return self._row_to_rule(row)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_active_rule(self) -> RuleGenerationRecord | None:
        row = self._conn.execute("SELECT * FROM rule_generations WHERE active = 1 LIMIT 1").fetchone()
        return self._row_to_rule(row) if row is not None else None

    def get_rule(self, rule_gen: str) -> RuleGenerationRecord | None:
        row = self._conn.execute("SELECT * FROM rule_generations WHERE rule_gen = ?", (rule_gen,)).fetchone()
        return self._row_to_rule(row) if row is not None else None

    def commit_batch_update(
        self,
        commit_key: str,
        batch_id: str,
        rule_gen: str,
        expected_version: int,
        new_weights: Sequence[Decimal],
        new_bias: Decimal,
        shard_ids: Sequence[str],
        candidate_count: int,
        payload_fingerprint: str | None = None,
        replay_payload: Mapping[str, object] | None = None,
    ) -> BatchCommitReceipt:
        sorted_shards = tuple(sorted({s for s in shard_ids if s}))
        checksum = compute_commit_checksum(
            batch_id, rule_gen, sorted_shards, candidate_count, new_weights, new_bias, payload_fingerprint
        )
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            if existing is not None:
                if existing["checksum"] != checksum:
                    raise LedgerConflictError(f"commit_key={commit_key} already committed with different checksum")
                if str(existing["status"]) == "RETRACTED":
                    raise LedgerConflictError(
                        f"commit_key={commit_key} was retracted and cannot be replayed as a successful commit"
                    )
                self._conn.execute("COMMIT")
                return BatchCommitReceipt(
                    existing["commit_key"], existing["batch_id"], existing["rule_gen"],
                    int(existing["version_num"]), int(existing["checkpoint_id"]),
                    int(existing["candidate_count"]), tuple(json.loads(existing["shard_ids_json"])),
                    existing["checksum"], True, existing["status"],
                )

            rule_row = self._conn.execute("SELECT * FROM rule_generations WHERE rule_gen = ?", (rule_gen,)).fetchone()
            if rule_row is None:
                raise KeyError(f"unknown rule_gen: {rule_gen}")
            cur_ver = int(rule_row["version_num"])
            if cur_ver != expected_version:
                raise OptimisticLockError(f"rule_gen={rule_gen} expected version {expected_version}, actual {cur_ver}")

            next_ver = cur_ver + 1
            prev_w = tuple(Decimal(v) for v in json.loads(rule_row["weights_json"]))
            prev_b = Decimal(rule_row["bias_str"])
            w_json, b_str = json.dumps([str(w) for w in new_weights]), str(new_bias)
            delta_w_json = json.dumps([str(Decimal(str(w)) - p) for w, p in zip(new_weights, prev_w)])
            delta_b_str = str(Decimal(str(new_bias)) - prev_b)
            cur = self._conn.execute(
                "UPDATE rule_generations SET weights_json = ?, bias_str = ?, version_num = ? "
                "WHERE rule_gen = ? AND version_num = ?",
                (w_json, b_str, next_ver, rule_gen, expected_version),
            )
            if cur.rowcount != 1:
                raise OptimisticLockError(f"concurrent update detected for {rule_gen}")

            cp_cur = self._conn.execute(
                "INSERT INTO weight_checkpoints (rule_gen, version_num, weights_json, bias_str, commit_key, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rule_gen, next_ver, w_json, b_str, commit_key, now),
            )
            cp_id = int(cp_cur.lastrowid)
            self._conn.execute(
                "INSERT INTO batch_commits (commit_key, batch_id, rule_gen, version_num, checkpoint_id, "
                "shard_ids_json, candidate_count, delta_weights_json, delta_bias_str, checksum, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (commit_key, batch_id, rule_gen, next_ver, cp_id, json.dumps(list(sorted_shards)),
                 candidate_count, delta_w_json, delta_b_str, checksum, now),
            )
            for sid in sorted_shards:
                self._conn.execute(
                    "INSERT INTO shard_receipts (shard_id, commit_key, rule_gen, status) VALUES (?, ?, ?, 'ACTIVE')",
                    (sid, commit_key, rule_gen),
                )
            if replay_payload is not None:
                self._conn.execute(
                    "INSERT INTO batch_payloads (commit_key, payload_json, created_at) VALUES (?, ?, ?)",
                    (commit_key, json.dumps(replay_payload, sort_keys=True, separators=(",", ":")), now),
                )
            self._conn.execute("COMMIT")
            return BatchCommitReceipt(
                commit_key, batch_id, rule_gen, next_ver, cp_id, candidate_count, sorted_shards, checksum, False, "COMMITTED"
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _generation_high_water(self, rule_gen: str) -> int:
        """Highest version ever allocated to a generation (checkpoints + commits)."""
        cp = self._conn.execute(
            "SELECT COALESCE(MAX(version_num), 0) FROM weight_checkpoints WHERE rule_gen = ?", (rule_gen,)
        ).fetchone()[0]
        bc = self._conn.execute(
            "SELECT COALESCE(MAX(version_num), 0) FROM batch_commits WHERE rule_gen = ?", (rule_gen,)
        ).fetchone()[0]
        return max(int(cp), int(bc))

    def _commit_delta(self, row: sqlite3.Row) -> tuple[tuple[Decimal, ...], Decimal]:
        """Per-commit weight step, falling back to checkpoint snapshots for legacy rows."""
        if row["delta_weights_json"] is not None and row["delta_bias_str"] is not None:
            return (
                tuple(Decimal(v) for v in json.loads(row["delta_weights_json"])),
                Decimal(row["delta_bias_str"]),
            )
        own_cp = self._conn.execute(
            "SELECT weights_json, bias_str FROM weight_checkpoints WHERE checkpoint_id = ?",
            (int(row["checkpoint_id"]),),
        ).fetchone()
        if own_cp is None:
            raise KeyError(f"missing checkpoint for commit {row['commit_key']}")
        prev_cp = self._conn.execute(
            "SELECT weights_json, bias_str FROM weight_checkpoints WHERE rule_gen = ? AND checkpoint_id < ? "
            "ORDER BY checkpoint_id DESC LIMIT 1",
            (row["rule_gen"], int(row["checkpoint_id"])),
        ).fetchone()
        cur_w = tuple(Decimal(v) for v in json.loads(own_cp["weights_json"]))
        cur_b = Decimal(own_cp["bias_str"])
        if prev_cp is None:
            return cur_w, cur_b
        prev_w = tuple(Decimal(v) for v in json.loads(prev_cp["weights_json"]))
        prev_b = Decimal(prev_cp["bias_str"])
        return tuple(c - p for c, p in zip(cur_w, prev_w)), cur_b - prev_b

    def retract_shard(self, shard_id: str, reason: str = "late_faulty_shard") -> ShardRetractReceipt:
        """Withdraw a faulty shard while preserving every later clean batch.

        For each rule generation touched by the shard we restore the state that
        existed just before the earliest withdrawn commit and then re-apply the
        stored weight deltas of all still-committed later batches. Version
        numbers are never rolled back: the rebased state is published under a
        fresh, strictly increasing version so future commits cannot collide
        with retired history.
        """
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self._conn.execute(
                "SELECT sr.commit_key, bc.rule_gen, bc.checkpoint_id, bc.status AS commit_status "
                "FROM shard_receipts sr JOIN batch_commits bc ON sr.commit_key = bc.commit_key "
                "WHERE sr.shard_id = ? AND sr.status = 'ACTIVE' "
                "ORDER BY bc.checkpoint_id ASC",
                (shard_id,),
            ).fetchall()
            live = [r for r in rows if str(r["commit_status"]) == "COMMITTED"]
            if not live:
                # Nothing fresh to withdraw, but retire any lingering receipts so
                # the shard is never retracted twice into a different state.
                self._conn.execute(
                    "UPDATE shard_receipts SET status = 'RETRACTED', retracted_reason = ?, retracted_at = ? "
                    "WHERE shard_id = ? AND status = 'ACTIVE'",
                    (reason, now, shard_id),
                )
                self._conn.execute("COMMIT")
                return ShardRetractReceipt(shard_id, reason, (), None, None, None, ())

            affected = [r["commit_key"] for r in live]
            by_gen: dict[str, list[sqlite3.Row]] = {}
            for r in live:
                by_gen.setdefault(str(r["rule_gen"]), []).append(r)
            for key in affected:
                self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE commit_key = ?", (key,))
                # Every shard sharing a withdrawn commit is withdrawn with it.
                self._conn.execute(
                    "UPDATE shard_receipts SET status = 'RETRACTED', retracted_reason = ?, retracted_at = ? "
                    "WHERE commit_key = ? AND status = 'ACTIVE'",
                    (reason, now, key),
                )

            active_gen = None
            active_row = self._conn.execute("SELECT rule_gen FROM rule_generations WHERE active = 1 LIMIT 1").fetchone()
            if active_row is not None:
                active_gen = str(active_row["rule_gen"])

            restored_states: list[tuple[str, int, int]] = []
            for rule_gen in sorted(by_gen):
                gen_rows = by_gen[rule_gen]
                earliest_cp = min(int(r["checkpoint_id"]) for r in gen_rows)
                # Rebase from the generation origin and replay only surviving
                # commit deltas. This drops the withdrawn shard's contribution
                # without discarding any later clean batch, and stays correct
                # across repeated retractions (unlike reusing a poisoned
                # checkpoint snapshot as the base).
                origin = self._conn.execute(
                    "SELECT * FROM weight_checkpoints WHERE rule_gen = ? ORDER BY checkpoint_id ASC LIMIT 1",
                    (rule_gen,),
                ).fetchone()
                if origin is None:
                    dim = len(json.loads(gen_rows[0]["delta_weights_json"] or "[]"))
                    new_w: tuple[Decimal, ...] = tuple(Decimal(0) for _ in range(dim))
                    new_b = Decimal(0)
                else:
                    new_w = tuple(Decimal(v) for v in json.loads(origin["weights_json"]))
                    new_b = Decimal(origin["bias_str"])

                surviving = self._conn.execute(
                    "SELECT * FROM batch_commits WHERE rule_gen = ? AND status = 'COMMITTED' "
                    "AND checkpoint_id > ? ORDER BY checkpoint_id ASC",
                    (rule_gen, int(origin["checkpoint_id"]) if origin is not None else -1),
                )
                for commit_row in surviving:  # streamed: memory stays O(feature_dim)
                    d_w, d_b = self._commit_delta(commit_row)
                    new_w = tuple(w + d for w, d in zip(new_w, d_w))
                    new_b += d_b

                new_ver = self._generation_high_water(rule_gen) + 1
                w_json, b_str = json.dumps([str(w) for w in new_w]), str(new_b)
                cp_cur = self._conn.execute(
                    "INSERT INTO weight_checkpoints (rule_gen, version_num, weights_json, bias_str, commit_key, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (rule_gen, new_ver, w_json, b_str, f"{RETRACT_CHECKPOINT_PREFIX}{shard_id}", now),
                )
                new_cp_id = int(cp_cur.lastrowid)
                self._conn.execute(
                    "UPDATE rule_generations SET weights_json = ?, bias_str = ?, version_num = ? WHERE rule_gen = ?",
                    (w_json, b_str, new_ver, rule_gen),
                )
                restored_states.append((rule_gen, new_cp_id, new_ver))

            primary = next((s for s in restored_states if s[0] == active_gen), restored_states[0])
            self._conn.execute("COMMIT")
            return ShardRetractReceipt(
                shard_id, reason, tuple(affected), primary[1], primary[2], primary[0],
                tuple(restored_states),
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def replayable_commits(self, rule_gen: str) -> tuple[tuple[str, dict[str, object]], ...]:
        """All surviving commits of a generation that recorded a replay payload, in order."""
        rows = self._conn.execute(
            "SELECT bc.commit_key, bp.payload_json FROM batch_commits bc "
            "JOIN batch_payloads bp ON bp.commit_key = bc.commit_key "
            "WHERE bc.rule_gen = ? AND bc.status = 'COMMITTED' "
            "ORDER BY bc.checkpoint_id ASC",
            (rule_gen,),
        ).fetchall()
        return tuple((str(r["commit_key"]), json.loads(r["payload_json"])) for r in rows)

    def generation_fully_replayable(self, rule_gen: str) -> bool:
        """True when every surviving commit recorded the payload needed for exact replay."""
        total = int(self._conn.execute(
            "SELECT COUNT(*) FROM batch_commits WHERE rule_gen = ? AND status = 'COMMITTED'", (rule_gen,)
        ).fetchone()[0])
        with_payload = int(self._conn.execute(
            "SELECT COUNT(*) FROM batch_commits bc JOIN batch_payloads bp ON bp.commit_key = bc.commit_key "
            "WHERE bc.rule_gen = ? AND bc.status = 'COMMITTED'", (rule_gen,)
        ).fetchone()[0])
        return total > 0 and total == with_payload

    def generation_origin(self, rule_gen: str) -> tuple[tuple[Decimal, ...], Decimal] | None:
        """Weights and bias the generation started from (its first checkpoint)."""
        row = self._conn.execute(
            "SELECT weights_json, bias_str FROM weight_checkpoints WHERE rule_gen = ? "
            "ORDER BY checkpoint_id ASC LIMIT 1",
            (rule_gen,),
        ).fetchone()
        if row is None:
            return None
        return tuple(Decimal(v) for v in json.loads(row["weights_json"])), Decimal(row["bias_str"])

    def surviving_replayable_commits(
        self, rule_gen: str, after_checkpoint_id: int
    ) -> tuple[tuple[str, dict[str, object]], ...]:
        """Still-committed batches after a damage point that recorded a payload."""
        rows = self._conn.execute(
            "SELECT bc.commit_key, bp.payload_json FROM batch_commits bc "
            "JOIN batch_payloads bp ON bp.commit_key = bc.commit_key "
            "WHERE bc.rule_gen = ? AND bc.status = 'COMMITTED' AND bc.checkpoint_id > ? "
            "ORDER BY bc.checkpoint_id ASC",
            (rule_gen, after_checkpoint_id),
        ).fetchall()
        return tuple((str(r["commit_key"]), json.loads(r["payload_json"])) for r in rows)

    def publish_replay(self, commit_key: str, new_weights: Sequence[Decimal], new_bias: Decimal) -> int:
        """Overwrite a surviving commit's stored step with a recomputed one.

        Used by the pipeline after a retraction to rebuild later clean batches
        from their recorded payloads, matching a run that never saw the shard.
        The published state receives a fresh monotonic version.
        """
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute("SELECT * FROM batch_commits WHERE commit_key = ?", (commit_key,)).fetchone()
            if row is None:
                raise KeyError(f"unknown commit_key: {commit_key}")
            if str(row["status"]) != "COMMITTED":
                raise LedgerConflictError(f"cannot replay retracted commit {commit_key}")
            rule_gen = str(row["rule_gen"])
            rule_row = self._conn.execute("SELECT * FROM rule_generations WHERE rule_gen = ?", (rule_gen,)).fetchone()
            if rule_row is None:
                raise KeyError(f"unknown rule_gen: {rule_gen}")
            prev_w = tuple(Decimal(v) for v in json.loads(rule_row["weights_json"]))
            prev_b = Decimal(rule_row["bias_str"])
            w_str = [str(w) for w in new_weights]
            w_json, b_str = json.dumps(w_str), str(new_bias)
            new_ver = self._generation_high_water(rule_gen) + 1
            now = _utc_now()
            self._conn.execute(
                "INSERT INTO weight_checkpoints (rule_gen, version_num, weights_json, bias_str, commit_key, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rule_gen, new_ver, w_json, b_str, f"{REPLAY_CHECKPOINT_PREFIX}{commit_key}", now),
            )
            self._conn.execute(
                "UPDATE batch_commits SET delta_weights_json = ?, delta_bias_str = ? WHERE commit_key = ?",
                (json.dumps([str(Decimal(w) - p) for w, p in zip(new_weights, prev_w)]),
                 str(Decimal(new_bias) - prev_b), commit_key),
            )
            self._conn.execute(
                "UPDATE rule_generations SET weights_json = ?, bias_str = ?, version_num = ? WHERE rule_gen = ?",
                (w_json, b_str, new_ver, rule_gen),
            )
            self._conn.execute("COMMIT")
            return new_ver
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_checkpoints(self, rule_gen: str) -> tuple[WeightCheckpointRecord, ...]:
        rows = self._conn.execute(
            "SELECT * FROM weight_checkpoints WHERE rule_gen = ? ORDER BY checkpoint_id ASC", (rule_gen,)
        ).fetchall()
        return tuple(
            WeightCheckpointRecord(
                int(r["checkpoint_id"]), r["rule_gen"], int(r["version_num"]),
                tuple(Decimal(v) for v in json.loads(r["weights_json"])),
                Decimal(r["bias_str"]), r["commit_key"], r["created_at"],
            )
            for r in rows
        )

    def overview(self, limit: int = 10) -> LedgerOverview:
        active = self.get_active_rule()
        tot = int(self._conn.execute("SELECT COUNT(*) FROM batch_commits").fetchone()[0])
        act = int(self._conn.execute("SELECT COUNT(*) FROM batch_commits WHERE status = 'COMMITTED'").fetchone()[0])
        ret = int(self._conn.execute("SELECT COUNT(*) FROM batch_commits WHERE status = 'RETRACTED'").fetchone()[0])
        cps = int(self._conn.execute("SELECT COUNT(*) FROM weight_checkpoints").fetchone()[0])
        recent = tuple(
            dict(r)
            for r in self._conn.execute(
                "SELECT commit_key, batch_id, rule_gen, version_num, candidate_count, status, created_at "
                "FROM batch_commits ORDER BY checkpoint_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        )
        return LedgerOverview(active, tot, act, ret, cps, recent)

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleGenerationRecord:
        return RuleGenerationRecord(
            row["rule_gen"], row["encoder_version"],
            tuple(Decimal(v) for v in json.loads(row["weights_json"])),
            Decimal(row["bias_str"]), int(row["version_num"]), bool(row["active"]), row["created_at"],
        )
