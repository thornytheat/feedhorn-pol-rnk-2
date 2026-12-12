"""SQLite WAL ledger persistence with idempotent commits, optimistic locks, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Sequence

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
)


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
            w_json, b_str = json.dumps([str(w) for w in new_weights]), str(new_bias)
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
                "shard_ids_json, candidate_count, checksum, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (commit_key, batch_id, rule_gen, next_ver, cp_id, json.dumps(list(sorted_shards)), candidate_count, checksum, now),
            )
            for sid in sorted_shards:
                self._conn.execute(
                    "INSERT INTO shard_receipts (shard_id, commit_key, rule_gen, status) VALUES (?, ?, ?, 'ACTIVE')",
                    (sid, commit_key, rule_gen),
                )
            self._conn.execute("COMMIT")
            return BatchCommitReceipt(
                commit_key, batch_id, rule_gen, next_ver, cp_id, candidate_count, sorted_shards, checksum, False, "COMMITTED"
            )
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_shard(self, shard_id: str, reason: str = "late_faulty_shard") -> ShardRetractReceipt:
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rows = self._conn.execute(
                "SELECT sr.commit_key, bc.rule_gen, bc.checkpoint_id FROM shard_receipts sr "
                "JOIN batch_commits bc ON sr.commit_key = bc.commit_key "
                "WHERE sr.shard_id = ? AND sr.status = 'ACTIVE' ORDER BY bc.checkpoint_id ASC",
                (shard_id,),
            ).fetchall()
            if not rows:
                self._conn.execute("COMMIT")
                return ShardRetractReceipt(shard_id, reason, (), None, None, None)

            affected = [r["commit_key"] for r in rows]
            target_rule = rows[0]["rule_gen"]
            earliest_cp = min(int(r["checkpoint_id"]) for r in rows)
            for key in affected:
                self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE commit_key = ?", (key,))
            self._conn.execute(
                "UPDATE shard_receipts SET status = 'RETRACTED', retracted_reason = ?, retracted_at = ? "
                "WHERE shard_id = ? AND status = 'ACTIVE'",
                (reason, now, shard_id),
            )
            clean_cp = self._conn.execute(
                "SELECT * FROM weight_checkpoints WHERE rule_gen = ? AND checkpoint_id < ? "
                "ORDER BY checkpoint_id DESC LIMIT 1",
                (target_rule, earliest_cp),
            ).fetchone()
            restored_cp_id = restored_ver = None
            if clean_cp is not None:
                restored_cp_id, restored_ver = int(clean_cp["checkpoint_id"]), int(clean_cp["version_num"])
                self._conn.execute(
                    "UPDATE rule_generations SET weights_json = ?, bias_str = ?, version_num = ? WHERE rule_gen = ?",
                    (clean_cp["weights_json"], clean_cp["bias_str"], restored_ver, target_rule),
                )
            self._conn.execute("COMMIT")
            return ShardRetractReceipt(shard_id, reason, tuple(affected), restored_cp_id, restored_ver, target_rule)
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
