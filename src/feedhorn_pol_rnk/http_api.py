"""Pure standard-library HTTP API server for radio feedhorn alignment and ledger ops."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .array_ledger.contracts import LedgerConflictError, OptimisticLockError
from .pipeline import ArrayRankingPipeline, parse_tasks_and_candidates
from .pol_ranker.service import RuleGenerationMismatchError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule generation probe"},
    {"method": "GET", "path": "/routes", "summary": "List available radio ranking HTTP endpoints"},
    {"method": "POST", "path": "/radio/rank/align", "summary": "Run micro-batch feedhorn alignment and commit"},
    {"method": "GET", "path": "/radio/ledger", "summary": "Inspect active rule, checkpoints, and commits"},
    {"method": "POST", "path": "/radio/shards/retract", "summary": "Retract a faulty subarray shard and roll back"},
    {"method": "POST", "path": "/radio/rules", "summary": "Switch active rule generation and purge accumulators"},
)


class RadioRankingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a synchronized ArrayRankingPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: ArrayRankingPipeline,
    ) -> None:
        self.pipeline = pipeline
        self.pipeline_lock = threading.RLock()
        super().__init__(server_address, RadioRankingRequestHandler)


class RadioRankingRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler exposing radio feedhorn alignment and ledger endpoints."""

    server: RadioRankingHTTPServer

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/healthz":
            with self.server.pipeline_lock:
                active = self.server.pipeline.ledger.get_active_rule()
                payload = {
                    "status": "ok",
                    "service": "feedhorn_pol_rnk",
                    "active_rule_generation": active.rule_gen if active else None,
                    "ledger_version": active.version_num if active else 0,
                }
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return

        if path == "/radio/ledger":
            with self.server.pipeline_lock:
                overview = self.server.pipeline.ledger_overview(limit=20)
            self._send_json(HTTPStatus.OK, overview)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            payload = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON payload: {exc}"})
            return

        if path == "/radio/rank/align":
            self._handle_align(payload)
            return
        if path == "/radio/shards/retract":
            self._handle_retract(payload)
            return
        if path == "/radio/rules":
            self._handle_rules(payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {path}"})

    def _handle_align(self, payload: dict[str, Any]) -> None:
        try:
            tasks, candidates = parse_tasks_and_candidates(payload)
            batch_id = str(payload.get("batch_id", "api-batch"))
            commit_key = str(payload.get("commit_key", f"ck-{batch_id}"))
            batch_size = int(payload.get("batch_size", 8))
            mode = str(payload.get("mode", "micro_batch"))
            with self.server.pipeline_lock:
                result = self.server.pipeline.align_and_commit(
                    tasks=tasks,
                    candidates=candidates,
                    batch_id=batch_id,
                    commit_key=commit_key,
                    batch_size=batch_size,
                    mode=mode,
                )
            self._send_json(HTTPStatus.OK, result.to_dict())
        except (LedgerConflictError, OptimisticLockError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, KeyError, RuleGenerationMismatchError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _handle_retract(self, payload: dict[str, Any]) -> None:
        shard_id = str(payload.get("shard_id", "")).strip()
        if not shard_id:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "shard_id is required"})
            return
        reason = str(payload.get("reason", "api_retract_request"))
        with self.server.pipeline_lock:
            receipt = self.server.pipeline.retract_shard(shard_id=shard_id, reason=reason)
        self._send_json(
            HTTPStatus.OK,
            {
                "shard_id": receipt.shard_id,
                "reason": receipt.reason,
                "retracted_commits": list(receipt.retracted_commits),
                "restored_checkpoint_id": receipt.restored_checkpoint_id,
                "restored_version_num": receipt.restored_version_num,
                "restored_rule_gen": receipt.restored_rule_gen,
                "restored_generations": [
                    {"rule_gen": gen, "checkpoint_id": cp, "version_num": ver}
                    for gen, cp, ver in receipt.restored_generations
                ],
            },
        )

    def _handle_rules(self, payload: dict[str, Any]) -> None:
        rule_gen = str(payload.get("rule_generation", "")).strip()
        if not rule_gen:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "rule_generation is required"})
            return
        reset_weights = payload.get("reset_weights")
        reset_bias = payload.get("reset_bias")
        try:
            with self.server.pipeline_lock:
                result = self.server.pipeline.switch_rule_generation(
                    new_rule_generation=rule_gen,
                    reset_weights=reset_weights,
                    reset_bias=reset_bias,
                )
            self._send_json(HTTPStatus.OK, result)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    db_path: str | Path = ":memory:",
) -> RadioRankingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by ArrayRankingPipeline."""
    pipeline = ArrayRankingPipeline(db_path=db_path)
    return RadioRankingHTTPServer((host, port), pipeline)
