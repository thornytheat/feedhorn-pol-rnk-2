"""Command-line entrypoint for demo, benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .http_api import create_server
from .pipeline import ArrayRankingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feedhorn_pol_rnk",
        description="Radio array feedhorn polarization alignment and batch-invariant ranking CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run synthetic radio array demo and five-state parity verification")

    bench = sub.add_parser("bench", help="Run O(N) throughput, P95 latency, and tracemalloc benchmark")
    bench.add_argument("--candidates", type=int, default=600, help="Number of feedhorn candidates")
    bench.add_argument("--batch-size", type=int, default=32, help="Micro-batch slice size")

    sub.add_parser("fault-replay", help="Replay RFI burst, extreme scales, leakage, and shard rollback")

    serve = sub.add_parser("serve", help="Start pure stdlib ThreadingHTTPServer")
    serve.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve.add_argument("--port", type=int, default=8080, help="Bind TCP port")
    serve.add_argument("--db", default=":memory:", help="SQLite WAL ledger file path")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        pipe = ArrayRankingPipeline(db_path=":memory:")
        try:
            output = pipe.run_demo_scenario()
        finally:
            pipe.close()
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        pipe = ArrayRankingPipeline(db_path=":memory:")
        try:
            metrics = pipe.run_benchmark(
                candidate_count=max(20, args.candidates),
                batch_size=max(1, args.batch_size),
            )
        finally:
            pipe.close()
        print(json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "fault-replay":
        pipe = ArrayRankingPipeline(db_path=":memory:")
        try:
            report = pipe.run_fault_replay()
        finally:
            pipe.close()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)
        print(
            json.dumps(
                {
                    "status": "listening",
                    "host": args.host,
                    "port": server.server_port,
                    "db": args.db,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.pipeline.close()
        return 0

    return 2


def main() -> None:
    sys.exit(run_cli())
