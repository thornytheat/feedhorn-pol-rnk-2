"""Integration tests for CLI commands and pure stdlib HTTP API endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout

from feedhorn_pol_rnk.cli import run_cli
from feedhorn_pol_rnk.http_api import create_server


def _http_json(url: str, method: str = "GET", body: dict[str, object] | None = None) -> tuple[int, dict[str, object]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _sample_align_payload(commit_key: str = "api-ck-001", shard_id: str = "subarray-01") -> dict[str, object]:
    return {
        "batch_id": "api-batch-01",
        "commit_key": commit_key,
        "batch_size": 2,
        "mode": "micro_batch",
        "tasks": [
            {
                "task_id": "OBS-API-1",
                "band_code": "C",
                "target_freq_ghz": 6.0,
                "pol_mode": "LP_HV",
                "window_start_mjd": 60600.0,
                "window_end_mjd": 60601.0,
            }
        ],
        "candidates": [
            {
                "candidate_id": "CAND-A1",
                "task_id": "OBS-API-1",
                "station_code": "ANT-01",
                "horn_id": "FH-C-01",
                "center_freq_ghz": 6.01,
                "bandwidth_ghz": 1.2,
                "xpol_db": 33.0,
                "sys_temp_k": 35.0,
                "vswr": 1.15,
                "aperture_eff": 0.74,
                "gain_dbi": 45.2,
                "pol_mode": "LP_HV",
                "obs_mjd": 60600.3,
                "relevance_grade": 1.0,
                "shard_id": shard_id,
            },
            {
                "candidate_id": "CAND-A2",
                "task_id": "OBS-API-1",
                "station_code": "ANT-02",
                "horn_id": "FH-C-02",
                "center_freq_ghz": 6.25,
                "bandwidth_ghz": 1.2,
                "xpol_db": 27.0,
                "sys_temp_k": 48.0,
                "vswr": 1.42,
                "aperture_eff": 0.61,
                "gain_dbi": 42.1,
                "pol_mode": "CP_LR",
                "obs_mjd": 60600.4,
                "relevance_grade": 0.2,
                "shard_id": shard_id,
            },
        ],
    }


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._server = create_server(host="127.0.0.1", port=0, db_path=":memory:")
        self._port = self._server.server_port
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._server.pipeline.close()
        self._thread.join(timeout=2)

    def _url(self, path: str) -> str:
        return f"http://127.0.0.1:{self._port}{path}"

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = _http_json(self._url("/healthz"))
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_rule_generation"], "RG-2026-v1")

        code_r, routes = _http_json(self._url("/routes"))
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/radio/rank/align", paths)
        self.assertIn("/radio/shards/retract", paths)
        self.assertIn("/radio/rules", paths)

    def test_align_commit_idempotency_and_ledger_endpoint(self) -> None:
        payload = _sample_align_payload(commit_key="api-idem-1")
        code1, res1 = _http_json(self._url("/radio/rank/align"), method="POST", body=payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(res1["ledger_version"], 2)

        code2, res2 = _http_json(self._url("/radio/rank/align"), method="POST", body=payload)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["ledger_version"], 2)

        code_l, ledger_body = _http_json(self._url("/radio/ledger"))
        self.assertEqual(code_l, 200)
        self.assertEqual(ledger_body["total_commits"], 1)

    def test_shard_retract_and_rule_switch_endpoints(self) -> None:
        payload = _sample_align_payload(commit_key="api-retract-1", shard_id="subarray-err")
        code1, _ = _http_json(self._url("/radio/rank/align"), method="POST", body=payload)
        self.assertEqual(code1, 200)

        code_ret, ret = _http_json(
            self._url("/radio/shards/retract"),
            method="POST",
            body={"shard_id": "subarray-err", "reason": "phase_drift"},
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret["retracted_commits"], ["api-retract-1"])
        # Version numbers stay monotonic: the rollback is a new version, not a rewind.
        self.assertEqual(ret["restored_version_num"], 3)

        code_rule, rule = _http_json(
            self._url("/radio/rules"),
            method="POST",
            body={"rule_generation": "RG-2026-v2"},
        )
        self.assertEqual(code_rule, 200)
        self.assertEqual(rule["rule_generation"], "RG-2026-v2")
        self.assertEqual(rule["purge_count"], 1)

    def test_invalid_payload_returns_400_and_unknown_route_404(self) -> None:
        code_bad, err = _http_json(self._url("/radio/rank/align"), method="POST", body={"tasks": "bad"})
        self.assertEqual(code_bad, 400)
        self.assertIn("error", err)

        code_404, _ = _http_json(self._url("/does/not/exist"))
        self.assertEqual(code_404, 404)

    def test_cli_demo_and_fault_replay_output_valid_json(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc1 = run_cli(["demo"])
        self.assertEqual(rc1, 0)
        demo_data = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_data["five_state_parity"]["all_modes_equivalent"])

        buf_fault = io.StringIO()
        with redirect_stdout(buf_fault):
            rc2 = run_cli(["fault-replay"])
        self.assertEqual(rc2, 0)
        fault_data = json.loads(buf_fault.getvalue())
        self.assertTrue(fault_data["idempotent_replay_flag"])
        self.assertGreaterEqual(fault_data["first_commit"]["quarantined_candidates"], 2)

    def test_cli_bench_outputs_throughput_p95_and_peak_kb(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["bench", "--candidates", "120", "--batch-size", "20"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["candidate_count"], 120)
        self.assertIn("throughput_candidates_per_sec", data)
        self.assertIn("p95_ms", data)
        self.assertIn("peak_kb", data)


if __name__ == "__main__":
    unittest.main()
