"""End-to-end orchestration pipeline for feedhorn polarization alignment and ranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Mapping, Sequence

from .array_ledger.contracts import BatchCommitReceipt, ShardRetractReceipt
from .array_ledger.service import ArrayLedgerService
from .band_encoder.service import BandEncoderService
from .beam_reduce.service import BeamReduceService
from .dish_catalog.contracts import FeedCandidate, ObservationTask, build_task_index
from .dish_catalog.service import DishCatalogService
from .gain_parity.contracts import BenchmarkMetrics
from .gain_parity.service import GainParityService, generate_synthetic_array_workload
from .pol_ranker.contracts import RankerConfig, RankerStateSnapshot
from .pol_ranker.service import PolRankerService
from .rfi_quarantine.service import RfiQuarantineService


@dataclass(frozen=True)
class AlignmentExecutionResult:
    batch_id: str
    commit_key: str
    rule_generation: str
    encoder_version: str
    mode: str
    active_candidates: int
    masked_padding: int
    clipped_window: int
    quarantined_candidates: int
    rare_preserved_candidates: int
    moment_digest: str
    step_count: int
    ledger_version: int
    idempotent_replay: bool
    ndcg_at_5: float
    rankings_by_task: dict[str, list[dict[str, object]]]

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id, "commit_key": self.commit_key,
            "rule_generation": self.rule_generation, "encoder_version": self.encoder_version,
            "mode": self.mode, "active_candidates": self.active_candidates,
            "masked_padding": self.masked_padding, "clipped_window": self.clipped_window,
            "quarantined_candidates": self.quarantined_candidates,
            "rare_preserved_candidates": self.rare_preserved_candidates,
            "moment_digest": self.moment_digest, "step_count": self.step_count,
            "ledger_version": self.ledger_version, "idempotent_replay": self.idempotent_replay,
            "ndcg_at_5": round(self.ndcg_at_5, 6), "rankings_by_task": self.rankings_by_task,
        }


class ArrayRankingPipeline:
    """Coordinates catalog ingestion, encoding, RFI screening, reduction, ranking, and ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        rule_generation: str = "RG-2026-v1",
        ranker_config: RankerConfig | None = None,
    ) -> None:
        self.catalog = DishCatalogService()
        self.encoder = BandEncoderService()
        self.quarantine = RfiQuarantineService()
        self.reducer = BeamReduceService()
        self.ranker = PolRankerService(rule_generation, self.encoder.encoder_version, config=ranker_config)
        self.ledger = ArrayLedgerService(db_path=db_path)
        self.parity = GainParityService(self.catalog, self.encoder, self.quarantine, self.reducer)
        self._sync_ranker_from_ledger()

    def _sync_ranker_from_ledger(self) -> None:
        active = self.ledger.get_active_rule()
        if active is None:
            self.ledger.register_rule_generation(self.ranker.snapshot(), activate=True)
            return
        self.ranker.restore_snapshot(
            RankerStateSnapshot(
                active.rule_gen, active.encoder_version, active.weights,
                active.bias, max(0, active.version_num - 1), self.ranker.snapshot().purge_count,
            )
        )

    def close(self) -> None:
        self.ledger.close()

    def switch_rule_generation(
        self,
        new_rule_generation: str,
        reset_weights: Sequence[Decimal | float | str] | None = None,
        reset_bias: Decimal | float | str | None = None,
    ) -> dict[str, object]:
        snap = self.ranker.switch_rule_generation(
            new_rule_generation, self.encoder.encoder_version, reset_weights, reset_bias
        )
        rec = self.ledger.register_rule_generation(snap, activate=True)
        return {
            "rule_generation": rec.rule_gen, "encoder_version": rec.encoder_version,
            "version_num": rec.version_num, "weights": [str(w) for w in rec.weights],
            "bias": str(rec.bias), "purge_count": snap.purge_count, "active": rec.active,
        }

    def align_and_commit(
        self,
        tasks: Sequence[ObservationTask],
        candidates: Sequence[FeedCandidate],
        batch_id: str,
        commit_key: str,
        batch_size: int = 8,
        mode: str = "micro_batch",
    ) -> AlignmentExecutionResult:
        active_rule = self.ledger.get_active_rule() or self.ledger.register_rule_generation(self.ranker.snapshot(), True)
        task_map = build_task_index(tasks)
        plan = self.catalog.prepare_batch(tasks, candidates, batch_size=batch_size, mode=mode)
        scale_state = self.encoder.fit_scale_state(task_map, plan.canonical_order)
        encoded = self.encoder.encode_candidates(task_map, plan.canonical_order, scale_state)
        q_report = self.quarantine.evaluate_batch(encoded)
        enc_map = {v.candidate_id: v for v in encoded}
        pre_rankings = self.ranker.score_and_rank(encoded, effective_weights=q_report.weight_map)

        summaries = []
        for s_key, raw_slice in zip(plan.slice_keys, plan.slices):
            vecs = [enc_map[c.candidate_id] for c in raw_slice if c.candidate_id in enc_map]
            summaries.append(self.reducer.summarize_shard(vecs, weights_by_id=q_report, shard_key=s_key))
            self.ranker.accumulate_microbatch(vecs, q_report.weight_map, s_key, active_rule.rule_gen)

        moments = self.reducer.finalize_moments(summaries)
        before_snap = self.ranker.snapshot()
        update_receipt = self.ranker.apply_accumulated_step()
        shard_ids = sorted({c.shard_id for c in plan.canonical_order})
        payload_fp = f"{moments.canonical_digest}:{mode}:{plan.audit.valid_count}"
        replay_payload = {
            "mode": mode, "batch_size": batch_size,
            "tasks": [asdict(t) for t in tasks],
            "candidates": [asdict(c) for c in plan.canonical_order],
        }

        try:
            commit_receipt: BatchCommitReceipt = self.ledger.commit_batch_update(
                commit_key, batch_id, active_rule.rule_gen, active_rule.version_num,
                update_receipt.weights_after, update_receipt.bias_after,
                shard_ids, plan.audit.valid_count, payload_fingerprint=payload_fp,
                replay_payload=replay_payload,
            )
        except Exception:
            self.ranker.restore_snapshot(before_snap)
            raise

        if commit_receipt.idempotent_replay:
            self._sync_ranker_from_ledger()

        post_rankings = self.ranker.score_and_rank(encoded, effective_weights=q_report.weight_map)
        rel_map = {c.candidate_id: c.relevance_grade for c in plan.canonical_order}
        reconcile = self.parity.reconcile_rankings(pre_rankings, post_rankings, rel_map, cutoff_k=5)
        serialized = {tid: [r.to_dict() for r in rows] for tid, rows in post_rankings.items()}
        return AlignmentExecutionResult(
            batch_id, commit_receipt.commit_key, commit_receipt.rule_gen, self.encoder.encoder_version,
            mode, plan.audit.valid_count, plan.audit.masked_padding_count,
            plan.audit.clipped_early_count + plan.audit.clipped_future_count,
            q_report.quarantined_count, q_report.rare_preserved_count, moments.canonical_digest,
            self.ranker.snapshot().step_count, commit_receipt.version_num,
            commit_receipt.idempotent_replay, reconcile.ndcg_at_k, serialized,
        )

    def _compute_step(
        self,
        tasks: Sequence[ObservationTask],
        candidates: Sequence[FeedCandidate],
        batch_size: int,
        mode: str,
        rule_gen: str,
    ) -> tuple[tuple[Decimal, ...], Decimal]:
        """Run one batch through encode/RFI/reduce/rank and return the stepped weights."""
        task_map = build_task_index(tasks)
        plan = self.catalog.prepare_batch(tasks, candidates, batch_size=batch_size, mode=mode)
        scale_state = self.encoder.fit_scale_state(task_map, plan.canonical_order)
        encoded = self.encoder.encode_candidates(task_map, plan.canonical_order, scale_state)
        q_report = self.quarantine.evaluate_batch(encoded)
        enc_map = {v.candidate_id: v for v in encoded}
        for s_key, raw_slice in zip(plan.slice_keys, plan.slices):
            vecs = [enc_map[c.candidate_id] for c in raw_slice if c.candidate_id in enc_map]
            self.ranker.accumulate_microbatch(vecs, q_report.weight_map, s_key, rule_gen)
        receipt = self.ranker.apply_accumulated_step()
        return receipt.weights_after, receipt.bias_after

    def _replay_generation(self, rule_gen: str) -> int:
        """Rebuild a generation's later clean batches from their recorded payloads.

        Returns the number of replayed batches, or 0 when exact replay is not
        possible (legacy rows without payloads). State is recomputed from the
        generation origin so the result matches a run that never saw the shard.
        """
        if not self.ledger.generation_fully_replayable(rule_gen):
            return 0
        payloads = self.ledger.replayable_commits(rule_gen)
        origin = self.ledger.generation_origin(rule_gen)
        if origin is None or not payloads:
            return 0
        saved = self.ranker.snapshot()
        try:
            origin_w, origin_b = origin
            self.ranker.restore_snapshot(
                RankerStateSnapshot(rule_gen, saved.encoder_version, origin_w, origin_b, 0, saved.purge_count)
            )
            for commit_key, payload in payloads:
                replay_tasks, replay_candidates = parse_tasks_and_candidates(payload)
                new_w, new_b = self._compute_step(
                    replay_tasks, replay_candidates,
                    int(payload.get("batch_size", 8)), str(payload.get("mode", "micro_batch")), rule_gen,
                )
                self.ledger.publish_replay(commit_key, new_w, new_b)
        finally:
            self.ranker.restore_snapshot(saved)
        return len(payloads)

    def retract_shard(self, shard_id: str, reason: str = "late_faulty_shard") -> ShardRetractReceipt:
        receipt = self.ledger.retract_shard(shard_id=shard_id, reason=reason)
        if receipt.restored_rule_gen is None:
            return receipt
        # Recompute every generation the withdrawn shard touched, so no
        # generation is left on analytically-rebased (approximate) state.
        for rule_gen, _cp_id, _ver in receipt.restored_generations:
            self._replay_generation(rule_gen)
        self._sync_ranker_from_ledger()
        active = self.ledger.get_active_rule()
        if active is None or active.rule_gen != receipt.restored_rule_gen:
            return receipt
        # Report the version actually published after exact replay.
        cps = self.ledger.list_checkpoints(active.rule_gen)
        final_cp = max((c for c in cps if c.version_num == active.version_num), key=lambda c: c.checkpoint_id)
        return ShardRetractReceipt(
            receipt.shard_id, receipt.reason, receipt.retracted_commits,
            final_cp.checkpoint_id, active.version_num, active.rule_gen,
            receipt.restored_generations,
        )

    def ledger_overview(self, limit: int = 10) -> dict[str, object]:
        ov = self.ledger.overview(limit=limit)
        active = None if ov.active_rule is None else {
            "rule_gen": ov.active_rule.rule_gen, "encoder_version": ov.active_rule.encoder_version,
            "version_num": ov.active_rule.version_num, "weights": [str(w) for w in ov.active_rule.weights],
            "bias": str(ov.active_rule.bias), "active": ov.active_rule.active,
        }
        return {
            "active_rule": active, "total_commits": ov.total_commits,
            "active_commits": ov.active_commits, "retracted_commits": ov.retracted_commits,
            "total_checkpoints": ov.total_checkpoints, "recent_commits": list(ov.recent_commits),
        }

    def run_demo_scenario(self) -> dict[str, object]:
        tasks, candidates = generate_synthetic_array_workload(candidate_count=48, seed=1417)
        padded = self.catalog.build_padded_twin(candidates, pad_slots=4)
        parity_report = self.parity.verify_five_state_parity(tasks, padded, micro_batch_size=5)
        align_res = self.align_and_commit(tasks, padded, "demo-batch-001", "demo-commit-001", batch_size=5)
        return {"alignment": align_res.to_dict(), "five_state_parity": parity_report.to_dict()}

    def run_fault_replay(self) -> dict[str, object]:
        tasks, base_cands = generate_synthetic_array_workload(candidate_count=30, seed=2611)
        t0, rare_t = tasks[0], next(t for t in tasks if t.is_mmwave_rare)
        faulty = list(base_cands) + [
            FeedCandidate("CAND-FUTURE-LEAK", t0.task_id, "ANT-09", "FH-L-99", t0.target_freq_ghz, 0.4, 35.0, 24.0, 1.1, 0.8, 47.0, t0.pol_mode, t0.window_end_mjd + 0.5, shard_id="subarray-01"),
            FeedCandidate("CAND-RFI-BURST-1", t0.task_id, "ANT-08", "FH-L-81", t0.target_freq_ghz, 0.35, 3.2, 6400.0, 9.5, 0.6, 1e120, t0.pol_mode, t0.window_start_mjd + 0.2, shard_id="subarray-corrupt"),
            FeedCandidate("CAND-RFI-BURST-2", t0.task_id, "ANT-08", "FH-L-82", t0.target_freq_ghz, 0.35, -999.0, 7800.0, 8.2, 1e-120, 41.0, t0.pol_mode, t0.window_start_mjd + 0.3, shard_id="subarray-corrupt"),
            FeedCandidate("CAND-MMWAVE-RARE", rare_t.task_id, "ANT-03", "FH-W-77", rare_t.target_freq_ghz, 8.5, 22.5, 540.0, 1.45, 0.62, 46.5, rare_t.pol_mode, rare_t.window_start_mjd + 0.4, relevance_grade=1.0, shard_id="subarray-mmwave"),
        ]
        first = self.align_and_commit(tasks, faulty, "fault-replay-batch-1", "fault-replay-commit-1", batch_size=6)
        replay = self.align_and_commit(tasks, faulty, "fault-replay-batch-1", "fault-replay-commit-1", batch_size=6)
        retract = self.retract_shard("subarray-corrupt", reason="rfi_burst_detected")
        return {
            "first_commit": {
                "active_candidates": first.active_candidates, "clipped_window": first.clipped_window,
                "quarantined_candidates": first.quarantined_candidates,
                "rare_preserved_candidates": first.rare_preserved_candidates, "ledger_version": first.ledger_version,
            },
            "idempotent_replay_flag": replay.idempotent_replay,
            "retract_receipt": {
                "shard_id": retract.shard_id, "retracted_commits": list(retract.retracted_commits),
                "restored_checkpoint_id": retract.restored_checkpoint_id,
                "restored_version_num": retract.restored_version_num,
            },
        }

    def run_benchmark(self, candidate_count: int = 600, batch_size: int = 32) -> BenchmarkMetrics:
        return self.parity.run_benchmark(candidate_count=candidate_count, batch_size=batch_size)


def parse_tasks_and_candidates(payload: Mapping[str, object]) -> tuple[tuple[ObservationTask, ...], tuple[FeedCandidate, ...]]:
    raw_tasks, raw_cands = payload.get("tasks"), payload.get("candidates")
    if not isinstance(raw_tasks, list) or not isinstance(raw_cands, list):
        raise ValueError("payload must include list fields 'tasks' and 'candidates'")
    tasks = tuple(
        ObservationTask(
            str(it["task_id"]), str(it["band_code"]), float(it["target_freq_ghz"]), str(it["pol_mode"]),
            float(it["window_start_mjd"]), float(it["window_end_mjd"]),
            bool(it.get("is_mmwave_rare", False)), str(it.get("epoch_gen", "RG-2026-v1")),
        )
        for it in raw_tasks if isinstance(it, Mapping)
    )
    candidates = tuple(FeedCandidate.from_mapping(e) for e in raw_cands if isinstance(e, Mapping))
    return tasks, candidates
