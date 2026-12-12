"""Ranking reconciliation, five-state batch parity verification, and O(N) benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Mapping, Sequence

from feedhorn_pol_rnk.band_encoder.service import BandEncoderService
from feedhorn_pol_rnk.beam_reduce.service import BeamReduceService
from feedhorn_pol_rnk.dish_catalog.contracts import FeedCandidate, ObservationTask, build_task_index
from feedhorn_pol_rnk.dish_catalog.service import DishCatalogService
from feedhorn_pol_rnk.pol_ranker.contracts import RankedFeedCandidate, RankerConfig
from feedhorn_pol_rnk.pol_ranker.service import PolRankerService
from feedhorn_pol_rnk.rfi_quarantine.service import RfiQuarantineService

from .contracts import BenchmarkMetrics, FiveStateParityReport, ModeExecutionDigest, RankingParityReport


def compute_ndcg_at_k(ranked_ids: Sequence[str], relevance_by_id: Mapping[str, float], k: int = 5) -> float:
    if not ranked_ids or k <= 0:
        return 1.0
    dcg = sum(
        ((2.0 ** max(0.0, relevance_by_id.get(cid, 0.0))) - 1.0) / math.log2(i + 1.0)
        for i, cid in enumerate(ranked_ids[:k], start=1)
    )
    ideal = sorted((max(0.0, relevance_by_id.get(cid, 0.0)) for cid in ranked_ids), reverse=True)[:k]
    idcg = sum(((2.0**rel) - 1.0) / math.log2(i + 1.0) for i, rel in enumerate(ideal, start=1))
    return 1.0 if idcg <= 0.0 else min(1.0, dcg / idcg)


def compute_kendall_concordance(order_a: Sequence[str], order_b: Sequence[str]) -> float:
    if len(order_a) < 2:
        return 1.0
    pos_b = {item: idx for idx, item in enumerate(order_b)}
    conc = disc = 0
    for i, a_i in enumerate(order_a):
        if a_i not in pos_b:
            continue
        bi = pos_b[a_i]
        for a_j in order_a[i + 1 :]:
            if a_j not in pos_b:
                continue
            if bi < pos_b[a_j]:
                conc += 1
            elif bi > pos_b[a_j]:
                disc += 1
    return 1.0 if (conc + disc) == 0 else (conc - disc) / (conc + disc)


def generate_synthetic_array_workload(
    candidate_count: int = 240,
    seed: int = 1417,
) -> tuple[tuple[ObservationTask, ...], tuple[FeedCandidate, ...]]:
    rng = random.Random(seed)
    bands = [
        ("L", 1.42, 0.35, 30.0, 29.0, False), ("C", 6.0, 1.20, 38.0, 31.0, False),
        ("X", 10.2, 1.60, 44.0, 32.0, False), ("Ka", 32.5, 4.00, 88.0, 29.5, False),
        ("W", 92.0, 8.50, 245.0, 25.0, True),
    ]
    pol_modes = ("LP_HV", "CP_LR", "DUAL_STOKES")
    num_tasks = max(4, min(40, candidate_count // 6))
    tasks = [
        ObservationTask(
            f"OBS-{i:04d}", bands[i % len(bands)][0], bands[i % len(bands)][1],
            pol_modes[i % 3], 60600.0, 60601.0, is_mmwave_rare=bands[i % len(bands)][5],
        )
        for i in range(num_tasks)
    ]
    band_map = {b[0]: b for b in bands}
    candidates: list[FeedCandidate] = []
    for c_idx in range(candidate_count):
        task = tasks[c_idx % num_tasks]
        _, nom_f, nom_bw, nom_tsys, nom_xpol, _ = band_map[task.band_code]
        jitter = rng.uniform(-0.08 * nom_bw, 0.08 * nom_bw)
        pol_pick = task.pol_mode if rng.random() > 0.22 else pol_modes[(c_idx + 1) % 3]
        rel = 1.0 if (abs(jitter) < 0.04 * nom_bw and pol_pick == task.pol_mode) else 0.25
        candidates.append(
            FeedCandidate(
                candidate_id=f"CAND-{c_idx:06d}", task_id=task.task_id,
                station_code=f"ANT-{(c_idx % 8) + 1:02d}",
                horn_id=f"FH-{task.band_code}-{(c_idx % 12) + 1:02d}",
                center_freq_ghz=round(nom_f + jitter, 6), bandwidth_ghz=nom_bw,
                xpol_db=round(nom_xpol + rng.uniform(-3.0, 4.5), 4),
                sys_temp_k=round(max(12.0, nom_tsys + rng.uniform(-6.0, 18.0)), 4),
                vswr=round(1.12 + rng.uniform(0.0, 0.45), 4),
                aperture_eff=round(0.58 + rng.uniform(0.0, 0.22), 4),
                gain_dbi=round(42.0 + rng.uniform(-2.5, 5.0), 4),
                pol_mode=pol_pick, obs_mjd=60600.25 + (c_idx % 100) * 0.005,
                weight=1.0, is_padding=False, relevance_grade=rel,
                shard_id=f"subarray-{(c_idx % 4) + 1:02d}",
            )
        )
    return tuple(tasks), tuple(candidates)


class GainParityService:
    """Verifies pre/post-batch ranking concordance, five-state invariance, and latency/memory."""

    def __init__(
        self,
        catalog: DishCatalogService | None = None,
        encoder: BandEncoderService | None = None,
        quarantine: RfiQuarantineService | None = None,
        reducer: BeamReduceService | None = None,
    ) -> None:
        self._catalog = catalog or DishCatalogService()
        self._encoder = encoder or BandEncoderService()
        self._quarantine = quarantine or RfiQuarantineService()
        self._reducer = reducer or BeamReduceService()

    def reconcile_rankings(
        self,
        baseline: Mapping[str, Sequence[RankedFeedCandidate]],
        candidate: Mapping[str, Sequence[RankedFeedCandidate]],
        relevance_by_id: Mapping[str, float],
        cutoff_k: int = 5,
    ) -> RankingParityReport:
        task_ids = sorted(set(baseline) | set(candidate))
        if not task_ids:
            return RankingParityReport(0, 1.0, 1.0, Decimal(0), True, ())
        ndcgs, taus, mismatched, max_res = [], [], [], Decimal(0)
        for tid in task_ids:
            b_rows, c_rows = baseline.get(tid, ()), candidate.get(tid, ())
            b_ids, c_ids = [r.candidate_id for r in b_rows], [r.candidate_id for r in c_rows]
            ndcgs.append(compute_ndcg_at_k(c_ids, relevance_by_id, cutoff_k))
            taus.append(compute_kendall_concordance(b_ids, c_ids))
            if b_ids != c_ids:
                mismatched.append(tid)
            b_scores = {r.candidate_id: r.score for r in b_rows}
            for row in c_rows:
                max_res = max(max_res, abs(row.score - b_scores.get(row.candidate_id, Decimal(0))))
        return RankingParityReport(
            len(task_ids), sum(ndcgs) / len(ndcgs), sum(taus) / len(taus),
            max_res, len(mismatched) == 0, tuple(mismatched),
        )

    def _execute_mode(
        self,
        mode_name: str,
        tasks: Sequence[ObservationTask],
        candidates: Sequence[FeedCandidate],
        micro_batch_size: int,
        ranker_config: RankerConfig,
    ) -> ModeExecutionDigest:
        task_map = build_task_index(tasks)
        input_seq = list(candidates)
        part_mode = "micro_batch" if mode_name == "shuffled_order" else mode_name
        if mode_name == "shuffled_order":
            random.Random(901417).shuffle(input_seq)

        plan = self._catalog.prepare_batch(tasks, input_seq, batch_size=micro_batch_size, mode=part_mode)
        scale_state = self._encoder.fit_scale_state(task_map, plan.canonical_order)
        encoded = self._encoder.encode_candidates(task_map, plan.canonical_order, scale_state)
        q_report = self._quarantine.evaluate_batch(encoded)
        enc_map = {v.candidate_id: v for v in encoded}

        ranker = PolRankerService("RG-2026-v1", self._encoder.encoder_version, config=ranker_config)
        summaries = []
        for s_key, raw_slice in zip(plan.slice_keys, plan.slices):
            vecs = [enc_map[c.candidate_id] for c in raw_slice if c.candidate_id in enc_map]
            summaries.append(self._reducer.summarize_shard(vecs, weights_by_id=q_report, shard_key=s_key))
            ranker.accumulate_microbatch(vecs, effective_weights=q_report.weight_map, shard_key=s_key)

        moments = self._reducer.finalize_moments(summaries)
        receipt = ranker.apply_accumulated_step()
        ranked = ranker.score_and_rank(encoded, effective_weights=q_report.weight_map)
        top_horns = tuple((tid, tuple(r.candidate_id for r in rows)) for tid, rows in sorted(ranked.items()))
        scores_flat = tuple(sorted((r.candidate_id, r.score) for rows in ranked.values() for r in rows))
        return ModeExecutionDigest(mode_name, len(plan.slices), moments.canonical_digest, receipt.weights_after, receipt.bias_after, top_horns, scores_flat)

    def verify_five_state_parity(
        self,
        tasks: Sequence[ObservationTask],
        candidates: Sequence[FeedCandidate],
        micro_batch_size: int = 3,
        ranker_config: RankerConfig | None = None,
    ) -> FiveStateParityReport:
        cfg = ranker_config or RankerConfig()
        modes = ("single_record", "micro_batch", "full_batch", "shuffled_order", "sharded_merge")
        digests = tuple(self._execute_mode(m, tasks, candidates, micro_batch_size, cfg) for m in modes)
        ref = digests[0]
        max_w = max_b = max_s = Decimal(0)
        moments_ok = order_ok = True
        for d in digests[1:]:
            moments_ok = moments_ok and (d.moment_digest == ref.moment_digest)
            order_ok = order_ok and (d.top_horns_by_task == ref.top_horns_by_task)
            max_b = max(max_b, abs(d.bias_after - ref.bias_after))
            max_w = max(max_w, *(abs(a - b) for a, b in zip(ref.weights_after, d.weights_after)))
            max_s = max(max_s, *(abs(a - b) for (_, a), (_, b) in zip(ref.scores_by_candidate, d.scores_by_candidate)))
        all_ok = moments_ok and order_ok and max_w == 0 and max_b == 0 and max_s == 0
        return FiveStateParityReport(all_ok, modes, max_w, max_b, max_s, moments_ok, order_ok, digests)

    def _run_bench_once(self, candidate_count: int, batch_size: int) -> tuple[float, list[float]]:
        tasks, candidates = generate_synthetic_array_workload(candidate_count=candidate_count, seed=1417)
        task_map = build_task_index(tasks)
        t0 = time.perf_counter()
        plan = self._catalog.prepare_batch(tasks, candidates, batch_size=batch_size, mode="micro_batch")
        scale_state = self._encoder.fit_scale_state(task_map, plan.canonical_order)
        encoded = self._encoder.encode_candidates(task_map, plan.canonical_order, scale_state)
        q_report = self._quarantine.evaluate_batch(encoded)
        enc_map = {v.candidate_id: v for v in encoded}
        ranker = PolRankerService(encoder_version=self._encoder.encoder_version)
        latencies, summaries = [], []
        for s_key, raw_slice in zip(plan.slice_keys, plan.slices):
            bt0 = time.perf_counter()
            vecs = [enc_map[c.candidate_id] for c in raw_slice if c.candidate_id in enc_map]
            summaries.append(self._reducer.summarize_shard(vecs, weights_by_id=q_report, shard_key=s_key))
            ranker.accumulate_microbatch(vecs, effective_weights=q_report.weight_map, shard_key=s_key)
            latencies.append((time.perf_counter() - bt0) * 1000.0)
        self._reducer.finalize_moments(summaries)
        ranker.apply_accumulated_step()
        ranker.score_and_rank(encoded, effective_weights=q_report.weight_map)
        return (time.perf_counter() - t0) * 1000.0, latencies

    def run_benchmark(self, candidate_count: int = 600, batch_size: int = 32) -> BenchmarkMetrics:
        half_ms, _ = self._run_bench_once(max(60, candidate_count // 2), batch_size)
        total_ms, latencies = self._run_bench_once(candidate_count, batch_size)
        tracemalloc.start()
        try:
            self._run_bench_once(candidate_count, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        ordered = sorted(latencies) if latencies else [0.0]
        p50 = ordered[min(len(ordered) - 1, int(0.50 * (len(ordered) - 1)))]
        p95 = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
        return BenchmarkMetrics(
            candidate_count, batch_size, len(latencies), total_ms,
            candidate_count / max(total_ms / 1000.0, 1e-6), p50, p95,
            peak_bytes / 1024.0, total_ms / max(half_ms, 1e-6),
        )
