"""RFI outlier detection, station shard isolation, and rare mmWave preservation."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from feedhorn_pol_rnk.band_encoder.contracts import EncodedFeedVector

from .contracts import QuarantineDecision, QuarantinePolicy, QuarantineReport, ShardHealthSummary


def load_quarantine_policy(config_path: Path | None = None) -> QuarantinePolicy:
    path = config_path or (Path(__file__).resolve().parents[3] / "config" / "rfi_bounds.json")
    if not path.is_file():
        return QuarantinePolicy(420.0, 950.0, 2500.0, 14.0, 11.0, 6.0, 2.4, 2.8, 6.0, 6.5, 0.25, 0.65, frozenset({"Q", "W", "D"}), 0.5)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return QuarantinePolicy(
        max_sys_temp_k_standard=float(raw["max_sys_temp_k_standard"]),
        max_sys_temp_k_mmwave=float(raw["max_sys_temp_k_mmwave"]),
        quarantine_sys_temp_k=float(raw["quarantine_sys_temp_k"]),
        min_xpol_db_standard=float(raw["min_xpol_db_standard"]),
        min_xpol_db_mmwave=float(raw["min_xpol_db_mmwave"]),
        quarantine_xpol_db=float(raw["quarantine_xpol_db"]),
        max_vswr_standard=float(raw["max_vswr_standard"]),
        max_vswr_mmwave=float(raw["max_vswr_mmwave"]),
        quarantine_vswr=float(raw["quarantine_vswr"]),
        max_rfi_mad_z=float(raw["max_rfi_mad_z"]),
        downweight_factor=float(raw["downweight_factor"]),
        rare_mmwave_min_weight=float(raw["rare_mmwave_min_weight"]),
        rare_mmwave_bands=frozenset(str(b).upper() for b in raw.get("rare_mmwave_bands", ["Q", "W", "D"])),
        corrupt_shard_ratio_threshold=float(raw["corrupt_shard_ratio_threshold"]),
    )


def _median(sorted_vals: Sequence[float]) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    mid = n // 2
    return sorted_vals[mid] if n % 2 == 1 else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])


def compute_robust_mad_scale(values: Sequence[float]) -> tuple[float, float]:
    clean = sorted(v for v in values if math.isfinite(v))
    if not clean:
        return 0.0, 1.0
    med = _median(clean)
    mad = _median(sorted(abs(v - med) for v in clean))
    return med, max(1.4826 * mad, 1e-6)


def _valid_phys(val: float | None) -> bool:
    return val is not None and math.isfinite(val) and val not in (-999.0, -9999.0, 999999.0)


class RfiQuarantineService:
    """Evaluates physical safety limits, quarantines corrupted shards, and shields mmWave tasks."""

    def __init__(self, policy: QuarantinePolicy | None = None) -> None:
        self._policy = policy or load_quarantine_policy()

    @property
    def policy(self) -> QuarantinePolicy:
        return self._policy

    def _classify_single(self, vec: EncodedFeedVector, tsys_med: float, tsys_scale: float) -> tuple[str, float, str, bool]:
        pol = self._policy
        is_rare = pol.is_rare_band(vec.band_code, vec.is_mmwave_rare)
        base_w = max(0.0, min(1.0, vec.base_weight))
        tsys = vec.sys_temp_k_raw if _valid_phys(vec.sys_temp_k_raw) else None
        xpol = vec.xpol_db_raw if _valid_phys(vec.xpol_db_raw) else None
        vswr = vec.vswr_raw if _valid_phys(vec.vswr_raw) else None

        hard = []
        if tsys is not None and (tsys <= 0.0 or tsys >= pol.quarantine_sys_temp_k):
            hard.append(f"tsys_burst={tsys:.1f}K")
        if xpol is not None and xpol < pol.quarantine_xpol_db:
            hard.append(f"xpol_collapse={xpol:.1f}dB")
        if vswr is not None and (vswr < 1.0 or vswr >= pol.quarantine_vswr):
            hard.append(f"vswr_fault={vswr:.2f}")
        if hard:
            return "QUARANTINED", 0.0, ";".join(hard), is_rare

        soft = []
        tsys_cap = pol.max_sys_temp_k_mmwave if is_rare else pol.max_sys_temp_k_standard
        xpol_min = pol.min_xpol_db_mmwave if is_rare else pol.min_xpol_db_standard
        vswr_cap = pol.max_vswr_mmwave if is_rare else pol.max_vswr_standard
        if tsys is not None and tsys > tsys_cap:
            soft.append(f"elevated_tsys={tsys:.1f}K")
        if xpol is not None and xpol < xpol_min:
            soft.append(f"low_xpol={xpol:.1f}dB")
        if vswr is not None and vswr > vswr_cap:
            soft.append(f"elevated_vswr={vswr:.2f}")

        if tsys is not None and tsys_scale > 0.0:
            mad_z = (tsys - tsys_med) / tsys_scale
            if mad_z > pol.max_rfi_mad_z:
                if is_rare and tsys <= pol.max_sys_temp_k_mmwave:
                    return "RARE_PRESERVED", min(1.0, max(base_w, pol.rare_mmwave_min_weight)), f"mmwave_preserved(tsys={tsys:.1f}K)", True
                soft.append(f"rfi_mad_z={mad_z:.1f}")

        if soft:
            if is_rare:
                return "RARE_PRESERVED", min(1.0, max(base_w * pol.downweight_factor, pol.rare_mmwave_min_weight * 0.8)), "mmwave_soft:" + ";".join(soft), True
            return "DOWNWEIGHTED", base_w * pol.downweight_factor, ";".join(soft), False
        if is_rare:
            return "RARE_PRESERVED", min(1.0, max(base_w, pol.rare_mmwave_min_weight)), "mmwave_priority", True
        return "CLEAN", base_w, "nominal", False

    def evaluate_batch(self, encoded_vectors: Sequence[EncodedFeedVector]) -> QuarantineReport:
        std_tsys = [
            float(v.sys_temp_k_raw) for v in encoded_vectors
            if _valid_phys(v.sys_temp_k_raw) and not self._policy.is_rare_band(v.band_code, v.is_mmwave_rare)
        ] or [float(v.sys_temp_k_raw) for v in encoded_vectors if _valid_phys(v.sys_temp_k_raw)]
        tsys_med, tsys_scale = compute_robust_mad_scale(std_tsys)

        prelim, shard_tot, shard_bad = [], {}, {}
        for vec in encoded_vectors:
            status, eff_w, reason, is_rare = self._classify_single(vec, tsys_med, tsys_scale)
            prelim.append((vec, status, eff_w, reason, is_rare))
            shard_tot[vec.shard_id] = shard_tot.get(vec.shard_id, 0) + 1
            if status == "QUARANTINED":
                shard_bad[vec.shard_id] = shard_bad.get(vec.shard_id, 0) + 1

        bad_shards, summaries = set(), []
        for sid in sorted(shard_tot):
            tot, bad = shard_tot[sid], shard_bad.get(sid, 0)
            ratio = bad / tot if tot else 0.0
            is_bad = tot >= 2 and ratio >= self._policy.corrupt_shard_ratio_threshold
            if is_bad:
                bad_shards.add(sid)
            summaries.append(ShardHealthSummary(sid, tot, bad, round(ratio, 6), is_bad))

        decisions, weight_map = [], {}
        counts = {"QUARANTINED": 0, "DOWNWEIGHTED": 0, "RARE_PRESERVED": 0, "CLEAN": 0}
        for vec, status, eff_w, reason, is_rare in prelim:
            if vec.shard_id in bad_shards and not is_rare:
                status, eff_w, reason = "QUARANTINED", 0.0, f"corrupt_shard({vec.shard_id}):{reason}"
            eff_w = max(0.0, min(1.0, eff_w))
            weight_map[vec.candidate_id] = eff_w
            counts[status] += 1
            decisions.append(QuarantineDecision(vec.candidate_id, vec.task_id, vec.shard_id, status, vec.base_weight, eff_w, reason, is_rare))

        return QuarantineReport(
            tuple(decisions), weight_map, tuple(summaries),
            counts["QUARANTINED"], counts["DOWNWEIGHTED"], counts["RARE_PRESERVED"], counts["CLEAN"],
        )
