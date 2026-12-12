"""Unit tests for band_encoder feature extraction, sentinel isolation, and extreme scales."""

from __future__ import annotations

import math
import unittest

from feedhorn_pol_rnk.band_encoder import (
    BandEncoderService,
    BandProfileRegistry,
    EncoderScaleState,
    FEATURE_NAMES,
    compress_extreme_scalar,
    is_missing_or_sentinel,
    load_band_registry,
)
from feedhorn_pol_rnk.dish_catalog import FeedCandidate, ObservationTask


def _make_task(band: str = "X", freq: float = 10.0, pol: str = "LP_HV") -> ObservationTask:
    return ObservationTask(
        task_id="OBS-X-01",
        band_code=band,
        target_freq_ghz=freq,
        pol_mode=pol,
        window_start_mjd=60600.0,
        window_end_mjd=60601.0,
    )


def _make_cand(cid: str, **overrides: object) -> FeedCandidate:
    base = {
        "candidate_id": cid,
        "task_id": "OBS-X-01",
        "station_code": "ANT-01",
        "horn_id": "FH-X-01",
        "center_freq_ghz": 10.05,
        "bandwidth_ghz": 1.5,
        "xpol_db": 33.0,
        "sys_temp_k": 40.0,
        "vswr": 1.18,
        "aperture_eff": 0.70,
        "gain_dbi": 45.0,
        "pol_mode": "LP_HV",
        "obs_mjd": 60600.4,
    }
    base.update(overrides)
    return FeedCandidate.from_mapping(base)


class TestBandEncoder(unittest.TestCase):
    def test_load_registry_reads_config_bands(self) -> None:
        reg = load_band_registry()
        self.assertEqual(reg.encoder_version, "band-enc-2026.11")
        self.assertIn("Ka", reg.bands)
        self.assertIn("W", reg.bands)
        self.assertAlmostEqual(reg.get_band("L").nominal_freq_ghz, 1.42)

    def test_missing_and_sentinel_values_are_isolated_before_scaling(self) -> None:
        svc = BandEncoderService()
        task = _make_task()
        tmap = {task.task_id: task}
        cands = [
            _make_cand("C-1", xpol_db=32.0, gain_dbi=44.0),
            _make_cand("C-2", xpol_db=36.0, gain_dbi=48.0),
            _make_cand("C-SENT", xpol_db=-999.0, sys_temp_k=None, vswr=float("nan"), gain_dbi=999999.0),
        ]
        state = svc.fit_scale_state(tmap, cands)
        # xpol_margin_db for C-1 and C-2 are (32-31)=1.0 and (36-31)=5.0 -> mean must be 3.0, unpolluted by -999
        self.assertAlmostEqual(state.means[1], 3.0, places=6)
        encoded = svc.encode_candidates(tmap, cands, state)
        sent_vec = next(v for v in encoded if v.candidate_id == "C-SENT")
        self.assertGreaterEqual(sent_vec.sentinel_hits, 4)
        self.assertFalse(sent_vec.valid_mask[1])
        self.assertEqual(sent_vec.scaled_features[1], 0.0)
        self.assertTrue(all(math.isfinite(x) for x in sent_vec.scaled_features))

    def test_extreme_magnitudes_1e120_and_1e_minus_120_remain_finite(self) -> None:
        svc = BandEncoderService()
        task = _make_task()
        tmap = {task.task_id: task}
        cands = [
            _make_cand("C-HUGE", gain_dbi=1e120, center_freq_ghz=1e120),
            _make_cand("C-TINY", gain_dbi=1e-120, aperture_eff=1e-120),
            _make_cand("C-NEG-HUGE", gain_dbi=-1e120, xpol_db=-1e120),
        ]
        state = svc.fit_scale_state(tmap, cands)
        encoded = svc.encode_candidates(tmap, cands, state)
        for vec in encoded:
            self.assertGreater(vec.extreme_clamped_hits, 0)
            self.assertTrue(all(math.isfinite(x) for x in vec.raw_features))
            self.assertTrue(all(math.isfinite(x) for x in vec.scaled_features))
        comp_pos, hit_pos = compress_extreme_scalar(1e120)
        comp_tiny, hit_tiny = compress_extreme_scalar(1e-120)
        self.assertTrue(hit_pos and math.isfinite(comp_pos) and comp_pos > 0.0)
        self.assertTrue(hit_tiny and comp_tiny == 1e-30)

    def test_zero_variance_column_avoids_division_by_zero(self) -> None:
        svc = BandEncoderService()
        task = _make_task()
        tmap = {task.task_id: task}
        cands = [
            _make_cand("C-1", gain_dbi=45.0, pol_mode="LP_HV"),
            _make_cand("C-2", gain_dbi=45.0, pol_mode="LP_HV"),
            _make_cand("C-3", gain_dbi=45.0, pol_mode="LP_HV"),
        ]
        state = svc.fit_scale_state(tmap, cands)
        self.assertTrue(state.zero_var_flags[4])
        self.assertTrue(state.zero_var_flags[5])
        encoded = svc.encode_candidates(tmap, cands, state)
        for vec in encoded:
            self.assertEqual(vec.scaled_features[4], 0.0)
            self.assertEqual(vec.scaled_features[5], 0.0)

    def test_version_mismatch_between_state_and_encoder_is_rejected(self) -> None:
        svc = BandEncoderService()
        task = _make_task()
        stale_state = EncoderScaleState(
            encoder_version="band-enc-legacy-v0",
            feature_names=FEATURE_NAMES,
            means=(0.0,) * 6,
            stds=(1.0,) * 6,
            zero_var_flags=(False,) * 6,
            calibration_count=10,
        )
        with self.assertRaises(ValueError):
            svc.encode_candidates({task.task_id: task}, [_make_cand("C-1")], stale_state)

    def test_sentinel_helper_handles_none_nan_inf_and_markers(self) -> None:
        self.assertTrue(is_missing_or_sentinel(None))
        self.assertTrue(is_missing_or_sentinel(float("nan")))
        self.assertTrue(is_missing_or_sentinel(float("inf")))
        self.assertTrue(is_missing_or_sentinel(-999.0))
        self.assertFalse(is_missing_or_sentinel(32.5))
        reg = BandProfileRegistry("v-custom", (-999.0,), 1e6, {})
        self.assertEqual(reg.get_band("UNKNOWN").band_code, "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
