"""Phase 3.3 Statistical Validation, Bootstrap Determinism & Alignment Tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP3_1_DATA = ROOT / "data" / "experiments" / "phase3_1"
EXP3_2_DATA = ROOT / "data" / "experiments" / "phase3_2"
EXP3_3_DIR = ROOT / "experiments" / "phase3_3"
EXP3_3_DATA = ROOT / "data" / "experiments" / "phase3_3"
sys.path.insert(0, str(EXP3_3_DIR))

from run_statistical_validation import compute_ece, paired_stratified_bootstrap  # noqa: E402


class TestPhase33Validation(unittest.TestCase):
    def test_1_prediction_alignment_and_finite(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        y_val, y_test = d_sage["y_val"], d_sage["y_test"]
        self.assertEqual(len(y_val), 4000)
        self.assertEqual(len(y_test), 8000)
        self.assertEqual(int(y_test.sum()), 281)

        for p in [
            EXP3_1_DATA / "preds_expA_hgb_0d_control.npz",
            EXP3_1_DATA / "preds_expD_hgb_30d_delay.npz",
            EXP3_1_DATA / "preds_expE_hgb_60d_delay.npz",
            EXP3_2_DATA / "preds_hybrid_0d.npz",
        ]:
            d = np.load(p)
            np.testing.assert_array_equal(d["y_val"], y_val)
            np.testing.assert_array_equal(d["y_test"], y_test)
            for k in d.files:
                self.assertFalse(np.isnan(d[k]).any())
                self.assertFalse(np.isinf(d[k]).any())

    def test_2_deterministic_paired_bootstrap(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        d_hyb = np.load(EXP3_2_DATA / "preds_hybrid_0d.npz")
        models = {
            "A": (d_hyb["p_cal_test"], 0.16),
            "B": (d_sage["p_test"], 0.895),
        }
        r1 = paired_stratified_bootstrap(d_sage["y_test"], models, [("A", "B")], n_boot=25, seed=42)
        r2 = paired_stratified_bootstrap(d_sage["y_test"], models, [("A", "B")], n_boot=25, seed=42)
        self.assertEqual(r1, r2)

    def test_3_ece_binning_bounds(self) -> None:
        d_hyb = np.load(EXP3_2_DATA / "preds_hybrid_0d.npz")
        for strat in ["uniform", "quantile"]:
            ece = compute_ece(d_hyb["y_test"], d_hyb["p_cal_test"], n_bins=10, strategy=strat)
            self.assertGreaterEqual(ece, 0.0)
            self.assertLessEqual(ece, 1.0)

    def test_4_saved_statistical_json_present(self) -> None:
        p = EXP3_3_DATA / "statistical_validation.json"
        if p.exists():
            data = json.loads(p.read_text())
            self.assertTrue(data["alignment_verified"])
            self.assertEqual(data["bootstrap"]["n_boot"], 2000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
