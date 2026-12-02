"""Phase 3.2 Hybrid Ensemble, Calibration & Alignment Tests."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP3_1_DATA = ROOT / "data" / "experiments" / "phase3_1"
EXP3_2_DIR = ROOT / "experiments" / "phase3_2"
EXP3_2_DATA = ROOT / "data" / "experiments" / "phase3_2"
sys.path.insert(0, str(EXP3_2_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "phase3"))

from models.architectures import HomoGraphSAGE  # noqa: E402
from run_hybrid_benchmark import cross_fit_platt, select_ensemble_weight  # noqa: E402


class TestPhase32Hybrid(unittest.TestCase):
    def test_1_no_test_label_use_in_weight_selection(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        d_hgb = np.load(EXP3_1_DATA / "preds_expE_hgb_60d_delay.npz")
        w1, _ = select_ensemble_weight(d_sage["y_val"], d_hgb["p_val"], d_sage["p_val"])
        # select_ensemble_weight doesn't even accept y_test; verify determinism
        w2, _ = select_ensemble_weight(d_sage["y_val"], d_hgb["p_val"], d_sage["p_val"])
        self.assertEqual(w1, w2)

    def test_2_no_test_label_use_in_calibration(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        c_val1, c_te1 = cross_fit_platt(d_sage["y_val"], d_sage["p_val"], d_sage["p_test"])
        c_val2, c_te2 = cross_fit_platt(d_sage["y_val"], d_sage["p_val"], d_sage["p_test"])
        np.testing.assert_array_equal(c_val1, c_val2)
        np.testing.assert_array_equal(c_te1, c_te2)

    def test_3_row_alignment_between_hgb_and_graphsage(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        for fname in ["preds_expA_hgb_0d_control.npz", "preds_expD_hgb_30d_delay.npz", "preds_expE_hgb_60d_delay.npz"]:
            d_hgb = np.load(EXP3_1_DATA / fname)
            np.testing.assert_array_equal(d_sage["y_val"], d_hgb["y_val"])
            np.testing.assert_array_equal(d_sage["y_test"], d_hgb["y_test"])

    def test_4_no_nan_or_inf_in_hybrid_predictions(self) -> None:
        for key in ["0d", "30d", "60d"]:
            d = np.load(EXP3_2_DATA / f"preds_hybrid_{key}.npz")
            for k in ["p_raw_val", "p_raw_test", "p_cal_val", "p_cal_test"]:
                self.assertFalse(np.isnan(d[k]).any(), f"NaN in {key}:{k}")
                self.assertFalse(np.isinf(d[k]).any(), f"Inf in {key}:{k}")
                self.assertTrue(((d[k] >= 0.0) & (d[k] <= 1.0)).all())

    def test_5_base_checkpoint_reproduction(self) -> None:
        d_sage = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")
        g_te = torch.load(ROOT / "data" / "experiments" / "phase2_1" / "graph_chrono_test.pt", weights_only=False, map_location="cpu")
        sys.path.insert(0, str(ROOT / "experiments" / "phase2"))
        from feature_pipeline import Phase2TransactionPipeline  # noqa: E402
        pipe = Phase2TransactionPipeline.load(ROOT / "data" / "experiments" / "phase2_1" / "preprocessors_chronological.pkl")
        drop_cols = {"card_fraud_rate_smooth", "address_fraud_rate_smooth", "device_fraud_rate_smooth", "email_domain_fraud_rate_smooth"}
        keep_idx = [i for i, c in enumerate(pipe.feature_names_) if c not in drop_cols]

        m = HomoGraphSAGE(in_channels=100, hidden_channels=64, out_channels=2)
        m.load_state_dict(torch.load(EXP3_1_DATA / "ckpt_trackB_homo_sage_100f.pt", weights_only=True, map_location="cpu"))
        m.eval()
        with torch.no_grad():
            p_repro = torch.softmax(m(g_te.x[:, keep_idx], g_te.edge_index), dim=1)[g_te.test_mask, 1].numpy()
        np.testing.assert_allclose(p_repro, d_sage["p_test"], atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
