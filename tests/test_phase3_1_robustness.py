"""Phase 3.1 Reproducibility, Delayed-Label Availability & Ablation Verification Tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PHASE2_DIR = ROOT / "experiments" / "phase2"
PHASE3_DIR = ROOT / "experiments" / "phase3"
PHASE3_1_DIR = ROOT / "experiments" / "phase3_1"
EXP3_1_DATA = ROOT / "data" / "experiments" / "phase3_1"

sys.path.insert(0, str(PHASE2_DIR))
sys.path.insert(0, str(PHASE3_DIR))
sys.path.insert(0, str(PHASE3_1_DIR))

from delayed_label_encoder import compute_delayed_bayesian_entity_rates  # noqa: E402
from feature_pipeline import compute_splits, load_aligned_40k_dataframe  # noqa: E402
from models.architectures import HomoGraphSAGE  # noqa: E402


class TestPhase31Robustness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_aligned_40k_dataframe(ROOT / "data")
        cls.tr_m, cls.va_m, cls.te_m = compute_splits(cls.df, mode="chronological", seed=42)

    def test_1_no_self_label_leakage_delayed(self) -> None:
        tr_idx = np.flatnonzero(self.tr_m)[500]
        for delay in [0.0, 7.0, 30.0]:
            r1 = compute_delayed_bayesian_entity_rates(self.df, "card1", self.tr_m, alpha=15.0, delay_days=delay)
            df_flip = self.df.copy()
            df_flip.loc[tr_idx, "isFraud"] = 1 - int(df_flip.loc[tr_idx, "isFraud"])
            r2 = compute_delayed_bayesian_entity_rates(df_flip, "card1", self.tr_m, alpha=15.0, delay_days=delay)
            self.assertAlmostEqual(float(r1[tr_idx]), float(r2[tr_idx]), places=12)

    def test_2_no_val_test_or_future_label_leakage(self) -> None:
        df_flip = self.df.copy()
        df_flip.loc[self.va_m | self.te_m, "isFraud"] = 1 - df_flip.loc[self.va_m | self.te_m, "isFraud"].astype(int)

        r1 = compute_delayed_bayesian_entity_rates(self.df, "card1", self.tr_m, alpha=15.0, delay_days=30.0)
        r2 = compute_delayed_bayesian_entity_rates(df_flip, "card1", self.tr_m, alpha=15.0, delay_days=30.0)
        np.testing.assert_allclose(r1, r2, atol=1e-12)

    def test_3_exact_delayed_availability_boundary(self) -> None:
        """A fraud at Day 0 must NOT affect Day 29 under 30-day delay, and MUST affect Day 30."""
        day = 86400.0
        syn = pd.DataFrame({
            "TransactionID": [1, 2, 3],
            "TransactionDT": [0.0, 29.0 * day, 30.0 * day],
            "card1": ["C1", "C1", "C1"],
            "isFraud": [1, 0, 0],
        })
        tr_mask = np.array([True, True, True])
        rates = compute_delayed_bayesian_entity_rates(syn, "card1", tr_mask, alpha=15.0, delay_days=30.0)
        # At Day 0 and Day 29, no prior label is available -> fallback 0.035
        self.assertAlmostEqual(float(rates[0]), 0.035, places=10)
        self.assertAlmostEqual(float(rates[1]), 0.035, places=10)
        # At Day 30, Day 0 label (1) IS available -> (1 + 15*1.0) / (1 + 15) = 1.0
        self.assertAlmostEqual(float(rates[2]), 1.0, places=10)

    def test_4_deterministic_delayed_rate_computation(self) -> None:
        r1 = compute_delayed_bayesian_entity_rates(self.df, "DeviceInfo", self.tr_m, alpha=15.0, delay_days=7.0)
        r2 = compute_delayed_bayesian_entity_rates(self.df, "DeviceInfo", self.tr_m, alpha=15.0, delay_days=7.0)
        np.testing.assert_array_equal(r1, r2)

    def test_5_no_nan_or_inf_in_phase3_1_predictions(self) -> None:
        npz_files = list(EXP3_1_DATA.glob("preds_*.npz"))
        self.assertGreaterEqual(len(npz_files), 6)
        for p in npz_files:
            d = np.load(p)
            for k in ["p_val", "p_test"]:
                self.assertFalse(np.isnan(d[k]).any(), f"NaN in {p.name}:{k}")
                self.assertFalse(np.isinf(d[k]).any(), f"Inf in {p.name}:{k}")

    def test_6_graph_ablation_checkpoint_restoration(self) -> None:
        g_te = torch.load(ROOT / "data" / "experiments" / "phase2_1" / "graph_chrono_test.pt", weights_only=False, map_location="cpu")
        pipe_feats = list(
            __import__("feature_pipeline").Phase2TransactionPipeline.load(
                ROOT / "data" / "experiments" / "phase2_1" / "preprocessors_chronological.pkl"
            ).feature_names_
        )
        drop_cols = {"card_fraud_rate_smooth", "address_fraud_rate_smooth", "device_fraud_rate_smooth", "email_domain_fraud_rate_smooth"}
        keep_idx = [i for i, c in enumerate(pipe_feats) if c not in drop_cols]
        x_100 = g_te.x[:, keep_idx]

        model = HomoGraphSAGE(in_channels=100, hidden_channels=64, out_channels=2)
        model.load_state_dict(torch.load(EXP3_1_DATA / "ckpt_trackB_homo_sage_100f.pt", weights_only=True, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            p_te = torch.softmax(model(x_100, g_te.edge_index), dim=1)[g_te.test_mask, 1].numpy()
        saved = np.load(EXP3_1_DATA / "preds_trackB_homo_sage_100f.npz")["p_test"]
        np.testing.assert_allclose(p_te, saved, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
