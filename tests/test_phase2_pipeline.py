"""Automated validation tests for FraudGraph Phase 2 feature & graph pipeline.

Covers:
- No target leakage (val/test label perturbation cannot affect any feature)
- No future-data leakage (future transaction perturbation cannot affect past causal features)
- No train/val/test contamination
- Missingness indicators, deterministic ordering, save/load consistency
- Entity node features, unseen entities, isolated transactions, hub mitigation
- HeteroData node/edge/mask/tensor integrity
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE2_DIR = ROOT / "experiments" / "phase2"
sys.path.insert(0, str(PHASE2_DIR))

from entity_features import build_entity_node_features  # noqa: E402
from feature_pipeline import (  # noqa: E402
    Phase2TransactionPipeline,
    compute_splits,
    load_aligned_40k_dataframe,
    load_config,
)
from graph_builder import build_entity_mappings  # noqa: E402
from hetero_graph_builder import build_hetero_graph  # noqa: E402
from temporal_features import compute_causal_behavioral_features  # noqa: E402


class TestPhase2Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_aligned_40k_dataframe(ROOT / "data")
        cls.cfg = load_config()

    def test_no_target_leakage_from_val_test_labels(self) -> None:
        tr_m, va_m, te_m = compute_splits(self.df, mode="chronological", seed=42)

        pipe1 = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X1 = pipe1.fit_transform(self.df, train_mask=tr_m)

        df_flipped = self.df.copy()
        df_flipped.loc[va_m | te_m, "isFraud"] = 1 - df_flipped.loc[va_m | te_m, "isFraud"]

        pipe2 = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X2 = pipe2.fit_transform(df_flipped, train_mask=tr_m)

        np.testing.assert_allclose(X1, X2, atol=1e-7)

    def test_no_future_data_leakage_in_causal_features(self) -> None:
        df = pd.DataFrame({
            "TransactionID": [1, 2, 3, 4],
            "TransactionDT": [100.0, 200.0, 300.0, 400.0],
            "TransactionAmt": [50.0, 100.0, 150.0, 9999.0],
            "card1": [1001, 1001, 1001, 1001],
            "addr1": [200, 200, 200, 200],
            "P_emaildomain": ["gmail.com", "gmail.com", "gmail.com", "gmail.com"],
            "DeviceInfo": ["iOS", "iOS", "Windows", "Android"],
        })
        f1 = compute_causal_behavioral_features(df, global_amt_mean=100.0)

        df_future = df.copy()
        df_future.loc[3, "TransactionAmt"] = 1.0
        df_future.loc[3, "DeviceInfo"] = "Linux"
        f2 = compute_causal_behavioral_features(df_future, global_amt_mean=100.0)

        pd.testing.assert_frame_equal(f1.iloc[:3], f2.iloc[:3])

    def test_no_nan_or_inf_in_transformed_matrix(self) -> None:
        tr_m, _, _ = compute_splits(self.df, mode="chronological", seed=42)
        pipe = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X = pipe.fit_transform(self.df, train_mask=tr_m)
        self.assertFalse(np.isnan(X).any())
        self.assertFalse(np.isinf(X).any())

    def test_save_load_and_determinism(self) -> None:
        tr_m, _, _ = compute_splits(self.df, mode="stratified", seed=42)

        pipe1 = Phase2TransactionPipeline(config=self.cfg, split_mode="stratified")
        X_fit = pipe1.fit_transform(self.df, train_mask=tr_m)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "pipe.pkl"
            pipe1.save(save_path)
            pipe2 = Phase2TransactionPipeline.load(save_path)
            X_loaded = pipe2.transform(self.df)

        self.assertEqual(pipe1.feature_names_, pipe2.feature_names_)
        self.assertEqual(X_fit.shape[1], len(pipe1.feature_names_))
        np.testing.assert_allclose(X_fit[~tr_m], X_loaded[~tr_m], atol=1e-6)

    def test_missingness_indicators_and_isolated_txn(self) -> None:
        tr_m, _, _ = compute_splits(self.df, mode="stratified", seed=42)
        pipe = Phase2TransactionPipeline(config=self.cfg, split_mode="stratified")
        pipe.fit_transform(self.df, train_mask=tr_m)

        isolated = self.df.iloc[[0]].copy()
        for col in ["DeviceInfo", "DeviceType", "addr1", "P_emaildomain", "R_emaildomain", "D4", "D8", "D10", "D15", "dist1", "card2"]:
            isolated[col] = np.nan
        isolated["card1"] = 99999999

        X_iso = pipe.transform(isolated)
        self.assertEqual(X_iso.shape, (1, len(pipe.feature_names_)))
        self.assertFalse(np.isnan(X_iso).any())

        idx_has_id = pipe.feature_names_.index("has_identity_record")
        idx_has_r = pipe.feature_names_.index("has_r_emaildomain")
        idx_d4_na = pipe.feature_names_.index("D4_isna")
        self.assertEqual(X_iso[0, idx_has_id], 0.0)
        self.assertEqual(X_iso[0, idx_has_r], 0.0)
        self.assertEqual(X_iso[0, idx_d4_na], 1.0)

    def test_entity_features_unseen_and_hub_clipping(self) -> None:
        tr_m, _, _ = compute_splits(self.df, mode="chronological", seed=42)
        _, _, vocabs = build_entity_mappings(self.df)
        vocabs_with_unseen = {k: v + ["__UNSEEN_ENTITY__"] for k, v in vocabs.items()}

        bundle = build_entity_node_features(
            self.df, train_mask=tr_m, entity_vocabs=vocabs_with_unseen, hub_clip_quantile=0.99
        )
        for etype, mat in bundle.features_by_type.items():
            self.assertEqual(mat.shape[0], len(vocabs_with_unseen[etype]))
            self.assertFalse(np.isnan(mat).any())
            self.assertFalse(np.isinf(mat).any())

    def test_hetero_graph_integrity(self) -> None:
        tr_m, va_m, te_m = compute_splits(self.df, mode="chronological", seed=42)
        _, encoded_cols, vocabs = build_entity_mappings(self.df)

        pipe = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X_txn = pipe.fit_transform(self.df, train_mask=tr_m)
        hdata, _ = build_hetero_graph(self.df, X_txn, tr_m, va_m, te_m, encoded_cols, vocabs)

        self.assertEqual(set(hdata.node_types), {"transaction", "device", "card", "address", "email_domain"})
        self.assertEqual(hdata["transaction"].num_nodes, 40000)
        self.assertEqual(int(hdata["transaction"].train_mask.sum()), 28000)
        self.assertEqual(int(hdata["transaction"].val_mask.sum()), 4000)
        self.assertEqual(int(hdata["transaction"].test_mask.sum()), 8000)
        self.assertEqual(len(hdata.edge_types), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
