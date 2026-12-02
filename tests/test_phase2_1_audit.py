"""Phase 2.1 Rigorous Leakage & Integrity Audit Tests.

Tests all 8 required audit checks:
1. Training-row self-label leakage in entity encodings (LOO & causal)
2. Future-label leakage in chronological entity statistics
3. Future-edge leakage in chronological graph message passing
4. Reverse-edge leakage
5. Strict chronological split boundaries
6. Train-only preprocessing
7. Duplicate feature names and feature dimension consistency
8. Unseen entity and category handling
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PHASE2_DIR = ROOT / "experiments" / "phase2"
PHASE2_1_DATA = ROOT / "data" / "experiments" / "phase2_1"
sys.path.insert(0, str(PHASE2_DIR))

from feature_pipeline import (  # noqa: E402
    Phase2TransactionPipeline,
    compute_splits,
    load_aligned_40k_dataframe,
    load_config,
)
from temporal_features import compute_bayesian_entity_rates  # noqa: E402


class TestPhase21Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_aligned_40k_dataframe(ROOT / "data")
        cls.cfg = load_config()

    def test_1_training_self_label_leakage_excluded(self) -> None:
        """Flipping a training row's own label must NOT change its own smoothed fraud-rate."""
        tr_m, _, _ = compute_splits(self.df, mode="stratified", seed=42)
        tr_indices = np.flatnonzero(tr_m)
        target_row = int(tr_indices[100])

        for causal in [False, True]:
            r1, _, _ = compute_bayesian_entity_rates(
                self.df, "card1", tr_m, alpha=15.0, temporal_causal=causal
            )
            df_flip = self.df.copy()
            df_flip.loc[target_row, "isFraud"] = 1 - int(df_flip.loc[target_row, "isFraud"])
            r2, _, _ = compute_bayesian_entity_rates(
                df_flip, "card1", tr_m, alpha=15.0, temporal_causal=causal
            )
            self.assertAlmostEqual(
                float(r1[target_row]), float(r2[target_row]), places=12,
                msg=f"Self-label leakage detected in temporal_causal={causal}",
            )

    def test_2_no_future_label_leakage_in_chronological_entity_stats(self) -> None:
        """Flipping future training labels must NOT alter earlier training rows' entity rates."""
        tr_m, _, _ = compute_splits(self.df, mode="chronological", seed=42)
        order = np.lexsort((self.df["TransactionID"].to_numpy(), self.df["TransactionDT"].to_numpy()))
        tr_ordered = [idx for idx in order if tr_m[idx]]
        mid = len(tr_ordered) // 2
        earlier_rows = np.array(tr_ordered[:mid])
        future_rows = np.array(tr_ordered[mid:])

        for col in ["card1", "DeviceInfo", "addr1", "P_emaildomain"]:
            r1, _, _ = compute_bayesian_entity_rates(
                self.df, col, tr_m, alpha=15.0, temporal_causal=True
            )
            df_flip = self.df.copy()
            df_flip.loc[future_rows, "isFraud"] = 1 - df_flip.loc[future_rows, "isFraud"].astype(int)
            r2, _, _ = compute_bayesian_entity_rates(
                df_flip, col, tr_m, alpha=15.0, temporal_causal=True
            )
            np.testing.assert_allclose(r1[earlier_rows], r2[earlier_rows], atol=1e-12)

    def test_3_and_4_no_future_or_reverse_edge_leakage(self) -> None:
        """Chronological train graph must have 0 val/test edges; val graph must have 0 test edges."""
        h_train = torch.load(PHASE2_1_DATA / "hetero_graph_chrono_train.pt", weights_only=False)
        h_val = torch.load(PHASE2_1_DATA / "hetero_graph_chrono_val.pt", weights_only=False)

        tr_m = h_train["transaction"].train_mask
        va_m = h_train["transaction"].val_mask
        te_m = h_train["transaction"].test_mask

        # Forward & reverse edges in chrono_train: only tr_m allowed
        for etype in h_train.edge_types:
            src_t, _, dst_t = etype
            ei = h_train[etype].edge_index
            if src_t == "transaction":
                self.assertFalse(va_m[ei[0]].any().item(), f"Val leakage in {etype}")
                self.assertFalse(te_m[ei[0]].any().item(), f"Test leakage in {etype}")
            if dst_t == "transaction":
                self.assertFalse(va_m[ei[1]].any().item(), f"Reverse val leakage in {etype}")
                self.assertFalse(te_m[ei[1]].any().item(), f"Reverse test leakage in {etype}")

        # Forward & reverse edges in chrono_val: no te_m allowed
        for etype in h_val.edge_types:
            src_t, _, dst_t = etype
            ei = h_val[etype].edge_index
            if src_t == "transaction":
                self.assertFalse(te_m[ei[0]].any().item(), f"Test leakage in val graph {etype}")
            if dst_t == "transaction":
                self.assertFalse(te_m[ei[1]].any().item(), f"Reverse test leakage in val graph {etype}")

    def test_5_strict_chronological_split_boundaries(self) -> None:
        tr_m, va_m, te_m = compute_splits(self.df, mode="chronological", seed=42)
        self.assertEqual(int(tr_m.sum()), 28000)
        self.assertEqual(int(va_m.sum()), 4000)
        self.assertEqual(int(te_m.sum()), 8000)
        self.assertEqual(int((tr_m & va_m).sum()), 0)
        self.assertEqual(int((tr_m & te_m).sum()), 0)
        self.assertEqual(int((va_m & te_m).sum()), 0)

        dt = self.df["TransactionDT"].to_numpy()
        tid = self.df["TransactionID"].to_numpy()
        max_tr = max(zip(dt[tr_m], tid[tr_m]))
        min_va = min(zip(dt[va_m], tid[va_m]))
        max_va = max(zip(dt[va_m], tid[va_m]))
        min_te = min(zip(dt[te_m], tid[te_m]))
        self.assertLess(max_tr, min_va)
        self.assertLess(max_va, min_te)

    def test_6_train_only_preprocessing(self) -> None:
        tr_m, va_m, te_m = compute_splits(self.df, mode="chronological", seed=42)
        pipe1 = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X1 = pipe1.fit_transform(self.df, train_mask=tr_m)

        # Mutate val/test numeric & categorical values (keeping TransactionDT/ID/entities fixed)
        df_mut = self.df.copy()
        df_mut.loc[va_m | te_m, "C1"] = 999999.0
        df_mut.loc[va_m | te_m, "V53"] = 999999.0
        df_mut.loc[va_m | te_m, "ProductCD"] = "__UNSEEN_PROD__"

        pipe2 = Phase2TransactionPipeline(config=self.cfg, split_mode="chronological")
        X2 = pipe2.fit_transform(df_mut, train_mask=tr_m)

        np.testing.assert_allclose(X1[tr_m], X2[tr_m], atol=1e-6)
        self.assertEqual(pipe1.medians_, pipe2.medians_)
        self.assertEqual(pipe1.feature_names_, pipe2.feature_names_)

    def test_7_no_duplicate_feature_names_and_dimension_consistency(self) -> None:
        pipe = Phase2TransactionPipeline.load(PHASE2_1_DATA / "preprocessors_chronological.pkl")
        self.assertEqual(len(pipe.feature_names_), 104)
        self.assertEqual(len(set(pipe.feature_names_)), 104)
        self.assertEqual(pipe.feature_names_.count("is_first_card_txn"), 1)
        self.assertEqual(pipe.feature_names_.count("is_new_device_for_card"), 1)

        h_train = torch.load(PHASE2_1_DATA / "hetero_graph_chrono_train.pt", weights_only=False)
        self.assertEqual(h_train["transaction"].x.size(1), 104)

    def test_8_unseen_entity_and_category_handling(self) -> None:
        pipe = Phase2TransactionPipeline.load(PHASE2_1_DATA / "preprocessors_chronological.pkl")
        unseen = self.df.iloc[[0]].copy()
        unseen["ProductCD"] = "UNSEEN_PRODUCT"
        unseen["card4"] = "unseen_network"
        unseen["card6"] = "unseen_type"
        unseen["card1"] = -999999
        unseen["DeviceInfo"] = "UnseenDeviceXYZ"
        unseen["P_emaildomain"] = "unseen-domain.example"
        unseen["R_emaildomain"] = "unseen-recipient.example"

        X_u1 = pipe.transform(unseen)
        X_u2 = pipe.transform(unseen)
        np.testing.assert_array_equal(X_u1, X_u2)
        self.assertEqual(X_u1.shape, (1, 104))
        self.assertFalse(np.isnan(X_u1).any())
        self.assertFalse(np.isinf(X_u1).any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
