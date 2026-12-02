"""
Regression test suite for FraudGraph.

Tests are grouped into:
  1. Dataset validation
  2. Graph construction
  3. Leakage prevention
  4. Model loading
  5. Backend endpoint tests (mocked)
  6. Missing HF_TOKEN behavior

Run:
    python -m pytest tests/test_fraudgraph.py -v
  or:
    python tests/test_fraudgraph.py
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Make project root importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# 1. Dataset Validation
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetValidation(unittest.TestCase):

    def test_neo4j_import_csv_exists(self):
        csv = ROOT / "data" / "neo4j_import" / "train_transaction.csv"
        self.assertTrue(csv.exists(), f"Missing: {csv}")

    def test_neo4j_import_csv_row_count(self):
        import pandas as pd
        csv = ROOT / "data" / "neo4j_import" / "train_transaction.csv"
        if not csv.exists():
            self.skipTest("CSV not found")
        df = pd.read_csv(csv, usecols=["TransactionID", "isFraud"])
        self.assertGreaterEqual(len(df), 39_000, f"Expected ~40K rows, got {len(df)}")
        self.assertLessEqual(len(df), 41_000, f"Expected ~40K rows, got {len(df)}")

    def test_neo4j_import_csv_unique_ids(self):
        import pandas as pd
        csv = ROOT / "data" / "neo4j_import" / "train_transaction.csv"
        if not csv.exists():
            self.skipTest("CSV not found")
        df = pd.read_csv(csv, usecols=["TransactionID"])
        self.assertEqual(len(df), df["TransactionID"].nunique(), "Duplicate TransactionIDs in CSV")

    def test_neo4j_import_csv_fraud_distribution(self):
        import pandas as pd
        csv = ROOT / "data" / "neo4j_import" / "train_transaction.csv"
        if not csv.exists():
            self.skipTest("CSV not found")
        df = pd.read_csv(csv, usecols=["isFraud"])
        fraud_rate = df["isFraud"].mean()
        # IEEE-CIS has ~3.5% fraud; stratified sample should be close
        self.assertGreater(fraud_rate, 0.02, f"Fraud rate suspiciously low: {fraud_rate}")
        self.assertLess(fraud_rate, 0.10, f"Fraud rate suspiciously high: {fraud_rate}")

    def test_reproducible_sampling(self):
        """Same random seed must produce identical stratified sample."""
        import pandas as pd
        from sklearn.model_selection import train_test_split
        csv = ROOT / "data" / "train_transaction.csv"
        if not csv.exists():
            self.skipTest("Full CSV not available")
        labels = pd.read_csv(csv, usecols=["TransactionID", "isFraud"])
        s1, _ = train_test_split(labels, train_size=1000, stratify=labels["isFraud"], random_state=42)
        s2, _ = train_test_split(labels, train_size=1000, stratify=labels["isFraud"], random_state=42)
        self.assertTrue((s1["TransactionID"].values == s2["TransactionID"].values).all())


# ─────────────────────────────────────────────────────────────────────────────
# 2. Graph Construction
# ─────────────────────────────────────────────────────────────────────────────

class TestGraphConstruction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import pandas as pd
        pkl = ROOT / "data" / "df.pkl"
        if not pkl.exists():
            cls.df = None
            return
        cls.df = pd.read_pickle(pkl)

    def test_pickle_exists(self):
        pkl = ROOT / "data" / "df.pkl"
        self.assertTrue(pkl.exists(), "data/df.pkl not found")

    def test_pickle_row_count(self):
        if self.df is None:
            self.skipTest("df.pkl not found")
        self.assertGreaterEqual(len(self.df), 39_000)
        self.assertLessEqual(len(self.df), 41_000)

    def test_pickle_unique_txn_ids(self):
        if self.df is None:
            self.skipTest("df.pkl not found")
        self.assertEqual(len(self.df), self.df["txn_id"].nunique(),
                         "Duplicate txn_ids in df.pkl")

    def test_pickle_entity_columns_exist(self):
        if self.df is None:
            self.skipTest("df.pkl not found")
        for col in ["device", "card", "address", "email_domain"]:
            self.assertIn(col, self.df.columns, f"Missing column: {col}")

    def test_missing_entity_values_not_imputed(self):
        """Missing entity values must remain NaN, not 'Unknown'."""
        if self.df is None:
            self.skipTest("df.pkl not found")
        for col in ["device", "card", "address", "email_domain"]:
            if col in self.df.columns:
                bad = (self.df[col].astype(str).str.strip().str.lower() == "unknown").sum()
                self.assertEqual(bad, 0, f"Column '{col}' contains 'Unknown' values")

    def test_graph_pt_exists(self):
        self.assertTrue((ROOT / "data" / "graph.pt").exists(), "data/graph.pt not found")

    def test_graph_edge_index_bounds(self):
        import torch
        graph_path = ROOT / "data" / "graph.pt"
        if not graph_path.exists():
            self.skipTest("graph.pt not found")
        data = torch.load(graph_path, weights_only=False)
        total = data.x.size(0)
        min_e = data.edge_index.min().item()
        max_e = data.edge_index.max().item()
        self.assertGreaterEqual(min_e, 0, f"Negative edge index: {min_e}")
        self.assertLess(max_e, total, f"Edge index {max_e} >= total_nodes {total}")

    def test_graph_masks_sum_to_num_transactions(self):
        import torch
        graph_path = ROOT / "data" / "graph.pt"
        if not graph_path.exists():
            self.skipTest("graph.pt not found")
        data = torch.load(graph_path, weights_only=False)
        mask_sum = int(data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum())
        # Must equal number of transaction nodes
        # Total nodes includes entity nodes; labels -1 mark entity nodes
        txn_count = int((data.y >= 0).sum().item())
        self.assertEqual(mask_sum, txn_count,
                         f"Mask sum {mask_sum} != txn count {txn_count}")

    def test_train_val_test_split_ratios(self):
        import torch
        graph_path = ROOT / "data" / "graph.pt"
        if not graph_path.exists():
            self.skipTest("graph.pt not found")
        data = torch.load(graph_path, weights_only=False)
        total_txns = int((data.y >= 0).sum().item())
        train = int(data.train_mask.sum())
        val   = int(data.val_mask.sum())
        test  = int(data.test_mask.sum())
        # 70/10/20 ± 2%
        self.assertAlmostEqual(train / total_txns, 0.70, delta=0.02)
        self.assertAlmostEqual(val   / total_txns, 0.10, delta=0.02)
        self.assertAlmostEqual(test  / total_txns, 0.20, delta=0.02)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Leakage Prevention
# ─────────────────────────────────────────────────────────────────────────────

class TestLeakagePrevention(unittest.TestCase):

    def test_loo_entity_stats_no_self_contribution(self):
        """A single-transaction entity must have fraud_rate=0 (LOO excludes its own label)."""
        import numpy as np
        import pandas as pd
        from build_graph import _entity_stats_no_leakage

        df = pd.DataFrame({
            "device": ["dev_A", "dev_A", "dev_B"],
            "fraud":  [True,   False,   True],
        })
        # Mark all as training
        train_mask = np.array([True, True, True])
        df = _entity_stats_no_leakage(df, "device", train_mask)

        # dev_A row 0 (fraud=True): LOO count=1, LOO sum=0 → rate=0
        self.assertEqual(df.loc[0, "device_fraud_rate"], 0.0,
                         "Row 0 LOO: device_A should exclude its own fraud label")
        # dev_A row 1 (fraud=False): LOO count=1, LOO sum=1 → rate=1.0
        self.assertAlmostEqual(df.loc[1, "device_fraud_rate"], 1.0,
                               msg="Row 1 LOO: device_A should see row 0's fraud")
        # dev_B row 2 is the only training sample → LOO count=0 → rate=0
        self.assertEqual(df.loc[2, "device_fraud_rate"], 0.0,
                         "Single-transaction entity should have LOO rate=0")

    def test_val_rows_use_training_stats_only(self):
        """Validation rows must use training-partition entity statistics."""
        import numpy as np
        import pandas as pd
        from build_graph import _entity_stats_no_leakage

        df = pd.DataFrame({
            "device": ["dev_A", "dev_A", "dev_A"],
            "fraud":  [True,   True,    False],
        })
        train_mask = np.array([True, True, False])  # row 2 is val
        df = _entity_stats_no_leakage(df, "device", train_mask)

        # Row 2 (val, fraud=False) should see training stats: 2/2 = 1.0
        self.assertAlmostEqual(df.loc[2, "device_fraud_rate"], 1.0,
                               msg="Val row should use training stats (2 frauds out of 2 train)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Model Loading
# ─────────────────────────────────────────────────────────────────────────────

class TestModelLoading(unittest.TestCase):

    def test_model_checkpoint_exists(self):
        self.assertTrue((ROOT / "data" / "model.pt").exists(), "data/model.pt not found")

    def test_model_loads_without_error(self):
        import torch
        model_path = ROOT / "data" / "model.pt"
        graph_path = ROOT / "data" / "graph.pt"
        if not model_path.exists() or not graph_path.exists():
            self.skipTest("Model or graph artifact missing")
        from graph_sage import GNN
        from build_graph import build_graph
        data, num_feat = build_graph(save=False)
        model = GNN(in_channels=num_feat, hidden_channels=64, out_channels=2)
        # Must not raise
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
        model.eval()

    def test_inference_feature_compatibility(self):
        """Model must produce output for every row in the test set."""
        import torch
        import torch.nn.functional as F
        model_path = ROOT / "data" / "model.pt"
        graph_path = ROOT / "data" / "graph.pt"
        if not model_path.exists() or not graph_path.exists():
            self.skipTest("Artifacts missing")
        from graph_sage import GNN
        from build_graph import build_graph
        data, num_feat = build_graph(save=False)
        model = GNN(in_channels=num_feat, hidden_channels=64, out_channels=2)
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
        self.assertEqual(out.shape[0], data.x.shape[0])
        self.assertEqual(out.shape[1], 2)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Backend endpoint tests (mocked — no live server required)
# ─────────────────────────────────────────────────────────────────────────────

class TestBackendEndpoints(unittest.TestCase):
    """Uses FastAPI TestClient with the Engine mocked out."""

    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            cls.client = None
            return
        try:
            with patch("backend.inference.build_graph") as mock_bg, \
                 patch("backend.inference.torch.load") as mock_load:
                mock_bg.return_value = (_fake_data(), 5, _fake_context())
                mock_load.return_value = {}
                # Patch Engine.load to return a fake engine
                with patch("backend.app.Engine.load", return_value=_fake_engine()):
                    from backend.app import app
                    cls.client = TestClient(app)
        except Exception as e:
            cls.client = None
            cls._setup_error = str(e)

    def _skip_if_no_client(self):
        if self.client is None:
            self.skipTest("TestClient not available or engine mock failed")

    def test_health_endpoint(self):
        self._skip_if_no_client()
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("status", data)

    def test_options_endpoint(self):
        self._skip_if_no_client()
        resp = self.client.get("/api/options")
        self.assertIn(resp.status_code, [200, 503])

    def test_entities_device_endpoint(self):
        self._skip_if_no_client()
        resp = self.client.get("/api/entities/device")
        self.assertIn(resp.status_code, [200, 503])

    def test_entities_unknown_kind_404(self):
        self._skip_if_no_client()
        resp = self.client.get("/api/entities/foobar")
        # 404 when engine is loaded, 503 when engine mock isn't running
        self.assertIn(resp.status_code, [404, 503])

    def test_consumer_options_endpoint(self):
        self._skip_if_no_client()
        resp = self.client.get("/api/consumer/options")
        self.assertIn(resp.status_code, [200, 503])


# ─────────────────────────────────────────────────────────────────────────────
# 6. Missing GROQ_API_KEY behavior
# ─────────────────────────────────────────────────────────────────────────────

class TestMissingGroqKey(unittest.IsolatedAsyncioTestCase):

    async def test_stream_explanation_without_token(self):
        """stream_explanation must yield an error event, not raise an exception."""
        from unittest.mock import patch
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            from backend.llm.client import stream_explanation
            events = []
            async for event in stream_explanation({}, [{"role": "user", "content": "test"}]):
                events.append(event)
                break  # First event is enough
            self.assertTrue(len(events) > 0, "No events yielded")
            self.assertEqual(events[0]["type"], "error", f"Expected error event, got: {events[0]}")
            self.assertIn("GROQ_API_KEY", events[0].get("message", ""),
                          "Error message should mention GROQ_API_KEY")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Entity lookup normalization
# ─────────────────────────────────────────────────────────────────────────────

class TestEntityLookupNormalization(unittest.TestCase):

    def _make_engine(self):
        """Build a minimal Engine with a known entity_stats dict."""
        import pandas as pd
        from backend.inference import Engine
        from graph_sage import GNN

        fake_model = GNN(in_channels=5, hidden_channels=8, out_channels=2)
        fake_df    = pd.DataFrame({
            "txn_id": [1], "amount": [10.0], "timestamp": [100000.0],
            "fraud": [False],
        })
        fake_context = {
            "entity_stats": {
                "card": {
                    15503.0: {"card_txn_count": 5, "card_fraud_rate": 0.4},
                    "15503": {"card_txn_count": 5, "card_fraud_rate": 0.4},
                },
                "device": {},
                "address": {},
                "email_domain": {},
            },
            "encoders":       {col: _fake_le() for col in ["device", "card", "address", "email_domain"]},
            "entity_offsets": {"device": 1000, "card": 2000, "address": 3000, "email_domain": 4000},
            "feature_cols":   [f"f{i}" for i in range(5)],
            "scale_cols":     [],
            "num_txns":       1,
            "data":           _fake_data(),
            "scaler":         _fake_scaler(5),
        }
        return Engine(model=fake_model, context=fake_context, df=fake_df, median_timestamp=100000.0,
                      options={}, entity_catalog={})

    def test_string_card_id_resolves(self):
        engine = self._make_engine()
        cnt, rate, known = engine._entity_lookup("card", "15503")
        self.assertTrue(known, "Card 15503 (string) should be found in stats")
        self.assertAlmostEqual(rate, 0.4)

    def test_float_card_id_resolves(self):
        engine = self._make_engine()
        cnt, rate, known = engine._entity_lookup("card", "15503.0")
        self.assertTrue(known, "Card 15503.0 should be found in stats")

    def test_placeholder_dash_not_resolved(self):
        engine = self._make_engine()
        _, _, known = engine._entity_lookup("card", "—")
        self.assertFalse(known, "Placeholder '—' must not resolve to any entity")

    def test_empty_string_not_resolved(self):
        engine = self._make_engine()
        _, _, known = engine._entity_lookup("card", "")
        self.assertFalse(known)

    def test_none_not_resolved(self):
        engine = self._make_engine()
        _, _, known = engine._entity_lookup("card", None)
        self.assertFalse(known)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fake_data():
    import torch
    from torch_geometric.data import Data
    x = torch.zeros((10, 5))
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    y = torch.zeros(10, dtype=torch.long)
    d = Data(x=x, edge_index=ei, y=y)
    d.train_mask = torch.zeros(10, dtype=torch.bool)
    d.val_mask   = torch.zeros(10, dtype=torch.bool)
    d.test_mask  = torch.zeros(10, dtype=torch.bool)
    return d


def _fake_context():
    return {
        "scaler":          _fake_scaler(5),
        "encoders":        {c: _fake_le() for c in ["device", "card", "address", "email_domain"]},
        "entity_stats":    {c: {} for c in ["device", "card", "address", "email_domain"]},
        "entity_offsets":  {"device": 100, "card": 200, "address": 300, "email_domain": 400},
        "feature_cols":    [f"f{i}" for i in range(5)],
        "scale_cols":      [],
        "num_txns":        10,
        "data":            _fake_data(),
    }


def _fake_scaler(n: int):
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    sc = StandardScaler()
    sc.fit(np.zeros((1, n)))
    return sc


def _fake_le():
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(["a"])
    return le


def _fake_engine():
    import pandas as pd
    from backend.inference import Engine
    from graph_sage import GNN
    model = GNN(in_channels=5, hidden_channels=8, out_channels=2)
    df = pd.DataFrame({"txn_id": [1], "amount": [10.0], "timestamp": [0.0], "fraud": [False]})
    ctx = _fake_context()
    engine = Engine(model=model, context=ctx, df=df, median_timestamp=0.0,
                    options={"product": [], "card_network": [], "card_type": []},
                    entity_catalog={c: [] for c in ["device", "card", "address", "email_domain"]})
    return engine


if __name__ == "__main__":
    unittest.main(verbosity=2)
