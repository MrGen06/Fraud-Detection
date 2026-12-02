"""Phase 3 Automated Leakage, Determinism, and Checkpoint Verification Tests."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PHASE3_DIR = ROOT / "experiments" / "phase3"
EXP3_DATA = ROOT / "data" / "experiments" / "phase3"
EXP2_1_DATA = ROOT / "data" / "experiments" / "phase2_1"
sys.path.insert(0, str(PHASE3_DIR))

from models.architectures import HeteroGraphSAGE, HomoGraphSAGE  # noqa: E402
from training.train_and_benchmark import (  # noqa: E402
    compute_class_weights,
    set_seed,
    train_hetero_gnn,
    train_homo_gnn,
)


class TestPhase3Benchmark(unittest.TestCase):
    def test_1_and_2_val_test_labels_do_not_affect_training_gradients(self) -> None:
        """Flipping val and test labels must produce identical trained GNN weights."""
        g1 = torch.load(ROOT / "data" / "graph.pt", weights_only=False, map_location="cpu")
        g2 = copy.deepcopy(g1)
        va_te = g2.val_mask | g2.test_mask
        g2.y[va_te] = 1 - g2.y[va_te]

        # Train 5 epochs of HomoGraphSAGE on both
        with tempfile.TemporaryDirectory() as tmp:
            r1 = train_homo_gnn(
                "t1", g1, g1, g1, lr=0.01, weight_decay=5e-4, hidden_channels=16,
                dropout=0.5, epochs=5, eval_every=5, patience_evals=5, seed=42,
                ckpt_path=Path(tmp) / "m1.pt",
            )
            r2 = train_homo_gnn(
                "t2", g2, g1, g1, lr=0.01, weight_decay=5e-4, hidden_channels=16,
                dropout=0.5, epochs=5, eval_every=5, patience_evals=5, seed=42,
                ckpt_path=Path(tmp) / "m2.pt",
            )
            np.testing.assert_allclose(r1["p_test"], r2["p_test"], atol=1e-6)

    def test_4_chrono_graph_partition_visibility(self) -> None:
        h_tr = torch.load(EXP2_1_DATA / "hetero_graph_chrono_train.pt", weights_only=False)
        h_va = torch.load(EXP2_1_DATA / "hetero_graph_chrono_val.pt", weights_only=False)
        va_m = h_tr["transaction"].val_mask
        te_m = h_tr["transaction"].test_mask

        for et in h_tr.edge_types:
            src_t, _, _ = et
            idx = h_tr[et].edge_index[0] if src_t == "transaction" else h_tr[et].edge_index[1]
            self.assertFalse(va_m[idx].any().item())
            self.assertFalse(te_m[idx].any().item())

        for et in h_va.edge_types:
            src_t, _, _ = et
            idx = h_va[et].edge_index[0] if src_t == "transaction" else h_va[et].edge_index[1]
            self.assertFalse(te_m[idx].any().item())

    def test_5_hetero_output_dimensions(self) -> None:
        h = torch.load(EXP2_1_DATA / "hetero_graph_chrono_train.pt", weights_only=False)
        dims = {nt: int(h[nt].x.size(1)) for nt in h.node_types}
        model = HeteroGraphSAGE(dims, list(h.edge_types), hidden_channels=64, out_channels=2)
        model.eval()
        with torch.no_grad():
            out = model(h.x_dict, h.edge_index_dict)
        self.assertEqual(tuple(out.shape), (40000, 2))

    def test_6_deterministic_training_under_fixed_seed(self) -> None:
        h = torch.load(EXP2_1_DATA / "hetero_graph_chrono_train.pt", weights_only=False)
        with tempfile.TemporaryDirectory() as tmp:
            r1 = train_hetero_gnn(
                "d1", h, h, h, lr=0.005, weight_decay=5e-4, hidden_channels=16,
                dropout=0.5, epochs=5, eval_every=5, patience_evals=5, seed=42,
                ckpt_path=Path(tmp) / "h1.pt",
            )
            r2 = train_hetero_gnn(
                "d2", h, h, h, lr=0.005, weight_decay=5e-4, hidden_channels=16,
                dropout=0.5, epochs=5, eval_every=5, patience_evals=5, seed=42,
                ckpt_path=Path(tmp) / "h2.pt",
            )
            np.testing.assert_allclose(r1["p_val"], r2["p_val"], atol=1e-6)

    def test_7_no_nan_or_inf_in_saved_predictions(self) -> None:
        npz_files = list(EXP3_DATA.glob("preds_*.npz"))
        self.assertGreaterEqual(len(npz_files), 7)
        for p in npz_files:
            d = np.load(p)
            for k in ["p_val", "p_test"]:
                self.assertFalse(np.isnan(d[k]).any(), f"NaN in {p.name}:{k}")
                self.assertFalse(np.isinf(d[k]).any(), f"Inf in {p.name}:{k}")
                self.assertTrue(((d[k] >= 0.0) & (d[k] <= 1.0)).all())

    def test_8_class_weighting_balance(self) -> None:
        y = np.array([0] * 965 + [1] * 35)
        w = compute_class_weights(y)
        self.assertAlmostEqual(float(w[0] * 965), float(w[1] * 35), places=3)
        self.assertGreater(float(w[1]), float(w[0]))

    def test_9_checkpoint_restoration_matches_saved_preds(self) -> None:
        g = torch.load(ROOT / "data" / "graph.pt", weights_only=False, map_location="cpu")
        model = HomoGraphSAGE(in_channels=25, hidden_channels=64, out_channels=2)
        model.load_state_dict(torch.load(EXP3_DATA / "ckpt_trackA_expA.pt", weights_only=True, map_location="cpu"))
        model.eval()
        with torch.no_grad():
            p_te = torch.softmax(model(g.x, g.edge_index), dim=1)[g.test_mask, 1].numpy()
        saved = np.load(EXP3_DATA / "preds_trackA_expA_orig_sage.npz")["p_test"]
        np.testing.assert_allclose(p_te, saved, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
