"""
Phase 4 — Evaluate the trained GraphSAGE model on the held-out test set.

Threshold is taken from the validation sweep in train_meta.json.
Results are saved to data/eval_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from build_graph import build_graph
from graph_sage import GNN

DATA_DIR   = Path("data")
MODEL_PATH = DATA_DIR / "model.pt"
META_PATH  = DATA_DIR / "train_meta.json"
EVAL_PATH  = DATA_DIR / "eval_results.json"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found — run train_gnn.py first.")

    # Load training metadata for threshold and architecture
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    threshold = meta.get("decision_threshold", 0.5)

    print("Building graph (save=False)...")
    data, num_feat = build_graph(save=False)

    num_feat_meta = meta.get("num_features", num_feat)
    if num_feat_meta != num_feat:
        print(f"WARNING: graph has {num_feat} features, meta says {num_feat_meta} — using graph value.")

    hidden_ch = int(meta.get("hidden_channels", 64))
    dropout = float(meta.get("dropout", 0.3))
    model = GNN(in_channels=num_feat, hidden_channels=hidden_ch, out_channels=2, dropout=dropout)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        out   = model(data.x, data.edge_index)
        probs = F.softmax(out, dim=1)

    y_true  = data.y[data.test_mask].numpy()
    y_score = probs[data.test_mask, 1].numpy()
    y_pred  = (y_score >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, y_score)
    auc_pr  = average_precision_score(y_true, y_score)
    prec    = precision_score(y_true, y_pred, zero_division=0)
    rec     = recall_score(y_true, y_pred, zero_division=0)
    f1      = f1_score(y_true, y_pred, zero_division=0)
    cm      = confusion_matrix(y_true, y_pred).tolist()

    test_total  = int(len(y_true))
    fraud_count = int(y_true.sum())
    fraud_pct   = round(100 * fraud_count / test_total, 2) if test_total > 0 else 0.0

    print("\n" + "=" * 60)
    print("GRAPHSAGE EVALUATION — TEST SET")
    print("=" * 60)
    print(f"  Test set:   {test_total:,} transactions  ({fraud_count:,} fraud, {fraud_pct}%)")
    print(f"  Threshold:  {threshold:.3f}  (from validation sweep)")
    print()
    print(classification_report(y_true, y_pred, target_names=["Legit", "Fraud"], digits=4))
    print("=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    print(f"              Pred Legit  Pred Fraud")
    print(f"  True Legit  {cm[0][0]:8d}   {cm[0][1]:8d}")
    print(f"  True Fraud  {cm[1][0]:8d}   {cm[1][1]:8d}")
    print()
    print("=" * 60)
    print("PROBABILITY METRICS")
    print("=" * 60)
    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  AUC-PR:    {auc_pr:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1:        {f1:.4f}")

    # Train / val sizes from meta
    train_size = meta.get("train_size", int(data.train_mask.sum().item()))
    val_size   = meta.get("val_size",   int(data.val_mask.sum().item()))

    y_pred_04 = (y_score >= 0.40).astype(int)
    prec_04 = precision_score(y_true, y_pred_04, zero_division=0)
    rec_04  = recall_score(y_true, y_pred_04, zero_division=0)
    f1_04   = f1_score(y_true, y_pred_04, zero_division=0)
    cm_04   = confusion_matrix(y_true, y_pred_04).tolist()

    print("\n" + "=" * 60)
    print("COMPARISON AT THRESHOLD 0.40")
    print("=" * 60)
    print(f"  Precision: {prec_04:.4f} | Recall: {rec_04:.4f} | F1: {f1_04:.4f} | CM: {cm_04}")

    results = {
        "roc_auc":           round(float(roc_auc), 6),
        "auc_pr":            round(float(auc_pr), 6),
        "precision":         round(float(prec), 6),
        "recall":            round(float(rec), 6),
        "f1":                round(float(f1), 6),
        "confusion_matrix":  cm,
        "threshold":         float(threshold),
        "metrics_at_0_40": {
            "threshold": 0.40,
            "precision": round(float(prec_04), 6),
            "recall":    round(float(rec_04), 6),
            "f1":        round(float(f1_04), 6),
            "confusion_matrix": cm_04,
        },
        "test_size":         test_total,
        "test_fraud_count":  fraud_count,
        "test_fraud_pct":    fraud_pct,
        "train_size":        train_size,
        "val_size":          val_size,
        "num_features":      int(num_feat),
        "total_nodes":       int(data.x.size(0)),
        "total_edges":       int(data.edge_index.size(1)),
    }

    EVAL_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nEvaluation results saved -> {EVAL_PATH}")


if __name__ == "__main__":
    main()
