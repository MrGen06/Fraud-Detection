"""
Phase 3E — Train GraphSAGE on the repaired 40K graph.

Key fixes vs original:
- Class weights computed from actual training partition.
- Best model checkpoint saved on validation AUC-PR.
- Threshold swept over validation set for best F1.
- All artifacts saved for inference: model.pt, graph.pt (via build_graph).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score

from build_graph import build_graph
from graph_sage import GNN

DATA_DIR = Path("data")
MODEL_PATH = DATA_DIR / "model.pt"
META_PATH  = DATA_DIR / "train_meta.json"


def compute_class_weights(y: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weights for the two fraud classes, computed from training data."""
    y_train = y[train_mask].numpy()
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    n_total = len(y_train)
    # Balanced weight: n_total / (2 * class_count)
    w_neg = n_total / (2.0 * n_neg) if n_neg > 0 else 1.0
    w_pos = n_total / (2.0 * n_pos) if n_pos > 0 else 1.0
    print(f"Class weights: legit={w_neg:.4f}, fraud={w_pos:.4f}  "
          f"(train: {n_neg} legit, {n_pos} fraud)")
    return torch.tensor([w_neg, w_pos], dtype=torch.float)


def sweep_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Return threshold that maximises F1 on validation data."""
    best_t, best_f1 = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 181):
        y_pred = (y_score >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t  = float(t)
    return best_t


def main():
    DATA_DIR.mkdir(exist_ok=True)

    print("Building graph...")
    data, num_feat = build_graph(save=True)
    print(data)

    model = GNN(in_channels=num_feat, hidden_channels=64, out_channels=2)
    weights = compute_class_weights(data.y, data.train_mask)
    crit = torch.nn.CrossEntropyLoss(weight=weights)
    opt  = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    def train_step() -> float:
        model.train()
        opt.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = crit(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()
        return loss.item()

    def validate() -> tuple[float, float, float]:
        model.eval()
        with torch.no_grad():
            out     = model(data.x, data.edge_index)
            y_score = F.softmax(out, dim=1)[data.val_mask, 1].numpy()
        y_true  = data.y[data.val_mask].numpy()
        auc_pr  = average_precision_score(y_true, y_score)
        best_t  = sweep_threshold(y_true, y_score)
        y_pred  = (y_score >= best_t).astype(int)
        f1      = f1_score(y_true, y_pred, zero_division=0)
        return auc_pr, f1, best_t

    best_val_auc = 0.0
    best_threshold = 0.5
    EPOCHS = 200

    print(f"\nTraining for {EPOCHS} epochs...")
    print(f"{'Epoch':>6}  {'Loss':>8}  {'Val AUC-PR':>10}  {'Val F1':>8}  {'Threshold':>10}")
    print("-" * 55)

    for epoch in range(1, EPOCHS + 1):
        loss = train_step()
        if epoch % 10 == 0:
            auc_pr, f1, thresh = validate()
            marker = " *" if auc_pr > best_val_auc else ""
            if auc_pr > best_val_auc:
                best_val_auc   = auc_pr
                best_threshold = thresh
                torch.save(model.state_dict(), MODEL_PATH)
            print(f"{epoch:>6}  {loss:>8.4f}  {auc_pr:>10.4f}  {f1:>8.4f}  {thresh:>10.3f}{marker}")

    print(f"\nBest val AUC-PR: {best_val_auc:.4f} | Best threshold: {best_threshold:.3f}")
    print(f"Model saved -> {MODEL_PATH}")

    # Save training metadata for the backend/eval
    meta = {
        "num_features":       num_feat,
        "hidden_channels":    64,
        "out_channels":       2,
        "best_val_auc_pr":    round(best_val_auc, 6),
        "decision_threshold": round(best_threshold, 3),
        "train_size":         int(data.train_mask.sum().item()),
        "val_size":           int(data.val_mask.sum().item()),
        "test_size":          int(data.test_mask.sum().item()),
        "total_nodes":        int(data.x.size(0)),
        "total_edges":        int(data.edge_index.size(1)),
        "feature_dim":        int(data.x.size(1)),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Metadata saved -> {META_PATH}")


if __name__ == "__main__":
    main()
