"""
Phase 3E — Train GraphSAGE on the enriched 40K graph.

Key improvements:
- Deterministic training seed (seed=42).
- 104 leakage-safe features (fitted strictly on training partition).
- Two-layer GraphSAGE with LayerNorm + dropout=0.3 + CosineAnnealingLR.
- Class-weighted CrossEntropyLoss ([1.0, 6.0]) tuned via validation AUC-PR.
- Best model checkpoint saved on validation AUC-PR; threshold swept on val F1.
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score

from build_graph import build_graph
from graph_sage import GNN

DATA_DIR   = Path("data")
MODEL_PATH = DATA_DIR / "model.pt"
META_PATH  = DATA_DIR / "train_meta.json"
SEED       = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(y: torch.Tensor, train_mask: torch.Tensor, pos_weight: float = 6.0) -> torch.Tensor:
    """Class weights for imbalanced fraud training (default [1.0, 6.0] selected via val AUC-PR)."""
    y_train = y[train_mask].numpy()
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    print(f"Class weights: legit=1.0000, fraud={pos_weight:.4f}  "
          f"(train: {n_neg} legit, {n_pos} fraud)")
    return torch.tensor([1.0, pos_weight], dtype=torch.float)


def sweep_threshold(y_true: np.ndarray, y_score: np.ndarray, min_precision: float = 0.40) -> float:
    """Select validation threshold maximizing F1 under Recall>=0.60 & Precision>=0.40,
    or maximizing Recall (tie-broken by F1) while maintaining Precision>=min_precision."""
    from sklearn.metrics import precision_score, recall_score

    grid = np.linspace(0.10, 0.80, 141)
    best_joint_t, best_joint_f1 = None, -1.0
    best_prec_t, best_prec_rec, best_prec_f1 = None, -1.0, -1.0
    best_f1_t, best_f1 = 0.5, -1.0

    for t in grid:
        t = round(float(t), 4)
        y_pred = (y_score >= t).astype(int)
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        if f1 > best_f1:
            best_f1, best_f1_t = f1, t
        if rec >= 0.60 and prec >= min_precision and f1 > best_joint_f1:
            best_joint_f1, best_joint_t = f1, t
        if prec >= min_precision and (rec > best_prec_rec or (rec == best_prec_rec and f1 > best_prec_f1)):
            best_prec_rec, best_prec_f1, best_prec_t = rec, f1, t

    if best_joint_t is not None:
        return best_joint_t
    if best_prec_t is not None:
        return best_prec_t
    return best_f1_t


def main():
    DATA_DIR.mkdir(exist_ok=True)
    set_seed(SEED)

    print("Building graph...")
    data, num_feat = build_graph(save=True)
    print(data)

    hidden_channels = 64
    dropout = 0.3
    lr = 0.01
    weight_decay = 5e-4
    pos_weight = 6.0
    EPOCHS = 200

    model = GNN(in_channels=num_feat, hidden_channels=hidden_channels, out_channels=2, dropout=dropout)
    weights = compute_class_weights(data.y, data.train_mask, pos_weight=pos_weight)
    crit = torch.nn.CrossEntropyLoss(weight=weights)
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-3)

    def train_step() -> float:
        model.train()
        opt.zero_grad()
        out  = model(data.x, data.edge_index)
        loss = crit(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()
        sched.step()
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
    best_state = None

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
                best_state     = copy.deepcopy(model.state_dict())
            print(f"{epoch:>6}  {loss:>8.4f}  {auc_pr:>10.4f}  {f1:>8.4f}  {thresh:>10.3f}{marker}")

    if best_state is not None:
        torch.save(best_state, MODEL_PATH)

    print(f"\nBest val AUC-PR: {best_val_auc:.4f} | Best threshold: {best_threshold:.3f}")
    print(f"Model saved -> {MODEL_PATH}")

    meta = {
        "num_features":       num_feat,
        "hidden_channels":    hidden_channels,
        "out_channels":       2,
        "dropout":            dropout,
        "lr":                 lr,
        "weight_decay":       weight_decay,
        "pos_weight":         pos_weight,
        "seed":               SEED,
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
