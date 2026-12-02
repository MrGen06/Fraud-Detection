"""
Phase 3A — Build the PyTorch Geometric graph from data/df.pkl.

Key fixes vs original:
- Leave-one-out entity fraud-rate to prevent target leakage.
- Stratified train/val/test split preserving fraud class.
- Fixed normalization typo: 'chare card' -> 'charge card'.
- Handles all ProductCD values including W.
- Handles 'debit or credit' card type.
- Fits scaler and entity stats on training data only.
- Validates graph structure before saving.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch_geometric.data import Data


ENTITY_COLS = ["device", "card", "address", "email_domain"]
SCALE_COLS = [
    "amount",          "timestamp",
    "device_txn_count",    "device_fraud_rate",
    "card_txn_count",      "card_fraud_rate",
    "address_txn_count",   "address_fraud_rate",
    "email_domain_txn_count", "email_domain_fraud_rate",
]


# ── Stratified split ─────────────────────────────────────────────────────────

def _stratified_split(y: np.ndarray, val_frac=0.10, test_frac=0.20, seed=42):
    """Return (train_idx, val_idx, test_idx) with stratified fraud labels."""
    n = len(y)
    idx = np.arange(n)

    # First split: hold out test set
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(idx, y))

    # Second split: split remaining into train/val
    val_frac_adj = val_frac / (1.0 - test_frac)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_adj, random_state=seed)
    y_train_val = y[train_val_idx]
    rel_train, rel_val = next(sss_val.split(train_val_idx, y_train_val))

    train_idx = train_val_idx[rel_train]
    val_idx   = train_val_idx[rel_val]

    return train_idx, val_idx, test_idx


# ── Entity fraud stats with leave-one-out for training ───────────────────────

def _entity_stats_no_leakage(df: pd.DataFrame, col: str, train_mask: np.ndarray):
    """
    Compute (txn_count, fraud_rate) per entity value.

    For training rows:  leave-one-out — exclude the row's own label so the
    entity fraud rate is never inflated by its own outcome (leakage fix).
    For val/test rows:  use training data statistics only (never see test labels).

    Returns df with two new columns: {col}_txn_count, {col}_fraud_rate.
    """
    n = len(df)
    fraud_arr = df["fraud"].astype(int).values
    entity_arr = df[col].values  # may contain NaN

    out_count = np.zeros(n, dtype=float)
    out_rate  = np.zeros(n, dtype=float)

    # Build entity -> (sum_fraud, count) over training partition
    entity_sum: dict = {}
    entity_cnt: dict = {}

    for i in range(n):
        if not train_mask[i]:
            continue
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        try:
            key = str(v)
        except Exception:
            continue
        entity_sum[key] = entity_sum.get(key, 0) + fraud_arr[i]
        entity_cnt[key] = entity_cnt.get(key, 0) + 1

    for i in range(n):
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        try:
            key = str(v)
        except Exception:
            continue
        total_sum = entity_sum.get(key, 0)
        total_cnt = entity_cnt.get(key, 0)

        if train_mask[i]:
            # Leave-one-out: subtract this row's own contribution
            loo_cnt = total_cnt - 1
            loo_sum = total_sum - fraud_arr[i]
            if loo_cnt > 0:
                out_count[i] = loo_cnt
                out_rate[i]  = loo_sum / loo_cnt
            else:
                out_count[i] = 0.0
                out_rate[i]  = 0.0
        else:
            # Val/test: pure training statistics
            if total_cnt > 0:
                out_count[i] = total_cnt
                out_rate[i]  = total_sum / total_cnt
            else:
                out_count[i] = 0.0
                out_rate[i]  = 0.0

    df[f"{col}_txn_count"]  = out_count
    df[f"{col}_fraud_rate"] = out_rate
    return df


# ── Build entity stats lookup for inference ───────────────────────────────────

def _entity_stats_lookup(df: pd.DataFrame, col: str, train_mask: np.ndarray) -> dict:
    """Training-only entity stats keyed by raw entity value (for inference)."""
    fraud_arr  = df["fraud"].astype(int).values
    entity_arr = df[col].values
    stats: dict = {}
    for i in range(len(df)):
        if not train_mask[i]:
            continue
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        key = v  # keep original type (int/float/str)
        if key not in stats:
            stats[key] = {"sum": 0, "cnt": 0}
        stats[key]["sum"] += fraud_arr[i]
        stats[key]["cnt"] += 1
    return {
        k: {
            f"{col}_txn_count":  v["cnt"],
            f"{col}_fraud_rate": v["sum"] / v["cnt"] if v["cnt"] > 0 else 0.0,
        }
        for k, v in stats.items()
    }


# ── Main build function ───────────────────────────────────────────────────────

def build_graph(df_path="data/df.pkl", save=True, seed=42, return_context=False):
    """
    Load df from pickle and build a PyG Data object with train/val/test splits.

    When `return_context=True`, also returns an `InferenceContext` dict containing
    the fitted scaler, entity encoders, entity stats lookups, entity node offsets,
    and feature column list — everything needed to score a new transaction.
    """
    df = pd.read_pickle(df_path).copy()
    n = len(df)
    print(f"Loaded {n:,} rows from {df_path}")

    # ── Encode entity columns ──────────────────────────────────────────────
    # Only valid (non-null) values get a graph node. Missing -> encoded as -1.
    encoders: dict[str, LabelEncoder] = {}

    for col in ENTITY_COLS:
        le = LabelEncoder()
        # Stringify numeric columns (card, address are floats)
        col_vals = df[col].copy()
        valid_mask = col_vals.notna()
        valid_values = col_vals[valid_mask].astype(str)

        le.fit(valid_values)

        encoded = np.full(n, -1, dtype=np.int64)
        if valid_mask.any():
            encoded[valid_mask.to_numpy()] = le.transform(valid_values)

        df[f"{col}_enc"] = encoded
        encoders[col] = le

    df["txn_enc"] = np.arange(n)

    # ── Stratified split ───────────────────────────────────────────────────
    y_arr = df["fraud"].astype(int).values
    train_idx, val_idx, test_idx = _stratified_split(y_arr, seed=seed)

    is_train = np.zeros(n, dtype=bool)
    is_train[train_idx] = True

    print(f"  Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")
    print(f"  Train fraud: {y_arr[train_idx].sum():,} / {len(train_idx):,}")
    print(f"  Val fraud:   {y_arr[val_idx].sum():,}  / {len(val_idx):,}")
    print(f"  Test fraud:  {y_arr[test_idx].sum():,} / {len(test_idx):,}")

    # ── Entity fraud-rate features (leakage-free) ─────────────────────────
    entity_stats: dict[str, dict] = {}
    for col in ENTITY_COLS:
        df = _entity_stats_no_leakage(df, col, is_train)
        entity_stats[col] = _entity_stats_lookup(df, col, is_train)

    # ── Categorical features ───────────────────────────────────────────────
    # Fix typo: 'chare card' -> 'charge card'
    df["card_type"] = df["card_type"].replace("chare card", "charge card")
    # Fill missing categoricals before dummies (but DO NOT create a shared
    # 'Unknown' entity node — these are feature-engineering fills only)
    df["card_type"]    = df["card_type"].fillna("unknown")
    df["card_network"] = df["card_network"].fillna("unknown")
    df["product"]      = df["product"].fillna("unknown")

    prod_dummies         = pd.get_dummies(df["product"],      prefix="prod",  dtype=float)
    card_network_dummies = pd.get_dummies(df["card_network"], prefix="net",   dtype=float)
    card_type_dummies    = pd.get_dummies(df["card_type"],    prefix="ctype", dtype=float)

    df = pd.concat([df, prod_dummies, card_network_dummies, card_type_dummies], axis=1)
    cat_cols = (
        list(prod_dummies.columns)
        + list(card_network_dummies.columns)
        + list(card_type_dummies.columns)
    )

    # ── Scale numeric features (fit on training data only) ────────────────
    norm_cols = [f"{c}_norm" for c in SCALE_COLS]
    scaler = StandardScaler()
    train_scale_data = df.iloc[train_idx][SCALE_COLS].fillna(0).values
    scaler.fit(train_scale_data)

    scale_data = df[SCALE_COLS].fillna(0).values
    df[norm_cols] = scaler.transform(scale_data)

    feature_cols = norm_cols + cat_cols
    print(f"Feature count: {len(feature_cols)}")
    print(f"Features: {feature_cols}")

    # ── Node features and labels ───────────────────────────────────────────
    x = torch.tensor(df[feature_cols].values, dtype=torch.float)
    y = torch.tensor(y_arr, dtype=torch.long)

    # ── Build edges ────────────────────────────────────────────────────────
    num_txns = n
    offset   = n

    all_src, all_dst = [], []
    entity_offsets: dict[str, int] = {}

    for col in ENTITY_COLS:
        entity_offsets[col] = offset

        valid_mask = df[col].notna().to_numpy()
        txn_nodes  = torch.tensor(np.flatnonzero(valid_mask), dtype=torch.long)
        enc_values = torch.tensor(
            df.loc[valid_mask, f"{col}_enc"].to_numpy(), dtype=torch.long
        )
        entity_nodes = enc_values + offset

        # Bidirectional: Transaction -> Entity and Entity -> Transaction
        all_src.extend([txn_nodes, entity_nodes])
        all_dst.extend([entity_nodes, txn_nodes])

        n_entities = len(encoders[col].classes_)
        offset += n_entities
        print(f"  {col}: {n_entities:,} unique entities, {valid_mask.sum():,} edges")

    edge_index = torch.stack(
        [torch.cat(all_src), torch.cat(all_dst)], dim=0
    )

    # ── Pad entity nodes ───────────────────────────────────────────────────
    total_entities = offset - num_txns
    entity_x = torch.zeros((total_entities, x.size(1)), dtype=torch.float)
    x = torch.cat([x, entity_x], dim=0)

    entity_y = torch.full((total_entities,), -1, dtype=torch.long)
    y = torch.cat([y, entity_y], dim=0)

    # ── Build PyG Data object ──────────────────────────────────────────────
    data = Data(x=x, edge_index=edge_index, y=y)

    total = len(y)
    data.train_mask = torch.zeros(total, dtype=torch.bool)
    data.val_mask   = torch.zeros(total, dtype=torch.bool)
    data.test_mask  = torch.zeros(total, dtype=torch.bool)
    data.train_mask[train_idx] = True
    data.val_mask[val_idx]     = True
    data.test_mask[test_idx]   = True

    # ── Validation ────────────────────────────────────────────────────────
    _validate_graph(data, num_txns, entity_offsets, encoders)

    if save:
        torch.save(data, "data/graph.pt")
        print(f"Saved graph: {data}")

    if return_context:
        context = {
            "scaler":          scaler,
            "encoders":        encoders,
            "entity_stats":    entity_stats,
            "entity_offsets":  entity_offsets,
            "feature_cols":    feature_cols,
            "scale_cols":      SCALE_COLS,
            "num_txns":        num_txns,
            "data":            data,
        }
        return data, len(feature_cols), context

    return data, len(feature_cols)


def _validate_graph(data: Data, num_txns: int, entity_offsets: dict, encoders: dict):
    total_nodes = data.x.size(0)
    print(f"\nGraph validation:")
    print(f"  Total nodes: {total_nodes:,}")
    print(f"  Transaction nodes: {num_txns:,}")
    print(f"  Entity offsets: {entity_offsets}")
    print(f"  Feature dim: {data.x.size(1)}")
    print(f"  Edge count: {data.edge_index.size(1):,}")

    # Edge bounds
    min_edge = data.edge_index.min().item()
    max_edge = data.edge_index.max().item()
    assert min_edge >= 0, f"Negative edge index: {min_edge}"
    assert max_edge < total_nodes, f"Edge index {max_edge} >= total_nodes {total_nodes}"

    # Label dimensions
    assert len(data.y) == total_nodes, "Label length mismatch"

    # Masks cover only transaction nodes
    assert data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum() == num_txns, \
        "Mask counts don't sum to num_txns"

    print("  Graph validation PASSED.")


if __name__ == "__main__":
    data, num_feat = build_graph()
    print(data)
    print(f"Train: {data.train_mask.sum()} | Val: {data.val_mask.sum()} | Test: {data.test_mask.sum()}")
