"""
Phase 3A — Build the PyTorch Geometric graph from data/df.pkl + enriched 40K IEEE-CIS attributes.

Preserves all production contracts:
- ENTITY_COLS, SCALE_COLS, _stratified_split, _entity_stats_no_leakage, _entity_stats_lookup
- build_graph(df_path="data/df.pkl", save=True, seed=42, return_context=False)
- 40,000 transaction nodes + 5,945 entity nodes (45,945 total), 234,324 bidirectional edges
- All scalers, medians, encoders, and entity stats fitted strictly on train_idx
- Produces 104 leakage-safe features (matching Phase 2/3/4 validated feature set)
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from torch_geometric.data import Data

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "experiments" / "phase2") not in sys.path:
    sys.path.insert(0, str(_ROOT / "experiments" / "phase2"))

from temporal_features import (  # noqa: E402
    compute_bayesian_entity_rates,
    compute_causal_behavioral_features,
)

ENTITY_COLS = ["device", "card", "address", "email_domain"]
SCALE_COLS = [
    "amount", "timestamp",
    "device_txn_count", "device_fraud_rate",
    "card_txn_count", "card_fraud_rate",
    "address_txn_count", "address_fraud_rate",
    "email_domain_txn_count", "email_domain_fraud_rate",
]

C_COLS = [f"C{i}" for i in range(1, 15)]
D_COLS = ["D1", "D2", "D4", "D8", "D10", "D15"]
D_MISSING_COLS = ["D4", "D8", "D10", "D15"]
V_COLS = ["V53", "V49", "V45", "V86", "V170", "V189", "V200", "V228", "V242", "V257", "V52"]
ID_NUM_COLS = ["id_01", "id_02", "id_11", "id_17", "id_20"]
CARD_NUM_COLS = ["card2", "card3", "card5"]
CAUSAL_NUM_COLS = [
    "hour_sin", "hour_cos",
    "card_prior_txn_count_log1p", "time_since_prev_card_txn_log1p",
    "card_txn_count_24h_log1p", "card_txn_count_7d_log1p",
    "amt_to_card_mean_ratio", "amt_to_card_zscore",
    "device_prior_txn_count_log1p", "addr_prior_txn_count_log1p", "email_prior_txn_count_log1p",
    "card_prior_unique_devices_log1p", "device_prior_unique_cards_log1p",
]


def _stratified_split(y: np.ndarray, val_frac=0.10, test_frac=0.20, seed=42):
    """Return (train_idx, val_idx, test_idx) with stratified fraud labels."""
    n = len(y)
    idx = np.arange(n)

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    train_val_idx, test_idx = next(sss_test.split(idx, y))

    val_frac_adj = val_frac / (1.0 - test_frac)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_frac_adj, random_state=seed)
    y_train_val = y[train_val_idx]
    rel_train, rel_val = next(sss_val.split(train_val_idx, y_train_val))

    return train_val_idx[rel_train], train_val_idx[rel_val], test_idx


def _entity_stats_no_leakage(df: pd.DataFrame, col: str, train_mask: np.ndarray):
    """Compute (txn_count, fraud_rate) per entity value with LOO on training rows."""
    n = len(df)
    fraud_arr = df["fraud"].astype(int).values
    entity_arr = df[col].values

    out_count = np.zeros(n, dtype=float)
    out_rate = np.zeros(n, dtype=float)

    entity_sum: dict = {}
    entity_cnt: dict = {}

    for i in range(n):
        if not train_mask[i]:
            continue
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        key = str(v)
        entity_sum[key] = entity_sum.get(key, 0) + fraud_arr[i]
        entity_cnt[key] = entity_cnt.get(key, 0) + 1

    for i in range(n):
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        key = str(v)
        total_sum = entity_sum.get(key, 0)
        total_cnt = entity_cnt.get(key, 0)

        if train_mask[i]:
            loo_cnt = total_cnt - 1
            loo_sum = total_sum - fraud_arr[i]
            if loo_cnt > 0:
                out_count[i] = loo_cnt
                out_rate[i] = loo_sum / loo_cnt
        elif total_cnt > 0:
            out_count[i] = total_cnt
            out_rate[i] = total_sum / total_cnt

    df[f"{col}_txn_count"] = out_count
    df[f"{col}_fraud_rate"] = out_rate
    return df


def _entity_stats_lookup(df: pd.DataFrame, col: str, train_mask: np.ndarray) -> dict:
    """Training-only entity stats keyed by raw entity value (for inference/catalog)."""
    fraud_arr = df["fraud"].astype(int).values
    entity_arr = df[col].values
    stats: dict = {}
    for i in range(len(df)):
        if not train_mask[i]:
            continue
        v = entity_arr[i]
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        if v not in stats:
            stats[v] = {"sum": 0, "cnt": 0}
        stats[v]["sum"] += fraud_arr[i]
        stats[v]["cnt"] += 1
    return {
        k: {
            f"{col}_txn_count": v["cnt"],
            f"{col}_fraud_rate": v["sum"] / v["cnt"] if v["cnt"] > 0 else 0.0,
        }
        for k, v in stats.items()
    }


def _merge_enriched_columns(df: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Attach raw IEEE-CIS 40K columns aligned by txn_id when available."""
    tx_csv = data_dir / "neo4j_import" / "train_transaction.csv"
    id_csv = data_dir / "neo4j_import" / "train_identity.csv"
    if not tx_csv.exists() or not id_csv.exists():
        raise FileNotFoundError(f"Expected 40K CSVs in {data_dir / 'neo4j_import'}")

    tx = pd.read_csv(tx_csv)
    idt = pd.read_csv(id_csv)
    merged = tx.merge(idt, on="TransactionID", how="left")
    order_df = pd.DataFrame({"TransactionID": df["txn_id"].to_numpy(dtype=np.int64), "_pos": np.arange(len(df))})
    aligned = (
        order_df.merge(merged, on="TransactionID", how="left")
        .sort_values("_pos")
        .drop(columns=["_pos"])
        .reset_index(drop=True)
    )
    if "card6" in aligned.columns:
        aligned["card6"] = aligned["card6"].replace("chare card", "charge card")
    return aligned


def build_graph(df_path="data/df.pkl", save=True, seed=42, return_context=False):
    """Load df from pickle + 40K IEEE-CIS attributes and build an enriched PyG Data object."""
    df_path_p = Path(df_path)
    df = pd.read_pickle(df_path_p).copy()
    n = len(df)
    print(f"Loaded {n:,} rows from {df_path}")

    # Encode entity columns (missing -> -1)
    encoders: dict[str, LabelEncoder] = {}
    for col in ENTITY_COLS:
        le = LabelEncoder()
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

    # Stratified split
    y_arr = df["fraud"].astype(int).values
    train_idx, val_idx, test_idx = _stratified_split(y_arr, seed=seed)
    is_train = np.zeros(n, dtype=bool)
    is_train[train_idx] = True

    print(f"  Train: {len(train_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")
    print(f"  Train fraud: {y_arr[train_idx].sum():,} / {len(train_idx):,}")
    print(f"  Val fraud:   {y_arr[val_idx].sum():,}  / {len(val_idx):,}")
    print(f"  Test fraud:  {y_arr[test_idx].sum():,} / {len(test_idx):,}")

    # Entity stats lookup (for catalog & explanation)
    entity_stats: dict[str, dict] = {}
    for col in ENTITY_COLS:
        df = _entity_stats_no_leakage(df, col, is_train)
        entity_stats[col] = _entity_stats_lookup(df, col, is_train)

    # Merge 40K IEEE-CIS columns aligned to df['txn_id']
    raw_df = _merge_enriched_columns(df, df_path_p.resolve().parent)

    # Train-only statistics for behavioral & categorical encoders
    raw_tr = raw_df.loc[is_train]
    global_amt_mean = float(raw_tr["TransactionAmt"].mean())
    prod_amt_means = (
        raw_tr.assign(_p=raw_tr["ProductCD"].fillna("unknown").astype(str))
        .groupby("_p")["TransactionAmt"]
        .mean()
        .to_dict()
    )
    r_email_freq = (
        raw_tr["R_emaildomain"].astype(object).fillna("__MISSING__").astype(str).value_counts().to_dict()
    )

    causal_df = compute_causal_behavioral_features(raw_df, global_amt_mean=global_amt_mean)

    # Numeric block
    num_dict: dict[str, np.ndarray] = {}
    amt = raw_df["TransactionAmt"].to_numpy(dtype=np.float64)
    num_dict["amount_log1p"] = np.log1p(np.maximum(0.0, amt))
    num_dict["amount_norm_raw"] = amt
    num_dict["amt_decimal_cents"] = amt - np.floor(amt)
    num_dict["timestamp_norm_raw"] = raw_df["TransactionDT"].to_numpy(dtype=np.float64)

    prod_series = raw_df["ProductCD"].fillna("unknown").astype(str)
    prod_means = prod_series.map(prod_amt_means).fillna(global_amt_mean).to_numpy(dtype=np.float64)
    num_dict["amt_to_product_ratio"] = np.clip(amt / (prod_means + 1e-6), 0.0, 50.0)

    for c in C_COLS:
        vals = raw_df[c].to_numpy(dtype=np.float64)
        num_dict[f"{c}_log1p"] = np.where(np.isnan(vals), np.nan, np.log1p(np.maximum(0.0, vals)))

    for c in D_COLS:
        vals = raw_df[c].to_numpy(dtype=np.float64)
        num_dict[f"{c}_log1p"] = np.where(np.isnan(vals), np.nan, np.log1p(np.maximum(0.0, vals)))

    dist1 = raw_df["dist1"].to_numpy(dtype=np.float64)
    num_dict["dist1_log1p"] = np.where(np.isnan(dist1), np.nan, np.log1p(np.maximum(0.0, dist1)))

    v_all_cols = [c for c in raw_df.columns if c.startswith("V")]
    num_dict["v_null_count"] = raw_df[v_all_cols].isna().sum(axis=1).to_numpy(dtype=np.float64)
    for c in V_COLS:
        num_dict[c] = raw_df[c].to_numpy(dtype=np.float64)

    for c in CARD_NUM_COLS + ID_NUM_COLS:
        num_dict[c] = raw_df[c].to_numpy(dtype=np.float64)

    r_email = raw_df["R_emaildomain"].astype(object).fillna("__MISSING__").astype(str)
    num_dict["R_emaildomain_freq"] = np.log1p(r_email.map(r_email_freq).fillna(0.0).to_numpy(dtype=np.float64))

    for c in CAUSAL_NUM_COLS:
        num_dict[c] = causal_df[c].to_numpy(dtype=np.float64)

    entity_rate_lookups: dict[str, dict[str, float]] = {}
    global_fraud_rate = float(y_arr[is_train].mean())
    for ename, raw_col in [("card", "card1"), ("address", "addr1"), ("device", "DeviceInfo"), ("email_domain", "P_emaildomain")]:
        rates, lookup, global_fraud_rate = compute_bayesian_entity_rates(
            raw_df, raw_col, is_train, alpha=15.0, temporal_causal=False
        )
        num_dict[f"{ename}_fraud_rate_smooth"] = rates
        entity_rate_lookups[ename] = lookup

    num_df = pd.DataFrame(num_dict)
    medians = {
        col: float(num_df.loc[is_train, col].median()) if num_df.loc[is_train, col].notna().any() else 0.0
        for col in num_df.columns
    }
    num_imp = num_df.fillna(medians)
    numeric_feature_names = list(num_imp.columns)

    scaler = StandardScaler()
    scaler.fit(num_imp.loc[is_train].to_numpy(dtype=np.float64))
    X_num = scaler.transform(num_imp.to_numpy(dtype=np.float64))

    # Binary indicators
    bin_dict: dict[str, np.ndarray] = {
        "is_round_amount": ((amt - np.floor(amt)) == 0).astype(np.float64),
        "has_identity_record": raw_df["DeviceType"].notna().astype(np.float64).to_numpy(),
        "has_r_emaildomain": raw_df["R_emaildomain"].notna().astype(np.float64).to_numpy(),
        "email_domains_match": (
            raw_df["P_emaildomain"].notna()
            & raw_df["R_emaildomain"].notna()
            & (raw_df["P_emaildomain"].astype(str) == raw_df["R_emaildomain"].astype(str))
        ).astype(np.float64).to_numpy(),
        "card2_isna": raw_df["card2"].isna().astype(np.float64).to_numpy(),
        "dist1_isna": raw_df["dist1"].isna().astype(np.float64).to_numpy(),
        "is_first_card_txn": causal_df["is_first_card_txn"].to_numpy(dtype=np.float64),
        "is_new_device_for_card": causal_df["is_new_device_for_card"].to_numpy(dtype=np.float64),
    }
    for c in D_MISSING_COLS:
        bin_dict[f"{c}_isna"] = raw_df[c].isna().astype(np.float64).to_numpy()
    bin_df = pd.DataFrame(bin_dict)
    binary_feature_names = list(bin_df.columns)

    # Categorical one-hot (preserving prod_, net_, ctype_ prefixes for backend/options compatibility)
    cat_df = pd.DataFrame({
        "prod": raw_df["ProductCD"].astype(object).fillna("unknown").astype(str),
        "net": raw_df["card4"].astype(object).fillna("unknown").astype(str),
        "ctype": raw_df["card6"].astype(object).fillna("unknown").astype(str),
        "DeviceType": raw_df["DeviceType"].astype(object).fillna("__MISSING__").astype(str),
        "M4": raw_df["M4"].astype(object).fillna("__MISSING__").astype(str),
        "M5": raw_df["M5"].astype(object).fillna("__MISSING__").astype(str),
        "M6": raw_df["M6"].astype(object).fillna("__MISSING__").astype(str),
    })
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(cat_df.loc[is_train])
    X_cat = ohe.transform(cat_df)
    onehot_feature_names = list(ohe.get_feature_names_out(list(cat_df.columns)))

    feature_cols = numeric_feature_names + binary_feature_names + onehot_feature_names
    X_txn = np.hstack([X_num, bin_df.to_numpy(dtype=np.float64), X_cat]).astype(np.float32)
    print(f"Feature count: {len(feature_cols)}")

    x = torch.tensor(X_txn, dtype=torch.float32)
    y = torch.tensor(y_arr, dtype=torch.long)

    # Build bidirectional edges
    num_txns = n
    offset = n
    all_src, all_dst = [], []
    entity_offsets: dict[str, int] = {}

    for col in ENTITY_COLS:
        entity_offsets[col] = offset
        valid_mask = df[col].notna().to_numpy()
        txn_nodes = torch.tensor(np.flatnonzero(valid_mask), dtype=torch.long)
        enc_values = torch.tensor(df.loc[valid_mask, f"{col}_enc"].to_numpy(), dtype=torch.long)
        entity_nodes = enc_values + offset
        all_src.extend([txn_nodes, entity_nodes])
        all_dst.extend([entity_nodes, txn_nodes])
        n_entities = len(encoders[col].classes_)
        offset += n_entities
        print(f"  {col}: {n_entities:,} unique entities, {valid_mask.sum():,} edges")

    edge_index = torch.stack([torch.cat(all_src), torch.cat(all_dst)], dim=0)
    total_entities = offset - num_txns
    entity_x = torch.zeros((total_entities, x.size(1)), dtype=torch.float32)
    x = torch.cat([x, entity_x], dim=0)
    entity_y = torch.full((total_entities,), -1, dtype=torch.long)
    y = torch.cat([y, entity_y], dim=0)

    data = Data(x=x, edge_index=edge_index, y=y)
    total = len(y)
    data.train_mask = torch.zeros(total, dtype=torch.bool)
    data.val_mask = torch.zeros(total, dtype=torch.bool)
    data.test_mask = torch.zeros(total, dtype=torch.bool)
    data.train_mask[train_idx] = True
    data.val_mask[val_idx] = True
    data.test_mask[test_idx] = True

    _validate_graph(data, num_txns, entity_offsets, encoders)

    if save:
        torch.save(data, "data/graph.pt")
        print(f"Saved graph: {data}")

    if return_context:
        # Precompute train-only card amount & device stats for inference parity
        card_grp = raw_tr.dropna(subset=["card1"]).groupby(raw_tr["card1"].astype(str))
        card_amt_stats = {
            k: (float(g["TransactionAmt"].mean()), float(g["TransactionAmt"].std()) if len(g) > 1 else 0.0)
            for k, g in card_grp
        }
        card_uniq_devs = raw_tr.dropna(subset=["card1", "DeviceInfo"]).groupby(raw_tr["card1"].astype(str))["DeviceInfo"].nunique().to_dict()
        dev_uniq_cards = raw_tr.dropna(subset=["DeviceInfo", "card1"]).groupby(raw_tr["DeviceInfo"].astype(str))["card1"].nunique().to_dict()

        extra_state = {
            "numeric_feature_names": numeric_feature_names,
            "binary_feature_names": binary_feature_names,
            "onehot_feature_names": onehot_feature_names,
            "medians": medians,
            "prod_amt_means": prod_amt_means,
            "global_amt_mean": global_amt_mean,
            "r_email_freq": r_email_freq,
            "entity_rate_lookups": entity_rate_lookups,
            "global_fraud_rate": global_fraud_rate,
            "ohe": ohe,
            "cat_cols": list(cat_df.columns),
            "card_amt_stats": card_amt_stats,
            "card_uniq_devs": card_uniq_devs,
            "dev_uniq_cards": dev_uniq_cards,
            "max_timestamp": float(raw_tr["TransactionDT"].max()),
        }
        context = {
            "scaler": scaler,
            "encoders": encoders,
            "entity_stats": entity_stats,
            "entity_offsets": entity_offsets,
            "feature_cols": feature_cols,
            "scale_cols": SCALE_COLS,
            "num_txns": num_txns,
            "data": data,
            "extra_state": extra_state,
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

    min_edge = data.edge_index.min().item()
    max_edge = data.edge_index.max().item()
    assert min_edge >= 0, f"Negative edge index: {min_edge}"
    assert max_edge < total_nodes, f"Edge index {max_edge} >= total_nodes {total_nodes}"
    assert len(data.y) == total_nodes, "Label length mismatch"
    assert data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum() == num_txns, \
        "Mask counts don't sum to num_txns"
    print("  Graph validation PASSED.")


if __name__ == "__main__":
    data, num_feat = build_graph()
    print(data)
    print(f"Train: {data.train_mask.sum()} | Val: {data.val_mask.sum()} | Test: {data.test_mask.sum()}")
