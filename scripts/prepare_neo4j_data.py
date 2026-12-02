"""
Phase 2 — Prepare and validate the 40,000-transaction stratified Neo4j import sample.

Preserves the existing 40K stratified sample (RANDOM_STATE = 42) and validates:
  - Required source columns
  - Unique TransactionIDs
  - Valid binary isFraud labels (no nulls)
  - Identity matching statistics
  - Missing graph identifier counts (never blindly imputed)

Usage:
    python scripts/prepare_neo4j_data.py                # validate existing sample or generate if missing
    python scripts/prepare_neo4j_data.py --validate-only
    python scripts/prepare_neo4j_data.py --force        # regenerate from raw CSVs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = DATA_DIR / "neo4j_import"

TRANSACTION_FILE = DATA_DIR / "train_transaction.csv"
IDENTITY_FILE = DATA_DIR / "train_identity.csv"

SAMPLE_SIZE = 40_000
CHUNK_SIZE = 50_000
RANDOM_STATE = 42

REQUIRED_TXN_COLS = [
    "TransactionID",
    "isFraud",
    "TransactionAmt",
    "TransactionDT",
    "ProductCD",
    "card1",
    "card4",
    "card6",
    "addr1",
    "P_emaildomain",
]
REQUIRED_ID_COLS = ["TransactionID", "DeviceInfo", "DeviceType"]


def validate_sample(txn_csv: Path, id_csv: Path) -> None:
    """Validate the 40K sample CSVs and print clear data-quality statistics."""
    if not txn_csv.exists():
        raise FileNotFoundError(f"Missing transaction sample CSV: {txn_csv}")
    if not id_csv.exists():
        raise FileNotFoundError(f"Missing identity sample CSV: {id_csv}")

    txn_cols = pd.read_csv(txn_csv, nrows=0).columns.tolist()
    missing_txn_cols = [c for c in REQUIRED_TXN_COLS if c not in txn_cols]
    if missing_txn_cols:
        raise ValueError(f"Missing required transaction columns: {missing_txn_cols}")

    id_cols = pd.read_csv(id_csv, nrows=0).columns.tolist()
    missing_id_cols = [c for c in REQUIRED_ID_COLS if c not in id_cols]
    if missing_id_cols:
        raise ValueError(f"Missing required identity columns: {missing_id_cols}")

    df_txn = pd.read_csv(txn_csv, usecols=REQUIRED_TXN_COLS)
    df_id = pd.read_csv(id_csv, usecols=REQUIRED_ID_COLS)

    n_rows = len(df_txn)
    n_unique = df_txn["TransactionID"].nunique()
    if n_rows != SAMPLE_SIZE:
        raise ValueError(f"Expected {SAMPLE_SIZE:,} rows in {txn_csv}, found {n_rows:,}")
    if n_unique != n_rows:
        raise ValueError(f"Duplicate TransactionIDs in {txn_csv}: {n_unique:,} unique vs {n_rows:,} rows")

    if df_txn["isFraud"].isna().any():
        raise ValueError("Null values found in isFraud")
    invalid_labels = set(df_txn["isFraud"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Invalid isFraud labels found: {invalid_labels}")

    n_id_unique = df_id["TransactionID"].nunique()
    if n_id_unique != len(df_id):
        raise ValueError(f"Duplicate TransactionIDs in {id_csv}: {n_id_unique:,} unique vs {len(df_id):,} rows")

    matched_ids = set(df_txn["TransactionID"]).intersection(set(df_id["TransactionID"]))
    fraud_counts = df_txn["isFraud"].value_counts().to_dict()

    print("\n" + "=" * 60)
    print("40K STRATIFIED SAMPLE — DATA QUALITY REPORT")
    print("=" * 60)
    print(f"  Transaction CSV rows     : {n_rows:,}")
    print(f"  Unique TransactionIDs    : {n_unique:,}")
    print(f"  Legitimate (isFraud=0)   : {fraud_counts.get(0, 0):,}")
    print(f"  Fraudulent (isFraud=1)   : {fraud_counts.get(1, 0):,}")
    print(f"  Identity CSV rows        : {len(df_id):,}")
    print(f"  Matched identity records : {len(matched_ids):,}")
    print("\n  Missing graph identifiers (kept as NaN, not imputed):")
    for col in ["card1", "addr1", "P_emaildomain"]:
        miss = int(df_txn[col].isna().sum())
        print(f"    {col:20s}: {miss:>6,} missing ({100 * miss / n_rows:.1f}%)")
    dev_miss = int(df_id["DeviceInfo"].isna().sum())
    print(f"    {'DeviceInfo (in id)':20s}: {dev_miss:>6,} missing ({100 * dev_miss / len(df_id):.1f}% of identity rows)")
    print("=" * 60)


def generate_sample() -> None:
    """Create the reproducible 40K stratified sample from the raw IEEE-CIS CSVs."""
    if not TRANSACTION_FILE.exists() or not IDENTITY_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset CSVs not found in {DATA_DIR}. Do not delete them; ensure train_transaction.csv and train_identity.csv exist."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Reading transaction IDs and fraud labels...")

    labels = pd.read_csv(TRANSACTION_FILE, usecols=["TransactionID", "isFraud"])
    sampled, _ = train_test_split(
        labels,
        train_size=SAMPLE_SIZE,
        stratify=labels["isFraud"],
        random_state=RANDOM_STATE,
    )
    selected_ids = set(sampled["TransactionID"].astype(int))
    print(f"Selected transactions: {len(selected_ids):,}")
    print("Fraud distribution:")
    print(sampled["isFraud"].value_counts())

    transaction_output = OUTPUT_DIR / "train_transaction.csv"
    first_chunk = True
    transaction_count = 0
    print("\nFiltering transaction data...")
    for chunk in pd.read_csv(TRANSACTION_FILE, chunksize=CHUNK_SIZE):
        filtered = chunk[chunk["TransactionID"].isin(selected_ids)]
        if not filtered.empty:
            filtered.to_csv(
                transaction_output,
                index=False,
                mode="w" if first_chunk else "a",
                header=first_chunk,
            )
            transaction_count += len(filtered)
            first_chunk = False

    identity_output = OUTPUT_DIR / "train_identity.csv"
    first_chunk = True
    identity_count = 0
    print("\nFiltering identity data...")
    for chunk in pd.read_csv(IDENTITY_FILE, chunksize=CHUNK_SIZE):
        filtered = chunk[chunk["TransactionID"].isin(selected_ids)]
        if not filtered.empty:
            filtered.to_csv(
                identity_output,
                index=False,
                mode="w" if first_chunk else "a",
                header=first_chunk,
            )
            identity_count += len(filtered)
            first_chunk = False

    print("\nDataset preparation complete.")
    print(f"Transactions exported: {transaction_count:,}")
    print(f"Identity rows exported: {identity_count:,}")
    print(f"Output directory: {OUTPUT_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate the 40K FraudGraph sample")
    parser.add_argument("--validate-only", action="store_true", help="Only validate existing 40K CSVs")
    parser.add_argument("--force", action="store_true", help="Regenerate 40K CSVs from raw data")
    args = parser.parse_args()

    txn_csv = OUTPUT_DIR / "train_transaction.csv"
    id_csv = OUTPUT_DIR / "train_identity.csv"

    if args.force:
        generate_sample()
    elif not args.validate_only and (not txn_csv.exists() or not id_csv.exists()):
        generate_sample()

    validate_sample(txn_csv, id_csv)


if __name__ == "__main__":
    main()
