"""
Phase 2 — Pull graph data from Neo4j into data/df.pkl.

Starts from every Transaction node (MATCH (t:Transaction)) and optionally
matches Device, Card, Address, and EmailDomain via OPTIONAL MATCH.
Produces exactly one row per Transaction, 40,000 rows total.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import get_driver  # noqa: E402


CYPHER = """
MATCH (t:Transaction)
OPTIONAL MATCH (t)-[:HAS_DEVICE]->(d:Device)
OPTIONAL MATCH (t)-[:USED_CARD]->(c:Card)
OPTIONAL MATCH (t)-[:BILLED_TO]->(a:Address)
OPTIONAL MATCH (t)-[:SENT_FROM]->(e:EmailDomain)
RETURN
    t.TransactionID   AS txn_id,
    t.TransactionAmt  AS amount,
    t.TransactionDT   AS timestamp,
    t.ProductCD       AS product,
    t.isFraud         AS fraud,
    t.card1           AS card,
    t.addr1           AS address,
    d.DeviceInfo      AS device,
    e.domain          AS email_domain,
    c.card4           AS card_network,
    c.card6           AS card_type
"""


def pull() -> pd.DataFrame:
    driver = get_driver()
    try:
        with driver.session() as session:
            result = session.run(CYPHER)
            records = [r.data() for r in result]
    finally:
        driver.close()

    if not records:
        raise RuntimeError("Neo4j returned 0 rows — is the database paused or empty?")

    df = pd.DataFrame(records)

    # ── Type coercion ─────────────────────────────────────────────────────
    df["txn_id"]    = df["txn_id"].astype(int)
    df["amount"]    = pd.to_numeric(df["amount"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["fraud"]     = df["fraud"].astype(bool)

    # card and address are numeric in the source data
    df["card"]    = pd.to_numeric(df["card"], errors="coerce")
    df["address"] = pd.to_numeric(df["address"], errors="coerce")

    # email_domain and device are strings; keep None/NaN for missing
    for str_col in ["device", "email_domain", "card_network", "card_type"]:
        df[str_col] = df[str_col].where(df[str_col].notna(), None)

    # Normalise card_type typo
    df["card_type"] = df["card_type"].replace("chare card", "charge card")

    return df


def validate(df: pd.DataFrame) -> None:
    print("\n" + "=" * 55)
    print("DATA QUALITY REPORT")
    print("=" * 55)
    print(f"  Rows:               {len(df):>8,}")
    print(f"  Unique TransactionIDs: {df['txn_id'].nunique():>5,}")
    if df["txn_id"].nunique() != len(df):
        raise RuntimeError("Duplicate TransactionIDs detected — check the Cypher query.")
    print(f"  Fraud distribution:")
    vc = df["fraud"].value_counts()
    for label, cnt in vc.items():
        print(f"    {str(label):10s}: {cnt:>6,}  ({100*cnt/len(df):.1f}%)")
    print(f"  Missing entity counts:")
    for col in ["device", "card", "address", "email_domain"]:
        missing = df[col].isna().sum()
        print(f"    {col:20s}: {missing:>6,} missing  ({100*missing/len(df):.1f}%)")
    print(f"  Entity column availability:")
    for col in ["card_network", "card_type"]:
        present = df[col].notna().sum()
        print(f"    {col:20s}: {present:>6,} present  ({100*present/len(df):.1f}%)")
    print("=" * 55)


def main():
    print("Pulling data from Neo4j...")
    df = pull()
    validate(df)

    out = ROOT / "data" / "df.pkl"
    df.to_pickle(out)
    print(f"\nSaved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
