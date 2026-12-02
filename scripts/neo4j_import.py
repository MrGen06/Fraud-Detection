"""
Neo4j knowledge graph import script — Phase 1.

Imports Card, Address and EmailDomain nodes plus their relationships to
existing Transaction nodes. Transaction and Device nodes are preserved.
Idempotent: safe to run more than once (uses MERGE throughout).

Usage:
    python scripts/neo4j_import.py [--dry-run]

Requirements:
    - NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD in .env
    - data/neo4j_import/train_transaction.csv must exist (created by prepare_neo4j_data.py)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
TRANSACTION_CSV = ROOT / "data" / "neo4j_import" / "train_transaction.csv"

BATCH_SIZE = 500


def get_driver(uri: str, user: str, password: str):
    return GraphDatabase.driver(uri, auth=(user, password))


def run_query(session, query: str, parameters: dict | None = None):
    result = session.run(query, parameters or {})
    return result.consume()


# ── Schema setup ─────────────────────────────────────────────────────────────

CONSTRAINTS = [
    "CREATE CONSTRAINT card_id IF NOT EXISTS FOR (c:Card) REQUIRE c.card1 IS UNIQUE",
    "CREATE CONSTRAINT address_id IF NOT EXISTS FOR (a:Address) REQUIRE a.addr1 IS UNIQUE",
    "CREATE CONSTRAINT email_id IF NOT EXISTS FOR (e:EmailDomain) REQUIRE e.domain IS UNIQUE",
    # Existing constraints (idempotent)
    "CREATE CONSTRAINT txn_id IF NOT EXISTS FOR (t:Transaction) REQUIRE t.TransactionID IS UNIQUE",
]


def create_constraints(session):
    for q in CONSTRAINTS:
        try:
            session.run(q)
        except Exception as exc:
            print(f"  [WARN] Constraint: {exc}")
    print("  Constraints applied.")


# ── Card import ───────────────────────────────────────────────────────────────

CARD_MERGE = """
UNWIND $rows AS row
// Only merge Card when card1 is present
MERGE (c:Card {card1: row.card1})
  ON CREATE SET c.card4 = row.card4,
               c.card6 = row.card6
// Link to Transaction (which must already exist)
WITH c, row
MATCH (t:Transaction {TransactionID: row.txn_id})
MERGE (t)-[:USED_CARD]->(c)
"""


def _normalize_id(val) -> str | None:
    """Normalize numeric/string identifiers consistently (e.g. 330.0 -> '330')."""
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "unknown"}:
        return None
    try:
        f = float(s)
        if f.is_integer():
            return str(int(f))
    except ValueError:
        pass
    return s


def import_cards(session, df: pd.DataFrame, dry_run: bool = False):
    card_df = df[["TransactionID", "card1", "card4", "card6"]].copy()
    card_df["card1_norm"] = card_df["card1"].apply(_normalize_id)
    card_df = card_df.dropna(subset=["card1_norm"])
    card_df["card4"] = card_df["card4"].where(card_df["card4"].notna(), None)
    card_df["card6"] = card_df["card6"].replace("chare card", "charge card")
    card_df["card6"] = card_df["card6"].where(card_df["card6"].notna(), None)
    rows = [
        {
            "txn_id": int(r["TransactionID"]),
            "card1": r["card1_norm"],
            "card4": r["card4"] if pd.notna(r["card4"]) else None,
            "card6": r["card6"] if pd.notna(r["card6"]) else None,
        }
        for _, r in card_df.iterrows()
    ]
    if dry_run:
        print(f"  [DRY-RUN] Would import {len(rows)} card rows")
        return len(rows)
    total = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i: i + BATCH_SIZE]
        summary = session.run(CARD_MERGE, rows=batch).consume()
        total += len(batch)
    print(f"  Imported {total} card-transaction pairs")
    return total


# ── Address import ────────────────────────────────────────────────────────────

ADDRESS_MERGE = """
UNWIND $rows AS row
MERGE (a:Address {addr1: row.addr1})
WITH a, row
MATCH (t:Transaction {TransactionID: row.txn_id})
MERGE (t)-[:BILLED_TO]->(a)
"""


def import_addresses(session, df: pd.DataFrame, dry_run: bool = False):
    addr_df = df[["TransactionID", "addr1"]].copy()
    addr_df["addr1_norm"] = addr_df["addr1"].apply(_normalize_id)
    addr_df = addr_df.dropna(subset=["addr1_norm"])
    rows = [
        {"txn_id": int(r["TransactionID"]), "addr1": r["addr1_norm"]}
        for _, r in addr_df.iterrows()
    ]
    if dry_run:
        print(f"  [DRY-RUN] Would import {len(rows)} address rows")
        return len(rows)
    total = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i: i + BATCH_SIZE]
        session.run(ADDRESS_MERGE, rows=batch).consume()
        total += len(batch)
    print(f"  Imported {total} address-transaction pairs")
    return total


# ── EmailDomain import ────────────────────────────────────────────────────────

EMAIL_MERGE = """
UNWIND $rows AS row
MERGE (e:EmailDomain {domain: row.domain})
WITH e, row
MATCH (t:Transaction {TransactionID: row.txn_id})
MERGE (t)-[:SENT_FROM]->(e)
"""


def import_email_domains(session, df: pd.DataFrame, dry_run: bool = False):
    email_df = df[["TransactionID", "P_emaildomain"]].copy()
    email_df = email_df.dropna(subset=["P_emaildomain"])
    email_df["P_emaildomain"] = (
        email_df["P_emaildomain"].astype(str).str.strip().str.lower()
    )
    # Remove blanks
    email_df = email_df[email_df["P_emaildomain"] != ""]
    rows = [
        {"txn_id": int(r["TransactionID"]), "domain": r["P_emaildomain"]}
        for _, r in email_df.iterrows()
    ]
    if dry_run:
        print(f"  [DRY-RUN] Would import {len(rows)} email-domain rows")
        return len(rows)
    total = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i: i + BATCH_SIZE]
        session.run(EMAIL_MERGE, rows=batch).consume()
        total += len(batch)
    print(f"  Imported {total} email-domain-transaction pairs")
    return total


# ── Verification queries ──────────────────────────────────────────────────────

VERIFY_QUERIES = {
    "Transaction nodes": "MATCH (n:Transaction) RETURN count(n) AS cnt",
    "Device nodes":      "MATCH (n:Device) RETURN count(n) AS cnt",
    "Card nodes":        "MATCH (n:Card) RETURN count(n) AS cnt",
    "Address nodes":     "MATCH (n:Address) RETURN count(n) AS cnt",
    "EmailDomain nodes": "MATCH (n:EmailDomain) RETURN count(n) AS cnt",
    "HAS_DEVICE rels":   "MATCH ()-[r:HAS_DEVICE]->() RETURN count(r) AS cnt",
    "USED_CARD rels":    "MATCH ()-[r:USED_CARD]->() RETURN count(r) AS cnt",
    "BILLED_TO rels":    "MATCH ()-[r:BILLED_TO]->() RETURN count(r) AS cnt",
    "SENT_FROM rels":    "MATCH ()-[r:SENT_FROM]->() RETURN count(r) AS cnt",
}


def verify(session):
    print("\n" + "=" * 50)
    print("NEO4J GRAPH VERIFICATION")
    print("=" * 50)
    results = {}
    for label, query in VERIFY_QUERIES.items():
        cnt = session.run(query).single()["cnt"]
        print(f"  {label:30s}: {cnt:>8,d}")
        results[label] = cnt
    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Import Card/Address/EmailDomain into Neo4j")
    parser.add_argument("--dry-run", action="store_true", help="Print counts without writing")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")

    if not all([uri, user, password]):
        sys.exit("ERROR: NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD must be set in .env")

    if not TRANSACTION_CSV.exists():
        sys.exit(f"ERROR: {TRANSACTION_CSV} not found. Run scripts/prepare_neo4j_data.py first.")

    print(f"Loading {TRANSACTION_CSV} ...")
    # Only load the columns we need to keep memory low
    needed_cols = ["TransactionID", "card1", "card4", "card6", "addr1", "P_emaildomain"]
    available = pd.read_csv(TRANSACTION_CSV, nrows=0).columns.tolist()
    use_cols = [c for c in needed_cols if c in available]
    df = pd.read_csv(TRANSACTION_CSV, usecols=use_cols)
    print(f"  Loaded {len(df):,} rows with columns: {use_cols}")

    # Data quality report
    print("\nData quality:")
    for col in ["card1", "addr1", "P_emaildomain"]:
        if col in df.columns:
            present = df[col].notna().sum()
            print(f"  {col}: {present:,} / {len(df):,} present ({100*present/len(df):.1f}%)")

    driver = get_driver(uri, user, password)
    try:
        with driver.session() as session:
            # Verify connection
            session.run("RETURN 1").single()
            print("\nConnected to Neo4j AuraDB.")

            if not args.dry_run:
                print("\nApplying constraints...")
                create_constraints(session)

            print("\nImporting Card nodes and USED_CARD relationships...")
            import_cards(session, df, dry_run=args.dry_run)

            print("\nImporting Address nodes and BILLED_TO relationships...")
            import_addresses(session, df, dry_run=args.dry_run)

            print("\nImporting EmailDomain nodes and SENT_FROM relationships...")
            import_email_domains(session, df, dry_run=args.dry_run)

            if not args.dry_run:
                verify(session)

    except Exception as exc:
        print(f"\nERROR: {exc}")
        print("\nIf AuraDB is paused, resume it at https://console.neo4j.io/ and re-run.")
        sys.exit(1)
    finally:
        driver.close()

    print("\nImport complete.")


if __name__ == "__main__":
    main()
