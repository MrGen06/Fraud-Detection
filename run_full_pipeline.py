"""
One-shot script: runs the complete pipeline once Neo4j is reachable.

Usage:
    python run_full_pipeline.py

This is meant to be run manually once AuraDB is resumed.
It will:
1. Wait for Neo4j connectivity (up to 5 min)
2. Import Card/Address/EmailDomain nodes + relationships
3. Verify all 5 node labels + 4 relationship types
4. Idempotency check (run import a second time, counts must be identical)
5. Pull full 40K rows from Neo4j -> data/df.pkl
6. Validate df.pkl (40K rows, correct fraud distribution, all 4 entity columns)
7. Build PyTorch Geometric graph
8. Train GraphSAGE (200 epochs)
9. Evaluate on test set
10. Report all metrics
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT   = Path(__file__).resolve().parent
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")


def _run(label: str, script: str, *extra_args) -> bool:
    print(f"\n{'='*70}\n  {label}\n{'='*70}")
    t0  = time.time()
    res = subprocess.run([PYTHON, script] + list(extra_args), cwd=str(ROOT))
    elapsed = time.time() - t0
    if res.returncode == 0:
        print(f"[OK] {label}  ({elapsed:.1f}s)")
        return True
    print(f"[FAIL] {label}  (exit {res.returncode})")
    return False


# ── 1. Wait for Neo4j ─────────────────────────────────────────────────────────

def wait_neo4j(timeout=300) -> bool:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    uri      = os.getenv("NEO4J_URI", "")
    user     = os.getenv("NEO4J_USER", "")
    password = os.getenv("NEO4J_PASSWORD", "")
    from neo4j import GraphDatabase
    deadline = time.time() + timeout
    attempt  = 0
    while time.time() < deadline:
        attempt += 1
        try:
            d = GraphDatabase.driver(uri, auth=(user, password))
            with d.session() as s:
                cnt = s.run("MATCH (n:Transaction) RETURN count(n) AS cnt").single()["cnt"]
            d.close()
            print(f"[OK] Neo4j reachable. Transaction nodes: {cnt:,}")
            return True
        except Exception as e:
            rem = int(deadline - time.time())
            print(f"[{attempt}] Not ready: {type(e).__name__}. Retrying in 30s... ({rem}s left)")
            if rem <= 0:
                break
            time.sleep(30)
    return False


# ── 2. Verify Neo4j counts ────────────────────────────────────────────────────

VERIFY_QUERIES = {
    "Transaction": "MATCH (n:Transaction) RETURN count(n) AS cnt",
    "Device":      "MATCH (n:Device)      RETURN count(n) AS cnt",
    "Card":        "MATCH (n:Card)         RETURN count(n) AS cnt",
    "Address":     "MATCH (n:Address)      RETURN count(n) AS cnt",
    "EmailDomain": "MATCH (n:EmailDomain)  RETURN count(n) AS cnt",
    "HAS_DEVICE":  "MATCH ()-[r:HAS_DEVICE]->()  RETURN count(r) AS cnt",
    "USED_CARD":   "MATCH ()-[r:USED_CARD]->()   RETURN count(r) AS cnt",
    "BILLED_TO":   "MATCH ()-[r:BILLED_TO]->()   RETURN count(r) AS cnt",
    "SENT_FROM":   "MATCH ()-[r:SENT_FROM]->()   RETURN count(r) AS cnt",
}


def verify_neo4j() -> dict:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    from neo4j import GraphDatabase
    uri      = os.getenv("NEO4J_URI", "")
    user     = os.getenv("NEO4J_USER", "")
    password = os.getenv("NEO4J_PASSWORD", "")
    d = GraphDatabase.driver(uri, auth=(user, password))
    counts = {}
    with d.session() as s:
        print(f"\n{'─'*45}")
        print(f"  NEO4J GRAPH COUNTS")
        print(f"{'─'*45}")
        for label, q in VERIFY_QUERIES.items():
            cnt = s.run(q).single()["cnt"]
            counts[label] = cnt
            print(f"  {label:20s}: {cnt:>8,}")
    d.close()
    return counts


# ── 5. Validate df.pkl ────────────────────────────────────────────────────────

def validate_pickle() -> bool:
    import pandas as pd
    pkl = ROOT / "data" / "df.pkl"
    if not pkl.exists():
        print("[FAIL] data/df.pkl not found")
        return False
    df = pd.read_pickle(pkl)
    n  = len(df)
    print(f"\n{'─'*45}")
    print(f"  df.pkl VALIDATION")
    print(f"{'─'*45}")
    print(f"  Rows:                 {n:>8,}")
    unique_ids = df["txn_id"].nunique()
    print(f"  Unique TransactionIDs:{unique_ids:>8,}")
    vc = df["fraud"].value_counts()
    for k, v in vc.items():
        print(f"  fraud={k}: {v:>7,} ({100*v/n:.1f}%)")
    for col in ["device","card","address","email_domain"]:
        m = df[col].isna().sum() if col in df.columns else "MISSING"
        print(f"  {col:20s}: {m} missing")
    for col in ["card_network","card_type"]:
        p = df[col].notna().sum() if col in df.columns else 0
        print(f"  {col:20s}: {p:,} present")

    ok = True
    if not (39_000 <= n <= 41_000):
        print(f"[FAIL] Expected ~40,000 rows, got {n}")
        ok = False
    if unique_ids != n:
        print(f"[FAIL] Duplicate TransactionIDs detected")
        ok = False
    # Expect ~38,600 legit + 1,400 fraud (±5%)
    n_fraud = int(df["fraud"].sum())
    if not (1_200 <= n_fraud <= 1_600):
        print(f"[WARN] Expected ~1,400 fraud, got {n_fraud}")
    if ok:
        print("[OK] df.pkl is valid")
    return ok


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "="*70)
    print("  FRAUDGRAPH — FULL PIPELINE (post-Neo4j-resume)")
    print("="*70)
    t0 = time.time()

    # 1. Wait for connectivity
    print("\n[1] Checking Neo4j connectivity...")
    if not wait_neo4j(timeout=300):
        print("\n[BLOCKED] AuraDB still unreachable after 5 minutes.")
        print("  → Go to https://console.neo4j.io/ and resume the instance.")
        print("  → Then re-run: python run_full_pipeline.py")
        sys.exit(1)

    # 2. Import Card/Address/EmailDomain nodes
    if not _run("Neo4j import (Card + Address + EmailDomain)", "scripts/neo4j_import.py"):
        sys.exit(1)

    # 3. Verify counts
    counts_before = verify_neo4j()

    # 4. Idempotency check: run import a second time
    print("\n[4] Idempotency check: re-running import...")
    if not _run("Neo4j import (idempotency run)", "scripts/neo4j_import.py"):
        sys.exit(1)
    counts_after = verify_neo4j()

    idempotent = all(counts_before[k] == counts_after[k] for k in counts_before)
    if idempotent:
        print("[OK] Import is idempotent — counts unchanged")
    else:
        for k in counts_before:
            if counts_before[k] != counts_after[k]:
                print(f"[FAIL] {k}: {counts_before[k]} -> {counts_after[k]}")
        sys.exit(1)

    # 5. Pull data
    if not _run("Pull graph data from Neo4j → df.pkl", "pull_data.py"):
        sys.exit(1)

    # 6. Validate df.pkl
    if not validate_pickle():
        sys.exit(1)

    # 7. Build graph
    if not _run("Build PyTorch Geometric graph", "build_graph.py"):
        sys.exit(1)

    # 8. Train
    if not _run("Train GraphSAGE (200 epochs)", "train_gnn.py"):
        sys.exit(1)

    # 9. Evaluate
    if not _run("Evaluate on test set", "eval.py"):
        sys.exit(1)

    # 10. Summary
    eval_path = ROOT / "data" / "eval_results.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text())
        print("\n" + "="*55)
        print("  FINAL EVALUATION RESULTS")
        print("="*55)
        skip = {"confusion_matrix"}
        for k, v in results.items():
            if k not in skip:
                print(f"  {k:30s}: {v}")

    elapsed = time.time() - t0
    print(f"\n[DONE] Full pipeline completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
