"""
Phase 8 — Full pipeline orchestration.

Runs the complete training pipeline in a reproducible order:
  1. Validate the existing dataset (prepare_neo4j_data.py output)
  2. Import Neo4j graph (Card/Address/EmailDomain nodes + relationships)
  3. Verify graph schema and counts
  4. Extract graph data to data/df.pkl (pull_data.py)
  5. Build PyTorch Geometric graph (build_graph.py)
  6. Train GraphSAGE (train_gnn.py)
  7. Evaluate the model (eval.py)

Stops on the first failure. Provides informative error messages.
Skips Neo4j import if --skip-import is passed (useful when DB is already synced).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")


def run_step(name: str, script_or_callable, *args, cwd=None) -> bool:
    print("\n" + "=" * 70)
    print(f"  {name}")
    print("=" * 70)
    start = time.time()

    if callable(script_or_callable):
        try:
            script_or_callable(*args)
            elapsed = time.time() - start
            print(f"[OK] {name} completed in {elapsed:.1f}s")
            return True
        except Exception as exc:
            print(f"[FAIL] {name} failed: {exc}")
            return False

    # It's a script path
    script = str(script_or_callable)
    cmd = [PYTHON, script] + list(args)
    res = subprocess.run(cmd, cwd=str(cwd or ROOT))
    elapsed = time.time() - start
    if res.returncode == 0:
        print(f"[OK] {name} completed in {elapsed:.1f}s")
        return True
    print(f"[FAIL] {name} failed with return code {res.returncode}")
    return False


def validate_dataset() -> bool:
    """Check that the 40K sample CSVs exist and pass validation."""
    script = ROOT / "scripts" / "prepare_neo4j_data.py"
    res = subprocess.run([PYTHON, str(script), "--validate-only"], cwd=str(ROOT))
    if res.returncode != 0:
        print("ERROR: 40K sample validation failed.")
        print("Run:  python scripts/prepare_neo4j_data.py")
        return False
    return True


def verify_neo4j() -> bool:
    """Read-only verification of Neo4j counts."""
    import os
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    uri      = os.getenv("NEO4J_URI")
    user     = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    if not all([uri, user, password]):
        print("ERROR: NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD missing from .env")
        return False
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(uri, auth=(user, password))
        with driver.session() as s:
            queries = {
                "Transaction": "MATCH (n:Transaction) RETURN count(n) AS cnt",
                "Device":      "MATCH (n:Device)      RETURN count(n) AS cnt",
                "Card":        "MATCH (n:Card)         RETURN count(n) AS cnt",
                "Address":     "MATCH (n:Address)      RETURN count(n) AS cnt",
                "EmailDomain": "MATCH (n:EmailDomain)  RETURN count(n) AS cnt",
                "HAS_DEVICE":  "MATCH ()-[r:HAS_DEVICE]->() RETURN count(r) AS cnt",
                "USED_CARD":   "MATCH ()-[r:USED_CARD]->()  RETURN count(r) AS cnt",
                "BILLED_TO":   "MATCH ()-[r:BILLED_TO]->()  RETURN count(r) AS cnt",
                "SENT_FROM":   "MATCH ()-[r:SENT_FROM]->()  RETURN count(r) AS cnt",
            }
            counts = {}
            for label, q in queries.items():
                cnt = s.run(q).single()["cnt"]
                counts[label] = cnt
                print(f"  {label:20s}: {cnt:>8,}")
        driver.close()
        if counts.get("Transaction", 0) < 1000:
            print("ERROR: Too few Transaction nodes. Is AuraDB paused?")
            print("Resume it at https://console.neo4j.io/ then rerun.")
            return False
        return True
    except Exception as exc:
        print(f"ERROR connecting to Neo4j: {exc}")
        print("If AuraDB is paused, resume it at https://console.neo4j.io/")
        return False


def verify_pickle() -> bool:
    """Check that data/df.pkl has 40,000 unique rows and all entity columns."""
    pkl = ROOT / "data" / "df.pkl"
    if not pkl.exists():
        print(f"ERROR: {pkl} not found.")
        return False
    import pandas as pd
    df = pd.read_pickle(pkl)
    n = len(df)
    fraud = int(df["fraud"].sum()) if "fraud" in df.columns else -1
    unique_ids = int(df["txn_id"].nunique()) if "txn_id" in df.columns else -1
    print(f"  df.pkl: {n:,} rows, {unique_ids:,} unique txn_ids, {fraud:,} fraud")
    if n != 40_000:
        print(f"ERROR: Expected 40,000 rows in df.pkl, got {n:,}. Refusing to train on stale/incomplete data.")
        return False
    if unique_ids != n:
        print(f"ERROR: Duplicate txn_ids in df.pkl ({unique_ids:,} unique vs {n:,} rows).")
        return False
    required_cols = {"txn_id", "amount", "timestamp", "product", "fraud", "device", "card", "address", "email_domain"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"ERROR: Missing columns in df.pkl: {sorted(missing)}")
        return False
    return True


def verify_artifacts() -> bool:
    """Verify all trained model and evaluation artifacts exist and match."""
    required = ["graph.pt", "model.pt", "train_meta.json", "eval_results.json"]
    for fname in required:
        p = ROOT / "data" / fname
        if not p.exists():
            print(f"ERROR: Missing artifact {p}")
            return False
    meta = json.loads((ROOT / "data" / "train_meta.json").read_text())
    ev = json.loads((ROOT / "data" / "eval_results.json").read_text())
    if meta.get("num_features") != ev.get("num_features"):
        print(f"ERROR: Feature mismatch between train_meta ({meta.get('num_features')}) and eval_results ({ev.get('num_features')})")
        return False
    print(f"  Artifacts verified: num_features={meta.get('num_features')}, threshold={meta.get('decision_threshold')}")
    return True


def main():
    parser = argparse.ArgumentParser(description="FraudGraph end-to-end pipeline")
    parser.add_argument("--skip-import", action="store_true",
                        help="Skip Neo4j import (use when DB is already synced)")
    parser.add_argument("--skip-pull",   action="store_true",
                        help="Skip pull_data.py (use existing df.pkl)")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("  FRAUDGRAPH END-TO-END PIPELINE")
    print("=" * 70)
    total_start = time.time()

    steps = [
        ("1. Validate dataset CSV",   validate_dataset, []),
    ]

    if not args.skip_import:
        steps.append(("2. Import Neo4j graph (Card/Address/EmailDomain)",
                       ROOT / "scripts" / "neo4j_import.py", []))
    else:
        print("\n[SKIP] Neo4j import (--skip-import)")

    steps += [
        ("3. Verify Neo4j schema & counts", verify_neo4j, []),
    ]

    if not args.skip_pull:
        steps.append(("4. Extract graph data from Neo4j → df.pkl",
                       ROOT / "pull_data.py", []))
    else:
        print("\n[SKIP] pull_data.py (--skip-pull)")

    steps += [
        ("5. Verify df.pkl",           verify_pickle,     []),
        ("6. Build PyG graph",         ROOT / "build_graph.py", []),
        ("7. Train GraphSAGE model",   ROOT / "train_gnn.py", []),
        ("8. Evaluate model",          ROOT / "eval.py",   []),
        ("9. Verify saved artifacts",  verify_artifacts,  []),
    ]

    for step in steps:
        name, target, extra_args = step[0], step[1], step[2] if len(step) > 2 else []
        if callable(target):
            ok = run_step(name, target, *extra_args)
        else:
            ok = run_step(name, target, *extra_args)
        if not ok:
            print(f"\nPipeline stopped at: {name}")
            sys.exit(1)

    # Print final eval results
    eval_path = ROOT / "data" / "eval_results.json"
    if eval_path.exists():
        results = json.loads(eval_path.read_text())
        print("\n" + "=" * 70)
        print("  FINAL EVALUATION RESULTS")
        print("=" * 70)
        for k, v in results.items():
            if k != "confusion_matrix":
                print(f"  {k:30s}: {v}")

    elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"  Pipeline completed in {elapsed:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
