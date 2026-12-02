# Neo4j Bloom / Aura Explore Guide for FraudGraph

The FraudGraph AuraDB instance contains **45,945 nodes** and **117,162 relationships**:

| Node Label | Count | Key Properties | Caption |
|---|---:|---|---|
| `Transaction` | 40,000 | `TransactionID`, `isFraud` (`true`/`false`), `TransactionAmt`, `TransactionDT`, `ProductCD`, `card1`, `addr1` | `TXN #<TransactionID>` |
| `Device` | 670 | `DeviceInfo`, `DeviceType` | `<DeviceInfo>` |
| `Card` | 5,092 | `card1`, `card4`, `card6` | `Card <card1>` |
| `Address` | 124 | `addr1` | `Addr <addr1>` |
| `EmailDomain` | 59 | `domain` | `<domain>` |

| Relationship Type | Count | Pattern |
|---|---:|---|
| `HAS_DEVICE` | 8,160 | `(Transaction)-[:HAS_DEVICE]->(Device)` |
| `USED_CARD` | 40,000 | `(Transaction)-[:USED_CARD]->(Card)` |
| `BILLED_TO` | 35,465 | `(Transaction)-[:BILLED_TO]->(Address)` |
| `SENT_FROM` | 33,537 | `(Transaction)-[:SENT_FROM]->(EmailDomain)` |

## Why Bloom Didn't Show the Whole Graph

Neo4j Bloom / Aura Explore enforces a node display limit (typically 1,000 nodes by default) and requires a **Perspective** that maps all 5 node categories, all 4 relationship types, and bounded **Search Phrases** (Saved Cypher) for investigation. Attempting to render all 45,945 nodes at once hits the visualization limit and truncates or hides labels.

## How to Import the Perspective

1. Open **Neo4j Aura Console** → **Explore** (Bloom) for your FraudGraph instance.
2. Open the **Perspective** drawer (top-left) → **Import Perspective**.
3. Select [`neo4j/fraudgraph-bloom-perspective.json`](fraudgraph-bloom-perspective.json).
4. Set the **Node query limit** in Bloom Settings to `500`–`1000` for responsive rendering.

## Ready-to-Use Fraud Investigation Queries

Note: `isFraud` is stored as a **boolean** (`true` / `false`), not `1` / `0`.

### 1. Complete Schema Sample (all 5 labels + all 4 relationships)
```cypher
MATCH (t:Transaction)-[:HAS_DEVICE]->(d:Device),
      (t)-[:USED_CARD]->(c:Card),
      (t)-[:BILLED_TO]->(a:Address),
      (t)-[:SENT_FROM]->(e:EmailDomain)
WITH t, d, c, a, e LIMIT 25
MATCH p=(t)-[r]->(n)
RETURN p
```

### 2. Top Fraudulent Transactions & Connected Entities
```cypher
MATCH (t:Transaction {isFraud: true})
WITH t ORDER BY t.TransactionAmt DESC LIMIT 40
MATCH p=(t)-[r]->(e)
RETURN p
```

### 3. High-Risk Devices (Fraud Rings)
```cypher
MATCH (t:Transaction {isFraud: true})-[:HAS_DEVICE]->(d:Device)
WITH d, count(t) AS frauds
WHERE frauds >= 3
ORDER BY frauds DESC LIMIT 10
MATCH p=(t2:Transaction)-[:HAS_DEVICE]->(d)
RETURN p LIMIT 150
```

### 4. Inspect a Specific Transaction (2-hop Neighborhood)
```cypher
MATCH p=(t:Transaction {TransactionID: 2987781})-[*1..2]-(n)
RETURN p LIMIT 120
```
