# FraudGraph — Fraud Detection Using Knowledge Graphs and Graph Neural Networks

> **End-to-end fraud detection pipeline:** IEEE-CIS transaction data → Neo4j knowledge graph → PyTorch Geometric GraphSAGE → FastAPI backend → React frontend.

![FraudGraph UI](webapp-hero.png)

---

## Architecture

```
IEEE-CIS CSV
      ↓
Data validation + 40K stratified sample
      ↓
Neo4j AuraDB knowledge graph
  Transaction ─[HAS_DEVICE]──▶ Device
  Transaction ─[USED_CARD]───▶ Card
  Transaction ─[BILLED_TO]───▶ Address
  Transaction ─[SENT_FROM]───▶ EmailDomain
      ↓
Graph extraction (pull_data.py)
      ↓
PyTorch Geometric graph (build_graph.py)
  - 40,000 transaction nodes + 5,945 entity nodes (45,945 total)
  - 234,324 bidirectional edges
  - 25 features (LOO leakage-free entity stats)
  - 70/10/20 stratified split (28,000 / 4,000 / 8,000)
      ↓
GraphSAGE training (train_gnn.py)
  - 2-layer, 64 hidden units
  - Class-balanced cross-entropy loss
  - Validation AUC-PR threshold sweep
      ↓
Evaluation (eval.py) → data/eval_results.json
      ↓
FastAPI backend (backend/app.py)
      ↓
React + Vite frontend (frontend/)
```

---

## Stack

| Layer | Technology |
|---|---|
| Data store | Neo4j AuraDB Free |
| GNN framework | PyTorch Geometric |
| Model | GraphSAGE (2-layer, 64 hidden) |
| Backend | FastAPI + uvicorn |
| Frontend | React 18 + Vite + Tailwind CSS |
| LLM explainer | HuggingFace Router (optional) |
| Python | 3.11 |

---

## Prerequisites

- Python 3.11 virtual environment at `.venv/`
- Node.js 18+ (for frontend build)
- Neo4j AuraDB Free instance (free at https://neo4j.com/cloud/platform/aura-graph-database/)
- IEEE-CIS Fraud Detection dataset CSV files in `data/`

---

## Environment Configuration

Copy `.env.example` to `.env` and fill in your values:

```env
NEO4J_URI=neo4j+s://<your-instance-id>.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=<your-password>

# ==========================================
# LLM CONFIGURATION (Groq)
# ==========================================
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_<your-groq-api-key>
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_MAX_TOKENS=2048
LLM_TEMPERATURE=0.2
LLM_TIMEOUT=60
LLM_MAX_RETRIES=0
LLM_REASONING_EFFORT=medium
```

> The backend starts and all fraud-scoring endpoints work without `GROQ_API_KEY`. Only `/api/explain` requires it. If missing, `/api/explain` returns a structured SSE error event rather than crashing.
>
> **Centralized LLM Configuration**: All LLM settings are loaded once from the root `.env` regardless of working directory. To switch models (e.g., to `llama-3.3-70b-versatile`) or adjust `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT`, `LLM_MAX_RETRIES`, or `LLM_REASONING_EFFORT` (`low` | `medium` | `high` for `gpt-oss` models), edit `.env` and restart `uvicorn`.
>
> **Groq Rate-Limit & Error Notes**: `openai/gpt-oss-120b` free-tier limits are 30 RPM / 1,000 RPD and 8,000 TPM / 200,000 TPD. Common SSE error codes surfaced in the UI include `missing_token` (missing `GROQ_API_KEY`), `invalid_token` (401), `rate_limit` (429), `model_not_found` (404), `unsupported_parameters` (400/422), and `timeout`.

---

## Setup

### 1. Prepare the 40K sample (one-time)

```powershell
.venv\Scripts\python.exe scripts\prepare_neo4j_data.py
```

Produces:
- `data/neo4j_import/train_transaction.csv` — 40,000 transactions
- `data/neo4j_import/train_identity.csv`    — matching identity rows

### 2. Import the knowledge graph into Neo4j

```powershell
.venv\Scripts\python.exe scripts\neo4j_import.py
```

This is **idempotent** — safe to run multiple times. Imports Card, Address and EmailDomain nodes and their relationships to existing Transaction + Device nodes.

### 3. Run the full pipeline (pull → build → train → eval)

```powershell
.venv\Scripts\python.exe run_full_pipeline.py
```

Or step by step:

```powershell
# Pull graph data from Neo4j
.venv\Scripts\python.exe pull_data.py

# Build PyTorch Geometric graph
.venv\Scripts\python.exe build_graph.py

# Train GraphSAGE (200 epochs)
.venv\Scripts\python.exe train_gnn.py

# Evaluate on held-out test set
.venv\Scripts\python.exe eval.py
```

---

## Launching FraudGraph Locally

### Backend

```powershell
Set-Location "c:\Users\gouta\Desktop\Fraud-Detection"
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

The API is available at http://127.0.0.1:8000  
Interactive docs: http://127.0.0.1:8000/docs

### Frontend (development)

```powershell
Set-Location "c:\Users\gouta\Desktop\Fraud-Detection\frontend"
npm run dev
```

Open http://localhost:5173

### Frontend (production build)

```powershell
Set-Location "c:\Users\gouta\Desktop\Fraud-Detection\frontend"
npm run build
```

Outputs to `frontend/dist/`.

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness probe + model_loaded flag |
| GET | `/api/eval` | Latest evaluation metrics (JSON) |
| GET | `/api/options` | Categorical dropdown values |
| GET | `/api/entities/{kind}` | Entity catalog with fraud rates; supports `?q=` search |
| POST | `/api/predict` | Analyst-mode prediction |
| GET | `/api/consumer/options` | Consumer-mode dropdown values |
| POST | `/api/consumer/predict` | Consumer-mode prediction + mapping |
| POST | `/api/explain/evidence` | Evidence packet for the LLM |
| POST | `/api/explain` | SSE LLM explanation stream via Groq (requires `GROQ_API_KEY`) |

---

## Model Performance

Metrics below are from the final **40,000-transaction** stratified graph (`45,945` total nodes, `234,324` directed edges, `25` features, `28,000 / 4,000 / 8,000` train/val/test split) evaluated on the untouched 8,000-transaction test partition (`280` fraud, `3.5%` prevalence):

| Metric | 40K Full Graph (Test Set) |
|---|---|
| ROC-AUC | 0.7728 |
| AUC-PR | 0.1602 |
| Precision (fraud) | 0.2327 |
| Recall (fraud) | 0.2286 |
| F1-score (fraud) | 0.2306 |
| Decision Threshold | 0.805 (validation sweep) |
| Confusion Matrix | `[[7509, 211], [216, 64]]` |
| Test size | 8,000 (7,720 legit / 280 fraud) |

---

## Knowledge Graph Schema

```
(Transaction)-[:HAS_DEVICE]→(Device)
(Transaction)-[:USED_CARD]→(Card)
(Transaction)-[:BILLED_TO]→(Address)
(Transaction)-[:SENT_FROM]→(EmailDomain)
```

### Neo4j Verification Queries (read-only)

```cypher
MATCH (n:Transaction)       RETURN count(n)  // 40,000
MATCH (n:Device)            RETURN count(n)  // 670
MATCH (n:Card)              RETURN count(n)  // 5,092
MATCH (n:Address)           RETURN count(n)  // 124
MATCH (n:EmailDomain)       RETURN count(n)  // 59
MATCH ()-[r:HAS_DEVICE]->() RETURN count(r)  // 8,160
MATCH ()-[r:USED_CARD]->()  RETURN count(r)  // 40,000
MATCH ()-[r:BILLED_TO]->()  RETURN count(r)  // 35,465
MATCH ()-[r:SENT_FROM]->()  RETURN count(r)  // 33,537
```

---

## Feature Engineering

25 features per transaction node:

| Group | Features |
|---|---|
| Scaled numeric (10) | `amount_norm`, `timestamp_norm`, + 4 entity `txn_count_norm` + 4 entity `fraud_rate_norm` |
| Product one-hot (5) | `prod_C`, `prod_H`, `prod_R`, `prod_S`, `prod_W` |
| Card network one-hot (5) | `net_american express`, `net_discover`, `net_mastercard`, `net_unknown`, `net_visa` |
| Card type one-hot (5) | `ctype_charge card`, `ctype_credit`, `ctype_debit`, `ctype_debit or credit`, `ctype_unknown` |

**Leakage prevention:** Entity fraud-rate features use leave-one-out for training rows and training-partition statistics for validation/test rows. The entity's own fraud label never inflates its own fraud-rate feature.

---

## Running Tests

```powershell
# Unit / regression tests (no server needed)
.venv\Scripts\python.exe tests\test_fraudgraph.py

# Full endpoint integration tests (starts and stops a real server)
.venv\Scripts\python.exe tests\test_endpoints.py
```

---

## Project Structure

```
Fraud-Detection/
├── data/
│   ├── neo4j_import/        # 40K CSV sample for Neo4j import
│   ├── df.pkl               # Extracted graph data (40K rows)
│   ├── graph.pt             # PyTorch Geometric Data object
│   ├── model.pt             # Trained GraphSAGE checkpoint
│   ├── train_meta.json      # Training metadata + threshold
│   └── eval_results.json    # Test-set evaluation metrics
├── scripts/
│   ├── prepare_neo4j_data.py  # Creates 40K stratified sample
│   └── neo4j_import.py        # Imports Card/Address/EmailDomain into Neo4j
├── backend/
│   ├── app.py               # FastAPI application
│   ├── inference.py         # Engine class + feature engineering
│   └── llm/
│       ├── client.py        # HuggingFace Router streaming client
│       ├── prompts.py       # System prompt + evidence renderer
│       └── retrieval.py     # Evidence packet builder
├── frontend/
│   └── src/                 # React components
├── tests/
│   ├── test_fraudgraph.py   # Unit / regression tests
│   └── test_endpoints.py    # Live endpoint integration tests
├── build_graph.py           # PyG graph construction (leakage-free)
├── pull_data.py             # Neo4j → df.pkl extraction
├── train_gnn.py             # GraphSAGE training
├── eval.py                  # Test-set evaluation
├── graph_sage.py            # GNN model definition
├── run_pipeline.py          # Orchestrated pipeline runner
├── run_full_pipeline.py     # Neo4j-aware full pipeline
├── config.py                # Neo4j driver factory
└── .env.example             # Environment variable template
```

---

## Notes

- **No Docker, Redis, or Kafka** — this is a local MVP.
- **Neo4j AuraDB Free** has a storage limit; the 40K sample is designed to fit within it.
- **LLM explanations are optional** — the entire prediction pipeline works without `GROQ_API_KEY`.
- The old `df.pkl` (8,160 rows, device-linked only) is superseded after running `pull_data.py` with a live AuraDB.
