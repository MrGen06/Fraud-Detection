"""Inference layer for the trained GraphSAGE fraud detector.

A request describes a single (potentially-new) transaction. We append it as a
new node to the cached graph, wire bidirectional edges to whichever existing
device/card/address/email-domain nodes the request names, and run a forward
pass — so the GNN actually uses the historical context of those entities,
not just the request's own features.

Key fixes vs original:
- .env loaded at import time via load_dotenv().
- _entity_node_index correctly handles int/float/str entity types.
- StandardScaler called with numpy arrays to suppress feature-name warnings.
- DECISION_THRESHOLD loaded from data/train_meta.json (validation-swept).
- Graceful handling of missing GROQ_API_KEY (no crash at startup).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

# Allow running from project root or from inside backend/
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from backend.llm.config import load_root_env  # noqa: E402
load_root_env()

from build_graph import build_graph, ENTITY_COLS, SCALE_COLS  # noqa: E402
from graph_sage import GNN  # noqa: E402

_DATA_DIR  = _PROJECT_ROOT / "data"
MODEL_PATH = str(_DATA_DIR / "model.pt")
DF_PATH    = str(_DATA_DIR / "df.pkl")
META_PATH  = _DATA_DIR / "train_meta.json"

# Decision threshold: loaded from train_meta.json if available, else 0.5
def _load_threshold() -> float:
    if META_PATH.exists():
        try:
            return float(json.loads(META_PATH.read_text()).get("decision_threshold", 0.5))
        except Exception:
            pass
    return 0.5

DECISION_THRESHOLD = _load_threshold()


# ── Consumer-mode mapping ────────────────────────────────────────────────────

MERCHANT_CATEGORY_TO_PRODUCT = {
    "shopping":     "C",
    "subscription": "R",
    "software":     "S",
    "hosting":      "H",
}

DEVICE_CATEGORY_TO_FINGERPRINT = {
    "iphone":  "iOS Device",
    "android": "SM-J700M Build/MMB29K",
    "windows": "Windows",
    "mac":     "MacOS",
    "other":   None,
}

DEVICE_CATEGORY_LABEL = {
    "iphone":  "iPhone",
    "android": "Android phone",
    "windows": "Windows PC",
    "mac":     "Mac",
    "other":   "Other / unsure",
}

MERCHANT_CATEGORY_LABEL = {
    "shopping":     "Online shopping (e.g. Amazon)",
    "subscription": "Subscription (e.g. Netflix, gym)",
    "software":     "Software / digital download",
    "hosting":      "Web hosting / cloud services",
}


@dataclass
class TransactionRequest:
    amount: float
    product: str
    card_network: str
    card_type: str
    device: Optional[str] = None
    card: Optional[str] = None
    address: Optional[str] = None
    email_domain: Optional[str] = None


@dataclass
class ConsumerRequest:
    """What a non-technical user can plausibly provide about their transaction."""
    amount: float
    email: Optional[str] = None
    device_category: str = "other"
    merchant_category: str = "shopping"
    card_network: str = "visa"
    card_type: str = "credit"

    def to_transaction_request(self) -> tuple["TransactionRequest", dict]:
        email_domain = None
        if self.email and "@" in self.email:
            email_domain = self.email.split("@", 1)[1].strip().lower()

        device  = DEVICE_CATEGORY_TO_FINGERPRINT.get(self.device_category)
        product = MERCHANT_CATEGORY_TO_PRODUCT.get(self.merchant_category, "C")

        req = TransactionRequest(
            amount=self.amount,
            product=product,
            card_network=self.card_network,
            card_type=self.card_type,
            device=device,
            card=None,
            address=None,
            email_domain=email_domain,
        )
        translation = {
            "email_to_domain": {"input": self.email, "mapped": email_domain},
            "device_to_fingerprint": {
                "input": DEVICE_CATEGORY_LABEL.get(self.device_category, self.device_category),
                "mapped": device,
            },
            "merchant_to_product": {
                "input": MERCHANT_CATEGORY_LABEL.get(self.merchant_category, self.merchant_category),
                "mapped": product,
            },
            "card_unmapped":    True,
            "address_unmapped": True,
        }
        return req, translation


@dataclass
class Engine:
    """Loaded once at server startup. Holds the model + everything needed
    to turn a TransactionRequest into a feature vector and edges."""
    model: GNN
    context: dict
    df: pd.DataFrame
    median_timestamp: float
    options: dict = field(default_factory=dict)
    entity_catalog: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "Engine":
        data, num_feat, context = build_graph(df_path=DF_PATH, save=False, return_context=True)

        meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
        hidden_ch = int(meta.get("hidden_channels", 64))
        dropout = float(meta.get("dropout", 0.3))
        model = GNN(in_channels=num_feat, hidden_channels=hidden_ch, out_channels=2, dropout=dropout)
        model.load_state_dict(torch.load(MODEL_PATH, weights_only=True, map_location="cpu"))
        model.eval()

        df = pd.read_pickle(DF_PATH)
        median_ts = float(df["timestamp"].median())

        engine = cls(model=model, context=context, df=df, median_timestamp=median_ts)
        engine.options = engine._build_options()
        engine.entity_catalog = engine._build_entity_catalog()
        return engine

    # ── Catalog helpers ──────────────────────────────────────────────────

    def _build_options(self) -> dict:
        """Categorical option lists derived from the feature columns we trained on."""
        cols = self.context["feature_cols"]
        def strip(prefix):
            return sorted(c[len(prefix):] for c in cols if c.startswith(prefix))
        return {
            "product":      strip("prod_"),
            "card_network": strip("net_"),
            "card_type":    strip("ctype_"),
        }

    def _build_entity_catalog(self) -> dict:
        """For each entity type, return a list of {value, txn_count, fraud_rate}."""
        out = {}
        for col in ENTITY_COLS:
            stats = self.context["entity_stats"][col]
            items = []
            for value, s in stats.items():
                v_str = "" if (value is None or (isinstance(value, float) and pd.isna(value))) else str(value)
                if not v_str:
                    continue
                items.append({
                    "value":      v_str,
                    "txn_count":  int(s[f"{col}_txn_count"]),
                    "fraud_rate": float(s[f"{col}_fraud_rate"]),
                })
            items.sort(key=lambda r: (-r["fraud_rate"], -r["txn_count"]))
            out[col] = items
        return out

    # ── Feature engineering for a single request ─────────────────────────

    def _entity_lookup(self, col: str, value: Optional[str]):
        """Return (txn_count, fraud_rate, was_known)."""
        if value is None or value == "" or value == "—":
            return 0.0, 0.0, False
        stats = self.context["entity_stats"][col]
        # Stats keyed by original types: str, int, float — try several casts
        candidates = [value]
        for cast in (int, float):
            try:
                candidates.append(cast(value))
            except (ValueError, TypeError):
                pass
        for k in candidates:
            if k in stats:
                s = stats[k]
                return float(s[f"{col}_txn_count"]), float(s[f"{col}_fraud_rate"]), True
        return 0.0, 0.0, False

    def _entity_node_index(self, col: str, value: Optional[str]) -> Optional[int]:
        """Existing graph node id for the named entity, or None if unseen."""
        if value is None or value == "" or value == "—":
            return None
        le = self.context["encoders"][col]
        classes = set(le.classes_)
        # Try original string, plus numeric casts stringified (to match how
        # build_graph stringifies float/int entity values)
        candidates = [value]
        for cast in (int, float):
            try:
                candidates.append(str(cast(value)))
            except (ValueError, TypeError):
                pass
        for k in candidates:
            if k in classes:
                enc = int(le.transform([k])[0])
                return self.context["entity_offsets"][col] + enc
        return None

    def _build_feature_row(self, req: TransactionRequest, lookups: dict) -> np.ndarray:
        """Construct the feature vector in the exact column order as build_graph."""
        extra = self.context.get("extra_state")
        if extra is not None:
            scaler = self.context["scaler"]
            medians = extra["medians"]
            num_names = extra["numeric_feature_names"]
            bin_names = extra["binary_feature_names"]
            ohe = extra["ohe"]

            amt = float(req.amount)
            ts = float(extra.get("max_timestamp", self.median_timestamp))
            prod = req.product or "unknown"
            prod_mean = extra["prod_amt_means"].get(prod, extra["global_amt_mean"])
            hour = (ts % 86400.0) / 3600.0

            card_key = str(req.card).strip() if req.card else None
            dev_key = str(req.device).strip() if req.device else None
            card_cnt = float(lookups["card"][0])
            dev_cnt = float(lookups["device"][0])
            addr_cnt = float(lookups["address"][0])
            email_cnt = float(lookups["email_domain"][0])

            c_mean, c_std = extra["card_amt_stats"].get(card_key, (extra["global_amt_mean"], 0.0)) if card_key else (extra["global_amt_mean"], 0.0)
            amt_ratio_card = float(np.clip(amt / (c_mean + 1e-6), 0.0, 50.0))
            amt_z_card = float(np.clip((amt - c_mean) / (c_std + 1e-6), -10.0, 10.0)) if (card_cnt >= 2 and c_std > 0) else 0.0

            g_rate = float(extra["global_fraud_rate"])
            rate_lookups = extra["entity_rate_lookups"]

            def _rate(ename: str, val: Optional[str]) -> float:
                if not val:
                    return g_rate
                lk = rate_lookups[ename]
                for cand in (str(val), f"{val}.0"):
                    if cand in lk:
                        return float(lk[cand])
                return g_rate

            raw_num = dict(medians)
            raw_num.update({
                "amount_log1p": float(np.log1p(max(0.0, amt))),
                "amount_norm_raw": amt,
                "amt_decimal_cents": float(amt - np.floor(amt)),
                "timestamp_norm_raw": ts,
                "amt_to_product_ratio": float(np.clip(amt / (prod_mean + 1e-6), 0.0, 50.0)),
                "R_emaildomain_freq": float(np.log1p(extra["r_email_freq"].get("__MISSING__", 0.0))),
                "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
                "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
                "card_prior_txn_count_log1p": float(np.log1p(card_cnt)),
                "card_txn_count_24h_log1p": 0.0,
                "card_txn_count_7d_log1p": 0.0,
                "amt_to_card_mean_ratio": amt_ratio_card,
                "amt_to_card_zscore": amt_z_card,
                "device_prior_txn_count_log1p": float(np.log1p(dev_cnt)),
                "addr_prior_txn_count_log1p": float(np.log1p(addr_cnt)),
                "email_prior_txn_count_log1p": float(np.log1p(email_cnt)),
                "card_prior_unique_devices_log1p": float(np.log1p(extra["card_uniq_devs"].get(card_key, 0))) if card_key else 0.0,
                "device_prior_unique_cards_log1p": float(np.log1p(extra["dev_uniq_cards"].get(dev_key, 0))) if dev_key else 0.0,
                "card_fraud_rate_smooth": _rate("card", req.card),
                "address_fraud_rate_smooth": _rate("address", req.address),
                "device_fraud_rate_smooth": _rate("device", req.device),
                "email_domain_fraud_rate_smooth": _rate("email_domain", req.email_domain),
            })

            num_arr = np.array([raw_num[c] for c in num_names], dtype=np.float64).reshape(1, -1)
            num_scaled = scaler.transform(num_arr).ravel()

            raw_bin = {
                "is_round_amount": 1.0 if (amt - np.floor(amt)) == 0 else 0.0,
                "has_identity_record": 1.0 if req.device else 0.0,
                "has_r_emaildomain": 0.0,
                "email_domains_match": 0.0,
                "card2_isna": 0.0,
                "dist1_isna": 1.0,
                "is_first_card_txn": 1.0 if card_cnt == 0 else 0.0,
                "is_new_device_for_card": 1.0 if (req.device and card_cnt == 0) else 0.0,
                "D4_isna": 1.0,
                "D8_isna": 1.0,
                "D10_isna": 1.0,
                "D15_isna": 1.0,
            }
            bin_arr = np.array([raw_bin[c] for c in bin_names], dtype=np.float64)

            cat_df = pd.DataFrame([{
                "prod": req.product or "unknown",
                "net": req.card_network or "unknown",
                "ctype": req.card_type or "unknown",
                "DeviceType": "__MISSING__",
                "M4": "__MISSING__",
                "M5": "__MISSING__",
                "M6": "__MISSING__",
            }])
            cat_arr = ohe.transform(cat_df).ravel()
            return np.concatenate([num_scaled, bin_arr, cat_arr]).astype(np.float32)

        feature_cols = self.context["feature_cols"]
        scaler       = self.context["scaler"]

        raw_scale = {
            "amount":               req.amount,
            "timestamp":            self.median_timestamp,
            "device_txn_count":     lookups["device"][0],
            "device_fraud_rate":    lookups["device"][1],
            "card_txn_count":       lookups["card"][0],
            "card_fraud_rate":      lookups["card"][1],
            "address_txn_count":    lookups["address"][0],
            "address_fraud_rate":   lookups["address"][1],
            "email_domain_txn_count":  lookups["email_domain"][0],
            "email_domain_fraud_rate": lookups["email_domain"][1],
        }
        # Build numpy array in SCALE_COLS order — avoids sklearn feature-name warning
        scale_arr = np.array([raw_scale[c] for c in SCALE_COLS], dtype=float).reshape(1, -1)
        scaled    = scaler.transform(scale_arr).ravel()
        norm_lookup = dict(zip([f"{c}_norm" for c in SCALE_COLS], scaled))

        row = []
        for col in feature_cols:
            if col in norm_lookup:
                row.append(norm_lookup[col])
            elif col.startswith("prod_"):
                row.append(1.0 if col == f"prod_{req.product}" else 0.0)
            elif col.startswith("net_"):
                row.append(1.0 if col == f"net_{req.card_network}" else 0.0)
            elif col.startswith("ctype_"):
                row.append(1.0 if col == f"ctype_{req.card_type}" else 0.0)
            else:
                row.append(0.0)
        return np.array(row, dtype=np.float32)

    # ── Prediction ───────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, req: TransactionRequest) -> dict:
        lookups = {col: self._entity_lookup(col, getattr(req, col)) for col in ENTITY_COLS}
        feature_row = self._build_feature_row(req, lookups)

        base: torch.Tensor       = self.context["data"].x
        base_edges: torch.Tensor = self.context["data"].edge_index
        new_idx = base.size(0)

        new_x = torch.cat([base, torch.tensor(feature_row).unsqueeze(0)], dim=0)

        linked = {}
        new_src, new_dst = [], []
        for col in ENTITY_COLS:
            node_id = self._entity_node_index(col, getattr(req, col))
            linked[col] = node_id is not None
            if node_id is not None:
                new_src.extend([new_idx, node_id])
                new_dst.extend([node_id, new_idx])

        if new_src:
            extra     = torch.tensor([new_src, new_dst], dtype=base_edges.dtype)
            new_edges = torch.cat([base_edges, extra], dim=1)
        else:
            new_edges = base_edges

        logits     = self.model(new_x, new_edges)
        probs      = F.softmax(logits[new_idx], dim=0)
        fraud_prob = float(probs[1].item())

        verdict = "FRAUD" if fraud_prob >= DECISION_THRESHOLD else "LEGIT"

        return {
            "fraud_probability": fraud_prob,
            "verdict":           verdict,
            "threshold":         DECISION_THRESHOLD,
            "explanation":       self._explain(req, lookups, linked, fraud_prob),
        }

    def _explain(self, req: TransactionRequest, lookups: dict, linked: dict, fraud_prob: float) -> dict:
        signals = []
        for col in ENTITY_COLS:
            txn_count, rate, known = lookups[col]
            value = getattr(req, col)
            if not known:
                signals.append({
                    "label":      col.replace("_", " ").title(),
                    "value":      value or "—",
                    "fraud_rate": None,
                    "txn_count":  0,
                    "note":       "Unseen — no historical context",
                    "severity":   "neutral",
                })
                continue
            severity = (
                "high"   if rate >= 0.30 else
                "medium" if rate >= 0.10 else
                "low"
            )
            signals.append({
                "label":      col.replace("_", " ").title(),
                "value":      value,
                "fraud_rate": rate,
                "txn_count":  int(txn_count),
                "note":       self._severity_note(rate, txn_count),
                "severity":   severity,
            })

        amt      = req.amount
        amt_mean = float(self.df["amount"].mean())
        amt_p99  = float(self.df["amount"].quantile(0.99))
        amount_note = None
        if amt > amt_p99:
            amount_note = f"Above 99th percentile (typical max ≈ ${amt_p99:,.0f})"
        elif amt < 5:
            amount_note = "Very small — typical of card-testing transactions"

        return {
            "signals": signals,
            "amount": {
                "value":           amt,
                "note":            amount_note,
                "population_mean": amt_mean,
                "population_p99":  amt_p99,
            },
            "summary": self._summary(fraud_prob, signals),
        }

    @staticmethod
    def _severity_note(rate: float, txn_count: int) -> str:
        pct = rate * 100
        if rate >= 0.30:
            return f"High historical fraud rate ({pct:.1f}% across {txn_count} txns)"
        if rate >= 0.10:
            return f"Elevated fraud rate ({pct:.1f}% across {txn_count} txns)"
        if txn_count >= 50:
            return f"Established entity — {pct:.2f}% fraud across {txn_count} txns"
        return f"Low volume ({txn_count} txns), {pct:.2f}% fraud"

    @staticmethod
    def _summary(fraud_prob: float, signals: list) -> str:
        high = [s for s in signals if s["severity"] == "high"]
        if fraud_prob >= 0.7 and high:
            top = ", ".join(s["label"] for s in high)
            return f"Strong fraud signal driven by historical patterns on {top}."
        if fraud_prob >= 0.4:
            return "Elevated risk — recommend manual review."
        if fraud_prob >= 0.15:
            return "Borderline — likely legitimate but worth monitoring."
        return "No significant fraud signal detected."
