"""
ml_engine.py - Unsupervised Isolation Forest Anomaly Detection & Model Evaluation.

Features:
- Extracts transaction and behavioral features from persistent SQLite records.
- Trains an Isolation Forest model to detect multivariate statistical outliers.
- Evaluates model performance against synthetic ground truth labels (Precision, Recall, F1, ROC-AUC).
- Clearly demarcates statistical anomaly scoring from legal/evidentiary proof of fraud.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from database import DEFAULT_DB_PATH, get_db_connection

MODEL_PATH = "isolation_forest.joblib"


def extract_features_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Transforms raw transaction rows into a numerical feature matrix for Isolation Forest.
    """
    df = df.copy()
    df["dt"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
    df["hour"] = df["dt"].dt.hour.fillna(12).astype(int)
    df["day_of_week"] = df["dt"].dt.day_of_week.fillna(0).astype(int)
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["log_amount"] = np.log1p(df["amount"].clip(lower=1.0))

    # Customer historical amount benchmark
    cust_mean = df.groupby("customer_id")["amount"].transform("mean")
    df["amount_ratio"] = (df["amount"] / (cust_mean + 1e-3)).clip(upper=15.0)

    # Address mismatch
    df["address_mismatch"] = (df["shipping_address"] != df["billing_address"]).astype(int)

    # Device presence
    df["device_missing"] = df["device_id"].isna().astype(int)

    # Feature columns
    feature_cols = [
        "amount",
        "log_amount",
        "hour",
        "day_of_week",
        "is_weekend",
        "amount_ratio",
        "address_mismatch",
        "device_missing",
    ]

    X = df[feature_cols].fillna(0)
    y = df.get("is_synthetic_anomaly", pd.Series(0, index=df.index))
    return X, y


class DisputeAnomalyEngine:
    """Trains, evaluates, and provides inference for transaction anomaly detection."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH, contamination: float = 0.07):
        self.db_path = db_path
        self.contamination = contamination
        self.model: Optional[IsolationForest] = None
        self.feature_names: List[str] = [
            "amount",
            "log_amount",
            "hour",
            "day_of_week",
            "is_weekend",
            "amount_ratio",
            "address_mismatch",
            "device_missing",
        ]
        self.eval_metrics: Dict[str, Any] = {}

    def train_and_evaluate(self) -> Dict[str, Any]:
        """Loads all transactions, trains the Isolation Forest, and calculates evaluation metrics."""
        conn = get_db_connection(self.db_path)
        df = pd.read_sql_query("""
            SELECT 
                transaction_id, customer_id, amount, timestamp,
                device_id, shipping_address, billing_address,
                is_synthetic_anomaly
            FROM transactions
        """, conn)
        conn.close()

        if len(df) == 0:
            return {"error": "No transactions found in database."}

        X, y_true = extract_features_df(df)

        # Isolation Forest: 1 for inlier, -1 for outlier
        self.model = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=42,
            n_jobs=1,
        )
        self.model.fit(X)

        # Prediction: convert {-1, 1} to {1: anomaly, 0: normal}
        raw_preds = self.model.predict(X)
        y_pred = (raw_preds == -1).astype(int)

        # Raw anomaly decision function (lower values = more abnormal)
        decision_scores = self.model.decision_function(X)
        # Invert and normalize so that higher values = higher anomaly probability (0.0 to 1.0)
        norm_scores = 1.0 - (decision_scores - decision_scores.min()) / (
            decision_scores.max() - decision_scores.min() + 1e-9
        )

        # Calculate metrics against labelled synthetic anomalies
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
        precision = float(precision_score(y_true, y_pred, zero_division=0))
        recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        fpr, tpr, _ = roc_curve(y_true, norm_scores)
        roc_auc = float(auc(fpr, tpr))

        # Explainable AI (XAI): Permutation ROC-AUC Drop Importance across all 8 features
        rng = np.random.default_rng(42)
        raw_importances: List[Dict[str, Any]] = []
        for col in self.feature_names:
            drops: List[float] = []
            for _ in range(5):
                X_perm = X.copy()
                X_perm[col] = rng.permutation(X_perm[col].values)
                perm_dec = self.model.decision_function(X_perm)
                perm_norm = 1.0 - (perm_dec - perm_dec.min()) / (
                    perm_dec.max() - perm_dec.min() + 1e-9
                )
                p_fpr, p_tpr, _ = roc_curve(y_true, perm_norm)
                perm_auc = float(auc(p_fpr, p_tpr))
                drops.append(max(0.0, roc_auc - perm_auc))
            raw_importances.append({"feature": col, "auc_drop": float(np.mean(drops))})

        total_drop = sum(item["auc_drop"] for item in raw_importances) + 1e-9
        feature_importance = sorted(
            [
                {
                    "feature": item["feature"],
                    "auc_drop": round(item["auc_drop"], 4),
                    "importance_pct": round((item["auc_drop"] / total_drop) * 100.0, 1),
                }
                for item in raw_importances
            ],
            key=lambda x: x["auc_drop"],
            reverse=True,
        )

        self.eval_metrics = {
            "total_transactions": len(df),
            "true_anomalies_count": int(y_true.sum()),
            "predicted_anomalies_count": int(y_pred.sum()),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "feature_importance": feature_importance,
            "confusion_matrix": {
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
            },
            "roc_curve": {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
            },
            "contamination_param": self.contamination,
            "trained_at": datetime.now().isoformat(),
            "disclaimer": (
                "NOTICE: Anomaly scores quantify mathematical distance from normal baseline distributions. "
                "An anomalous transaction is NOT synonymous with fraud, nor does a normal score guarantee "
                "legitimacy. This model serves solely as a secondary triage prioritization signal."
            ),
        }

        return self.eval_metrics

    def score_single_transaction(self, tx_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Computes anomaly score and risk contributors for a specific transaction."""
        if self.model is None:
            self.train_and_evaluate()

        ts = tx_dict.get("timestamp") or tx_dict.get("tx_timestamp")
        dt = datetime.fromisoformat(ts) if ts else datetime.now()
        amount = float(tx_dict.get("amount") or tx_dict.get("original_amount") or 0.0)
        log_amount = float(np.log1p(max(1.0, amount)))
        hour = dt.hour
        day_of_week = dt.weekday()
        is_weekend = 1 if day_of_week in [5, 6] else 0

        ship = str(tx_dict.get("shipping_address") or "")
        bill = str(tx_dict.get("billing_address") or "")
        address_mismatch = 1 if (ship and bill and ship != bill) else 0
        device_missing = 1 if not tx_dict.get("device_id") else 0

        # Estimate amount ratio (fallback ₹4,500 INR baseline)
        amount_ratio = min(15.0, amount / 4500.0)

        feature_df = pd.DataFrame([[
            amount,
            log_amount,
            hour,
            day_of_week,
            is_weekend,
            amount_ratio,
            address_mismatch,
            device_missing,
        ]], columns=self.feature_names)

        raw_pred = self.model.predict(feature_df)[0]
        is_anomaly = bool(raw_pred == -1)

        decision = self.model.decision_function(feature_df)[0]
        # Standard sigmoid-style normalization for score (0.0 to 1.0)
        anomaly_score = float(1.0 / (1.0 + np.exp(decision * 12.0)))

        # Identify contributing risk factors
        risk_factors: List[str] = []
        if amount > 25000.0:
            risk_factors.append(f"High transaction amount (₹{amount:,.2f})")
        if amount_ratio > 3.0:
            risk_factors.append(f"Amount {amount_ratio:.1f}x higher than benchmark baseline")
        if hour in [1, 2, 3, 4]:
            risk_factors.append(f"Off-hours transaction activity (Hour {hour:02d}:00)")
        if address_mismatch:
            risk_factors.append("Shipping address diverges from billing address")
        if device_missing:
            risk_factors.append("Unidentified client device (missing device fingerprint)")
        if not risk_factors:
            risk_factors.append("Behavioral metrics align with normal customer baseline")

        return {
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 4),
            "risk_percentile": round(anomaly_score * 100, 1),
            "risk_factors": risk_factors,
            "decision_function": round(float(decision), 4),
            "model_family": "Unsupervised Isolation Forest",
        }
