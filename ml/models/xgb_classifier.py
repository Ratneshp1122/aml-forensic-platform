"""
XGBoost Classifier — Forensic Accounting + Tabular Features

Trains on: RCFM, RPTI, SCI, DRF, AQI, PE_Ratio, Leverage,
           Public_Shareholding_Percent, amount features, currency mismatch
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

import xgboost as xgb

from config.settings import settings

logger = logging.getLogger("xgb_classifier")

FEATURE_COLS = [
    "RCFM",
    "RPTI_Percent",
    "SCI_Percent",
    "DRF",
    "AQI",
    "PE_Ratio",
    "Leverage",
    "Public_Shareholding_Percent",
    "amount_paid_usd",
    "amount_received_usd",
    "amount_mismatch",        # |paid - received|
    "currency_mismatch",      # 1 if currencies differ
    "log_amount_paid",        # log1p transform
]

TARGET_COL = "Is Laundering"


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Engineer features and return (X, y)."""
    df = df.copy()

    # Amount features
    df["amount_mismatch"]  = (df["Amount Paid"] - df["Amount Received"]).abs()
    df["currency_mismatch"] = (df["Payment Currency"] != df["Receiving Currency"]).astype(int)
    df["log_amount_paid"]  = np.log1p(df["Amount Paid"])
    df["amount_paid_usd"]  = df["Amount Paid"]
    df["amount_received_usd"] = df["Amount Received"]

    # Rename forensic columns to expected names
    rename_map = {
        "Amount Paid": "amount_paid_usd",
        "Amount Received": "amount_received_usd",
    }
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing = set(FEATURE_COLS) - set(available_features)
    if missing:
        logger.warning("Missing feature columns (will use 0.0): %s", missing)
        for col in missing:
            df[col] = 0.0
        available_features = FEATURE_COLS

    X = df[available_features].fillna(0.0)
    y = df[TARGET_COL].fillna(0).astype(int)
    return X, y


def train(df: pd.DataFrame, save_path: str | None = None) -> xgb.XGBClassifier:
    """
    Full training pipeline with SMOTE oversampling and cross-validation.
    """
    X, y = prepare_features(df)
    logger.info("Training XGBoost | samples=%d | positive_rate=%.3f%%",
                len(y), y.mean() * 100)

    # ── SMOTE oversampling ────────────────────────────────────────────────
    pos_rate = y.mean()
    if pos_rate < 0.10:   # Only apply SMOTE when severely imbalanced
        sm = SMOTE(random_state=settings.RANDOM_SEED, k_neighbors=min(5, y.sum() - 1))
        try:
            X_res, y_res = sm.fit_resample(X, y)
            logger.info("SMOTE applied: %d → %d samples", len(y), len(y_res))
        except Exception as exc:
            logger.warning("SMOTE failed (%s) — using raw data", exc)
            X_res, y_res = X, y
    else:
        X_res, y_res = X, y

    # ── Class weight ──────────────────────────────────────────────────────
    scale_pos_weight = (y_res == 0).sum() / max((y_res == 1).sum(), 1)

    # ── Model ─────────────────────────────────────────────────────────────
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="aucpr",
        random_state=settings.RANDOM_SEED,
        tree_method="hist",       # GPU-accelerated on Colab T4
        device="cuda",            # Switch to "cpu" if no GPU
        n_jobs=-1,
    )

    # ── Cross-validation ──────────────────────────────────────────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.RANDOM_SEED)
    cv_scores = cross_val_score(model, X_res, y_res, cv=cv, scoring="average_precision")
    logger.info("CV AUPRC: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    # ── Final fit ─────────────────────────────────────────────────────────
    model.fit(X_res, y_res)

    # ── Save ──────────────────────────────────────────────────────────────
    if save_path is None:
        save_path = str(Path(settings.MODEL_DIR) / settings.XGB_MODEL_FILENAME)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    model.save_model(save_path)
    logger.info("XGBoost model saved to %s", save_path)

    return model


def evaluate(model: xgb.XGBClassifier, df: pd.DataFrame) -> dict:
    """Return key classification metrics on a held-out set."""
    X, y = prepare_features(df)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)

    return {
        "roc_auc": roc_auc_score(y, probs),
        "average_precision": average_precision_score(y, probs),
        "classification_report": classification_report(y, preds, output_dict=True),
        "confusion_matrix": confusion_matrix(y, preds).tolist(),
    }
