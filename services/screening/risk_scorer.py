"""
Risk Scorer — Aggregates ML model scores + rule-based heuristics
Returns a composite risk score in [0.0, 1.0]
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from config.settings import settings
from services.acl_adapter.models import StandardizedAMLTransaction

logger = logging.getLogger("risk_scorer")

# Lazy-loaded model handles (populated on first call)
_xgb_model = None
_gnn_model  = None


def _load_xgb():
    global _xgb_model
    if _xgb_model is not None:
        return _xgb_model
    try:
        import xgboost as xgb
        model_path = Path(settings.MODEL_DIR) / settings.XGB_MODEL_FILENAME
        if model_path.exists():
            _xgb_model = xgb.XGBClassifier()
            _xgb_model.load_model(str(model_path))
            logger.info("XGBoost model loaded from %s", model_path)
        else:
            logger.warning("XGBoost model not found at %s — using heuristic scorer", model_path)
    except ImportError:
        logger.warning("xgboost not installed — skipping ML scoring")
    return _xgb_model


def _extract_tabular_features(txn: StandardizedAMLTransaction) -> np.ndarray:
    """Extract the tabular feature vector used by the XGBoost model."""
    return np.array([[
        txn.RCFM,
        txn.RPTI_Percent / 100.0,
        txn.SCI_Percent / 100.0,
        float(txn.DRF),
        txn.AQI,
        txn.PE_Ratio,
        txn.Leverage,
        txn.Public_Shareholding_Percent / 100.0,
        txn.amount_paid_usd,
        txn.amount_received_usd,
        abs(txn.amount_paid_usd - txn.amount_received_usd),  # FX mismatch
        1.0 if txn.payment_currency != txn.receiving_currency else 0.0,
    ]])


def _heuristic_score(txn: StandardizedAMLTransaction) -> float:
    """
    Rule-based fallback scorer (used when models are not yet trained).
    Encodes known AML red flags as weighted signals.
    """
    score = 0.0

    # Red flag: high Related Party Transaction Intensity
    if txn.RPTI_Percent > 50:
        score += 0.30
    elif txn.RPTI_Percent > 25:
        score += 0.15

    # Red flag: Revenue-to-Cash-Flow Mismatch extreme divergence
    if abs(txn.RCFM - 1.0) > 1.5:
        score += 0.25
    elif abs(txn.RCFM - 1.0) > 0.8:
        score += 0.10

    # Red flag: Debt Recycling Flag set
    if txn.DRF == 1:
        score += 0.20

    # Red flag: Poor Accrual Quality
    if abs(txn.AQI) > 1.0:
        score += 0.15

    # Red flag: Highly concentrated subsidiaries
    if txn.SCI_Percent > 70:
        score += 0.10

    # Red flag: Bitcoin / Cash (high-anonymity payment methods)
    from services.acl_adapter.models import PaymentFormat
    if txn.payment_format in (PaymentFormat.CRYPTO, PaymentFormat.CASH):
        score += 0.15

    # Red flag: Round-number large transactions (structuring indicator)
    if txn.amount_paid_usd > 9_000 and txn.amount_paid_usd % 1000 == 0:
        score += 0.10

    return min(score, 1.0)


def compute_risk_score(txn: StandardizedAMLTransaction) -> float:
    """
    Compute composite AML risk score.
    Tries XGBoost first; falls back to heuristic if model is unavailable.
    """
    xgb_model = _load_xgb()

    if xgb_model is not None:
        features = _extract_tabular_features(txn)
        try:
            prob = float(xgb_model.predict_proba(features)[0][1])
            logger.debug("XGB risk score for %s: %.4f", txn.transaction_id, prob)
            return prob
        except Exception as exc:
            logger.error("XGB inference failed: %s — falling back to heuristic", exc)

    score = _heuristic_score(txn)
    logger.debug("Heuristic risk score for %s: %.4f", txn.transaction_id, score)
    return score
