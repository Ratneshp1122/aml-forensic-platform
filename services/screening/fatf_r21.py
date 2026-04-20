"""
FATF Recommendation 21 — Log and Block Protocol

Rule: When a transaction is blocked or suspicious, the system MUST NOT
reveal the reason (risk score, flag type) to the caller. A generic
"technical verification" message is returned to prevent tipping off
the money launderer (FATF R.21 tipping-off prohibition).

All blocking actions are logged with FULL details in the internal audit log.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from config.settings import settings
from services.acl_adapter.models import StandardizedAMLTransaction, TransactionStatus

logger = logging.getLogger("fatf_r21")
logger.setLevel(logging.INFO)

# ── Audit log setup ───────────────────────────────────────────────────────────
_LOG_DIR = Path(settings.LOG_DIR)
try:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    _AUDIT_LOG_PATH = _LOG_DIR / "audit.jsonl"
    _audit_handler = logging.FileHandler(_AUDIT_LOG_PATH)
    _audit_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_audit_handler)
except Exception:
    # Colab: Drive may not be mounted yet — fall back to stdout
    logger.addHandler(logging.StreamHandler())

# ── Public messages (tipping-off safe) ────────────────────────────────────────
_MSG_BLOCKED = (
    "Your transaction is being held for routine technical verification. "
    "This may take 24–48 hours. No further action is required from you."
)
_MSG_FLAGGED = (
    "Transaction accepted and under processing. "
    "You may be contacted for additional verification."
)
_MSG_CLEARED = "Transaction cleared successfully."


def evaluate_and_respond(
    txn: StandardizedAMLTransaction,
    risk_score: float,
    motifs: list[str],
) -> dict:
    """
    Apply the FATF R.21 Log-and-Block protocol.

    Returns a response dict safe to return to the external caller —
    it NEVER contains the real risk_score when the transaction is blocked.
    """
    now = datetime.now(tz=timezone.utc)

    # ── Determine disposition ─────────────────────────────────────────────
    if risk_score >= settings.BLOCK_THRESHOLD:
        status = TransactionStatus.BLOCKED
        response_status = "held_for_verification"
        public_message = _MSG_BLOCKED
        expose_score = False
    elif risk_score >= settings.FLAG_THRESHOLD:
        status = TransactionStatus.FLAGGED
        response_status = "processing"
        public_message = _MSG_FLAGGED
        expose_score = False
    else:
        status = TransactionStatus.CLEARED
        response_status = "cleared"
        public_message = _MSG_CLEARED
        expose_score = True

    # ── Write to immutable internal audit log (full details) ──────────────
    audit_record = {
        "event": "FATF_R21_DECISION",
        "timestamp_utc": now.isoformat(),
        "transaction_id": txn.transaction_id,
        "from_bank": txn.from_bank,
        "from_account_hash": txn.from_account_hash,
        "to_bank": txn.to_bank,
        "to_account_hash": txn.to_account_hash,
        "amount_paid_usd": txn.amount_paid_usd,
        "payment_currency": txn.payment_currency,
        "payment_format": txn.payment_format.value,
        "risk_score": risk_score,         # FULL detail in internal log
        "motifs_detected": motifs,
        "decision": status.value,
        "RCFM": txn.RCFM,
        "RPTI_Percent": txn.RPTI_Percent,
        "SCI_Percent": txn.SCI_Percent,
        "DRF": txn.DRF,
        "AQI": txn.AQI,
    }
    logger.info(json.dumps(audit_record))

    # ── Build public response (no risk_score leakage for blocked/flagged) ──
    public_response = {
        "transaction_id": txn.transaction_id,
        "status": response_status,
        "message": public_message,
        "motifs_detected": [],   # Never expose motifs externally
        "timestamp_processed": now.isoformat(),
    }
    if expose_score:
        public_response["risk_score"] = round(risk_score, 4)

    return public_response, status
