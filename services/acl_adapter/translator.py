"""
ACL Adapter — Translator

Pure function: LegacyTransactionPayload → StandardizedAMLTransaction
Handles all field-mapping, normalization, and synthetic forensic defaults.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from services.acl_adapter.models import (
    LegacyTransactionPayload,
    StandardizedAMLTransaction,
    PaymentFormat,
    TransactionStatus,
)

# ── Synthetic forensic defaults (drawn from realistic distributions) ──────────
_RNG = np.random.default_rng(seed=42)

FORENSIC_DEFAULTS = {
    "RCFM": lambda: float(_RNG.normal(loc=1.0, scale=0.3)),
    "RPTI_Percent": lambda: float(np.clip(_RNG.exponential(scale=15), 0, 100)),
    "SCI_Percent": lambda: float(np.clip(_RNG.exponential(scale=20), 0, 100)),
    "DRF": lambda: int(_RNG.binomial(n=1, p=0.08)),
    "AQI": lambda: float(_RNG.normal(loc=0.0, scale=0.5)),
    "PE_Ratio": lambda: float(np.clip(_RNG.lognormal(mean=3.0, sigma=0.5), 0, 200)),
    "Leverage": lambda: float(np.clip(_RNG.exponential(scale=1.5), 0, 20)),
    "Public_Shareholding_Percent": lambda: float(np.clip(_RNG.uniform(10, 90), 0, 100)),
}

PAYMENT_FORMAT_MAP = {
    "wire": PaymentFormat.WIRE,
    "wire transfer": PaymentFormat.WIRE,
    "cheque": PaymentFormat.CHEQUE,
    "check": PaymentFormat.CHEQUE,
    "ach": PaymentFormat.ACH,
    "reinvestment": PaymentFormat.REINVESTMENT,
    "bitcoin": PaymentFormat.CRYPTO,
    "crypto": PaymentFormat.CRYPTO,
    "credit card": PaymentFormat.CREDIT_CARD,
    "credit": PaymentFormat.CREDIT_CARD,
    "cash": PaymentFormat.CASH,
}


def _sha256(value: str) -> str:
    """Return a SHA-256 hex digest of the given string (PII masking)."""
    return hashlib.sha256(value.encode()).hexdigest()


def _parse_timestamp(raw: Optional[object]) -> datetime:
    """Attempt to parse a timestamp from multiple possible formats."""
    if raw is None:
        return datetime.now(tz=timezone.utc)
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc)
    if isinstance(raw, (int, float)):
        # Detect milliseconds vs seconds
        if raw > 1e12:
            raw = raw / 1000
        return datetime.fromtimestamp(raw, tz=timezone.utc)
    if isinstance(raw, str):
        for fmt in (
            "%Y/%m/%d %H:%M",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%dT%H:%M:%SZ",
            "%d-%m-%Y %H:%M",
            "%m/%d/%Y %H:%M",
        ):
            try:
                return datetime.strptime(raw.strip(), fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return datetime.now(tz=timezone.utc)


def _normalize_payment_format(raw: Optional[str]) -> PaymentFormat:
    if not raw:
        return PaymentFormat.UNKNOWN
    return PAYMENT_FORMAT_MAP.get(raw.lower().strip(), PaymentFormat.UNKNOWN)


def _resolve_forensic(field: str, value: Optional[object]) -> float | int:
    """Use provided value if valid, otherwise generate a synthetic default."""
    if value is not None:
        try:
            if field == "DRF":
                v = str(value).lower()
                return 1 if v in ("1", "true", "yes") else 0
            return float(value)
        except (ValueError, TypeError):
            pass
    return FORENSIC_DEFAULTS[field]()


def translate(legacy: LegacyTransactionPayload) -> StandardizedAMLTransaction:
    """
    Main translation function.
    Maps a LegacyTransactionPayload to a StandardizedAMLTransaction.
    """
    # ── Timestamp ──────────────────────────────────────────────────────────
    ts_raw = legacy.timestamp or legacy.trans_datetime
    ts_utc = _parse_timestamp(ts_raw)

    # ── Accounts ───────────────────────────────────────────────────────────
    from_acc_raw = str(legacy.from_account or legacy.sender_id or "UNKNOWN")
    to_acc_raw   = str(legacy.to_account or legacy.beneficiary_id or "UNKNOWN")
    from_bank    = str(legacy.from_bank or "UNKNOWN")
    to_bank      = str(legacy.to_bank or "UNKNOWN")

    from_hash = _sha256(from_acc_raw)
    to_hash   = _sha256(to_acc_raw)

    # ── Transaction ID (deterministic) ─────────────────────────────────────
    txn_id = _sha256(f"{from_hash}{to_hash}{ts_utc.isoformat()}")[:32]

    # ── Amounts ────────────────────────────────────────────────────────────
    amount_received = float(legacy.amount_received or 0.0)
    amount_paid     = float(legacy.amount_paid or amount_received)
    recv_currency   = (legacy.receiving_currency or "USD").strip().upper()
    pay_currency    = (legacy.payment_currency or "USD").strip().upper()

    # ── Forensic Ratios ────────────────────────────────────────────────────
    forensic = {
        field: _resolve_forensic(field, getattr(legacy, field, None))
        for field in FORENSIC_DEFAULTS
    }

    return StandardizedAMLTransaction(
        transaction_id=txn_id,
        timestamp_utc=ts_utc,
        from_bank=from_bank,
        from_account_hash=from_hash,
        to_bank=to_bank,
        to_account_hash=to_hash,
        amount_received_usd=amount_received,
        receiving_currency=recv_currency,
        amount_paid_usd=amount_paid,
        payment_currency=pay_currency,
        payment_format=_normalize_payment_format(legacy.payment_format),
        RCFM=forensic["RCFM"],
        RPTI_Percent=forensic["RPTI_Percent"],
        SCI_Percent=forensic["SCI_Percent"],
        DRF=int(forensic["DRF"]),
        AQI=forensic["AQI"],
        PE_Ratio=forensic["PE_Ratio"],
        Leverage=forensic["Leverage"],
        Public_Shareholding_Percent=forensic["Public_Shareholding_Percent"],
        status=TransactionStatus.PENDING,
        is_laundering=legacy.is_laundering,
    )
