"""
ACL Adapter — Pydantic Models

LegacyTransactionPayload  : accepts messy, loosely-typed bank webhook payloads
StandardizedAMLTransaction: strict, validated model used by all downstream services
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Union
from enum import Enum
import hashlib

from pydantic import BaseModel, Field, field_validator, model_validator


# ─── Enums ────────────────────────────────────────────────────────────────────

class PaymentFormat(str, Enum):
    WIRE = "Wire Transfer"
    CHEQUE = "Cheque"
    ACH = "ACH"
    REINVESTMENT = "Reinvestment"
    CRYPTO = "Bitcoin"
    CREDIT_CARD = "Credit Card"
    CASH = "Cash"
    UNKNOWN = "Unknown"


class TransactionStatus(str, Enum):
    PENDING = "PENDING"
    CLEARED = "CLEARED"
    FLAGGED = "FLAGGED"
    BLOCKED = "BLOCKED"
    ROLLED_BACK = "ROLLED_BACK"


# ─── Incoming Legacy Payload (permissive) ─────────────────────────────────────

class LegacyTransactionPayload(BaseModel):
    """
    Accepts raw, messy payloads from legacy core banking systems.
    Field names may vary; types are coerced where possible.
    All fields optional to handle partial payloads gracefully.
    """
    # Time fields — many legacy formats
    timestamp: Optional[Union[str, float, int]] = Field(
        None, alias="Timestamp",
        description="Transaction datetime — accepts ISO string, epoch int/float"
    )
    trans_datetime: Optional[str] = Field(None, alias="transDatetime")

    # Sender
    from_bank: Optional[str] = Field(None, alias="From Bank")
    from_account: Optional[str] = Field(None, alias="Account")
    sender_id: Optional[str] = None          # alternative field name

    # Receiver
    to_bank: Optional[str] = Field(None, alias="To Bank")
    to_account: Optional[str] = Field(None, alias="Account.1")
    beneficiary_id: Optional[str] = None     # alternative field name

    # Amounts
    amount_received: Optional[float] = Field(None, alias="Amount Received")
    receiving_currency: Optional[str] = Field(None, alias="Receiving Currency")
    amount_paid: Optional[float] = Field(None, alias="Amount Paid")
    payment_currency: Optional[str] = Field(None, alias="Payment Currency")

    # Payment format
    payment_format: Optional[str] = Field(None, alias="Payment Format")

    # Forensic ratio fields (may or may not be present)
    RCFM: Optional[float] = None
    RPTI_Percent: Optional[float] = None
    SCI_Percent: Optional[float] = None
    DRF: Optional[Union[int, bool, str]] = None
    AQI: Optional[float] = None
    PE_Ratio: Optional[float] = None
    Leverage: Optional[float] = None
    Public_Shareholding_Percent: Optional[float] = None

    # Ground truth label (only present in training data)
    is_laundering: Optional[int] = Field(None, alias="Is Laundering")

    class Config:
        populate_by_name = True   # accept both alias and field name
        extra = "allow"           # ignore unknown fields silently


# ─── Standardized AML Transaction (strict) ────────────────────────────────────

class StandardizedAMLTransaction(BaseModel):
    """
    Canonical, validated transaction model used by all AML detection services.
    All fields are required and type-safe after passing through the ACL adapter.
    Account IDs are SHA-256 hashed for PII compliance.
    """
    transaction_id: str = Field(
        ..., description="Deterministic SHA-256 hash of (from_account + to_account + timestamp)"
    )
    timestamp_utc: datetime = Field(..., description="Normalized UTC timestamp")

    # Hashed account identifiers (PII-safe)
    from_bank: str
    from_account_hash: str = Field(..., description="SHA-256 of raw account ID")
    to_bank: str
    to_account_hash: str = Field(..., description="SHA-256 of raw account ID")

    # Amounts — normalized to USD equivalent where possible
    amount_received_usd: float = Field(..., ge=0)
    receiving_currency: str = Field(..., min_length=3, max_length=3)
    amount_paid_usd: float = Field(..., ge=0)
    payment_currency: str = Field(..., min_length=3, max_length=3)

    # Payment format (normalized enum)
    payment_format: PaymentFormat

    # Forensic accounting ratios
    RCFM: float = Field(..., description="Revenue-to-Cash Flow Mismatch")
    RPTI_Percent: float = Field(..., ge=0, le=100, description="Related Party Transaction Intensity %")
    SCI_Percent: float = Field(..., ge=0, le=100, description="Subsidiary Concentration Index %")
    DRF: int = Field(..., ge=0, le=1, description="Debt Recycling Flag (0/1)")
    AQI: float = Field(..., description="Accrual Quality Index")
    PE_Ratio: float = Field(..., description="Price-to-Earnings Ratio")
    Leverage: float = Field(..., ge=0, description="Debt/Equity ratio")
    Public_Shareholding_Percent: float = Field(..., ge=0, le=100)

    # Processing metadata
    status: TransactionStatus = TransactionStatus.PENDING
    risk_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    is_laundering: Optional[int] = Field(None, ge=0, le=1)  # label (training only)

    @field_validator("receiving_currency", "payment_currency", mode="before")
    @classmethod
    def normalize_currency(cls, v: str) -> str:
        """Uppercase and strip whitespace from currency codes."""
        return v.strip().upper() if v else "USD"

    @field_validator("from_bank", "to_bank", mode="before")
    @classmethod
    def normalize_bank(cls, v: str) -> str:
        return str(v).strip().upper() if v else "UNKNOWN"


# ─── Screening Models ─────────────────────────────────────────────────────────

class ScreeningRequest(BaseModel):
    transaction: StandardizedAMLTransaction


class ScreeningResponse(BaseModel):
    transaction_id: str
    status: TransactionStatus
    message: str
    risk_score: Optional[float] = None   # Only populated for CLEARED; hidden for BLOCKED
    motifs_detected: list[str] = Field(default_factory=list)
    timestamp_processed: datetime
