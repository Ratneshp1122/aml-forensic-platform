"""
Screening Service — FastAPI Router
Endpoint: POST /screen/screen-transaction
Implements the Sidecar pattern: runs alongside core banking,
intercepts and scores each transaction before settlement.
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, BackgroundTasks

from services.acl_adapter.models import (
    ScreeningRequest,
    ScreeningResponse,
    StandardizedAMLTransaction,
    TransactionStatus,
)
from services.screening.risk_scorer import compute_risk_score
from services.screening.fatf_r21 import evaluate_and_respond
from services.saga.coordinator import SagaCoordinator

router = APIRouter(prefix="/screen", tags=["AML Screening"])

_saga = SagaCoordinator()


@router.post(
    "/screen-transaction",
    response_model=ScreeningResponse,
    summary="Screen a transaction for AML risk (FATF R.21 Log & Block)",
    description=(
        "Scores an incoming standardized transaction using ML + heuristics. "
        "High-risk transactions are blocked and held per FATF Recommendation 21 "
        "without revealing the risk reason to the caller."
    ),
)
async def screen_transaction(
    request: ScreeningRequest,
    background_tasks: BackgroundTasks,
) -> ScreeningResponse:
    txn = request.transaction

    # ── 1. Compute risk score (XGBoost or heuristic fallback) ─────────────
    risk_score = compute_risk_score(txn)

    # ── 2. Detect graph motifs (placeholder — GNN service hooks here) ──────
    motifs: list[str] = _detect_inline_motifs(txn, risk_score)

    # ── 3. Apply FATF R.21 Log-and-Block protocol ──────────────────────────
    public_response, status = evaluate_and_respond(txn, risk_score, motifs)

    # ── 4. Trigger Saga coordinator in background for BLOCKED transactions ─
    if status == TransactionStatus.BLOCKED:
        background_tasks.add_task(_saga.begin_hold, txn, risk_score)
    elif status == TransactionStatus.ROLLED_BACK:
        background_tasks.add_task(_saga.compensate, txn)

    return ScreeningResponse(
        transaction_id=public_response["transaction_id"],
        status=status,
        message=public_response["message"],
        risk_score=public_response.get("risk_score"),  # None for blocked/flagged
        motifs_detected=[],   # Never expose internally detected motifs externally
        timestamp_processed=datetime.now(tz=timezone.utc),
    )


@router.get(
    "/health",
    summary="Health check for screening service",
    tags=["Meta"],
)
async def health() -> dict:
    return {"service": "aml-screening", "status": "ok", "timestamp": datetime.now(tz=timezone.utc).isoformat()}


def _detect_inline_motifs(txn: StandardizedAMLTransaction, risk_score: float) -> list[str]:
    """
    Lightweight inline motif hints derived from single-transaction signals.
    Full graph-based detection happens in the GNN service (batch mode).
    """
    motifs = []
    # Structuring / smurfing heuristic
    if 9_000 < txn.amount_paid_usd < 10_000:
        motifs.append("POTENTIAL_STRUCTURING")
    # Round-trip hint (same currency in/out, near-identical amounts)
    if (
        txn.payment_currency == txn.receiving_currency
        and abs(txn.amount_paid_usd - txn.amount_received_usd) < 1.0
    ):
        motifs.append("POTENTIAL_ROUND_TRIP")
    if txn.RPTI_Percent > 60:
        motifs.append("HIGH_RELATED_PARTY_INTENSITY")
    if txn.DRF == 1:
        motifs.append("DEBT_RECYCLING")
    return motifs
