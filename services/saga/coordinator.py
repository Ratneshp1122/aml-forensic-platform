"""
Saga Coordinator — Transaction State Machine

Manages multi-step transaction lifecycle with compensating actions.
States: PENDING → SCREENING → APPROVED | HELD | ROLLED_BACK

This implements the Saga pattern: if any downstream step fails after
a transaction passes the AML check, compensating actions are issued
to undo/hold the funds without two-phase locking.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from services.acl_adapter.models import StandardizedAMLTransaction, TransactionStatus

logger = logging.getLogger("saga_coordinator")


class SagaState(str, Enum):
    PENDING    = "PENDING"
    SCREENING  = "SCREENING"
    APPROVED   = "APPROVED"
    HELD       = "HELD"
    ROLLED_BACK = "ROLLED_BACK"


@dataclass
class SagaContext:
    transaction_id: str
    state: SagaState = SagaState.PENDING
    risk_score: Optional[float] = None
    steps_completed: list[str] = field(default_factory=list)
    steps_compensated: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))


class SagaCoordinator:
    """
    In-memory Saga coordinator.
    In production: replace the _store with Redis or a DB-backed state store.
    """

    def __init__(self):
        self._store: dict[str, SagaContext] = {}

    # ── Public API ─────────────────────────────────────────────────────────

    async def begin_hold(self, txn: StandardizedAMLTransaction, risk_score: float) -> SagaContext:
        """Called when FATF R.21 triggers a block. Puts transaction in HELD state."""
        ctx = SagaContext(transaction_id=txn.transaction_id)
        ctx.state = SagaState.HELD
        ctx.risk_score = risk_score
        self._store[txn.transaction_id] = ctx

        await self._hold_funds(txn)
        await self._notify_compliance(txn, risk_score)

        ctx.steps_completed.extend(["hold_funds", "notify_compliance"])
        ctx.updated_at = datetime.now(tz=timezone.utc)
        logger.info("Saga HELD: txn=%s score=%.4f", txn.transaction_id, risk_score)
        return ctx

    async def compensate(self, txn: StandardizedAMLTransaction) -> SagaContext:
        """Issue compensating transactions to roll back a failed sequence."""
        ctx = self._store.get(txn.transaction_id) or SagaContext(txn.transaction_id)
        ctx.state = SagaState.ROLLED_BACK

        await self._release_funds(txn)
        ctx.steps_compensated.append("release_funds")

        ctx.updated_at = datetime.now(tz=timezone.utc)
        self._store[txn.transaction_id] = ctx
        logger.info("Saga ROLLED_BACK: txn=%s", txn.transaction_id)
        return ctx

    def get_context(self, transaction_id: str) -> Optional[SagaContext]:
        return self._store.get(transaction_id)

    def list_held(self) -> list[SagaContext]:
        return [c for c in self._store.values() if c.state == SagaState.HELD]

    # ── Compensating Actions (mock implementations) ────────────────────────

    async def _hold_funds(self, txn: StandardizedAMLTransaction) -> None:
        """
        Mark transaction as frozen in the core banking ledger.
        In production: POST to core banking API or publish to message queue.
        """
        await asyncio.sleep(0)  # non-blocking stub
        logger.info(
            "ACTION hold_funds | txn=%s | amount=%.2f %s",
            txn.transaction_id, txn.amount_paid_usd, txn.payment_currency
        )

    async def _release_funds(self, txn: StandardizedAMLTransaction) -> None:
        """Reversal — release funds frozen by hold_funds."""
        await asyncio.sleep(0)
        logger.info("ACTION release_funds | txn=%s", txn.transaction_id)

    async def _notify_compliance(self, txn: StandardizedAMLTransaction, risk_score: float) -> None:
        """Alert compliance team (mock: log to audit trail)."""
        await asyncio.sleep(0)
        logger.warning(
            "COMPLIANCE ALERT | txn=%s | score=%.4f | amount=%.2f %s",
            txn.transaction_id, risk_score, txn.amount_paid_usd, txn.payment_currency
        )
