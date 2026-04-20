"""
ACL Adapter — FastAPI Router
Endpoint: POST /acl/translate
"""
from fastapi import APIRouter, HTTPException
from services.acl_adapter.models import LegacyTransactionPayload, StandardizedAMLTransaction
from services.acl_adapter.translator import translate

router = APIRouter(prefix="/acl", tags=["Anti-Corruption Layer"])


@router.post(
    "/translate",
    response_model=StandardizedAMLTransaction,
    summary="Translate legacy bank payload to AML standard",
    description=(
        "Accepts a raw legacy transaction payload and returns a validated, "
        "normalized StandardizedAMLTransaction ready for downstream AML screening."
    ),
)
async def translate_transaction(payload: LegacyTransactionPayload) -> StandardizedAMLTransaction:
    try:
        return translate(payload)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Translation failed: {exc}") from exc


@router.post(
    "/translate/batch",
    response_model=list[StandardizedAMLTransaction],
    summary="Batch translate multiple legacy payloads",
)
async def translate_batch(
    payloads: list[LegacyTransactionPayload],
) -> list[StandardizedAMLTransaction]:
    results = []
    errors = []
    for i, payload in enumerate(payloads):
        try:
            results.append(translate(payload))
        except Exception as exc:
            errors.append({"index": i, "error": str(exc)})
    if errors and not results:
        raise HTTPException(status_code=422, detail={"errors": errors})
    return results
