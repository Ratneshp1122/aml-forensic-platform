"""
FastAPI Application Factory

Mounts all service routers:
  /acl/    — Anti-Corruption Layer (translation)
  /screen/ — Sidecar AML Screening (FATF R.21)
  /saga/   — Transaction coordinator status
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from services.acl_adapter.router import router as acl_router
from services.screening.router import router as screening_router

app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=(
        "AI-Driven AML & Forensic Accounting Platform. "
        "Detects money laundering via transactional network analysis and "
        "corporate forensic ratios. FATF R.21 compliant."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS (permissive for Colab demo; restrict in production) ─────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount routers ─────────────────────────────────────────────────────────────
app.include_router(acl_router)
app.include_router(screening_router)


@app.get("/", tags=["Meta"])
async def root():
    return {
        "platform": settings.API_TITLE,
        "version": settings.API_VERSION,
        "docs": "/docs",
        "endpoints": {
            "translate": "POST /acl/translate",
            "batch_translate": "POST /acl/translate/batch",
            "screen_transaction": "POST /screen/screen-transaction",
            "screening_health": "GET /screen/health",
        },
    }


@app.get("/health", tags=["Meta"])
async def health():
    return {"status": "ok", "service": "aml-platform"}
