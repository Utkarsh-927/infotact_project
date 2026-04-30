"""
app/main.py
───────────
FastAPI application entry point.

Endpoints
─────────
  GET  /             → health check
  GET  /health       → detailed health check
  POST /generate-doc → trigger the full agent pipeline
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, Request, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.schemas.request_schema import GenerateDocRequest
from app.schemas.response_schema import GenerateDocResponse
from app.services.doc_service import DocumentService

# ── Logging setup ─────────────────────────────────────────────────────────────
settings = get_settings()
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting Agentic AI Document Review System | provider=%s model=%s",
        settings.llm_provider,
        settings.active_model,
    )
    # Pre-warm the compiled graph so first request is faster
    try:
        from app.graph.workflow import get_compiled_graph
        get_compiled_graph()
        logger.info("LangGraph workflow pre-compiled ✓")
    except Exception as exc:
        logger.warning("Could not pre-compile graph: %s", exc)
    yield
    logger.info("Shutting down.")


# ── App factory ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Agentic AI Document Review System",
    description=(
        "A multi-agent LangGraph pipeline that generates structured PRD documents "
        "and iteratively refines them through an AI critic until approved."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Process-Time"] = f"{elapsed:.3f}s"
    return response


# ── Dependency ────────────────────────────────────────────────────────────────
def get_doc_service() -> DocumentService:
    return DocumentService()


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root() -> dict[str, str]:
    return {"status": "ok", "service": "Agentic AI Document Review System"}


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, Any]:
    return {
        "status": "healthy",
        "provider": settings.llm_provider,
        "model": settings.active_model,
        "max_iterations": settings.max_iterations,
    }


@app.post(
    "/generate-doc",
    response_model=GenerateDocResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Generate & review a PRD document",
    description=(
        "Triggers the Writer→Critic agent loop. The Writer generates a PRD, "
        "the Critic evaluates it, and the loop repeats until approved or the "
        "max iteration limit is reached."
    ),
)
async def generate_document(
    request: GenerateDocRequest,
    service: DocumentService = Depends(get_doc_service),
) -> GenerateDocResponse:
    if service is None:
        service = get_doc_service()

    logger.info("POST /generate-doc | topic='%s'", request.topic)

    try:
        response = await service.generate_document(request)
    except Exception as exc:
        logger.exception("Unhandled error in /generate-doc: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {exc}",
        )

    return response



@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred.", "error": str(exc)},
    )
