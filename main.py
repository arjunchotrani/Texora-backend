"""Texora backend — FastAPI entry point."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from utils.logger import logger
from services.compatibility import compatibility_engine
from routers import health, generate, preprocess, export, refinery, fashion_design


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle events."""
    logger.info("Texora backend starting up")
    # Ensure compatibility engine is initialised (already a singleton but log confirmation)
    if compatibility_engine._rules:
        logger.info(f"Compatibility engine ready with {len(compatibility_engine._rules)} categories")
    else:
        logger.warning("Compatibility engine has no rules loaded — check compatibility/rules.json")
    yield
    logger.info("Texora backend shutting down")


app = FastAPI(
    title="Texora Backend",
    description="AI-powered textile catalog studio for Surat ethnic wear sellers",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://texora.in",
        "https://www.texora.in",
        "https://app.texora.in",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(generate.router)
app.include_router(preprocess.router)
app.include_router(export.router)
app.include_router(refinery.router)
app.include_router(fashion_design.router)
