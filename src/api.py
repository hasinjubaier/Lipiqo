"""FastAPI service exposing grounded PDF question answering (`POST /ask`) and health checks."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, ValidationError, model_validator

from src.answer import answer_question, load_retriever, validate_question
from src.llm import (
    DEFAULT_ROOT,
    BaseLLMClient,
    ConfigurationError,
    GroundingVerificationError,
    IndexUnavailableError,
    InvalidQuestionError,
    MalformedModelOutputError,
    ProviderError,
    ProviderTimeoutError,
    load_llm_from_env,
    parse_dotenv_file,
)
from src.retrieve import HybridRetriever

_SECRET_PATTERN_RE = re.compile(
    r"(?:Bearer\s+\S+|(?:sk|gsk)-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{8,})",
    re.IGNORECASE,
)
_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp|var|opt|etc)/)[^\s\"';,)\]]+"
)
_SECRET_ENV_KEYS = ("LLM_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")
DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)


def _resolve_cors_origins() -> list[str]:
    """Return allowed CORS origins from CORS_ORIGINS env var or local frontend defaults."""
    raw = os.environ.get("CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def _sanitize_detail(message: str) -> str:
    """Redact configured secrets, token patterns, and internal filesystem paths from HTTP error details."""
    text = str(message or "").strip()
    dotenv_vars = parse_dotenv_file(DEFAULT_ROOT / ".env")
    for key in _SECRET_ENV_KEYS:
        for src in (os.environ.get(key, ""), dotenv_vars.get(key, "")):
            secret = src.strip()
            if len(secret) >= 4:
                text = text.replace(secret, "[REDACTED]")
    text = _SECRET_PATTERN_RE.sub("[REDACTED]", text)
    root_str = str(DEFAULT_ROOT)
    if root_str:
        text = text.replace(root_str, "[PATH]").replace(root_str.replace("\\", "/"), "[PATH]")
    text = _HOST_PATH_RE.sub("[PATH]", text)
    compact = " ".join(text.split())
    return compact[:400] if compact else "Request failed."


class AskRequest(BaseModel):
    """Public request schema for `POST /ask`."""

    question: StrictStr


class SourceItem(BaseModel):
    """Single validated citation entry returned inside `AskResponse.sources`."""

    model_config = ConfigDict(extra="forbid")

    section: str = Field(..., min_length=1)
    page: StrictInt = Field(..., ge=1, le=48)
    type: Literal["text", "table", "figure", "formula"]
    label: str

    @model_validator(mode="after")
    def _validate_label_rules(self) -> "SourceItem":
        if self.type in ("text", "formula") and self.label != "":
            raise ValueError(f"Citation type '{self.type}' must have an empty label.")
        if self.type in ("table", "figure") and not self.label.strip():
            raise ValueError(f"Citation type '{self.type}' must include a non-empty label.")
        return self


class AskResponse(BaseModel):
    """Public response contract for `POST /ask` with strictly two top-level keys."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(..., min_length=1)
    sources: list[SourceItem]


class HealthResponse(BaseModel):
    """Operational readiness payload for `GET /health`."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    index_loaded: bool
    chunk_count: StrictInt = Field(..., ge=0)


def get_validated_question(payload: AskRequest) -> str:
    """Validate incoming question text before loading index or LLM dependencies."""
    return validate_question(payload.question)


def get_retriever(request: Request) -> Any:
    """Provide the lifespan-cached retriever or raise `IndexUnavailableError`."""
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is not None:
        return retriever
    index_error = getattr(request.app.state, "index_error", None)
    if index_error:
        raise IndexUnavailableError(index_error)

    loader = getattr(request.app.state, "retriever_loader", load_retriever)
    try:
        loaded = loader()
    except IndexUnavailableError as exc:
        request.app.state.index_error = str(exc)
        raise
    except Exception as exc:
        msg = f"Retrieval index is unavailable: {exc}"
        request.app.state.index_error = msg
        raise IndexUnavailableError(msg) from exc
    request.app.state.retriever = loaded
    request.app.state.index_error = None
    return loaded


def get_llm() -> BaseLLMClient:
    """Resolve and return the configured LLM client from environment or `.env`."""
    return load_llm_from_env()


def create_app(
    *,
    retriever_loader: Callable[[], HybridRetriever] | None = None,
    out_dir: Path | str | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_out_dir = Path(out_dir) if out_dir is not None else (DEFAULT_ROOT / "output")
    resolved_frontend_dir = (
        Path(frontend_dir) if frontend_dir is not None else (DEFAULT_ROOT / "frontend")
    )
    active_loader = retriever_loader or (lambda: load_retriever(out_dir=resolved_out_dir))
    assets_dir = resolved_out_dir / "assets"

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        fastapi_app.state.retriever_loader = active_loader
        fastapi_app.state.retriever = None
        fastapi_app.state.index_error = None
        try:
            fastapi_app.state.retriever = active_loader()
        except IndexUnavailableError as exc:
            fastapi_app.state.index_error = str(exc)
        except Exception as exc:
            fastapi_app.state.index_error = f"Retrieval index is unavailable: {exc}"
        yield

    fastapi_app = FastAPI(
        title="NidusLab Machine Learning Essentials QA API",
        version="1.0.0",
        lifespan=lifespan,
    )
    fastapi_app.state.retriever_loader = active_loader
    fastapi_app.state.out_dir = resolved_out_dir

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    if assets_dir.is_dir():
        fastapi_app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    if resolved_frontend_dir.is_dir():
        def _frontend_file_response(filename: str, media_type: str) -> FileResponse:
            target = resolved_frontend_dir / filename
            if not target.is_file():
                raise HTTPException(status_code=404, detail=f"Frontend asset '{filename}' not found.")
            return FileResponse(path=str(target), media_type=media_type)

        @fastapi_app.get("/", include_in_schema=False)
        def frontend_index() -> FileResponse:
            return _frontend_file_response("index.html", "text/html")

        @fastapi_app.get("/styles.css", include_in_schema=False)
        def frontend_styles() -> FileResponse:
            return _frontend_file_response("styles.css", "text/css")

        @fastapi_app.get("/app.js", include_in_schema=False)
        def frontend_script() -> FileResponse:
            return _frontend_file_response("app.js", "application/javascript")

    error_status_map: tuple[tuple[type[Exception], int], ...] = (
        (InvalidQuestionError, 400),
        (IndexUnavailableError, 503),
        (ConfigurationError, 503),
        (ProviderTimeoutError, 504),
        (ProviderError, 502),
        (MalformedModelOutputError, 502),
        (GroundingVerificationError, 502),
    )

    for exc_cls, status_code in error_status_map:
        def _make_handler(code: int):
            async def _handler(_request: Request, exc: Exception) -> JSONResponse:
                return JSONResponse(
                    status_code=code,
                    content={"detail": _sanitize_detail(str(exc))},
                )

            return _handler

        fastapi_app.add_exception_handler(exc_cls, _make_handler(status_code))

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        retriever = getattr(request.app.state, "retriever", None)
        if retriever is None:
            return HealthResponse(status="degraded", index_loaded=False, chunk_count=0)
        chunk_count = len(getattr(retriever, "chunks", []))
        return HealthResponse(status="ok", index_loaded=True, chunk_count=chunk_count)

    @fastapi_app.post("/ask", response_model=AskResponse)
    def ask(
        question: str = Depends(get_validated_question),
        retriever: Any = Depends(get_retriever),
        llm: BaseLLMClient = Depends(get_llm),
    ) -> AskResponse:
        raw_result = answer_question(question, retriever=retriever, llm=llm)
        try:
            return AskResponse.model_validate(raw_result)
        except ValidationError as exc:
            raise GroundingVerificationError(
                "Answer payload failed public citation schema validation."
            ) from exc

    return fastapi_app


app = create_app()
