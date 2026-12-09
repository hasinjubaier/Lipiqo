"""FastAPI service exposing grounded PDF question answering (`POST /ask`) and health checks."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
import re
from typing import Any, Callable, Literal

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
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
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    active_loader = retriever_loader or load_retriever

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
