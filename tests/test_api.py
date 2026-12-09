"""Unit and contract tests for the Stage 5 FastAPI service (`src/api.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from typing import Any
from unittest import mock

from fastapi.testclient import TestClient

from src.answer import UNSUPPORTED_ANSWER
from src.api import app as live_app, create_app, get_llm, get_retriever
from src.llm import (
    BaseLLMClient,
    ConfigurationError,
    GroundingVerificationError,
    IndexUnavailableError,
    MalformedModelOutputError,
    ProviderError,
    ProviderTimeoutError,
)
from src.retrieve import HybridRetriever


class StubRetriever:
    """Minimal in-memory retriever double avoiding disk/model loads in unit tests."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.chunks_by_id = {c["chunk_id"]: c for c in chunks}

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_metadata",
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _ = (query, mode, filters)
        hits: list[dict[str, Any]] = []
        for rank, chunk in enumerate(self.chunks[:top_k], 1):
            hits.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "source_record_ids": chunk.get("source_record_ids", []),
                    "citation": {
                        "section": chunk["section"],
                        "page": chunk["page"],
                        "type": chunk["type"],
                        "label": chunk["label"],
                    },
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata", {}),
                }
            )
        return hits


class StubLLM(BaseLLMClient):
    """Deterministic LLM double returning scripted JSON payloads or raising errors."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def generate_grounded_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        return self._handler(system_prompt, user_prompt, max_tokens)


SAMPLE_CHUNKS: list[dict[str, Any]] = [
    {
        "chunk_id": "chk-text-06",
        "source_record_ids": ["p06-0010"],
        "text": "One-hot encoding creates binary columns so categorical values have no false numeric order.",
        "section": "1.2 Data, Features and Targets",
        "page": 6,
        "type": "text",
        "label": "",
        "metadata": {},
    },
    {
        "chunk_id": "chk-table-47",
        "source_record_ids": ["p47-0338"],
        "text": "Algorithm = k-nearest neighbours | Scales to big data = slow. Algorithm = Kernel SVM | Scales to big data = slow.",
        "section": "A.1 Algorithm Selection Guide",
        "page": 47,
        "type": "table",
        "label": "Table A.1.1",
        "metadata": {},
    },
    {
        "chunk_id": "chk-fig-33",
        "source_record_ids": ["p33-0227"],
        "text": "Income above 40k? yes -> Debt ratio above 0.45? yes -> Reject",
        "section": "7.1 Decision Trees",
        "page": 33,
        "type": "figure",
        "label": "Figure 7.1.1",
        "metadata": {},
    },
    {
        "chunk_id": "chk-formula-20",
        "source_record_ids": ["p20-0120"],
        "text": "Sigmoid — sigmoid(z) = 1 / (1 + exp(-z))",
        "section": "4.1 Logistic Regression",
        "page": 20,
        "type": "formula",
        "label": "",
        "metadata": {"equation": "4.1.1"},
    },
]


class FastAPIServiceTests(unittest.TestCase):
    """Contract and error-mapping tests for `src.api` using offline test doubles."""

    def _make_stub_client(
        self,
        *,
        llm_handler=None,
        chunks: list[dict[str, Any]] | None = None,
    ) -> tuple[TestClient, Any]:
        retriever = StubRetriever(chunks if chunks is not None else SAMPLE_CHUNKS)
        test_app = create_app(retriever_loader=lambda: retriever)
        test_app.dependency_overrides[get_retriever] = lambda: retriever
        if llm_handler is not None:
            stub_llm = StubLLM(llm_handler)
            test_app.dependency_overrides[get_llm] = lambda: stub_llm
        return TestClient(test_app), test_app

    def test_health_ok(self) -> None:
        ok_retriever = StubRetriever(SAMPLE_CHUNKS)
        ok_app = create_app(retriever_loader=lambda: ok_retriever)
        with TestClient(ok_app) as client:
            resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body, {"status": "ok", "index_loaded": True, "chunk_count": len(SAMPLE_CHUNKS)})
        self.assertGreater(body["chunk_count"], 0)
        self.assertNotIn("api_key", resp.text.lower())

    def test_health_degraded_when_index_missing(self) -> None:
        def failing_loader() -> HybridRetriever:
            raise IndexUnavailableError(
                r"Missing D:\internal\secret\output\faiss.index; token gsk_dummysecret12345"
            )

        degraded_app = create_app(retriever_loader=failing_loader)
        with TestClient(degraded_app) as degraded_client:
            deg_resp = degraded_client.get("/health")
        self.assertEqual(deg_resp.status_code, 200)
        self.assertEqual(deg_resp.json(), {"status": "degraded", "index_loaded": False, "chunk_count": 0})
        self.assertNotIn("gsk_dummysecret12345", deg_resp.text)
        self.assertNotIn("faiss.index", deg_resp.text)

    def test_ask_valid_table_figure_formula_text_contract(self) -> None:
        cases = [
            ("Explain one-hot encoding.", "chk-text-06", "text", "", 6),
            ("Which algorithms are slow to scale to big data?", "chk-table-47", "table", "Table A.1.1", 47),
            ("What does Figure 7.1.1 show?", "chk-fig-33", "figure", "Figure 7.1.1", 33),
            ("What is the sigmoid formula?", "chk-formula-20", "formula", "", 20),
        ]
        for question, cid, expected_type, expected_label, expected_page in cases:
            with self.subTest(citation_type=expected_type):
                single_chunk = [c for c in SAMPLE_CHUNKS if c["chunk_id"] == cid]
                client, test_app = self._make_stub_client(
                    chunks=single_chunk,
                    llm_handler=lambda s, u, m, target_cid=cid: {
                        "supported": True,
                        "answer": "Grounded textbook answer.",
                        "cited_chunk_ids": [target_cid],
                    },
                )
                with client:
                    resp = client.post("/ask", json={"question": question})
                test_app.dependency_overrides.clear()
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(set(data.keys()), {"answer", "sources"})
                self.assertEqual(len(data["sources"]), 1)
                src = data["sources"][0]
                self.assertEqual(set(src.keys()), {"section", "page", "type", "label"})
                self.assertTrue(1 <= src["page"] <= 48)
                self.assertEqual(src["page"], expected_page)
                self.assertEqual(src["type"], expected_type)
                self.assertEqual(src["label"], expected_label)
                if expected_type in ("text", "formula"):
                    self.assertEqual(src["label"], "")
                else:
                    self.assertTrue(src["label"])

    def test_ask_unsupported_returns_200_empty_sources(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {
                "supported": False,
                "answer": UNSUPPORTED_ANSWER,
                "cited_chunk_ids": [],
            }
        )
        with client:
            resp = client.post("/ask", json={"question": "What are the Adam optimiser beta defaults?"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"answer": UNSUPPORTED_ANSWER, "sources": []})

    def test_ask_blank_and_whitespace_question_returns_400(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with client:
            for blank in ("", "   \n\t  "):
                resp = client.post("/ask", json={"question": blank})
                self.assertEqual(resp.status_code, 400, f"Expected 400 for {blank!r}, got {resp.status_code}")
                self.assertIn("detail", resp.json())

    def test_ask_too_long_or_control_char_question_returns_400(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with client:
            for invalid_q in ("bad\x00question", "x" * 2001):
                resp = client.post("/ask", json={"question": invalid_q})
                self.assertEqual(resp.status_code, 400, f"Expected 400 for len={len(invalid_q)}, got {resp.status_code}")
                self.assertIn("detail", resp.json())

    def test_ask_missing_or_non_string_question_returns_422(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with client:
            for payload in ({}, {"question": 123}, {"question": None}, {"question": True}):
                resp = client.post("/ask", json=payload)
                self.assertEqual(resp.status_code, 422, f"Expected 422 for {payload!r}, got {resp.status_code}")

    def test_ask_missing_index_returns_503(self) -> None:
        def failing_loader() -> HybridRetriever:
            raise IndexUnavailableError(
                r"Missing D:\internal\secret\output\faiss.index; token sk-secret-should-not-leak"
            )

        degraded_app = create_app(retriever_loader=failing_loader)
        degraded_app.dependency_overrides[get_llm] = lambda: StubLLM(
            lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with TestClient(degraded_app) as client:
            resp = client.post("/ask", json={"question": "What is overfitting?"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("detail", resp.json())
        self.assertNotIn("sk-secret-should-not-leak", resp.text)
        self.assertNotIn(r"D:\internal\secret", resp.text)

    def test_ask_missing_config_returns_503(self) -> None:
        retriever = StubRetriever(SAMPLE_CHUNKS)
        test_app = create_app(retriever_loader=lambda: retriever)
        test_app.dependency_overrides[get_retriever] = lambda: retriever

        def missing_cfg_llm() -> BaseLLMClient:
            raise ConfigurationError("LLM_PROVIDER is not configured.")

        test_app.dependency_overrides[get_llm] = missing_cfg_llm
        with TestClient(test_app) as client:
            resp = client.post("/ask", json={"question": "What is overfitting?"})
        self.assertEqual(resp.status_code, 503)
        self.assertIn("detail", resp.json())

    def test_ask_provider_timeout_returns_504(self) -> None:
        def timeout_handler(s, u, m):
            raise ProviderTimeoutError("LLM provider 'groq' timed out after 30.0s.")

        client, _ = self._make_stub_client(llm_handler=timeout_handler)
        with client:
            resp = client.post("/ask", json={"question": "Explain one-hot encoding."})
        self.assertEqual(resp.status_code, 504)
        self.assertIn("timed out", resp.json()["detail"].lower())

    def test_ask_provider_malformed_and_grounding_errors_return_502(self) -> None:
        # 1. ProviderError with secret redaction -> HTTP 502
        with mock.patch.dict(os.environ, {"LLM_API_KEY": "custom-env-secret-val"}):
            def env_err_handler(s, u, m):
                raise ProviderError(
                    "HTTP 500 error with custom-env-secret-val and Bearer gsk_real_secret_token_999"
                )

            client_err, _ = self._make_stub_client(llm_handler=env_err_handler)
            with client_err:
                resp_err = client_err.post("/ask", json={"question": "Explain one-hot encoding."})
        self.assertEqual(resp_err.status_code, 502)
        detail = resp_err.json()["detail"]
        self.assertNotIn("custom-env-secret-val", detail)
        self.assertNotIn("gsk_real_secret_token_999", detail)
        self.assertIn("[REDACTED]", detail)

        # 2. MalformedModelOutputError -> HTTP 502
        def malformed_handler(s, u, m):
            raise MalformedModelOutputError("Model output is not valid JSON.")

        client_bad_json, _ = self._make_stub_client(llm_handler=malformed_handler)
        with client_bad_json:
            resp_json = client_bad_json.post("/ask", json={"question": "Explain one-hot encoding."})
        self.assertEqual(resp_json.status_code, 502)
        self.assertIn("detail", resp_json.json())

        # 3. Fabricated chunk ID triggers GroundingVerificationError inside answer_question -> HTTP 502
        client_bad_cite, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {
                "supported": True,
                "answer": "Fabricated claim.",
                "cited_chunk_ids": ["chk-does-not-exist"],
            }
        )
        with client_bad_cite:
            resp_cite = client_bad_cite.post("/ask", json={"question": "Explain one-hot encoding."})
        self.assertEqual(resp_cite.status_code, 502)
        self.assertIn("detail", resp_cite.json())

        # 4. Explicitly raised GroundingVerificationError -> HTTP 502
        def grounding_handler(s, u, m):
            raise GroundingVerificationError("Contradicts Table 3.5.1.")

        client_ground, _ = self._make_stub_client(llm_handler=grounding_handler)
        with client_ground:
            resp_ground = client_ground.post("/ask", json={"question": "Does ridge set weights to zero?"})
        self.assertEqual(resp_ground.status_code, 502)

    def test_ask_real_retriever_with_stub_llm_end_to_end(self) -> None:
        stub_llm = StubLLM(
            lambda s, u, m: {
                "supported": True,
                "answer": "In Table A.1.1, k-nearest neighbours and Kernel SVM are marked slow under 'Scales to big data'.",
                "cited_chunk_ids": ["chk-p47-e48bbc7900282509"],
            }
        )
        live_app.dependency_overrides[get_llm] = lambda: stub_llm
        self.addCleanup(live_app.dependency_overrides.clear)

        with TestClient(live_app) as client:
            health_resp = client.get("/health")
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json(), {"status": "ok", "index_loaded": True, "chunk_count": 166})

            ask_resp = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"})
            self.assertEqual(ask_resp.status_code, 200)
            payload = ask_resp.json()
            self.assertEqual(set(payload.keys()), {"answer", "sources"})
            self.assertEqual(
                payload["sources"],
                [{"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}],
            )

    def test_cors_preflight_allows_local_frontend(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with client:
            resp = client.options(
                "/ask",
                headers={
                    "Origin": "http://127.0.0.1:3000",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type",
                },
            )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://127.0.0.1:3000")

        with mock.patch.dict(os.environ, {"CORS_ORIGINS": "https://custom.local:8443"}):
            custom_app = create_app(retriever_loader=lambda: StubRetriever(SAMPLE_CHUNKS))
            with TestClient(custom_app) as custom_client:
                custom_resp = custom_client.options(
                    "/ask",
                    headers={
                        "Origin": "https://custom.local:8443",
                        "Access-Control-Request-Method": "POST",
                    },
                )
            self.assertEqual(custom_resp.status_code, 200)
            self.assertEqual(custom_resp.headers.get("access-control-allow-origin"), "https://custom.local:8443")

    def test_cors_blocks_unlisted_origin(self) -> None:
        client, _ = self._make_stub_client(
            llm_handler=lambda s, u, m: {"supported": False, "answer": UNSUPPORTED_ANSWER, "cited_chunk_ids": []}
        )
        with client:
            resp = client.options(
                "/ask",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
        self.assertNotEqual(resp.headers.get("access-control-allow-origin"), "https://evil.example.com")
        self.assertIsNone(resp.headers.get("access-control-allow-origin"))

    def test_pdf_crop_assets_served_when_present(self) -> None:
        assets_dir = Path(__file__).resolve().parents[1] / "output" / "assets"
        self.assertTrue((assets_dir / "table_A.1.1.png").is_file(), "Expected extracted table_A.1.1.png")
        self.assertTrue((assets_dir / "figure_7.1.1.png").is_file(), "Expected extracted figure_7.1.1.png")

        retriever = StubRetriever(SAMPLE_CHUNKS)
        app_with_assets = create_app(retriever_loader=lambda: retriever)
        with TestClient(app_with_assets) as client:
            table_resp = client.get("/assets/table_A.1.1.png")
            fig_resp = client.get("/assets/figure_7.1.1.png")
        self.assertEqual(table_resp.status_code, 200)
        self.assertEqual(table_resp.headers.get("content-type", ""), "image/png")
        self.assertGreater(len(table_resp.content), 100)
        self.assertEqual(fig_resp.status_code, 200)
        self.assertEqual(fig_resp.headers.get("content-type", ""), "image/png")
        self.assertGreater(len(fig_resp.content), 100)

    def test_app_starts_cleanly_without_assets_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_out = Path(tmp_dir) / "missing_output"
            no_assets_app = create_app(out_dir=missing_out)
            with TestClient(no_assets_app) as client:
                root_resp = client.get("/")
                health_resp = client.get("/health")
            self.assertEqual(root_resp.status_code, 200)
            self.assertEqual(health_resp.status_code, 200)
            self.assertEqual(health_resp.json(), {"status": "degraded", "index_loaded": False, "chunk_count": 0})

            missing_frontend = Path(tmp_dir) / "missing_frontend"
            api_only_app = create_app(out_dir=missing_out, frontend_dir=missing_frontend)
            with TestClient(api_only_app) as api_client:
                no_ui_resp = api_client.get("/")
                no_ui_health = api_client.get("/health")
            self.assertEqual(no_ui_resp.status_code, 404)
            self.assertEqual(no_ui_health.status_code, 200)
            self.assertEqual(no_ui_health.json(), {"status": "degraded", "index_loaded": False, "chunk_count": 0})

    def test_unified_same_origin_frontend_routes_served(self) -> None:
        retriever = StubRetriever(SAMPLE_CHUNKS)
        unified_app = create_app(retriever_loader=lambda: retriever)
        with TestClient(unified_app) as client:
            index_resp = client.get("/")
            css_resp = client.get("/styles.css")
            js_resp = client.get("/app.js")
        self.assertEqual(index_resp.status_code, 200)
        self.assertIn("text/html", index_resp.headers.get("content-type", ""))
        self.assertIn("./styles.css", index_resp.text)
        self.assertIn("./app.js", index_resp.text)
        self.assertEqual(css_resp.status_code, 200)
        self.assertIn("text/css", css_resp.headers.get("content-type", ""))
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("javascript", js_resp.headers.get("content-type", "").lower())
        self.assertIn('["3000", "5173"].includes(window.location.port)', js_text := js_resp.text)
        self.assertIn("http://127.0.0.1:8000", js_text)

    def test_standalone_chatgpt_frontend_files_present(self) -> None:
        root = Path(__file__).resolve().parents[1]
        frontend_dir = root / "frontend"
        self.assertFalse((root / "src" / "static").exists(), "Coupled src/static directory should be removed.")

        index_file = frontend_dir / "index.html"
        css_file = frontend_dir / "styles.css"
        js_file = frontend_dir / "app.js"
        self.assertTrue(index_file.is_file())
        self.assertTrue(css_file.is_file())
        self.assertTrue(js_file.is_file())

        html_text = index_file.read_text(encoding="utf-8")
        self.assertIn('data-theme="dark"', html_text)
        self.assertIn("./styles.css", html_text)
        self.assertIn("./app.js", html_text)
        self.assertIn("New chat", html_text)
        self.assertNotIn("/static/", html_text)

        css_text = css_file.read_text(encoding="utf-8")
        self.assertIn("#212121", css_text)
        self.assertIn("#171717", css_text)

        js_text = js_file.read_text(encoding="utf-8")
        self.assertIn("API_BASE_URL", js_text)
        self.assertIn("${API_BASE_URL}/health", js_text)
        self.assertIn("${API_BASE_URL}/ask", js_text)
        self.assertIn("${API_BASE_URL}/assets/", js_text)

    def test_npm_run_dev_scripts_and_launchers_exist(self) -> None:
        root = Path(__file__).resolve().parents[1]
        root_pkg_path = root / "package.json"
        frontend_pkg_path = root / "frontend" / "package.json"
        dev_launcher = root / "scripts" / "dev.mjs"
        frontend_server = root / "frontend" / "dev-server.mjs"

        self.assertTrue(root_pkg_path.is_file())
        self.assertTrue(frontend_pkg_path.is_file())
        self.assertTrue(dev_launcher.is_file())
        self.assertTrue(frontend_server.is_file())

        root_pkg = json.loads(root_pkg_path.read_text(encoding="utf-8"))
        frontend_pkg = json.loads(frontend_pkg_path.read_text(encoding="utf-8"))
        self.assertEqual(root_pkg.get("scripts", {}).get("dev"), "node scripts/dev.mjs")
        self.assertEqual(root_pkg.get("scripts", {}).get("dev:backend"), "node scripts/dev.mjs --backend-only")
        self.assertEqual(root_pkg.get("scripts", {}).get("dev:frontend"), "node frontend/dev-server.mjs")
        self.assertEqual(frontend_pkg.get("scripts", {}).get("dev"), "node dev-server.mjs")
        self.assertFalse(root_pkg.get("dependencies"))
        self.assertFalse(root_pkg.get("devDependencies"))
        self.assertFalse(frontend_pkg.get("dependencies"))
        self.assertFalse(frontend_pkg.get("devDependencies"))

        launcher_src = dev_launcher.read_text(encoding="utf-8")
        self.assertIn("uvicorn", launcher_src)
        self.assertIn("dev-server.mjs", launcher_src)
        server_src = frontend_server.read_text(encoding="utf-8")
        self.assertIn("FRONTEND_PORT", server_src)
        self.assertIn("no-store", server_src)


if __name__ == "__main__":
    unittest.main()
