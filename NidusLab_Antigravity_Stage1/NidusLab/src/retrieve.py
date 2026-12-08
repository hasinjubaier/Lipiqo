"""Load persisted Stage 3 indices and execute lexical, semantic, RRF, and metadata-aware retrieval."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .index import DEFAULT_OUT, load_chunks_jsonl, load_embedding_model, tokenize_lexical

VALID_MODES = ("lexical", "semantic", "hybrid_rrf", "hybrid_metadata", "hybrid")
VALID_TYPES = ("text", "table", "figure", "formula")

_LABEL_REF_RE = re.compile(r"\b(table|figure)\s+([a0-9]+\.\d+\.\d+)\b", re.IGNORECASE)
_EQUATION_REF_RE = re.compile(r"\bequation\s+([0-9]+\.\d+\.\d+)\b", re.IGNORECASE)
_SECTION_NUM_RE = re.compile(r"\b([a0-9]+\.\d+)\b", re.IGNORECASE)
_EXERCISE_INTENT_RE = re.compile(r"\b(exercises?|homework|problem\s+\d+\.\d+)\b", re.IGNORECASE)
_SUMMARY_INTENT_RE = re.compile(r"\b(summary|recap|takeaways?|overview)\b", re.IGNORECASE)


def _matches_filters(chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    if "page" in filters and chunk["page"] != filters["page"]:
        return False
    if "pages" in filters and chunk["page"] not in set(filters["pages"]):
        return False
    if "type" in filters and chunk["type"] != filters["type"]:
        return False
    if "types" in filters and chunk["type"] not in set(filters["types"]):
        return False
    subtype = chunk.get("metadata", {}).get("subtype")
    if "subtype" in filters and subtype != filters["subtype"]:
        return False
    if "subtypes" in filters and subtype not in set(filters["subtypes"]):
        return False
    if "exclude_subtypes" in filters and subtype in set(filters["exclude_subtypes"]):
        return False
    if "section" in filters and filters["section"].lower() not in chunk["section"].lower():
        return False
    if "label" in filters and chunk["label"].lower() != str(filters["label"]).lower():
        return False
    return True


def _extract_query_hints(query: str) -> dict[str, Any]:
    labels = {f"{m.group(1).lower()} {m.group(2).lower()}" for m in _LABEL_REF_RE.finditer(query)}
    equations = {m.group(1).lower() for m in _EQUATION_REF_RE.finditer(query)}
    sec_nums = {m.group(1).lower() for m in _SECTION_NUM_RE.finditer(query)}
    exercise_intent = bool(_EXERCISE_INTENT_RE.search(query))
    summary_intent = bool(_SUMMARY_INTENT_RE.search(query))
    return {
        "labels": labels,
        "equations": equations,
        "sec_nums": sec_nums,
        "exercise_intent": exercise_intent,
        "summary_intent": summary_intent,
    }


def _metadata_adjustment(chunk: dict[str, Any], hints: dict[str, Any]) -> tuple[float, float, dict[str, Any]]:
    """Return (additive_boost, multiplier, signals) from generic structural metadata."""
    additive = 0.0
    multiplier = 1.0
    signals: dict[str, Any] = {}

    if chunk["label"] and chunk["label"].lower() in hints["labels"]:
        additive += 0.015
        signals["label_match"] = chunk["label"]

    eq_num = str(chunk.get("metadata", {}).get("equation", "")).lower()
    if eq_num and eq_num in hints["equations"]:
        additive += 0.015
        signals["equation_match"] = eq_num

    sec_lower = chunk["section"].lower()
    sec_prefix = sec_lower.split(" ", 1)[0]
    if sec_prefix in hints["sec_nums"]:
        additive += 0.006
        signals["section_number_match"] = sec_prefix

    subtype = chunk.get("metadata", {}).get("subtype")
    if subtype == "exercise" and not hints["exercise_intent"]:
        multiplier = 0.85
        signals["exercise_downweight"] = multiplier
    elif subtype == "chapter_summary" and not hints["summary_intent"]:
        multiplier = 0.94
        signals["summary_downweight"] = multiplier

    return additive, multiplier, signals


class HybridRetriever:
    """Deterministic lexical, semantic, RRF, and metadata-aware retriever over persisted indices."""

    def __init__(
        self,
        out_dir: Path = DEFAULT_OUT,
        chunks_path: Path | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.chunks_path = Path(chunks_path) if chunks_path is not None else self.out_dir / "chunks.jsonl"
        self.meta_path = self.out_dir / "index_meta.json"
        self.faiss_path = self.out_dir / "faiss.index"
        self.bm25_path = self.out_dir / "bm25_corpus.json"

        self.chunks, chunks_sha = load_chunks_jsonl(self.chunks_path)
        self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}
        self.id_to_pos = {c["chunk_id"]: idx for idx, c in enumerate(self.chunks)}

        for req_path, desc in (
            (self.meta_path, "index metadata"),
            (self.faiss_path, "FAISS index"),
            (self.bm25_path, "BM25 corpus"),
        ):
            if not req_path.exists():
                raise FileNotFoundError(f"Missing {desc} file: {req_path}")

        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        if self.meta.get("chunks_jsonl_sha256") != chunks_sha:
            raise ValueError(
                f"Stale index_meta.json: chunks SHA-256 mismatch "
                f"({self.meta.get('chunks_jsonl_sha256')} != {chunks_sha}). Rebuild with python -m src.index."
            )
        if self.meta.get("chunk_ids") != [c["chunk_id"] for c in self.chunks]:
            raise ValueError("index_meta.json chunk_ids order does not match chunks.jsonl.")

        self.faiss_index = faiss.read_index(str(self.faiss_path))
        if self.faiss_index.ntotal != len(self.chunks) or self.faiss_index.d != self.meta["embedding_dim"]:
            raise ValueError(
                f"Corrupted or mismatched FAISS index: ntotal={self.faiss_index.ntotal}, "
                f"expected={len(self.chunks)}, dim={self.faiss_index.d}"
            )

        bm25_payload = json.loads(self.bm25_path.read_text(encoding="utf-8"))
        if bm25_payload.get("chunks_jsonl_sha256") != chunks_sha:
            raise ValueError("Stale bm25_corpus.json: chunks SHA-256 mismatch.")
        self.bm25 = BM25Okapi(bm25_payload["tokenized_docs"])

        self.model = load_embedding_model(
            self.meta["embedding_model"],
            local_files_only=local_files_only,
        )
        self.query_instruction = str(self.meta.get("query_instruction", ""))

    def _encode_query(self, query: str) -> np.ndarray:
        text = f"{self.query_instruction}{query}" if self.query_instruction else query
        vec = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        if not np.isfinite(vec).all():
            raise ValueError("Non-finite query embedding produced.")
        return vec

    def _lexical_scores(self, query: str) -> np.ndarray:
        q_tokens = tokenize_lexical(query)
        if not q_tokens:
            return np.zeros(len(self.chunks), dtype=np.float64)
        return np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)

    def _semantic_scores(self, query: str) -> np.ndarray:
        q_vec = self._encode_query(query)
        raw_scores, raw_ids = self.faiss_index.search(q_vec, len(self.chunks))
        scores = np.full(len(self.chunks), -1.0, dtype=np.float64)
        for idx, sc in zip(raw_ids[0], raw_scores[0]):
            if idx >= 0:
                scores[int(idx)] = float(sc)
        return scores

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_metadata",
        filters: dict[str, Any] | None = None,
        rrf_k: int = 60,
        candidate_pool: int = 60,
    ) -> list[dict[str, Any]]:
        """Retrieve top_k chunks using lexical, semantic, hybrid_rrf, or hybrid_metadata mode."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid retrieval mode '{mode}'; expected one of {VALID_MODES}.")
        if mode == "hybrid":
            mode = "hybrid_metadata"

        eligible_indices = [i for i, c in enumerate(self.chunks) if _matches_filters(c, filters)]
        if not eligible_indices:
            return []

        lex_scores = self._lexical_scores(query) if mode in ("lexical", "hybrid_rrf", "hybrid_metadata") else None
        sem_scores = self._semantic_scores(query) if mode in ("semantic", "hybrid_rrf", "hybrid_metadata") else None

        lex_ranks: dict[int, int] = {}
        sem_ranks: dict[int, int] = {}

        if lex_scores is not None:
            lex_order = sorted(
                eligible_indices,
                key=lambda i: (-float(lex_scores[i]), self.chunks[i]["chunk_id"]),
            )
            for rank, idx in enumerate(lex_order[:candidate_pool], 1):
                if lex_scores[idx] > 0.0:
                    lex_ranks[idx] = rank

        if sem_scores is not None:
            sem_order = sorted(
                eligible_indices,
                key=lambda i: (-float(sem_scores[i]), self.chunks[i]["chunk_id"]),
            )
            for rank, idx in enumerate(sem_order[:candidate_pool], 1):
                sem_ranks[idx] = rank

        hints = _extract_query_hints(query) if mode == "hybrid_metadata" else None
        scored: list[tuple[tuple[float, float, float, str], int, dict[str, Any]]] = []

        for idx in eligible_indices:
            chk = self.chunks[idx]
            l_score = float(lex_scores[idx]) if lex_scores is not None else 0.0
            s_score = float(sem_scores[idx]) if sem_scores is not None else 0.0
            l_rank = lex_ranks.get(idx)
            s_rank = sem_ranks.get(idx)

            meta_signals: dict[str, Any] = {}
            if mode == "lexical":
                final_score = l_score
                tie_key = (-final_score, 0.0, 0.0, chk["chunk_id"])
            elif mode == "semantic":
                final_score = s_score
                tie_key = (-final_score, 0.0, 0.0, chk["chunk_id"])
            else:
                rrf_score = 0.0
                if l_rank is not None:
                    rrf_score += 1.0 / (rrf_k + l_rank)
                if s_rank is not None:
                    rrf_score += 1.0 / (rrf_k + s_rank)

                if mode == "hybrid_metadata" and hints is not None:
                    add_boost, mult, signals = _metadata_adjustment(chk, hints)
                    final_score = (rrf_score + add_boost) * mult
                    meta_signals = {
                        "rrf_base": round(rrf_score, 8),
                        "additive_boost": add_boost,
                        "multiplier": mult,
                        "signals": signals,
                    }
                else:
                    final_score = rrf_score
                tie_key = (-final_score, -s_score, -l_score, chk["chunk_id"])

            scored.append(
                (
                    tie_key,
                    idx,
                    {
                        "score": round(final_score, 8),
                        "semantic_score": round(s_score, 6) if sem_scores is not None else None,
                        "lexical_score": round(l_score, 6) if lex_scores is not None else None,
                        "semantic_rank": s_rank,
                        "lexical_rank": l_rank,
                        "metadata_scoring": meta_signals,
                    },
                )
            )

        scored.sort(key=lambda item: item[0])
        results: list[dict[str, Any]] = []
        for final_rank, (_, idx, diag) in enumerate(scored[:top_k], 1):
            chk = self.chunks[idx]
            results.append(
                {
                    "rank": final_rank,
                    "chunk_id": chk["chunk_id"],
                    "source_record_ids": chk["source_record_ids"],
                    "citation": {
                        "section": chk["section"],
                        "page": chk["page"],
                        "type": chk["type"],
                        "label": chk["label"],
                    },
                    "text": chk["text"],
                    "metadata": chk["metadata"],
                    **diag,
                }
            )
        return results


def validate_citation_integrity(
    results: list[dict[str, Any]],
    chunks_by_id: dict[str, dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]] | None = None,
    assets_root: Path | None = None,
) -> list[str]:
    """Verify every retrieved hit carries valid, uncorrupted citation metadata matching Stage 1 & 2."""
    errors: list[str] = []
    seen_chunk_ids: set[str] = set()

    for pos, hit in enumerate(results, 1):
        cid = hit.get("chunk_id")
        if cid in seen_chunk_ids:
            errors.append(f"pos {pos}: duplicate chunk_id {cid}")
        seen_chunk_ids.add(cid)

        chk = chunks_by_id.get(cid)
        if not chk:
            errors.append(f"pos {pos}: unknown chunk_id {cid}")
            continue

        cit = hit.get("citation")
        if not isinstance(cit, dict):
            errors.append(f"{cid}: missing citation dict")
            continue
        if set(cit.keys()) != {"section", "page", "type", "label"}:
            errors.append(f"{cid}: unexpected citation keys {sorted(cit.keys())}")
            continue

        for field in ("section", "page", "type", "label"):
            if cit[field] != chk[field]:
                errors.append(f"{cid}: citation.{field}={cit[field]!r} != chunk.{field}={chk[field]!r}")

        if cit["type"] not in VALID_TYPES:
            errors.append(f"{cid}: invalid citation type {cit['type']!r}")
        if not isinstance(cit["page"], int) or isinstance(cit["page"], bool) or not (1 <= cit["page"] <= 48):
            errors.append(f"{cid}: invalid citation page {cit['page']!r}")
        if cit["type"] in ("table", "figure") and not str(cit["label"]).strip():
            errors.append(f"{cid}: {cit['type']} missing citation label")
        if cit["type"] in ("text", "formula") and str(cit["label"]).strip():
            errors.append(f"{cid}: {cit['type']} must have empty citation label")

        if assets_root is not None and cit["type"] in ("table", "figure"):
            asset_rel = chk.get("metadata", {}).get("asset")
            if not asset_rel or not (assets_root / asset_rel).exists():
                errors.append(f"{cid}: missing asset file {asset_rel!r}")

        if records_by_id is not None:
            for rid in hit.get("source_record_ids", []):
                rec = records_by_id.get(rid)
                if not rec:
                    errors.append(f"{cid}: unknown source_record_id {rid}")
                elif rec["page"] != cit["page"] or rec["section"] != cit["section"] or rec["label"] != cit["label"]:
                    errors.append(f"{cid}: citation disagrees with source record {rid}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, type=str)
    parser.add_argument("--mode", default="hybrid_metadata", choices=VALID_MODES)
    parser.add_argument("--top-k", default=5, type=int)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    parser.add_argument("--type", dest="filter_type", default=None, choices=VALID_TYPES)
    parser.add_argument("--page", dest="filter_page", default=None, type=int)
    args = parser.parse_args()

    filters: dict[str, Any] = {}
    if args.filter_type:
        filters["type"] = args.filter_type
    if args.filter_page is not None:
        filters["page"] = args.filter_page

    try:
        retriever = HybridRetriever(out_dir=args.out)
        hits = retriever.search(args.query, top_k=args.top_k, mode=args.mode, filters=filters or None)
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Retrieval failed: {exc}\n")


if __name__ == "__main__":
    main()
