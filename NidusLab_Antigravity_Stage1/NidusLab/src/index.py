"""Build, validate, and persist Stage 3 FAISS semantic and BM25 lexical indices."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS = ROOT / "output" / "chunks.jsonl"
DEFAULT_OUT = ROOT / "output"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
ASSESSMENT_CANDIDATES = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
)
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# Ultra-generic function words excluded from BM25 while preserving domain terms
# such as 'no', 'yes', 'not', 'k', 'c', 'x', 'y', 'z', numbers, and identifiers.
_STOPWORDS = frozenset({
    "the", "a", "an", "of", "in", "on", "to", "is", "are", "was", "were",
    "for", "and", "or", "by", "with", "as", "at", "from", "that", "this",
    "it", "be", "its", "into", "about", "than", "their", "they", "which",
    "who", "whom", "can", "may", "will", "would", "could", "should", "has",
    "have", "had", "do", "does", "did", "when", "where", "how", "what",
    "why", "each", "all", "such", "more", "most", "other", "some", "only",
    "if", "then", "also", "one", "two", "these", "those", "there", "here",
})
_DOTTED_OR_HYPHEN_RE = re.compile(r"[a-z0-9]+(?:[._=-][a-z0-9]+)+|[a-z0-9]+")
_SUBWORD_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")


def tokenize_lexical(text: str) -> list[str]:
    """Tokenize technical textbook text while preserving identifiers, decimals, and subterms."""
    lowered = text.lower().replace("−", "-").replace("–", "-")
    tokens: list[str] = []
    for match in _DOTTED_OR_HYPHEN_RE.finditer(lowered):
        tok = match.group(0)
        if tok not in _STOPWORDS:
            tokens.append(tok)
        # Emit sub-tokens around '-', '=', '_' while keeping dotted decimals/IDs (e.g. '0.95', '7.1.1') intact.
        if any(sep in tok for sep in ("-", "=", "_")):
            for sub in _SUBWORD_RE.findall(tok):
                if sub and sub != tok and sub not in _STOPWORDS:
                    tokens.append(sub)
    return tokens


def load_chunks_jsonl(chunks_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load UTF-8 chunks.jsonl and return (chunks, sha256_hex)."""
    if not chunks_path.exists():
        raise FileNotFoundError(f"Missing chunks file: {chunks_path}")
    raw_bytes = chunks_path.read_bytes()
    if not raw_bytes.strip():
        raise ValueError(f"Empty chunks file: {chunks_path}")
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    chunks = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if not chunks:
        raise ValueError(f"No chunks parsed from: {chunks_path}")
    seen: set[str] = set()
    for idx, chk in enumerate(chunks):
        cid = chk.get("chunk_id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"{chunks_path.name} line {idx + 1}: missing or duplicate chunk_id.")
        seen.add(cid)
        if not isinstance(chk.get("text"), str) or not chk["text"].strip():
            raise ValueError(f"{chunks_path.name} ({cid}): empty chunk text.")
    return chunks, sha256_hex


def _token_distribution(counts: list[int], max_seq_length: int) -> dict[str, int]:
    buckets = {
        "1-64": 0,
        "65-128": 0,
        "129-192": 0,
        "193-256": 0,
        "257-384": 0,
        "385-512": 0,
        "513+": 0,
    }
    for c in counts:
        if c <= 64:
            buckets["1-64"] += 1
        elif c <= 128:
            buckets["65-128"] += 1
        elif c <= 192:
            buckets["129-192"] += 1
        elif c <= 256:
            buckets["193-256"] += 1
        elif c <= 384:
            buckets["257-384"] += 1
        elif c <= 512:
            buckets["385-512"] += 1
        else:
            buckets["513+"] += 1
    _ = max_seq_length
    return buckets


def validate_chunk_token_lengths(
    chunks: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
) -> dict[str, Any]:
    """Measure true untruncated token lengths against a model's max_seq_length."""
    counts: list[int] = []
    truncated: list[dict[str, Any]] = []

    for chk in chunks:
        ids = tokenizer.encode(chk["text"], truncation=False, add_special_tokens=True)
        tok_len = len(ids)
        counts.append(tok_len)
        if tok_len > max_seq_length:
            overflow_ids = ids[max_seq_length:-1] if len(ids) > max_seq_length + 1 else ids[max_seq_length:]
            truncated_tail = tokenizer.decode(overflow_ids, skip_special_tokens=True)
            truncated.append(
                {
                    "chunk_id": chk["chunk_id"],
                    "page": chk["page"],
                    "type": chk["type"],
                    "label": chk["label"],
                    "section": chk["section"],
                    "token_count": tok_len,
                    "max_seq_length": max_seq_length,
                    "overflow_tokens": tok_len - max_seq_length,
                    "truncated_tail_preview": truncated_tail[:160],
                }
            )

    sorted_counts = sorted(counts)
    p95_idx = min(len(sorted_counts) - 1, int(round(0.95 * (len(sorted_counts) - 1))))
    return {
        "max_seq_length": int(max_seq_length),
        "total_chunks": len(chunks),
        "min_tokens": min(counts),
        "max_tokens": max(counts),
        "mean_tokens": round(sum(counts) / len(counts), 2),
        "median_tokens": float(median(counts)),
        "p95_tokens": sorted_counts[p95_idx],
        "headroom_tokens": int(max_seq_length - max(counts)),
        "distribution": _token_distribution(counts, max_seq_length),
        "truncated_count": len(truncated),
        "truncated_chunks": truncated,
        "zero_truncation": len(truncated) == 0,
    }


def detect_truncation_sensitivity(
    model: SentenceTransformer,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify empirically that modifying the tail of the longest chunk changes its embedding."""
    tok = model.tokenizer
    longest_chunk = max(
        chunks,
        key=lambda c: len(tok.encode(c["text"], truncation=False, add_special_tokens=True)),
    )
    orig = longest_chunk["text"]
    tok_count = len(tok.encode(orig, truncation=False, add_special_tokens=True))
    perturbed = orig + " [TAIL_SENTINEL_VERIFICATION_MARKER]"
    vecs = model.encode(
        [orig, perturbed],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    cosine = float(np.dot(vecs[0], vecs[1]))
    l2_diff = float(np.linalg.norm(vecs[0] - vecs[1]))
    return {
        "tested_chunk_id": longest_chunk["chunk_id"],
        "tested_chunk_label_or_section": longest_chunk["label"] or longest_chunk["section"],
        "token_count": tok_count,
        "max_seq_length": int(model.max_seq_length),
        "tail_cosine_similarity": round(cosine, 8),
        "tail_l2_diff": round(l2_diff, 8),
        "tail_preserved_in_embedding": l2_diff > 1e-4,
    }


def load_embedding_model(
    model_name: str = DEFAULT_MODEL,
    local_files_only: bool | None = None,
) -> SentenceTransformer:
    """Load local SentenceTransformer on CPU, preferring local cache when available."""
    if local_files_only is True:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    if local_files_only is False:
        return SentenceTransformer(model_name, device="cpu", local_files_only=False)
    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(model_name, device="cpu", local_files_only=False)


def assess_model_compatibility(
    chunks: list[dict[str, Any]],
    candidates: tuple[str, ...] = ASSESSMENT_CANDIDATES,
) -> list[dict[str, Any]]:
    """Assess candidate local embedding models on runtime compatibility, token truncation, and vector sanity."""
    results: list[dict[str, Any]] = []
    texts = [c["text"] for c in chunks]
    for model_name in candidates:
        t_load = time.perf_counter()
        try:
            model = load_embedding_model(model_name)
            load_s = time.perf_counter() - t_load
            token_stats = validate_chunk_token_lengths(chunks, model.tokenizer, model.max_seq_length)
            trunc_probe = detect_truncation_sensitivity(model, chunks)
            t_enc = time.perf_counter()
            vecs = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            enc_s = time.perf_counter() - t_enc
            norms = np.linalg.norm(vecs, axis=1)
            results.append(
                {
                    "model_name": model_name,
                    "compatible": True,
                    "error": None,
                    "tokenizer_name": getattr(model.tokenizer, "name_or_path", model_name),
                    "embedding_dim": int(vecs.shape[1]),
                    "max_seq_length": int(model.max_seq_length),
                    "load_seconds": round(load_s, 3),
                    "encode_seconds": round(enc_s, 3),
                    "all_finite": bool(np.isfinite(vecs).all()),
                    "min_l2_norm": round(float(norms.min()), 6),
                    "max_l2_norm": round(float(norms.max()), 6),
                    "token_validation": token_stats,
                    "truncation_probe": trunc_probe,
                    "recommended": bool(token_stats["zero_truncation"] and trunc_probe["tail_preserved_in_embedding"]),
                }
            )
        except Exception as exc:
            results.append(
                {
                    "model_name": model_name,
                    "compatible": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "recommended": False,
                }
            )
    return results


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}_", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_faiss(target: Path, index: faiss.Index) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}_", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        faiss.write_index(index, str(tmp_path))
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_indices(
    chunks_path: Path = DEFAULT_CHUNKS,
    out_dir: Path = DEFAULT_OUT,
    model_name: str = DEFAULT_MODEL,
    run_compatibility_assessment: bool = True,
    fail_on_truncation: bool = True,
    local_files_only: bool | None = None,
) -> dict[str, Any]:
    """Build, validate, persist, and reload-verify FAISS and BM25 indices."""
    chunks_path = Path(chunks_path)
    out_dir = Path(out_dir)
    chunks, chunks_sha256 = load_chunks_jsonl(chunks_path)

    compat_results = assess_model_compatibility(chunks) if run_compatibility_assessment else []

    t0 = time.perf_counter()
    model = load_embedding_model(model_name, local_files_only=local_files_only)
    token_validation = validate_chunk_token_lengths(chunks, model.tokenizer, model.max_seq_length)
    trunc_probe = detect_truncation_sensitivity(model, chunks)

    if fail_on_truncation and not token_validation["zero_truncation"]:
        raise ValueError(
            f"Model {model_name} (max_seq_length={model.max_seq_length}) truncates "
            f"{token_validation['truncated_count']} chunks."
        )
    if fail_on_truncation and not trunc_probe["tail_preserved_in_embedding"]:
        raise ValueError(f"Truncation probe failed on longest chunk for {model_name}.")

    texts = [c["text"] for c in chunks]
    t_enc = time.perf_counter()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    encode_seconds = time.perf_counter() - t_enc

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite values detected in generated embeddings.")

    dim = int(embeddings.shape[1])
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    if faiss_index.ntotal != len(chunks):
        raise ValueError(f"FAISS ntotal={faiss_index.ntotal} != chunk count={len(chunks)}.")

    # Build and verify BM25 lexical corpus.
    t_bm25 = time.perf_counter()
    tokenized_docs = [tokenize_lexical(c["text"]) for c in chunks]
    if any(not doc for doc in tokenized_docs):
        raise ValueError("BM25 tokenization produced an empty token list for at least one chunk.")
    bm25 = BM25Okapi(tokenized_docs)
    bm25_build_seconds = time.perf_counter() - t_bm25

    query_instruction = BGE_QUERY_INSTRUCTION if "bge-" in model_name.lower() else ""

    index_meta = {
        "schema_version": "stage3_v1",
        "chunks_file": chunks_path.name,
        "chunks_jsonl_sha256": chunks_sha256,
        "chunk_count": len(chunks),
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "embedding_model": model_name,
        "tokenizer_name": getattr(model.tokenizer, "name_or_path", model_name),
        "max_seq_length": int(model.max_seq_length),
        "embedding_dim": dim,
        "normalized": True,
        "query_instruction": query_instruction,
        "faiss_index_type": "IndexFlatIP",
        "bm25_corpus_file": "bm25_corpus.json",
        "faiss_index_file": "faiss.index",
    }

    bm25_payload = {
        "chunks_jsonl_sha256": chunks_sha256,
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "tokenized_docs": tokenized_docs,
    }

    faiss_target = out_dir / "faiss.index"
    meta_target = out_dir / "index_meta.json"
    bm25_target = out_dir / "bm25_corpus.json"
    report_target = out_dir / "index_report.json"

    _atomic_write_faiss(faiss_target, faiss_index)
    _atomic_write_text(meta_target, json.dumps(index_meta, ensure_ascii=False, indent=2) + "\n")
    _atomic_write_text(bm25_target, json.dumps(bm25_payload, ensure_ascii=False) + "\n")

    # Reload persisted FAISS index from disk and verify exact parity with in-memory scores.
    t_reload = time.perf_counter()
    reloaded = faiss.read_index(str(faiss_target))
    reload_seconds = time.perf_counter() - t_reload
    probe_q = embeddings[:1]
    mem_scores, mem_ids = faiss_index.search(probe_q, min(5, len(chunks)))
    disk_scores, disk_ids = reloaded.search(probe_q, min(5, len(chunks)))
    max_score_diff = float(np.max(np.abs(mem_scores - disk_scores)))
    ids_match = bool(np.array_equal(mem_ids, disk_ids))
    if reloaded.ntotal != len(chunks) or reloaded.d != dim or not ids_match or max_score_diff > 1e-6:
        raise ValueError("Reloaded FAISS index failed persistence parity verification.")

    vocab_size = len(bm25.idf)
    total_seconds = time.perf_counter() - t0
    report = {
        "chunks_file": chunks_path.name,
        "chunks_jsonl_sha256": chunks_sha256,
        "selected_model": model_name,
        "tokenizer_name": index_meta["tokenizer_name"],
        "embedding_dim": dim,
        "max_seq_length": int(model.max_seq_length),
        "query_instruction": query_instruction,
        "chunk_count": len(chunks),
        "token_validation": token_validation,
        "truncation_probe": trunc_probe,
        "model_compatibility_assessment": compat_results,
        "faiss_persistence": {
            "index_file": faiss_target.name,
            "index_bytes": faiss_target.stat().st_size,
            "index_type": "IndexFlatIP",
            "ntotal": int(reloaded.ntotal),
            "dimension": int(reloaded.d),
            "reload_seconds": round(reload_seconds, 6),
            "reload_ids_match": ids_match,
            "reload_max_score_diff": max_score_diff,
        },
        "bm25": {
            "corpus_file": bm25_target.name,
            "corpus_bytes": bm25_target.stat().st_size,
            "vocabulary_size": int(vocab_size),
            "avg_doc_tokens": round(sum(len(d) for d in tokenized_docs) / len(tokenized_docs), 2),
            "build_seconds": round(bm25_build_seconds, 6),
        },
        "performance": {
            "encode_seconds": round(encode_seconds, 4),
            "total_index_build_seconds": round(total_seconds, 4),
        },
    }
    _atomic_write_text(report_target, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--skip-assessment", action="store_true")
    args = parser.parse_args()
    try:
        report = build_indices(
            chunks_path=args.chunks,
            out_dir=args.out,
            model_name=args.model,
            run_compatibility_assessment=not args.skip_assessment,
        )
        tv = report["token_validation"]
        print(
            f"Indexed {report['chunk_count']} chunks with {report['selected_model']} "
            f"(dim={report['embedding_dim']}, max_tokens={tv['max_tokens']}/{tv['max_seq_length']}, "
            f"truncated={tv['truncated_count']}). Wrote {args.out / 'faiss.index'}, "
            f"{args.out / 'bm25_corpus.json'}, and {args.out / 'index_report.json'}"
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Indexing failed: {exc}\n")


if __name__ == "__main__":
    main()
