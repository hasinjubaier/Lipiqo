"""Chunk extracted textbook records into deterministic, traceable retrieval units."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "output" / "records.json"
DEFAULT_PAGES = ROOT / "output" / "pages.json"
DEFAULT_OUT = ROOT / "output"
DEFAULT_TARGET_WORDS = 200
SOURCE_DOCUMENT = "Machine_Learning_Essentials.pdf"

EXTERNAL_TYPES = ("text", "table", "figure", "formula")
MIN_PAGE = 1
MAX_PAGE = 48

# Abbreviations whose trailing period must never trigger a sentence split.
ABBREVIATIONS = frozenset({
    "e.g.", "i.e.", "etc.", "vs.", "cf.", "al.", "dr.", "prof.", "mr.",
    "mrs.", "ms.", "st.", "no.", "fig.", "eq.", "tab.", "sec.", "ch.",
    "ed.", "vol.", "pp.", "p.", "approx.", "ca.", "u.s.", "u.k.",
})
_SENTENCE_END_RE = re.compile(r'([.!?]+(?:["”’)\]]+)?)(?=\s+|$)')
_TRAILING_EQ_ID_RE = re.compile(r'^\s*\([A-Za-z0-9]+(?:\.\d+)+\)')


def _count_words(text: str) -> int:
    return len(text.split())


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _validate_str(value: Any, field: str, filename: str, context: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{filename} ({context}): field '{field}' must be a string.")
    if not allow_empty and not value.strip():
        raise ValueError(f"{filename} ({context}): field '{field}' must be non-empty.")
    return value


def _validate_page_int(value: Any, field: str, filename: str, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{filename} ({context}): field '{field}' must be an integer.")
    if not (MIN_PAGE <= value <= MAX_PAGE):
        raise ValueError(
            f"{filename} ({context}): field '{field}'={value} is outside valid range {MIN_PAGE}..{MAX_PAGE}."
        )
    return value


def _load_json_list(path: Path, label: str) -> list[Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} file: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Unreadable {label} file {path}: {exc}") from exc
    if not raw.strip():
        raise ValueError(f"Empty {label} file: {path}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {label} file {path}: {exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty JSON array.")
    return data


def _validate_pages_file(pages_path: Path) -> set[int]:
    """Validate pages.json for inspection/bounds checking without indexing its text."""
    pages = _load_json_list(pages_path, "pages")
    valid_pages: set[int] = set()
    for idx, entry in enumerate(pages, 1):
        ctx = f"index {idx}"
        if not isinstance(entry, dict):
            raise ValueError(f"{pages_path.name} ({ctx}): page entry must be an object.")
        pnum = _validate_page_int(entry.get("page"), "page", pages_path.name, ctx)
        _validate_str(entry.get("text"), "text", pages_path.name, f"page {pnum} ({ctx})")
        if pnum in valid_pages:
            raise ValueError(f"{pages_path.name} ({ctx}): duplicate page number {pnum}.")
        valid_pages.add(pnum)
    return valid_pages


def _validate_record(
    rec: Any,
    idx: int,
    filename: str,
    seen_ids: dict[str, int],
    valid_pages: set[int] | None,
) -> None:
    pos_ctx = f"position {idx}"
    if not isinstance(rec, dict):
        raise ValueError(f"{filename} ({pos_ctx}): record must be a JSON object.")

    rid = _validate_str(rec.get("id"), "id", filename, pos_ctx)
    if rid in seen_ids:
        raise ValueError(
            f"{filename} ({pos_ctx}): duplicate record id '{rid}' (first seen at position {seen_ids[rid]})."
        )
    seen_ids[rid] = idx
    ctx = f"id '{rid}' at position {idx}"

    page = _validate_page_int(rec.get("page"), "page", filename, ctx)
    if valid_pages is not None and page not in valid_pages:
        raise ValueError(f"{filename} ({ctx}): page {page} missing from pages.json.")

    rtype = _validate_str(rec.get("type"), "type", filename, ctx)
    if rtype not in EXTERNAL_TYPES:
        raise ValueError(f"{filename} ({ctx}): invalid type '{rtype}'; expected one of {EXTERNAL_TYPES}.")

    _validate_str(rec.get("section"), "section", filename, ctx)
    _validate_str(rec.get("text"), "text", filename, ctx)

    if "label" not in rec:
        raise ValueError(f"{filename} ({ctx}): missing required field 'label'.")
    label = _validate_str(rec.get("label"), "label", filename, ctx, allow_empty=True)
    if rtype in ("table", "figure") and not label.strip():
        raise ValueError(f"{filename} ({ctx}): {rtype} record must have a non-empty 'label'.")
    if rtype in ("text", "formula") and label.strip():
        raise ValueError(f"{filename} ({ctx}): {rtype} record must have an empty 'label', got '{label}'.")

    if rtype == "table":
        cols = rec.get("columns")
        rows = rec.get("rows")
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) and c.strip() for c in cols):
            raise ValueError(f"{filename} ({ctx}): table 'columns' must be a non-empty list of strings.")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{filename} ({ctx}): table 'rows' must be a non-empty list.")
        for r_i, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != len(cols) or not all(isinstance(v, str) and v.strip() for v in row):
                raise ValueError(f"{filename} ({ctx}): invalid table row {r_i}; expected {len(cols)} non-empty strings.")
        _validate_str(rec.get("caption"), "caption", filename, ctx)
        _validate_str(rec.get("asset"), "asset", filename, ctx)

    if rtype == "figure":
        _validate_str(rec.get("caption"), "caption", filename, ctx)
        _validate_str(rec.get("asset"), "asset", filename, ctx)
        if "paths" in rec:
            paths = rec["paths"]
            if not isinstance(paths, list) or not paths:
                raise ValueError(f"{filename} ({ctx}): figure 'paths' must be a non-empty list.")
            for p_i, path_obj in enumerate(paths):
                if not isinstance(path_obj, dict) or not isinstance(path_obj.get("steps"), list) or not path_obj.get("outcome"):
                    raise ValueError(f"{filename} ({ctx}): invalid decision path at index {p_i}.")

    if rtype == "formula":
        if "equation" in rec:
            _validate_str(rec.get("equation"), "equation", filename, ctx)
        if "model" in rec:
            model = rec["model"]
            if not isinstance(model, dict) or not model:
                raise ValueError(f"{filename} ({ctx}): formula 'model' must be a non-empty object.")
            for k, v in model.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"{filename} ({ctx}): model coefficient '{k}' must be numeric.")
            _validate_str(rec.get("unit"), "unit", filename, ctx)

    if "kind" in rec:
        _validate_str(rec.get("kind"), "kind", filename, ctx)
    if "bbox" in rec:
        bbox = rec["bbox"]
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bbox)
        ):
            raise ValueError(f"{filename} ({ctx}): 'bbox' must be a 4-element numeric list.")
    if "reading_order" in rec:
        ro = rec["reading_order"]
        if isinstance(ro, bool) or not isinstance(ro, int) or ro < 1:
            raise ValueError(f"{filename} ({ctx}): 'reading_order' must be a positive integer.")


def load_and_validate_records(
    records_path: Path,
    pages_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load and strictly validate source records (and pages.json if provided)."""
    valid_pages = _validate_pages_file(pages_path) if pages_path is not None else None
    raw_records = _load_json_list(records_path, "records")
    seen_ids: dict[str, int] = {}
    for idx, rec in enumerate(raw_records, 1):
        _validate_record(rec, idx, records_path.name, seen_ids, valid_pages)
    return raw_records


def sort_visual_reading_order(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order records by visual page layout rather than trusting raw JSON array order."""
    def sort_key(item: tuple[int, dict[str, Any]]) -> tuple[int, int, float, float, int]:
        orig_idx, rec = item
        page = rec["page"]
        has_ro = 0 if "reading_order" in rec else 1
        ro = rec.get("reading_order", 0)
        bbox = rec.get("bbox")
        y0 = float(bbox[1]) if bbox else float(orig_idx)
        x0 = float(bbox[0]) if bbox else 0.0
        return (page, has_ro, ro, y0, x0, orig_idx)

    return [rec for _, rec in sorted(enumerate(records), key=sort_key)]


def classify_subtype(rec: dict[str, Any]) -> str:
    """Assign a single fine-grained subtype without duplicating dual-classified items."""
    if rec.get("kind") == "worked_example":
        return "worked_example"
    if rec["type"] == "table":
        return "table"
    if rec["type"] == "figure":
        return "figure"
    if rec["type"] == "formula":
        return "numbered_equation" if "equation" in rec else "formula"
    section = rec["section"]
    if section.startswith("Chapter Summary"):
        return "chapter_summary"
    if section.startswith("Exercises"):
        return "exercise"
    return "prose"


_MULTI_DOT_ABBR_RE = re.compile(r'^(?:[A-Za-z]{1,4}\.){2,}$')


def _is_protected_split_period(text: str, dot_pos: int) -> bool:
    """Return True when a period at dot_pos is not a true sentence terminator."""
    # Decimal or version/section number: digit before and digit after (e.g. 0.45, 7.1.1).
    if dot_pos > 0 and dot_pos + 1 < len(text) and text[dot_pos - 1].isdigit() and text[dot_pos + 1].isdigit():
        return True
    # Dotted initials/abbreviations such as 'G.' in 'G. James' or 'e.g.' or 'Fig.'.
    token_start = dot_pos
    while token_start > 0 and not text[token_start - 1].isspace() and text[token_start - 1] not in "([\"“‘":
        token_start -= 1
    token = text[token_start : dot_pos + 1]
    lower = token.lower()
    if lower in ABBREVIATIONS:
        return True
    # Multi-dot alphabetic abbreviation such as U.S., Ph.D., a.m. (never numbers like 0.45.).
    if _MULTI_DOT_ABBR_RE.fullmatch(token):
        return True
    # Single-letter initial like 'G.' or 'M.' followed by whitespace + capitalized word.
    if len(token) == 2 and token[0].isupper() and token[1] == ".":
        rest = text[dot_pos + 1 :].lstrip()
        if rest and rest[0].isupper():
            return True
    return False


def split_sentences_with_offsets(text: str) -> list[tuple[int, int]]:
    """Split text into paragraph/sentence (start, end) character spans."""
    spans: list[tuple[int, int]] = []
    # Respect explicit paragraph breaks first.
    para_start = 0
    for para_match in re.finditer(r"\n+", text):
        spans.extend(_split_single_paragraph(text, para_start, para_match.start()))
        para_start = para_match.end()
    spans.extend(_split_single_paragraph(text, para_start, len(text)))
    return [sp for sp in spans if sp[0] < sp[1] and text[sp[0] : sp[1]].strip()]


def _split_single_paragraph(text: str, seg_start: int, seg_end: int) -> list[tuple[int, int]]:
    while seg_start < seg_end and text[seg_start].isspace():
        seg_start += 1
    while seg_end > seg_start and text[seg_end - 1].isspace():
        seg_end -= 1
    if seg_start >= seg_end:
        return []

    sub = text[seg_start:seg_end]
    result: list[tuple[int, int]] = []
    cur = 0
    pos = 0
    while pos < len(sub):
        match = _SENTENCE_END_RE.search(sub, pos)
        if not match:
            break
        end_pos = match.end(1)
        punct_start = match.start(1)
        if sub[punct_start] == "." and _is_protected_split_period(sub, punct_start):
            pos = end_pos
            continue
        # Keep trailing equation identifiers like '(3.1.1)' attached to the sentence.
        eq_match = _TRAILING_EQ_ID_RE.match(sub[end_pos:])
        if eq_match:
            end_pos += eq_match.end()
        after = sub[end_pos:]
        # Only split when whitespace follows (or end of paragraph) and next non-space looks like a new sentence.
        stripped_after = after.lstrip()
        if not stripped_after:
            break
        next_ws_len = len(after) - len(stripped_after)
        if next_ws_len == 0:
            pos = end_pos
            continue
        piece = sub[cur:end_pos].strip()
        if piece:
            ltrim = len(sub[cur:end_pos]) - len(sub[cur:end_pos].lstrip())
            rtrim = len(sub[cur:end_pos]) - len(sub[cur:end_pos].rstrip())
            result.append((seg_start + cur + ltrim, seg_start + end_pos - rtrim))
        cur = end_pos + next_ws_len
        pos = cur

    if cur < len(sub):
        tail = sub[cur:].strip()
        if tail:
            ltrim = len(sub[cur:]) - len(sub[cur:].lstrip())
            rtrim = len(sub[cur:]) - len(sub[cur:].rstrip())
            result.append((seg_start + cur + ltrim, seg_end - rtrim))
    return result


def compute_chunk_id(
    page: int,
    section: str,
    chunk_type: str,
    label: str,
    subtype: str,
    source_record_ids: list[str],
    spans: list[dict[str, Any]],
    text: str,
) -> str:
    """Compute a deterministic SHA-256 identifier independent of timestamps or runtime state."""
    canonical_payload = {
        "page": page,
        "section": section,
        "type": chunk_type,
        "label": label,
        "subtype": subtype,
        "source_record_ids": source_record_ids,
        "spans": [[s["record_id"], s["source_start"], s["source_end"]] for s in spans],
        "text": text,
    }
    encoded = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:16]
    return f"chk-p{page:02d}-{digest}"


def _merge_bbox(records: list[dict[str, Any]]) -> list[float] | None:
    boxes = [r["bbox"] for r in records if "bbox" in r]
    if not boxes:
        return None
    return [
        round(min(b[0] for b in boxes), 2),
        round(min(b[1] for b in boxes), 2),
        round(max(b[2] for b in boxes), 2),
        round(max(b[3] for b in boxes), 2),
    ]


def _make_protected_chunk(rec: dict[str, Any], target_words: int, source_document: str) -> dict[str, Any]:
    subtype = classify_subtype(rec)
    header_parts = [rec["section"]]
    if rec["label"]:
        header_parts.append(rec["label"])
    elif "equation" in rec:
        header_parts.append(f"Equation {rec['equation']}")
    prefix = " | ".join(header_parts) + "\n"
    body = rec["text"]
    text = prefix + body
    spans = [
        {
            "record_id": rec["id"],
            "source_start": 0,
            "source_end": len(body),
            "chunk_start": len(prefix),
            "chunk_end": len(text),
        }
    ]
    word_count = _count_words(text)
    oversized = word_count > target_words
    oversized_reason = f"protected_{subtype}_indivisible" if oversized else None

    metadata: dict[str, Any] = {
        "source_document": source_document,
        "source_page": rec["page"],
        "source_pages": [rec["page"]],
        "subtype": subtype,
        "word_count": word_count,
        "body_word_count": _count_words(body),
        "char_count": len(text),
        "oversized": oversized,
        "oversized_reason": oversized_reason,
        "spans": spans,
    }
    for key in ("kind", "caption", "asset", "columns", "rows", "paths", "equation", "model", "unit"):
        if key in rec:
            metadata[key] = rec[key]
    if "bbox" in rec:
        metadata["bbox"] = rec["bbox"]
    if "reading_order" in rec:
        metadata["reading_order_range"] = [rec["reading_order"], rec["reading_order"]]

    chunk_id = compute_chunk_id(
        page=rec["page"],
        section=rec["section"],
        chunk_type=rec["type"],
        label=rec["label"],
        subtype=subtype,
        source_record_ids=[rec["id"]],
        spans=spans,
        text=text,
    )
    return {
        "chunk_id": chunk_id,
        "source_record_ids": [rec["id"]],
        "text": text,
        "section": rec["section"],
        "page": rec["page"],
        "type": rec["type"],
        "label": rec["label"],
        "metadata": metadata,
    }


def _emit_prose_chunk(
    pieces: list[tuple[dict[str, Any], int, int]],
    target_words: int,
    source_document: str,
    oversized_reason: str | None = None,
) -> dict[str, Any]:
    """Assemble one prose/summary/exercise chunk from contiguous (record, start, end) pieces."""
    # Merge adjacent slices that belong to the same source record.
    merged: list[tuple[dict[str, Any], int, int]] = []
    for rec, s_start, s_end in pieces:
        if merged and merged[-1][0]["id"] == rec["id"]:
            prev_rec, prev_start, _ = merged[-1]
            merged[-1] = (prev_rec, prev_start, s_end)
        else:
            merged.append((rec, s_start, s_end))

    first_rec = merged[0][0]
    page = first_rec["page"]
    section = first_rec["section"]
    subtype = classify_subtype(first_rec)
    prefix = f"{section}\n"

    body_parts: list[str] = []
    spans: list[dict[str, Any]] = []
    cursor = len(prefix)
    for idx, (rec, s_start, s_end) in enumerate(merged):
        if idx > 0:
            body_parts.append("\n\n")
            cursor += 2
        segment = rec["text"][s_start:s_end]
        body_parts.append(segment)
        spans.append(
            {
                "record_id": rec["id"],
                "source_start": s_start,
                "source_end": s_end,
                "chunk_start": cursor,
                "chunk_end": cursor + len(segment),
            }
        )
        cursor += len(segment)

    body = "".join(body_parts)
    text = prefix + body
    source_ids = [rec["id"] for rec, _, _ in merged]
    recs_used = [rec for rec, _, _ in merged]
    word_count = _count_words(text)
    oversized = word_count > target_words
    reason = oversized_reason if oversized else None
    if oversized and reason is None:
        reason = "single_unit_exceeds_target_words"

    metadata: dict[str, Any] = {
        "source_document": source_document,
        "source_page": page,
        "source_pages": [page],
        "subtype": subtype,
        "word_count": word_count,
        "body_word_count": _count_words(body),
        "char_count": len(text),
        "oversized": oversized,
        "oversized_reason": reason,
        "spans": spans,
    }
    bbox = _merge_bbox(recs_used)
    if bbox is not None:
        metadata["bbox"] = bbox
    orders = [r["reading_order"] for r in recs_used if "reading_order" in r]
    if orders:
        metadata["reading_order_range"] = [min(orders), max(orders)]

    chunk_id = compute_chunk_id(
        page=page,
        section=section,
        chunk_type="text",
        label="",
        subtype=subtype,
        source_record_ids=source_ids,
        spans=spans,
        text=text,
    )
    return {
        "chunk_id": chunk_id,
        "source_record_ids": source_ids,
        "text": text,
        "section": section,
        "page": page,
        "type": "text",
        "label": "",
        "metadata": metadata,
    }


def _pack_prose_group(group: list[dict[str, Any]], target_words: int, source_document: str) -> list[dict[str, Any]]:
    """Pack consecutive same-page, same-section, same-subtype prose records up to target_words."""
    section_prefix_words = _count_words(group[0]["section"])
    effective_target = max(1, target_words - section_prefix_words)

    units: list[tuple[dict[str, Any], int, int, int, bool]] = []
    for rec in group:
        raw_text = rec["text"]
        para_words = _count_words(raw_text)
        if para_words <= effective_target:
            units.append((rec, 0, len(raw_text), para_words, False))
            continue
        sent_spans = split_sentences_with_offsets(raw_text)
        if not sent_spans:
            units.append((rec, 0, len(raw_text), para_words, True))
            continue
        for s_start, s_end in sent_spans:
            seg = raw_text[s_start:s_end]
            sw = _count_words(seg)
            units.append((rec, s_start, s_end, sw, sw > effective_target))

    chunks: list[dict[str, Any]] = []
    buf: list[tuple[dict[str, Any], int, int]] = []
    buf_words = 0

    for rec, s_start, s_end, u_words, is_single_oversized in units:
        if is_single_oversized:
            if buf:
                chunks.append(_emit_prose_chunk(buf, target_words, source_document))
                buf = []
                buf_words = 0
            chunks.append(
                _emit_prose_chunk(
                    [(rec, s_start, s_end)],
                    target_words,
                    source_document,
                    oversized_reason="single_sentence_exceeds_target_words",
                )
            )
            continue

        if buf and buf_words + u_words > effective_target:
            chunks.append(_emit_prose_chunk(buf, target_words, source_document))
            buf = []
            buf_words = 0

        buf.append((rec, s_start, s_end))
        buf_words += u_words

    if buf:
        chunks.append(_emit_prose_chunk(buf, target_words, source_document))
    return chunks


def _is_mid_sentence_continuation(prev_chunk: dict[str, Any], next_chunk: dict[str, Any]) -> bool:
    """Detect whether next_chunk continues an incomplete sentence/thought from prev_chunk."""
    if prev_chunk["section"] != next_chunk["section"]:
        return False
    if prev_chunk["metadata"]["subtype"] != next_chunk["metadata"]["subtype"]:
        return False
    prev_spans = prev_chunk["metadata"]["spans"]
    next_spans = next_chunk["metadata"]["spans"]
    prev_body = prev_chunk["text"][prev_spans[-1]["chunk_start"] : prev_spans[-1]["chunk_end"]].rstrip()
    next_body = next_chunk["text"][next_spans[0]["chunk_start"] : next_spans[0]["chunk_end"]].lstrip()
    if not prev_body or not next_body:
        return False
    if prev_chunk["page"] == next_chunk["page"]:
        # Same-page split of a single long record.
        return prev_spans[-1]["record_id"] == next_spans[0]["record_id"]
    if next_chunk["page"] != prev_chunk["page"] + 1:
        return False
    return (not prev_body.endswith((".", "?", "!", ":", ")"))) or next_body[0].islower()


def _link_chunks(chunks: list[dict[str, Any]]) -> None:
    """Attach verifiable neighbor, in-section, and cross-page continuation links."""
    for idx, chk in enumerate(chunks):
        meta = chk["metadata"]
        meta["prev_chunk_id"] = chunks[idx - 1]["chunk_id"] if idx > 0 else None
        meta["next_chunk_id"] = chunks[idx + 1]["chunk_id"] if idx + 1 < len(chunks) else None
        meta["prev_in_section_chunk_id"] = None
        meta["next_in_section_chunk_id"] = None
        meta["continues_from_chunk_id"] = None
        meta["continues_to_chunk_id"] = None
        meta["continues_from_record_id"] = None
        meta["continues_to_record_id"] = None

    # Link chunks sharing the same section across reading order.
    by_sec: dict[str, list[dict[str, Any]]] = {}
    for chk in chunks:
        by_sec.setdefault(chk["section"], []).append(chk)

    for sec_chunks in by_sec.values():
        for i, chk in enumerate(sec_chunks):
            meta = chk["metadata"]
            if i > 0:
                meta["prev_in_section_chunk_id"] = sec_chunks[i - 1]["chunk_id"]
            if i + 1 < len(sec_chunks):
                meta["next_in_section_chunk_id"] = sec_chunks[i + 1]["chunk_id"]

    # Detect cross-page continuations and split-paragraph continuations within prose-like chunks.
    prose_subtypes = ("prose", "chapter_summary", "exercise")
    prose_chunks = [c for c in chunks if c["type"] == "text" and c["metadata"]["subtype"] in prose_subtypes]
    for i in range(len(prose_chunks) - 1):
        left = prose_chunks[i]
        right = prose_chunks[i + 1]
        if _is_mid_sentence_continuation(left, right):
            left["metadata"]["continues_to_chunk_id"] = right["chunk_id"]
            left["metadata"]["continues_to_record_id"] = right["source_record_ids"][0]
            right["metadata"]["continues_from_chunk_id"] = left["chunk_id"]
            right["metadata"]["continues_from_record_id"] = left["source_record_ids"][-1]


def build_chunks(
    records: list[dict[str, Any]],
    target_words: int = DEFAULT_TARGET_WORDS,
    source_document: str = SOURCE_DOCUMENT,
) -> list[dict[str, Any]]:
    """Transform validated source records into deterministic, linked chunks."""
    if target_words < 10:
        raise ValueError(f"target_words must be at least 10, got {target_words}.")

    ordered = sort_visual_reading_order(records)
    chunks: list[dict[str, Any]] = []
    prose_buf: list[dict[str, Any]] = []

    def flush_prose() -> None:
        nonlocal prose_buf
        if prose_buf:
            chunks.extend(_pack_prose_group(prose_buf, target_words, source_document))
            prose_buf = []

    for rec in ordered:
        subtype = classify_subtype(rec)
        if subtype in ("table", "figure", "numbered_equation", "formula", "worked_example"):
            flush_prose()
            chunks.append(_make_protected_chunk(rec, target_words, source_document))
            continue

        if prose_buf:
            prev = prose_buf[-1]
            if (
                prev["page"] != rec["page"]
                or prev["section"] != rec["section"]
                or classify_subtype(prev) != subtype
            ):
                flush_prose()
        prose_buf.append(rec)

    flush_prose()
    _link_chunks(chunks)
    return chunks


def _validate_and_analyze_chunks(
    chunks: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify full schema, provenance, link integrity, coverage, and duplicates."""
    required_top = {"chunk_id", "source_record_ids", "text", "section", "page", "type", "label", "metadata"}
    record_by_id = {r["id"]: r for r in records}
    chunk_by_id: dict[str, dict[str, Any]] = {}

    invalid_errors: list[str] = []
    represented_ids: set[str] = set()
    unknown_ids: set[str] = set()
    spans_by_record: dict[str, list[tuple[int, int, str]]] = {rid: [] for rid in record_by_id}
    norm_body_groups: dict[str, list[dict[str, Any]]] = {}

    for idx, chk in enumerate(chunks):
        keys = set(chk.keys())
        if keys != required_top:
            invalid_errors.append(f"chunk[{idx}]: unexpected keys {sorted(keys ^ required_top)}")
            continue
        cid = chk["chunk_id"]
        if not isinstance(cid, str) or not cid:
            invalid_errors.append(f"chunk[{idx}]: invalid chunk_id")
            continue
        if cid in chunk_by_id:
            invalid_errors.append(f"chunk[{idx}]: duplicate chunk_id {cid}")
            continue
        chunk_by_id[cid] = chk

        if chk["type"] not in EXTERNAL_TYPES:
            invalid_errors.append(f"{cid}: invalid type {chk['type']!r}")
        if not isinstance(chk["section"], str) or not chk["section"].strip():
            invalid_errors.append(f"{cid}: empty section")
        if not isinstance(chk["text"], str) or not chk["text"].strip():
            invalid_errors.append(f"{cid}: empty text")
        if isinstance(chk["page"], bool) or not isinstance(chk["page"], int) or not (MIN_PAGE <= chk["page"] <= MAX_PAGE):
            invalid_errors.append(f"{cid}: invalid page {chk['page']!r}")
        if not isinstance(chk["label"], str):
            invalid_errors.append(f"{cid}: label must be string")
        elif chk["type"] in ("table", "figure") and not chk["label"].strip():
            invalid_errors.append(f"{cid}: missing label on {chk['type']}")
        elif chk["type"] in ("text", "formula") and chk["label"].strip():
            invalid_errors.append(f"{cid}: non-empty label on {chk['type']}")

        src_ids = chk["source_record_ids"]
        if not isinstance(src_ids, list) or not src_ids:
            invalid_errors.append(f"{cid}: empty source_record_ids")
            continue
        for rid in src_ids:
            if rid not in record_by_id:
                unknown_ids.add(rid)
            else:
                represented_ids.add(rid)
                if record_by_id[rid]["page"] != chk["page"]:
                    invalid_errors.append(f"{cid}: page {chk['page']} != source {rid} page {record_by_id[rid]['page']}")

        meta = chk["metadata"]
        if not isinstance(meta, dict):
            invalid_errors.append(f"{cid}: metadata must be dict")
            continue
        if meta.get("oversized") and not meta.get("oversized_reason"):
            invalid_errors.append(f"{cid}: oversized chunk missing oversized_reason")
        if not meta.get("oversized") and meta.get("oversized_reason") is not None:
            invalid_errors.append(f"{cid}: non-oversized chunk has oversized_reason")

        spans = meta.get("spans")
        if not isinstance(spans, list) or not spans:
            invalid_errors.append(f"{cid}: missing spans")
            continue

        body_pieces: list[str] = []
        for sp in spans:
            rid = sp["record_id"]
            if rid not in record_by_id:
                unknown_ids.add(rid)
                continue
            src_slice = record_by_id[rid]["text"][sp["source_start"] : sp["source_end"]]
            chk_slice = chk["text"][sp["chunk_start"] : sp["chunk_end"]]
            if src_slice != chk_slice:
                invalid_errors.append(f"{cid}: span mismatch for {rid}")
            spans_by_record[rid].append((sp["source_start"], sp["source_end"], cid))
            body_pieces.append(src_slice)

        norm_body = _normalize_whitespace(" ".join(body_pieces))
        norm_body_groups.setdefault(norm_body, []).append(chk)

    # Validate bidirectional and existence invariants on all links.
    broken_links = 0
    for idx, chk in enumerate(chunks):
        meta = chk["metadata"]
        cid = chk["chunk_id"]
        for link_field in (
            "prev_chunk_id",
            "next_chunk_id",
            "prev_in_section_chunk_id",
            "next_in_section_chunk_id",
            "continues_from_chunk_id",
            "continues_to_chunk_id",
        ):
            target = meta.get(link_field)
            if target is not None and target not in chunk_by_id:
                broken_links += 1
                invalid_errors.append(f"{cid}: broken {link_field} -> {target}")

        if meta.get("next_chunk_id") is not None:
            nxt = chunk_by_id.get(meta["next_chunk_id"])
            if not nxt or nxt["metadata"].get("prev_chunk_id") != cid:
                broken_links += 1
                invalid_errors.append(f"{cid}: asymmetric next_chunk_id link")
        if meta.get("next_in_section_chunk_id") is not None:
            nxt = chunk_by_id.get(meta["next_in_section_chunk_id"])
            if not nxt or nxt["metadata"].get("prev_in_section_chunk_id") != cid:
                broken_links += 1
                invalid_errors.append(f"{cid}: asymmetric next_in_section_chunk_id link")
        if meta.get("continues_to_chunk_id") is not None:
            nxt = chunk_by_id.get(meta["continues_to_chunk_id"])
            if not nxt or nxt["metadata"].get("continues_from_chunk_id") != cid:
                broken_links += 1
                invalid_errors.append(f"{cid}: asymmetric continues_to_chunk_id link")

    # Verify character coverage and detect overlapping/duplicate source spans.
    accidental_duplicate_spans = 0
    covered_source_chars = 0
    total_source_chars = 0
    reconstructed_exact = 0

    for rid, rec in record_by_id.items():
        raw = rec["text"]
        total_source_chars += len(raw)
        intervals = sorted(spans_by_record[rid], key=lambda item: (item[0], item[1]))
        prev_end = 0
        rebuilt_parts: list[str] = []
        for s_start, s_end, _ in intervals:
            if s_start < prev_end:
                accidental_duplicate_spans += 1
                invalid_errors.append(f"Overlapping/duplicate span on {rid}: [{s_start}:{s_end}] after {prev_end}")
            else:
                covered_source_chars += s_end - s_start
                if prev_end > 0 and s_start > prev_end:
                    # Whitespace between split sentences is preserved in source text.
                    gap = raw[prev_end:s_start]
                    if not gap.strip():
                        covered_source_chars += len(gap)
                        rebuilt_parts.append(gap)
            rebuilt_parts.append(raw[s_start:s_end])
            prev_end = max(prev_end, s_end)
        if "".join(rebuilt_parts) == raw:
            reconstructed_exact += 1
        else:
            invalid_errors.append(f"Incomplete or corrupted text reconstruction for {rid}")

    # Distinguish intentional repeated text from distinct sources vs accidental duplicates.
    intentional_groups: list[dict[str, Any]] = []
    for norm_text, group_chunks in norm_body_groups.items():
        if len(group_chunks) > 1:
            intentional_groups.append(
                {
                    "normalized_text_preview": norm_text[:120],
                    "chunk_ids": [c["chunk_id"] for c in group_chunks],
                    "source_record_ids": [rid for c in group_chunks for rid in c["source_record_ids"]],
                    "pages": [c["page"] for c in group_chunks],
                }
            )

    missing_ids = sorted(set(record_by_id.keys()) - represented_ids)
    if invalid_errors or missing_ids or unknown_ids or accidental_duplicate_spans:
        summary = "; ".join(invalid_errors[:5])
        raise ValueError(
            f"Chunk validation failed (errors={len(invalid_errors)}, missing_ids={missing_ids}, "
            f"unknown_ids={sorted(unknown_ids)}, dup_spans={accidental_duplicate_spans}): {summary}"
        )

    return {
        "missing_source_ids": missing_ids,
        "unknown_source_ids": sorted(unknown_ids),
        "invalid_metadata_count": len(invalid_errors),
        "invalid_metadata_errors": invalid_errors,
        "broken_links_count": broken_links,
        "accidental_duplicate_spans": accidental_duplicate_spans,
        "intentional_groups": intentional_groups,
        "represented_ids_count": len(represented_ids),
        "total_unique_input_ids": len(record_by_id),
        "covered_source_chars": covered_source_chars,
        "total_source_chars": total_source_chars,
        "reconstructed_exact_records": reconstructed_exact,
    }


def _word_distribution(counts: list[int]) -> dict[str, int]:
    buckets = {"1-50": 0, "51-100": 0, "101-150": 0, "151-200": 0, "201+": 0}
    for c in counts:
        if c <= 50:
            buckets["1-50"] += 1
        elif c <= 100:
            buckets["51-100"] += 1
        elif c <= 150:
            buckets["101-150"] += 1
        elif c <= 200:
            buckets["151-200"] += 1
        else:
            buckets["201+"] += 1
    return buckets


def _serialize_jsonl(chunks: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)


def _sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _build_report(
    records: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    validation_summary: dict[str, Any],
    records_file: str,
    pages_file: str | None,
    target_words: int,
    source_document: str,
    pass1_seconds: float,
    repro_info: dict[str, Any],
) -> dict[str, Any]:
    word_counts = [c["metadata"]["word_count"] for c in chunks]
    body_word_counts = [c["metadata"]["body_word_count"] for c in chunks]
    ext_counts = Counter(c["type"] for c in chunks)
    sub_counts = Counter(c["metadata"]["subtype"] for c in chunks)
    src_counts = Counter(r["type"] for r in records)
    oversized = [
        {
            "chunk_id": c["chunk_id"],
            "page": c["page"],
            "type": c["type"],
            "subtype": c["metadata"]["subtype"],
            "label": c["label"],
            "word_count": c["metadata"]["word_count"],
            "reason": c["metadata"]["oversized_reason"],
        }
        for c in chunks
        if c["metadata"]["oversized"]
    ]
    oversized_reasons = dict(Counter(o["reason"] for o in oversized))

    total_ids = validation_summary["total_unique_input_ids"]
    rep_ids = validation_summary["represented_ids_count"]
    total_chars = validation_summary["total_source_chars"]
    cov_chars = validation_summary["covered_source_chars"]

    return {
        "input": {
            "records_file": records_file,
            "pages_validation_file": pages_file,
            "source_document": source_document,
            "source_record_count": len(records),
            "unique_source_id_count": total_ids,
            "source_counts_by_type": {t: src_counts.get(t, 0) for t in EXTERNAL_TYPES},
            "source_worked_example_count": sum(1 for r in records if r.get("kind") == "worked_example"),
            "source_numbered_equation_count": sum(1 for r in records if "equation" in r),
            "source_table_rows_count": sum(len(r["rows"]) for r in records if r["type"] == "table"),
        },
        "config": {
            "target_words": target_words,
            "overlap_words": 0,
            "sentence_split_protected_patterns": ["decimals", "abbreviations", "equation_identifiers"],
        },
        "chunks": {
            "total_chunks": len(chunks),
            "counts_by_external_type": {t: ext_counts.get(t, 0) for t in EXTERNAL_TYPES},
            "counts_by_subtype": dict(sorted(sub_counts.items())),
            "worked_example_subtype_count": sub_counts.get("worked_example", 0),
        },
        "word_counts": {
            "min": min(word_counts),
            "max": max(word_counts),
            "mean": round(sum(word_counts) / len(word_counts), 2),
            "median": float(median(word_counts)),
            "distribution": _word_distribution(word_counts),
            "body_only_stats": {
                "min": min(body_word_counts),
                "max": max(body_word_counts),
                "mean": round(sum(body_word_counts) / len(body_word_counts), 2),
                "median": float(median(body_word_counts)),
            },
        },
        "token_counts": {
            "available": False,
            "tokenizer": None,
            "reason": "No external tokenizer is configured in Stage 2; standard-library word counts are reported.",
        },
        "oversized_chunks": {
            "count": len(oversized),
            "reasons": oversized_reasons,
            "chunks": oversized,
        },
        "duplicates": {
            "duplicate_chunk_ids": 0,
            "accidental_duplicate_spans": validation_summary["accidental_duplicate_spans"],
            "intentional_repeated_text_group_count": len(validation_summary["intentional_groups"]),
            "intentional_repeated_text_groups": validation_summary["intentional_groups"],
        },
        "validation": {
            "missing_source_ids": validation_summary["missing_source_ids"],
            "unknown_source_ids": validation_summary["unknown_source_ids"],
            "invalid_metadata_count": validation_summary["invalid_metadata_count"],
            "invalid_metadata_errors": validation_summary["invalid_metadata_errors"],
            "broken_links_count": validation_summary["broken_links_count"],
        },
        "coverage": {
            "unique_valid_input_ids": rep_ids,
            "total_unique_input_ids": total_ids,
            "id_coverage": round(rep_ids / total_ids, 6),
            "covered_source_chars": cov_chars,
            "total_source_chars": total_chars,
            "text_coverage": round(cov_chars / total_chars, 6) if total_chars else 0.0,
            "reconstructed_exact_records": validation_summary["reconstructed_exact_records"],
        },
        "performance": {
            "processing_time_seconds": round(pass1_seconds, 6),
            "processing_time_ms": round(pass1_seconds * 1000.0, 3),
        },
        "reproducibility": repro_info,
    }


def _write_atomic_outputs(out_dir: Path, jsonl_text: str, report_obj: dict[str, Any]) -> None:
    """Write outputs via staging temp files and replace targets only after validation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_text = json.dumps(report_obj, ensure_ascii=False, indent=2) + "\n"

    tmp_paths: list[Path] = []
    try:
        tmp_jsonl_fd, tmp_jsonl_name = tempfile.mkstemp(prefix=".chunks_", suffix=".tmp", dir=out_dir)
        os.close(tmp_jsonl_fd)
        tmp_jsonl = Path(tmp_jsonl_name)
        tmp_paths.append(tmp_jsonl)
        tmp_jsonl.write_text(jsonl_text, encoding="utf-8", newline="\n")

        # Parse every line of the staged JSONL to guarantee UTF-8 and valid JSONL before publishing.
        parsed_lines = [json.loads(line) for line in tmp_jsonl.read_text(encoding="utf-8").splitlines()]
        if not parsed_lines:
            raise ValueError("Staged chunks.jsonl is empty.")

        tmp_rep_fd, tmp_rep_name = tempfile.mkstemp(prefix=".report_", suffix=".tmp", dir=out_dir)
        os.close(tmp_rep_fd)
        tmp_rep = Path(tmp_rep_name)
        tmp_paths.append(tmp_rep)
        tmp_rep.write_text(report_text, encoding="utf-8", newline="\n")
        json.loads(tmp_rep.read_text(encoding="utf-8"))

        os.replace(tmp_jsonl, out_dir / "chunks.jsonl")
        tmp_paths.remove(tmp_jsonl)
        os.replace(tmp_rep, out_dir / "chunking_report.json")
        tmp_paths.remove(tmp_rep)
    finally:
        for leftover in tmp_paths:
            if leftover.exists():
                leftover.unlink(missing_ok=True)


def chunk_corpus(
    records_path: Path = DEFAULT_RECORDS,
    out_dir: Path = DEFAULT_OUT,
    pages_path: Path | None = DEFAULT_PAGES,
    target_words: int = DEFAULT_TARGET_WORDS,
    source_document: str = SOURCE_DOCUMENT,
    verify_reproducibility: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the full Stage 2 validation, chunking, verification, and atomic publishing pipeline."""
    records_path = Path(records_path)
    out_dir = Path(out_dir)
    pages_resolved = Path(pages_path) if pages_path is not None else None

    t0 = time.perf_counter()
    records = load_and_validate_records(records_path, pages_resolved)
    chunks = build_chunks(records, target_words=target_words, source_document=source_document)
    validation_summary = _validate_and_analyze_chunks(chunks, records)
    jsonl_text = _serialize_jsonl(chunks)
    pass1_seconds = time.perf_counter() - t0
    pass1_sha = _sha256_text(jsonl_text)

    if verify_reproducibility:
        t1 = time.perf_counter()
        chunks_2 = build_chunks(records, target_words=target_words, source_document=source_document)
        _validate_and_analyze_chunks(chunks_2, records)
        jsonl_2 = _serialize_jsonl(chunks_2)
        pass2_seconds = time.perf_counter() - t1
        pass2_sha = _sha256_text(jsonl_2)
        if jsonl_text != jsonl_2:
            raise ValueError("Non-deterministic chunk output detected between consecutive runs.")
        repro_info: dict[str, Any] = {
            "checked": True,
            "chunks_jsonl_sha256": pass1_sha,
            "second_run_sha256": pass2_sha,
            "bytes_identical": jsonl_text == jsonl_2,
            "ids_identical": [c["chunk_id"] for c in chunks] == [c["chunk_id"] for c in chunks_2],
            "order_identical": [c["source_record_ids"] for c in chunks] == [c["source_record_ids"] for c in chunks_2],
            "links_identical": (
                [(c["metadata"]["prev_chunk_id"], c["metadata"]["next_chunk_id"], c["metadata"]["continues_from_chunk_id"], c["metadata"]["continues_to_chunk_id"]) for c in chunks]
                == [(c["metadata"]["prev_chunk_id"], c["metadata"]["next_chunk_id"], c["metadata"]["continues_from_chunk_id"], c["metadata"]["continues_to_chunk_id"]) for c in chunks_2]
            ),
            "second_run_time_ms": round(pass2_seconds * 1000.0, 3),
        }
    else:
        repro_info = {
            "checked": False,
            "chunks_jsonl_sha256": pass1_sha,
        }

    records_label = records_path.name if records_path.parent == out_dir else f"output/{records_path.name}"
    pages_label = (pages_resolved.name if pages_resolved.parent == out_dir else f"output/{pages_resolved.name}") if pages_resolved else None

    report = _build_report(
        records=records,
        chunks=chunks,
        validation_summary=validation_summary,
        records_file=records_label,
        pages_file=pages_label,
        target_words=target_words,
        source_document=source_document,
        pass1_seconds=pass1_seconds,
        repro_info=repro_info,
    )
    _write_atomic_outputs(out_dir, jsonl_text, report)
    return chunks, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target-words", type=int, default=DEFAULT_TARGET_WORDS)
    args = parser.parse_args()
    try:
        chunks, report = chunk_corpus(
            records_path=args.records,
            out_dir=args.out,
            pages_path=args.pages,
            target_words=args.target_words,
        )
        print(
            f"Chunked {report['input']['source_record_count']} records into {len(chunks)} chunks "
            f"(coverage={report['coverage']['id_coverage']:.2%}, "
            f"sha256={report['reproducibility']['chunks_jsonl_sha256'][:12]}). "
            f"Wrote {args.out / 'chunks.jsonl'} and {args.out / 'chunking_report.json'}"
        )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Chunking failed: {exc}\n")


if __name__ == "__main__":
    main()
