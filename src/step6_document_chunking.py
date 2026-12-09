# -*- coding: utf-8 -*-
"""Step 6: Document chunking for multimodal RAG preprocessing.

Reads processed/step5b/integrated_dataset.jsonl and writes chunk records to
processed/step6/document_chunks.jsonl plus a chunking report.

Run from PyCharm. Adjust CHUNK_SIZE / CHUNK_OVERLAP if desired.
"""
from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Any, Dict, List



PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "processed" / "step5b" / "integrated_dataset.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "processed" / "step6"
CHUNK_SIZE = 800       # approximate character count per chunk; Chinese text is character-based
CHUNK_OVERLAP = 100    # repeated context between neighboring chunks


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL parsing error at line {line_no}: {e}")
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def get_text(record: Dict[str, Any]) -> str:
    # Accommodate common schema names from earlier preprocessing steps.
    for key in ("content", "text", "paragraph_text", "cleaned_text", "paragraph_content"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def split_text(text: str, size: int, overlap: int) -> List[str]:
    """Prefer paragraph/sentence boundaries; hard-split only oversized sections."""
    if len(text) <= size:
        return [text]
    # split on newlines and common Chinese/English sentence-ending punctuation,
    # keeping punctuation with its preceding sentence.
    pieces = re.split(r"(?<=[。！？!?；;])|\n+", text)
    pieces = [p.strip() for p in pieces if p and p.strip()]
    chunks: List[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > size:
            # Flush existing chunk, then split the long piece into bounded windows.
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(piece):
                end = min(start + size, len(piece))
                chunks.append(piece[start:end].strip())
                if end == len(piece):
                    break
                start = max(end - overlap, start + 1)
            continue
        candidate = piece if not current else current + piece
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Carry a small tail of context forward, then append next piece.
            tail = current[-overlap:] if overlap > 0 else ""
            current = (tail + piece).strip()
            if len(current) > size:
                current = current[-size:]
    if current:
        chunks.append(current)
    # remove accidental empty chunks
    return [c for c in chunks if c]


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}\n"
            "Please confirm Step 5B output path/name."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(INPUT_FILE)
    output_chunks: List[Dict[str, Any]] = []
    empty_text_records = 0

    for rec in records:
        text = get_text(rec)
        if not text:
            empty_text_records += 1
            continue
        pieces = split_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        images = rec.get("images", [])
        pic_ids = rec.get("pic_ids", [])
        if not isinstance(images, list):
            images = []
        if not isinstance(pic_ids, list):
            pic_ids = []

        pic_cursor = 0
        for idx, chunk_text in enumerate(pieces, 1):
            chunk_pic_count = chunk_text.count("<PIC>")
            # Assign image refs to chunks in marker order, rather than copying
            # every paragraph image onto every chunk.
            chunk_pic_ids = pic_ids[pic_cursor:pic_cursor + chunk_pic_count]
            chunk_images = images[pic_cursor:pic_cursor + chunk_pic_count]
            pic_cursor += chunk_pic_count
            chunk_id_base = rec.get("paragraph_id") or rec.get("record_id") or rec.get("id") or "record"
            chunk_record = {
                "chunk_id": f"{chunk_id_base}_c{idx:04d}",
                "manual_id": rec.get("manual_id"),
                "source_file": rec.get("source_file"),
                "paragraph_id": rec.get("paragraph_id", rec.get("record_id")),
                "paragraph_index": rec.get("paragraph_index"),
                "chunk_index": idx,
                "chunk_text": chunk_text,
                "char_count": len(chunk_text),
                "pic_marker_count": chunk_pic_count,
                "pic_ids": chunk_pic_ids,
                "images": chunk_images,
            }
            output_chunks.append(chunk_record)

    out_jsonl = OUTPUT_DIR / "document_chunks.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in output_chunks:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "step": "6_document_chunking",
        "input_file": str(INPUT_FILE),
        "input_records": len(records),
        "output_chunks": len(output_chunks),
        "empty_text_records_skipped": empty_text_records,
        "chunk_size_chars": CHUNK_SIZE,
        "chunk_overlap_chars": CHUNK_OVERLAP,
        "average_chunk_chars": round(sum(c["char_count"] for c in output_chunks) / len(output_chunks), 2) if output_chunks else 0,
        "chunks_over_size": sum(1 for c in output_chunks if c["char_count"] > CHUNK_SIZE),
        "output_file": str(out_jsonl),
    }
    report_file = OUTPUT_DIR / "chunking_report.json"
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print("Step 6: Document Chunking Finished")
    print("=" * 72)
    for k, v in report.items():
        print(f"{k}: {v}")
    print("\nPlease inspect several chunks, especially those containing <PIC> markers.")


if __name__ == "__main__":
    main()
