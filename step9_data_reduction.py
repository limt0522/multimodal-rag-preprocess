# -*- coding: utf-8 -*-
"""
Step 9: Data Reduction
- Deduplicate multimodal text chunks (exact normalized-text hash)
- Flag low-quality chunks conservatively
- Preserve image references and summarize image-reference statistics
- Clean/deduplicate QA records while supporting the actual Step 7 schema

Project layout expected:
  processed/step8/multimodal_chunks.jsonl
  processed/step7/qa_cleaned.jsonl
Output:
  processed/step9/
"""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import re



ROOT = Path(__file__).resolve().parent.parent
STEP8_DIR = ROOT / "processed" / "step8"
STEP7_DIR = ROOT / "processed" / "step7"
OUT_DIR = ROOT / "processed" / "step9"

CHUNKS_INPUT = STEP8_DIR / "multimodal_chunks.jsonl"
QA_INPUT = STEP7_DIR / "qa_cleaned.jsonl"

MIN_TEXT_LENGTH = 15
KEEP_LOW_QUALITY = False



def read_jsonl(path: Path):
    records = []
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[Warning] Invalid JSON at {path.name}:{line_no}: {exc}")
    return records


def write_jsonl(path: Path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_chunk_text(record):
    """Try common chunk text field names from prior pipeline stages."""
    for key in ("text", "chunk_text", "content", "paragraph_text", "page_content"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    # Remove whitespace and punctuation for duplicate comparison only.
    return re.sub(r"[\s\W_]+", "", text, flags=re.UNICODE)


def text_hash(text):
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def collect_image_refs(record):
    """Read image references without modifying the original record."""
    refs = []
    for key in ("image_refs", "images", "image_ids", "image_id"):
        value = record.get(key)
        if isinstance(value, list):
            refs.extend(value)
        elif isinstance(value, str) and value.strip():
            refs.append(value)
    # Some Step 8 records use image_refs as objects; convert to stable IDs/paths.
    cleaned = []
    for ref in refs:
        if isinstance(ref, dict):
            ref = ref.get("image_id") or ref.get("image_path") or ref.get("path") or ref.get("image_file")
        if isinstance(ref, str) and ref.strip():
            cleaned.append(ref.strip())
    return cleaned


def chunk_quality_reason(text):
    if not text or not text.strip():
        return "empty_text"
    compact = normalize_text(text)
    if len(text.strip()) < MIN_TEXT_LENGTH:
        return "too_short"
    if not compact:
        return "symbol_only"
    # Reject content consisting mainly of repeated punctuation/symbols.
    meaningful = len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text))
    if meaningful < 3:
        return "symbol_only"
    return None


def reduce_chunks(records):
    retained, duplicates, low_quality = [], [], []
    seen_hashes = {}
    total_image_refs = 0
    unique_image_refs = set()
    quality_issues = {}

    for record in records:
        text = get_chunk_text(record)
        refs = collect_image_refs(record)
        total_image_refs += len(refs)
        unique_image_refs.update(refs)
        reason = chunk_quality_reason(text)
        if reason:
            quality_issues[reason] = quality_issues.get(reason, 0) + 1
            item = {"reason": reason, "original_record": record}
            low_quality.append(item)
            if KEEP_LOW_QUALITY:
                retained.append(record)
            continue

        digest = text_hash(text)
        if digest in seen_hashes:
            duplicates.append({
                "reason": "duplicate_normalized_text",
                "duplicate_of_index": seen_hashes[digest],
                "original_record": record,
            })
            continue
        seen_hashes[digest] = len(retained)
        retained.append(record)

    stats = {
        "input_chunks": len(records),
        "retained_chunks": len(retained),
        "duplicate_chunks": len(duplicates),
        "low_quality_chunks": len(low_quality),
        "total_image_refs": total_image_refs,
        "unique_image_refs": len(unique_image_refs),
        "quality_issues": quality_issues,
        "duplicate_types": {},
    }
    return retained, duplicates, low_quality, stats


def extract_qa_question(record):
    """Compatible with Step 7 QA schema: question_clean, subquestions, question_raw, etc."""
    # Preferred canonical field, followed by common alternate field names.
    candidates = [
        record.get("question_clean"),
        record.get("question"),
        record.get("query"),
        record.get("user_question"),
        record.get("text"),
        record.get("question_raw"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    # Actual Step 7 records may store compound prompts as a list of subquestions.
    subquestions = record.get("subquestions")
    if isinstance(subquestions, list):
        valid = [q.strip() for q in subquestions if isinstance(q, str) and q.strip()]
        if valid:
            return " ".join(valid)
    return ""


def normalize_qa_question(question):
    # Keep Chinese/English letters and numbers, discard whitespace and punctuation.
    return re.sub(r"[\s\W_]+", "", question.lower(), flags=re.UNICODE)


def qa_quality_reason(question):
    if not question or not question.strip():
        return "empty_question"
    if len(normalize_qa_question(question)) < MIN_TEXT_LENGTH:
        return "too_short_question"
    return None


def reduce_qa(records):
    retained, duplicates, low_quality = [], [], []
    seen_questions = {}
    for record in records:
        question = extract_qa_question(record)
        reason = qa_quality_reason(question)
        if reason:
            low_quality.append({
                "qa_id": record.get("qa_id"),
                "reason": reason,
                "original_record": record,
            })
            if KEEP_LOW_QUALITY:
                retained.append(record)
            continue

        normalized = normalize_qa_question(question)
        if normalized in seen_questions:
            duplicates.append({
                "qa_id": record.get("qa_id"),
                "reason": "duplicate_question",
                "duplicate_of_qa_id": seen_questions[normalized],
                "original_record": record,
            })
            continue

        seen_questions[normalized] = record.get("qa_id")
        # Keep source record schema intact; add a canonical question field for downstream use.
        output_record = dict(record)
        output_record["reduction_question"] = question
        retained.append(output_record)

    stats = {
        "input_qa_records": len(records),
        "retained_qa_records": len(retained),
        "duplicate_qa_records": len(duplicates),
        "low_quality_qa_records": len(low_quality),
    }
    return retained, duplicates, low_quality, stats


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("Step 9: Data Reduction")
    print("=" * 72)
    print(f"Project directory: {ROOT}")
    print(f"Output directory: {OUT_DIR}")

    print("\n[1/3] Processing multimodal text chunks...")
    chunk_records = read_jsonl(CHUNKS_INPUT)
    reduced_chunks, duplicate_chunks, low_quality_chunks, chunk_stats = reduce_chunks(chunk_records)
    write_jsonl(OUT_DIR / "reduced_chunks.jsonl", reduced_chunks)
    write_jsonl(OUT_DIR / "duplicate_chunks.jsonl", duplicate_chunks)
    write_jsonl(OUT_DIR / "low_quality_chunks.jsonl", low_quality_chunks)

    print("\n[2/3] Processing QA data...")
    qa_records = read_jsonl(QA_INPUT)
    reduced_qa, duplicate_qa, low_quality_qa, qa_stats = reduce_qa(qa_records)
    write_jsonl(OUT_DIR / "reduced_qa.jsonl", reduced_qa)
    write_jsonl(OUT_DIR / "duplicate_qa.jsonl", duplicate_qa)
    write_jsonl(OUT_DIR / "low_quality_qa.jsonl", low_quality_qa)

    print("\n[3/3] Generating report...")
    report = {
        "step": "step9_data_reduction",
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "strategy": "conservative_reduction",
        "settings": {
            "min_text_length": MIN_TEXT_LENGTH,
            "keep_low_quality": KEEP_LOW_QUALITY,
        },
        "chunk_reduction": chunk_stats,
        "qa_reduction": qa_stats,
        "outputs": [
            "reduced_chunks.jsonl",
            "duplicate_chunks.jsonl",
            "low_quality_chunks.jsonl",
            "reduced_qa.jsonl",
            "duplicate_qa.jsonl",
            "low_quality_qa.jsonl",
            "data_reduction_report.json",
        ],
    }
    write_json(OUT_DIR / "data_reduction_report.json", report)



    print("\n" + "=" * 72)
    print("Step 9: Data Reduction Finished")
    print("=" * 72)
    print("[Text chunk statistics]")
    print(f"Input chunks: {chunk_stats['input_chunks']}")
    print(f"Retained chunks: {chunk_stats['retained_chunks']}")
    print(f"Duplicate chunks: {chunk_stats['duplicate_chunks']}")
    print(f"Low-quality chunks: {chunk_stats['low_quality_chunks']}")
    print("\n[Image reference statistics]")
    print(f"Total image refs: {chunk_stats['total_image_refs']}")
    print(f"Unique image refs: {chunk_stats['unique_image_refs']}")
    print("\n[QA statistics]")
    print(f"QA input records: {qa_stats['input_qa_records']}")
    print(f"QA retained records: {qa_stats['retained_qa_records']}")
    print(f"Duplicate QA records: {qa_stats['duplicate_qa_records']}")
    print(f"Low-quality QA records: {qa_stats['low_quality_qa_records']}")
    print(f"\nOutput directory: {OUT_DIR}")
    print("\nPlease inspect reduced_chunks.jsonl and reduced_qa.jsonl samples.")
    print("Process finished with exit code 0")


if __name__ == "__main__":
    main()
