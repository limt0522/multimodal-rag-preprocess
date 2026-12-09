# -*- coding: utf-8 -*-
"""Step 7: Clean and structure customer-service QA data for multimodal RAG preprocessing."""
from pathlib import Path
import csv, json, re, hashlib
import pandas as pd


# ---------- Project paths ----------
ROOT = Path(__file__).resolve().parent.parent
RAW_QA_DIR = ROOT / "data" / "raw" / "qa"
OUTPUT_DIR = ROOT / "processed" / "step7"
QUESTION_FILE = RAW_QA_DIR / "question_public.csv"
SUBMISSION_FILE = RAW_QA_DIR / "submission_example.csv"

# If your files are stored elsewhere, change the two paths above to their actual locations.


def read_csv_safely(path: Path) -> pd.DataFrame:
    """Try common encodings, preserving cells as strings."""
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Cannot read CSV: {path}\nLast error: {last_error}")



def normalize_text(text: str) -> str:
    """Conservative normalization: remove surrounding whitespace, normalize line breaks/spaces."""
    text = str(text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")  # non-breaking space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def split_subquestions(raw_question: str):
    """Extract quoted question fragments for this dataset's quoted, comma/newline format.
    If the value is not quoted-fragment format, retain it as one question.
    """
    normalized = normalize_text(raw_question)
    # The uploaded CSV stores fragments like: "question A",\n"question B"
    fragments = re.findall(r'"([^"\n]+)"', normalized)
    fragments = [normalize_text(x) for x in fragments if normalize_text(x)]
    if len(fragments) >= 2:
        return fragments, "quoted_fragments"
    # Remove a single pair of wrapping quotes if present, then preserve as one question.
    one = normalized
    if len(one) >= 2 and one.startswith('"') and one.endswith('"'):
        one = one[1:-1].strip()
    return ([one] if one else []), "single_question"


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not QUESTION_FILE.exists():
        raise FileNotFoundError(f"Question file not found: {QUESTION_FILE}\nPut question_public.csv in data/raw/qa/")
    if not SUBMISSION_FILE.exists():
        print(f"Notice: submission example not found: {SUBMISSION_FILE}; proceeding without ret templates.")

    questions_df = read_csv_safely(QUESTION_FILE)
    # Validate expected columns (case-insensitive)
    qcols = {c.lower().strip(): c for c in questions_df.columns}
    if "id" not in qcols or "question" not in qcols:
        raise ValueError(f"question_public.csv must contain id and question columns. Found: {list(questions_df.columns)}")
    questions_df = questions_df.rename(columns={qcols["id"]: "id", qcols["question"]: "question"})

    templates_by_id = {}
    template_count = 0
    if SUBMISSION_FILE.exists():
        submission_df = read_csv_safely(SUBMISSION_FILE)
        scols = {c.lower().strip(): c for c in submission_df.columns}
        if "id" in scols and "ret" in scols:
            submission_df = submission_df.rename(columns={scols["id"]: "id", scols["ret"]: "ret"})
            for _, row in submission_df.iterrows():
                templates_by_id[str(row["id"]).strip()] = normalize_text(row["ret"])
            template_count = len(templates_by_id)
        else:
            print(f"Notice: submission_example.csv columns not recognized: {list(submission_df.columns)}")

    records, expanded, duplicate_rows = [], [], []
    seen_question_hashes = {}
    empty_questions = 0
    multi_count = 0
    malformed_ids = 0
    for row_index, row in questions_df.iterrows():
        raw_id = str(row["id"]).strip()
        try:
            record_id = int(raw_id)
        except ValueError:
            record_id = raw_id
            malformed_ids += 1
        raw = str(row["question"])
        clean = normalize_text(raw)
        subquestions, split_method = split_subquestions(clean)
        if not clean or not subquestions:
            empty_questions += 1
        if len(subquestions) > 1:
            multi_count += 1
        # Use normalized full-question hash to detect exact duplicates
        digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if digest in seen_question_hashes:
            duplicate_rows.append({"id": record_id, "duplicate_of_id": seen_question_hashes[digest], "question": clean})
        else:
            seen_question_hashes[digest] = record_id

        template = templates_by_id.get(raw_id, "")
        record = {
            "qa_id": record_id,
            "source_file": QUESTION_FILE.name,
            "question_raw": raw,
            "question_clean": clean,
            "subquestions": subquestions,
            "subquestion_count": len(subquestions),
            "split_method": split_method,
            "is_compound": len(subquestions) > 1,
            "submission_template": template,
            "template_type": "generic_submission_placeholder" if template else None,
            "has_template_response": bool(template),
        }
        records.append(record)
        for sub_index, subquestion in enumerate(subquestions, start=1):
            expanded.append({
                "qa_id": record_id,
                "subquestion_id": f"{record_id}_{sub_index:02d}",
                "subquestion_index": sub_index,
                "question": subquestion,
                "original_question": clean,
                "split_method": split_method,
                "is_compound": len(subquestions) > 1,
            })

    # Submission template records are explicitly kept separate from knowledge-grounded answers.
    write_jsonl(OUTPUT_DIR / "qa_cleaned.jsonl", records)
    write_jsonl(OUTPUT_DIR / "qa_questions_expanded.jsonl", expanded)
    write_jsonl(OUTPUT_DIR / "duplicate_questions.jsonl", duplicate_rows)

    # Samples for quick manual review
    write_jsonl(OUTPUT_DIR / "qa_review_samples.jsonl", records[:20])
    report = {
        "step": "7_qa_cleaning",
        "input_question_file": str(QUESTION_FILE),
        "input_submission_file": str(SUBMISSION_FILE) if SUBMISSION_FILE.exists() else None,
        "input_records": len(questions_df),
        "cleaned_records": len(records),
        "expanded_subquestion_records": len(expanded),
        "compound_questions": multi_count,
        "empty_question_records": empty_questions,
        "duplicate_question_records_after_first_occurrence": len(duplicate_rows),
        "submission_template_records": template_count,
        "unique_submission_templates": len(set(templates_by_id.values())) if templates_by_id else 0,
        "malformed_ids": malformed_ids,
        "split_method_counts": {
            "quoted_fragments": sum(1 for r in records if r["split_method"] == "quoted_fragments"),
            "single_question": sum(1 for r in records if r["split_method"] == "single_question"),
        },
        "outputs": [
            "qa_cleaned.jsonl",
            "qa_questions_expanded.jsonl",
            "duplicate_questions.jsonl",
            "qa_review_samples.jsonl",
            "qa_cleaning_report.json",
        ],
        "note": "submission_example ret values are generic response templates; not treated as factual gold answers.",
    }
    with (OUTPUT_DIR / "qa_cleaning_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)



    print("=" * 72)
    print("Step 7: QA Cleaning Finished")
    print("=" * 72)
    print(f"Input QA records: {len(questions_df)}")
    print(f"Cleaned QA records: {len(records)}")
    print(f"Expanded subquestions: {len(expanded)}")
    print(f"Compound questions: {multi_count}")
    print(f"Empty questions: {empty_questions}")
    print(f"Duplicate question records: {len(duplicate_rows)}")
    print(f"Submission templates loaded: {template_count}")
    print(f"Output directory: {OUTPUT_DIR}")
    for filename in report["outputs"]:
        print(f" - {filename}")
    print("\nPlease inspect qa_review_samples.jsonl and qa_questions_expanded.jsonl manually.")


if __name__ == "__main__":
    main()
