#!/usr/bin/env python3
"""Step 1: inventory raw files and scan text for image reference markers.
Runs with Python standard library only. Does not modify raw files.
"""
from pathlib import Path
import csv
import json
import re
from collections import Counter, defaultdict



ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

TEXT_EXTS = {".txt", ".md", ".csv", ".json", ".jsonl", ".xml", ".html", ".htm", ".log"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
# Handles patterns such as <PIC> PIC_000123, <PIC>PIC123, or <PIC>123.
PIC_PATTERN = re.compile(r"<\s*PIC\s*>\s*([A-Za-z0-9_.-]+)?", re.IGNORECASE)


def safe_read_text(path: Path):
    """Try common encodings. Returns (text, encoding) or (None, reason)."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16"):
        try:
            return path.read_text(encoding=encoding), encoding
        except (UnicodeDecodeError, UnicodeError):
            continue
        except OSError as exc:
            return None, f"read_error:{exc}"
    return None, "decode_failed"



def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_DIR.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)

    file_rows = []
    ext_counts = Counter()
    ext_bytes = Counter()
    pic_rows = []
    unreadable_text = []
    total_bytes = 0

    files = sorted(p for p in RAW_DIR.rglob("*") if p.is_file())
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        ext = path.suffix.lower() or "[no_extension]"
        size = path.stat().st_size
        total_bytes += size
        ext_counts[ext] += 1
        ext_bytes[ext] += size
        category = "image" if ext in IMAGE_EXTS else ("text_candidate" if ext in TEXT_EXTS else "other")
        file_rows.append({
            "relative_path": rel,
            "filename": path.name,
            "extension": ext,
            "category": category,
            "size_bytes": size,
        })

        if ext in TEXT_EXTS:
            text, encoding = safe_read_text(path)
            if text is None:
                unreadable_text.append({"path": rel, "reason": encoding})
                continue
            for match in PIC_PATTERN.finditer(text):
                raw_tag = match.group(0)
                pic_id = (match.group(1) or "").strip()
                # Store context snippet for later manual validation; avoid giant snippets.
                start = max(0, match.start() - 80)
                end = min(len(text), match.end() + 120)
                snippet = re.sub(r"\s+", " ", text[start:end]).strip()
                pic_rows.append({
                    "source_file": rel,
                    "encoding_detected": encoding,
                    "marker": raw_tag,
                    "image_id_candidate": pic_id,
                    "character_offset": match.start(),
                    "context_snippet": snippet,
                })

    # File inventory CSV
    write_csv(REPORT_DIR / "file_inventory.csv", file_rows,
              ["relative_path", "filename", "extension", "category", "size_bytes"])

    # Extension summary CSV
    summary_rows = [
        {"extension": ext, "file_count": ext_counts[ext], "total_size_bytes": ext_bytes[ext]}
        for ext in sorted(ext_counts)
    ]
    write_csv(REPORT_DIR / "file_type_summary.csv", summary_rows,
              ["extension", "file_count", "total_size_bytes"])

    write_csv(REPORT_DIR / "pic_reference_scan.csv", pic_rows,
              ["source_file", "encoding_detected", "marker", "image_id_candidate", "character_offset", "context_snippet"])

    image_files = [r for r in file_rows if r["category"] == "image"]
    text_candidates = [r for r in file_rows if r["category"] == "text_candidate"]
    summary = {
        "project_root": str(ROOT),
        "raw_data_root": str(RAW_DIR),
        "total_files": len(file_rows),
        "total_size_bytes": total_bytes,
        "text_candidate_files": len(text_candidates),
        "image_files": len(image_files),
        "other_files": len(file_rows) - len(text_candidates) - len(image_files),
        "pic_reference_count": len(pic_rows),
        "unreadable_text_files": unreadable_text,
        "file_type_counts": dict(sorted(ext_counts.items())),
        "next_step_note": "Inventory only; no raw data changed. Validate file paths and PIC IDs before proceeding.",
    }
    (REPORT_DIR / "inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Inventory finished.")
    print(f"Files scanned: {len(file_rows)} | Images: {len(image_files)} | Text candidates: {len(text_candidates)}")
    print(f"PIC markers found in scanned text: {len(pic_rows)}")
    print(f"Reports written to: {REPORT_DIR}")


def write_csv(path: Path, rows, headers):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
