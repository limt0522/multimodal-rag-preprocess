# -*- coding: utf-8 -*-
"""Step 5B: Integrate cleaned manual paragraphs, image metadata, and image-text mappings.
Run from the project root or directly in PyCharm. Output is written to processed/step5b.
"""
from pathlib import Path
import json
import re
from collections import defaultdict, Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If this script is stored in project_root/src, parent is project_root.
STEP2_DIR = PROJECT_ROOT / "processed" / "step2"
STEP3_DIR = PROJECT_ROOT / "processed" / "step3"
STEP4_DIR = PROJECT_ROOT / "processed" / "step4"
OUT_DIR = PROJECT_ROOT / "processed" / "step5b"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEXT_FILE = STEP2_DIR / "cleaned_manual.jsonl"
IMAGE_FILE = STEP3_DIR / "image_metadata.jsonl"
MAPPING_FILE = STEP4_DIR / "image_text_mapping.jsonl"


def read_json_records(path: Path):
    """Read JSONL or a JSON array/object file; tolerate BOM and blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            # Some reports wrap the data array in a named property.
            for value in parsed.values():
                if isinstance(value, list) and all(isinstance(x, dict) for x in value):
                    return value
            return [parsed]
    except json.JSONDecodeError:
        pass
    records = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                records.append(item)
        except json.JSONDecodeError as exc:
            print(f"[WARN] {path.name} line {line_no} could not parse: {exc}")
    return records


def get_manual_id(record):
    return record.get("manual_id") or record.get("manual_name") or record.get("source_file", "unknown_manual").removesuffix(".txt")


def get_text(record):
    # Flexible field detection for different versions of the cleaning output.
    for key in ("content", "text", "paragraph_text", "cleaned_text", "paragraph_content", "body"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""



def main():
    paragraphs = read_json_records(TEXT_FILE)
    image_metadata = read_json_records(IMAGE_FILE)
    mappings = read_json_records(MAPPING_FILE)



    # Build image metadata lookup by image_id.
    image_by_id = {}
    for image in image_metadata:
        image_id = image.get("image_id")
        if image_id:
            image_by_id[str(image_id)] = image

    # Organize mappings by manual; use marker sequence to assign each PIC to paragraphs.
    mappings_by_manual = defaultdict(list)
    for mapping in mappings:
        mappings_by_manual[get_manual_id(mapping)].append(mapping)
    for manual_key in mappings_by_manual:
        mappings_by_manual[manual_key].sort(key=lambda x: (
            x.get("pic_marker_index", 10**12), x.get("char_offset", 10**12)
        ))

    # Preserve paragraph order and identify each paragraph's PIC markers.
    paragraph_groups = defaultdict(list)
    for p in paragraphs:
        paragraph_groups[get_manual_id(p)].append(p)
    for manual_key in paragraph_groups:
        paragraph_groups[manual_key].sort(key=lambda x: x.get("paragraph_index", 10**12))

    integrated = []
    matched_marker_count = 0
    unassigned_mapping_count = 0
    missing_metadata_count = 0
    empty_text_count = 0
    mapping_index = {}

    # Build stable mapping-to-paragraph assignment using sequential marker order.
    for manual_key, para_list in paragraph_groups.items():
        manual_mappings = mappings_by_manual.get(manual_key, [])
        mapping_cursor = 0
        for para in para_list:
            text = get_text(para)
            if not text:
                empty_text_count += 1
            markers_in_para = len(re.findall(r"<PIC\s*>", text, flags=re.IGNORECASE))
            attached_images = []
            for _ in range(markers_in_para):
                if mapping_cursor >= len(manual_mappings):
                    break
                mapping = manual_mappings[mapping_cursor]
                mapping_cursor += 1
                matched_marker_count += 1
                image_id = mapping.get("image_id")
                metadata = image_by_id.get(str(image_id), {}) if image_id else {}
                if image_id and not metadata:
                    missing_metadata_count += 1
                attached_images.append({
                    "mapping_id": mapping.get("mapping_id"),
                    "pic_marker_index": mapping.get("pic_marker_index"),
                    "char_offset": mapping.get("char_offset"),
                    "marker": mapping.get("marker", "<PIC>"),
                    "image_id": image_id,
                    "image_file": mapping.get("image_file") or metadata.get("file_name"),
                    "image_path": mapping.get("image_path") or metadata.get("relative_path"),
                    "mapping_status": mapping.get("mapping_status"),
                    "image_metadata": metadata or None,
                    "context_before": mapping.get("context_before"),
                    "context_after": mapping.get("context_after"),
                })
            rec = {
                "record_id": para.get("paragraph_id") or f"{manual_key}_p{para.get('paragraph_index', len(integrated)+1):05d}",
                "manual_id": manual_key,
                "source_file": para.get("source_file"),
                "paragraph_id": para.get("paragraph_id"),
                "paragraph_index": para.get("paragraph_index"),
                "content": text,
                "char_count": len(text),
                "pic_marker_count": markers_in_para,
                "pic_ids": [img.get("image_id") for img in attached_images if img.get("image_id")],
                "images": attached_images,
            }
            # Preserve other source paragraph fields without overwriting normalized fields.
            for k, v in para.items():
                if k not in rec:
                    rec[k] = v
            integrated.append(rec)
        if mapping_cursor < len(manual_mappings):
            unassigned_mapping_count += len(manual_mappings) - mapping_cursor

    # A separate flattened image-link table is handy for auditing/debugging.
    image_links = []
    for record in integrated:
        for image in record["images"]:
            image_links.append({
                "manual_id": record["manual_id"],
                "paragraph_id": record["paragraph_id"],
                "paragraph_index": record["paragraph_index"],
                "image_id": image["image_id"],
                "image_path": image["image_path"],
                "mapping_id": image["mapping_id"],
                "mapping_status": image["mapping_status"],
            })

    out_jsonl = OUT_DIR / "integrated_dataset.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for record in integrated:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    links_path = OUT_DIR / "integrated_image_links.jsonl"
    with links_path.open("w", encoding="utf-8") as f:
        for record in image_links:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = {
        "paragraph_records": len(paragraphs),
        "integrated_records": len(integrated),
        "image_metadata_records": len(image_metadata),
        "mapping_records": len(mappings),
        "pic_markers_assigned": matched_marker_count,
        "image_link_records": len(image_links),
        "missing_image_metadata_for_mappings": missing_metadata_count,
        "mapping_records_not_assigned_to_paragraph": unassigned_mapping_count,
        "paragraphs_with_empty_text": empty_text_count,
        "manual_count": len(paragraph_groups),
        "outputs": [str(out_jsonl), str(links_path)],
    }
    report_path = OUT_DIR / "integration_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print("Step 5B: Data Integration Finished")
    print("=" * 70)
    for key, value in report.items():
        print(f"{key}: {value}")
    print("\nPlease inspect integration_report.json and sample rows in integrated_dataset.jsonl.")
    print("Note: PIC markers are assigned to paragraphs sequentially per manual; verify paragraph ordering.")


if __name__ == "__main__":
    main()
