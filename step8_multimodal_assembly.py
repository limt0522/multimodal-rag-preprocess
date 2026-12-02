# -*- coding: utf-8 -*-
"""Step 8: Assemble text chunks with their mapped image references for multimodal RAG.
Place this file in project_root/src and run from PyCharm.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = ROOT / "processed" / "step6" / "document_chunks.jsonl"
IMAGE_META_FILE = ROOT / "processed" / "step3" / "image_metadata.jsonl"
MAPPING_FILE = ROOT / "processed" / "step4" / "image_text_mapping.jsonl"
OUT_DIR = ROOT / "processed" / "step8"


def read_records(path: Path, required: bool = True) -> list[dict[str, Any]]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required input file not found: {path}")
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSONL parse error in {path.name}, line {line_no}: {e}")
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def image_id_of(item: Any) -> str | None:
    if isinstance(item, dict):
        value = item.get("image_id") or item.get("id")
    else:
        value = item
    return str(value).strip() if value is not None and str(value).strip() else None



def main() -> None:
    chunks = read_records(CHUNKS_FILE)
    image_metadata = read_records(IMAGE_META_FILE, required=False)
    mappings = read_records(MAPPING_FILE, required=False)
    metadata_by_id = {str(x.get("image_id")): x for x in image_metadata if x.get("image_id")}
    mapping_by_image_id: dict[str, list[dict[str, Any]]] = {}
    for mapping in mappings:
        image_id = image_id_of(mapping)
        if image_id:
            mapping_by_image_id.setdefault(image_id, []).append(mapping)

    assembled: list[dict[str, Any]] = []
    image_refs_total = 0
    unresolved_ids: list[dict[str, Any]] = []
    missing_files: list[dict[str, Any]] = []
    image_ref_counts = Counter()

    for chunk in chunks:
        chunk_text = str(chunk.get("chunk_text", ""))
        existing_images = chunk.get("images", [])
        if not isinstance(existing_images, list):
            existing_images = []
        ids = chunk.get("pic_ids", [])
        if not isinstance(ids, list):
            ids = []
        # Prefer the per-chunk image objects; fall back to IDs if objects are absent.
        image_items = existing_images if existing_images else ids
        normalized_refs = []
        for item in image_items:
            image_id = image_id_of(item)
            if not image_id:
                continue
            meta = metadata_by_id.get(image_id, {})
            if isinstance(item, dict):
                embedded_meta = item.get("image_metadata")
                if isinstance(embedded_meta, dict):
                    meta = {**meta, **embedded_meta}
            image_path = (item.get("image_path") if isinstance(item, dict) else None) or meta.get("relative_path") or meta.get("image_path")
            # Keep the original relative path; only verify when it resolves inside this project.
            absolute = ROOT / str(image_path) if image_path else None
            path_exists = bool(absolute and absolute.exists())
            ref = {
                "image_id": image_id,
                "image_file": (item.get("image_file") if isinstance(item, dict) else None) or meta.get("file_name") or (Path(str(image_path)).name if image_path else None),
                "image_path": str(image_path) if image_path else None,
                "image_exists": path_exists,
                "image_format": meta.get("format") or (item.get("image_format") if isinstance(item, dict) else None),
                "width": meta.get("width") or (item.get("image_width") if isinstance(item, dict) else None),
                "height": meta.get("height") or (item.get("image_height") if isinstance(item, dict) else None),
                "mapping_ids": [m.get("mapping_id") for m in mapping_by_image_id.get(image_id, []) if m.get("mapping_id")],
                "mapping_status": (item.get("mapping_status") if isinstance(item, dict) else None),
            }
            normalized_refs.append(ref)
            image_refs_total += 1
            image_ref_counts[image_id] += 1
            if not meta:
                unresolved_ids.append({"chunk_id": chunk.get("chunk_id"), "image_id": image_id, "reason": "metadata_not_found"})
            if image_path and not path_exists:
                missing_files.append({"chunk_id": chunk.get("chunk_id"), "image_id": image_id, "image_path": image_path})

        record = {
            "chunk_id": chunk.get("chunk_id"),
            "manual_id": chunk.get("manual_id"),
            "source_file": chunk.get("source_file"),
            "paragraph_id": chunk.get("paragraph_id"),
            "paragraph_index": chunk.get("paragraph_index"),
            "chunk_index": chunk.get("chunk_index"),
            "chunk_text": chunk_text,
            "char_count": len(chunk_text),
            "pic_marker_count": chunk.get("pic_marker_count", chunk_text.count("<PIC>")),
            "image_refs": normalized_refs,
            "image_count": len(normalized_refs),
            "modality": "text_image" if normalized_refs else "text",
        }
        assembled.append(record)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUT_DIR / "multimodal_chunks.jsonl"
    write_jsonl(output_file, assembled)
    write_jsonl(OUT_DIR / "unresolved_image_refs.jsonl", unresolved_ids)
    write_jsonl(OUT_DIR / "missing_image_files.jsonl", missing_files)
    report = {
        "step": "8_multimodal_assembly",
        "input_chunks": len(chunks),
        "output_chunks": len(assembled),
        "image_metadata_records": len(image_metadata),
        "mapping_records": len(mappings),
        "chunks_with_images": sum(1 for x in assembled if x["image_count"] > 0),
        "chunks_without_images": sum(1 for x in assembled if x["image_count"] == 0),
        "total_image_refs_in_chunks": image_refs_total,
        "unique_image_ids_referenced": len(image_ref_counts),
        "unresolved_image_metadata_refs": len(unresolved_ids),
        "missing_image_files": len(missing_files),
        "outputs": [str(output_file), str(OUT_DIR / "unresolved_image_refs.jsonl"), str(OUT_DIR / "missing_image_files.jsonl"), str(OUT_DIR / "assembly_report.json")],
        "note": "QA test questions remain separate and are not merged into the knowledge corpus.",
    }
    (OUT_DIR / "assembly_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 72)
    print("Step 8: Multimodal Assembly Finished")
    print("=" * 72)
    for key, value in report.items():
        print(f"{key}: {value}")
    print("\nInspect multimodal_chunks.jsonl, especially image_refs and image_exists fields.")


if __name__ == "__main__":
    main()
