# -*- coding: utf-8 -*-
"""Step 2：TXT 手册文本清洗。输入 data/raw/manual/*.txt，输出 processed/step2/。"""
from pathlib import Path
import json
import re
import unicodedata
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "manual"
OUTPUT_DIR = PROJECT_ROOT / "processed" / "step2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PIC_PATTERN = re.compile(r"<\s*PIC\s*>", re.IGNORECASE)


def read_text_with_encoding(path):
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=enc), enc
        except UnicodeDecodeError:
            pass
    return path.read_text(encoding="utf-8", errors="replace"), "utf-8(errors=replace)"


def decode_text_container(text):
    """兼容内容实际为 JSON 字符串或 JSON 字符串数组的 TXT。"""
    s = text.strip()
    if s.startswith('"') or s.startswith("["):
        try:
            obj = json.loads(s)
            if isinstance(obj, str):
                return obj, "json_string"
            if isinstance(obj, list):
                return "\n".join(
                    x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
                    for x in obj
                ), "json_string_array"
        except (json.JSONDecodeError, TypeError):
            pass
    return text, "plain_text"


def normalize_escaped_newlines(text):
    # 将字面量形式的反斜杠+n / 反斜杠+r+n 恢复成真实换行
    text = text.replace("\\r\\n", "\n")
    text = text.replace("\\n", "\n")
    text = text.replace("\\r", "\n")
    # 统一真实换行
    return text.replace("\r\n", "\n").replace("\r", "\n")


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        c for c in text
        if c in "\n\t" or unicodedata.category(c)[0] != "C"
    )
    lines = [line.strip().replace("\t", "    ") for line in text.split("\n")]
    result, previous_blank = [], False
    for line in lines:
        if line:
            result.append(line)
            previous_blank = False
        elif result and not previous_blank:
            result.append("")
            previous_blank = True
    return "\n".join(result).strip()


def split_paragraphs(text):
    # 空行作为段落边界；段落内部单换行保留
    return [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]


def extract_pic_context(text, source_file, manual_id, window=100):
    records = []
    for i, match in enumerate(PIC_PATTERN.finditer(text), 1):
        start, end = match.span()
        records.append({
            "manual_id": manual_id,
            "source_file": source_file,
            "pic_marker_index": i,
            "char_offset": start,
            "marker": match.group(0),
            "image_id": None,
            "image_id_status": "待根据原始 PIC 标记格式精确绑定",
            "context_before": text[max(0, start-window):start].strip(),
            "context_after": text[end:min(len(text), end+window)].strip()
        })
    return records


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"输入目录不存在：{INPUT_DIR}")
    files = sorted(INPUT_DIR.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"目录中没有 TXT 文件：{INPUT_DIR}")

    paragraph_records, pic_records, details = [], [], []
    total_before = total_after = total_duplicates = total_chars = 0
    success = 0

    for path in files:
        try:
            raw, encoding = read_text_with_encoding(path)
            decoded, container_type = decode_text_container(raw)
            restored = normalize_escaped_newlines(decoded)
            cleaned = clean_text(restored)

            paragraphs = split_paragraphs(cleaned)
            seen, unique = set(), []
            for p in paragraphs:
                fingerprint = re.sub(r"\s+", "", p).casefold()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                unique.append(p)

            duplicate_count = len(paragraphs) - len(unique)
            manual_id = path.stem
            output_txt = OUTPUT_DIR / f"{path.stem}_cleaned.txt"
            output_txt.write_text("\n\n".join(unique), encoding="utf-8")

            for index, paragraph in enumerate(unique, 1):
                paragraph_records.append({
                    "manual_id": manual_id,
                    "source_file": path.name,
                    "paragraph_id": f"{manual_id}_p{index:05d}",
                    "paragraph_index": index,
                    "text": paragraph,
                    "pic_marker_count": len(PIC_PATTERN.findall(paragraph))
                })

            current_pic_records = extract_pic_context(cleaned, path.name, manual_id)
            pic_records.extend(current_pic_records)

            total_before += len(paragraphs)
            total_after += len(unique)
            total_duplicates += duplicate_count
            total_chars += len(cleaned)
            success += 1

            details.append({
                "source_file": path.name,
                "manual_id": manual_id,
                "status": "success",
                "encoding": encoding,
                "container_type": container_type,
                "raw_char_count": len(raw),
                "cleaned_char_count": len(cleaned),
                "paragraph_count_before_dedup": len(paragraphs),
                "paragraph_count_after_dedup": len(unique),
                "duplicate_paragraph_count": duplicate_count,
                "pic_marker_count": len(current_pic_records),
                "output_file": output_txt.name
            })
            print(f"[成功] {path.name} | 段落 {len(paragraphs)} -> {len(unique)} | PIC {len(current_pic_records)}")
        except Exception as exc:
            details.append({"source_file": path.name, "status": "failed", "error": str(exc)})
            print(f"[失败] {path.name}: {exc}")

    write_jsonl(OUTPUT_DIR / "cleaned_manual.jsonl", paragraph_records)
    write_jsonl(OUTPUT_DIR / "pic_context.jsonl", pic_records)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_directory": str(INPUT_DIR),
        "output_directory": str(OUTPUT_DIR),
        "manual_total": len(files),
        "manual_success": success,
        "manual_failed": len(files) - success,
        "paragraph_total_before_dedup": total_before,
        "paragraph_total_after_dedup": total_after,
        "duplicate_paragraph_total": total_duplicates,
        "pic_marker_total": len(pic_records),
        "cleaned_character_total": total_chars,
        "pic_id_binding_note": "仅记录 <PIC> 标记和上下文；暂不猜测 image_id，需依据原始标记格式建立映射。",
        "manual_details": details
    }
    (OUTPUT_DIR / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("Step 2: Text Cleaning Finished")
    print("=" * 60)
    print(f"手册总数：{len(files)}")
    print(f"成功处理：{success}")
    print(f"处理失败：{len(files)-success}")
    print(f"段落总数（去重前）：{total_before}")
    print(f"段落总数（去重后）：{total_after}")
    print(f"删除重复段落：{total_duplicates}")
    print(f"PIC标记总数：{len(pic_records)}")
    print(f"清洗后总字符数：{total_chars}")
    print(f"输出目录：{OUTPUT_DIR}")
    print("JSONL文件：cleaned_manual.jsonl")
    print("PIC记录：pic_context.jsonl")
    print("统计报告：cleaning_report.json")
    print("\n请抽查清洗后的 TXT，确认标题、正文和 PIC 标记顺序正确。")


if __name__ == "__main__":
    main()
