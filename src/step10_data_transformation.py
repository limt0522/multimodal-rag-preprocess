
# -*- coding: utf-8 -*-
"""
Step 10: Data Transformation and Standardization

主要任务：
1. 统一多模态文本块的数据结构
2. 统一图片引用及图片路径格式
3. 统一QA问题及子问题结构
4. 规范文本编码、空白字符和数据类型
5. 保留原始字段，增加标准化字段
6. 生成数据变换报告

输入：
processed/step9/reduced_chunks.jsonl
processed/step9/reduced_qa.jsonl

输出：
processed/step10/
"""

from pathlib import Path
from datetime import datetime
from collections import Counter
import json
import re
import unicodedata


# =========================
# 1. 项目路径
# =========================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "processed" / "step9"
OUTPUT_DIR = ROOT / "processed" / "step10"

CHUNKS_INPUT = INPUT_DIR / "reduced_chunks.jsonl"
QA_INPUT = INPUT_DIR / "reduced_qa.jsonl"


# =========================
# 2. 基础文件操作
# =========================

def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在：{path}")

    records = []

    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

                if isinstance(record, dict):
                    records.append(record)

            except json.JSONDecodeError as e:
                raise ValueError(
                    f"JSON格式错误：{path.name} 第{line_no}行：{e}"
                )

    return records


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


# =========================
# 3. 文本标准化
# =========================

def normalize_text(text):
    """
    规范文本编码和空白字符。
    保留段落换行，不删除原始语义内容。
    """

    if text is None:
        return ""

    text = str(text)

    # Unicode规范化
    text = unicodedata.normalize("NFC", text)

    # 统一换行符
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # 替换不间断空格
    text = text.replace("\u00a0", " ")

    # 清除不可见控制字符，但保留换行和制表符
    text = "".join(
        ch for ch in text
        if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )

    # 规范行内空格
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    # 删除多余空行
    text = "\n".join(
        line for line in lines if line
    )

    return text.strip()


# =========================
# 4. 图片引用标准化
# =========================

def normalize_image_refs(record):
    """
    统一图片引用结构。

    保留：
    image_id
    image_file
    image_path
    image_exists
    image_format
    width
    height
    mapping_ids
    """

    refs = record.get("image_refs", [])

    if not isinstance(refs, list):
        refs = []

    normalized_refs = []

    for item in refs:

        if not isinstance(item, dict):
            continue

        image_id = item.get("image_id")

        if not image_id:
            continue

        image_path = item.get("image_path")

        if image_path:
            image_path = str(image_path).replace("\\", "/")

        image_file = item.get("image_file")

        if not image_file and image_path:
            image_file = Path(image_path).name

        mapping_ids = item.get("mapping_ids", [])

        if not isinstance(mapping_ids, list):
            mapping_ids = []

        normalized = {
            "image_id": str(image_id),
            "image_file": str(image_file) if image_file else None,
            "image_path": image_path,
            "image_exists": bool(item.get("image_exists", False)),
            "image_format": (
                str(item["image_format"]).upper()
                if item.get("image_format")
                else None
            ),
            "width": item.get("width"),
            "height": item.get("height"),
            "mapping_ids": mapping_ids
        }

        normalized_refs.append(normalized)

    return normalized_refs


# =========================
# 5. 多模态文本块变换
# =========================

def transform_chunks(records):

    transformed = []

    modality_stats = Counter()
    image_ref_count = 0
    empty_text_count = 0

    for index, record in enumerate(records, 1):

        # Step 8使用chunk_text作为文本字段
        raw_text = record.get("chunk_text", "")

        if not raw_text:
            raw_text = record.get("text", "")

        text = normalize_text(raw_text)

        if not text:
            empty_text_count += 1
            continue

        # 图片引用标准化
        image_refs = normalize_image_refs(record)

        image_ref_count += len(image_refs)

        modality = (
            "text_image" if image_refs else "text"
        )

        modality_stats[modality] += 1

        # 保留原始记录
        output = dict(record)

        # 添加统一字段
        output.update({

            "record_type": "document_chunk",

            "schema_version": "1.0",

            "text": text,

            "text_length": len(text),

            "chunk_text": text,

            "image_refs": image_refs,

            "image_count": len(image_refs),

            "modality": modality,

            "transformation_status": "standardized"

        })

        # 统一图片路径格式
        output["image_paths"] = [
            item["image_path"]
            for item in image_refs
            if item["image_path"]
        ]

        transformed.append(output)

    stats = {

        "input_chunks": len(records),

        "output_chunks": len(transformed),

        "empty_text_chunks": empty_text_count,

        "text_only_chunks": modality_stats["text"],

        "text_image_chunks": modality_stats["text_image"],

        "total_image_refs": image_ref_count,

        "average_text_length": round(
            sum(x["text_length"] for x in transformed)
            / max(len(transformed), 1),
            2
        )

    }

    return transformed, stats


# =========================
# 6. QA问题标准化
# =========================

def get_qa_question(record):

    """
    兼容Step 7和Step 9的实际字段结构。
    """

    candidates = [

        record.get("reduction_question"),

        record.get("question_clean"),

        record.get("question"),

        record.get("query"),

        record.get("question_raw")

    ]

    for value in candidates:

        if isinstance(value, str) and value.strip():
            return normalize_text(value)

    # 兼容复合问题
    subquestions = record.get("subquestions", [])

    if isinstance(subquestions, list):

        valid = [
            normalize_text(q)
            for q in subquestions
            if isinstance(q, str) and normalize_text(q)
        ]

        if valid:
            return " ".join(valid)

    return ""


def transform_qa(records):

    transformed = []

    empty_count = 0
    compound_count = 0
    template_count = 0

    for record in records:

        question = get_qa_question(record)

        if not question:
            empty_count += 1
            continue

        # 子问题标准化
        subquestions = record.get("subquestions", [])

        if not isinstance(subquestions, list):
            subquestions = []

        subquestions = [
            normalize_text(q)
            for q in subquestions
            if isinstance(q, str) and normalize_text(q)
        ]

        if not subquestions:
            subquestions = [question]

        is_compound = len(subquestions) > 1

        if is_compound:
            compound_count += 1

        # 保留通用提交模板，但不作为知识库答案
        template = record.get("submission_template")

        if isinstance(template, str):
            template = normalize_text(template)
        else:
            template = ""

        if template:
            template_count += 1

        # 保留原始字段
        output = dict(record)

        output.update({

            "record_type": "qa_question",

            "schema_version": "1.0",

            "question_text": question,

            "subquestions": subquestions,

            "subquestion_count": len(subquestions),

            "is_compound": is_compound,

            "submission_template": template,

            "answer": None,

            "answer_source": None,

            "template_is_gold_answer": False,

            "transformation_status": "standardized"

        })

        transformed.append(output)

    stats = {

        "input_qa_records": len(records),

        "output_qa_records": len(transformed),

        "empty_qa_records": empty_count,

        "compound_qa_records": compound_count,

        "single_qa_records": (
            len(transformed) - compound_count
        ),

        "records_with_submission_template": template_count

    }

    return transformed, stats


# =========================
# 7. 数据结构检查
# =========================

def validate_chunks(records):

    errors = []

    for index, record in enumerate(records):

        if not isinstance(record.get("text"), str):
            errors.append({
                "record_index": index,
                "error": "invalid_text_type"
            })

        if not isinstance(record.get("image_refs"), list):
            errors.append({
                "record_index": index,
                "error": "invalid_image_refs_type"
            })

        if record.get("image_count") != len(
            record.get("image_refs", [])
        ):
            errors.append({
                "record_index": index,
                "error": "image_count_mismatch"
            })

    return errors


def validate_qa(records):

    errors = []

    for index, record in enumerate(records):

        if not isinstance(record.get("question_text"), str):
            errors.append({
                "record_index": index,
                "error": "invalid_question_type"
            })

        if not isinstance(record.get("subquestions"), list):
            errors.append({
                "record_index": index,
                "error": "invalid_subquestions_type"
            })

        if record.get("answer") is not None:
            errors.append({
                "record_index": index,
                "error": "unexpected_answer_value"
            })

    return errors


# =========================
# 8. 主程序
# =========================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Step 10: Data Transformation and Standardization")
    print("=" * 72)

    print(f"Project directory: {ROOT}")
    print(f"Output directory: {OUTPUT_DIR}")

    # 1. 读取归约后的数据
    print("\n[1/4] Loading reduced data...")

    chunk_records = read_jsonl(CHUNKS_INPUT)

    qa_records = read_jsonl(QA_INPUT)

    print(f"Input chunks: {len(chunk_records)}")
    print(f"Input QA records: {len(qa_records)}")

    # 2. 多模态文本块变换
    print("\n[2/4] Transforming multimodal chunks...")

    transformed_chunks, chunk_stats = transform_chunks(
        chunk_records
    )

    write_jsonl(
        OUTPUT_DIR / "transformed_chunks.jsonl",
        transformed_chunks
    )

    # 3. QA数据变换
    print("\n[3/4] Transforming QA records...")

    transformed_qa, qa_stats = transform_qa(
        qa_records
    )

    write_jsonl(
        OUTPUT_DIR / "transformed_qa.jsonl",
        transformed_qa
    )

    # 4. 数据结构验证
    print("\n[4/4] Validating transformed data...")

    chunk_errors = validate_chunks(transformed_chunks)

    qa_errors = validate_qa(transformed_qa)

    write_jsonl(
        OUTPUT_DIR / "transformation_errors.jsonl",
        chunk_errors + qa_errors
    )

    # 生成报告
    report = {

        "step": "step10_data_transformation",

        "run_time": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "transformation_strategy": (
            "multimodal_data_standardization"
        ),

        "schema_version": "1.0",

        "chunk_transformation": chunk_stats,

        "qa_transformation": qa_stats,

        "validation": {

            "chunk_errors": len(chunk_errors),

            "qa_errors": len(qa_errors),

            "total_errors": (
                len(chunk_errors) + len(qa_errors)
            ),

            "validation_passed": (
                len(chunk_errors) == 0
                and len(qa_errors) == 0
            )

        },

        "outputs": [

            "transformed_chunks.jsonl",

            "transformed_qa.jsonl",

            "transformation_errors.jsonl",

            "transformation_report.json"

        ],

        "note": (
            "Submission templates are preserved as templates "
            "and are not treated as factual gold answers."
        )

    }

    write_json(
        OUTPUT_DIR / "transformation_report.json",
        report
    )

    # 输出统计信息
    print("\n" + "=" * 72)
    print("Step 10: Data Transformation Finished")
    print("=" * 72)

    print("\n[Multimodal chunk statistics]")

    for key, value in chunk_stats.items():
        print(f"{key}: {value}")

    print("\n[QA transformation statistics]")

    for key, value in qa_stats.items():
        print(f"{key}: {value}")

    print("\n[Validation statistics]")

    print(f"Chunk errors: {len(chunk_errors)}")

    print(f"QA errors: {len(qa_errors)}")

    print(
        f"Validation passed: "
        f"{report['validation']['validation_passed']}"
    )

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("\nGenerated files:")

    for filename in report["outputs"]:
        print(f"- {filename}")

    print("\nProcess finished.")


if __name__ == "__main__":
    main()
