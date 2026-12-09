
import json
import shutil
from pathlib import Path
from collections import Counter
from datetime import datetime


# ============================================================
# Step 10: Final Data Validation and Dataset Delivery
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "processed"
RAW_IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
OUTPUT_DIR = PROCESSED_DIR / "final"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 1. 基础工具
# ------------------------------------------------------------

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"JSONL解析失败: {path}, 行号: {line_no}, {e}"
                )

    return records


def save_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4
        )


def find_file(filename):
    """在processed目录中递归寻找指定文件。"""

    matches = list(PROCESSED_DIR.rglob(filename))

    if not matches:
        return None

    # 优先选择较深目录中的最新处理结果
    matches.sort(
        key=lambda p: (
            len(p.parts),
            p.stat().st_mtime
        ),
        reverse=True
    )

    return matches[0]


def find_first(candidates):
    for name in candidates:
        path = find_file(name)
        if path is not None:
            return path

    return None


def get_text(record, keys):
    """兼容不同阶段可能使用的字段名称。"""

    for key in keys:
        value = record.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


def get_id(record):
    for key in [
        "chunk_id",
        "qa_id",
        "record_id",
        "id",
        "mapping_id"
    ]:
        if record.get(key) is not None:
            return str(record[key])

    return None


# ------------------------------------------------------------
# 2. 寻找最终输入文件
# ------------------------------------------------------------

print("=" * 65)
print("Step 10: Final Data Validation")
print("=" * 65)

chunk_file = find_first([
    "transformed_chunks.jsonl",
    "reduced_chunks.jsonl",
    "multimodal_chunks.jsonl",
    "document_chunks.jsonl"
])

qa_file = find_first([
    "transformed_qa.jsonl",
    "reduced_qa.jsonl",
    "qa_cleaned.jsonl"
])

image_file = find_file("image_metadata.jsonl")

required_files = {
    "文本块": chunk_file,
    "QA数据": qa_file,
    "图片元数据": image_file
}

for name, path in required_files.items():
    if path is None:
        raise FileNotFoundError(
            f"找不到{name}文件，请检查processed目录。"
        )

    print(f"{name}: {path}")


# ------------------------------------------------------------
# 3. 加载数据
# ------------------------------------------------------------

chunks = load_jsonl(chunk_file)
qa_records = load_jsonl(qa_file)
image_records = load_jsonl(image_file)

print("\n数据加载完成")
print("文本块数量:", len(chunks))
print("QA数量:", len(qa_records))
print("图片元数据数量:", len(image_records))


# ------------------------------------------------------------
# 4. 文本块完整性检查
# ------------------------------------------------------------

chunk_errors = []
chunk_ids = []

empty_chunks = 0
duplicate_chunks = 0

for index, record in enumerate(chunks):

    chunk_id = get_id(record)

    if chunk_id:
        chunk_ids.append(chunk_id)

    content = get_text(
        record,
        ["text", "content", "chunk_text", "page_content"]
    )

    if not content:
        empty_chunks += 1
        chunk_errors.append({
            "index": index,
            "chunk_id": chunk_id,
            "error": "empty_text"
        })

chunk_counter = Counter(chunk_ids)

duplicate_chunk_ids = [
    key for key, count in chunk_counter.items()
    if count > 1
]

duplicate_chunks = len(duplicate_chunk_ids)


# ------------------------------------------------------------
# 5. 图片元数据检查
# ------------------------------------------------------------

image_map = {}

for record in image_records:

    image_id = record.get("image_id")

    if image_id:
        image_map[str(image_id)] = record

missing_image_metadata = []
missing_image_files = []

for image_id, record in image_map.items():

    image_path = record.get("image_path") or record.get(
        "relative_path"
    )

    if not image_path:
        missing_image_metadata.append(image_id)
        continue

    path = Path(image_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        missing_image_files.append({
            "image_id": image_id,
            "image_path": str(path)
        })


# ------------------------------------------------------------
# 6. 图文关联检查
# ------------------------------------------------------------

image_reference_errors = []
total_image_refs = 0
unique_image_refs = set()
chunks_with_images = 0

for index, record in enumerate(chunks):

    refs = record.get("image_refs", [])

    if not isinstance(refs, list):
        refs = []

    if refs:
        chunks_with_images += 1

    for ref in refs:

        if isinstance(ref, dict):
            image_id = ref.get("image_id")
        else:
            image_id = ref

        if image_id is None:
            image_reference_errors.append({
                "chunk_index": index,
                "error": "missing_image_id"
            })
            continue

        image_id = str(image_id)

        total_image_refs += 1
        unique_image_refs.add(image_id)

        if image_id not in image_map:
            image_reference_errors.append({
                "chunk_index": index,
                "image_id": image_id,
                "error": "image_metadata_not_found"
            })


# ------------------------------------------------------------
# 7. QA数据完整性检查
# ------------------------------------------------------------

qa_errors = []
qa_ids = []

empty_questions = 0
empty_answers = 0

for index, record in enumerate(qa_records):

    qa_id = get_id(record)

    if qa_id:
        qa_ids.append(qa_id)

    question = get_text(
        record,
        [
            "question",
            "question_clean",
            "query",
            "question_raw"
        ]
    )

    # 兼容复合问题结构
    if not question:
        subquestions = record.get("subquestions", [])

        if isinstance(subquestions, list):
            question = " ".join(
                str(q).strip()
                for q in subquestions
                if str(q).strip()
            )

    if not question:
        empty_questions += 1

        qa_errors.append({
            "index": index,
            "qa_id": qa_id,
            "error": "empty_question"
        })

    answer = get_text(
        record,
        [
            "answer",
            "answer_clean",
            "response",
            "ground_truth",
            "submission_template"
        ]
    )

    if not answer:
        empty_answers += 1


qa_counter = Counter(qa_ids)

duplicate_qa_ids = [
    key for key, count in qa_counter.items()
    if count > 1
]


# ------------------------------------------------------------
# 8. 生成最终数据集
# ------------------------------------------------------------

FINAL_CHUNKS = OUTPUT_DIR / "final_multimodal_chunks.jsonl"
FINAL_QA = OUTPUT_DIR / "final_qa.jsonl"
FINAL_IMAGES = OUTPUT_DIR / "final_image_metadata.jsonl"

save_jsonl(FINAL_CHUNKS, chunks)
save_jsonl(FINAL_QA, qa_records)
save_jsonl(FINAL_IMAGES, image_records)


# ------------------------------------------------------------
# 9. 数据质量统计
# ------------------------------------------------------------

validation_report = {

    "step": "10_final_validation",

    "run_time": datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    ),

    "source_files": {
        "chunks": str(chunk_file),
        "qa": str(qa_file),
        "images": str(image_file)
    },

    "text_statistics": {
        "total_chunks": len(chunks),
        "empty_chunks": empty_chunks,
        "duplicate_chunk_ids": duplicate_chunks,
        "unique_chunk_ids": len(set(chunk_ids))
    },

    "image_statistics": {
        "image_metadata_records": len(image_records),
        "unique_image_ids": len(image_map),
        "total_image_refs": total_image_refs,
        "unique_image_refs": len(unique_image_refs),
        "chunks_with_images": chunks_with_images,
        "missing_image_metadata": len(missing_image_metadata),
        "missing_image_files": len(missing_image_files),
        "image_reference_errors": len(image_reference_errors)
    },

    "qa_statistics": {
        "total_qa": len(qa_records),
        "empty_questions": empty_questions,
        "empty_answers": empty_answers,
        "duplicate_qa_ids": len(duplicate_qa_ids)
    },

    "validation": {
        "chunk_errors": len(chunk_errors),
        "qa_errors": len(qa_errors),
        "image_errors": (
            len(missing_image_metadata)
            + len(missing_image_files)
            + len(image_reference_errors)
        ),
        "passed": (
            len(chunk_errors) == 0
            and len(qa_errors) == 0
            and len(missing_image_metadata) == 0
            and len(missing_image_files) == 0
            and len(image_reference_errors) == 0
            and duplicate_chunks == 0
            and len(duplicate_qa_ids) == 0
        )
    }
}


# ------------------------------------------------------------
# 10. 保存异常记录
# ------------------------------------------------------------

save_jsonl(
    OUTPUT_DIR / "chunk_validation_errors.jsonl",
    chunk_errors
)

save_jsonl(
    OUTPUT_DIR / "qa_validation_errors.jsonl",
    qa_errors
)

save_jsonl(
    OUTPUT_DIR / "image_validation_errors.jsonl",
    image_reference_errors + missing_image_files
)

save_json(
    OUTPUT_DIR / "final_validation_report.json",
    validation_report
)


# ------------------------------------------------------------
# 11. 生成数据集概要
# ------------------------------------------------------------

dataset_summary = {

    "dataset_name": "Multimodal RAG Dataset",

    "version": "1.0",

    "creation_time": datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    ),

    "data_files": {
        "multimodal_chunks": FINAL_CHUNKS.name,
        "qa": FINAL_QA.name,
        "image_metadata": FINAL_IMAGES.name
    },

    "statistics": {
        "text_chunks": len(chunks),
        "qa_records": len(qa_records),
        "image_metadata": len(image_records),
        "chunks_with_images": chunks_with_images,
        "unique_image_refs": len(unique_image_refs)
    },

    "validation_passed": validation_report[
        "validation"
    ]["passed"]
}

save_json(
    OUTPUT_DIR / "dataset_summary.json",
    dataset_summary
)


# ------------------------------------------------------------
# 12. 输出最终报告
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("Step 10: Final Validation Finished")
print("=" * 65)

print("\n[Text Statistics]")
print("Total chunks:", len(chunks))
print("Empty chunks:", empty_chunks)
print("Duplicate chunk IDs:", duplicate_chunks)

print("\n[Image Statistics]")
print("Image metadata:", len(image_records))
print("Total image refs:", total_image_refs)
print("Unique image refs:", len(unique_image_refs))
print("Chunks with images:", chunks_with_images)
print("Missing image files:", len(missing_image_files))
print("Image reference errors:", len(image_reference_errors))

print("\n[QA Statistics]")
print("Total QA:", len(qa_records))
print("Empty questions:", empty_questions)
print("Empty answers:", empty_answers)
print("Duplicate QA IDs:", len(duplicate_qa_ids))

print("\n[Validation Result]")

print(
    "Validation passed:",
    validation_report["validation"]["passed"]
)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for path in sorted(OUTPUT_DIR.iterdir()):
    if path.is_file():
        print("-", path.name)

print("\nProcess finished.")
