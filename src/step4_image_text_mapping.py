
import json
import re
from pathlib import Path
from collections import Counter, defaultdict


# ==================================================
# 1. 项目路径配置
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

MANUAL_DIR = ROOT / "data" / "raw" / "manual"
IMAGE_DIR = ROOT / "data" / "raw" / "images"

STEP2_DIR = ROOT / "processed" / "step2"
STEP3_DIR = ROOT / "processed" / "step3"
OUTPUT_DIR = ROOT / "processed" / "step4"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PIC_CONTEXT_FILE = STEP2_DIR / "pic_context.jsonl"


# ==================================================
# 2. 通用数据读取函数
# ==================================================

def read_jsonl(file_path):
    """逐行读取JSONL文件"""

    records = []

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def write_jsonl(file_path, records):
    """保存JSONL文件"""

    with open(file_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def load_metadata():
    """读取第三步生成的图片元数据"""

    candidates = [
        STEP3_DIR / "image_metadata.jsonl",
        STEP3_DIR / "image_metadata.json",
    ]

    for path in candidates:
        if path.exists():
            return read_jsonl(path)

    raise FileNotFoundError(
        "没有找到 image_metadata.jsonl 或 image_metadata.json"
    )


def load_manual(file_path):
    """
    读取原始手册。

    当前数据集格式：
    [
        "手册正文，包含多个<PIC>标记",
        ["图片ID1", "图片ID2", ...]
    ]
    """

    raw = file_path.read_text(
        encoding="utf-8-sig"
    )

    data = json.loads(raw)

    if (
        not isinstance(data, list)
        or len(data) != 2
        or not isinstance(data[0], str)
        or not isinstance(data[1], list)
    ):
        raise ValueError(
            "手册格式不符合 [文本内容, 图片ID列表] 结构"
        )

    return data[0], data[1]


# ==================================================
# 3. 加载图片元数据和PIC上下文
# ==================================================

def main():

    print("=" * 65)
    print("Step 4: Image-Text Mapping Started")
    print("=" * 65)

    metadata = load_metadata()

    image_map = {
        item["image_id"]: item
        for item in metadata
    }

    pic_contexts = read_jsonl(PIC_CONTEXT_FILE)

    # 按手册名称和PIC序号建立上下文索引
    context_map = {}

    for item in pic_contexts:
        key = (
            item["source_file"],
            item["pic_marker_index"]
        )
        context_map[key] = item

    manuals = sorted(MANUAL_DIR.glob("*.txt"))

    if not manuals:
        raise FileNotFoundError(
            f"没有在目录中找到TXT文件：{MANUAL_DIR}"
        )

    # ==================================================
    # 4. 初始化统计数据
    # ==================================================

    mapping_records = []
    unmatched_pics = []
    used_image_ids = set()

    total_markers = 0
    total_ids = 0
    matched_count = 0
    missing_image_count = 0
    mismatch_manuals = 0
    failed_manuals = []

    duplicate_references = []

    # ==================================================
    # 5. 逐本手册进行图文映射
    # ==================================================

    for manual_path in manuals:

        source_file = manual_path.name

        print(f"\n正在处理：{source_file}")

        try:
            text, image_ids = load_manual(manual_path)

        except Exception as e:
            failed_manuals.append({
                "source_file": source_file,
                "error": str(e)
            })
            print(f"读取失败：{e}")
            continue

        # 提取正文中所有PIC标记的位置
        matches = list(
            re.finditer(r"<PIC>", text)
        )

        marker_count = len(matches)
        id_count = len(image_ids)

        total_markers += marker_count
        total_ids += id_count

        print(f"PIC标记数量：{marker_count}")
        print(f"图片ID数量：{id_count}")

        # 检查标记数量与图片ID数量是否一致
        if marker_count != id_count:
            mismatch_manuals += 1

            print("警告：PIC数量与图片ID数量不一致！")

        # 只对可以一一对应的部分进行映射
        pair_count = min(marker_count, id_count)

        # ==================================================
        # 6. 按出现顺序建立图片ID映射
        # ==================================================

        for index in range(pair_count):

            match = matches[index]
            image_id = str(image_ids[index]).strip()

            # 提取PIC前后的文本
            start = match.start()
            end = match.end()

            context_before = text[
                max(0, start - 150):start
            ]

            context_after = text[
                end:min(len(text), end + 300)
            ]

            # 优先使用第二步生成的上下文
            context = context_map.get(
                (source_file, index + 1)
            )

            if context:
                context_before = context["context_before"]
                context_after = context["context_after"]

            # 检查图片ID是否存在
            image_info = image_map.get(image_id)

            if image_info is None:

                missing_image_count += 1

                unmatched_pics.append({
                    "source_file": source_file,
                    "pic_marker_index": index + 1,
                    "image_id": image_id,
                    "reason": "图片ID在元数据中不存在",
                    "context_before": context_before,
                    "context_after": context_after
                })

                continue

            # 检查图片是否有效
            if image_info.get("status") != "valid":

                unmatched_pics.append({
                    "source_file": source_file,
                    "pic_marker_index": index + 1,
                    "image_id": image_id,
                    "reason": "图片状态无效",
                    "image_path": image_info.get("relative_path")
                })

                continue

            # 检查图片是否被重复引用
            if image_id in used_image_ids:

                duplicate_references.append({
                    "source_file": source_file,
                    "pic_marker_index": index + 1,
                    "image_id": image_id
                })

            used_image_ids.add(image_id)

            # 构建完整映射记录
            record = {
                "mapping_id": (
                    f"{manual_path.stem}_PIC_{index + 1:04d}"
                ),

                "manual_id": manual_path.stem,

                "source_file": source_file,

                "pic_marker_index": index + 1,

                "char_offset": start,

                "marker": "<PIC>",

                "image_id": image_id,

                "image_file": image_info["file_name"],

                "image_path": image_info["relative_path"],

                "image_format": image_info.get("format"),

                "image_width": image_info.get("width"),

                "image_height": image_info.get("height"),

                "context_before": context_before,

                "context_after": context_after,

                "mapping_status": "matched"
            }

            mapping_records.append(record)
            matched_count += 1

        # 处理没有对应图片ID的PIC标记
        for index in range(pair_count, marker_count):

            match = matches[index]

            unmatched_pics.append({
                "source_file": source_file,
                "pic_marker_index": index + 1,
                "image_id": None,
                "reason": "PIC标记没有对应的图片ID"
            })

        # 记录多出来的图片ID
        for index in range(pair_count, id_count):

            unmatched_pics.append({
                "source_file": source_file,
                "pic_marker_index": None,
                "image_id": image_ids[index],
                "reason": "图片ID没有对应的PIC标记"
            })

    # ==================================================
    # 7. 找出没有被引用的图片
    # ==================================================

    unmatched_images = []

    for image_id, item in image_map.items():

        if image_id not in used_image_ids:

            unmatched_images.append({
                "image_id": image_id,
                "file_name": item["file_name"],
                "relative_path": item["relative_path"],
                "reason": "没有被任何PIC标记引用"
            })

    # ==================================================
    # 8. 输出结果
    # ==================================================

    write_jsonl(
        OUTPUT_DIR / "image_text_mapping.jsonl",
        mapping_records
    )

    write_jsonl(
        OUTPUT_DIR / "unmatched_pic.jsonl",
        unmatched_pics
    )

    write_jsonl(
        OUTPUT_DIR / "unmatched_images.jsonl",
        unmatched_images
    )

    write_jsonl(
        OUTPUT_DIR / "duplicate_references.jsonl",
        duplicate_references
    )

    # 计算匹配率
    mapping_rate = (
        matched_count / total_markers * 100
        if total_markers else 0
    )

    report = {
        "total_manuals": len(manuals),
        "successfully_read_manuals": (
            len(manuals) - len(failed_manuals)
        ),
        "failed_manuals": failed_manuals,

        "total_pic_markers": total_markers,
        "total_image_ids": total_ids,

        "matched_count": matched_count,
        "missing_image_count": missing_image_count,

        "unmatched_pic_count": len(unmatched_pics),
        "unmatched_image_count": len(unmatched_images),

        "duplicate_reference_count": len(
            duplicate_references
        ),

        "count_mismatch_manuals": mismatch_manuals,

        "mapping_rate_percent": round(
            mapping_rate, 2
        ),

        "metadata_image_count": len(image_map),

        "used_unique_image_count": len(used_image_ids)
    }

    with open(
        OUTPUT_DIR / "mapping_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=4
        )

    # ==================================================
    # 9. 打印运行结果
    # ==================================================

    print("\n" + "=" * 65)
    print("Step 4: Image-Text Mapping Finished")
    print("=" * 65)

    print(f"手册总数：{len(manuals)}")
    print(f"PIC标记总数：{total_markers}")
    print(f"图片ID总数：{total_ids}")
    print(f"成功匹配数量：{matched_count}")

    print(f"缺失图片数量：{missing_image_count}")
    print(f"未匹配PIC数量：{len(unmatched_pics)}")
    print(f"未引用图片数量：{len(unmatched_images)}")

    print(f"重复引用数量：{len(duplicate_references)}")
    print(f"数量不一致手册：{mismatch_manuals}")

    print(f"图文匹配率：{mapping_rate:.2f}%")

    print(f"\n输出目录：{OUTPUT_DIR}")

    print("\n生成文件：")
    print("1. image_text_mapping.jsonl")
    print("2. unmatched_pic.jsonl")
    print("3. unmatched_images.jsonl")
    print("4. duplicate_references.jsonl")
    print("5. mapping_report.json")

    print("\n进程结束。")


if __name__ == "__main__":
    main()
