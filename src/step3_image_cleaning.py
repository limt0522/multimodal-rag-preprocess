# -*- coding: utf-8 -*-
"""
Step 3：图片数据清洗与元数据提取

输入：
    项目根目录/data/raw/images/

输出：
    项目根目录/processed/step3/
        image_metadata.jsonl       所有可读取图片的元数据
        invalid_images.jsonl       无法读取或损坏的图片
        duplicate_images.jsonl     SHA-256 完全重复图片记录
        image_cleaning_report.json 汇总统计

注意：
    1. 本程序只检查和记录，不会删除、移动或修改原始图片。
    2. image_id 暂以图片文件名（不含扩展名）作为候选ID。
       后续需要与 TXT 中的 <PIC> 标记及原始图片ID规则核对。
"""

from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
import hashlib
import json
import mimetypes
import sys

try:
    from PIL import Image, ImageStat
except ImportError:
    print("缺少 Pillow 图像处理库，请在 PyCharm 终端执行：")
    print("    pip install Pillow")
    sys.exit(1)


# -------------------- 1. 路径配置 --------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images"
OUTPUT_DIR = PROJECT_ROOT / "processed" / "step3"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".gif",
    ".tif", ".tiff", ".webp"
}

# 低于该尺寸时标记为“尺寸偏小”，但不直接判定为无效
MIN_WIDTH = 32
MIN_HEIGHT = 32


# -------------------- 2. 辅助函数 --------------------

def sha256_file(path, chunk_size=1024 * 1024):
    """分块计算文件 SHA-256，用于识别字节完全相同的图片。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def make_relative_path(path):
    """生成相对于项目根目录的路径，便于跨机器复现。"""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def inspect_image(path):
    """
    检查图片是否可读取，并提取基本属性。
    verify() 检查文件结构；重新打开后读取尺寸和模式。
    """
    result = {
        "file_name": path.name,
        "relative_path": make_relative_path(path),
        "image_id": path.stem,
        "extension": path.suffix.lower(),
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "status": "valid",
        "warnings": []
    }

    with Image.open(path) as img:
        detected_format = img.format
        result["format"] = detected_format
        result["width"] = img.width
        result["height"] = img.height
        result["mode"] = img.mode
        result["frame_count"] = getattr(img, "n_frames", 1)

        # 检查文件结构是否完整
        img.verify()

    # verify 后需要重新打开，才能读取像素统计信息
    with Image.open(path) as img:
        img.seek(0)
        rgb = img.convert("RGB")
        stat = ImageStat.Stat(rgb)
        result["mean_rgb"] = [round(x, 2) for x in stat.mean]
        result["stddev_rgb"] = [round(x, 2) for x in stat.stddev]

        # 仅提示可能的空白/近似纯色图片，不自动删除
        if max(result["stddev_rgb"]) < 1.0:
            result["warnings"].append("可能是纯色或近似空白图片，请人工复核")

    if result["width"] < MIN_WIDTH or result["height"] < MIN_HEIGHT:
        result["warnings"].append(
            f"图片尺寸偏小（小于 {MIN_WIDTH}x{MIN_HEIGHT}），请人工复核"
        )

    guessed_mime, _ = mimetypes.guess_type(path.name)
    result["mime_type"] = guessed_mime

    expected_ext = {
        "JPEG": {".jpg", ".jpeg"},
        "PNG": {".png"},
        "BMP": {".bmp"},
        "GIF": {".gif"},
        "TIFF": {".tif", ".tiff"},
        "WEBP": {".webp"}
    }
    if detected_format and detected_format in expected_ext:
        if path.suffix.lower() not in expected_ext[detected_format]:
            result["warnings"].append(
                f"扩展名与实际格式不一致：扩展名={path.suffix}，实际格式={detected_format}"
            )

    return result


def write_jsonl(path, records):
    """逐条写入 JSON Lines，避免一次性构造超大 JSON 数组。"""
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# -------------------- 3. 主流程 --------------------

def main():
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"图片目录不存在：{IMAGE_DIR}\n"
            "请确认图片放在项目根目录/data/raw/images/中。"
        )

    all_files = sorted(
        p for p in IMAGE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not all_files:
        raise FileNotFoundError(
            f"没有在目录中找到支持的图片文件：{IMAGE_DIR}"
        )

    metadata_records = []
    invalid_records = []
    hash_to_files = defaultdict(list)
    format_counter = Counter()
    extension_counter = Counter()
    warning_count = 0

    for index, path in enumerate(all_files, 1):
        try:
            record = inspect_image(path)
            metadata_records.append(record)
            hash_to_files[record["sha256"]].append(record["relative_path"])
            format_counter[record.get("format", "UNKNOWN")] += 1
            extension_counter[record["extension"]] += 1
            warning_count += len(record["warnings"])

            if record["warnings"]:
                print(
                    f"[提示] {index}/{len(all_files)} {path.name}："
                    + "；".join(record["warnings"])
                )
            else:
                print(f"[正常] {index}/{len(all_files)} {path.name}")

        except Exception as exc:
            invalid_records.append({
                "file_name": path.name,
                "relative_path": make_relative_path(path),
                "image_id": path.stem,
                "extension": path.suffix.lower(),
                "status": "invalid",
                "error": f"{type(exc).__name__}: {exc}"
            })
            print(f"[无效] {index}/{len(all_files)} {path.name}：{exc}")

    # 仅按文件字节内容完全相同判定重复，不将“视觉相似”误判为重复
    duplicate_records = []
    for file_hash, paths in hash_to_files.items():
        if len(paths) > 1:
            duplicate_records.append({
                "sha256": file_hash,
                "count": len(paths),
                "files": paths,
                "duplicate_type": "byte_identical"
            })

    write_jsonl(OUTPUT_DIR / "image_metadata.jsonl", metadata_records)
    write_jsonl(OUTPUT_DIR / "invalid_images.jsonl", invalid_records)
    write_jsonl(OUTPUT_DIR / "duplicate_images.jsonl", duplicate_records)

    valid_count = len(metadata_records)
    invalid_count = len(invalid_records)
    duplicate_group_count = len(duplicate_records)
    duplicate_file_count = sum(x["count"] for x in duplicate_records)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_directory": str(IMAGE_DIR),
        "output_directory": str(OUTPUT_DIR),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "total_image_files_scanned": len(all_files),
        "valid_image_count": valid_count,
        "invalid_image_count": invalid_count,
        "warning_image_count": sum(1 for x in metadata_records if x["warnings"]),
        "warning_item_count": warning_count,
        "exact_duplicate_group_count": duplicate_group_count,
        "files_in_exact_duplicate_groups": duplicate_file_count,
        "format_distribution": dict(format_counter),
        "extension_distribution": dict(extension_counter),
        "image_id_rule": "候选 image_id = 文件名（不含扩展名）；需要后续与原始 PIC ID 规则核对。",
        "duplicate_rule": "SHA-256 完全一致才判定为重复；视觉相似图片不在本步骤自动判重。",
        "safety_note": "本程序不会删除、移动或修改任何原始图片。",
    }

    (OUTPUT_DIR / "image_cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("Step 3: Image Cleaning Finished")
    print("=" * 65)
    print(f"扫描图片总数：{len(all_files)}")
    print(f"可正常读取：{valid_count}")
    print(f"无效/损坏图片：{invalid_count}")
    print(f"含警告图片：{report['warning_image_count']}")
    print(f"完全重复图片组：{duplicate_group_count}")
    print(f"重复组涉及文件数：{duplicate_file_count}")
    print(f"格式分布：{dict(format_counter)}")
    print(f"输出目录：{OUTPUT_DIR}")
    print("元数据：image_metadata.jsonl")
    print("无效图片：invalid_images.jsonl")
    print("重复记录：duplicate_images.jsonl")
    print("统计报告：image_cleaning_report.json")
    print("\n注意：候选 image_id 尚需与文本中的 <PIC> 标记进行精确映射。")


if __name__ == "__main__":
    main()
