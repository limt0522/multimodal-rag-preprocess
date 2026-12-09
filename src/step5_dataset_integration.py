# -*- coding: utf-8 -*-
"""
Step 5A: 检查 Step 2、Step 3、Step 4 的数据结构
目的：为下一步数据集集成确认字段名称和数据关联方式
"""

import json
from pathlib import Path

# =========================
# 1. 项目路径
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "processed"

FILES_TO_CHECK = {
    "文本清洗数据": PROCESSED_DIR / "step2" / "cleaned_manual.jsonl",
    "图片元数据": PROCESSED_DIR / "step3" / "image_metadata.jsonl",
    "图文映射数据": PROCESSED_DIR / "step4" / "image_text_mapping.jsonl",
}


# =========================
# 2. 读取 JSONL 文件
# =========================
def read_jsonl(file_path):
    """逐行读取 JSONL 文件"""
    records = []

    if not file_path.exists():
        print(f"文件不存在：{file_path}")
        return records

    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"解析错误：第 {line_number} 行")
                print(f"错误信息：{e}")

    return records


# =========================
# 3. 控制样例输出长度
# =========================
def shorten(value, max_length=300):
    """避免长文本全部打印到控制台"""
    text = str(value)

    if len(text) > max_length:
        return text[:max_length] + "...（内容截断）"

    return text


# =========================
# 4. 检查单个数据文件
# =========================
def inspect_file(name, file_path):
    print("\n" + "=" * 70)
    print(f"数据类别：{name}")
    print(f"文件路径：{file_path}")
    print("=" * 70)

    records = read_jsonl(file_path)

    print(f"记录数量：{len(records)}")

    if not records:
        print("没有读取到记录，请检查文件路径或文件内容。")
        return {
            "name": name,
            "path": str(file_path),
            "count": 0,
            "keys": [],
            "sample": None
        }

    # 查看第一条记录的字段
    first_record = records[0]

    if isinstance(first_record, dict):
        print("\n字段名称：")
        for key in first_record.keys():
            print(f"  - {key}")
    else:
        print(f"数据类型：{type(first_record)}")

    # 输出第一条样例
    print("\n第一条记录样例：")
    sample_text = json.dumps(
        first_record,
        ensure_ascii=False,
        indent=2
    )
    print(shorten(sample_text, 1500))

    # 输出第二条样例（如果存在）
    if len(records) >= 2:
        print("\n第二条记录样例：")
        sample_text_2 = json.dumps(
            records[1],
            ensure_ascii=False,
            indent=2
        )
        print(shorten(sample_text_2, 800))

    return {
        "name": name,
        "path": str(file_path),
        "count": len(records),
        "keys": list(first_record.keys())
            if isinstance(first_record, dict) else [],
        "sample": first_record
    }


# =========================
# 5. 主程序
# =========================
def main():
    print("=" * 70)
    print("Step 5A: 数据集集成前结构检查")
    print("=" * 70)

    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"数据目录：{PROCESSED_DIR}")

    results = []

    for name, file_path in FILES_TO_CHECK.items():
        result = inspect_file(name, file_path)
        results.append(result)

    # 保存检查结果
    report_dir = PROJECT_ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "step5_schema_inspection.json"

    report_data = []

    for result in results:
        report_data.append({
            "name": result["name"],
            "path": result["path"],
            "count": result["count"],
            "keys": result["keys"],
            "sample": result["sample"]
        })

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            report_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 70)
    print("Step 5A 检查完成")
    print("=" * 70)
    print(f"检查报告：{report_path}")
    print("请根据控制台输出确认三类数据的字段结构。")


if __name__ == "__main__":
    main()
