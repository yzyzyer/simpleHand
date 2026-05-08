import json
import re
import os

def clean_train_json(json_path, log_path):
    # 1. 读取 train.json
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"原始 json 图片数量: {len(data)}")

    # 2. 从 Log 中提取需要删除的路径
    if not os.path.exists(log_path):
        print(f"错误: 找不到文件 {log_path}")
        return
        
    invalid_samples = set()
    
    # 匹配日志中的图片路径，格式与 train.json 一致:
    # 2026-04-01 22:09:24,965 - WARNING - dexycb_processed/..._000000.jpg
    pattern = re.compile(
        r"-\s+warning\s+-\s+(dexycb_processed/[\w\-]+\.jpg)",
        re.IGNORECASE,
    )

    with open(log_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)

            if match:
                # group(1) 是图片路径
                invalid_samples.add(match.group(1).strip())
    
    print(f"从 Log 中提取到的无效图片数量: {len(invalid_samples)}")
    # 3. 执行删除操作
    # 只有当图片不在 invalid_samples 集合中时才保留
    cleaned_data = [img for img in data if img not in invalid_samples]
    
    removed_count = len(data) - len(cleaned_data)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2)

    # 5. 打印统计结果
    print("-" * 30)
    print(f"删除操作完成！")
    print(f"共删除了: {removed_count} 张图片")
    print(f"剩余图片: {len(cleaned_data)} 张")
    print(f"新文件已保存为: {json_path}")
    print("-" * 30)

    # 如果你想直接覆盖原文件，请取消下面这行的注释
    # os.replace(output_path, json_path)

if __name__ == "__main__":
    # 确保文件名与你实际的文件名一致
    clean_train_json('train.json', 'skipped_samples.log')