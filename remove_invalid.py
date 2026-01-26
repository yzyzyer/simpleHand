import json
import re
import os

def clean_train_json(json_path, log_path):
    # 1. 读取 train.json
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"原始 train.json 图片数量: {len(data)}")

    # 2. 从 Log 中提取需要删除的路径
    if not os.path.exists(log_path):
        print(f"错误: 找不到文件 {log_path}")
        return
        
    invalid_samples = set()
    
    # 正则表达式解释:
    # 匹配 "Skipping invalid sample: " 和 " (no valid keypoints)" 中间的内容
    pattern = re.compile(r"Skipping invalid sample:\s+(.*?)\s+\(no valid keypoints\)")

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

    # 4. 保存回 train.json (或者保存为新文件以防万一)
    output_path = 'train_cleaned.json' # 为了安全，建议先存为新文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, indent=2)

    # 5. 打印统计结果
    print("-" * 30)
    print(f"删除操作完成！")
    print(f"共删除了: {removed_count} 张图片")
    print(f"剩余图片: {len(cleaned_data)} 张")
    print(f"新文件已保存为: {output_path}")
    print("-" * 30)

    # 如果你想直接覆盖原文件，请取消下面这行的注释
    # os.replace(output_path, json_path)

if __name__ == "__main__":
    # 确保文件名与你实际的文件名一致
    clean_train_json('train_cleaned.json', 'skipped_samples.log')