import os
import json
import argparse

def get_json_filenames_as_jpg(root_dir, output_file, prefix=""):

    jpg_paths = []

    for filename in os.listdir(root_dir):
        if filename.endswith('.json'):
            # 去掉 .json 后缀，加上 .jpg
            base_name = os.path.splitext(filename)[0]
            jpg_name = base_name + '.jpg'
            full_path = os.path.join(prefix, jpg_name) # 统一使用正斜杠
            jpg_paths.append(full_path)

    # 写入 JSON 文件（格式化为每行一个字符串的数组）
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(jpg_paths, f, indent=2)

    print(f"✅ 已写入 {len(jpg_paths)} 个条目到 {output_file}")

if __name__ == "__main__":
    input_dir = "./dexycb_processed_v2"
    output_json = "./eval_3d_joint.json"
    prefix = ""  # 如果需要前缀路径，可以在这里设置

    get_json_filenames_as_jpg(input_dir, output_json, prefix)