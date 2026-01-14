import json
import cv2
import os
from tqdm import tqdm

def is_valid_sample(img_path):
    """
    判断一个样本是否有效：
    - 能读取图像
    - 能读取对应 .json
    - uv 中至少有一个点落在图像范围内
    """

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # 2. 读取对应 json
    json_path = os.path.splitext(img_path)[0] + '.json'
    try:
        with open(json_path, 'r') as f:
            anno = json.load(f)
    except Exception:
        return False

    # 3. 检查 uv 字
    uv = anno['uv']
    valid_count = 0
    for pt in uv:
        if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
            continue
        x, y = pt
        if 0 <= x < w and 0 <= y < h:
            valid_count += 1
            break  # 只要有一个有效即可
    return valid_count > 0

def filter_json_list(json_file_path, output_file_path):
    with open(json_file_path, 'r') as f:
        img_paths = json.load(f)

    print(f"Processing {json_file_path} with {len(img_paths)} samples...")
    valid_paths = []
    invalid_paths = []

    for img_path in tqdm(img_paths, desc=f"Filtering {os.path.basename(json_file_path)}"):
        if is_valid_sample(img_path):
            valid_paths.append(img_path)
        else:
            invalid_paths.append(img_path)

    print(f"  Valid: {len(valid_paths)}, Invalid: {len(invalid_paths)}")

    # 保存过滤后的列表
    with open(output_file_path, 'w') as f:
        json.dump(valid_paths, f, indent=2)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", type=str, default="train.json")
    parser.add_argument("--eval_json", type=str, default="eval.json")
    args = parser.parse_args()

    filter_json_list(args.train_json, "train_filtered.json")
    filter_json_list(args.eval_json, "eval_filtered.json")

    print("✅ Filtering completed. Check *_filtered.json and *_invalid.json")