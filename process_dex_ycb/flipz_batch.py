import json
import os
import argparse
import glob
from tqdm import tqdm # 如果没有 tqdm，可以 pip install tqdm 或者去掉这个库
import numpy as np

def process_file(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)

        vertices = np.array(data['vertices'])  # 假设 vertices 是一个 list of lists [[x,y,z], ...]
        vertices[:, 1] *= -1  # 如果需要翻转 X 坐标
        vertices[:, 2] *= -1  # 翻转 Z 坐标
        
        data['vertices'] = vertices.tolist()
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2) # 为了节省空间，去掉了 indent


def main():
    input_dir = "../dexycb_processed"
    
    # 获取所有json文件
    json_files = glob.glob(os.path.join(input_dir, "*.json"))
    print(f"Found {len(json_files)} JSON files in {input_dir}")

    # 使用 tqdm 显示进度条
    for json_file in tqdm(json_files):
        process_file(json_file)

if __name__ == "__main__":
    main()