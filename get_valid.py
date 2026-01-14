import json
import os
from tqdm import tqdm  # 用于显示进度条，如果没有安装请运行 pip install tqdm

def filter_dexycb_data(input_file, output_file, data_root='.'):
    """
    Args:
        input_file: 原始的 train.json 路径
        output_file: 过滤后保存的 json 路径
        data_root: 图片/JSON 文件所在的根目录 (如果脚本和 dexycb_processed 同级，则为 './')
    """
    
    # 1. 读取原始 train.json
    print(f"正在读取 {input_file} ...")
    try:
        with open(input_file, 'r') as f:
            data_list = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {input_file}")
        return

    filtered_list = []
    removed_count = 0
    missing_files_count = 0

    print(f"开始处理 {len(data_list)} 条数据...")

    # 2. 遍历列表，使用 tqdm 显示进度
    for img_path_str in tqdm(data_list):
        
        # 将后缀 .jpg 替换为 .json
        # 注意：这里假设后缀一定是小写的 .jpg，如果是混合大小写建议用 os.path.splitext
        json_path_str = img_path_str.replace('.jpg', '.json')
        full_json_path = os.path.join(data_root, json_path_str)

        # 3. 检查对应的 JSON 文件是否存在
        if not os.path.exists(full_json_path):
            # print(f"警告: 找不到对应的 JSON 文件: {full_json_path}")
            missing_files_count += 1
            continue

        # 4. 读取具体的 JSON 内容
        try:
            with open(full_json_path, 'r') as f:
                meta_data = json.load(f)

            hand_type = meta_data.get('hand_type')
            
            if hand_type == 0:
                removed_count += 1
            else:
                filtered_list.append(img_path_str)
                
        except json.JSONDecodeError:
            print(f"错误: 无法解析 JSON 文件: {full_json_path}")
            missing_files_count += 1

    # 6. 保存新的列表
    print("-" * 30)
    print(f"处理完成。")
    print(f"原始数量: {len(data_list)}")
    print(f"移除数量 (hand_type==0): {removed_count}")
    print(f"缺失/错误文件数: {missing_files_count}")
    print(f"剩余数量: {len(filtered_list)}")
    
    with open(output_file, 'w') as f:
        json.dump(filtered_list, f, indent=2) # indent=2 让输出更美观
    
    print(f"已保存至: {output_file}")

if __name__ == "__main__":
    # 配置区
    INPUT_JSON = 'train.json'          # 你的输入文件
    OUTPUT_JSON = 'train_filtered.json' # 你的输出文件
    DATA_ROOT = './'                    # 数据根目录，根据你的实际文件位置修改
    
    filter_dexycb_data(INPUT_JSON, OUTPUT_JSON, DATA_ROOT)