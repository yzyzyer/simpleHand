import os
import json
import glob

def split_dexycb_s0():
    # 你的本地处理后图片存放路径
    processed_dir = "./dexycb_processed"
    # JSON文件中要求的路径前缀
    prefix = "dexycb_processed/" 
    
    # 1. 获取目录下所有的 jpg 文件
    search_pattern = os.path.join(processed_dir, "*.jpg")
    all_files = glob.glob(search_pattern)
    
    if not all_files:
        print(f"未在 {processed_dir} 找到任何图片，请检查路径。")
        return

    # 2. 提取每个 subject 的所有独立序列 (Sequence) 用于后续排序
    # 字典结构: { '20200918-subject-06': set('20200918_115826', ...) }
    subject_sequences = {}
    
    for filepath in all_files:
        filename = os.path.basename(filepath)
        # 移除后缀并按 '_' 分割
        # 示例: 20200918-subject-06_20200918_115826_836212060125_000063
        # 分割后: ['20200918-subject-06', '20200918', '115826', '836212060125', '000063']
        parts = filename.replace('.jpg', '').split('_')
        
        if len(parts) >= 5:
            subject = parts[0]
            # 序列名在原始数据集中包含下划线，因此这里拼接回来
            sequence = f"{parts[1]}_{parts[2]}" 
            
            if subject not in subject_sequences:
                subject_sequences[subject] = set()
            subject_sequences[subject].add(sequence)

    # 3. 对每个 subject 的序列按字母排序，获取 0-99 的索引 (Sequence Index)
    sequence_to_index = {}
    for subject, seqs in subject_sequences.items():
        sorted_seqs = sorted(list(seqs))
        for idx, seq in enumerate(sorted_seqs):
            sequence_to_index[f"{subject}_{seq}"] = idx

    # 4. 根据 s0 规则将文件分配到 train 和 val 列表
    train_list = []
    val_list = []

    for filepath in all_files:
        filename = os.path.basename(filepath)
        parts = filename.replace('.jpg', '').split('_')
        
        if len(parts) >= 5:
            subject = parts[0]
            sequence = f"{parts[1]}_{parts[2]}"
            seq_key = f"{subject}_{sequence}"
            
            # 获取该图片所属序列在 0-99 中的索引
            seq_idx = sequence_to_index.get(seq_key, -1)
            
            if seq_idx != -1:
                # 拼接要求的输出格式 "dexycb_processed/xxx.jpg"
                output_path = f"{prefix}{filename}"
                
                # s0 划分核心逻辑
                # 序列索引尾数不为 4 的归入 train
                if seq_idx % 5 != 4:
                    train_list.append(output_path)
                # 序列索引尾数为 4 的归入 val (原代码中包含了 val 和 test，这里合并为 val)
                else:
                    val_list.append(output_path)

    # 对列表进行字典序排序，保证每次生成的 JSON 顺序一致
    train_list.sort()
    val_list.sort()

    # 5. 保存结果到 json 文件
    # with open('train.json', 'w', encoding='utf-8') as f:
    #     json.dump(train_list, f, indent=4)

    # with open('eval.json', 'w', encoding='utf-8') as f:
    #     json.dump(val_list, f, indent=4)

    print("S0 划分完成！")
    print(f"-> 训练集 (Train) 数量: {len(train_list)}")
    print(f"-> 验证集 (Val) 数量: {len(val_list)}")

if __name__ == "__main__":
    split_dexycb_s0()