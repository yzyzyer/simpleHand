import torch

# 1. 指向你的 best 文件路径
best_model_path = "train_log/models_fastvit_ma36/best" 

# 2. 加载 checkpoint (使用 cpu 以便在任何环境下运行)
checkpoint = torch.load(best_model_path, map_location="cpu")

# 3. 查看字典里所有的键
print("Checkpoint 包含的键:", checkpoint.keys())

# 4. 尝试寻找 epoch 信息
if 'epoch' in checkpoint:
    print(f"--- 找到啦！这个 Best 模型对应的是第 {checkpoint['epoch']} 个 Epoch ---")
else:
    print("字典中没有直接名为 'epoch' 的键。")
    # 有些框架会把元数据存在 'meta' 或 'info' 键下面
    # 如果没找到，建议打印 checkpoint.keys() 看看有没有类似的字段

print(f"模型的最佳验证损失: {checkpoint['best_loss']}")  # 假设 'state_dict' 是模型参数的键