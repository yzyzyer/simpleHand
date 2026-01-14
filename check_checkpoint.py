import torch
import os
import glob

# 设置你的模型目录
model_dir = "train_log/models_fastvit_ma36/"

# 获取所有 epoch 文件并按数字排序
files = glob.glob(os.path.join(model_dir, "epoch_*"))
# 简单的排序逻辑，提取文件名里的数字
files.sort(key=lambda x: int(x.split('epoch_')[-1].split('.')[0]) if 'epoch_' in x else 0)

print(f"找到 {len(files)} 个模型文件，开始倒序检查...")

for model_path in reversed(files):
    epoch_name = os.path.basename(model_path)
    try:
        ckpt = torch.load(model_path, map_location="cpu")
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        is_valid = True
        for k, v in state_dict.items():
            if torch.isnan(v).any() or torch.isinf(v).any():
                is_valid = False
                break

        if is_valid:
            print(f"✅ {epoch_name} 是健康的！可以使用这个进行评估。")
            break # 找到了最近的一个好模型，停止
        else:
            print(f"❌ {epoch_name} 已损坏 (NaN/Inf)")

    except Exception as e:
        print(f"⚠️ {epoch_name} 读取错误: {e}")