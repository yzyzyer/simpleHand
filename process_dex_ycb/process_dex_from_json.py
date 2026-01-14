import os
import json
import argparse
import numpy as np
import cv2
import torch
import shutil
import yaml
from tqdm import tqdm
from manopth.manolayer import ManoLayer
# 这里的 load_intrinsics 和 load_subject_betas 需要保留你原来的定义
# MANOHand 类也保留原来的定义
class MANOHand:
    def __init__(self, mano_path, side_):
        self.layer = ManoLayer(
            flat_hand_mean=False,
            side=side_,
            mano_root=os.path.dirname(mano_path),
            ncomps=45,
            use_pca=True,
        )
mano_right = "../../AGRoL-hand/models/MANO_RIGHT.pkl"
mano_left = "../../AGRoL-hand/models/MANO_LEFT.pkl"

def load_intrinsics(dexycb_root, serial):
    """
    Load intrinsics with UnsafeLoader to handle python/tuple tags
    """
    filename = f"{serial}_640x480.yml"
    calib_path = os.path.join(dexycb_root, 'calibration', 'intrinsics', filename)
    if not os.path.exists(calib_path):
        print(f"Warning: Intrinsics not found at {calib_path}")
        return None
    with open(calib_path, 'r') as f:
        # CRITICAL FIX: Use UnsafeLoader
        calib = yaml.load(f, Loader=yaml.UnsafeLoader)
    
    if 'color' in calib:
        c = calib['color']
        fx, fy = c['fx'], c['fy']
        cx, cy = c['ppx'], c['ppy']
        K = np.eye(3, dtype=np.float32)
        K[0, 0] = fx
        K[1, 1] = fy
        K[0, 2] = cx
        K[1, 2] = cy
    else:
        return None
        
    return K

def load_subject_betas(dexycb_root, calib_id):
    mano_yml_path = os.path.join(dexycb_root, 'calibration', calib_id, 'mano.yml')
    if not os.path.exists(mano_yml_path):
        print(f"Warning: MANO calibration not found at {mano_yml_path}")
        return np.zeros(10, dtype=np.float32)
    
    with open(mano_yml_path, 'r') as f:
        data = yaml.load(f, Loader=yaml.UnsafeLoader)
    if 'betas' in data: return np.array(data['betas'], dtype=np.float32)
    return np.zeros(10, dtype=np.float32)


def process_single_sample(dexycb_root, output_dir, json_filename):
    """
    只处理单个指定的 JSON 文件名对应的 DexYCB 帧
    """
    clean_filename = os.path.basename(json_filename) 
    name_no_ext = os.path.splitext(clean_filename)[0]
    parts = name_no_ext.split('_')
    
    if len(parts) != 5:
        print(f"Error: Filename format incorrect: {json_filename}")
        return

    subject = parts[0]                  # 20200813-subject-02
    seq = f"{parts[1]}_{parts[2]}"      # 20200813_152926
    cam_serial = parts[3]               # 932122060857
    frame_id = parts[4]                 # 000029

    # 2. 构建基础路径
    seq_path = os.path.join(dexycb_root, subject, seq)
    cam_path = os.path.join(seq_path, cam_serial)
    
    # 3. 加载 Meta 数据 (为了获取 Betas 的 ID)
    meta_yml_path = os.path.join(seq_path, 'meta.yml')
    if not os.path.exists(meta_yml_path):
        print(f"Meta not found: {meta_yml_path}")
        return

    with open(meta_yml_path, 'r') as f:
        meta_data = yaml.load(f, Loader=yaml.UnsafeLoader)

    side = meta_data['mano_sides'][0]
    # 4. 加载 Betas (体型数据)
    # 注意: meta_data['mano_calib'] 通常是一个列表，取第一个
    beta_calib_id = 'mano_' + meta_data['mano_calib'][0]
    betas = load_subject_betas(dexycb_root, beta_calib_id)
    th_betas = torch.tensor(betas, dtype=torch.float32)
    
    # 调整 betas 维度 [1, 10]
    if th_betas.dim() == 1: th_betas = th_betas.unsqueeze(0)
    
    # 5. 加载内参 (Intrinsics)
    K = load_intrinsics(dexycb_root, cam_serial)
    if K is None:
        print(f"Intrinsics not found for cam {cam_serial}")
        return

    # 6. 加载具体的 Label 数据 (.npz) 和 图片
    label_filename = f"labels_{frame_id}.npz"
    img_filename = f"color_{frame_id}.jpg"
    
    labels_src = os.path.join(cam_path, label_filename)
    img_src = os.path.join(cam_path, img_filename)

    if not os.path.exists(labels_src):
        print(f"Label file not found: {labels_src}")
        return
    
    # 7. 读取数据并计算 MANO
    data = np.load(labels_src)
    pose_m = data['pose_m'] # MANO pose
    global_rot = pose_m[:, 0:3]
    # 读取 2D/3D GT (用于保存)
    xyz = np.squeeze(data['joint_3d'])
    uv = np.squeeze(data['joint_2d'])
    pose = torch.from_numpy(pose_m)
    if side == 'right':
        mano_model = MANOHand(mano_right, side_='right')
    else:
        mano_model = MANOHand(mano_left, side_='left')
    mano_layer = mano_model.layer
        
    vert, joints = mano_layer(pose[:, 0:48], th_betas, pose[:, 48:51])
    vert = vert.view(778, 3).numpy()
    joints = joints.view(21, 3).numpy()

    vert /= 1000 # mm to meter
    joints /= 1000
    
    # trans = xyz[0] - joints[0]

    # vert[:] += trans
    # joints[:] += trans
    
    

    # 8. 保存结果
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    base_name_no_ext = os.path.splitext(clean_filename)[0]
    json_dst_name = base_name_no_ext + ".json"
    
    # 拼接最终路径： ./dexycb_processed_v2/20200928... .json
    json_dst_path = os.path.join(output_dir, json_dst_name)
    # --- 修复结束 ---
    
    ann = {
        "xyz": xyz.tolist(),
        "uv": uv.tolist(),
        "K": K.tolist(),
        "vertices": vert.tolist(),
        "joints": joints.tolist(),
        "global_rot": global_rot.tolist(),
        "hand_type": "right", 
        "image_path": base_name_no_ext + ".jpg" # 记录对应的图片名
    }

    with open(json_dst_path, 'w') as f:
        json.dump(ann, f)
    
    
    print(f"Saved: {json_dst_path}")

# ----------------------------------------
# 主程序调用部分
# ----------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dexycb_root", type=str, default="../../AGRoL-hand/dexycb")
    parser.add_argument("--output_dir", type=str, default="./dexycb_processed_v2")
    args = parser.parse_args()

    print("Loading MANO model...")
    
    
    # 读取你那个包含文件名的列表 json
    json_list_path = "../train.json" # 请确保路径正确
    
    print(f"Loading list from {json_list_path}...")
    with open(json_list_path, 'r') as f:
        json_list = json.load(f)
    
    # 使用 tqdm 显示进度
    for json_file in tqdm(json_list, desc="Processing files"):
        process_single_sample(
            dexycb_root=args.dexycb_root,
            output_dir=args.output_dir,
            json_filename=json_file  # 重点：这里传入具体的文件名
        )