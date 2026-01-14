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
# ----------------------------
# MANO Model Wrapper
# ----------------------------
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
mano_model_right = MANOHand(mano_right, side_='right')
mano_model_left = MANOHand(mano_left, side_='left')

# ----------------------------
# Helpers
# ----------------------------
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

# ----------------------------
# Main Processing
# ----------------------------
def preprocess_dexycb(dexycb_root, output_dir, mano_model=None):
    os.makedirs(output_dir, exist_ok=True)
    
    subjects = sorted([d for d in os.listdir(dexycb_root) if d.startswith('2020')
                       and os.path.isdir(os.path.join(dexycb_root, d))])
    print(f"Found {len(subjects)} subjects.")

    global_frame_id = 0

    for subject in tqdm(subjects, desc="Subjects:"):
        subject_path = os.path.join(dexycb_root, subject)
        
        # We iterate over sequences
        seqs = sorted(os.listdir(subject_path))
        
        for seq in tqdm(seqs, desc="Sequences:"):
            seq_path = os.path.join(subject_path, seq)
            if not os.path.isdir(seq_path): continue
            
            # 1. Load Meta
            meta_yml_path = os.path.join(seq_path, 'meta.yml')
            if not os.path.exists(meta_yml_path): continue
            
            with open(meta_yml_path, 'r') as f: 
                meta_data = yaml.load(f, Loader=yaml.UnsafeLoader)
            
            if 'serials' not in meta_data: continue

            # 2. Load Betas
            side = meta_data['mano_sides'][0]
            beta_dir = 'mano_'+ meta_data['mano_calib'][0]
            betas = load_subject_betas(dexycb_root, beta_dir)
            

            valid_cameras = [str(s) for s in meta_data['serials']]

            for cam_serial in valid_cameras:
                cam_path = os.path.join(seq_path, cam_serial)
                if not os.path.isdir(cam_path): continue
                
                # Load Intrinsics
                K = load_intrinsics(dexycb_root, cam_serial)
                if K is None: 
                    print(f"Skipping {cam_serial}: No Intrinsics")
                    continue

                # List files
                all_files = os.listdir(cam_path)
                label_files = [f for f in all_files if f.startswith('labels_') and f.endswith('.npz')]
                label_files.sort()
                
                # Inner loop progress bar
                for label_file in label_files:
                    
                    frame_id_str = label_file.replace('labels_', '').replace('.npz', '')
                    img_filename = f"color_{frame_id_str}.jpg"
                    
                    img_src = os.path.join(cam_path, img_filename)
                    labels_src = os.path.join(cam_path, label_file)
                    
                    if not os.path.exists(img_src):
                        print(f"Warning: Image not found at {img_src}")
                        continue

                    data = np.load(labels_src)
                    pose_m = data['pose_m']
                    pose = torch.from_numpy(pose_m)
                    joint_3d = np.squeeze(data['joint_3d'])
                    joint_2d = np.squeeze(data['joint_2d'])
                    
                    th_betas = torch.tensor(betas, dtype=torch.float32)

                    if th_betas.dim() == 1 and th_betas.shape[0] == 10:
                        th_betas = th_betas.unsqueeze(0) # 变成 [1, 10]
                    elif th_betas.dim() == 0: # 如果是标量 (0,)，这通常是数据读取错误
                         th_betas = torch.zeros(1, 10, dtype=torch.float32)
                    
                    # 3. 这里的 pose 维度可能是 [1, 51] 或者 [51]
                    # 我们需要确保 pose 也是 batch 形式 [1, 48] 和 [1, 3]
                    if pose.dim() == 1:
                        pose = pose.unsqueeze(0) # 变成 [1, 51] (或类似)

                    # --- Calculate Trans ---
                    if side == 'right':
                        mano_model = mano_model_right
                    else:
                        mano_model = mano_model_left

                    mano_layer = mano_model.layer
                    vert, joints = mano_layer(pose[:, 0:48], th_betas, pose[:, 48:51])
                    
                    vert = vert.view(778, 3).numpy()
                    joints = joints.view(21, 3).numpy()

                    vert /= 1000 # mm to meter
                    joints /= 1000

                    # Projection
                    xyz = joint_3d
                    uv = joint_2d

                    # Save
                    prefix = f"{subject}_{seq}_{cam_serial}_{frame_id_str}"
                    img_dst = os.path.join(output_dir, f"{prefix}.jpg")
                    json_dst = os.path.join(output_dir, f"{prefix}.json")

                    #shutil.copyfile(img_src, img_dst)
                    #复制图像文件
                    hand_type = 1 if side == 'right' else 0

                    ann = {
                        "xyz": xyz.tolist(),
                        "uv": uv.tolist(),
                        "K": K.tolist(),
                        "vertices": vert.tolist(),
                        "hand_type": hand_type,
                        "image_path": f"{prefix}.jpg"
                    }
                    with open(json_dst, 'w') as f:
                        json.dump(ann, f)

                    global_frame_id += 1

    print(f"Processed {global_frame_id} frames.")

if __name__ == "__main__":
    
    dexycb_root = "../../AGRoL-hand/dexycb"
    output_dir = "../dexycb_processed"

    preprocess_dexycb(
        dexycb_root=dexycb_root,
        output_dir=output_dir
    )


