import json
import os
import cv2
import pickle
import numpy as np
from tqdm import tqdm
import albumentations as A
from typing import List, Dict
from itertools import cycle
from cfg import _CONFIG
from torch.utils.data import Dataset, DataLoader, RandomSampler
from transforms import GetRandomScaleRotation, MeshAffine, RandomHorizontalFlip, \
            get_points_center_scale, RandomChannelNoise, BBoxCenterJitter, MeshPerspectiveTransform
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import logging
from kp_preprocess import projectPoints, get_2d3d_perspective_transform, trans2d_perspective, get_points_bbox

logging.basicConfig(
    filename='skipped_samples.log',
    filemode='a',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.WARNING
)

logger = logging.getLogger(__name__)

DATA_CFG = _CONFIG["DATA"]
IMAGE_SHAPE: List = DATA_CFG["IMAGE_SHAPE"][:2]
NORMALIZE_3D_GT = DATA_CFG['NORMALIZE_3D_GT']
AUG_CFG: Dict = DATA_CFG["AUG"]
ROOT_INDEX = DATA_CFG['ROOT_INDEX']

# with open(DATA_CFG['JSON_DIR']) as f:
#     all_image_info = json.load(f)
# all_info = []
# for image_path in tqdm(all_image_info):
#     info = read_info(image_path)
#     info['image_path'] = image_path
#     all_info.append(info)
with open(DATA_CFG['JSON_DIR']) as f:
    all_image_paths = json.load(f)

class HandDataset(Dataset):
    def __init__(self, image_paths):
        super().__init__()

        self.init_aug_funcs()
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def init_aug_funcs(self):
        self.random_channel_noise = RandomChannelNoise(**AUG_CFG['RandomChannelNoise'])
        self.random_bright = A.RandomBrightnessContrast(**AUG_CFG["RandomBrightnessContrastMap"])            
        self.random_flip = RandomHorizontalFlip(**AUG_CFG["RandomHorizontalFlip"])
        self.bbox_center_jitter = BBoxCenterJitter(**AUG_CFG["BBoxCenterJitter"])
        self.get_random_scale_rotation = GetRandomScaleRotation(**AUG_CFG["GetRandomScaleRotation"])
        self.mesh_affine = MeshAffine(IMAGE_SHAPE[0])
        self.mesh_perspective_trans = MeshPerspectiveTransform(IMAGE_SHAPE[0])
        
        self.root_index = ROOT_INDEX

    def read_image(self, img_path):
        img = cv2.imread(img_path)
        return img
    
    def read_info(self, img_path):
        info_path = img_path.replace('.jpg', '.json')
        with open(info_path) as f:
            info = json.load(f)
        return info
    
    def __getitem__(self, index):
        scale_factor = np.random.uniform(1.2, 1.8)
        rot_factor = np.random.uniform(0, 2)
        cur_image_path = self.image_paths[index]

        data_info = self.read_info(cur_image_path)
        #data_info['image_path'] = cur_image_path
        img = self.read_image(cur_image_path)
        # keypoints2d = np.array(data_info['uv'], dtype=np.float32)
        keypoints3d = np.array(data_info['xyz'], dtype=np.float32)
        K = np.array(data_info['K'], dtype=np.float32)
        
        proj_points = (K @ keypoints3d.T).T
        keypoints2d = proj_points[:, :2] / (proj_points[:, 2:] + 1e-7)
        
        vertices = np.array(data_info['vertices']).astype('float32')

        bbox = get_points_bbox(keypoints2d) # [min_x, min_y, max_x, max_y]
        center = ((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2)
        scale = np.array([(bbox[2]-bbox[0])*scale_factor, (bbox[3]-bbox[1])*scale_factor], dtype=np.float32)
        res = 224
        rot = rot_factor * np.pi
        new_K, M_2d, M_3d = get_2d3d_perspective_transform(K, center, scale, rot, res=res)
        img = cv2.warpPerspective(img, M_2d, dsize=(res, res))
        new_xyz = (M_3d @ keypoints3d.T).T
        new_vertices = (M_3d @ vertices.T).T
        keypoints2d = trans2d_perspective(keypoints2d, M_2d)

        h, w = img.shape[:2]
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


        uv_norm = keypoints2d.copy()
        uv_norm[:, 0] /= w
        uv_norm[:, 1] /= h

        coord_valid = (uv_norm > 0).astype("float32") * (uv_norm < 1).astype("float32") # Nx2x21x2
        coord_valid = coord_valid[:, 0] * coord_valid[:, 1]

        valid_points = [keypoints2d[i] for i in range(len(keypoints2d)) if coord_valid[i]==1]
        if len(valid_points) == 0:
            logger.warning(f"{cur_image_path}")
            return self.__getitem__((index + 1) % len(self.image_paths))
        
        points = np.array(valid_points)
        min_coord = points.min(axis=0)
        max_coord = points.max(axis=0)
        center = (max_coord + min_coord)/2
        scale = max_coord - min_coord
             
        results = {
            "img": img,
            "keypoints2d": keypoints2d,
            "keypoints3d": new_xyz,
            "vertices": new_vertices,
            
            "center": center,
            "scale": scale,
            "K": new_K,
        }
        
        # 1. Crop and Rot
        results = self.bbox_center_jitter(results)
        results = self.get_random_scale_rotation(results)
        results = self.mesh_affine(results)
        #results = self.mesh_perspective_trans(results)

        # 2. 3D KP Root Relative
        root_point = results['keypoints3d'][self.root_index].copy()
        results['keypoints3d'] = results['keypoints3d'] - root_point[None, :]
        results['vertices'] = results['vertices'] - root_point[None, :]
        
        hand_img_len = max(results['img'].shape[0], results['img'].shape[1])
        root_depth = root_point[2]

        hand_world_len = 0.2
        fx = results['K'][0][0]
        fy = results['K'][1][1]
        camare_relative_k = np.sqrt(fx * fy * (hand_world_len**2) / (hand_img_len**2))
        gamma = root_depth / camare_relative_k
        # 3. Random Flip 
        # results = self.random_flip(results)
        # 4. Image aug
        results = self.random_channel_noise(results)
        results['img'] = self.random_bright(image=results['img'])['image']

        trans_uv = results["keypoints2d"]
        trans_uv[:, 0] /= results['img'].shape[1]
        trans_uv[:, 1] /= results['img'].shape[0]

        trans_coord_valid = (trans_uv > 0).astype("float32") * (trans_uv < 1).astype("float32") # Nx2x21x2
        trans_coord_valid = trans_coord_valid[:, 0] * trans_coord_valid[:, 1]
        trans_coord_valid *= coord_valid

        xyz = results["keypoints3d"]
        if NORMALIZE_3D_GT:
            # 使用手腕(0)到中指根部(9)的距离作为归一化因子
            joints_bone_len = np.sqrt(((xyz[0:1] - xyz[9:10])**2).sum(axis=-1, keepdims=True) + 1e-8)
            xyz = xyz  / joints_bone_len
        
        xyz_valid = 1

        if trans_coord_valid[9] == 0 and trans_coord_valid[0] == 0:
            xyz_valid = 0

        img = results['img']

        # # ------------------ 添加归一化 ------------------
        # img = img.astype(np.float32) / 255.0        # 基本归一化到 [0,1]
        # mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        # std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        # img = (img - mean) / std
        # # ------------------------------------------------

        img = np.transpose(img, (2,0,1))
        data = {
            "img": img,
            "uv": results["keypoints2d"],
            "xyz": xyz,
            "vertices": results['vertices'],                
            "uv_valid": trans_coord_valid,
            "gamma": gamma,
            "xyz_valid": xyz_valid,
        }

        return data

def build_train_loader(batch_size):
	dataset = HandDataset(all_image_paths)
	sampler = RandomSampler(dataset, replacement=False) #original: replacement=True
	dataloader = (DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True))
	return iter(dataloader)

# if __name__ == "__main__":
#     train_loader = build_train_loader(_CONFIG['TRAIN']['DATALOADER']['MINIBATCH_SIZE_PER_DIVICE'])
#     batch = next(train_loader)
#     with open('batch_data.pkl', 'rb') as f:
#         pickle.dump(batch, f)
#     from IPython import embed 
#     embed()
#     exit()
def project_3d_to_2d(keypoints3d, K):
    """
    使用相机内参矩阵将3D关键点投影到2D空间。
    
    参数:
    - keypoints3d: 形状为(N, 3)的numpy数组，表示N个3D关键点。
    - K: 相机内参矩阵，形状为(3, 3)。
    
    返回:
    - 形状为(N, 2)的numpy数组，表示投影后的2D关键点。
    """
    projections = (K @ keypoints3d.T).T
    projections[:, :2] /= projections[:, 2:]
    return projections[:, :2]

def visualize_sample(data,output_path):
    """
    可视化单个样本的数据，包括原始图像、2D关键点和3D关键点。
    :param data: 单个样本的数据字典，包含'img', 'uv', 'xyz'
    """
    img = np.transpose(data['img'], (1, 2, 0))  # 将通道维度移到最后
    uv = data['uv']
    xyz = data['xyz']
    vertices = data['vertices']

    fig = plt.figure(figsize=(20, 5))
    
    # 绘制原始图像及2D关键点
    ax1 = fig.add_subplot(121)
    ax1.imshow(img)
    if uv is not None:
        ax1.scatter(uv[:, 0] * img.shape[1], uv[:, 1] * img.shape[0], s=10, c='r')
    ax1.set_title('Image with 2D Keypoints')

    # 绘制3D关键点
    ax2 = fig.add_subplot(122, projection='3d')
    if xyz is not None:
        ax2.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2])
        for i in range(len(xyz)):
            ax2.text(xyz[i, 0], xyz[i, 1], xyz[i, 2], str(i), color="b")
    if vertices is not None:
        ax2.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], s=1)
    ax2.set_xlabel('X Label')
    ax2.set_ylabel('Y Label')
    ax2.set_zlabel('Z Label')
    ax2.set_title('3D Keypoints')
    
    plt.savefig(output_path)
    plt.close()
# if __name__ == "__main__":
#     count = 0
#     output_dir = "./visualizations"
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#     train_loader = build_train_loader(_CONFIG['TRAIN']['DATALOADER']['MINIBATCH_SIZE_PER_DEVICE'])
#     for i, batch in enumerate(train_loader):
#         for j in range(batch['img'].shape[0]):
#             sample = {
#                 'img': batch['img'][j].numpy(),
#                 'uv': batch['uv'][j].numpy(),
#                 'xyz': batch['xyz'][j].numpy(),
#                 'vertices': batch['vertices'][j].numpy()
#             }
#             visualize_sample(sample, os.path.join(output_dir, f"sample_{i}_{j}.png"))

def dry_run_dataset(batch_size=32, num_workers=8):
    """
    空跑一遍数据集，触发 __getitem__ 中的逻辑，
    从而将所有无效/被跳过的样本记录到日志中。
    """
    print(f"Total images to process: {len(all_image_paths)}")
    print("Starting dry-run... Please wait.")
    
    # 实例化数据集
    dataset = HandDataset(all_image_paths)
    
    # 注意：这里千万不要用 RandomSampler，必须用 shuffle=False，
    # 这样才能保证按顺序把 all_image_paths 里的每张图都严格检查一遍
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False,       # 顺序读取
        num_workers=num_workers, 
        pin_memory=True
    )
    
    # 使用 tqdm 包装 dataloader 以显示进度
    # 用 pass 直接丢弃拿到的数据，只为了触发 __getitem__ 里的 logger
    for _ in tqdm(dataloader, desc="Dry-running Dataset"):
        pass
        
    print("Dry-run completed! Please check 'skipped samples.log' for invalid samples.")

if __name__ == "__main__":
    # 这里的 batch_size 可以设置得稍微大一点，因为不需要做模型前向传播，仅仅是数据处理
    # num_workers 根据你的 CPU 核心数适当调大，可以加快空跑速度
    dry_run_dataset(batch_size=64, num_workers=8)