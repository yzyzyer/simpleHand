import numpy as np
import cv2
import json
import os
from kp_preprocess import projectPoints, get_2d3d_perspective_transform, trans2d_perspective, get_points_bbox
# 假设你已经定义了上面提供的所有函数 (projectPoints, get_2d3d_perspective_transform, 等)

def process_and_visualize(img_path, json_path):
    # 1. 加载图片
    with open(json_path, 'r') as f:
        data = json.load(f)
    xyz = np.array(data['xyz'], dtype=np.float32)
    uv = np.array(data['uv'], dtype=np.float32)
    vertices = np.array(data['vertices'], dtype=np.float32)
    K_orig = np.array(data['K'], dtype=np.float32)

    img = cv2.imread(img_path)
    
    # 2. 计算原始 2D 点和 Bbox
    # uv_orig = projectPoints(xyz, K_orig)
    bbox = get_points_bbox(uv) # [min_x, min_y, max_x, max_y]
    
    # 3. 确定裁剪参数
    center = ((bbox[0] + bbox[2])/2, (bbox[1] + bbox[3])/2)
    # 加上 1.2 倍系数防止物体贴边
    scale = max(bbox[2]-bbox[0], bbox[3]-bbox[1]) * 1.5
    res = 224
    
    # 4. 获取透视变换矩阵 (模拟相机转头)
    rot =  np.pi
    new_K, M_2d, M_3d = get_2d3d_perspective_transform(K_orig, center, scale, rot, res=res)
    
    # 5. 应用变换
    # 图像裁剪与校正
    crop_img = cv2.warpPerspective(img, M_2d, dsize=(res, res))
    # 3D 点旋转 (对齐新相机坐标系)
    new_xyz = (M_3d @ xyz.T).T
    new_vertices = (M_3d @ vertices.T).T
    # 2D 点映射 (映射到 224x224 坐标系)
    new_uv = trans2d_perspective(uv, M_2d)

    # 7. 保存 JSON
    base_name = os.path.splitext(img_path)[0]

    data['xyz'] = new_xyz.tolist()
    data['uv'] = new_uv.tolist()
    data['K'] = new_K.tolist()
    data['vertices'] = new_vertices.tolist()
    with open(f"{base_name}_modified.json", 'w') as f:
        json.dump(data, f, indent=4)

    # 8. 可视化
    # for pt in new_uv:
    #     cv2.circle(crop_img, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
    for pt3d in new_xyz:
        proj_pt = projectPoints([pt3d], new_K)[0]
        cv2.circle(crop_img, (int(proj_pt[0]), int(proj_pt[1])), 3, (0, 0, 255), -1)
    for vert in new_vertices:
        proj_pt = projectPoints([vert], new_K)[0]
        cv2.circle(crop_img, (int(proj_pt[0]), int(proj_pt[1])), 1, (255, 0, 0), -1)

    cv2.imwrite(f"{base_name}_modified.jpg", crop_img)

# --- 模拟运行示例 ---
# 定义一个简单的 3D 立方体点云

img_path = "20200820-subject-03_20200820_135250_932122060861_000023.jpg"
json_path = img_path.replace('.jpg', '.json')
process_and_visualize(img_path, json_path)