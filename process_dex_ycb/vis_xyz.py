import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import os
import json
import cv2

def project_3d_to_2d(keypoints3d, K):
    """
    使用相机内参矩阵将3D关键点投影到2D空间。
    """
    # 增加鲁棒性检查
    if keypoints3d is None or keypoints3d.size == 0:
        return np.array([])
        
    projections = (K @ keypoints3d.T).T
    projections[:, :2] /= projections[:, 2:]
    return projections[:, :2]

def visualize_sample(data, output_path):
    """
    可视化单个样本的数据，包括原始图像、2D关键点和3D关键点。
    """
    img = data['img']
    uv = data['uv']
    xyz = data['xyz']
    vertices = data['vertices'] # 暂时没用到
    joints = data['joints']
    K = data['K']
    global_rot = data['global_rot']

    fig = plt.figure(figsize=(20, 10))
    
    # --- 绘制原始图像及2D关键点 ---
    ax1 = fig.add_subplot(121)
    if img is not None:
        ax1.imshow(img)
    else:
        print("Warning: Image is None")

    if uv is not None and uv.size > 0:
        # 处理可能的扁平 uv 数组
        if uv.ndim == 1: uv = uv.reshape(-1, 2)
        ax1.scatter(uv[:, 0], uv[:, 1], s=10, c='r')

    # 投影 3D 到 2D 验证
    if xyz is not None and xyz.size > 0:
        projected_uv = project_3d_to_2d(xyz, K)
        if projected_uv.size > 0:
            ax1.scatter(projected_uv[:, 0], projected_uv[:, 1], s=10, c='b', marker='x')

    ax1.set_title('Image with 2D Keypoints')

    # --- 绘制3D关键点 ---
    ax2 = fig.add_subplot(122, projection='3d')
    
    # 绘制 XYZ (绿色)
    if xyz is not None and xyz.size > 0:
        ax2.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c='g', s=20)
        for i in range(len(xyz)):
            ax2.text(xyz[i, 0], xyz[i, 1], xyz[i, 2], str(i), color="b")
    if vertices is not None and vertices.size > 0:
        ax2.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], c='b', s=1, alpha=0.5)
    # 绘制 Joints (红色) - 这里的修复是关键
    if joints is not None and joints.size > 0:
        # 再次确保形状正确
        if joints.ndim == 1:
            try:
                joints = joints.reshape(-1, 3)
            except ValueError:
                pass # 无法reshape就不画了
        
        if joints.ndim == 2 and joints.shape[1] == 3:
            ax2.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c='r', s=20)

    ax2.set_xlabel('X Label')
    ax2.set_ylabel('Y Label')
    ax2.set_zlabel('Z Label')
    ax2.set_title('3D Keypoints')
    
    plt.savefig(output_path)
    plt.close()

if __name__ == "__main__":
    img_dir = ".."
    json_dir = ".."
    output_dir = "/media/WDC_HDD/sjx/simpleHand/visualizations"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # json_file = "../dataset/train.json"
    json_file = "../train.json"

    with open(json_file, 'r') as f:
        json_list = json.load(f)
    
    count = 0
    for json_ in json_list:
        img_path = os.path.join(img_dir, json_)
        img = cv2.imread(img_path)
        # 注意：cv2 读取也是 BGR，matplotlib 显示是 RGB，如果颜色不对建议转一下
        if img is not None:
             img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        json_path = os.path.join(json_dir, json_.replace('.jpg', '.json'))

        if os.path.exists(json_path):
            with open(json_path, 'r') as jf:
                data = json.load(jf)
            
            # 关键修复：预处理数据形状
            def safe_load_array(arr_list, expected_dim):
                arr = np.array(arr_list)
                if arr.size == 0: return arr
                if arr.ndim == 1:
                    try:
                        return arr.reshape(-1, expected_dim)
                    except ValueError:
                        return arr
                return arr

            sample = {
                'img': img,
                'uv': np.array(data.get('uv', [])),
                'xyz': safe_load_array(data.get('xyz', []), 3),
                'vertices': np.array(data.get('vertices', [])),
                'K' : np.array(data.get('K', [])),
                'joints': safe_load_array(data.get('joints', []), 3),
                'global_rot': np.array(data.get('global_rot', [])),
            }

            visualize_sample(sample, os.path.join(output_dir, os.path.basename(json_).replace('.jpg', '.png')))
            count += 1

            if count > 100:
                print(f"Processed {count} samples.")
                break    
        
        else:
            print(f"JSON not found: {json_path}")