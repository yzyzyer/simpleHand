import open3d as o3d
import numpy as np
import json
import os
import glob
import time
import pickle
from manopth import manolayer

model_root = "../../AGRoL-hand/models"
os.makedirs("objs", exist_ok=True)
mano = manolayer.ManoLayer(flat_hand_mean=True,
                           side="right",
                           mano_root=model_root,
                           use_pca=False,
                           root_rot_mode='rotmat',
                           joint_rot_mode='rotmat')
faces = mano.th_faces

print("MANO model faces shape:", faces.shape)

def load_verts_from_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    if 'vertices' in data:
        verts_list = data['vertices']
        verts_np = np.array(verts_list, dtype=np.float32)
        return verts_np
    else:
        raise ValueError("JSON file does not contain 'vertices' key.")
        return None

def visualize_mesh_open3d(json_folder, faces, num_files=100):
    """
    使用 Open3D 可视化手部 Mesh
    :param vertices: (N, 3) numpy array, 顶点坐标
    :param faces: (M, 3) numpy array or tensor, 面索引 (来自 mano.th_faces)
    :param window_name: 窗口名称
    """
    json_files = sorted(glob.glob(os.path.join(json_folder, "*.json")))[:num_files]
    for json_file in json_files:
        mesh = o3d.geometry.TriangleMesh()

        mesh.triangles = o3d.utility.Vector3iVector(faces)

        hand_verts = load_verts_from_json(json_file)
        mesh.vertices = o3d.utility.Vector3dVector(hand_verts)
        
        mesh.paint_uniform_color([228/255, 178/255, 148/255])
        
        save_path = os.path.join("objs", os.path.basename(json_file).replace('.json', '.obj'))
        o3d.io.write_triangle_mesh(save_path, mesh)
        print(f"已保存为 {save_path}，请下载到本地查看")
    # 7. 启动可视化窗口

if __name__ == "__main__":
    # 示例 JSON 文件路径
    # example_json_floder = "../dexycb_processed"  # 替换为你的 JSON 文件路径
    # example_json = "../dataset/evaluation/rgb/00000000.json"  # 替换为你的 JSON 文件路径
    #example_json_floder = "../dexycb_processed_2"  # 替换为你的 JSON 文件路径
    json_floder = "."
    visualize_mesh_open3d(json_floder, faces, 1)