import os
import glob
import zipfile

def pack_first_n_jsons(source_dir, output_zip="debug_sample.zip", n=100):
    """
    将指定目录下的前 n 个 json 文件打包成 zip
    """
    # 1. 检查目录是否存在
    if not os.path.exists(source_dir):
        print(f"错误: 找不到目录 {source_dir}")
        return

    # 2. 获取所有 json 文件并排序
    # glob.glob 会获取完整路径，sorted 确保按文件名顺序 (0, 1, 2...)
    json_files = sorted(glob.glob(os.path.join(source_dir, "*.json")))

    if not json_files:
        print(f"在 {source_dir} 下没有找到 .json 文件")
        return

    # 3. 截取前 n 个
    files_to_pack = json_files[:n]
    print(f"找到 {len(json_files)} 个文件，准备打包前 {len(files_to_pack)} 个...")

    # 4. 创建压缩包
    try:
        with zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for file_path in files_to_pack:
                # 获取文件名 (例如 0000.json)
                file_name = os.path.basename(file_path)
                # arcname 参数的作用是：在压缩包里只存文件名，不存 /media/HDD/... 这种长路径
                zf.write(file_path, arcname=file_name)
                
        print("-" * 30)
        print(f"成功! 已将文件打包至: {os.path.abspath(output_zip)}")
        print(f"压缩包内包含 {len(files_to_pack)} 个文件。")
        print("-" * 30)
        
    except Exception as e:
        print(f"打包失败: {e}")

# --- 配置区域 ---
if __name__ == "__main__":
    # 修改这里：你的 json 文件夹路径
    my_source_folder = "../dataset/evaluation/rgb" # 举例，请替换
    
    # 修改这里：输出文件名
    my_output_name = "json_sample_100.zip"
    
    pack_first_n_jsons(my_source_folder, my_output_name, n=100)