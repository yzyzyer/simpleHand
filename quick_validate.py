#!/usr/bin/env python3
"""快速数据采样验证脚本 - 只检查前100个样本"""
import json
import os
import numpy as np

def quick_validate(json_path, sample_size=100):
    print(f"=== 快速数据验证 (采样{sample_size}个样本) ===\n")
    
    with open(json_path, 'r') as f:
        image_paths = json.load(f)
    
    print(f"总样本数: {len(image_paths)}")
    print(f"采样验证前{sample_size}个样本\n")
    
    stats = {
        'valid': 0,
        'invalid_xyz': 0,
        'invalid_uv': 0,
        'partial_invalid': 0,
    }
    
    for idx, img_path in enumerate(image_paths[:sample_size]):
        json_file = img_path.replace('.jpg', '.json')
        
        if not os.path.exists(json_file):
            print(f"  [{idx}] 文件不存在: {json_file}")
            continue
        
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        xyz = np.array(data.get('xyz', []))
        uv = np.array(data.get('uv', []))
        vertices = np.array(data.get('vertices', []))
        
        # 检查有效性
        xyz_all_invalid = np.all(xyz == -1.0)
        uv_all_invalid = np.all(uv == -1.0)
        
        if xyz_all_invalid or uv_all_invalid:
            if xyz_all_invalid:
                stats['invalid_xyz'] += 1
            if uv_all_invalid:
                stats['invalid_uv'] += 1
            print(f"  [{idx}] 无效样本: {os.path.basename(img_path)}")
            print(f"       xyz全为-1: {xyz_all_invalid}, uv全为-1: {uv_all_invalid}")
        else:
            # 检查部分无效
            xyz_partial = np.any(xyz == -1.0) and not xyz_all_invalid
            uv_partial = np.any(uv == -1.0) and not uv_all_invalid
            
            if xyz_partial or uv_partial:
                stats['partial_invalid'] += 1
                xyz_valid_count = np.sum(~np.all(xyz == -1.0, axis=1))
                uv_valid_count = np.sum(~np.all(uv == -1.0, axis=1))
                print(f"  [{idx}] 部分无效: {os.path.basename(img_path)}")
                print(f"       xyz有效点: {xyz_valid_count}/21, uv有效点: {uv_valid_count}/21")
            else:
                stats['valid'] += 1
                # 打印数据范围
                if idx < 5:
                    print(f"  [{idx}] 有效样本: {os.path.basename(img_path)}")
                    valid_xyz = xyz[xyz != -1.0]
                    print(f"       xyz范围: [{np.min(valid_xyz):.4f}, {np.max(valid_xyz):.4f}]")
                    print(f"       vertices范围: [{np.min(vertices):.4f}, {np.max(vertices):.4f}]")
                    print(f"       vertices数量: {len(vertices)}")
    
    print(f"\n=== 统计结果 ===")
    print(f"完全有效: {stats['valid']}/{sample_size} ({stats['valid']/sample_size*100:.1f}%)")
    print(f"完全无效(xyz): {stats['invalid_xyz']}/{sample_size} ({stats['invalid_xyz']/sample_size*100:.1f}%)")
    print(f"完全无效(uv): {stats['invalid_uv']}/{sample_size} ({stats['invalid_uv']/sample_size*100:.1f}%)")
    print(f"部分无效: {stats['partial_invalid']}/{sample_size} ({stats['partial_invalid']/sample_size*100:.1f}%)")
    
    if stats['invalid_xyz'] > sample_size * 0.5:
        print("\n⚠️  警告: 超过50%的样本xyz数据无效!")
    if stats['invalid_uv'] > sample_size * 0.5:
        print("⚠️  警告: 超过50%的样本uv数据无效!")

if __name__ == "__main__":
    import sys
    json_path = sys.argv[1] if len(sys.argv) > 1 else './train.json'
    sample_size = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    
    os.chdir('/media/WDC_HDD/sjx/simpleHand')
    quick_validate(json_path, sample_size)
