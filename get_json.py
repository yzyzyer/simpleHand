import os
import json
import random
from pathlib import Path

root_dir = "./dexycb_processed"
image_extensions = {'.jpg', '.jpeg', '.png'}
train_list = []
eval_list = []

_SUBJECTS = [
    '20200709-subject-01',
    '20200813-subject-02',
    '20200820-subject-03',
    '20200903-subject-04',
    '20200908-subject-05',
    '20200918-subject-06',
    '20200928-subject-07',
    '20201002-subject-08',
    '20201015-subject-09',
    '20201022-subject-10',
]

_SERIALS = [
    '836212060125',
    '839512060362',
    '840412060917',
    '841412060263',
    '932122060857',
    '932122060861',
    '932122061900',
    '932122062010',
]

train_subjects = _SUBJECTS[:9] 
test_subjects = _SUBJECTS[9:]

subject_camera_map = {}

# print("🎲 为每个训练 Subject 随机分配相机:")
# for subj in train_subjects:
#     picked_serials = set(random.sample(_SERIALS, 2))
#     subject_camera_map[subj] = picked_serials
#     print(f"   - {subj}: 选定相机 {picked_serials}")

def check_uv_is_valid(img_path):
    json_path = img_path.with_suffix('.json')
    with open(json_path, 'r') as f:
        data = json.load(f)
    uv_data = data.get('uv', [])
    has_valid_uv =False
    for uv in uv_data:
        if uv[0] != -1 or uv[1] != -1:
            has_valid_uv = True
            break
    return has_valid_uv

skipped_count = 0
for file_path in Path(root_dir).rglob('*'):
    if file_path.suffix.lower() in image_extensions:

        if(not check_uv_is_valid(file_path)):
            skipped_count = skipped_count +1
            continue

        path_str = str(file_path)
        rel_path = str(file_path.resolve().relative_to(Path.cwd()))
        
        current_subj = next((s for s in _SUBJECTS if s in path_str), None)
        current_serial = next((c for c in _SERIALS if c in path_str), None)

        if current_subj and current_serial:
            if current_subj in train_subjects:
                # cameras = subject_camera_map[current_subj]
                # if current_serial in cameras:
                train_list.append(rel_path)
            
            elif current_subj in test_subjects:
                eval_list.append(rel_path)
# ====== 写入 JSON 文件 ======
with open('train.json', 'w') as f:
    json.dump(train_list, f, indent=2)

eval_list.sort()
eval_list = eval_list[::10]
with open('eval.json', 'w') as f:
    json.dump(eval_list, f, indent=2)

print(f"🚫 因 UV 无效跳过了 {skipped_count} 张图片")
print(f"✅ 找到 {len(train_list)} 个训练图像，已保存至 train.json")
print(f"✅ 找到 {len(eval_list)} 个评估图像，已保存至 eval.json")