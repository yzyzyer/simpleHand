import numpy as np

# 1. 加载文件


npz_file = np.load('./labels_000066.npz', allow_pickle=True)

# 2. 遍历所有键
for key in sorted(npz_file.files):
    arr = npz_file[key]
    print('=' * 60)
    print(f'Key : {key}')
    print(f'Type: {type(arr)}')
    print(f'Dtype: {arr.dtype}')
    print(f'Shape: {arr.shape}')
    if arr.dtype == 'object':
        # 可能是 dict / list / 其他 Python 对象
        print(f'Value (前 1 个对象):\n{arr.flat[0]}')
    elif arr.ndim==0:
        print(f'value (标量):\n{arr}')
    else:
        # 数值型数组
        print(f'Value (前 3 行 / 元素):\n{arr[:]}')