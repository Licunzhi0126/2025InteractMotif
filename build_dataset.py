import os
import shutil
from tqdm import tqdm  # 进度条，可选

# --------------------------
# 1. 收集所有文件夹路径
# --------------------------
def get_all_dirs(root_dirs):
    """收集所有子文件夹的完整路径"""
    all_dirs = []
    for root in root_dirs:
        for name in os.listdir(root):
            full_path = os.path.join(root, name)
            if os.path.isdir(full_path):  # 只保留文件夹
                all_dirs.append(full_path)
    return all_dirs

# 要遍历的根目录列表
root_dirs = [
    'PDBbind+/demo/demo',
    'PDBbind+/P-L/1981-2000',
    'PDBbind+/P-L/2001-2010',
    'PDBbind+/P-L/2011-2019',
    'PDBbind+/v2013-core',
    'PDBbind+/v2013-other-PL'
]

# 收集所有文件夹路径
all_dirs = get_all_dirs(root_dirs)

# --------------------------
# 2. 拆分训练集和测试集
# --------------------------
split_idx = int(len(all_dirs) * 0.8)
train_dirs = all_dirs[:split_idx]
test_dirs = all_dirs[split_idx:]

# --------------------------
# 3. 移动文件夹（剪切）
# --------------------------
def move_dirs(src_dirs, dst_root):
    """
    批量移动文件夹到目标根目录：
    - src_dirs: 要移动的文件夹路径列表
    - dst_root: 目标根目录（如 'new_data/train/images'）
    """
    os.makedirs(dst_root, exist_ok=True)  # 确保目标目录存在
    for src in tqdm(src_dirs, desc=f"Moving to {dst_root}"):
        # 目标路径 = 目标根目录 + 原文件夹的最后一级名称
        dst = os.path.join(dst_root, os.path.basename(src))
        # shutil.move：递归移动整个文件夹（剪切）
        shutil.move(src, dst)

# 移动训练集
move_dirs(train_dirs, 'new_data/train/images')

# 移动测试集
move_dirs(test_dirs, 'new_data/test/images')

print("数据集构建完成！所有文件夹已递归移动（剪切）。")