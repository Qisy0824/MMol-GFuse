import os
import random

# 相对路径
BASE_DIR = os.path.dirname(__file__)
CHEMBL_PATH = os.path.join(BASE_DIR, "ChEMBL_Smiles.txt")
ALL_TASK_SMILES_PATH = os.path.join(BASE_DIR, "all_smiles.txt")
OUTPUT_PATH = os.path.join(BASE_DIR, "ChEMBL_Smiles_300k.txt")

# 读取 all_smiles.txt（任务中用到的）
with open(ALL_TASK_SMILES_PATH, 'r', encoding='utf-8') as f:
    task_smiles = set(line.strip() for line in f if line.strip())

print(f"[信息] 任务中共 {len(task_smiles)} 个 SMILES")

# 读取 ChEMBL 文件并过滤掉任务中已经出现的 SMILES
available_smiles = []
with open(CHEMBL_PATH, 'r', encoding='utf-8') as f:
    for line in f:
        smiles = line.strip()
        if smiles and smiles not in task_smiles:
            available_smiles.append(smiles)

# 计算还需要补充的数量
required_additional = 300_000 - len(task_smiles)
if required_additional <= 0:
    raise ValueError("任务 SMILES 数量已经超过 300000，无需再添加")

print(f"[信息] 可用于补充的 SMILES 数量: {len(available_smiles)}")
if len(available_smiles) < required_additional:
    raise ValueError("可选 SMILES 数量不足以满足 300k 的要求，请扩大 ChEMBL 数据集或减少任务 SMILES 数量")

# 随机抽样并组合
random.seed(42)  # 保证可复现
sampled_smiles = random.sample(available_smiles, required_additional)

# 合并任务 + 随机抽样数据
final_smiles = list(task_smiles) + sampled_smiles
random.shuffle(final_smiles)  # 可选：打乱顺序

# 写入输出文件
with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    for s in final_smiles:
        f.write(s + "\n")

print(f"[完成] 最终写入 SMILES 数量: {len(final_smiles)}")
print(f"[路径] 已保存至: {OUTPUT_PATH}")
