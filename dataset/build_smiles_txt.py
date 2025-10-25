import os
import pandas as pd
from tqdm import tqdm

# 当前脚本所在目录
BASE_DIR = os.path.dirname(__file__)
EVAL_DIR = os.path.join(BASE_DIR, "../evaluate_datasets")
OUTPUT_DIR = os.path.join(BASE_DIR, "test_mission")

# 创建输出目录（如果不存在）
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 遍历每个任务文件夹
for task in tqdm(os.listdir(EVAL_DIR), desc="Processing tasks"):
    task_path = os.path.join(EVAL_DIR, task)
    if not os.path.isdir(task_path):
        continue

    # 查找该任务下所有的csv文件
    smiles_set = set()
    for file in os.listdir(task_path):
        if file.endswith(".csv"):
            file_path = os.path.join(task_path, file)
            try:
                df = pd.read_csv(file_path)
                if 'smiles' in df.columns:
                    smiles_set.update(df['smiles'].dropna().astype(str).tolist())
                else:
                    print(f"[警告] 文件 {file} 中不包含 'smiles' 列，已跳过。")
            except Exception as e:
                print(f"[错误] 无法读取文件 {file_path}：{e}")

    # 将该任务的SMILES写入对应txt文件
    output_path = os.path.join(OUTPUT_DIR, f"{task}.txt")
    with open(output_path, "w") as f:
        for s in sorted(smiles_set):  # sorted 可选，方便查验
            f.write(s + "\n")

    print(f"[完成] 任务 {task} 共提取 {len(smiles_set)} 条 SMILES。")
