import os

# 当前脚本所在目录
BASE_DIR = os.path.dirname(__file__)
MISSION_DIR = os.path.join(BASE_DIR, "test_mission")
OUTPUT_FILE = os.path.join(BASE_DIR, "all_smiles.txt")

# 用于去重
smiles_set = set()

# 遍历所有 txt 文件
for filename in os.listdir(MISSION_DIR):
    if filename.endswith(".txt"):
        file_path = os.path.join(MISSION_DIR, filename)
        with open(file_path, "r") as f:
            for line in f:
                smiles = line.strip()
                if smiles:
                    smiles_set.add(smiles)

# 写入到整合后的文件
with open(OUTPUT_FILE, "w") as out_file:
    for s in sorted(smiles_set):  # 可选排序
        out_file.write(s + "\n")

print(f"[完成] 总共写入去重后的 SMILES 数量：{len(smiles_set)}")
print(f"[路径] 已保存到: {OUTPUT_FILE}")
