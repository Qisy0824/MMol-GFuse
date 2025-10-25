import torch

# 修改为你实际的图数据文件路径
path = "dataset/filtered_valid_graphs_with_edges_1536.pt"

data = torch.load(path, map_location="cpu")
print("图数据包含的字段：", data.keys())
