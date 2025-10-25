import dgl
import torch

# 检查 DGL 是否支持 GPU
print(dgl.__version__)  # 应该返回 '2.1.0'
print(dgl.backend.backend_name)  # 应该返回 'pytorch'
print(torch.cuda.is_available())  # 应该返回 True