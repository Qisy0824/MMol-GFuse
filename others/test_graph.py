import numpy as np

# 读取数据
features = np.load("../dataset/features.npy")
edges = np.load("../dataset/edges_mat.npy")
labels = np.load("../dataset/labels.npy")

print("✅ features.npy shape:", features.shape)  # 应该是 (N, 1024)
print("✅ edges_mat.npy shape:", edges.shape)  # 应该是 (2, E)
print("✅ labels.npy shape:", labels.shape)  # 应该是 (N,)

# 随机查看一些数据
print("\n🔹 features (前5个)：\n", features[:5])
print("\n🔹 edges (前5条)：\n", edges[:, :5])
print("\n🔹 labels (前5个)：\n", labels[:5])
