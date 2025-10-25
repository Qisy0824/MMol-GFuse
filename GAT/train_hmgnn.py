import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import tqdm
from model import GATWithRDKitGating
from data_loader import collate_fn
from torch.utils.data import DataLoader

# -------------------- 路径准备 --------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
current_dir = os.path.dirname(os.path.abspath(__file__))
graph_path = os.path.join(current_dir, "../dataset/filtered_valid_graphs_with_edges_1536_full.pt")
assert os.path.exists(graph_path), f"图数据文件不存在: {graph_path}"

# -------------------- 加载图数据 --------------------
graph_data = torch.load(graph_path)
required_keys = ["graphs", "node_features", "edge_features", "graph_features"]
for key in required_keys:
    assert key in graph_data, f"图数据中缺失字段: {key}"

graphs = graph_data["graphs"]
node_features = graph_data["node_features"]
edge_features = graph_data["edge_features"]
graph_features = graph_data["graph_features"]
labels = torch.zeros(len(graphs), dtype=torch.long)  # dummy labels

# 构建 dataset
dataset = list(zip(graphs, node_features, edge_features, graph_features, labels))
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

# -------------------- 模型准备 --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Using {torch.cuda.device_count()} GPUs")

in_feats = node_features[0].shape[1]
edge_dim = edge_features[0].shape[1]

model = GATWithRDKitGating(
    in_feats=in_feats,
    edge_feats=edge_dim,
    bert_feats=1536,
    chem_feats=6,
    n_hidden=256,
    n_classes=2,
    n_layers=2,
    num_heads=4,
    activation=F.relu,
    dropout=0.2
).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
all_epoch_losses = []

# -------------------- 保存路径 --------------------
save_dir = os.path.join(os.path.dirname(current_dir), "HMGNN+BERT")
os.makedirs(save_dir, exist_ok=True)
save_path = os.path.join(save_dir, "hmgnn_checkpoint_1536rdkit_gat_full.pth")

# -------------------- 训练主循环 --------------------
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    total_loss = 0.0
    for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        graphs, node_feats, edge_feats, bert_feats, chem_feats, labels = batch
        graphs = graphs.to(device)
        node_feats = node_feats.to(device)
        edge_feats = edge_feats.to(device)
        bert_feats = bert_feats.to(device)
        chem_feats = chem_feats.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(graphs, node_feats, edge_feats, bert_feats, chem_feats)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    all_epoch_losses.append(avg_loss)
    print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")

# -------------------- 保存模型 --------------------
checkpoint = {
    "epoch": num_epochs,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss_history": all_epoch_losses
}
torch.save(checkpoint, save_path)
print(f"模型已保存至: {save_path}")
