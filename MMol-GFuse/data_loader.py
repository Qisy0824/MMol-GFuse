import os
import torch
import dgl
import numpy as np
from rdkit import Chem
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

class MolecularGraphDataset(Dataset):
    def __init__(self, smiles_file, bert_embed_file, graph_save_file="dataset/filtered_valid_graphs_768_com.pt", device="cuda"):
        """
        :param smiles_file: 过滤后的 SMILES 文件 (filtered_ChEMBL_SMILES_clean.txt)
        :param bert_embed_file: 预训练的 SMILES-BERT 特征 (bert_embed_clean.pt)
        :param graph_save_file: 存储构建的图文件路径
        :param device: 加载设备（cuda 或 cpu）
        """
        self.device = torch.device(device)  # 设置设备
        self.graph_save_file = graph_save_file  # 保存图数据的文件路径
        self.smiles_list = self._load_smiles(smiles_file)  # 加载 SMILES 列表
        self.bert_embeddings = torch.load(bert_embed_file, map_location="cpu")  # 加载 BERT 嵌入
        self.smiles_to_idx = {smi: idx for idx, smi in enumerate(self.bert_embeddings["smiles"])}  # SMILES 到索引映射
        self.graphs, self.node_features, self.graph_features, self.valid_smiles = self._smiles_to_graphs()
        self.labels = torch.zeros(len(self.graphs), dtype=torch.long)  # 初始化标签（暂时使用 dummy 标签）

    def _load_smiles(self, file_path):
        """加载 SMILES 文件"""
        with open(file_path, "r", encoding="utf-8") as f:
            smiles_list = [line.strip() for line in f.readlines()]
        smiles_list = [smi for smi in smiles_list if smi and smi.lower() != "nan"]
        print(f"过滤后的 SMILES 数量: {len(smiles_list)}")
        return smiles_list

    def _smiles_to_graphs(self, output_smiles_file="dataset/filtered_valid_smiles.txt"):
        """ 将 SMILES 转换为图表示，并保存图数据及有效的 SMILES """
        graphs = []
        node_features = []
        graph_features = []
        valid_smiles = []
        print("开始将 SMILES 转换为图表示...")

        with open(output_smiles_file, "w", encoding="utf-8") as f_out:
            for smiles in tqdm(self.smiles_list, desc="处理中", unit="smiles"):
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None:
                        print(f"无效 SMILES: {smiles} (跳过)")
                        continue
                    g = self._mol_to_dgl(mol)
                    if g is None:
                        continue
                    bert_feature = torch.zeros(768)
                    if smiles in self.smiles_to_idx:
                        bert_feature = self.bert_embeddings["embeddings"][self.smiles_to_idx[smiles]]
                    graphs.append(g.to(self.device))  # 将图数据转移到 GPU
                    node_feats = torch.tensor(self._get_atom_features(mol), dtype=torch.float32).to(self.device)  # 节点特征到 GPU
                    node_features.append(node_feats)
                    graph_features.append(bert_feature)
                    valid_smiles.append(smiles)
                    f_out.write(smiles + "\n")  # 保存有效的 SMILES
                except Exception as e:
                    print(f"解析失败: {smiles}, 错误: {e}")

        # 将有效的图、节点特征和图特征与 SMILES 一起保存
        torch.save({
            'graphs': graphs,
            'node_features': node_features,
            'graph_features': graph_features,
            'smiles': valid_smiles
        }, self.graph_save_file)
        print(f"构建的图和特征已保存到 {self.graph_save_file}")

        return graphs, node_features, graph_features, valid_smiles

    def _mol_to_dgl(self, mol):
        """ 将 RDKit 分子对象转换为 DGL 图，并添加自环 """
        g = dgl.DGLGraph()
        num_atoms = mol.GetNumAtoms()
        if num_atoms == 0:
            return None
        g.add_nodes(num_atoms)
        edge_list = []
        for bond in mol.GetBonds():
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            edge_list.append((u, v))
            edge_list.append((v, u))
        if len(edge_list) == 0:
            return None
        src, dst = zip(*edge_list)
        g.add_edges(src, dst)
        g = dgl.add_self_loop(g)
        return g

    def _get_atom_features(self, mol):
        """ 提取分子中原子的特征（此处只考虑原子序号）"""
        return [[atom.GetAtomicNum()] for atom in mol.GetAtoms()]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.node_features[idx], self.graph_features[idx], self.labels[idx]


# 可选：用于组装 batch 的函数
def collate_fn(batch):
    graphs, node_features_list, graph_features, labels = zip(*batch)
    batched_graph = dgl.batch(graphs)
    num_nodes_list = batched_graph.batch_num_nodes()  # 每个图的真实节点数
    new_node_features = [node_features_list[i][:n] for i, n in enumerate(num_nodes_list)]
    node_features = torch.cat(new_node_features, dim=0)
    graph_features = torch.stack(graph_features)
    labels = torch.stack(labels)
    return batched_graph, node_features, graph_features, labels


# 单独运行时，执行数据处理
if __name__ == "__main__":
    smiles_file = "dataset/filtered_ChEMBL_Smiles.txt"
    bert_embed_file = "dataset/bert_embed_768_com.pt"

    # 选择设备：如果 GPU 可用，则使用 GPU，否则使用 CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = MolecularGraphDataset(
        smiles_file=smiles_file,
        bert_embed_file=bert_embed_file,
        device=device
    )
    print(f"共构建图数量: {len(dataset)}")
