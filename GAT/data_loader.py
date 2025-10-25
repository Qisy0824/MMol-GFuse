import os
import torch
import dgl
import numpy as np
from rdkit import Chem
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ======= 节点特征函数（扩展化学特征）=======
def atom_features(atom):
    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(),
        atom.GetImplicitValence(),
        int(atom.GetIsAromatic())
    ]

# ======= 边特征函数（新增）=======
def bond_features(bond):
    bt = bond.GetBondType()
    return [
        int(bt == Chem.rdchem.BondType.SINGLE),
        int(bt == Chem.rdchem.BondType.DOUBLE),
        int(bt == Chem.rdchem.BondType.TRIPLE),
        int(bt == Chem.rdchem.BondType.AROMATIC)
    ]

# ======= 分子图数据集类 =======
class MolecularGraphDataset(Dataset):
    def __init__(self, smiles_file, bert_embed_file, graph_save_file="dataset/filtered_valid_graphs_with_edges_1536_full.pt", device="cuda"):
        self.device = torch.device(device)
        self.graph_save_file = graph_save_file
        self.smiles_list = self._load_smiles(smiles_file)
        self.bert_embeddings = torch.load(bert_embed_file, map_location="cpu")
        self.smiles_to_idx = {smi: idx for idx, smi in enumerate(self.bert_embeddings["smiles"])}
        self.graphs, self.node_features, self.edge_features, self.graph_features, self.valid_smiles = self._smiles_to_graphs()
        self.labels = torch.zeros(len(self.graphs), dtype=torch.long)

    def _load_smiles(self, file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            smiles_list = [line.strip() for line in f if line.strip() and line.strip().lower() != "nan"]
        print(f"过滤后的 SMILES 数量: {len(smiles_list)}")
        return smiles_list

    def _smiles_to_graphs(self, output_smiles_file="dataset/filtered_valid_smiles_with_edges_1536_full.txt"):
        graphs, node_features, edge_features, graph_features, valid_smiles = [], [], [], [], []
        print("开始将 SMILES 转换为图表示...")

        with open(output_smiles_file, "w", encoding="utf-8") as f_out:
            for smiles in tqdm(self.smiles_list, desc="处理分子"):
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None: continue
                    g, e_feats = self._mol_to_dgl(mol)
                    if g is None: continue

                    if smiles in self.smiles_to_idx:
                        bert_feature = self.bert_embeddings["embeddings"][self.smiles_to_idx[smiles]]
                    else:
                        bert_feature = torch.zeros(1536)

                    atom_feat = self._get_atom_features(mol)
                    if not atom_feat: continue
                    node_feats = torch.tensor(atom_feat, dtype=torch.float32)
                    chem_feature = torch.tensor(np.mean(atom_feat, axis=0), dtype=torch.float32)
                    full_feature = torch.cat([bert_feature, chem_feature], dim=0)

                    graphs.append(g.to(self.device))
                    node_features.append(node_feats.to(self.device))
                    edge_features.append(e_feats.to(self.device))
                    graph_features.append(full_feature)
                    valid_smiles.append(smiles)
                    f_out.write(smiles + "\n")
                except Exception as e:
                    print(f"跳过分子 {smiles}, 错误: {e}")

        torch.save({
            'graphs': graphs,
            'node_features': node_features,
            'edge_features': edge_features,
            'graph_features': graph_features,
            'smiles': valid_smiles
        }, self.graph_save_file)

        print(f"图已保存到 {self.graph_save_file}")
        return graphs, node_features, edge_features, graph_features, valid_smiles

    def _mol_to_dgl(self, mol):
        num_atoms = mol.GetNumAtoms()
        if num_atoms == 0:
            return None, None
        src, dst, bond_feats = [], [], []
        for bond in mol.GetBonds():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            f = bond_features(bond)
            src += [u, v]
            dst += [v, u]
            bond_feats += [f, f]  # 无向图双向边
        if not src:
            return None, None

        g = dgl.graph((src, dst), num_nodes=num_atoms)
        g = dgl.add_self_loop(g)

        edge_feats = torch.tensor(bond_feats + [[0]*4]*num_atoms, dtype=torch.float32)  # 自环边补零
        return g, edge_feats

    def _get_atom_features(self, mol):
        return [atom_features(atom) for atom in mol.GetAtoms()]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.node_features[idx], self.edge_features[idx], self.graph_features[idx], self.labels[idx]

# ========== collate_fn ==========
def collate_fn(batch):
    graphs, node_feats, edge_feats, graph_feats, labels = zip(*batch)
    batched_graph = dgl.batch(graphs)
    num_nodes_list = batched_graph.batch_num_nodes()
    num_edges_list = batched_graph.batch_num_edges()
    node_feats = torch.cat([node_feats[i][:n] for i, n in enumerate(num_nodes_list)], dim=0)
    edge_feats = torch.cat([edge_feats[i][:e] for i, e in enumerate(num_edges_list)], dim=0)
    bert_feats = torch.stack([f[:1536] for f in graph_feats])
    chem_feats = torch.stack([f[1536:] for f in graph_feats])
    labels = torch.stack(labels)
    return batched_graph, node_feats, edge_feats, bert_feats, chem_feats, labels

# ========== 测试 ==========
if __name__ == "__main__":
    smiles_file = "dataset/filtered_ChEMBL_Smiles_1536_full.txt"
    bert_embed_file = "dataset/bert_embed_1536_full.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = MolecularGraphDataset(smiles_file, bert_embed_file, device=device)
    print(f"共构建图数量: {len(dataset)}")
