import os
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaModel
from rdkit import Chem
from model_gat import GATWithRDKitGating
from PESmilesBert import SMILES_SPE_Tokenizer
from dgl import batch as dgl_batch, graph as dgl_graph, add_self_loop

BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.abspath(os.path.join(BASE_DIR, "../evaluate_datasets"))
CHECKPOINT_PATH = os.path.join(BASE_DIR, "../HMGNN+BERT/hmgnn_checkpoint_1536rdkit_gat.pth")
BERT_MODEL_DIR = os.path.join(BASE_DIR, "../pe_smiles_bert1536test_new")

tokenizer = SMILES_SPE_Tokenizer(
    vocab_file=os.path.join(BASE_DIR, "../dataset/vocab_spe.txt"),
    spe_file=os.path.join(BASE_DIR, "../dataset/SPE_ChEMBL.txt")
)
bert_model = RobertaModel.from_pretrained(BERT_MODEL_DIR, output_hidden_states=True)

def smiles_to_embedding(smiles, tokenizer, model, device):
    encoded = tokenizer(smiles, return_tensors='pt', truncation=True, padding='max_length', max_length=128)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        out = model(**encoded).hidden_states[-1]
        mask = encoded['attention_mask'].unsqueeze(-1)
        summed = (out * mask).sum(dim=1)
        counts = mask.sum(dim=1)
        return summed / counts

def atom_features(atom):
    return [atom.GetAtomicNum(), atom.GetDegree(), atom.GetFormalCharge(),
            atom.GetTotalNumHs(), atom.GetImplicitValence(), int(atom.GetIsAromatic())]

def bond_features(bond):
    return [int(bond.GetBondTypeAsDouble()), int(bond.GetIsConjugated()), int(bond.IsInRing())]

class DownstreamDataset(Dataset):
    def __init__(self, df, label_col):
        self.smiles = df['smiles'].tolist() if 'smiles' in df.columns else df['mol'].tolist()
        self.labels = df[label_col].tolist()
        self.graphs, self.node_feats, self.edge_feats = [], [], []

        for smi in self.smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is None: continue
            num_atoms = mol.GetNumAtoms()
            g = dgl_graph(([], []), num_nodes=num_atoms)
            src, dst, edge_attr = [], [], []
            for bond in mol.GetBonds():
                u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                bf = bond_features(bond)
                src += [u, v]
                dst += [v, u]
                edge_attr += [bf, bf]
            g.add_edges(src, dst)
            g = add_self_loop(g)
            self.graphs.append(g)
            self.node_feats.append(torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32))
            self.edge_feats.append(torch.tensor(edge_attr if edge_attr else [[0]*3]*g.num_edges(), dtype=torch.float32))

    def __len__(self): return len(self.smiles)
    def __getitem__(self, idx):
        return self.graphs[idx], self.node_feats[idx], self.edge_feats[idx], self.smiles[idx], torch.tensor(int(self.labels[idx]))


def collate(batch):
    graphs, node_feats, edge_feats, smiles, labels = zip(*batch)
    return (
        dgl_batch(graphs),
        torch.cat(node_feats, dim=0),
        torch.cat(edge_feats, dim=0),
        list(smiles),
        torch.stack(labels)
    )

def evaluate_predictions(y_true, y_pred):
    pred_class = y_pred.argmax(axis=1)
    probs = torch.softmax(torch.tensor(y_pred), dim=1)[:, 1].numpy()
    return {
        "accuracy": accuracy_score(y_true, pred_class),
        "f1": f1_score(y_true, pred_class, average='weighted'),
        "roc_auc": roc_auc_score(y_true, probs),
        "prc_auc": average_precision_score(y_true, probs)
    }

# 训练与评估子任务
def run_task_from_file(train_path, test_path, label_col, num_epochs=30):
    task_name = os.path.basename(test_path).replace("_test.csv", "")
    print(f"\n>>> Running Sub-Task: {task_name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    train_loader = DataLoader(DownstreamDataset(train_df, label_col), batch_size=32, shuffle=True, collate_fn=collate)
    test_loader  = DataLoader(DownstreamDataset(test_df,  label_col), batch_size=32, shuffle=False, collate_fn=collate)

    model = GATWithRDKitGating(
        in_feats=6, edge_feats=3, bert_feats=1536, chem_feats=6,
        n_hidden=256, n_classes=2, n_layers=2, num_heads=4,
        activation=nn.ReLU(), dropout=0.2
    ).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device)["model_state_dict"])
    model.train()

    bert_model.to(device)
    for p in bert_model.parameters(): p.requires_grad = False

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_auc, patience, wait = 0, 5, 0
    for epoch in range(1, num_epochs + 1):
        model.train()
        for g, nf, ef, smiles, labels in tqdm(train_loader, desc=f"[{task_name}] Epoch {epoch}"):
            g, nf, ef = g.to(device), nf.to(device), ef.to(device)
            labels = labels.to(device)
            bert_feats = torch.cat([smiles_to_embedding(s, tokenizer, bert_model, device) for s in smiles])
            chem_feats = torch.zeros((bert_feats.size(0), 6)).to(device)
            out = model(g, nf, ef, bert_feats, chem_feats).squeeze()
            loss = criterion(out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for g, nf, ef, smiles, labels in test_loader:
                g, nf, ef = g.to(device), nf.to(device), ef.to(device)
                bert_feats = torch.cat([smiles_to_embedding(s, tokenizer, bert_model, device) for s in smiles])
                chem_feats = torch.zeros((bert_feats.size(0), 6)).to(device)
                out = model(g, nf, ef, bert_feats, chem_feats).squeeze().cpu()
                all_preds.append(out if out.ndim > 1 else out.unsqueeze(0))
                all_labels.append(labels)
        y_pred = torch.cat(all_preds).numpy()
        y_true = torch.cat(all_labels).numpy()
        metrics = evaluate_predictions(y_true, y_pred)
        print(f"[{task_name}] Epoch {epoch} AUC: {metrics['roc_auc']:.4f}")

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            print("Early stopping.")
            break

    print(f"\nFinal Results for {task_name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


# ===== 主入口 =====
if __name__ == "__main__":
    task_epochs = {"bace": 30, "bbbp": 30, "tox21": 30, "sider": 30, "hiv": 30}
    skip_tasks = {"freesolv"}  # 跳过问题数据集

    for task in os.listdir(DATASET_DIR):
        if task in skip_tasks:
            print(f"Skipping task: {task}")
            continue

        task_dir = os.path.join(DATASET_DIR, task)
        if not os.path.isdir(task_dir): continue

        if task in {"tox21", "sider"}:
            for fname in os.listdir(task_dir):
                if "_test.csv" not in fname: continue
                subtask = fname.replace("_test.csv", "")
                train_path = os.path.join(task_dir, f"{subtask}_train.csv")
                test_path  = os.path.join(task_dir, f"{subtask}_test.csv")
                df = pd.read_csv(test_path)
                label_col = df.columns[1]
                run_task_from_file(train_path, test_path, label_col, task_epochs.get(task, 30))
        else:
            train_path = os.path.join(task_dir, f"{task}_train.csv")
            test_path  = os.path.join(task_dir, f"{task}_test.csv")
            df = pd.read_csv(test_path)
            label_col = df.columns[1]
            run_task_from_file(train_path, test_path, label_col, task_epochs.get(task, 30))

