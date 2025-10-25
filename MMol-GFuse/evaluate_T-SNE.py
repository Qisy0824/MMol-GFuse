import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score, mean_absolute_error, mean_squared_error, r2_score, davies_bouldin_score
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaModel
from PESmilesBert import SMILES_SPE_Tokenizer
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(__file__)
DATASET_DIR = os.path.abspath(os.path.join(BASE_DIR, "../evaluate_datasets"))
BERT_MODEL_DIR = os.path.join(BASE_DIR, "../pe_smiles_bert_1536_full")

classification_tasks = {'bace', 'bbbp', 'clintox', 'hiv', 'tox21', 'sider'}
regression_tasks = {'esol', 'freesolv', 'lipophilicity', 'qm9'}

# Load tokenizer and BERT model
tokenizer = SMILES_SPE_Tokenizer(
    vocab_file=os.path.join(BASE_DIR, "../dataset/vocab_spe.txt"),
    spe_file=os.path.join(BASE_DIR, "../dataset/SPE_ChEMBL.txt")
)
bert_model = RobertaModel.from_pretrained(BERT_MODEL_DIR)
bert_model.eval()


class BertOnlyDataset(Dataset):
    def __init__(self, df, label_col):
        self.smiles = df['smiles'].tolist() if 'smiles' in df.columns else df['mol'].tolist()
        self.labels = df[label_col].tolist()

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return self.smiles[idx], torch.tensor(self.labels[idx])


def evaluate_predictions(y_true, y_pred, task_type="classification"):
    if task_type == "classification":
        pred_class = y_pred.argmax(axis=1)
        probs = torch.softmax(torch.tensor(y_pred), dim=1)[:, 1].numpy()
        return {
            "accuracy": accuracy_score(y_true, pred_class),
            "f1": f1_score(y_true, pred_class, average='weighted'),
            "roc_auc": roc_auc_score(y_true, probs),
            "prc_auc": average_precision_score(y_true, probs)
        }
    else:
        return {
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred)
        }


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, x):
        return self.fc(x)


def visualize_tsne(embeddings, labels, task_name, mode="learned", smiles_list=None):
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    tsne_result = tsne.fit_transform(embeddings)
    db_index = davies_bouldin_score(tsne_result, labels)

    df = pd.DataFrame({
        'tsne_1': tsne_result[:, 0],
        'tsne_2': tsne_result[:, 1],
        'label': labels
    })
    if smiles_list is not None:
        df['smiles'] = smiles_list
    df.to_csv(f'{task_name}_tsne_{mode}.csv', index=False)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=tsne_result[:, 0],
        y=tsne_result[:, 1],
        hue=labels,
        palette='coolwarm',
        alpha=0.7,
        edgecolor='k',
        linewidth=0.3
    )
    plt.title(f'{mode.capitalize()} Representation (DB index: {db_index:.2f})')
    plt.xlabel('t-SNE dim 1')
    plt.ylabel('t-SNE dim 2')
    plt.legend(title='Label', loc='best')
    plt.tight_layout()
    plt.savefig(f'{task_name}_tsne_{mode}.png', dpi=300)
    plt.close()


def run_task(task_name, subtask=None):
    print(f"\nRunning Task: {task_name} {subtask if subtask else ''}")
    task_dir = os.path.join(DATASET_DIR, task_name)
    prefix = task_name if subtask is None else subtask

    train_df = pd.read_csv(os.path.join(task_dir, f"{prefix}_train.csv"))
    valid_df = pd.read_csv(os.path.join(task_dir, f"{prefix}_valid.csv"))
    test_df = pd.read_csv(os.path.join(task_dir, f"{prefix}_test.csv"))
    all_df = pd.concat([train_df, valid_df, test_df], ignore_index=True)

    label_col = {
        "bace": "Class", "bbbp": "p_np", "clintox": "CT_TOX", "hiv": "HIV_active",
        "lipophilicity": "exp", "esol": "ESOL predicted log solubility in mols per litre",
        "freesolv": "calc"
    }.get(task_name, subtask)

    task_type = "classification" if task_name in classification_tasks else "regression"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hidden_size = bert_model.config.hidden_size
    n_classes = 2 if task_type == "classification" else 1
    head = MLP(in_dim=hidden_size, out_dim=n_classes).to(device)

    optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss() if task_type == "classification" else nn.MSELoss()

    train_loader = DataLoader(BertOnlyDataset(train_df, label_col), batch_size=32, shuffle=True)

    bert_model.to(device)

    for epoch in range(50):
        head.train()
        for smiles, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            bert_feats = []
            for s in smiles:
                encoded = tokenizer(s, return_tensors='pt', truncation=True, padding='max_length', max_length=128)
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.no_grad():
                    output = bert_model(**encoded).last_hidden_state
                    pooled = output.mean(dim=1)
                bert_feats.append(pooled)
            bert_feats = torch.cat(bert_feats, dim=0)

            labels = labels.to(device)
            preds = head(bert_feats).squeeze()
            loss = criterion(preds, labels.float() if task_type == "regression" else labels.long())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    head.eval()
    all_preds, all_labels, all_embeddings, all_smiles = [], [], [], []
    with torch.no_grad():
        for smiles, labels in DataLoader(BertOnlyDataset(all_df, label_col), batch_size=32, shuffle=False):
            bert_feats = []
            for s in smiles:
                encoded = tokenizer(s, return_tensors='pt', truncation=True, padding='max_length', max_length=128)
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with torch.no_grad():
                    output = bert_model(**encoded).last_hidden_state
                    pooled = output.mean(dim=1)
                bert_feats.append(pooled)
            bert_feats = torch.cat(bert_feats, dim=0)

            preds = head(bert_feats).squeeze().cpu()
            all_preds.append(preds.unsqueeze(0) if preds.ndim == 0 else preds)
            all_labels.append(labels)
            all_embeddings.append(bert_feats.cpu())
            all_smiles.extend(smiles)

    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    metrics = evaluate_predictions(y_true, y_pred, task_type)

    print(f"Results for {prefix}:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    if task_type == "classification":
        all_embeddings = torch.cat(all_embeddings).numpy()
        all_labels = torch.cat(all_labels).numpy()
        visualize_tsne(all_embeddings, all_labels, task_name, mode="learned", smiles_list=all_smiles)

        # 初始表征
        initial_embeddings = []
        with torch.no_grad():
            for s in all_smiles:
                encoded = tokenizer(s, return_tensors='pt', truncation=True, padding='max_length', max_length=128)
                input_ids = encoded['input_ids'].to(device)
                embed = bert_model.embeddings(input_ids)
                pooled = embed.mean(dim=1).squeeze(0).cpu()
                initial_embeddings.append(pooled)
        initial_embeddings = torch.stack(initial_embeddings).numpy()
        visualize_tsne(initial_embeddings, all_labels, task_name, mode="initial", smiles_list=all_smiles)


if __name__ == "__main__":
    selected_datasets = ["clintox"]
    for dataset in selected_datasets:
        dataset_path = os.path.join(DATASET_DIR, dataset)
        if not os.path.isdir(dataset_path):
            print(f"\u26a0\ufe0f Skipping: {dataset} folder not found")
            continue
        run_task(dataset)