import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

# 解决路径问题，确保正确加载数据集和模型
BASE_DIR = os.path.dirname(__file__)  # 获取当前脚本所在目录
pretrained_model_dir = os.path.join(BASE_DIR, "pe_smiles_bert")
data_file = os.path.join(BASE_DIR, "../dataset/tox21p53_cleaned.csv")

print("Pretrained model absolute path:", os.path.abspath(pretrained_model_dir))
print("Dataset path:", os.path.abspath(data_file))

class SmilesDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=128):
        self.smiles_list = dataframe['smiles'].tolist()
        self.labels = dataframe['label'].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        smiles = self.smiles_list[idx]
        label = self.labels[idx]
        encoding = self.tokenizer(
            smiles,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    try:
        import numpy as np
        logits = pred.predictions
        probs = torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()
        auc = roc_auc_score(labels, probs)
    except:
        auc = 0.0
    return {"accuracy": acc, "f1": f1, "roc_auc": auc}

def main():
    # 1. 读取数据
    df = pd.read_csv(data_file)
    print("Total data size:", len(df))
    train_df = df.sample(frac=0.8, random_state=42)
    temp_df = df.drop(train_df.index)
    val_df = temp_df.sample(frac=0.5, random_state=42)
    test_df = temp_df.drop(val_df.index)
    print(f"Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # 2. 加载分词器（无需指定 `vocab_file`，因为 `vocab.txt` 已经存在）
    tokenizer = BertTokenizer.from_pretrained(pretrained_model_dir)

    # 3. 加载预训练的 PE-SMILES-BERT 模型
    model = BertForSequenceClassification.from_pretrained(
        pretrained_model_dir,
        num_labels=2
    )

    # 4. 构建Dataset
    train_dataset = SmilesDataset(train_df, tokenizer, max_length=128)
    val_dataset = SmilesDataset(val_df, tokenizer, max_length=128)
    test_dataset = SmilesDataset(test_df, tokenizer, max_length=128)

    # 5. 训练参数
    training_args = TrainingArguments(
        output_dir="tox21_finetune_results_2",
        num_train_epochs=10,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc",
        greater_is_better=True,
        learning_rate=1e-5,
        seed=42
    )

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    # 7. 训练微调
    print("Starting Tox21 fine-tuning ...")
    trainer.train()

    # 8. 测试集评估
    print("Evaluating on test set ...")
    test_metrics = trainer.evaluate(test_dataset)
    print("Test metrics:", test_metrics)

if __name__ == "__main__":
    main()
