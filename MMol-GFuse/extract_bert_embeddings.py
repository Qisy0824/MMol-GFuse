import os
import torch
from transformers import RobertaConfig, RobertaForMaskedLM
from PESmilesBert import SMILES_SPE_Tokenizer
from tqdm import tqdm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 设定路径
    base_path = os.path.dirname(os.path.abspath(__file__))  # 当前脚本所在目录
    model_path = os.path.join(base_path, "../pe_smiles_bert_1536_full")  # 预训练模型路径
    spe_file = os.path.join(base_path, "../dataset/SPE_ChEMBL.txt")  # SPE 词汇表
    vocab_file = os.path.join(base_path, "../dataset/vocab_spe.txt")  # 词汇表

    # 输入 SMILES 文件路径
    smiles_file = os.path.join(base_path, "../dataset/ChEMBL_Smiles.txt")
    output_embed_file = os.path.join(base_path, "../dataset/bert_embed_1536_full.pt")
    filtered_smiles_file = os.path.join(base_path, "../dataset/filtered_ChEMBL_Smiles_1536_full.txt")

    # 1) 加载 Tokenizer
    if os.path.exists(os.path.join(model_path, "tokenizer.json")):
        tokenizer = SMILES_SPE_Tokenizer.from_pretrained(model_path)
    else:
        tokenizer = SMILES_SPE_Tokenizer(
            vocab_file=vocab_file,
            spe_file=spe_file
        )

    # 2) 加载 RoBERTa 模型
    print(f"Loading model from {model_path}")
    config = RobertaConfig.from_pretrained(model_path)
    model = RobertaForMaskedLM.from_pretrained(model_path, config=config)

    model.to(device)
    model.eval()

    # 3) 读取 SMILES 数据
    print(f"Reading SMILES from {smiles_file}")
    with open(smiles_file, "r", encoding="utf-8") as f:
        smiles_list = [line.strip() for line in f if line.strip()]
    print(f"Total {len(smiles_list)} SMILES found.")

    embeddings_list = []
    processed_smiles = []

    print("Starting inference...")

    with open(filtered_smiles_file, "w", encoding="utf-8") as f_out:
        with torch.no_grad():
            for idx, smi in enumerate(tqdm(smiles_list, desc="Processing SMILES")):
                encoded = tokenizer.encode_plus(
                    smi,
                    max_length=512,  # 设定最大长度为 512
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                    return_attention_mask=True,
                    add_special_tokens=True
                )

                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)

                if input_ids.size(1) == 0:
                    continue

                outputs = model(input_ids=input_ids,
                                attention_mask=attention_mask,
                                output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]  # 提取最后一层的 hidden states
                cls_emb = last_hidden[:, 0, :].cpu()  # 提取 [CLS] token 作为分子表征

                embeddings_list.append(cls_emb)
                processed_smiles.append(smi)
                f_out.write(smi + "\n")

    # 拼接所有 embeddings
    all_embed = torch.cat(embeddings_list, dim=0)
    print("Final embeddings size:", all_embed.shape)

    # 存储 BERT embeddings
    torch.save({"embeddings": all_embed, "smiles": processed_smiles}, output_embed_file)
    print(f"Embeddings saved to {output_embed_file}")
    print(f"Filtered SMILES saved to {filtered_smiles_file}")


if __name__ == "__main__":
    main()
