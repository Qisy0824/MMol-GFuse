import torch
from transformers import RobertaConfig, RobertaForMaskedLM
from PESmilesBert import SMILES_SPE_Tokenizer
from rdkit import Chem
from SmilesPE.tokenizer import atomwise_tokenizer

# 设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载模型
model_path = "../PE-SMILES-BERT/pe_smiles_bert"
config = RobertaConfig.from_pretrained(model_path)
model = RobertaForMaskedLM.from_pretrained(model_path, config=config).to(device)
model.eval()

# 加载 Tokenizer
tokenizer = SMILES_SPE_Tokenizer(
    vocab_file="../dataset/vocab_spe.txt",
    spe_file="../dataset/SPE_ChEMBL.txt"
)


# 预处理 SMILES
def preprocess_smiles(smiles):
    tokens1 = atomwise_tokenizer(smiles)  # 确保是 list
    tokens2 = tokenizer.tokenize(smiles)  # 确保是 list
    tokenized = tokens1 + tokens2  # 直接连接两个分词结果

    print(f"Atomwise Tokenizer Output: {tokens1}")
    print(f"SPE Tokenizer Output: {tokens2}")

    input_ids = tokenizer.convert_tokens_to_ids(tokenized)
    return torch.tensor([input_ids]).to(device)


# 验证 SMILES
def is_valid_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


# 预测 SMILES
def predict_smiles(smiles):
    input_tensor = preprocess_smiles(smiles)

    with torch.no_grad():
        output = model(input_tensor).logits

    predicted_ids = torch.argmax(output, dim=-1)
    predicted_tokens = tokenizer.convert_ids_to_tokens(predicted_ids[0].cpu().numpy())

    # 处理输出
    predicted_smiles = "".join(predicted_tokens).replace(" ", "").split("[PAD]")[0]
    predicted_smiles = predicted_smiles.replace("[UNK]", "").strip()  # 移除 [UNK]

    # 过滤无效 SMILES
    if not is_valid_smiles(predicted_smiles):
        return "⚠️ 无效 SMILES: " + predicted_smiles
    return predicted_smiles


# 测试推理
if __name__ == "__main__":
    test_smiles_list = [
        "CCO",  # 乙醇
        "Cc1ccc2c(NCc3ccc(NC(=O)C4CCN(Cc5ccc(F)c(F)c5)CC4)cc3)nc(N(C)C)nc2c1",
        "O=C(NCc1ccccc1)C2CCCCC2",
    ]

    for smiles in test_smiles_list:
        predicted = predict_smiles(smiles)
        print(f"输入 SMILES: {smiles}")
        print(f"预测结果: {predicted}")
        print("-" * 50)
