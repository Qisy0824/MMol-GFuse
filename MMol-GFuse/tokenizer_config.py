import os
from PESmilesBert import SMILES_SPE_Tokenizer

# 设定路径
BASE_DIR = os.path.dirname(__file__)
TOKENIZER_SAVE_DIR = os.path.join(BASE_DIR, "../pe_smiles_bert_1536_full")  # Tokenizer 存放路径

# 手动初始化 tokenizer
tokenizer = SMILES_SPE_Tokenizer(
    vocab_file=os.path.join(BASE_DIR, "../dataset/vocab_spe.txt"),
    spe_file=os.path.join(BASE_DIR, "../dataset/SPE_ChEMBL.txt")
)

# 保存 tokenizer 到 pe_smiles_bert 目录
tokenizer.save_pretrained(TOKENIZER_SAVE_DIR)
print(f"Tokenizer saved at {TOKENIZER_SAVE_DIR}")
