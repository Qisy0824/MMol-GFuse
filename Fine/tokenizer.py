from transformers import RobertaTokenizer

# 指定你的分词器词汇表和 merges 文件
tokenizer = RobertaTokenizer(vocab_file="../dataset/vocab_spe.txt", merges_file="../dataset/SPE_ChEMBL.txt")

# 保存到 pe_smiles_bert 目录
tokenizer.save_pretrained("../pe_smiles_bert")

print("Tokenizer saved successfully!")
