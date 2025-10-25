import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from PESmilesBert import SMILES_SPE_Tokenizer
from transformers import RobertaConfig, RobertaForMaskedLM, LineByLineTextDataset, DataCollatorForLanguageModeling, \
    Trainer, TrainingArguments


if __name__ == '__main__':

    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # 使用所有 GPU

    # 初始化分词器：这里使用 dataset 下的 vocab_spe.txt 和 SPE_ChEMBL.txt
    tokenizer = SMILES_SPE_Tokenizer(
        vocab_file="dataset/vocab_spe.txt",
        spe_file="dataset/SPE_ChEMBL.txt"
    )

    # 配置 RoBERTa 模型参数
    config = RobertaConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=514,
        num_attention_heads=16,  # 1024 / 16 = 64
        num_hidden_layers=12,
        type_vocab_size=1,
        hidden_size=1024,  # 升维到 1024
        intermediate_size=4096  # 通常是 hidden_size * 4
    )

    # 初始化 RoBERTa 模型用于 Masked Language Modeling (MLM)
    model = RobertaForMaskedLM(config=config)
    print(f'模型参数总数: {model.num_parameters()}')

    # 设置训练参数
    training_args = TrainingArguments(
        output_dir="pe_smiles_bert_training_1024_test",  # 输出目录
        logging_dir='./logs',
        logging_steps=100,
        warmup_steps=500,
        learning_rate=5e-5,
        gradient_accumulation_steps=10,
        per_device_train_batch_size=32,  # 降低 batch_size 以适应更大的模型
        num_train_epochs=10,
        weight_decay=0.01,
        save_total_limit=2,
        save_steps=500,
        disable_tqdm=False,
        fp16=True,  # 启用混合精度训练以节省内存
        dataloader_num_workers=4,  # 增加数据加载的并行度
        local_rank=-1,  # 分布式训练的本地 rank
        deepspeed=None,  # 可以使用 DeepSpeed 进行优化
    )

    # 构建数据 collator 用于 MLM 任务
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )

    # 加载训练数据集，使用 LineByLineTextDataset 对文本数据逐行处理
    train_dataset = LineByLineTextDataset(
        tokenizer=tokenizer,
        file_path="dataset/ChEMBL_Smiles_100k.txt",
        block_size=512
    )
    print(train_dataset)

    # 初始化 Trainer 并开始训练
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
    )

    trainer.train()
    trainer.save_model("./pe_smiles_bert")