import sys, os
from glob import glob
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from PESmilesBert import SMILES_SPE_Tokenizer
from transformers import RobertaConfig, RobertaForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from datasets import load_dataset

if __name__ == '__main__':

    os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"

    # 分词器加载和保存
    tokenizer = SMILES_SPE_Tokenizer(
        vocab_file="dataset/vocab_spe.txt",
        spe_file="dataset/SPE_ChEMBL.txt"
    )
    tokenizer_output_dir = "./pe_smiles_bert_1536_full/tokenizer"
    tokenizer.save_pretrained(tokenizer_output_dir)

    # 模型配置
    config = RobertaConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=514,
        num_attention_heads=24,
        num_hidden_layers=12,
        type_vocab_size=1,
        hidden_size=1536,
        intermediate_size=6144,
    )

    # 初始化模型
    model = RobertaForMaskedLM(config=config)
    print(f'模型参数总数: {model.num_parameters()}')

    # 加载 SMILES 文本数据
    dataset = load_dataset("text", data_files={"train": "dataset/ChEMBL_Smiles.txt"}, split="train")

    # Tokenize
    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding=False, max_length=512)

    tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    # MLM 任务用的 collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)

    # 训练参数
    training_args = TrainingArguments(
        output_dir="./pe_smiles_bert_1536_full",
        logging_dir='./logs_1536_full',
        logging_steps=50,
        warmup_steps=7400,
        learning_rate=1e-5,
        max_grad_norm=1.0,
        gradient_accumulation_steps=8,
        per_device_train_batch_size=16,
        num_train_epochs=10,
        weight_decay=0.01,
        save_total_limit=2,
        save_steps=100,
        disable_tqdm=False,
        fp16=True,
        dataloader_num_workers=2,
        group_by_length=True,
        seed=42
    )

    # 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator
    )

    # 自动寻找最新 checkpoint
    output_dir = training_args.output_dir
    checkpoints = sorted(glob(os.path.join(output_dir, "checkpoint-*")), key=lambda x: int(x.split("-")[-1]))
    if checkpoints:
        latest_checkpoint = checkpoints[-1]
        print(f"🔁 检测到 checkpoint，恢复训练自: {latest_checkpoint}")
        trainer.train(resume_from_checkpoint=latest_checkpoint)
    else:
        trainer.train()

    # 保存最终模型
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(tokenizer_output_dir)
