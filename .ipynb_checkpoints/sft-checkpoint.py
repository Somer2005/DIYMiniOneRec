import os
import torch
import fire
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer, 
    TrainingArguments, 
    DataCollatorForSeq2Seq
)
from peft import (
    LoraConfig, 
    get_peft_model, 
    prepare_model_for_kbit_training, 
    TaskType
)
from data import SidSFTDataset 

def train(
    # === 核心路径参数 ===
    base_model: str = "",          # 模型路径
    data_path: str = "",           # 训练数据路径 (CSV)
    output_dir: str = "",          # 输出路径
    
    # === 训练超参 ===
    num_train_epochs: int = 3,
    per_device_train_batch_size: int = 4,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 1e-4,
    max_seq_length: int = 1024,
    logging_steps: int = 10,
    save_strategy: str = "epoch",
    
    # === LoRA 参数 ===
    use_lora: bool = True,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: list = ["q_proj", "k_proj", "v_proj", "o_proj"]
):
    # 1. 参数校验 (防止空路径报错)
    assert base_model, "❌ 错误: 必须指定 --base_model"
    assert data_path, "❌ 错误: 必须指定 --data_path"
    print(f"🚀 开始训练 SFT...")
    print(f"📂 模型: {base_model}")
    print(f"📂 数据: {data_path}")

    # 2. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # 训练通常用 right padding

    # 3. 加载数据集 (使用我们修改过的 SidSFTDataset)
    print("🛠️ 正在构建数据集...")
    train_dataset = SidSFTDataset(
        train_file=data_path,  # 这里把 data_path 传给 data.py
        tokenizer=tokenizer,
        max_len=max_seq_length,
        test=False
    )
    print(f"✅ 数据集构建完成，共 {len(train_dataset)} 条样本")

    # 4. 加载模型
    print("🧠 正在加载模型...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    # 5. 配置 LoRA (节省显存)
    if use_lora:
        print("🔧 启用 LoRA 微调...")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, 
            inference_mode=False, 
            r=lora_r, 
            lora_alpha=lora_alpha, 
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules
        )
        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

    # 6. 训练参数配置
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        save_strategy=save_strategy,
        save_total_limit=2,
        report_to="tensorboard",
        bf16=True if torch.cuda.is_bf16_supported() else False, # 3090/4090 支持 bf16
        fp16=False if torch.cuda.is_bf16_supported() else True,
        remove_unused_columns=False,
        dataloader_num_workers=0 # 避免多进程报错
    )

    # 7. 开始训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, pad_to_multiple_of=8)
    )

    print("🔥 Start Training!")
    trainer.train()
    
    # 8. 保存最终模型
    print(f"💾 保存模型到 {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    fire.Fire(train)