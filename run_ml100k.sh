export HF_ENDPOINT=https://hf-mirror.com

accelerate launch --num_processes 1 sft.py     --base_model "Qwen/Qwen2.5-0.5B-Instruct"     --data_path "./ml-100k/data/processed/ml100k/train_sft.csv"     --output_dir "./output/ml100k_sft_aug"     --num_train_epochs 2     --per_device_train_batch_size 4     --gradient_accumulation_steps 8     --learning_rate 1e-4     --logging_steps 50     --save_strategy "epoch"     --use_lora True     --lora_r 16     --lora_alpha 32     --lora_target_modules '["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]'
