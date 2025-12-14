import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import pandas as pd
from tqdm import tqdm
import argparse
import os
import numpy as np
import re
import json

# ================= 清洗与指标计算 (保持不变) =================
def clean_prediction(pred_text):
    if not isinstance(pred_text, str): return ""
    text = pred_text.strip()
    pattern = r'(<a_\d+><b_\d+><c_\d+>)'
    match = re.search(pattern, text)
    if match: return match.group(1)
    text = text.split('\n')[0].split(' ')[0]
    return text.strip()

def calculate_metrics(candidates, target, k_list=[1, 3, 5, 10]):
    metrics = {}
    try:
        rank = candidates.index(target)
    except ValueError:
        rank = None
    for k in k_list:
        hr_key = f"HR@{k}"
        ndcg_key = f"NDCG@{k}"
        metrics[hr_key] = 0.0
        metrics[ndcg_key] = 0.0
        if rank is not None and rank < k:
            metrics[hr_key] = 1.0
            metrics[ndcg_key] = 1.0 / np.log2(rank + 2)
    return metrics

# ================= 魔改后的评估逻辑 =================
def evaluate(model_path, data_path, hints_path, base_model_name, sample_size):
    print(f"\n📊 [SASRec增强评估] 读取模型: {model_path}")
    print(f"📂 读取数据: {data_path}")
    print(f"🧠 读取小抄: {hints_path}")
    
    # 1. 加载小抄
    with open(hints_path, 'r') as f:
        sasrec_hints = json.load(f)
    print(f"✅ 已加载 {len(sasrec_hints)} 条 SASRec 建议")

    # 2. 加载模型
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    try:
        model = PeftModel.from_pretrained(base_model, model_path)
    except:
        model = base_model
    model.eval()
    
    # 3. 准备数据
    df = pd.read_csv(data_path)
    if sample_size > 0: df = df.sample(sample_size, random_state=42)
    
    ks = [1, 3, 5, 10]
    global_metrics = {f"{m}@{k}": 0.0 for m in ["HR", "NDCG"] for k in ks}
    total = 0
    
    print("\n🚀 开始带小抄的推理 (Beam=10)...")
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        try:
            history_sids = eval(str(row['history_item_sid']))
        except: continue
            
        history_str = ", ".join(history_sids)
        target_sid = str(row['item_sid']).strip()
        user_id = str(row['user_id'])
        
        # === 关键修改：注入 SASRec 提示 ===
        hints = sasrec_hints.get(user_id, [])
        if hints:
            hints_str = ", ".join(hints)
            # Prompt 必须和训练时一模一样！
            prompt = (
                f"User history: {history_str}\n"
                f"Reference Suggestions: {hints_str}\n"
                f"Next item:"
            )
        else:
            prompt = f"User history: {history_str}\nNext item:"
            
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=32,
                num_beams=10, 
                num_return_sequences=10, 
                pad_token_id=tokenizer.eos_token_id,
                early_stopping=True
            )
            
        candidates = []
        for output_ids in outputs:
            response = tokenizer.decode(output_ids, skip_special_tokens=True)
            raw_pred = response.replace(prompt, "")
            candidates.append(clean_prediction(raw_pred))
            
        metrics = calculate_metrics(candidates, target_sid, ks)
        for k, v in metrics.items(): global_metrics[k] += v
        total += 1

    print("\n" + "="*50)
    print(f"🏆 SASRec增强版 最终结果 (样本: {total})")
    print(f"📌 模型: {os.path.basename(model_path)}")
    print("-" * 50)
    for k in [1, 3, 5, 10]:
        hr = global_metrics[f"HR@{k}"] / total
        print(f"HR@{k:<2}   | {hr:.4f}")
    print("-" * 50)
    for k in [3, 5, 10]:
        ndcg = global_metrics[f"NDCG@{k}"] / total
        print(f"NDCG@{k:<2} | {ndcg:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    # 下面这两个路径通常不需要改，除非你移动了文件
    parser.add_argument("--data_path", type=str, default="./ml-100k/data/processed/ml100k/train_sft.csv")
    parser.add_argument("--hints_path", type=str, default="./ml-100k/data/processed/ml100k/sasrec_hints.json")
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()
    
    evaluate(args.model_path, args.data_path, args.hints_path, "Qwen/Qwen2.5-0.5B-Instruct", args.sample)