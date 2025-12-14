import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import pandas as pd
from tqdm import tqdm
import argparse
import os
import numpy as np
import re

# ================= 核心工具函数 =================

def clean_prediction(pred_text):
    """
    强力清洗函数：从模型输出中提取标准 SID
    处理空格、换行、重复内容等问题。
    Input: " <a_12><b_34><c_56>\nNext item:"
    Output: "<a_12><b_34><c_56>"
    """
    if not isinstance(pred_text, str):
        return ""
        
    # 1. 基础清洗
    text = pred_text.strip()
    
    # 2. 使用正则表达式提取标准的 SID 格式 <a_x><b_y><c_z>
    # 这是最稳的方法，只要输出里包含 SID 就能抓出来
    pattern = r'(<a_\d+><b_\d+><c_\d+>)'
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    
    # 3. 如果正则没匹配到，尝试简单的截断（针对可能生成的非标准格式）
    text = text.split('\n')[0]  # 去掉换行后的废话
    text = text.split(' ')[0]   # 去掉空格后的废话
    return text.strip()

def calculate_metrics(candidates, target, k_list=[1, 3, 5, 10]):
    """
    计算 HR@K 和 NDCG@K
    candidates: List[str], 模型生成的 Top-K 预测列表
    target: str, 真实标签
    """
    metrics = {}
    
    # 寻找目标在候选列表中的排名（索引从0开始）
    try:
        # 使用精确匹配
        rank = candidates.index(target)
    except ValueError:
        rank = None

    for k in k_list:
        hr_key = f"HR@{k}"
        ndcg_key = f"NDCG@{k}"
        
        metrics[hr_key] = 0.0
        metrics[ndcg_key] = 0.0
        
        if rank is not None and rank < k:
            # 命中
            metrics[hr_key] = 1.0
            # NDCG = 1 / log2(rank + 2)
            metrics[ndcg_key] = 1.0 / np.log2(rank + 2)
            
    return metrics

# ================= 主评估逻辑 =================

def evaluate(model_path, data_path, base_model_name, sample_size):
    print(f"\n📊 [评估启动] 读取模型: {model_path}")
    print(f"📂 读取数据: {data_path}")
    
    # 1. 加载 Tokenizer
    print("⏳ 正在加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    
    # 2. 加载 Base Model
    print("⏳ 正在加载 Base Model (Qwen)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name, 
        device_map="auto", 
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    # 3. 加载 LoRA 权重
    print(f"⏳ 正在加载 LoRA 适配器...")
    try:
        model = PeftModel.from_pretrained(base_model, model_path)
    except Exception as e:
        print(f"⚠️ 警告: 无法加载 LoRA，将使用纯 Base Model 进行评估。错误: {e}")
        model = base_model
        
    model.eval()
    
    # 4. 读取与处理数据
    df = pd.read_csv(data_path)
    
    if sample_size > 0 and sample_size < len(df):
        print(f"⚠️ 快速模式: 仅随机采样 {sample_size} 条数据进行测试")
        test_samples = df.sample(sample_size, random_state=42)
    else:
        print(f"✅ 全量模式: 测试所有 {len(df)} 条数据")
        test_samples = df

    # 初始化指标统计
    ks = [1, 3, 5, 10]
    global_metrics = {f"{m}@{k}": 0.0 for m in ["HR", "NDCG"] for k in ks}
    total_samples = 0
    
    print("\n🚀 开始 Beam Search 推理 (Beam Size=10, Max Tokens=32)...")
    
    # 5. 循环推理
    for _, row in tqdm(test_samples.iterrows(), total=len(test_samples)):
        try:
            # 解析历史序列 (CSV里是字符串 "[...]")
            history_sids = eval(str(row['history_item_sid']))
        except:
            continue # 跳过坏数据
            
        history_str = ", ".join(history_sids)
        target_sid = str(row['item_sid']).strip() # 真实标签
        
        # 构造 Prompt (与训练时保持一致)
        prompt = f"User history: {history_str}\nNext item:"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        # 生成 (Beam Search)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,       # 增加长度，确保 SID 生成完整
                num_beams=10,            # Beam Search 宽度
                num_return_sequences=10, # 返回 Top 10
                pad_token_id=tokenizer.eos_token_id,
                early_stopping=True
            )
            
        # 解码并清洗
        candidates = []
        for output_ids in outputs:
            response = tokenizer.decode(output_ids, skip_special_tokens=True)
            raw_pred = response.replace(prompt, "") # 去掉 prompt 部分
            clean_pred = clean_prediction(raw_pred) # 强力清洗
            candidates.append(clean_pred)
            
        # 调试打印 (只打印前3条，看看格式对不对)
        if total_samples < 3:
            print(f"\n[Debug Sample {total_samples}]")
            print(f"Target: {target_sid}")
            print(f"Top-3 Preds: {candidates[:3]}")
            print(f"Cleaned properly? {'Yes' if candidates[0].startswith('<') else 'No'}")

        # 计算指标
        sample_metrics = calculate_metrics(candidates, target_sid, k_list=ks)
        
        for k, v in sample_metrics.items():
            global_metrics[k] += v
        total_samples += 1

    # 6. 打印最终结果
    print("\n" + "="*50)
    print(f"🏆 最终评估报告")
    print(f"📌 模型: {os.path.basename(model_path)}")
    print(f"📉 样本量: {total_samples}")
    print("-" * 50)
    print(f"{'Metric':<15} | {'Value':<10}")
    print("-" * 50)
    
    # 打印 HR 和 NDCG
    for k in [1, 3, 5, 10]:
        hr = global_metrics[f"HR@{k}"] / total_samples
        ndcg = global_metrics[f"NDCG@{k}"] / total_samples
        print(f"HR@{k:<2}           | {hr:.4f}")
    print("-" * 50)
    for k in [3, 5, 10]:
        ndcg = global_metrics[f"NDCG@{k}"] / total_samples
        print(f"NDCG@{k:<2}         | {ndcg:.4f}")
    print("="*50 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="LoRA 模型路径 (例如 ./output/ml100k_sft)")
    parser.add_argument("--data_path", type=str, default="./ml-100k/data/processed/ml100k/train_sft.csv", help="测试数据路径")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="基座模型名称")
    parser.add_argument("--sample", type=int, default=0, help="测试样本数 (0表示跑全量)")
    
    args = parser.parse_args()
    
    evaluate(args.model_path, args.data_path, args.base_model, args.sample)