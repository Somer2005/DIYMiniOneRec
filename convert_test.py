import pandas as pd
import json
import os
import argparse
from tqdm import tqdm

def load_sids(index_file):
    print(f"Loading SID map from {index_file}...")
    with open(index_file, 'r') as f:
        raw_indices = json.load(f)
    # 确保 Key 是 int，Value 是拼接好的字符串
    sid_map = {int(k): "".join(v) for k, v in raw_indices.items()}
    return sid_map

def convert_to_test(seq_data_file, sid_map, output_file, meta_file):
    print("🚀 正在构建测试集 (Test Set)...")
    with open(seq_data_file, 'r') as f:
        data = json.load(f)
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    processed_data = []
    
    for row in tqdm(data):
        # 训练集历史: [A, B, C] -> 预测 D (Val)
        # 测试集历史: [A, B, C, D] -> 预测 E (Test)
        
        history_ids = row['history'] + [row['val_item']] # 把验证集物品加到历史里
        target_id = row['test_item']                     # 目标变成测试集物品
        
        # 转 SID
        # 这里 sid_map 已经是字典了，i 是整数，不会再报错
        history_sids = [sid_map[i] for i in history_ids if i in sid_map]
        
        if target_id not in sid_map: continue
        target_sid = sid_map[target_id]
        
        processed_data.append({
            "user_id": row['user_id'],
            "history_item_sid": str(history_sids),
            "item_sid": target_sid,
            "history_item_id_list": history_ids 
        })

    df = pd.DataFrame(processed_data)
    df.to_csv(output_file, index=False)
    print(f"✅ 测试集已保存: {output_file} (共 {len(df)} 条)")

if __name__ == "__main__":
    # 1. 定义路径
    seq_file = "./ml-100k/data/processed/ml100k/sequential_data.json"
    index_file = "./data/processed/ml100k/item_indices.json"
    out_file = "./ml-100k/data/processed/ml100k/test_sft.csv"
    meta_file = "./ml-100k/data/processed/ml100k/item_meta.json"
    
    # 2. 【关键修正】先加载 SID 字典！
    sid_map_dict = load_sids(index_file)
    
    # 3. 传入字典，而不是路径字符串
    convert_to_test(
        seq_file,
        sid_map_dict, # 传字典
        out_file,
        meta_file
    )