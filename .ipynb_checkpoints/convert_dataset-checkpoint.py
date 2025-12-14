import pandas as pd
import json
import os
import argparse
from tqdm import tqdm

def load_sids(index_file):
    print(f"Loading SIDs from {index_file}...")
    with open(index_file, 'r') as f:
        raw_indices = json.load(f)
    sid_map = {int(k): "".join(v) for k, v in raw_indices.items()}
    return sid_map

def convert_to_sft_format_augmented(seq_data_file, sid_map, output_file, max_len=20):
    """
    使用滑动窗口进行数据增强
    """
    print(f"🚀 Loading sequence data from {seq_data_file}...")
    with open(seq_data_file, 'r') as f:
        data = json.load(f)
    
    processed_data = []
    
    print("✂️ 正在执行滑动窗口切分 (Data Augmentation)...")
    for row in tqdm(data):
        user_id = row['user_id']
        # 拿到完整序列：History + Val + Test (虽然训练不用Test，但为了增强可以利用前面的)
        # 这里为了严谨，只用 History + Val
        full_seq = row['history'] + [row['val_item']]
        
        # 过滤掉没有 SID 的物品
        valid_seq = [x for x in full_seq if x in sid_map]
        
        # 滑动窗口生成多条样本
        # 至少要有 3 个物品才能切：[1,2] -> 3
        if len(valid_seq) < 3:
            continue
            
        # 从第3个物品开始作为 Target
        for i in range(2, len(valid_seq)):
            target_id = valid_seq[i]
            # 取前面的作为历史，为了防止 Prompt 太长，截断一下 (比如只看最近 20 个)
            history_ids = valid_seq[:i][-max_len:]
            
            # 转 SID
            history_sids = [sid_map[x] for x in history_ids]
            target_sid = sid_map[target_id]
            
            processed_data.append({
                "user_id": user_id,
                "history_item_sid": str(history_sids),
                "item_sid": target_sid,
                "item_id": target_id
            })

    df = pd.DataFrame(processed_data)
    df.to_csv(output_file, index=False)
    print(f"✅ 数据增强完成！从 {len(data)} 个用户生成了 {len(df)} 条训练样本。")
    print(f"💾 保存到: {output_file}")

if __name__ == "__main__":
    # 路径配置
    seq_file = "./ml-100k/data/processed/ml100k/sequential_data.json"
    index_file = "./data/processed/ml100k/item_indices.json"
    # 注意：我们覆盖原来的 train_sft.csv
    out_file = "./ml-100k/data/processed/ml100k/train_sft.csv" 
    
    sid_map = load_sids(index_file)
    convert_to_sft_format_augmented(seq_file, sid_map, out_file)