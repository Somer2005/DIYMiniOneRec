import collections
import json
import logging
import argparse
import numpy as np
import torch
from time import time
from torch import optim
from tqdm import tqdm
from torch.utils.data import DataLoader
import os

# 引用你项目里的模块
from datasets import EmbDataset
from models.rqvae import RQVAE

def parse_args():
    parser = argparse.ArgumentParser(description="Generate Indices with Collision Resolution")
    
    # 核心路径参数
    parser.add_argument("--data_path", type=str, required=True, help="Path to embeddings (.npy)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save indices (.json)")
    
    # 模型架构参数
    parser.add_argument('--num_emb_list', type=int, nargs='+', default=[256, 256, 256])
    parser.add_argument('--e_dim', type=int, default=32)
    parser.add_argument('--layers', type=int, nargs='+', default=[2048, 1024, 512, 256])
    
    # 其他参数
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    # 原始参数保留
    parser.add_argument("--dropout_prob", type=float, default=0.0)
    parser.add_argument("--bn", type=bool, default=False)
    parser.add_argument("--loss_type", type=str, default="mse")
    parser.add_argument("--quant_loss_weight", type=float, default=1.0)
    parser.add_argument("--kmeans_init", type=bool, default=False)
    parser.add_argument("--kmeans_iters", type=int, default=100)
    parser.add_argument('--sk_epsilons', type=float, nargs='+', default=[0.0, 0.0, 0.0])
    parser.add_argument("--sk_iters", type=int, default=50)

    return parser.parse_args()

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item == tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []
    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

def main():
    args = parse_args()
    print(f"Loading data from: {args.data_path}")
    print(f"Loading model from: {args.model_path}")
    
    device = torch.device(args.device)

    # 1. 加载 Checkpoint (修复 PyTorch 2.6+ 报错)
    # 必须显式设置 weights_only=False 才能加载包含 args 等非 tensor 对象的 checkpoint
    try:
        ckpt = torch.load(args.model_path, map_location='cpu', weights_only=False)
    except TypeError:
        # 兼容旧版本 PyTorch (没有 weights_only 参数的情况)
        ckpt = torch.load(args.model_path, map_location='cpu')
    
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt

    # 2. 准备数据
    data_obj = EmbDataset(args.data_path)
    
    # 3. 初始化模型
    model = RQVAE(
        in_dim=data_obj.dim,
        num_emb_list=args.num_emb_list,
        e_dim=args.e_dim,
        layers=args.layers,
        dropout_prob=args.dropout_prob,
        bn=args.bn,
        loss_type=args.loss_type,
        quant_loss_weight=args.quant_loss_weight,
        kmeans_init=args.kmeans_init,
        kmeans_iters=args.kmeans_iters,
        sk_epsilons=args.sk_epsilons,
        sk_iters=args.sk_iters,
    )

    # 4. 加载权重
    load_msg = model.load_state_dict(state_dict, strict=False)
    print(f"Model loaded: {load_msg}")
    
    model = model.to(device)
    model.eval()

    # 5. 开始推理
    data_loader = DataLoader(
        data_obj,
        num_workers=args.num_workers,
        batch_size=args.batch_size, 
        shuffle=False,
        pin_memory=True
    )

    all_indices = []
    all_indices_str = []
    prefix = ["<a_{}>", "<b_{}>", "<c_{}>", "<d_{}>", "<e_{}>"]

    print("Initial Inference...")
    for d in tqdm(data_loader):
        d = d.to(device)
        indices = model.get_indices(d, use_sk=False)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for index in indices:
            code = []
            for i, ind in enumerate(index):
                code.append(prefix[i].format(int(ind)))

            all_indices.append(code)
            all_indices_str.append(str(code))

    all_indices = np.array(all_indices, dtype=object)
    all_indices_str = np.array(all_indices_str)

    # 6. 处理冲突 (Collision Resolution)
    for vq in model.rq.vq_layers[:-1]:
        vq.sk_epsilon = 0.0
    
    if model.rq.vq_layers[-1].sk_epsilon == 0.0:
        model.rq.vq_layers[-1].sk_epsilon = 0.003

    tt = 0
    print("Start Collision Resolution Loop...")
    
    while True:
        if tt >= 20 or check_collision(all_indices_str):
            break

        collision_item_groups = get_collision_item(all_indices_str)
        print(f"Iter {tt}: Found {len(collision_item_groups)} groups of colliding items.")
        
        for collision_items in collision_item_groups:
            d = data_obj[collision_items].to(device)

            indices = model.get_indices(d, use_sk=True)
            indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
            
            for item_idx_in_group, index in enumerate(indices):
                item_global_idx = collision_items[item_idx_in_group]
                
                code = []
                for i, ind in enumerate(index):
                    code.append(prefix[i].format(int(ind)))

                all_indices[item_global_idx] = code
                all_indices_str[item_global_idx] = str(code)
        tt += 1

    # 7. 统计结果
    print("="*30)
    print("All indices number: ", len(all_indices))
    print("Max number of conflicts: ", max(get_indices_count(all_indices_str).values()))
    
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    if tot_item > 0:
        print("Final Collision Rate: {:.4f}".format((tot_item - tot_indice) / tot_item))
    else:
        print("Final Collision Rate: 0.0000")
    print("="*30)

    # 8. 保存 JSON
    all_indices_dict = {}
    for item, indices in enumerate(all_indices):
        all_indices_dict[str(item)] = list(indices)

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    with open(args.output_path, 'w') as fp:
        json.dump(all_indices_dict, fp, indent=2)
        
    print(f"✅ Saved SIDs to {args.output_path}")

if __name__ == '__main__':
    main()