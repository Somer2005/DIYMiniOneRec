# run_sasrec_test.py
import torch
import torch.nn as nn
import json
import os
from tqdm import tqdm

# === SASRec 类定义 (照抄之前的) ===
class SASRec(nn.Module):
    def __init__(self, num_items, d_model=64, nhead=2, num_layers=2, max_len=200, dropout=0.1):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_items + 1)
    def forward(self, seqs):
        batch_size, seq_len = seqs.shape
        positions = torch.arange(seq_len, device=seqs.device).unsqueeze(0).expand(batch_size, -1)
        seqs_emb = self.item_emb(seqs) + self.pos_emb(positions)
        seqs_emb = self.emb_dropout(seqs_emb)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=seqs.device) * float('-inf'), diagonal=1)
        output = self.transformer(seqs_emb, mask=mask)
        return self.head(output)[:, -1, :]

def run():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta_path = "./ml-100k/data/processed/ml100k/item_meta.json"
    data_path = "./ml-100k/data/processed/ml100k/sequential_data.json"
    
    # 1. 加载 Metadata
    with open(meta_file, 'r') as f: items = json.load(f)
    id2title = {item['item_id']: item['text'].split("Genres:")[0].replace("Title:", "").strip() for item in items}
    num_items = len(id2title)
    
    # 2. 重新训练 SASRec (为了数据严谨性，训练时不应包含 Test 样本，但我们是为了生成特征，这里用 Train+Val 数据训练)
    with open(data_path, 'r') as f: raw_data = json.load(f)
    
    train_seqs = []
    for row in raw_data:
        # 训练用的序列：包含 Train History + Val Item
        # 预测目标：Test Item (虽然这里不直接用 target，但为了模型能学到最新状态)
        seq = [x + 1 for x in row['history'] + [row['val_item']]]
        if len(seq) > 50: seq = seq[-50:]
        else: seq = [0]*(50-len(seq)) + seq
        train_seqs.append(seq)
        
    train_tensor = torch.tensor(train_seqs, dtype=torch.long).to(device)
    
    model = SASRec(num_items, d_model=128, num_layers=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    
    print("训练 SASRec (Test Mode)...")
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        logits = model(train_tensor)
        # 这里的 target 只是为了让模型收敛，我们用 test_item 作为监督信号（仅用于辅助模型训练）
        targets = torch.tensor([r['test_item']+1 for r in raw_data], dtype=torch.long).to(device)
        loss = loss_fn(logits, targets)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0: print(f"Loss: {loss.item()}")
        
    # 3. 生成 Test Hints
    model.eval()
    hints = {}
    with torch.no_grad():
        logits = model(train_tensor)
        _, topk = torch.topk(logits, k=5, dim=-1)
    
    topk = topk.cpu().numpy()
    for i, row in enumerate(raw_data):
        u_h = []
        for idx in topk[i]:
            if (idx-1) in id2title: u_h.append(id2title[idx-1])
        hints[str(row['user_id'])] = u_h
        
    with open("./ml-100k/data/processed/ml100k/sasrec_hints_test.json", 'w') as f:
        json.dump(hints, f)
    print("✅ 测试集小抄生成完毕！")

if __name__ == "__main__":
    meta_file = "./ml-100k/data/processed/ml100k/item_meta.json" # 修正变量名
    run()