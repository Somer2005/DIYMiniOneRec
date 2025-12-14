import torch
from transformers import Trainer
import torch.nn.functional as F

class MiniOneRecTrainer(Trainer):
    """
    适配 MiniOneRec 的自定义 Trainer (简化兼容版)。
    修复了 transformers 新版本 compute_loss 参数不匹配的问题。
    """
    def __init__(self, reward_model_type="rule", item_indices=None, beta=0.1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reward_model_type = reward_model_type
        self.item_indices = item_indices
        self.beta = beta
        
    # 核心修复：添加了 num_items_in_batch=None 参数，防止新版 transformers 报错
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # 1. 正常的前向传播
        outputs = model(**inputs)
        
        # 2. 获取 Loss (暂时使用 Causal LM Loss 保证跑通)
        loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss

    def save_model(self, output_dir=None, _internal_call=False):
        if output_dir is None:
            output_dir = self.args.output_dir
        super().save_model(output_dir, _internal_call)
