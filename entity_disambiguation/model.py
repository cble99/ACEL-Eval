import torch
import torch.nn as nn
from transformers import BertModel


class EntityDisambiguationModel(nn.Module):
    """
    基于 BERT 的实体消歧二分类模型

    输入：
        1. 短文本 + 候选实体描述 拼接后的 BERT 输入
        2. 候选实体在输入序列中的 start / end 位置

    输出：
        候选实体为正确实体的概率得分
    """

    def __init__(self, bert_model_name="bert-base-chinese", dropout_prob=0.1):
        super(EntityDisambiguationModel, self).__init__()

        # 预训练 BERT 编码器
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        # dropout，防止过拟合
        self.dropout = nn.Dropout(dropout_prob)

        # 分类层：
        # 输入为 [CLS] 向量 + start 向量 + end 向量
        # 所以维度是 hidden_size * 3
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, 1)
        )

        # 二分类概率输出
        self.sigmoid = nn.Sigmoid()

    def forward(
            self,
            input_ids,
            attention_mask,
            token_type_ids=None,
            start_positions=None,
            end_positions=None,
            labels=None  # labels 可选，用于训练时计算损失
    ):
        """
        参数：
            input_ids:        [batch_size, seq_len]
            attention_mask:   [batch_size, seq_len]
            token_type_ids:   [batch_size, seq_len]
            start_positions:  [batch_size]
            end_positions:    [batch_size]

        返回：
            probs: [batch_size]
        """

        # BERT 编码输出
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # sequence_output: [batch_size, seq_len, hidden_size]
        sequence_output = outputs.last_hidden_state

        # CLS 向量: [batch_size, hidden_size]
        cls_output = sequence_output[:, 0, :]

        # 为了从 sequence_output 中取出每个样本对应的 start / end 向量，
        # 先构造 batch 维度索引
        batch_size = input_ids.size(0)
        batch_indices = torch.arange(batch_size, device=input_ids.device)

        # start 向量: [batch_size, hidden_size]
        start_output = sequence_output[batch_indices, start_positions, :]

        # end 向量: [batch_size, hidden_size]
        end_output = sequence_output[batch_indices, end_positions, :]

        # 拼接三个向量: [batch_size, hidden_size * 3]
        combined_output = torch.cat(
            [cls_output, start_output, end_output], dim=-1
        )

        combined_output = self.dropout(combined_output)

        # logits: [batch_size, 1]
        logits = self.classifier(combined_output)

        # Sigmoid 激活得到概率：probs = [batch_size]
        probs = self.sigmoid(logits).squeeze(-1)  # squeeze 去掉多余的维度

        # 如果输入了 labels，说明是训练阶段，计算损失
        if labels is not None:
            # 使用 Binary Cross-Entropy 损失
            loss_fn = nn.BCELoss()
            loss = loss_fn(probs, labels.float())  # labels 转换成 float
            return loss  # 返回损失值
        else:
            # 如果没有 labels，说明是推理阶段，返回概率值
            return probs
