
import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class EntityDisambiguationDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_len=512):
        """
        初始化数据集
        参数:
            data_file: 预处理后的数据文件路径
            tokenizer: BERT的tokenizer
            max_len: 最大输入序列长度
        """
        self.data_file = data_file
        self.tokenizer = tokenizer
        self.max_len = max_len

        # 加载数据
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = [json.loads(line.strip()) for line in f.readlines()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        根据索引获取一个样本
        """
        sample = self.data[idx]
        text = sample['text']
        mention = sample['mention']
        entity_description = sample['entity_description']
        label = sample['label']
        start = sample['start']
        end = sample['end'] - 1  # -1 处理结束位置
        mention_uni = sample['mention_uni']
        entity_id = sample['entity_id']

        # 拼接文本和实体描述
        text_with_entity = f"{text} {entity_description}"

        # Tokenize文本与实体描述
        encoding = self.tokenizer(
            text_with_entity,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        # 获取实体的tokenized后start和end位置
        # start_position = encoding.char_to_token(start)
        # end_position = encoding.char_to_token(end)
        start_position = start + 1
        end_position = end + 1

        return {
            'mention_uni': mention_uni,
            'entity_id': entity_id,
            'input_ids': torch.squeeze(encoding['input_ids']),
            'attention_mask': torch.squeeze(encoding['attention_mask']),
            'token_type_ids': torch.squeeze(encoding['token_type_ids']),
            'start_positions': torch.tensor(start_position),
            'end_positions': torch.tensor(end_position),
            'labels': torch.tensor(label)
        }