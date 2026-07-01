
import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer

class EntityDisambiguationDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_len=512):
        """
        Initialize the dataset.
        Args:
            data_file: Path to the preprocessed data file.
            tokenizer: BERT tokenizer.
            max_len: Maximum input sequence length.
        """
        self.data_file = data_file
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Load data
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = [json.loads(line.strip()) for line in f.readlines()]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Fetch one sample by index.
        """
        sample = self.data[idx]
        text = sample['text']
        mention = sample['mention']
        entity_description = sample['entity_description']
        label = sample['label']
        start = sample['start']
        end = sample['end'] - 1  # Subtract 1 to convert to an inclusive end position
        mention_uni = sample['mention_uni']
        entity_id = sample['entity_id']

        # Concatenate the text and entity description
        text_with_entity = f"{text} {entity_description}"

        # Tokenize the text and entity description
        encoding = self.tokenizer(
            text_with_entity,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )

        # Get the tokenized start and end positions of the entity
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
