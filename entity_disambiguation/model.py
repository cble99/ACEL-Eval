import torch
import torch.nn as nn
from transformers import BertModel


class EntityDisambiguationModel(nn.Module):
    """
    BERT-based binary classification model for entity disambiguation

    Inputs:
        1. BERT input formed by concatenating the short text and the candidate entity description
        2. Start / end positions of the candidate entity in the input sequence

    Output:
        Probability score that the candidate entity is the correct entity
    """

    def __init__(self, bert_model_name="bert-base-chinese", dropout_prob=0.1):
        super(EntityDisambiguationModel, self).__init__()

        # Pretrained BERT encoder
        self.bert = BertModel.from_pretrained(bert_model_name)
        hidden_size = self.bert.config.hidden_size

        # Dropout to reduce overfitting
        self.dropout = nn.Dropout(dropout_prob)

        # Classification head:
        # The input is [CLS] vector + start vector + end vector
        # So the dimension is hidden_size * 3
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, 1)
        )

        # Binary probability output
        self.sigmoid = nn.Sigmoid()

    def forward(
            self,
            input_ids,
            attention_mask,
            token_type_ids=None,
            start_positions=None,
            end_positions=None,
            labels=None  # Optional labels for loss computation during training
    ):
        """
        Args:
            input_ids:        [batch_size, seq_len]
            attention_mask:   [batch_size, seq_len]
            token_type_ids:   [batch_size, seq_len]
            start_positions:  [batch_size]
            end_positions:    [batch_size]

        Returns:
            probs: [batch_size]
        """

        # BERT encoding output
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # sequence_output: [batch_size, seq_len, hidden_size]
        sequence_output = outputs.last_hidden_state

        # CLS vector: [batch_size, hidden_size]
        cls_output = sequence_output[:, 0, :]

        # Build batch indices first so we can extract each sample's start/end vectors
        batch_size = input_ids.size(0)
        batch_indices = torch.arange(batch_size, device=input_ids.device)

        # Start vector: [batch_size, hidden_size]
        start_output = sequence_output[batch_indices, start_positions, :]

        # End vector: [batch_size, hidden_size]
        end_output = sequence_output[batch_indices, end_positions, :]

        # Concatenate the three vectors: [batch_size, hidden_size * 3]
        combined_output = torch.cat(
            [cls_output, start_output, end_output], dim=-1
        )

        combined_output = self.dropout(combined_output)

        # logits: [batch_size, 1]
        logits = self.classifier(combined_output)

        # Apply sigmoid to obtain probabilities: probs = [batch_size]
        probs = self.sigmoid(logits).squeeze(-1)  # Squeeze the extra dimension

        # If labels are provided, compute the training loss
        if labels is not None:
            # Use binary cross-entropy loss
            loss_fn = nn.BCELoss()
            loss = loss_fn(probs, labels.float())  # Convert labels to float
            return loss  # Return the loss
        else:
            # Otherwise, return the probability scores for inference
            return probs
