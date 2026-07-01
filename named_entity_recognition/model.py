
from hyper_para import *
import torch
import torch.nn as nn
from pytorch_pretrained_bert import BertModel
from loaddata import ModelPath, Tag2Tid
import crf

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"


# Select the device based on availability
if torch.cuda.is_available():
    device = "cuda"  # GPU
elif torch.backends.mps.is_available():
    device = "mps"  # Apple Silicon
else:
    device = "cpu"  # CPU

# device = "cpu"

print(device)


class nnModel(nn.Module):
    # BERT-BiLSTM-CRF
    def __init__(self, hidden_dim=150):
        super(nnModel, self).__init__()
        self.tag_to_ix = Tag2Tid
        self.tagset_size = len(self.tag_to_ix)
        self.device = device

        # BERT encoder
        self.bert1 = BertModel.from_pretrained(ModelPath)

        # BiLSTM
        hidden_dim = HyperPara["hidden_dim"]
        self.hidden_dim = hidden_dim
        self.bilstm = nn.LSTM(bidirectional=True, num_layers=3, input_size=768, hidden_size=hidden_dim // 2,
                              batch_first=True, dropout=0.5)
        self.fc = nn.Linear(hidden_dim, self.tagset_size)

        # CRF
        self.start_label_id = self.tag_to_ix['[CLS]']
        self.end_label_id = self.tag_to_ix['[SEP]']
        self.crf = crf.CRF(self.tagset_size, self.start_label_id, self.end_label_id, self.device)

    def _bert_enc1(self, x):
        with torch.no_grad():
            try:
                encoded_layer, _ = self.bert1(x)
                enc = encoded_layer[-1]
            except:
                a = 1
        return enc

    def _get_lstm_features(self, embeds):
        enc, _ = self.bilstm(embeds)
        lstm_feats = self.fc(enc)
        return lstm_feats  # [8, 75, 16]

    def forward(self, toks, tids=None):
        embeds = self._bert_enc1(toks)  # [8, 75, 768]
        feats = self._get_lstm_features(embeds)  # [8, 180,768]

        if tids is None:
            return self.crf.decode(feats)
        else:
            return self.crf.getloss(feats, tids)
