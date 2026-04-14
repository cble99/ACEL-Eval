


from hyper_para import *
import time
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from torch.utils import data
import json
from tqdm import tqdm
from making_tagset import making_tagset

making_tagset = making_tagset(HyperPara["tags"], HyperPara["tagset_path"])

TagSet = open("tags/tagset.txt", "r", encoding="utf8").read().splitlines()    # 读取标记集
seg_pun = open("tags/segtag.txt", "r", encoding="utf8").read().splitlines()    # 读取标记集

ModelPath = HyperPara["modelpath"]    # Bert


TagSet = ["<PAD>", '[CLS]', '[SEP]'] + TagSet

Tag2Tid = {}
Tid2Tag = {}

for tid, tag in enumerate(TagSet):
    Tid2Tag[tid] = tag
    Tag2Tid[tag] = tid

def pad(eachli, maxsize):
    pad_re = []
    # print("eachli:", eachli)
    for eachli_li in eachli:
        padlen = maxsize - len(eachli_li)
        padlen = maxsize - len(eachli_li)
        eachli_li = eachli_li + [0] * padlen
        pad_re.append(eachli_li)
    return pad_re


# 定义数据集类
class nnDataset(Dataset):
    def __init__(self, fpath):
        tokenizer = BertTokenizer.from_pretrained(ModelPath)
        self.tokenizer = tokenizer
        # tokenizer2 = BertTokenizer.from_pretrained(ModelPath2)
        # self.tokenizer2 = tokenizer2
        max_len = 510
        self.max_len = max_len

        chas_total, tags_total = [], []

        # 读取数据文件
        paragraphs = open(fpath, "r", encoding="utf8").read().strip().replace("\r", "").split("\n\n")

        # for paragraph in tqdm(paragraphs, desc="Dataset making: paragraphs"):
        for paragraph in paragraphs:
            try:
                cha_li = [line.split("\t")[0] for line in paragraph.splitlines()]
                tag_li = [line.split("\t")[1] for line in paragraph.splitlines()]
            except:
                for line in paragraph.splitlines():
                    if len(line.split()) != 2:
                        print("no")

            cha_temp, tag_temp = [], []
            for cha, tag in zip(cha_li, tag_li):
                cha_temp.append(cha)
                tag_temp.append(tag)
                if len(cha_temp) >= max_len:
                    for seg in seg_pun:
                        try:
                            segidx = max_len - cha_temp[::-1].index(seg) - 1
                        except:
                            segidx = max_len
                    chas_total.append(cha_temp[:segidx + 1])
                    tags_total.append(tag_temp[:segidx + 1])
                    cha_temp = cha_temp[segidx + 1:]
                    tag_temp = tag_temp[segidx + 1:]
            if len(cha_temp) > 0:
                chas_total.append(cha_temp)
                tags_total.append(tag_temp)

        self.chas_total = chas_total
        self.tags_total = tags_total

    def __getitem__(self, idx):
        chas = ["[CLS]"] + self.chas_total[idx] + ["[SEP]"]
        tags = ["[CLS]"] + self.tags_total[idx] + ["[SEP]"]
        tokens = []

        # for char in tqdm(chas, desc="Dataset making: paragraphs"):
        for char in chas:
            token = self.tokenizer.tokenize(char) if char not in ("[CLS]", "[SEP]", "<PAD>") else char
            token = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(token, list):
                tokens.extend(token)
            else:
                tokens.append(token)

        tids = []
        for tag in tags:
            tids.append(Tag2Tid[tag])

        masks = [1] * len(tokens)

        return chas, tokens, tags, tids, masks

    def __len__(self):
        return len(self.chas_total)


def datapad(batch):
    chas = []
    toks = []
    tags = []
    tids = []
    masks = []
    for padeach in batch:
        chas.append(padeach[0])
        toks.append(padeach[1])
        tags.append(padeach[2])
        tids.append(padeach[3])
        masks.append(padeach[4])

    max_len = max([len(each) for each in toks])    # 获取最大长度
    toks = pad(toks, max_len)    # 填充数据
    tids = pad(tids, max_len)    # 填充数据
    toks = torch.LongTensor(toks)    # 转成LongTensor
    tids = torch.LongTensor(tids)    # 转成LongTensor
    masks = pad(masks, max_len)    # 填充数据
    masks = torch.ByteTensor(masks)    # 转成LongTensor

    return chas, toks, tags, tids, masks


if __name__ == "__main__":
    trainset = "../dataset/train_dataset1.txt"
    validset = "../dataset/test_dataset1.txt"
    batch_size = 16
    # epoch = 12
    # pts = "../checkpoints/"
    #
    # 加载训练集和测试集
    start_time = time.time()
    train_dataset = nnDataset(trainset)
    valid_dataset = nnDataset(validset)

    end_time = time.time()
    print(end_time - start_time)
    #
    train_dataset = data.DataLoader(dataset=validset,
                                    batch_size=batch_size,
                                    shuffle=False,
                                    num_workers=24, drop_last=False)
    #
    ok = 1