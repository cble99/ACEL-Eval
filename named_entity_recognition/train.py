

from hyper_para import *
import time

import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter

from loaddata import Tid2Tag, Tag2Tid
from model import nnModel, device
from getPRF import getPRF
import os


# 训练函数
def Train(traindata, validdata, epoch, learning_rate=1e-2, threshold=0.8,
          pts="../checpoints/", tasktitle=""):
    if not os.path.exists(pts):
        os.mkdir(pts)

    HyperSave()

    basetags = HyperPara["tags"]
    basetags.remove("O")

    model = nnModel(Tag2Tid)    # 实例化模型
    print("模型初始化完成")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-5)    # 定义优化器

    f1_max = threshold    # 用指定f1值的阈值作为当前最大F1

    # if tasktitle == "":    # 如果没有指定title, 则用时间名称确定
    tasktitle += "Task" + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())

    writer = SummaryWriter("logs")    # 定义logs文件夹用于存放TensorBoard的记录

    globalstep = 0    # 全局步长用于TensorBoard的记录
    for i in range(epoch):
        print("==========epoch", i + 1, "==========")
        model.train()
        for step, batch in enumerate(traindata):
            chas, toks, tags, tids, masks = batch
            toks = toks.to(device)
            tids = tids.to(device)
            optimizer.zero_grad()
            loss = model(toks, tids)

            loss.backward()
            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=5)  # clip操作
            optimizer.step()

            # 打印step, loss
            if step % 10 == 0:
                print(f"step: {step}, loss: {loss.item()}")    # 输出步长和损失值
                writer.add_scalar(tasktitle + "-step:loss", loss, globalstep)    # 记录每步的loss值到TensorBoard
            globalstep += 1

        # 开始验证
        model.eval()
        chas_eval = []
        tags_eval = []
        outs_eval = []

        with torch.no_grad():    # 在无梯度情况下进行验证, 以避免梯度累积
            for step, batch in enumerate(validdata):
                chas, toks, tags, tids, masks = batch
                toks = toks.to(device)

                output = model(toks)    # 获得模型输出结果

                # print("chars:", chars)
                # print("tokens:", tokens.shape)
                # print("tags:", tags)
                # print("tids:", tids.shape)

                dim0, dim1 = toks.shape
                for e_i in range(dim0):
                    for e_j in range(dim1):
                        if e_j > len(chas[e_i]) - 1: continue
                        if chas[e_i][e_j] in ["[CLS]", "[SEP]", "<PAD>"]: continue
                        chas_eval.append(chas[e_i][e_j])
                        tags_eval.append(tags[e_i][e_j])
                        tid = output[e_i][e_j].item()
                        # print(output[e_i][e_j].int())
                        outs_eval.append(Tid2Tag[tid])


        p, r, f1 = getPRF(tags_eval, outs_eval)    # 计算PRF
        prf_result = getPRF(tags_eval, outs_eval, True, basetags)

        print("精确prf", prf_result)

        print(p, r, f1)
        torch.save(model.state_dict(), "{}/{}.cpt".format(pts, i + 1))  # 保存当前最大的pt

        # if f1 > f1_max:
        #     torch.save(model, "{}/{}.cpt".format(pts, i + 1))    # 保存当前最大的pt
        #     f1_max = f1    # 更新最大F1

        _p = "{:.4f}".format(p)
        _r = "{:.4f}".format(r)
        _f1 = "{:.4f}".format(f1)
        fo = open("{}/{}-P{}_R{}_F{}.txt".format(pts, i + 1, _p, _r, _f1), "w", encoding="utf-8")
        for char_each, tag_each, out_each in zip(chas_eval, tags_eval, outs_eval):
            fo.write(" ".join([char_each, tag_each, out_each]) + "\n")
        fo.close()

        writer.add_scalar(tasktitle + "-epoch:f", f1, i + 1)    # 记录每次迭代的F1值到TensorBoard

