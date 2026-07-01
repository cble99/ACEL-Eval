

from hyper_para import *
import time

import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter

from loaddata import Tid2Tag, Tag2Tid
from model import nnModel, device
from getPRF import getPRF
import os


# Training function
def Train(traindata, validdata, epoch, learning_rate=1e-2, threshold=0.8,
          pts="../checpoints/", tasktitle=""):
    if not os.path.exists(pts):
        os.mkdir(pts)

    HyperSave()

    basetags = HyperPara["tags"]
    basetags.remove("O")

    model = nnModel(Tag2Tid)    # Instantiate the model
    print("Model initialized")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-5)    # Define the optimizer

    f1_max = threshold    # Use the provided threshold as the current best F1

    # if tasktitle == "":    # If no title is provided, use the timestamp
    tasktitle += "Task" + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())

    writer = SummaryWriter("logs")    # Use the logs directory for TensorBoard records

    globalstep = 0    # Global step counter for TensorBoard logging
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
            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=5)  # Gradient clipping
            optimizer.step()

            # Print the step and loss
            if step % 10 == 0:
                print(f"step: {step}, loss: {loss.item()}")    # Print step and loss
                writer.add_scalar(tasktitle + "-step:loss", loss, globalstep)    # Log step loss to TensorBoard
            globalstep += 1

        # Start validation
        model.eval()
        chas_eval = []
        tags_eval = []
        outs_eval = []

        with torch.no_grad():    # Validate without gradients to avoid accumulation
            for step, batch in enumerate(validdata):
                chas, toks, tags, tids, masks = batch
                toks = toks.to(device)

                output = model(toks)    # Get model outputs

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


        p, r, f1 = getPRF(tags_eval, outs_eval)    # Compute PRF
        prf_result = getPRF(tags_eval, outs_eval, True, basetags)

        print("Exact PRF", prf_result)

        print(p, r, f1)
        torch.save(model.state_dict(), "{}/{}.cpt".format(pts, i + 1))  # Save the current checkpoint

        # if f1 > f1_max:
        #     torch.save(model, "{}/{}.cpt".format(pts, i + 1))    # Save the current checkpoint
        #     f1_max = f1    # Update the best F1

        _p = "{:.4f}".format(p)
        _r = "{:.4f}".format(r)
        _f1 = "{:.4f}".format(f1)
        fo = open("{}/{}-P{}_R{}_F{}.txt".format(pts, i + 1, _p, _r, _f1), "w", encoding="utf-8")
        for char_each, tag_each, out_each in zip(chas_eval, tags_eval, outs_eval):
            fo.write(" ".join([char_each, tag_each, out_each]) + "\n")
        fo.close()

        writer.add_scalar(tasktitle + "-epoch:f", f1, i + 1)    # Log epoch F1 to TensorBoard
