import random

import numpy as np

from hyper_para import *
import time

import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter

from loaddata import Tid2Tag, Tag2Tid
from loaddata import TagSet
from model import nnModel, device
from getPRF import getPRF
import os



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False



# Training function.
def Train(traindata, validdata, epoch, learning_rate=1e-2, threshold=0.8,
          pts="../checpoints/", tasktitle="", random_seed=42):

    set_seed(random_seed)

    if not os.path.exists(pts):
        os.mkdir(pts)

    HyperSave()

    basetags = sorted({
        tag.split("-", 1)[1]
        for tag in TagSet
        if "-" in tag and tag not in {"[CLS]", "[SEP]", "<PAD>"}
    })

    model = nnModel(Tag2Tid)    # Instantiate the model.
    print("Model initialized")
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-5)    # Define the optimizer.

    f1_max = threshold    # Use the provided threshold as the initial best F1.

    # If no task title is provided, append a timestamp.
    tasktitle += "Task" + time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())

    writer = SummaryWriter("logs")    # Store TensorBoard logs in the logs directory.

    globalstep = 0    # Global step counter for TensorBoard logging.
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
            nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), max_norm=5)  # Gradient clipping.
            optimizer.step()

            # Print the step and loss periodically.
            if step % 10 == 0:
                print(f"step: {step}, loss: {loss.item()}")    # Log the current step loss.
                writer.add_scalar(tasktitle + "-step:loss", loss, globalstep)    # Log step loss to TensorBoard.
            globalstep += 1

        # Start validation.
        model.eval()
        chas_eval = []
        tags_eval = []
        outs_eval = []

        with torch.no_grad():    # Disable gradients to avoid accumulation during evaluation.
            for step, batch in enumerate(validdata):
                chas, toks, tags, tids, masks = batch
                toks = toks.to(device)

                output = model(toks)    # Get model predictions.

                dim0, dim1 = toks.shape
                for e_i in range(dim0):
                    for e_j in range(dim1):
                        if e_j > len(chas[e_i]) - 1: continue
                        if chas[e_i][e_j] in ["[CLS]", "[SEP]", "<PAD>"]: continue
                        chas_eval.append(chas[e_i][e_j])
                        tags_eval.append(tags[e_i][e_j])
                        tid = output[e_i][e_j].item()
                        outs_eval.append(Tid2Tag[tid])


        p, r, f1 = getPRF(tags_eval, outs_eval)    # Compute PRF.
        prf_result = getPRF(tags_eval, outs_eval, True, basetags)

        print("Exact PRF", prf_result)

        print(p, r, f1)
        if f1 > f1_max:
            torch.save(model, "{}/{}.cpt".format(pts, i + 1))    # Save the best checkpoint so far.
            f1_max = f1    # Update the best F1.

        _p = "{:.4f}".format(p)
        _r = "{:.4f}".format(r)
        _f1 = "{:.4f}".format(f1)
        fo = open("{}/{}-P{}_R{}_F{}.txt".format(pts, i + 1, _p, _r, _f1), "w", encoding="utf-8")
        for char_each, tag_each, out_each in zip(chas_eval, tags_eval, outs_eval):
            fo.write(" ".join([char_each, tag_each, out_each]) + "\n")
        fo.close()

        writer.add_scalar(tasktitle + "-epoch:f", f1, i + 1)    # Log epoch F1 to TensorBoard.
