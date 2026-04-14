import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import BertTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.tensorboard import SummaryWriter  # 导入 TensorBoard
import os
from collections import defaultdict


def compute_metrics_by_mention(mention_unis, entity_ids, scores, labels):
    """
    按 mention_uni 分组后计算实体链接任务的评估指标

    逻辑：
    1. 对每个 mention_uni，找到预测分数最高的候选实体作为预测实体
    2. 找到该 mention_uni 中 label==1 的候选实体作为真实实体
    3. 比较预测 entity_id 与真实 entity_id 是否一致
    4. 在 mention 粒度上计算 Accuracy / Precision / Recall / F1
    """
    grouped = defaultdict(list)

    for mention_uni, entity_id, score, label in zip(mention_unis, entity_ids, scores, labels):
        grouped[mention_uni].append({
            "entity_id": str(entity_id),
            "score": float(score),
            "label": int(label)
        })

    y_true = []
    y_pred = []

    for mention_uni, candidates in grouped.items():
        # 真实实体：label == 1 的那个
        gold_candidates = [c for c in candidates if c["label"] == 1]
        if len(gold_candidates) == 0:
            # 没有正样本，跳过
            continue
        if len(gold_candidates) > 1:
            # 如果一个 mention_uni 有多个正样本，也可以选择报错
            # 这里默认取第一个，但建议你检查数据
            print(f"[Warning] mention_uni={mention_uni} 存在多个正样本，默认取第一个。")

        gold_entity_id = gold_candidates[0]["entity_id"]

        # 预测实体：score 最高的那个
        pred_candidate = max(candidates, key=lambda x: x["score"])
        pred_entity_id = pred_candidate["entity_id"]

        # mention级别是否预测正确
        y_true.append(1)
        y_pred.append(1 if pred_entity_id == gold_entity_id else 0)

    if len(y_true) == 0:
        return 0.0, 0.0, 0.0, 0.0

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return accuracy, precision, recall, f1


def save_predict_results(dataset, all_scores, checkpoint_dir, epoch, split_name, split_f1):
    """
    将指定数据集的预测结果输出为 jsonl：
    在原始数据基础上增加一个字段 scores
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    split_f1_rounded = round(split_f1, 4)
    output_path = os.path.join(
        checkpoint_dir,
        f"{epoch}_{split_f1_rounded}_{split_name.lower()}.jsonl"
    )

    if len(dataset.data) != len(all_scores):
        raise ValueError(
            f"数据集样本数与预测分数数目不一致：len(dataset.data)={len(dataset.data)}, len(all_scores)={len(all_scores)}"
        )

    with open(output_path, 'w', encoding='utf-8') as f:
        for sample, score in zip(dataset.data, all_scores):
            sample_out = dict(sample)
            sample_out["scores"] = float(score)
            f.write(json.dumps(sample_out, ensure_ascii=False) + '\n')

    print(f"{split_name} results saved at {output_path}")


def train_one_epoch(model, train_loader, optimizer, device, writer, epoch, task_title):
    """
    训练一轮，并按 mention 级别记录评估指标
    """
    model.train()
    total_loss = 0.0

    all_scores = []
    all_labels = []
    all_mention_unis = []
    all_entity_ids = []

    for step, batch in enumerate(tqdm(train_loader, desc=f"Train Epoch {epoch}")):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        start_positions = batch["start_positions"].to(device)
        end_positions = batch["end_positions"].to(device)
        labels = batch["labels"].to(device)

        mention_unis = batch["mention_uni"]
        entity_ids = batch["entity_id"]

        optimizer.zero_grad()

        loss = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            start_positions=start_positions,
            end_positions=end_positions,
            labels=labels
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        writer.add_scalar(
            f'{task_title} Train/Loss/Step',
            loss.item(),
            epoch * len(train_loader) + step
        )

        with torch.no_grad():
            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                start_positions=start_positions,
                end_positions=end_positions
            )

            if len(scores.shape) > 1 and scores.shape[-1] == 1:
                scores = scores.squeeze(-1)

            scores = scores.detach().cpu().numpy()

            all_scores.extend(scores.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_mention_unis.extend(list(mention_unis))
            all_entity_ids.extend(list(entity_ids))

    avg_loss = total_loss / len(train_loader)

    accuracy, precision, recall, f1 = compute_metrics_by_mention(
        all_mention_unis,
        all_entity_ids,
        all_scores,
        all_labels
    )

    writer.add_scalar(f'{task_title} Train/F1/Epoch', f1, epoch)
    writer.add_scalar(f'{task_title} Train/ACC/Epoch', accuracy, epoch)

    return avg_loss, accuracy, precision, recall, f1


def evaluate_split(model, data_loader, device, writer, epoch, task_title, checkpoint_dir, split_name="Eval"):
    """
    在指定数据集上按 mention 级别评估模型，并输出每条样本的预测分数到 jsonl

    参数:
        split_name: 用于区分 Eval / Test
    """
    model.eval()

    all_scores = []
    all_labels = []
    all_mention_unis = []
    all_entity_ids = []

    for batch in tqdm(data_loader, desc=f"{split_name} Epoch {epoch}"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        start_positions = batch["start_positions"].to(device)
        end_positions = batch["end_positions"].to(device)
        labels = batch["labels"].to(device)

        mention_unis = batch["mention_uni"]
        entity_ids = batch["entity_id"]

        with torch.no_grad():
            scores = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                start_positions=start_positions,
                end_positions=end_positions
            )

            if len(scores.shape) > 1 and scores.shape[-1] == 1:
                scores = scores.squeeze(-1)

            scores = scores.detach().cpu().numpy()

            all_scores.extend(scores.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_mention_unis.extend(list(mention_unis))
            all_entity_ids.extend(list(entity_ids))

    accuracy, precision, recall, f1 = compute_metrics_by_mention(
        all_mention_unis,
        all_entity_ids,
        all_scores,
        all_labels
    )

    # TensorBoard
    writer.add_scalar(f'{task_title} {split_name}/F1/Epoch', f1, epoch)
    writer.add_scalar(f'{task_title} {split_name}/ACC/Epoch', accuracy, epoch)
    writer.add_scalar(f'{task_title} {split_name}/P/Epoch', precision, epoch)
    writer.add_scalar(f'{task_title} {split_name}/R/Epoch', recall, epoch)

    # 保存结果
    save_predict_results(
        dataset=data_loader.dataset,
        all_scores=all_scores,
        checkpoint_dir=checkpoint_dir,
        epoch=epoch,
        split_name=split_name,
        split_f1=f1
    )

    return accuracy, precision, recall, f1


def save_model(model, optimizer, epoch, loss, checkpoint_dir, f1_score):
    """
    保存模型和优化器状态
    """
    f1_score = round(f1_score, 4)
    checkpoint_path = os.path.join(checkpoint_dir, f"{epoch}_{f1_score}.pth")
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, checkpoint_path)
    print(f"Model checkpoint saved at {checkpoint_path}")


def load_model(model, optimizer, checkpoint_path):
    """
    从检查点加载模型和优化器状态
    """
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"Model loaded from checkpoint {checkpoint_path}")
    return model, optimizer, epoch, loss


def train_model(model, train_loader, valid_loader, optimizer, device, num_epochs=10,
                checkpoint_dir='./checkpoints', task_title='', test_loader=None):
    """
    训练整个模型，并记录 TensorBoard 日志
    """
    writer = SummaryWriter(log_dir='./runs')
    prf_all = {}
    prf_all_file = os.path.join(checkpoint_dir, '_prf_all.json')

    os.makedirs(checkpoint_dir, exist_ok=True)

    best_f1 = 0.0
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        prf_all[epoch] = {}

        train_loss, train_accuracy, train_precision, train_recall, train_f1 = train_one_epoch(
            model, train_loader, optimizer, device, writer, epoch, task_title
        )

        print(f"Train Loss: {train_loss:.4f} | Train F1: {train_f1:.4f} | Train Accuracy: {train_accuracy:.4f}")
        prf_all[epoch]["train"] = {
            "loss": train_loss,
            "a": train_accuracy,
            "p": train_precision,
            "r": train_recall,
            "f1": train_f1
        }

        # Valid
        valid_accuracy, valid_precision, valid_recall, valid_f1 = evaluate_split(
            model=model,
            data_loader=valid_loader,
            device=device,
            writer=writer,
            epoch=epoch,
            task_title=task_title,
            checkpoint_dir=checkpoint_dir,
            split_name="Valid"
        )

        print(f"Valid F1: {valid_f1:.4f} | Valid Accuracy: {valid_accuracy:.4f}")
        prf_all[epoch]["valid"] = {
            "a": valid_accuracy,
            "p": valid_precision,
            "r": valid_recall,
            "f1": valid_f1
        }

        # Test
        if test_loader is not None:
            test_accuracy, test_precision, test_recall, test_f1 = evaluate_split(
                model=model,
                data_loader=test_loader,
                device=device,
                writer=writer,
                epoch=epoch,
                task_title=task_title,
                checkpoint_dir=checkpoint_dir,
                split_name="Test"
            )

            print(f"Test F1: {test_f1:.4f} | Test Accuracy: {test_accuracy:.4f}")
            prf_all[epoch]["test"] = {
                "a": test_accuracy,
                "p": test_precision,
                "r": test_recall,
                "f1": test_f1
            }

        with open(prf_all_file, 'w', encoding='utf-8') as f:
            json.dump(prf_all, f, ensure_ascii=False, indent=4)

        # 仍然只根据 Eval F1 保存最佳模型
        if valid_f1 > best_f1:
            best_f1 = valid_f1
            save_model(model, optimizer, epoch, train_loss, checkpoint_dir, valid_f1)

    writer.close()

