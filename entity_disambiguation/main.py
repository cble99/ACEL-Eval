
import json
import os
from train import *
from datetime import datetime

settings_file = "settings/settings.json"
settings = json.load(open(settings_file, 'r', encoding='utf-8'))

# 获取当前日期时间并格式化为字符串
current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
settings['create_datetime'] = current_time

task_title = settings["task_title"]
checkpoint_dir = settings["checkpoint_dir"]
settings_file = os.path.join(checkpoint_dir, task_title, "_settings.json")
checkpoint_dir = os.path.join(checkpoint_dir, task_title)
settings["checkpoint_dir"] = checkpoint_dir
os.makedirs(checkpoint_dir, exist_ok=True)
with open(settings_file, 'w', encoding='utf-8') as f:
    json.dump(settings, f, ensure_ascii=False, indent=4)

print("Settings loaded")

# 设置设备：GPU 或 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device detected: ", device)

# 初始化模型和数据集
model = EntityDisambiguationModel(settings["model_path"]).to(device)
train_dataset = EntityDisambiguationDataset(settings["train_data_path"],
                                            tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))
valid_dataset = EntityDisambiguationDataset(settings["valid_data_path"],
                                           tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))
test_dataset = EntityDisambiguationDataset(settings["test_data_path"],
                                           tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))

# 初始化数据加载器
train_loader = DataLoader(train_dataset, batch_size=settings["batch_size"], shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=settings["batch_size"], shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=settings["batch_size"], shuffle=False)
print("Dataset loaded")

# 初始化优化器
optimizer = optim.Adam(model.parameters(), lr=settings["learning_rate"])

# 训练模型
train_model(model, train_loader, valid_loader, optimizer, device, settings["epoch_len"], settings["checkpoint_dir"], settings["task_title"], test_loader)
