import json
import os
from train import *
from datetime import datetime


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


settings_file = "settings/settings.json"
settings = json.load(open(settings_file, 'r', encoding='utf-8'))

set_seed(settings["seed"])

# Get the current date and time as a formatted string.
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

# Select the device: GPU or CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device detected: ", device)

# Initialize the model and datasets.
model = EntityDisambiguationModel(settings["model_path"]).to(device)
train_dataset = EntityDisambiguationDataset(settings["train_data_path"],
                                            tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))
valid_dataset = EntityDisambiguationDataset(settings["valid_data_path"],
                                           tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))
test_dataset = EntityDisambiguationDataset(settings["test_data_path"],
                                           tokenizer=BertTokenizer.from_pretrained(settings["model_path"]))

# Initialize data loaders.
train_loader = DataLoader(train_dataset, batch_size=settings["batch_size"], shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=settings["batch_size"], shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=settings["batch_size"], shuffle=False)
print("Dataset loaded")

# Initialize the optimizer.
optimizer = optim.Adam(model.parameters(), lr=settings["learning_rate"])

# Train the model.
train_model(model, train_loader, valid_loader, optimizer, device, settings["epoch_len"], settings["checkpoint_dir"], settings["task_title"], test_loader)
