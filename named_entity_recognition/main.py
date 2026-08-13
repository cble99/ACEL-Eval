from hyper_para import *
from loaddata import *
from train import *
from making_tagset import making_tagset



train_dataset = nnDataset(HyperPara["train_data_path"])
eval_dataset = nnDataset(HyperPara["valid_data_path"])
print("Dataset created")

train_dataset = data.DataLoader(dataset=train_dataset,
                             batch_size=HyperPara["batch_size"],
                             shuffle=False,
                             num_workers=0,
                             collate_fn=datapad,
                             drop_last=False)
valid_dataset = data.DataLoader(dataset=eval_dataset,
                            batch_size=HyperPara["batch_size"],
                            shuffle=False,
                            num_workers=0,
                            collate_fn=datapad,
                            drop_last=False)
print("Dataset loaded")


Train(train_dataset, valid_dataset, HyperPara["epoch_len"],
        learning_rate=HyperPara["learning_rate"],
        pts=HyperPara["checkpoint_dir"],
        tasktitle=HyperPara["task_title"],
        random_seed=HyperPara["seed"]
)
