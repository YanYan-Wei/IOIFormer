import wandb
from datetime import datetime
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset.graph_dataset import *
from models.predictor import ODPredictor
from models.trainer import train_IOIFormer
from models.eval import test_IOIFormer
from utils.utils import set_seed


if __name__ == "__main__": 

    config = {
        "SEED": 42,
        "wandb": False,
        "resume": False,
        "train": True,
        "test": True,

        "save_dir": "./out",
        "ckpt_path": "./out/checkpoints",
        "ckpt_resume": "./out/checkpoints/resume.pt",
        "ckpt_best": "./out/checkpoints/best.pt",
        "saveckpt_period": 1,

        "use_processed_dataset": True,
        "data_path": "./dataset",
        "attr_MinMax": True,
        "od_MinMax": True,
        "log_transform": True,
        "shuffle": True,

        "train_set": 0.8,
        "valid_set": 0.1,
        "test_set": 0.1,
        "batch_size": 4,

        "EPOCH": 500,
        "patience": 20,
        "learning_rate": 1e-4,
        "weight_decay": 0.0,
        "loss": "flow_weighted_mae",
        "valid_period": 1,

        "hiddim": 32,
        "num_layer": 4,
        "dropout": 0.1,
        "num_attention_heads": 2,
        "K_for_CrossConv": 9,
    }

    # ------------------ Seed ------------------
    set_seed(config["SEED"])
    save_dir = config["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    ckpt_dir = config["ckpt_path"]
    os.makedirs(ckpt_dir, exist_ok=True)
    dt = datetime.now().strftime("%Y%m%d_%H%M")
    config["ckpt_new"] = os.path.join(ckpt_dir, f"checkpoint_{dt}.pt")

    # ------------------ wandb ------------------
    if config["wandb"] == False:
        os.environ["WANDB_MODE"] = "disabled"
    else: 
        wandb.login()
        wandb.init(
            project="ODpred-IOIFormer",
            config=config,
            name=dt + "-IOIFormer",
        )
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")

    # ------------------ load data ------------------
    trainSet, validSet, testSet, scalers, max_N = prepare_data(config, config["use_processed_dataset"])

    config["feat_indim"] = trainSet[0]["feat"].size(1)
    config["max_N"] = max_N
    print("num_train_samples:", len(trainSet))
    print("num_valid_samples:", len(validSet))
    print("num_test_samples:", len(testSet))

    print("** constructing dataloader...   ", end="")
    train_Dloader = DataLoader(trainSet, batch_size=config["batch_size"], collate_fn=collate_fn, drop_last=True)
    valid_Dloader = DataLoader(validSet, batch_size=config["batch_size"], collate_fn=collate_fn, shuffle=False)
    test_Dloader = DataLoader(testSet, batch_size=config["batch_size"], collate_fn=collate_fn, shuffle=False)
    print("done")

    # ------------------ load model ------------------
    print("  ** preparing model...", end="")
    predictor = ODPredictor(config).to(torch.device("cuda"))
    optm = Adam(list(predictor.parameters()), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = StepLR(optm, step_size=20, gamma=0.5)
    print("done")

    # ------------------ train ------------------
    if config["train"]:
        if config["resume"] and os.path.exists(config["ckpt_resume"]):
            ckpt = torch.load(config['ckpt_resume'], map_location=torch.device("cuda"))
            predictor.load_state_dict(ckpt["predictor"])
            optm.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            print(f"Resuming at epoch {start_epoch}")
        else:
            start_epoch = 0

        train_IOIFormer(config, predictor, train_Dloader, valid_Dloader, optm, scheduler, scalers, start_epoch)

    # ------------------ test ------------------
    if config["test"]:
        if os.path.exists(config["ckpt_best"]):
            ckpt = torch.load(config["ckpt_best"], map_location=torch.device("cuda"))
            predictor.load_state_dict(ckpt["predictor"])
        test_IOIFormer(config, predictor, test_Dloader, scalers)

    print("  ** Finished!")