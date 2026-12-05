import os
import torch
from tqdm import tqdm
import numpy as np
import random
from torch.utils.data import Dataset

from utils.utils import (
    set_seed,
    split_data_intoTVT,
    MinMaxer,
    _as_tensor,
    Log_transformer
)


def prepare_data(config, use_processed_dataset=False, save=True):

    set_seed(config["SEED"])
    DATA_PATH = os.path.join(config["data_path"], "ODDataset.pt")

    if use_processed_dataset and os.path.exists(DATA_PATH):
        trainSet, validSet, testSet, scalers, max_N = torch.load(DATA_PATH, weights_only=False)
        return trainSet, validSet, testSet, scalers, max_N

    OD_normer = Log_transformer()
    cities = os.listdir(os.path.join(config["data_path"], "raw"))
    if config["shuffle"]:
        random.shuffle(cities)

    print("  ** loading data...   ")
    data = []
    max_N = 0
    for city in tqdm(cities):
        path = os.path.join(config["data_path"], "raw", city)

        demos = np.load(os.path.join(path, "demos.npy"))
        pois = np.load(os.path.join(path, "pois.npy"))
        feat = np.concatenate([demos, pois], axis=1)
        dist = np.load(os.path.join(path, "dis.npy"))
        od = np.load(os.path.join(path, "od.npy"))
        od = OD_normer.fit_transform(od)
        np.fill_diagonal(od, 0)

        N = od.shape[0]
        if N > max_N:
            max_N = N

        one = {
            "GEOID": city,
            "feat": feat,
            "dist": dist,
            "od": od
        }

        data.append(one)

    print("  ** constructing dataset...   ", end="")
    train, valid, test = split_data_intoTVT(data, config)
    print("done")

    max_N = max(x["od"].shape[0] for x in data)
    config["max_N"] = max_N
    print(f"  ** max zone number: {max_N}")

    print("  ** normalizing dataset...   ")
    if config["attr_MinMax"]:
        scaler_feat = MinMaxer(np.concatenate([x["feat"] for x in train], axis=0))
        for dataset in [train, valid, test]:
            for item in dataset:
                item["feat"] = _as_tensor(scaler_feat.transform(item["feat"]), torch.float32)

        scaler_dis = MinMaxer(np.concatenate([x["dist"].reshape([-1, 1]) for x in train],axis=0))
        for dataset in [train, valid, test]:
            for item in dataset:
                dist = item["dist"]
                dist = scaler_dis.transform(dist.reshape([-1, 1])).reshape(dist.shape)
                item["dist"] = _as_tensor(dist, torch.float32)
    else:
        scaler_feat = None
        scaler_dis = None

    if config["od_MinMax"]:
        scaler_od = MinMaxer(np.concatenate([x["od"].reshape([-1, 1]) for x in train],axis=0))
        for dataset in [train, valid, test]:
            for item in dataset:
                od = item["od"]
                od = scaler_od.transform(od.reshape([-1, 1])).reshape(od.shape)
                item["od"] = _as_tensor(od, torch.float32)
    else:
        scaler_od = None

    scalers = {
        "feat": scaler_feat,
        "dis": scaler_dis,
        "od": scaler_od,
        "od_normer": OD_normer,
    }

    print("done")

    trainSet = ODDataset(config, train, mode="train")
    validSet = ODDataset(config, valid, mode="valid")
    testSet = ODDataset(config, test, mode="test")

    print("\n🎉 All done!")
    print(f"total samples: {len(cities)}")

    if save:
        torch.save((trainSet, validSet, testSet, scalers, max_N), DATA_PATH)

    return trainSet, validSet, testSet, scalers, max_N


def collate_fn(batch):
    bsz = len(batch)
    max_n = max(item['N'] for item in batch)
    feat_dim = batch[0]['feat'].shape[1]

    feat_batch = torch.zeros(bsz, max_n, feat_dim)
    dist_batch = torch.zeros(bsz, max_n, max_n)
    od_batch = torch.zeros(bsz, max_n, max_n)
    node_mask_batch = torch.zeros(bsz, max_n)
    pair_mask_batch = torch.zeros(bsz, max_n, max_n)

    geo_ids = []
    N_list = []

    for i, item in enumerate(batch):
        n = item['N']
        geo_ids.append(item['GEOID'])
        N_list.append(n)

        feat_batch[i, :n] = item['feat']
        dist_batch[i, :n, :n] = item['dist']
        od_batch[i, :n, :n] = item['od']
        node_mask_batch[i, :n] = 1
        pair_mask_batch[i, :n, :n] = 1

    return {
        "GEOID": geo_ids,
        "feat": feat_batch,  # (bsz, max_n, d)
        "dist": dist_batch,  # (bsz, max_n, max_n)
        "od": od_batch,  # (bsz, max_n, max_n)
        "node_mask": node_mask_batch,
        "pair_mask": pair_mask_batch,
        "N": torch.LongTensor(N_list)  # N
    }


class ODDataset(Dataset):

    def __init__(self, config, data, mode):
        super().__init__()
        self.data = data
        self.mode = mode
        self.max_N = config["max_N"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        feat = item["feat"]
        dist = item["dist"]
        od = item["od"]
        N = od.shape[0]

        return {
            "GEOID": item["GEOID"],
            "feat": feat,
            "dist": dist,
            "od": od,
            "N": N
        }




















