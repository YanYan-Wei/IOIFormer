import os
import pandas as pd
# import geopandas as gpd
import torch
import numpy as np
import pickle
import math
import random
from sklearn.preprocessing import MinMaxScaler

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_pickle(filename):
    with open(filename, "rb") as f:
        return pickle.load(f)

def save_pickle(data, filename):
    with open(filename, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

# ------------------ Dataset Utils ------------------
def _as_tensor(val, dtype):
    if isinstance(val, torch.Tensor):
        return val.to(dtype)
    return torch.tensor(val, dtype=dtype)

def MinMaxer(data):
    return MinMaxScaler(feature_range=(-1, 1)).fit(data)


class Log_transformer():
    def __init__(self):
        pass

    def fit_transform(self, x):
        return np.log1p(x)

    def inverse_transform(self, x):
        return np.expm1(x)


def split_data_intoTVT(cities, config):
    n = len(cities)
    if (config["train_set"] < 1) and (config["valid_set"] < 1) and (config["test_set"] < 1):
        assert config["train_set"] + config["valid_set"] + config["test_set"] == 1, "train, valid, test set ratios should sum to 1"
        train = cities[:int(n*config["train_set"])]
        valid = cities[int(n*config["train_set"]): int(n*config["train_set"])+int(n*config["valid_set"])]
        test = cities[int(n*config["train_set"])+int(n*config["valid_set"]):]
    else:
        train = cities[:config["train_set"]]
        valid = cities[-(config["test_set"]+config["valid_set"]):-config["test_set"]]
        test = cities[-config["test_set"]:]
        if len(train) + len(valid) + len(test) > len(cities):
            raise Exception('The samples in train, valid and test are more than raw data!')
    return train, valid, test