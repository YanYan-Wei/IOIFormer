import math

from collections import defaultdict

import numpy as np
from scipy.stats import entropy

import torch

'''
b has to be the groundtruth
'''

def cal_od_metrics(a, b):
    '''
    b has to be the groundtruth
    '''

    # for non_zero metrics
    if type(a) == type(np.array([1, 1])):
        idx = b.nonzero()
        a_, b_ = a[idx], b[idx]
    else:
        idx = b.nonzero()
        idx = (idx[:, 0], idx[:, 1])
        a_, b_ = a[idx], b[idx]

    metrics = {
        "num_regions": num_regions(a, b),
        "RMSE": RMSE(a, b).item(),
        "NRMSE": NRMSE(a, b).item(),
        "MAE": MAE(a, b).item(),
        "MAPE": MAPE(a, b).item(),
        "SMAPE": SMAPE(a, b).item(),
        "CPC": CPC(a, b).item(),

        "RMSE_nonzero": RMSE(a_, b_).item(),
        "MAE_nonzero": MAE(a_, b_).item(),
        "MAPE_nonzero": MAPE(a_, b_).item(),
        "SMAPE_nonzero": SMAPE(a_, b_).item(),
        "CPC_nonzero": CPC(a_, b_).item(),

        "accuracy": accuracy(a, b).item(),
        "matrix_COS_similarity": matrix_COS_similarity(a, b).item(),
        "JSD_inflow": JSD_inflow(a, b).item(),
        "JSD_outflow": JSD_outflow(a, b).item(),
        "JSD_ODflow": JSD_ODflow(a, b).item()
    }
    return metrics


def num_regions(a, b):
    return b.shape[0]


def RMSE(a, b):
    if type(a) == type(np.array([1, 1])):
        return np.sqrt(((a - b) ** 2).mean())
    else:
        return ((a - b) ** 2).mean().sqrt()


def NRMSE(a, b):
    return RMSE(a, b) / b.std()


def MAE(a, b):
    if type(a) == type(np.array([1, 1])):
        return np.abs(a - b).mean()
    else:
        return (a - b).abs().mean()


def MAPE(a, b):
    if type(a) == type(np.array([1, 1])):
        return (np.abs(a - b) / (np.abs(b) + 1)).mean()
    else:
        return ((a - b).abs() / (b.abs() + 1)).mean()


def SMAPE(a, b):
    if type(a) == type(np.array([1, 1])):
        return (np.abs(a - b) / ((np.abs(a) + np.abs(b)) / 2 + 1e-20)).mean()
    else:
        return ((a - b).abs() / ((a.abs() + b.abs()) / 2 + 1e-20)).mean()


def CPC(a, b):
    if ((a < 0).sum() + (b < 0).sum()) > 0:
        raise ValueError("OD flow should not be less than zero.")
    if type(a) == type(np.array([1, 1])):
        min = np.minimum(a, b)
        return 2 * min.sum() / (a.sum() + b.sum())
    else:
        min = torch.minimum(a, b)
        return 2 * min.sum() / (a.sum() + b.sum())


def accuracy(a, b):
    a[a < 1] = 0
    idx_a = a.nonzero()
    idx_b = b.nonzero()
    if type(a) == type(np.array([1, 1])):
        a = np.zeros(a.shape)
        a[idx_a] = 1
        b = np.zeros(b.shape)
        b[idx_b] = 1
    else:
        idx_a = (idx_a[:, 0], idx_a[:, 1])
        idx_b = (idx_b[:, 0], idx_b[:, 1])
        a = torch.zeros_like(a)
        a[idx_a] = 1
        b = torch.zeros_like(b)
        b[idx_b] = 1
    sim = (a == b).sum() / (a.shape[0] ** 2)
    return sim


def matrix_COS_similarity(a, b):
    # row
    if type(a) == type(np.array([1, 1])):
        a_row_norm = np.sqrt((a ** 2).sum(0))
        b_row_norm = np.sqrt((b ** 2).sum(0))
    else:
        a_row_norm = (a ** 2).sum(0).sqrt()
        b_row_norm = (b ** 2).sum(0).sqrt()
    row_sim = (a * b).sum(0) / (a_row_norm * b_row_norm + 1e-20)

    # col
    if type(a) == type(np.array([1, 1])):
        a_col_norm = np.sqrt((a ** 2).sum(1))
        b_col_norm = np.sqrt((b ** 2).sum(1))
    else:
        a_col_norm = (a ** 2).sum(1).sqrt()
        b_col_norm = (b ** 2).sum(1).sqrt()
    col_sim = (a * b).sum(1) / (a_col_norm * b_col_norm + 1e-20)

    final_sim = (row_sim.sum() + col_sim.sum()) / (row_sim.shape[0] * 2)
    return final_sim


def values_to_bucket(values, sections=None):
    if sections is None:
        max_ = values.max()
        leftright = [0]
        i = 1
        while leftright[-1] <= max_:
            left = leftright[-1]
            right = i
            leftright.append(right)
            i *= 2
            if right > max_:
                break
        sections = leftright
    
    nums = []
    for i in range(len(sections) - 1):
        left, right = sections[i], sections[i + 1]
        if i == len(sections) - 2:
            count = ((values >= left) & (values <= right)).sum()
        else:
            count = ((values >= left) & (values < right)).sum()
        nums.append(count)
    
    return sections, nums


def JS_divergence(p, q):
    M = (p + q) / 2
    return 0.5 * entropy(p, M, base=2) + 0.5 * entropy(q, M, base=2)


def JSD_inflow(a, b, eps=1e-10):
    if type(a) == type(np.array([1, 1])):
        a = torch.FloatTensor(a)
    if type(b) == type(np.array([1, 1])):
        b = torch.FloatTensor(b)

    a_in, b_in = a.sum(0).cpu().numpy(), b.sum(0).cpu().numpy()
    sections, b_dist = values_to_bucket(b_in)

    a_min, a_max = a_in.min(), a_in.max()
    if sections[0] > a_min:
        sections.insert(0, a_min)
    if sections[-1] <= a_max:
        sections.append(a_max + 1)
    
    _, b_dist = values_to_bucket(b_in, sections)
    _, a_dist = values_to_bucket(a_in, sections)
    
    a_dist = np.array(a_dist, dtype=np.float64)
    b_dist = np.array(b_dist, dtype=np.float64)
    
    a_dist = (a_dist + eps) / (a_dist.sum() + eps * len(a_dist))
    b_dist = (b_dist + eps) / (b_dist.sum() + eps * len(b_dist))

    return JS_divergence(a_dist, b_dist)


def JSD_outflow(a, b, eps=1e-10):
    if type(a) == type(np.array([1, 1])):
        a = torch.FloatTensor(a)
    if type(b) == type(np.array([1, 1])):
        b = torch.FloatTensor(b)
    
    a_out, b_out = a.sum(1).cpu().numpy(), b.sum(1).cpu().numpy()
    sections, b_dist = values_to_bucket(b_out)
    
    a_min, a_max = a_out.min(), a_out.max()
    if sections[0] > a_min:
        sections.insert(0, a_min)
    if sections[-1] <= a_max:
        sections.append(a_max + 1)
    
    _, b_dist = values_to_bucket(b_out, sections)
    _, a_dist = values_to_bucket(a_out, sections)
    
    a_dist = np.array(a_dist, dtype=np.float64)
    b_dist = np.array(b_dist, dtype=np.float64)
    
    a_dist = (a_dist + eps) / (a_dist.sum() + eps * len(a_dist))
    b_dist = (b_dist + eps) / (b_dist.sum() + eps * len(b_dist))
    
    return JS_divergence(a_dist, b_dist)


def JSD_ODflow(a, b, eps=1e-10):
    if type(a) == type(np.array([1, 1])):
        a = torch.FloatTensor(a)
    if type(b) == type(np.array([1, 1])):
        b = torch.FloatTensor(b)

    a, b = a.cpu().numpy().reshape([-1]), b.cpu().numpy().reshape([-1])
    sections, b_dist = values_to_bucket(b)

    a_min, a_max = a.min(), a.max()
    if sections[0] > a_min:
        sections.insert(0, a_min)
    if sections[-1] <= a_max:
        sections.append(a_max + 1)
    
    _, b_dist = values_to_bucket(b, sections)
    _, a_dist = values_to_bucket(a, sections)
    
    a_dist = np.array(a_dist, dtype=np.float64)
    b_dist = np.array(b_dist, dtype=np.float64)
    
    a_dist = (a_dist + eps) / (a_dist.sum() + eps * len(a_dist))
    b_dist = (b_dist + eps) / (b_dist.sum() + eps * len(b_dist))

    return JS_divergence(a_dist, b_dist)

def average_listed_metrics(listed_metrics = None):
    if not listed_metrics:
        return {}

    sums = defaultdict(float)
    for d in listed_metrics:
        for key, value in d.items():
            sums[key] += value
    averages = {key: value / len(listed_metrics) for key, value in sums.items()}
    return averages


def nonzero_flow_fraction(a, b):
    if type(a) != type(np.array([1, 1])):
        a = a.cpu().numpy()
    if type(b) != type(np.array([1, 1])):
        b = b.cpu().numpy()

    a = (a == 1).sum() / (a.shape[0] ** 2)
    b = (b == 1).sum() / (b.shape[0] ** 2)

    d = np.float32(np.abs(a - b) / b)

    return d

def MSE(a, b):
    return ((a - b) ** 2).mean()

def NRMSE_nonzero(a, b):
    if type(a) == type(np.array([1, 1])):
        idx = b.nonzero()
        a, b = a[idx], b[idx]
    else:
        idx = b.nonzero()
        idx = (idx[:, 0], idx[:, 1])
        a, b = a[idx], b[idx]
    return NRMSE(a, b)

def citywise_segmented_metrics(valid_metrics):
    SEG_metrics = {
        "(0, 10]": [],
        "(10, 50]": [],
        "(50, 100]": [],
        "(100, 200]": [],
        "(200, 500]": [],
        "(500, 1000]": [],
        "(1000, 2000]": [],
        "(2000, +inf]": []
    }
    for item in valid_metrics:
        if 0 < item["num_regions"] <= 10:
            SEG_metrics["(0, 10]"].append(item)
        elif 10 < item["num_regions"] <= 50:
            SEG_metrics["(10, 50]"].append(item)
        elif 50 < item["num_regions"] <= 100:
            SEG_metrics["(50, 100]"].append(item)
        elif 100 < item["num_regions"] <= 200:
            SEG_metrics["(100, 200]"].append(item)
        elif 200 < item["num_regions"] <= 500:
            SEG_metrics["(200, 500]"].append(item)
        elif 500 < item["num_regions"] <= 1000:
            SEG_metrics["(500, 1000]"].append(item)
        elif 1000 < item["num_regions"] <= 2000:
            SEG_metrics["(1000, 2000]"].append(item)
        elif 2000 < item["num_regions"]:
            SEG_metrics["(2000, +inf]"].append(item)

    SEG_metrics["(0, 10]"] = average_listed_metrics(SEG_metrics["(0, 10]"])
    SEG_metrics["(10, 50]"] = average_listed_metrics(SEG_metrics["(10, 50]"])
    SEG_metrics["(50, 100]"] = average_listed_metrics(SEG_metrics["(50, 100]"])
    SEG_metrics["(100, 200]"] = average_listed_metrics(SEG_metrics["(100, 200]"])
    SEG_metrics["(200, 500]"] = average_listed_metrics(SEG_metrics["(200, 500]"])
    SEG_metrics["(500, 1000]"] = average_listed_metrics(SEG_metrics["(500, 1000]"])
    SEG_metrics["(1000, 2000]"] = average_listed_metrics(SEG_metrics["(1000, 2000]"])
    SEG_metrics["(2000, +inf]"] = average_listed_metrics(SEG_metrics["(2000, +inf]"])

    return SEG_metrics