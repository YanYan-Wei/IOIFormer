import torch
from tqdm import tqdm
from pprint import pprint
import numpy as np
import pandas as pd
from torch.amp.autocast_mode import autocast
from utils.metrics import *

def test_IOIFormer(config, predictor, test_Dloader, scalers):
    print("--------------------------------------------------")
    predictor.eval()

    with torch.no_grad():
        print("  ** Evaluation. :")
        all_metrics = []

        for i, batch in tqdm(enumerate(test_Dloader), total=len(test_Dloader)):
            feat = batch['feat'].cuda()
            dist = batch['dist'].cuda()
            od_matrix_gt = batch['od'].cuda()
            mask = batch['pair_mask'].cuda()
            N_for_mask = batch['N'].cuda()

            with autocast('cuda'):
                od_matrix_pred = predictor.prediction(feat, dist, mask)

            # ------------------------eval------------------------
            od_matrix_pred = od_matrix_pred.float().cpu().numpy()
            od_matrix_gt = od_matrix_gt.float().cpu().numpy()
            N_for_mask = N_for_mask.cpu().numpy()
            bsz, n, _ = od_matrix_gt.shape

            # transform
            od_matrix_pred = scalers["od"].inverse_transform(od_matrix_pred.reshape(-1, 1)).reshape(bsz, n, n)
            od_matrix_gt = scalers["od"].inverse_transform(od_matrix_gt.reshape(-1, 1)).reshape(bsz, n, n)

            if config["log_transform"]:
                od_matrix_pred = np.expm1(od_matrix_pred)
                od_matrix_gt = np.expm1(od_matrix_gt)

            od_matrix_pred = np.maximum(od_matrix_pred, 0)
            od_matrix_gt = np.maximum(od_matrix_gt, 0)

            # metrics
            batch_metrics = []

            for od_pred_i, od_gt_i, n_valid in zip(od_matrix_pred, od_matrix_gt, N_for_mask):
                np.fill_diagonal(od_pred_i, 0)
                np.fill_diagonal(od_gt_i, 0)
                n_valid = int(n_valid)

                od_pred_i = od_pred_i[:n_valid, :n_valid]
                od_gt_i = od_gt_i[:n_valid, :n_valid]

                one_metrics = cal_od_metrics(od_pred_i, od_gt_i)
                batch_metrics.append(one_metrics)

            all_metrics.extend(batch_metrics)

        # summary metrics
        eval_metrics = average_listed_metrics(all_metrics) if len(all_metrics) > 0 else {}
        pprint(eval_metrics)

    print("--------------------------------------------------")