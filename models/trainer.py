import random
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
# from torch.cuda.amp import autocast, GradScaler
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
import wandb
from tqdm import tqdm
from utils.metrics import *
import numpy as np
import os


def train_IOIFormer(config, predictor, train_Dloader, valid_Dloader, optm, scheduler, scalers, start_epoch=0):
    best_valid_gen_cpc = 0
    no_improve_epochs = 0
    grad_scaler = GradScaler('cuda')
    for epoch in range(start_epoch, config["EPOCH"]):
        ###################### train
        predictor.train()
        print("  ** Training. Epoch:", epoch)
        train_loss = 0

        for i, batch in tqdm(enumerate(train_Dloader), total=len(train_Dloader), unit="batch"):
            optm.zero_grad()

            feat = batch['feat'].cuda()
            dist = batch['dist'].cuda()
            od_matrix_gt = batch['od'].cuda()
            mask = batch['pair_mask'].cuda()

            # loss
            with autocast('cuda'):
                loss, _ = predictor.loss(od_matrix_gt, feat, dist, mask)
            train_loss += loss.item()

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optm)
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.)
            grad_scaler.step(optm)
            grad_scaler.update()

        scheduler.step()
        train_loss = train_loss / len(train_Dloader)
        print(train_loss)

        if config["wandb"]:
            wandb.log({
                "epoch": epoch,
                "train/loss": train_loss,
                "train/lr": optm.param_groups[0]["lr"]
            })

        if epoch % config["saveckpt_period"] == 0:
            torch.save({
                "epoch": epoch,
                "predictor": predictor.state_dict(),
                "optimizer": optm.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, config["ckpt_new"])
            if config["wandb"]:
                wandb.save(config["ckpt_new"])
        print("--------------------------------------------------")


        ###################### valid
        if ((epoch+1) % config["valid_period"] == 0) and (epoch != 0):
            predictor.eval()

            with torch.no_grad(), autocast('cuda'):
                print("  ** Valid. Epoch:", epoch)
                valid_evaluator = validEvaluator(config)
                valid_loss = 0

                for i, batch in tqdm(enumerate(valid_Dloader), total=len(valid_Dloader), unit="batch"):

                    feat = batch['feat'].cuda()
                    dist = batch['dist'].cuda()
                    od_matrix_gt = batch['od'].cuda()
                    mask = batch['pair_mask'].cuda()
                    N_for_mask = batch['N'].cuda()

                    loss, od_matrix_pred = predictor.loss(od_matrix_gt, feat, dist, mask)
                    valid_loss += loss.item()

                    # eval
                    od_matrix_pred = od_matrix_pred.float().cpu().numpy()
                    od_matrix_gt = od_matrix_gt.float().cpu().numpy()
                    N_for_mask = N_for_mask.cpu().numpy()

                    valid_evaluator.evaluate_batch(config, od_matrix_pred, od_matrix_gt, N_for_mask, scalers)

            valid_loss = valid_loss / len(valid_Dloader)
            metrics = valid_evaluator.summary_all_metrics()

            current_gen_cpc = metrics["CPC"]
            print("Valid cpc: ", current_gen_cpc)
            if current_gen_cpc > best_valid_gen_cpc:
                no_improve_epochs = 0
                best_valid_gen_cpc = current_gen_cpc
                best_path = config["ckpt_best"]

                torch.save({
                    "epoch": epoch,
                    "predictor": predictor.state_dict(),
                    "optimizer": optm.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_valid_gen_cpc": best_valid_gen_cpc,
                }, best_path)

                if config["wandb"]:
                    wandb.save(best_path)
            else:
                no_improve_epochs += 1

            if config["wandb"]:
                wandb.log({
                    "epoch": epoch,
                    "valid/loss": valid_loss,
                    "valid/cpc": current_gen_cpc,
                    "valid/best_gen_CPC": best_valid_gen_cpc
                })
            print("--------------------------------------------------")

            if no_improve_epochs >= config["patience"]:
                print("Early stopping triggered")
                print("--------------------------------------------------")
                break


class validEvaluator():
    def __init__(self, config):
        self.config = config
        self.od_metrics = []

    def evaluate_batch(self, config, od_matrix_pred, od_matrix_gt, N_for_mask, scalers):
        # od_matrix_pred: [bsz, n, n]
        # od_matrix_gt: [bsz, n, n]
        # N_for_mask: [bsz]

        bsz, n, _ = od_matrix_gt.shape

        od_matrix_pred = scalers["od"].inverse_transform(od_matrix_pred.reshape(-1, 1)).reshape(bsz, n, n)
        od_matrix_gt = scalers["od"].inverse_transform(od_matrix_gt.reshape(-1, 1)).reshape(bsz, n, n)

        if config["log_transform"]:
            od_matrix_pred = np.expm1(od_matrix_pred)
            od_matrix_gt = np.expm1(od_matrix_gt)

        od_matrix_pred = np.maximum(od_matrix_pred, 0)
        od_matrix_gt = np.maximum(od_matrix_gt, 0)

        for od_pred_i, od_gt_i, n_valid in zip(od_matrix_pred, od_matrix_gt, N_for_mask):
            np.fill_diagonal(od_pred_i, 0)
            np.fill_diagonal(od_gt_i, 0)
            n_valid = int(n_valid)

            od_pred_i = od_pred_i[:n_valid, :n_valid]
            od_gt_i = od_gt_i[:n_valid, :n_valid]

            od_metrics = cal_od_metrics(od_pred_i, od_gt_i)
            self.od_metrics.append(od_metrics)


    def summary_all_metrics(self):
        all_metrics = average_listed_metrics(self.od_metrics)
        return all_metrics
