import math
from copy import deepcopy
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from utils.utils import *
import math

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        hiddim = config["hiddim"]
        dropout = config["dropout"]
        intermediate_size = hiddim * 2

        self.gate_proj = nn.Linear(hiddim, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hiddim, bias=False)
        self.up_proj = nn.Linear(hiddim, intermediate_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        # input: [B, N, N, hiddim]
        # output: [B, N, N, hiddim]
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)))  # down(act(gate(x)) * up(x))


class PairInteraction(nn.Module):
    def __init__(self, input_channels, output_channels, K=9):
        super().__init__()
        self.K = K
        self.input_channels = input_channels
        self.output_channels = output_channels
        
        # 1D convolution along distance-ordered sequences
        # Input: [B*N, C_in, N] → Output: [B*N, C_out, N]
        self.row_conv = nn.Conv1d(
            in_channels=input_channels, 
            out_channels=output_channels,
            kernel_size=K,
            padding=K // 2,  # keep sequence length
            padding_mode='replicate',
            groups=1
        )
        
        self.col_conv = nn.Conv1d(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=K,
            padding=K // 2,
            padding_mode='replicate',
            groups=1
        )

    def directional_fill(self, x, mask, dim):
        """
        x: (B, N, N, C)
        mask: (B, N, N)
        dim: 2: "pad to the right" (along columns)
             1: "pad downward" (along rows)
        """
        B, N, _, C = x.shape

        if dim == 2:
            idx = torch.arange(N, device=x.device, dtype=torch.long).view(1, 1, N)
        elif dim == 1:
            idx = torch.arange(N, device=x.device, dtype=torch.long).view(1, N, 1)
        else:
            raise ValueError("dim must be 1 or 2")

        idx = idx.expand_as(mask)

        mask = mask.long()

        idx_masked = idx * mask

        # prefix max
        idx_filled = idx_masked.cummax(dim=dim).values 

        # gather
        gather_index = idx_filled.unsqueeze(-1).expand(-1, -1, -1, C)

        out = torch.gather(x, dim=dim, index=gather_index)

        return out
        
    def forward(self, x, dist, pair_mask = None):
        """
        Args:
            x: [B, N, N, C_in] - OD feature matrix
            dist: [B, N, N] - distance matrix
            pair_mask: [B, N, N] - optional mask for valid pairs

        Returns:
            output: [B, N, N, C_out]
        """
        B, N, _, C_in = x.shape
        if pair_mask is not None: 
            dist_mask = (1.0 - pair_mask) * 1e9
            dist = dist + dist_mask
        
        # =========================
        # Row-wise aggregation
        # =========================
        # Sort destinations for each origin based on distance
        row_sorted_dist, row_idx = torch.sort(dist, dim=-1, descending=False)  # [B, N, N]
        
        # Reorder OD features according to sorted distance
        row_idx_exp = row_idx.unsqueeze(-1).expand(-1, -1, -1, C_in)
        x_row_sorted = torch.gather(x, dim=2, index=row_idx_exp)  # [B, N, N, C_in]
        x_row_sorted = self.directional_fill(x_row_sorted, pair_mask, dim=2) if pair_mask is not None else x_row_sorted
        
        # Reshape to apply Conv1d independently for each origin
        # Treat each (B, i) as a separate sequence
        x_row_conv_input = x_row_sorted.permute(0, 1, 3, 2).reshape(B * N, C_in, N)
        
        # Apply 1D convolution along sorted destinations
        row_agg_sorted = self.row_conv(x_row_conv_input)  # [B*N, C_out, N]
        row_agg_sorted = row_agg_sorted[..., :N]
        
        # Restore shape
        row_agg_sorted = row_agg_sorted.view(B, N, self.output_channels, N).permute(0, 1, 3, 2)
        
        # Inverse permutation to recover original order
        row_inv_idx = torch.argsort(row_idx, dim=-1)
        row_inv_idx_exp = row_inv_idx.unsqueeze(-1).expand(-1, -1, -1, self.output_channels)
        row_agg = torch.gather(row_agg_sorted, dim=2, index=row_inv_idx_exp)

        # =========================
        # Column-wise aggregation
        # =========================
        # Sort origins for each destination
        col_sorted_dist, col_idx = torch.sort(dist, dim=-2, descending=False)  # [B, N, N]
        
        # Reorder OD features along origin dimension
        col_idx_exp = col_idx.unsqueeze(-1).expand(-1, -1, -1, C_in)
        x_col_sorted = torch.gather(x, dim=1, index=col_idx_exp)
        x_col_sorted = self.directional_fill(x_col_sorted, pair_mask, dim=1) if pair_mask is not None else x_col_sorted
        
        # Apply Conv1d independently for each destination
        x_col_conv_input = x_col_sorted.permute(0, 2, 3, 1).reshape(B * N, C_in, N)
        
        col_agg_sorted = self.col_conv(x_col_conv_input)  # [B*N, C_out, N]
        col_agg_sorted = col_agg_sorted[..., :N]
        
        col_agg_sorted = col_agg_sorted.view(B, N, self.output_channels, N).permute(0, 3, 1, 2)
        
        # Inverse permutation
        col_inv_idx = torch.argsort(col_idx, dim=-2)
        col_inv_idx_exp = col_inv_idx.unsqueeze(-1).expand(-1, -1, -1, self.output_channels)
        col_agg = torch.gather(col_agg_sorted, dim=1, index=col_inv_idx_exp)
        
        # =========================
        # Combine row and column aggregation
        # =========================
        output = row_agg + col_agg  # [B, N, N, C_out]

        if pair_mask is not None:
            output = output * pair_mask.unsqueeze(-1)
        
        return output


class IOAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        hiddim = config["hiddim"]
        self.num_heads = config["num_attention_heads"]
        self.head_dim = config["hiddim"] // config["num_attention_heads"]

        self.Ofeat_proj = nn.Linear(hiddim, self.num_heads * self.head_dim, bias = False)
        self.Dfeat_proj = nn.Linear(hiddim, self.num_heads * self.head_dim, bias = False)
        self.x_proj = nn.Linear(hiddim, self.num_heads, bias = False)

        self.attn_dropout = nn.Dropout(config["dropout"])
        self.out_dropout = nn.Dropout(config["dropout"])
        
        self.out_head = nn.Linear(4, self.head_dim, bias = False)

    def get_interv(self, oppo_D, dist, pair_mask = None):
        B, H, N, _ = oppo_D.shape
        dist = dist.unsqueeze(1)

        if pair_mask is not None:
            dist_mask = (1.0 - pair_mask.unsqueeze(1)) * 1e9
            dist = dist + dist_mask

        # 1. sort dist
        _, indices = torch.sort(dist, dim=-2)  # [B, 1, N, N]
        indices_expand = indices.expand(-1, H, -1, -1)  # [B, num_heads, N, N]

        # 3. reorder oppo_D
        oppo_sorted = torch.gather(oppo_D, dim=-2, index=indices_expand)

        # 4. cumsum
        oppo_cumsum = torch.cumsum(oppo_sorted, dim=-2)

        # 5. inverse index
        inv_indices = torch.argsort(indices_expand, dim=-2)

        # 6. restore
        interv = torch.gather(oppo_cumsum, dim=-2, index=inv_indices)

        return interv

    def forward(self, x, feat_emb, dist_emb, dist, pair_mask = None):
        """
        x:         [B, N, N, hiddim]
        feat_emb:  [B, N, hiddim]
        dist_emb:  [B, N, N, num_head]
        dist:      [B, N, N]
        pair_mask: [B, N, N]
        """
        B, N, _ = feat_emb.shape

        D_feat = self.Dfeat_proj(feat_emb)
        O_feat = self.Ofeat_proj(feat_emb)
        x = self.x_proj(x)  # [B, N, N, num_heads]

        D_feat = D_feat.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        O_feat = O_feat.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, num_heads, N, head_dim]
        x = x.permute(0, 3, 1, 2)  # [B, num_heads, N, N]
        dist_emb = dist_emb.permute(0, 3, 1, 2)

        oppo_D = torch.matmul(D_feat, O_feat.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, num_heads, N, N]
        oppo_D = oppo_D + dist_emb
        oppo_D = self.attn_dropout(oppo_D)
        oppo_O = torch.matmul(O_feat, D_feat.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, num_heads, N, N]
        oppo_O = oppo_O + dist_emb
        oppo_O = self.attn_dropout(oppo_O)

        # softmax
        if pair_mask is not None: 
            extended_mask = pair_mask.unsqueeze(1)
            extended_mask = (1.0 - extended_mask) * -1e9
            oppo_D = oppo_D + extended_mask
            oppo_O = oppo_O + extended_mask

        oppo_D = F.softmax(oppo_D.float(), dim = -1).type_as(x)
        oppo_O = F.softmax(oppo_O.float(), dim = -1).type_as(x)

        interv = self.get_interv(oppo_D, dist, pair_mask)  # [B, num_heads, N, N]

        oppo_D = oppo_D.transpose(-2, -1)  # [B, num_heads, N, N]
        interv = interv.transpose(-2, -1)  # [B, num_heads, N, N]
        cond = torch.cat((oppo_O.unsqueeze(-1), oppo_D.unsqueeze(-1), interv.unsqueeze(-1), x.unsqueeze(-1)), dim=-1)  # [B, num_heads, N, N, 4]
        out = self.out_head(cond)  # [B, num_heads, N, N, head_dim]

        out = out.permute(0, 2, 3, 1, 4).contiguous().reshape(B, N, N, -1)  # [B, N, N, hiddim]
        out = self.out_dropout(out)

        if pair_mask is not None:
            out = out * pair_mask.unsqueeze(-1)
        
        return out


class IOIFormerLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hiddim = config["hiddim"]

        self.io_attn = IOAttention(config)
        self.pair_intera = PairInteraction(hiddim, hiddim, config["K_for_CrossConv"])
        self.norm1 = nn.RMSNorm(hiddim)
        self.norm2 = nn.RMSNorm(hiddim)
        self.norm3 = nn.RMSNorm(hiddim)
        self.ffn = FeedForward(config)

    def forward(self, od_h, feat_emb, dist_emb, dist, pair_mask = None):
        """
        od_h:      [B, N, N, hiddim]  noisy OD hidden representation
        feat_emb:  [B, N, hiddim]
        dist_emb:  [B, N, N, num_head]
        dist:      [B, N, N]
        pair_mask: [B, N, N]
        """

        residual = od_h
        od_h = self.norm1(od_h)
        od_h = self.io_attn(od_h, feat_emb, dist_emb, dist, pair_mask)
        od_h += residual

        residual = od_h
        od_h = self.norm2(od_h)
        od_h = self.pair_intera(od_h, dist, pair_mask)
        od_h += residual

        od_h = self.norm3(od_h)
        ffn_out = self.ffn(od_h)
        od_h = od_h + ffn_out

        if pair_mask is not None:
            od_h = od_h * pair_mask.unsqueeze(-1)

        return od_h


class IOIFormer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config     
        hiddim = config["hiddim"]
        num_head = config["num_attention_heads"]
        dropout = config["dropout"]
        intermediate_size = hiddim * 2

        self.feat_proj = nn.Linear(config["feat_indim"], hiddim, bias = False)
        self.dist_proj = nn.Linear(1, num_head, bias = False)
        self.norm1 = nn.RMSNorm(hiddim * 2 + num_head)

        self.embedding = nn.Sequential(
            # input: [B, hiddim * 2 + num_head, N, N]
            # output: [B, hiddim, N, N]
            nn.Conv2d(hiddim * 2 + num_head, intermediate_size, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(intermediate_size, hiddim, 1, bias=False),
            nn.Dropout(dropout),
        )
        self.ioi_layers = nn.ModuleList([
            IOIFormerLayer(config) for _ in range(config["num_layer"])
        ])      

    def forward(self, feat, dist, pair_mask = None):
        """
        feat: [B, N, hiddim]
        dist: [B, N, N]
        pair_mask: [B, N, N]
        """
        dist_emb = self.dist_proj(dist.unsqueeze(-1))  # [B, N, N, num_head]
        feat_emb = self.feat_proj(feat)  # [B, N, hiddim]

        x = torch.cat((
            feat_emb.unsqueeze(2).expand(-1, -1, feat_emb.size(1), -1),
            feat_emb.unsqueeze(1).expand(-1, feat_emb.size(1), -1, -1),
            dist_emb
        ), dim=-1)
        x = self.norm1(x).permute(0, 3, 1, 2)
        od_h = self.embedding(x).permute(0, 2, 3, 1)

        for layer in self.ioi_layers:
            od_h = layer(od_h, feat_emb, dist_emb, dist, pair_mask)

        return od_h


class ODPredictor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hiddim = config["hiddim"]
        self.norm = nn.RMSNorm(hiddim)
        self.od_out = nn.Linear(hiddim, 1, bias=False)
        self.ioi_former = IOIFormer(config)
        self.log_weights = nn.Parameter(torch.zeros(2))  # [log_alpha, log_beta]

    def prediction(self, feat, dist, pair_mask = None):
        od_h = self.ioi_former(feat, dist, pair_mask)
        od_matrix_pred = self.od_out(self.norm(od_h))  # [B, N, N, 1]
        return od_matrix_pred.squeeze(-1)

    def loss(self, od_matrix_gt, feat, dist, pair_mask = None):
        od_matrix_pred = self.prediction(feat, dist, pair_mask)  # [B, N, N]

        if pair_mask is not None:
            mask = pair_mask.bool()
            od_pred = od_matrix_pred[mask]
            od_gt = od_matrix_gt[mask]

        alpha, beta = torch.softmax(self.log_weights, dim=0)
        loss1 = self.loss_fn(od_pred, od_gt)
        loss2 = self.kl_loss(od_pred, od_gt)
        loss = alpha * loss1 + beta * loss2
        return loss, od_matrix_pred

    @property
    def loss_fn(self):
        if self.config["loss"] == "mse":
            return F.mse_loss
        elif self.config["loss"] == "l1":
            return F.l1_loss
        elif self.config["loss"] == "smooth_l1":
            return F.smooth_l1_loss
        elif self.config["loss"] == "flow_weighted_mse":
            return self.flow_weighted_mse_loss
        elif self.config["loss"] == "flow_weighted_mae":
            return self.flow_weighted_mae_loss
        else:
            raise NotImplementedError

    def flow_weighted_mse_loss(self, x_hat, x):
        losses = F.mse_loss(x_hat, x, reduction='none')
        weights = x - x.min()
        weights = weights / (weights.mean() + 1e-6)
        loss = (losses.reshape(-1) * weights.reshape(-1)).mean()
        return loss

    def flow_weighted_mae_loss(self, x_hat, x):
        losses = F.l1_loss(x_hat, x, reduction='none')
        weights = x - x.min()
        weights = weights / (weights.mean() + 1e-6)
        loss = (losses.reshape(-1) * weights.reshape(-1)).mean()
        return loss

    def kl_loss(self, od_gen, od_true):
        log_Q = torch.log_softmax(od_gen.view(-1), dim=0)
        log_P = torch.log_softmax(od_true.view(-1), dim=0)
        P = log_P.exp()
        kl = torch.sum(P * (log_P - log_Q))
        return kl