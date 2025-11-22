"""
Author: Xiaoyu Zhao <xiz140@ucsd.edu>
Created on: 2025-11-21

Custom loss functions for CodonPrime model training.
"""

import torch
from torch import nn
import torch.nn as nn
import torch.nn.functional as F


class CELoss(nn.Module):
    def __init__(self, reduction='none'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred_log_prob, target_prob, weights=None):
        """
        Args:
            pred_log_prob: tensor, (bsize, num_outcomes), predicted log probability of outcomes
            target_prob: tensor, (bsize, num_outcomes), true probability of of outcomes
            weights: (optional), tensor, (bsize, num_outcomes), weights to be used for the different sequences
 
        """

        l = (-1*(target_prob*pred_log_prob))
        if weights:
            l = l*weights
        if self.reduction == 'sum':
            # (bsize,)
            return l.sum(axis=-1)
        elif self.reduction == 'mean':
            return l.sum(axis=-1).mean()
        else:
            # (bsize, num_outcomes)
            return l
        

### adapted from deepprime paper code
class BalancedMSELoss(nn.Module):

    def __init__(self, scale=True):
        super().__init__()

        #  'Correction_Deletion', 1, 3.81
        #  'Correction_Insertion', 2, 3.62
        #  'Correction_Replacement', 3, 2.17

        self.corrtype_mat_index = {'Correction_Deletion':0,
                                   'Correction_Insertion':1,
                                    'Correction_Replacement':2}
        self.corrtype_indx_wloss_map = {0: 0.6,
                                        1:0.7,
                                        2:1.}
        
        self.mse = nn.MSELoss()
        if scale:
            self.mse = ScaledMSELoss()
            print("Applying ScaledMSELoss")
        else:
            print("Applying MSELoss without scaling")

    def forward(self, pred, y,  correct_type_mat):
        pred = pred.view(-1, 1)
        y = y.view(-1, 1)
        # y = torch.log1p(actual[:, 0].view(-1, 1))
        total_loss = 0.
        for corr_type in ['Correction_Deletion', 'Correction_Insertion', 'Correction_Replacement']:
            ctype_indx = self.corrtype_mat_index[corr_type]
            ctype_factor = self.corrtype_indx_wloss_map[ctype_indx]
            ctype_cond = correct_type_mat[:, ctype_indx] == 1
            l = self.mse(pred[ctype_cond], y[ctype_cond]) * ctype_factor
            total_loss += l
        return total_loss


class ScaledMSELoss(nn.Module):
    def __init__(self, orig_threshold=5.0, k=6.0, cap=5.0):
        """
        orig_threshold: start up-weighting above this ORIGINAL scale value
        k: steepness of the ramp (bigger = faster growth)
        cap: maximum weight multiplier
        """
        super().__init__()
        self.mse = nn.MSELoss(reduction='none')
        # store threshold in log1p space
        self.y_thr = float(torch.log1p(torch.tensor(orig_threshold)))
        self.k = float(k)
        self.cap = float(cap)

    def forward(self, pred, y):
        """
        pred, y: tensors in LOG1P space (same shape)
        """
        # exponential ramp that is exactly 1 at threshold and below
        # w_raw = exp(k*(y - y_thr)) - 1  -> <=0 below thr, >0 above thr
        w_raw = torch.exp(self.k * (y - self.y_thr)) - 1.0
        w_pos = torch.clamp_min(w_raw, 0.0)           # 0 below threshold
        mu = 1.0 + w_pos                               # =1 at/below thr, >1 above
        if self.cap is not None:
            mu = torch.clamp(mu, max=self.cap)         # cap at e.g. 5×

        return torch.mean(self.mse(pred, y) * mu)

