import torch
import torch.nn as nn
import pandas as pd
import numpy as np


class NT_Xent(nn.Module):
    """NT_Xent loss for simclr."""

    def __init__(self, batch_size, temperature=1):
        super(NT_Xent, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature

        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_samples(self, batch_size):
        """Mask correlated samples.
        :param batch_size: batch size of the dataset
        :type batch_size: int
        """
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        """Calculate the compare loss."""
        N = 2 * self.batch_size

        z = torch.cat((z_i, z_j), dim=0)

        sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature

        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss


def rbf_mmd(x, y, sigma_list=(1.0, 2.0, 4.0)):
    # x: [n1, d], y: [n2, d]
    def _pd_sum(kxx, kyy, kxy):
        n = kxx.size(0)
        m = kyy.size(0)
        # unbiased (off-diagonal) estimates
        kxx_sum = (kxx.sum() - kxx.diag().sum()) / (n * (n - 1) + 1e-12)
        kyy_sum = (kyy.sum() - kyy.diag().sum()) / (m * (m - 1) + 1e-12)
        kxy_sum = kxy.mean()
        return kxx_sum + kyy_sum - 2.0 * kxy_sum

    mmd = 0.0
    for sigma in sigma_list:
        gamma = 1.0 / (2.0 * sigma * sigma)
        kxx = torch.exp(-gamma * torch.cdist(x, x, p=2).pow(2))
        kyy = torch.exp(-gamma * torch.cdist(y, y, p=2).pow(2))
        kxy = torch.exp(-gamma * torch.cdist(x, y, p=2).pow(2))
        mmd = mmd + _pd_sum(kxx, kyy, kxy)
    return mmd / len(sigma_list)



def _nan2inf(x: torch.Tensor) -> torch.Tensor:
    # match CarDEC behavior: turn NaNs into +inf so they blow up the loss
    return torch.where(torch.isnan(x), torch.full_like(x, float("inf")), x)

class NBLoss(nn.Module):
    """
    PyTorch version of the CarDEC-style NB loss:

    Inputs:
      - count:  (batch, n_genes)  raw counts
      - output: tuple/list (mu, theta) from decoder
          mu    = output[0]
          theta = output[1]
    Returns:
      - scalar loss: mean NB loss over cells and genes (if mean=True)
    """
    def __init__(self, eps: float = 1e-10, mean: bool = True):
        super().__init__()
        self.eps = eps
        self.mean = mean

    def forward(self, count, output):
        count = count.to(dtype=torch.float32)
        mu = output[0].to(dtype=torch.float32)
        theta = output[1].to(dtype=torch.float32)

        # clip theta as in original TF code
        theta = torch.clamp(theta, max=1e6)

        eps = self.eps
        
        t1 = (
            torch.lgamma(theta + eps)
            + torch.lgamma(count + 1.0)
            - torch.lgamma(count + theta + eps)
        )

        t2 = (theta + count) * torch.log1p(mu / (theta + eps)) + \
             count * (torch.log(theta + eps) - torch.log(mu + eps))

        final = _nan2inf(t1 + t2)

        if self.mean:
            # match: sum over all entries, then divide by (n_obs * n_var)
            # (uses static shapes in TF; here use runtime shapes)
            n = final.shape[0] * final.shape[1]
            final = final.sum() / n

        return final