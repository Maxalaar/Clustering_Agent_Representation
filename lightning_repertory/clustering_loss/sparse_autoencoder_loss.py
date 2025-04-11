from typing import Optional

import torch
import torch.nn as nn


class SparseAutoencoderLoss(nn.Module):
    def __init__(
            self,
            logger=None,
            **kwargs,
    ):
        super(SparseAutoencoderLoss, self).__init__()
        self.logger = logger

    def forward(self, embeddings: torch.Tensor, **kwargs):
        # total_loss = torch.mean(torch.abs(embeddings))
        total_loss = torch.mean(torch.norm(embeddings, p=1, dim=1))

        # Logging
        if self.logger:
            self.logger('mean_non_zero_in_embedding', (embeddings != 0).sum(dim=1).float().mean(), on_epoch=True)
            self.logger('clustering_total_loss', total_loss.item(), on_epoch=True)

        return total_loss
