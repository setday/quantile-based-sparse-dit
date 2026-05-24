from typing import Literal, Optional

import torch
import torch.nn as nn

from modifiers.utils import review_as_with_batch

from modifiers.decorators import analytical_module


###########################################################################
#    Sparse activation functions with optional analytical capabilities    #
###########################################################################


@analytical_module
class SparseGELU(nn.GELU):
    """
    A sparse version of the GELU activation function.
    """
    def __init__(
        self,
        sparsity_level: Optional[float] = None,
        quantile_search_mode: Literal['global', 'batchwise', 'channelwise'] = 'channelwise',
        **kwargs
    ):
        """
        Args:
            sparsity_level (Optional[float]): If specified, the fraction of activations to set
                to zero based on their quantile. Must be between 0.0 and 1.0. If None, no sparsity is applied.
            quantile_search_mode (str): Method to compute quantile threshold. Options are:
                - 'global': Compute quantile across all elements in the input tensor.
                - 'batchwise': Compute quantile separately for each sample in the batch.
                - 'channelwise': Compute quantile separately for each channel (default).
        """

        super().__init__(**kwargs)

        assert sparsity_level is None or (0.0 < sparsity_level < 1.0), "sparsity_level must be in (0, 1)"

        self.sparsity_level = sparsity_level

        self.quantile_search_mode = quantile_search_mode
        self.quantile_view_fn = {
            'global': lambda x: x.view(-1),
            'batchwise': lambda x: x.view(x.size(0), -1),
            'channelwise': lambda x: x.view(x.size(0), x.size(1), -1),
        }[self.quantile_search_mode]

    def forward(self, x):
        x_act = super().forward(x)

        if self.sparsity_level is None:
            return x_act
        
        # Compute quantile threshold
        x_viewed = self.quantile_view_fn(x_act)
        n_remove = round(self.sparsity_level * x_viewed.size(dim=-1))
        treshold = torch.kthvalue(x_viewed, n_remove, dim=-1).values
        treshold = treshold.mean(dim=0) # Average over batch
        
        treshold = review_as_with_batch(treshold, x_act.shape)
        mask = x_act < treshold
        x_act.masked_fill_(mask, 0.0)

        return x_act


##########################################################################
#                List of available activation functions                 #
##########################################################################


ACTIVATIONS = {
    'ReLU': lambda: nn.ReLU(),
    'SiLU': lambda: nn.SiLU(),
    'GELU': lambda: nn.GELU(approximate="tanh"),
    
    'AReLU': lambda: analytical_module(nn.ReLU)(),
    'AGeLU': lambda: analytical_module(nn.GELU)(approximate="tanh"),
    'ASiLU': lambda: analytical_module(nn.SiLU)(),

    'GELU_Q10': lambda: SparseGELU(sparsity_level=0.1, approximate="tanh"),
    'GELU_Q25': lambda: SparseGELU(sparsity_level=0.25, approximate="tanh"),
    'GELU_Q50': lambda: SparseGELU(sparsity_level=0.5, approximate="tanh"),
    'GELU_Q75': lambda: SparseGELU(sparsity_level=0.75, approximate="tanh"),
    'GELU_Q90': lambda: SparseGELU(sparsity_level=0.9, approximate="tanh"),
}
