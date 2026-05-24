from typing import Literal, Optional
import functools

import torch
import torch.nn as nn
import torch.nn.functional as F


###########################################################################
#       Sparse linear functions with thresholding behavior                #
###########################################################################


class SparseLinear(nn.Linear):
    """
    A regular linear layer that applies sparsity thresholding to its weights.
    It works conceptually similarly to QGELU, zeroing out a fraction of 
    the smallest magnitude weights based on the specified quantile.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device=None,
        dtype=None,
        sparsity_level: Optional[float] = None,
        quantile_search_mode: Literal['global', 'rowwise'] = 'rowwise',
    ):
        """
        Args:
            sparsity_level (Optional[float]): The fraction of weights to set
                to zero based on their magnitude quantile. Must be between 0.0 and 1.0.
            quantile_search_mode (str): Method to compute quantile threshold. Options are:
                - 'global': Compute a single quantile across all weights in the layer.
                - 'rowwise': Compute quantile separately for each row (output feature).
        """
        super().__init__(in_features, out_features, bias, device, dtype)

        assert sparsity_level is None or (0.0 < sparsity_level < 1.0), "sparsity_level must be in (0, 1)"

        self.sparsity_level = sparsity_level
        self.quantile_search_mode = quantile_search_mode
        self.quantile_view_fn = {
            'global': lambda w: w.view(-1),
            'rowwise': lambda w: w.view(w.size(0), -1),
        }[self.quantile_search_mode]

    def forward(self, x):
        if self.sparsity_level is None:
            return F.linear(x, self.weight, self.bias)
        
        # We magnitude-prune weights in Linear layer (unlike activation outputs)
        w_abs = self.weight.abs()
        w_viewed = self.quantile_view_fn(w_abs)
        n_remove = round(self.sparsity_level * w_viewed.size(dim=-1))
        
        if n_remove == 0:
            return F.linear(x, self.weight, self.bias)
            
        threshold = torch.kthvalue(w_viewed, n_remove, dim=-1).values
        
        if self.quantile_search_mode == 'rowwise':
            threshold = threshold.unsqueeze(1)
        
        mask = w_abs < threshold
        sparse_weight = self.weight.masked_fill(mask, 0.0)

        return F.linear(x, sparse_weight, self.bias)


##########################################################################
#                    List of available linear layers                     #
##########################################################################

LINEARS = {
    'Linear': nn.Linear,
    'Linear_Q10': functools.partial(SparseLinear, sparsity_level=0.1),
    'Linear_Q25': functools.partial(SparseLinear, sparsity_level=0.25),
    'Linear_Q50': functools.partial(SparseLinear, sparsity_level=0.5),
    'Linear_Q75': functools.partial(SparseLinear, sparsity_level=0.75),
    'Linear_Q90': functools.partial(SparseLinear, sparsity_level=0.9),
}
