from typing import Type

import torch.nn as nn


##########################################################################
#                    Decorator for analizing modules                     #
##########################################################################

def analytical_module(cls: Type[nn.Module]) -> Type[nn.Module]:
    """
    Decorator to create an analytical version of a given nn.Module class. The resulting class will have additional attributes to store the input and output activations, as well as a debug_info flag to control whether these activations are stored during the forward pass.
    """

    class AnalyticalModule(cls):
        def __init__(
            self,
            *args,
            allow_computation_and_storage: bool = False,
            **kwargs,
        ):
            super().__init__(*args, **kwargs)

            self.allow_computation_and_storage = allow_computation_and_storage

            self.in_activation = None
            self.out_activation = None

            self.input_sparsity = None
            self.output_sparsity = None
            
        def forward(self, x):
            if self.allow_computation_and_storage:
                self.in_activation = x
                self.input_sparsity = (x == 0).float().mean().item()
            x = super().forward(x)
            if self.allow_computation_and_storage:
                self.out_activation = x
                self.output_sparsity = (x == 0).float().mean().item()
            return x
        
        def extra_repr(self) -> str:
            return f'allow_computation_and_storage={self.allow_computation_and_storage}, {super().extra_repr()}'
        
    AnalyticalModule.__name__ = f"Analytical{cls.__name__}"
        
    return AnalyticalModule
