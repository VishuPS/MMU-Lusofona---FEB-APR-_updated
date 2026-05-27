"""
tinyml/model.py
---------------
Lightweight MLP policy  π_θ : state → (rho, tau, s_norm)
Designed for microsecond-level inference on embedded UAV hardware.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from config import TINYML_HIDDEN, S_MAX


class TinyMLPolicy(nn.Module):
    """
    Multilayer Perceptron mapping state → control actions.

    Input  (4):  [B_i, x_norm_i, k_atk_i, v_i]
    Output (3):  [rho_i, tau_i, s_norm_i]  — all in [0,1] via sigmoid
    """
    def __init__(self, input_dim=4, output_dim=3,
                 hidden_sizes=None):
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = TINYML_HIDDEN

        layers = []
        in_sz  = input_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_sz, h), nn.ReLU()]
            in_sz = h
        layers += [nn.Linear(in_sz, output_dim), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

        # Initialise weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

    def predict(self, state_np):
        """
        Numpy interface for inference.
        state_np : (4,) or (N,4) float32 array
        Returns  : (3,) or (N,3) float32 array
        """
        self.eval()
        with torch.no_grad():
            t = torch.tensor(state_np, dtype=torch.float32)
            out = self.net(t).numpy()
        return out

    def param_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def model_size_kb(model):
    """Approximate flash footprint in kB (float32 weights)."""
    return model.param_count() * 4 / 1024


if __name__ == "__main__":
    m = TinyMLPolicy()
    print(f"Architecture : {TINYML_HIDDEN}")
    print(f"Parameters   : {m.param_count():,}")
    print(f"Model size   : {model_size_kb(m):.2f} kB")
    x = torch.randn(8, 4)
    y = m(x)
    print(f"Output shape : {y.shape}  range [{y.min():.3f}, {y.max():.3f}]")
    print("model.py: OK")
