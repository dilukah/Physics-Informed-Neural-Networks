import torch
import torch.nn as nn
from config import HIDDEN_DIM, NUM_LAYERS, ACTIVATION

def get_activation(name):
    if name == "tanh":
        return nn.Tanh()
    elif name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    else:
        raise ValueError(f"Unknown activation: {name}")

class ControlPINN(nn.Module):
    """Network that outputs [x(t), u(t)] given t."""
    def __init__(self):
        super().__init__()
        layers = [nn.Linear(1, HIDDEN_DIM), get_activation(ACTIVATION)]
        for _ in range(NUM_LAYERS - 1):
            layers += [nn.Linear(HIDDEN_DIM, HIDDEN_DIM), get_activation(ACTIVATION)]
        layers.append(nn.Linear(HIDDEN_DIM, 2))  # outputs: x(t), u(t)
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        return self.net(t)