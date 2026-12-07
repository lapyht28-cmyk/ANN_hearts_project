"""The policy network: features -> one score (logit) per card, illegal cards masked out."""
import numpy as np
import torch
import torch.nn as nn
from .encoding import N_FEATURES, POINTS


def to_float(X):
    """uint8 features -> float32, with points-taken scaled to 0-1."""
    X = X.astype(np.float32)
    X[:, POINTS:POINTS + 4] /= 26.0
    return X


class PolicyNet(nn.Module):
    """MLP 424 -> hidden... -> 52. hidden=[] gives the linear (logistic-regression) baseline."""

    def __init__(self, hidden=(256, 128), dropout=0.2):
        super().__init__()
        layers, d = [], N_FEATURES
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 52))
        self.net = nn.Sequential(*layers)

    def forward(self, x, mask):
        return self.net(x).masked_fill(~mask, -1e9)    # illegal cards get ~zero probability


def save(model, cfg, path):
    torch.save({"state": model.state_dict(), "cfg": cfg}, path)


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = PolicyNet(ck["cfg"]["hidden"], ck["cfg"]["dropout"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck["cfg"]
