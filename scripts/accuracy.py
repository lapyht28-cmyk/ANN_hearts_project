"""Step 3a: how often does each agent pick the card that was actually played (held-out test games)?
Also cross-dataset accuracy: each model on the other dataset's test set.

Usage:  python scripts/accuracy.py   -> results/accuracy.json
"""
import json, os
import numpy as np
import torch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.agents import rule_based_play
from hearts_nn.data import split_masks
from hearts_nn.encoding import trick_from_features
from hearts_nn.model import load, to_float

MODELS = ["human_linear", "human_mlp", "synthetic_linear", "synthetic_mlp"]


def model_accuracy(path, X, M, Y):
    net, _ = load(path)
    with torch.no_grad():
        pred = net(torch.from_numpy(to_float(X)), torch.from_numpy(M)).argmax(1).numpy()
    return float((pred == Y).mean())


def main():
    res = {}
    for name in ["human", "synthetic"]:
        d, masks = split_masks(f"data/{name}.npz")
        m = masks["test"]
        X, M, Y = d["X"][m], d["mask"][m], d["y"][m]
        res[f"{name} test: chance (random legal card)"] = float((1 / M.sum(1)).mean())
        rule_pred = [rule_based_play(list(np.flatnonzero(mk)), trick_from_features(x)) for x, mk in zip(X, M)]
        res[f"{name} test: rule-based agent"] = float(np.mean(np.array(rule_pred) == Y))
        for mdl in MODELS:
            res[f"{name} test: {mdl}"] = model_accuracy(f"models/{mdl}.pt", X, M, Y)
    for k, v in res.items():
        print(f"{k:45s} {v:.3f}")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/accuracy.json", "w"), indent=1)


if __name__ == "__main__":
    main()
