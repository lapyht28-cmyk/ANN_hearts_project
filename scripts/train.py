"""Step 2: train a policy network to predict the card that was played (masked cross-entropy).

Usage:
  python scripts/train.py --data data/human.npz     --model mlp    --out models/human_mlp.pt
  python scripts/train.py --data data/human.npz     --model linear --out models/human_linear.pt
  python scripts/train.py --data data/synthetic.npz --model mlp    --out models/synthetic_mlp.pt
  python scripts/train.py --data data/synthetic.npz --model linear --out models/synthetic_linear.pt
Saves the best epoch (lowest validation loss) and <out>_metrics.json with the learning curve.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.data import split_masks
from hearts_nn.model import PolicyNet, to_float, save, load


def evaluate_split(model, X, M, Y, batch=4096):
    model.eval()
    loss = correct = 0.0
    with torch.no_grad():
        for i in range(0, len(Y), batch):
            out = model(X[i:i + batch], M[i:i + batch])
            loss += F.cross_entropy(out, Y[i:i + batch], reduction="sum").item()
            correct += (out.argmax(1) == Y[i:i + batch]).sum().item()
    return loss / len(Y), correct / len(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--hidden", type=int, nargs="*", default=[256, 128])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=3, help="early stopping on validation loss")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    hidden = a.hidden if a.model == "mlp" else []

    d, masks = split_masks(a.data, a.seed)
    T = {k: (torch.from_numpy(to_float(d["X"][m])), torch.from_numpy(d["mask"][m]), torch.from_numpy(d["y"][m]))
         for k, m in masks.items()}
    print({k: len(v[2]) for k, v in T.items()}, "examples")

    model = PolicyNet(hidden, a.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    Xtr, Mtr, Ytr = T["train"]
    best, bad, history = float("inf"), 0, []
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Ytr))
        for i in range(0, len(Ytr), a.batch):
            idx = perm[i:i + a.batch]
            loss = F.cross_entropy(model(Xtr[idx], Mtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        tr_loss, tr_acc = evaluate_split(model, *T["train"])
        va_loss, va_acc = evaluate_split(model, *T["val"])
        history.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {ep:2d}  train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}  ({time.time() - t0:.0f}s)")
        if va_loss < best - 1e-4:
            best, bad = va_loss, 0
            save(model, {"hidden": hidden, "dropout": a.dropout, "data": a.data}, a.out)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break

    model, _ = load(a.out)
    te_loss, te_acc = evaluate_split(model, *T["test"])
    chance = (1.0 / T["test"][1].sum(1).float()).mean().item()
    print(f"TEST  loss {te_loss:.3f}  accuracy {te_acc:.3f}   (random legal card would get {chance:.3f})")
    json.dump({"args": vars(a), "test_loss": te_loss, "test_acc": te_acc, "chance_acc": chance, "history": history},
              open(a.out.replace(".pt", "_metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
