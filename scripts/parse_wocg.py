"""Step 1a: turn the World of Card Games file into training examples.

Keeps standard-rules games only, play-phase decisions made by humans, and non-forced moves.
Usage:  python scripts/parse_wocg.py --data data/hearts-games.ndjson --out data/human.npz
"""
import argparse, os
from collections import Counter
import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.wocg import load_games, is_standard, hand_examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/hearts-games.ndjson")
    ap.add_argument("--out", default="data/human.npz")
    a = ap.parse_args()
    stats = Counter()
    X, M, Y, GAME, HAND, ALLHUMAN = [], [], [], [], [], []
    for g in load_games(a.data):
        if not is_standard(g):
            stats["games_skipped_rules"] += 1
            continue
        stats["games_kept"] += 1
        for h in g["hands"]:
            stats["hands"] += 1
            all_human = not any(p["bot"] for p in h["players"])
            for x, m, y, _ in hand_examples(h, stats):
                X.append(x); M.append(m); Y.append(y)
                GAME.append(g["game"]); HAND.append(stats["hands"]); ALLHUMAN.append(all_human)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, X=np.array(X, dtype=np.uint8), mask=np.array(M), y=np.array(Y, dtype=np.int64),
                        game_id=np.array(GAME, dtype=np.int32), hand_id=np.array(HAND, dtype=np.int32),
                        all_human=np.array(ALLHUMAN))
    print(dict(stats))
    print(f"Saved {len(Y)} human decisions to {a.out}")


if __name__ == "__main__":
    main()
