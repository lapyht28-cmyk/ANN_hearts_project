"""Step 3b: every agent against tables of 3 random and 3 rule-based opponents (duplicate deals).

Usage:  python scripts/tournament.py --hands 8000
Writes results/tournament.json (mean and 95% CI per matchup) and
       results/tournament_hands.npz (every hand's score, for paired tests and distributions).
"""
import argparse, json, os, time
import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.agents import get_agent
from hearts_nn.evaluation import duplicate_scores, mean_ci

AGENTS = ["random", "rule", "models/human_linear.pt", "models/human_mlp.pt",
          "models/synthetic_linear.pt", "models/synthetic_mlp.pt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=8000, help="total hands per matchup (4 per deal)")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    summary, per_hand = {}, {}
    for opp in ["random", "rule"]:
        for ag in AGENTS:
            t = time.time()
            scores = duplicate_scores(get_agent(ag), get_agent(opp), a.hands // 4, seed=a.seed)
            m, ci = mean_ci(scores)
            key = f"{ag} vs {opp}"
            summary[key] = {"mean": m, "ci95": ci}
            per_hand[key] = scores
            print(f"{ag:28s} vs 3x {opp:6s}: {m:5.2f} ± {ci:.2f}  ({time.time() - t:.0f}s)", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(summary, open("results/tournament.json", "w"), indent=1)
    np.savez_compressed("results/tournament_hands.npz", **per_hand)


if __name__ == "__main__":
    main()
