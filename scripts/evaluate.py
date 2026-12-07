"""Quick single matchup: an agent vs. 3 opponents with duplicate deals.

Usage:  python scripts/evaluate.py --agent models/human_mlp.pt --opponents rule --hands 4000
Agents: random, rule, or a path to a trained model (.pt).
"""
import argparse
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.agents import get_agent
from hearts_nn.evaluation import duplicate_scores, mean_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="rule")
    ap.add_argument("--opponents", default="random")
    ap.add_argument("--hands", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    m, ci = mean_ci(duplicate_scores(get_agent(a.agent), get_agent(a.opponents), a.hands // 4, a.seed))
    print(f"{a.agent} vs 3x {a.opponents}: {m:.2f} ± {ci:.2f} points per hand (lower is better)")


if __name__ == "__main__":
    main()
