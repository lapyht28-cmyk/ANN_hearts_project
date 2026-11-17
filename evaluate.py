"""Step 2: measure an agent's average penalty points per hand against a table of opponents.

Usage:  python evaluate.py --agent rule --opponents random --hands 5000
Agents: random, rule  (add your trained network here in week 2)
Uses duplicate deals: every deal is played 4 times, rotating the agent through all seats.
"""
import argparse
import numpy as np
import pyspiel
from hearts_common import random_agent, rule_based_agent, play_hand

AGENTS = {"random": random_agent, "rule": rule_based_agent}

def evaluate(agent, opponent, hands, seed=0):
    game = pyspiel.load_game("hearts")
    scores = []
    for deal in range(hands // 4):
        for seat in range(4):                       # same deal, agent in each seat
            rng = np.random.default_rng([seed, deal])   # identical cards for all 4 rotations
            agents = [opponent] * 4; agents[seat] = agent
            scores.append(play_hand(game, agents, rng)[seat])
    scores = np.array(scores, dtype=float)
    return scores.mean(), 1.96 * scores.std() / np.sqrt(len(scores))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="rule", choices=AGENTS)
    ap.add_argument("--opponents", default="random", choices=AGENTS)
    ap.add_argument("--hands", type=int, default=4000)
    a = ap.parse_args()
    m, ci = evaluate(AGENTS[a.agent], AGENTS[a.opponents], a.hands)
    print(f"{a.agent} vs 3x {a.opponents}: {m:.2f} ± {ci:.2f} points per hand (lower is better)")
