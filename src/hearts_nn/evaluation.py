"""Measuring playing strength with duplicate deals, and paired comparisons between agents."""
import math
import numpy as np
from .game import play_hand


def duplicate_scores(agent, opponent, n_deals, seed=0):
    """Play each deal 4 times, the agent in a different seat each time and 3 opponents elsewhere.
    The same seed per deal gives every agent exactly the same cards.
    Returns an array (n_deals, 4): the agent's points for each deal and seat."""
    scores = np.zeros((n_deals, 4))
    for deal in range(n_deals):
        for seat in range(4):
            rng = np.random.default_rng([seed, deal])
            agents = [opponent] * 4
            agents[seat] = agent
            scores[deal, seat] = play_hand(agents, rng)[seat]
    return scores


def mean_ci(scores):
    """Mean points per hand and a 95% interval treating hands as independent (conservative)."""
    s = np.asarray(scores, dtype=float).ravel()
    return s.mean(), 1.96 * s.std() / math.sqrt(len(s))


def paired_comparison(a, b):
    """Compare two agents played on the same deals: per-deal difference (a - b), averaged over
    the 4 seats. Returns mean difference, 95% CI and a two-sided p-value (normal approximation;
    with thousands of deals this matches a paired t-test)."""
    diff = np.asarray(a).mean(axis=1) - np.asarray(b).mean(axis=1)
    m, se = diff.mean(), diff.std(ddof=1) / math.sqrt(len(diff))
    p = math.erfc(abs(m / se) / math.sqrt(2)) if se > 0 else 0.0
    return {"mean_diff": float(m), "ci95": float(1.96 * se), "p_value": float(p), "n_deals": len(diff)}
