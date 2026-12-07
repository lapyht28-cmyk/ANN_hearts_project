"""Agents. Each agent is a function f(state, d, rng) -> action, where state is an OpenSpiel
state, d = state.to_dict() and rng a numpy Generator."""
import numpy as np
from .cards import QS, HEARTS, rank, suit, card_id, card_points


# ---------------- rule-based strategy (the hand-written baseline) ----------------
def rule_based_pass(legal):
    """Pass the most dangerous card: Q/K/A of spades first, then high cards, hearts weighted up."""
    def danger(c):
        if c in (QS, QS + 4, QS + 8):          # +4 = one rank higher, same suit
            return 100 + rank(c)
        return rank(c) + (5 if suit(c) == HEARTS else 0)
    return max(legal, key=danger)


def rule_based_play(legal, trick):
    """legal: list of legal card ids; trick: cards already in the current trick, in order."""
    if not trick:                                               # leading: lowest card, avoid hearts
        return min(legal, key=lambda c: (suit(c) == HEARTS, rank(c)))
    lead = suit(trick[0])
    winner = max((c for c in trick if suit(c) == lead), key=rank)
    if suit(legal[0]) == lead:                                  # following suit: duck under the winner
        under = [c for c in legal if rank(c) < rank(winner)]
        if under:
            return max(under, key=rank)
        if len(trick) == 3 and not any(card_points(c) for c in trick):
            return max(legal, key=lambda c: (c != QS, rank(c)))   # safe to win: dump a high card
        return min(legal, key=rank)
    if QS in legal:                                             # void: dump Q-spades, then high hearts
        return QS
    return max(legal, key=lambda c: (suit(c) == HEARTS, rank(c)))


def current_trick(d):
    t = d["tricks"]
    return [card_id(c) for _, c in t[-1]] if t and len(t[-1]) < 4 else []


def rule_based_agent(state, d, rng):
    legal = state.legal_actions()
    return rule_based_pass(legal) if d["phase"] == "Pass" else rule_based_play(legal, current_trick(d))


def random_agent(state, d, rng):
    return int(rng.choice(state.legal_actions()))


# ---------------- trained network as an agent ----------------
def nn_agent(path):
    """Wrap a trained model. The model only plays cards; passing uses the rule-based strategy."""
    import torch
    from .model import load, to_float
    from .encoding import encode
    net, _ = load(path)

    def act(state, d, rng):
        if d["phase"] == "Pass":
            return rule_based_pass(state.legal_actions())
        x = torch.from_numpy(to_float(encode(d, state.current_player())[None]))
        m = torch.tensor(state.legal_actions_mask(), dtype=torch.bool)[None]
        with torch.no_grad():
            return int(net(x, m).argmax())
    return act


BUILTIN = {"random": random_agent, "rule": rule_based_agent}


def get_agent(name):
    """'random', 'rule', or a path to a trained model (.pt)."""
    return BUILTIN[name] if name in BUILTIN else nn_agent(name)
