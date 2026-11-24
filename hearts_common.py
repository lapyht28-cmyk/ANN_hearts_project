"""Shared pieces for the Hearts project: card helpers, state encoding, baseline agents, hand runner."""
import numpy as np
import pyspiel

RANKS = "23456789TJQKA"
SUITS = "CDHS"                      # OpenSpiel action id = rank_index * 4 + suit_index
SEATS = "NESW"                      # player 0..3
QS = RANKS.index("Q") * 4 + SUITS.index("S") # queen of spades
PASS_DIRS = ["No Pass", "Left", "Across", "Right"]
N_FEATURES = 52 + 4 * 52 + 3 * 52 + 4 + 4   # = 424


def card_id(s):            # "QS" -> 51
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])

def suit(c): return c % 4
def rank(c): return c // 4
def card_points(c): return 13 if c == QS else (1 if suit(c) == 2 else 0)


def encode(d, player):
    """Turn OpenSpiel's state dict into a 424-number vector from `player`'s point of view.
    Seats are relative: 0 = me, 1 = player to my left, 2 = across, 3 = right.
    Uses only information the player can legally see."""
    x = np.zeros(N_FEATURES, dtype=np.uint8)
    rel = lambda seat_letter: (SEATS.index(seat_letter) - player) % 4
    # 1) my hand (52)
    for c in d["hands"][player]:
        x[card_id(c)] = 1
    # 2) cards already played, by relative seat (4 x 52)
    tricks = d["tricks"]
    for trick in tricks:
        for seat, c in trick:
            x[52 + rel(seat) * 52 + card_id(c)] = 1
    # 3) current (incomplete) trick, by play position (3 x 52)
    if tricks and len(tricks[-1]) < 4:
        for pos, (_, c) in enumerate(tricks[-1]):
            x[52 + 208 + pos * 52 + card_id(c)] = 1
    # 4) points taken so far, by relative seat (raw 0-26; scale when training)
    for seat in range(4):
        x[416 + (seat - player) % 4] = int(d["points"][seat])
    # 5) pass direction (one-hot)
    x[420 + PASS_DIRS.index(d["pass_direction"])] = 1
    return x


def current_trick(d):
    t = d["tricks"]
    return [card_id(c) for _, c in t[-1]] if t and len(t[-1]) < 4 else []


# ---------------- baseline agents: f(state, dict, rng) -> action ----------------
def random_agent(state, d, rng):
    return int(rng.choice(state.legal_actions()))


def rule_based_agent(state, d, rng):
    legal = state.legal_actions()
    if d["phase"] == "Pass":                       # pass the most dangerous cards
        def danger(c):
            if c in (QS, QS + 4, QS + 8): return 100 + rank(c)   # Q, K, A of spades
            return rank(c) + (5 if suit(c) == 2 else 0)
        return max(legal, key=danger)
    trick = current_trick(d)
    if not trick:                                   # leading: lowest card, avoid hearts
        return min(legal, key=lambda c: (suit(c) == 2, rank(c)))
    lead = suit(trick[0])
    winner = max((c for c in trick if suit(c) == lead), key=rank)
    if suit(legal[0]) == lead:                      # following suit: duck under the winner
        under = [c for c in legal if rank(c) < rank(winner)]
        if under: return max(under, key=rank)
        if len(trick) == 3 and not any(card_points(c) for c in trick):
            return max(legal, key=lambda c: (c != QS, rank(c)))   # safe to win: dump high
        return min(legal, key=rank)
    if QS in legal: return QS                       # void: dump Q-spades, then high hearts
    return max(legal, key=lambda c: (suit(c) == 2, rank(c)))


def play_hand(game, agents, rng, on_decision=None):
    """Play one hand. agents = list of 4 agent functions.
    on_decision(state, d, player, action) is called for every PLAY-phase decision.
    Returns penalty points per player (lower is better)."""
    s = game.new_initial_state()
    while not s.is_terminal():
        if s.is_chance_node():
            acts, probs = zip(*s.chance_outcomes())
            s.apply_action(int(rng.choice(acts, p=probs)))
            continue
        p = s.current_player()
        d = s.to_dict()
        a = agents[p](s, d, rng)
        if on_decision is not None and d["phase"] == "Play":
            on_decision(s, d, p, a)
        s.apply_action(a)
    return [26 - r for r in s.returns()]   # OpenSpiel returns 26 - points
