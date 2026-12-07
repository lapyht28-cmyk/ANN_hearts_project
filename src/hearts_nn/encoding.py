"""Turns a game situation into the 424 numbers the network reads.

Layout (seats are relative to the player: 0 = me, 1 = left, 2 = across, 3 = right):
    [0:52]     my hand
    [52:260]   cards already played, by relative seat (4 x 52)
    [260:416]  current trick, by play position (3 x 52)
    [416:420]  points taken so far, by relative seat (raw 0-26; scaled to 0-1 by model.to_float)
    [420:424]  pass direction, one-hot (none, left, across, right)
Only information the player can legally see is used.
"""
import numpy as np
from .cards import card_id, SEATS

N_FEATURES = 52 + 4 * 52 + 3 * 52 + 4 + 4     # = 424
HAND, PLAYED, TRICK, POINTS, PASS = 0, 52, 260, 416, 420
PASS_DIRS = ["No Pass", "Left", "Across", "Right"]


def encode(d: dict, player: int) -> np.ndarray:
    """d uses OpenSpiel's state.to_dict() format: hands, tricks, points, pass_direction."""
    x = np.zeros(N_FEATURES, dtype=np.uint8)
    rel = lambda seat_letter: (SEATS.index(seat_letter) - player) % 4
    for c in d["hands"][player]:
        x[HAND + card_id(c)] = 1
    tricks = d["tricks"]
    for trick in tricks:
        for seat, c in trick:
            x[PLAYED + rel(seat) * 52 + card_id(c)] = 1
    if tricks and len(tricks[-1]) < 4:
        for pos, (_, c) in enumerate(tricks[-1]):
            x[TRICK + pos * 52 + card_id(c)] = 1
    for seat in range(4):
        x[POINTS + (seat - player) % 4] = int(d["points"][seat])
    x[PASS + PASS_DIRS.index(d["pass_direction"])] = 1
    return x


def trick_from_features(x: np.ndarray) -> list:
    """Cards in the current trick, in play order, read back from a feature vector."""
    out = []
    for pos in range(3):
        block = x[TRICK + pos * 52: TRICK + (pos + 1) * 52]
        if block.any():
            out.append(int(np.flatnonzero(block)[0]))
    return out
