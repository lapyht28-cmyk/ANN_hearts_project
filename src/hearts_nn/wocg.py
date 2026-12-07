"""Reading the World of Card Games (WoCG) Hearts data and replaying it into training examples."""
import json
import numpy as np
from .cards import card_id, card_name, card_points, suit, QS, HEARTS, SEATS
from .encoding import encode

PASS_NAME = {"none": "No Pass", "left": "Left", "across": "Across", "right": "Right"}
PASS_OFFSET = {"left": 1, "across": 2, "right": 3}     # receiving seat = seat + offset (mod 4)
TWO_C = card_id("2C")


def is_standard(game):
    r = game["rules"]
    return r["standardRulesHearts"] and not r["allowFirstTurnHearts"]


def load_games(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def legal_moves(hand, trick, first_trick, hearts_broken):
    """Legal cards under the site's standard rules (verified identical to OpenSpiel's)."""
    if not trick:
        if first_trick:
            return [TWO_C]
        if not hearts_broken:
            non_hearts = [c for c in hand if suit(c) != HEARTS]
            if non_hearts:
                return non_hearts
        return list(hand)
    follow = [c for c in hand if suit(c) == suit(trick[0])]
    if follow:
        return follow
    if first_trick:                                   # void on trick 1: no point cards if possible
        safe = [c for c in hand if card_points(c) == 0]
        if safe:
            return safe
        return [c for c in hand if c != QS] or list(hand)
    return list(hand)


def hands_after_pass(h):
    hands = [set(card_id(c) for c in cards) for cards in h["deal"]]
    if h["passDirection"] != "none":
        for s in range(4):
            moved = {card_id(c) for c in h["passed"][s]}
            hands[s] -= moved
            hands[(s + PASS_OFFSET[h["passDirection"]]) % 4] |= moved
    return hands


def hand_examples(h, stats):
    """Replay one hand; yield (features, legal_mask, card_played, seat) for each human, non-forced play."""
    hands = hands_after_pass(h)
    points = [0, 0, 0, 0]
    tricks_dict = []
    hearts_broken = False
    for t_no, t in enumerate(h["tricks"]):
        tricks_dict.append([])
        played = []
        for i, c_str in enumerate(t["cards"]):
            seat = (t["leader"] + i) % 4
            c = card_id(c_str)
            legal = legal_moves(hands[seat], played, t_no == 0, hearts_broken)
            if c not in legal:
                stats["illegal_label"] += 1
            elif not h["players"][seat]["bot"]:
                if len(legal) == 1:
                    stats["forced_skipped"] += 1
                else:
                    d = {"hands": [[card_name(x) for x in hands[s]] for s in range(4)],
                         "tricks": tricks_dict, "points": points,
                         "pass_direction": PASS_NAME[h["passDirection"]]}
                    mask = np.zeros(52, dtype=bool)
                    mask[legal] = True
                    yield encode(d, seat), mask, c, seat
            hands[seat].discard(c)
            played.append(c)
            tricks_dict[-1].append([SEATS[seat], c_str])
            # The site's README says only hearts break hearts, but its data shows the queen
            # of spades does too (as in OpenSpiel): with this rule every recorded play is legal.
            if suit(c) == HEARTS or c == QS:
                hearts_broken = True
        points[t["winner"]] += t["points"]
