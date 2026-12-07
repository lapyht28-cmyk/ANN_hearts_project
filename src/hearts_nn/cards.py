"""Card representation shared by every module.

A card is an integer 0-51 (OpenSpiel's numbering): card = rank_index * 4 + suit_index,
with ranks 2..A -> 0..12 and suits C, D, H, S -> 0..3.  Example: QS = 10 * 4 + 3 = 43.
"""
RANKS = "23456789TJQKA"
SUITS = "CDHS"
SEATS = "NESW"          # OpenSpiel's names for players 0..3
HEARTS = SUITS.index("H")
QS = RANKS.index("Q") * 4 + SUITS.index("S")      # queen of spades = 43


def card_id(name: str) -> int:
    """'QS' -> 43"""
    return RANKS.index(name[0]) * 4 + SUITS.index(name[1])


def card_name(c: int) -> str:
    """43 -> 'QS'"""
    return RANKS[c // 4] + SUITS[c % 4]


def suit(c: int) -> int:
    return c % 4


def rank(c: int) -> int:
    return c // 4


def card_points(c: int) -> int:
    """Penalty points: 13 for the queen of spades, 1 for each heart."""
    return 13 if c == QS else (1 if suit(c) == HEARTS else 0)
