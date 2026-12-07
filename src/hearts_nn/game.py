"""Playing hands with OpenSpiel's Hearts engine (default rules match World of Card Games' standard rules)."""
import pyspiel

_GAME = None


def get_game():
    global _GAME
    if _GAME is None:
        _GAME = pyspiel.load_game("hearts")
    return _GAME


def play_hand(agents, rng, on_decision=None):
    """Play one hand with 4 agents. on_decision(state, d, player, action) is called for every
    play-phase decision. Returns penalty points per seat (lower is better)."""
    s = get_game().new_initial_state()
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
    return [26 - r for r in s.returns()]       # OpenSpiel returns 26 - points
