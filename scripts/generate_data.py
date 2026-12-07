"""Step 1b: simulate hands with the rule-based agent in all 4 seats and save its decisions.

Usage:  python scripts/generate_data.py --hands 7500 --out data/synthetic.npz --seed 0
"""
import argparse, os, time
import numpy as np
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))   # use src/ without installing
from hearts_nn.agents import rule_based_agent
from hearts_nn.encoding import encode
from hearts_nn.game import play_hand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=7500)
    ap.add_argument("--out", default="data/synthetic.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-forced", action="store_true", help="keep moves with only one legal card")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    X, MASK, Y, HAND_ID = [], [], [], []
    hand_no = 0

    def record(state, d, player, action):
        mask = np.array(state.legal_actions_mask(), dtype=bool)
        if mask.sum() == 1 and not a.keep_forced:
            return
        X.append(encode(d, player)); MASK.append(mask); Y.append(action); HAND_ID.append(hand_no)

    t0 = time.time()
    for hand_no in range(a.hands):
        play_hand([rule_based_agent] * 4, rng, on_decision=record)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, X=np.array(X, dtype=np.uint8), mask=np.array(MASK),
                        y=np.array(Y, dtype=np.int64), hand_id=np.array(HAND_ID, dtype=np.int32))
    print(f"Saved {len(Y)} examples from {a.hands} hands to {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
