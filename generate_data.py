"""Step 1: simulate Hearts hands and save (state, legal mask, action) training examples.

Usage:  python generate_data.py --hands 20000 --out data/train.npz --seed 0
"""
import argparse, os, time
import numpy as np
import pyspiel
from hearts_common import encode, rule_based_agent, play_hand

ap = argparse.ArgumentParser()
ap.add_argument("--hands", type=int, default=20000)
ap.add_argument("--out", default="data/train.npz")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--keep-forced", action="store_true", help="keep moves with only one legal card")
args = ap.parse_args()

game = pyspiel.load_game("hearts")
rng = np.random.default_rng(args.seed)
teacher = rule_based_agent            # swap in a stronger agent here later
X, MASK, Y, HAND_ID = [], [], [], []

def record(state, d, player, action):
    mask = np.array(state.legal_actions_mask(), dtype=bool)
    if mask.sum() == 1 and not args.keep_forced:
        return                        # forced move: nothing to learn
    X.append(encode(d, player)); MASK.append(mask); Y.append(action); HAND_ID.append(hand_no)

t0 = time.time()
for hand_no in range(args.hands):
    play_hand(game, [teacher] * 4, rng, on_decision=record)
    if (hand_no + 1) % 2000 == 0:
        print(f"{hand_no + 1} hands, {len(Y)} examples, {time.time() - t0:.0f}s", flush=True)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
np.savez_compressed(args.out, X=np.array(X, dtype=np.uint8), mask=np.array(MASK),
                    y=np.array(Y, dtype=np.int64), hand_id=np.array(HAND_ID, dtype=np.int32))
print(f"Saved {len(Y)} examples from {args.hands} hands to {args.out} ({time.time() - t0:.0f}s)")
