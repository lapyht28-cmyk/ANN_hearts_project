# Hearts neural network project

Requirements: Python 3.10+, `pip install open_spiel numpy torch`

| File | What it does |
|---|---|
| `hearts_common.py` | Card helpers, 424-feature state encoding, random + rule-based agents, hand runner |
| `generate_data.py` | Simulates hands and saves training examples to `.npz` |
| `evaluate.py` | Average points per hand for an agent vs. 3 opponents (duplicate deals) |

```
python generate_data.py --hands 50000 --out data/train.npz --seed 0
python generate_data.py --hands 5000  --out data/test.npz  --seed 1
python evaluate.py --agent rule --opponents random --hands 4000
```

Each example: `X` (424 features: hand 52 | played by seat 4x52 | current trick 3x52 | points 4 | pass dir 4),
`mask` (52 legal cards), `y` (card played, 0-51), `hand_id`. Forced moves (one legal card) are skipped.
Card id = rank*4 + suit, ranks 2..A, suits C,D,H,S. Seats are relative to the player (0 = me, 1 = left...).
