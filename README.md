# Teaching a Neural Network to Play Hearts

**Luke Pyhtila and Travis Yudell** · Neural Networks final project · DIS Copenhagen, Fall 2026

> **In short:** We trained a small neural network to play the card game Hearts by showing it about 300,000 moves made by real people online. The network never saw a single rule of strategy: it only learned "in situations like this, people usually play that card." At a table of computer players that follow sensible hand-written rules, it took **23% fewer penalty points** than a player following those rules itself. A second network trained on games played *by* the rule-based player learned to copy it almost perfectly (99.6%), but it could never get better than the player it was copying.

---

## 1. The problem

### Hearts in one minute

Hearts is a trick-taking card game for four players, each playing for themselves. Everyone gets 13 cards and passes 3 of them to a neighbor. Then, in each round (a *trick*), every player plays one card. You must follow the suit that was led if you can, and whoever plays the highest card of that suit wins the trick and takes the cards.

The goal is to take as **few** points as possible:

- each heart ♥ you take is worth **1 point**
- the queen of spades Q♠ is worth **13 points**

That makes 26 points per hand. There is one twist: if a single player takes *all* 26 points, they "shoot the moon", score 0, and everyone else gets 26.

### Why it is a hard problem for a computer

Hearts is a popular test for game-playing AI because it combines several difficulties:

- **Hidden information.** You see your own 13 cards; the other 39 have to be inferred from what has been passed and played.
- **Three opponents.** Every other player is working against you, and you can't plan for one opponent the way you would in chess.
- **Delayed consequences.** A card played early can decide who is stuck with the queen of spades ten tricks later.

### Our question

> Can a neural network learn to play Hearts well just by imitating recorded games, and does it matter whether those games were played by humans or by a simple computer program?

Our objectives were to:

1. train a network that predicts which card a player will play in a given situation,
2. check whether that network actually **plays** well, against random players and against a hand-written rule-based player, and
3. compare learning from **human** games with learning from **simulated** games.

---

## 2. The data

We used two sources, deliberately made the same size so they can be compared fairly.

| | Human games | Simulated games |
|---|---|---|
| Source | [World of Card Games](https://worldofcardgames.com) (online Hearts, July 2025) | [OpenSpiel](https://github.com/google-deepmind/open_spiel) Hearts engine |
| Who played | real people (moves by the site's bots were left out) | our rule-based player in all four seats |
| Games / hands used | 1,801 games, 19,525 hands | 7,500 hands |
| Training examples | **298,784** moves | **298,343** moves |

**What one training example looks like.** Each example is a snapshot of one decision: everything the player could see at that moment, plus the card they actually played. "Everything they could see" is turned into a list of **424 numbers** (mostly 0s and 1s): which cards are in their hand, which cards each player has already played, what is on the table in the current trick, how many points everyone has taken so far, and which way cards were passed.

**Cleaning the data.**

- We kept only games played with the standard rules (1,801 of 2,030 games).
- We kept only decisions made by humans, and only card play (not the passing at the start of a hand).
- We removed *forced* moves, where only one card was legal (about 1 in 5 decisions). There is nothing to learn from them.
- We split the data into 80% for training, 10% for validation and 10% for the final test, **by whole games**, so the network is always tested on games it has never seen any part of.

**A small detective story.** When we replayed the human games move by move, about 0.3% of the moves seemed to break the rules. They all had one thing in common: a heart was led after the queen of spades had been played, but before any heart had. The dataset's documentation says only hearts "break" hearts, but the games themselves show that the queen of spades does too. With that one correction, every one of the roughly 870,000 recorded plays is legal, and when we replayed 3,000 real hands inside the OpenSpiel simulator, its idea of which cards were legal matched ours on all 134,476 decisions. That check matters: it means the games we trained on and the simulator we tested in follow exactly the same rules.

---

## 3. How it works

![Overview of the project: two data sources feed the training step, the trained networks are evaluated on unseen games and in simulated tournaments. Bottom: the network turns 424 numbers into a choice of card.](blog_figures/fig1_overview.png)

*Figure 1. Top: the pipeline. Bottom: the neural network. It reads the 424 numbers describing the situation, passes them through two layers of artificial neurons (256 and 128), and gives every card a score. Cards that are against the rules are removed, and the scores of the rest are turned into probabilities.*

### The network, without the maths

A neural network is a function with many adjustable knobs (about 148,000 in ours). It takes the 424 numbers in and produces a score for each of the 52 cards. A function called **softmax** turns those scores into probabilities ("70% K♠, 20% Q♠, …"). Before that happens, we set the probability of every illegal card to zero, so the network never has to learn the rules of the game, only the strategy.

**Training** means showing the network a situation, comparing its probabilities with the card the player really chose, and nudging all the knobs a little so the right card becomes more likely. The measure of "how wrong" it was is called the **cross-entropy loss**. Lower is better. One pass through all the training examples is called an **epoch**.

This approach, learning a strategy by predicting what good players did, is called **imitation learning** (or *behaviour cloning*). It is the same first step DeepMind used for AlphaGo, whose first network learned Go by predicting moves from human expert games.

We trained two kinds of model on each dataset:

- an **MLP** (multilayer perceptron) with two hidden layers, which can learn combinations like "I have the queen of spades *and* spades were just led", and
- a **linear model**, which can only add up evidence from each input separately. It tells us whether the extra layers are actually worth having.

### Knowing when to stop

![Learning curves: training loss keeps falling while validation loss flattens and rises after epoch 9.](blog_figures/fig2_learning_curves.png)

*Figure 2. Loss and accuracy for the MLP trained on human games. On the training games (grey) it keeps improving. On validation games it has never trained on (black), it stops improving after epoch 9. After that it is memorising the training games rather than learning general strategy (overfitting), so we kept the model from epoch 9 and stopped three epochs later.*

### What we compare against

- **Random player:** plays any legal card.
- **Rule-based player:** a few hand-written rules. Pass your most dangerous cards (high spades, high hearts); when following suit, play the highest card that still loses the trick; when you can't follow suit, get rid of the queen of spades or your highest heart.

### How we measure playing strength

Accuracy only tells us how human-like a model is. To find out how *well* it plays, we put each player at a table in the OpenSpiel simulator with three copies of an opponent (either random or rule-based) and count the penalty points it takes per hand.

Card games are very luck-heavy, so we use **duplicate deals**, a trick borrowed from tournament bridge. Every deal of the cards is played four times, with the player we are testing sitting in each of the four seats in turn. Every player we test gets exactly the same cards, so differences in luck cancel out. Each comparison uses 8,000 hands (2,000 deals × 4 seats).

---

## 4. Results

### 4.1 The network learned to predict human moves

![Bar chart: random 27%, rule-based 50%, linear human 63%, MLP human 67%, linear synthetic 41%, MLP synthetic 49%.](blog_figures/fig3_accuracy.png)

*Figure 3. How often each player picks the same card a human actually played, in test games no model had seen.*

Guessing a random legal card matches the human 27% of the time. The rule-based player matches 50%. The MLP trained on human games matches **66.7%**, clearly better than the linear model (63.2%), so the hidden layers help. For comparison, AlphaGo's first network predicted human experts' Go moves 57% of the time. A perfect score is impossible here, because different people play the same situation differently.

### 4.2 …and it plays better than the rules

![Average points per hand for each player against random and rule-based tables.](blog_figures/fig4_tournament.png)

*Figure 4. Average penalty points per hand (lower is better) with 95% confidence intervals, 8,000 hands per bar. The dashed line marks the rule-based player.*

| Player | vs. 3 random | vs. 3 rule-based |
|---|---|---|
| Random | 6.58 | 12.81 |
| Rule-based | 2.21 | 6.96 |
| Linear (human data) | 2.22 | 6.14 |
| **MLP (human data)** | **2.03** | **5.37** |
| Linear (simulated data) | 2.83 | 7.41 |
| MLP (simulated data) | 2.45 | 6.98 |

Two sanity checks first. A random player at a random table takes 6.58 points, close to the 6.5 you'd expect from splitting 26 points four ways. Four rule-based players average slightly more than 6.5 (6.96), because a moon shot hands out 78 points instead of 26.

The main result is in the right-hand panel. At a table of rule-based players, the network trained on human games takes **5.37 points per hand**, against **6.96** for a rule-based player in the same seat, with the same cards and the same opponents. That is **23% fewer points**.

### 4.3 Is the difference real?

![Paired differences from the rule-based player for each model at both tables.](blog_figures/fig5_paired_comparison.png)

*Figure 5. Each model's score minus the rule-based player's score on exactly the same deals. Bars left of zero mean fewer points than the rule-based player. "Significant" means p < 0.05.*

Because every player got identical deals, we can compare them deal by deal instead of just comparing averages. This *paired* comparison removes most of the luck and gives tighter answers. <!-- CHECK: numbers in this section come from Claude's rerun of the tournament; update them from results/paired_tests.json after you rerun scripts/tournament.py -->

- At the rule-based table, the human-trained MLP takes **1.62 ± 0.15** fewer points per hand than the rule-based player (p < 10⁻¹⁰⁰).
- Against random players the gap is small but also real: **0.18 ± 0.13** fewer points per hand (p = 0.006). From the averages alone (Figure 4) we couldn't have said this, because the two confidence intervals overlap.
- The MLP trained on simulated games is statistically indistinguishable from the rule-based player at the rule-based table (+0.01 ± 0.02).

### 4.4 Where the network saves its points

![Distribution of points per hand: the MLP has more zero-point hands and far fewer hands with 13 or more points.](blog_figures/fig6_points_distribution.png)

*Figure 6. How many points each player took per hand, at a table of rule-based opponents.*

The network's advantage comes almost entirely from avoiding the queen of spades. <!-- CHECK: percentages from Claude's rerun; update after yours --> It takes 13 or more points (which almost always means it ended up with Q♠) in **17.7%** of hands, compared with **27.2%** for the rule-based player. It also finishes with zero points in 32.1% of hands instead of 26.2%. It is very slightly more often the victim of an opponent's moon shot (3.2% vs. 2.6% of hands), a small price for the big saving on the queen.

### 4.5 Human games vs. simulated games

![2x2 grid: human-trained MLP 66.7% on human games, 46.9% on simulated; simulated-trained MLP 48.6% on human games, 99.6% on simulated.](blog_figures/fig7_cross_dataset.png)

*Figure 7. Each MLP tested on its own kind of data and on the other kind.*

The network trained on simulated games predicts the rule-based player's moves **99.6%** of the time. The rules are fixed and simple, so they are easy to copy. But that is all it can do: it plays exactly as well as the rule-based player at a rule-based table (6.98 vs. 6.96 points), and worse against random players (2.45 vs. 2.21). Each network does well only on the kind of games it learned from, and falls to under 50% accuracy on the other kind.

---

## 5. Discussion

**Copying the rules can't beat the rules.** Imitation learning reproduces whatever is in the data. Trained on rule-based games, our network became a near-perfect copy of the rule-based player and stopped there. Trained on human games, it beat that player clearly. The quality of the data set the ceiling, not the network.

**Why does copying humans beat the rules?** We can't prove the reason, but two explanations fit what we see. First, the network learns the *most common* human choice in each situation, which averages out individual players' mistakes. Second, people use information our rules ignore: which cards have already been played, who might still hold the queen of spades, and who is close to shooting the moon. Figure 6 supports this: the network's advantage is almost all in avoiding the queen of spades, exactly the kind of situation where card counting pays off.

**More training data from a weaker source doesn't help.** The simulated-data network was worse against random opponents than the player it copied (2.45 vs. 2.21). It had only ever seen games between rule-based players, and random opponents create situations it never encountered, such as hearts appearing early in a hand. This is a well-known weakness of imitation learning called *distribution shift*. The human-data network, trained on more varied games, did not have this problem.

**Accuracy is not the same as strength.** The MLP is only 3.5 percentage points more accurate than the linear model, but it takes 0.8 fewer points per hand at the rule-based table. A small number of better decisions about the queen of spades is worth a lot.

**Limitations.**

- We only tested against two simple kinds of opponent, not against humans or strong search-based programs.
- The network only plays cards. Passing is still done by the hand-written rules.
- The site records whether a seat was a bot at the start of each hand. If a person left halfway through, a bot finished the hand, so a few "human" moves may come from bots.
- The human games come from two days on one website, so they reflect the players who were online then, not "humans in general".

**Challenges and how we handled them.**

| Challenge | What we did |
|---|---|
| The dataset's documented rules didn't match its games | Found the queen-of-spades rule by replaying every move, then checked our rules against OpenSpiel on 134,476 decisions |
| The human data may not be redistributed | Documented how to obtain it, and made the simulated half of the project fully reproducible from code |
| The network memorised the training games | Validation set and early stopping (Figure 2) |
| Card luck hides real differences | Duplicate deals and paired statistical tests (Figure 5) |
| Only three weeks | We focused on imitation learning and left self-play reinforcement learning as future work |

**Related work.** Hearts has been studied in AI for decades. Sturtevant and White (2007) learned to play Hearts with reinforcement learning on hand-designed features. Demirdöver et al. (2022) combined reinforcement and supervised learning, but noted that earlier programs had not reached human-level play. Closest to us, a student team at Carleton College (Nwike et al., 2025) also used World of Card Games data, and found that a carefully hand-written rule-based player beat their Monte Carlo tree search player. Our results add to that picture: a simple rule-based player is a strong opponent, and a network trained on enough human games can still beat it.

---

## 6. Conclusion

With about 300,000 human moves and a two-layer neural network that trains in under a minute on a laptop, we built a Hearts player that takes 23% fewer points than a sensible rule-based player at a table of rule-based opponents. It is also statistically better than that player against random opponents. The comparison with simulated data shows the main lesson of the project: in imitation learning, **what you learn from matters more than how much you learn from**. A network that copies a rule-based player becomes a perfect copy of it and nothing more; a network that copies many humans picks up strategy that our rules never described.

**Future work.**

- Use the human-trained network as the starting point for **self-play reinforcement learning** (for example with PPO), so it can improve beyond the humans it copied.
- Learn the **passing** decision from the human data as well.
- Use a sequence model (such as a transformer) that reads the history of played cards directly.
- Test against humans and stronger search-based programs.

---

## Technical appendix: reproducing everything

### Repository structure

```
hearts-nn/
├── README.md               this blog post + reproduction guide
├── LICENSE
├── pyproject.toml          package definition (pip install -e .)
├── requirements.txt
├── src/hearts_nn/          the library
│   ├── cards.py            card numbering (0-51), suits, points
│   ├── encoding.py         game situation -> 424 features
│   ├── agents.py           random, rule-based and trained-network players
│   ├── game.py             playing a hand in OpenSpiel
│   ├── wocg.py             reading and replaying World of Card Games data, legal-move rules
│   ├── model.py            PolicyNet (MLP / linear), illegal-move masking, save/load
│   ├── data.py             train/validation/test split by game
│   └── evaluation.py       duplicate deals, confidence intervals, paired tests
├── scripts/                one script per pipeline step
│   ├── parse_wocg.py       human games -> data/human.npz
│   ├── generate_data.py    simulated games -> data/synthetic.npz
│   ├── train.py            trains a model -> models/*.pt + *_metrics.json
│   ├── accuracy.py         move-prediction accuracy -> results/accuracy.json
│   ├── tournament.py       duplicate-deal tournaments -> results/tournament.json (+ per-hand scores)
│   ├── evaluate.py         a single matchup, for quick experiments
│   └── plots.py            every figure in this post -> blog_figures/
├── data/                   not committed (see data/README.md)
├── models/                 trained models and their learning curves
├── results/                accuracy, tournament and paired-test results (JSON)
└── blog_figures/           every figure used in this post (PNG + PDF)
```

### Setup

Python 3.10 or newer. OpenSpiel installs directly on macOS and Linux; on Windows use WSL.

```bash
git clone <this repository>
cd hearts-nn
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the package and its dependencies
```

### Getting the data

The human games come from **[World of Card Games](https://worldofcardgames.com)**: 2,030 Hearts games recorded on 11 and 17 July 2025. They were shared with us for non-commercial educational research on the condition that the files are not passed on, so they are not in this repository. To reproduce the human-data results, request the file from World of Card Games and save it as `data/hearts-games.ndjson`. The simulated data needs nothing external.

### Running the pipeline

```bash
# 1. Data
python scripts/parse_wocg.py --data data/hearts-games.ndjson --out data/human.npz   # 298,784 examples
python scripts/generate_data.py --hands 7500 --out data/synthetic.npz --seed 0      # 298,343 examples

# 2. Training (about 30 s each on a laptop CPU)
python scripts/train.py --data data/human.npz     --model mlp    --out models/human_mlp.pt
python scripts/train.py --data data/human.npz     --model linear --out models/human_linear.pt
python scripts/train.py --data data/synthetic.npz --model mlp    --out models/synthetic_mlp.pt
python scripts/train.py --data data/synthetic.npz --model linear --out models/synthetic_linear.pt

# 3. Evaluation
python scripts/accuracy.py                    # results/accuracy.json
python scripts/tournament.py --hands 8000     # results/tournament.json + tournament_hands.npz (a few minutes)

# 4. Figures
python scripts/plots.py                       # blog_figures/ + results/paired_tests.json
```

All randomness is seeded. Dataset sizes and the random and rule-based tournament scores reproduce exactly. Trained-model results can vary slightly (about ±1 percentage point of accuracy) across machines and PyTorch versions.

### How each figure was made

Every figure is produced by one function in [`scripts/plots.py`](scripts/plots.py), from the result files listed.

| Figure | File | Code | Input data |
|---|---|---|---|
| 1. Pipeline and network overview | [`fig1_overview.png`](blog_figures/fig1_overview.png) | [`fig1_overview()`](scripts/plots.py#L65-L101) | none (diagram) |
| 2. Learning curves | [`fig2_learning_curves.png`](blog_figures/fig2_learning_curves.png) | [`fig2_learning_curves()`](scripts/plots.py#L103-L122) | `models/human_mlp_metrics.json` (from `train.py`) |
| 3. Accuracy on human games | [`fig3_accuracy.png`](blog_figures/fig3_accuracy.png) | [`fig3_accuracy()`](scripts/plots.py#L124-L140) | `results/accuracy.json` (from `accuracy.py`) |
| 4. Tournament points | [`fig4_tournament.png`](blog_figures/fig4_tournament.png) | [`fig4_tournament()`](scripts/plots.py#L142-L164) | `results/tournament.json` (from `tournament.py`) |
| 5. Paired comparison | [`fig5_paired_comparison.png`](blog_figures/fig5_paired_comparison.png) | [`fig5_paired()`](scripts/plots.py#L166-L197), test in [`paired_comparison()`](src/hearts_nn/evaluation.py#L27-L34) | `results/tournament_hands.npz` (from `tournament.py`) |
| 6. Points distribution | [`fig6_points_distribution.png`](blog_figures/fig6_points_distribution.png) | [`fig6_points_distribution()`](scripts/plots.py#L199-L217) | `results/tournament_hands.npz` |
| 7. Cross-dataset accuracy | [`fig7_cross_dataset.png`](blog_figures/fig7_cross_dataset.png) | [`fig7_cross_dataset()`](scripts/plots.py#L219-L235) | `results/accuracy.json` |

### Key implementation details

- **Features:** [`encode()`](src/hearts_nn/encoding.py) explains the layout of the 424 features. Seats are relative to the player (me, left, across, right).
- **Legal moves and the queen-of-spades rule:** [`legal_moves()`](src/hearts_nn/wocg.py#L22) and the comment at [`wocg.py` line 84](src/hearts_nn/wocg.py#L84).
- **Network and masking:** [`PolicyNet`](src/hearts_nn/model.py#L15). Illegal cards get a score of −10⁹ before the softmax.
- **Training:** Adam (learning rate 0.001), batch size 512, dropout 0.2, up to 20 epochs, early stopping with patience 3 on validation loss. The best epoch is saved.
- **Paired test:** per-deal difference averaged over the four seats; 95% interval and two-sided p-value from the normal approximation (2,000 deals).

---

## Data, credits and references

**Data:** Hearts games courtesy of [WorldOfCardGames.com](https://worldofcardgames.com), shared for non-commercial educational research. Simulations use DeepMind's [OpenSpiel](https://github.com/google-deepmind/open_spiel).

**References**

- Lanctot, M., et al. (2019). *OpenSpiel: A framework for reinforcement learning in games.* arXiv:1908.09453.
- Sturtevant, N. R., & White, A. M. (2007). Feature construction for reinforcement learning in Hearts. *Computers and Games (CG 2006)*, LNCS 4630, 122–134.
- Demirdöver, B. K., Baykal, Ö., & Alpaslan, F. N. (2022). Learning to play an imperfect information card game using reinforcement learning. *Turkish Journal of Electrical Engineering and Computer Sciences*, 30(6).
- Nwike, B., Lefevers-Scott, B., Boyle, E., & Thomas-Toth, E. (2025). *Breaking Hearts: AI approaches to the trick-based card game.* Carleton College.
- Ebert, J., Doncevic, D. T., Kloß, R., & Kesselheim, S. (2023). Hearts Gym: Learning reinforcement learning as a team event. *PMLR* 207.
- Silver, D., et al. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature*, 529, 484–489.
- Ross, S., Gordon, G., & Bagnell, D. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. *AISTATS*.
- World of Card Games (2025). *When AI learned to play Hearts* (blog post).

## How this project was made

AI was used to help generate the plots and provide inspiration to start the project. 
