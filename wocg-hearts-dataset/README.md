# World of Card Games: Hearts games, July 2025

2,030 complete four-player Hearts games (22,089 hands) played on https://worldofcardgames.com on 11 and 17 July 2025. The game server recorded them. Every hand was checked against the rules: the deals, the passes, following suit, the trick winners, the points and the running scores all agree.

## Files

- `hearts-games.ndjson`: one game per line, each line a JSON object.
- `sample-game.json`: one game, indented so it is easy to read.

```python
import json
games = [json.loads(line) for line in open("hearts-games.ndjson")]
```

## Players

Player names are removed. Inside a game, each account gets a label (`P1`, `P2`, ...) in the order it first appears. The labels do not carry from one game to the next. `bot: true` marks the site's computer players. The flag shows who held the seat when the hand was dealt. If a person left during a hand, a bot played the rest of it.

Every hand has at least one human. 4,891 hands have four humans.

## Cards and seats

A card is two characters, rank then suit. Ranks are `2`-`9`, `T`, `J`, `Q`, `K`, `A` (the ace is high). Suits are `C`, `D`, `H`, `S`. For example, `QS` is the queen of spades and `TH` is the ten of hearts.

Seats are numbered 0 to 3. Play goes from seat `s` to seat `s + 1` (mod 4). Passing left gives the cards to seat `s + 1`, right to `s + 3`, across to `s + 2`.

## A game

| Field | Meaning |
|---|---|
| `game` | Number of the game in this file |
| `date` | Day the game started (UTC) |
| `rules` | The table's rule options (see Rules) |
| `finalScores` | Score of each seat at the end |
| `winners` | Seat or seats with the lowest final score |
| `hands` | The hands, in order |

## A hand

| Field | Meaning |
|---|---|
| `hand` | Hand number in the game, from 1 |
| `players` | Seats 0 to 3: `{id, bot}` |
| `deal` | The 13 cards each seat was dealt, before passing |
| `passDirection` | `left`, `right`, `across` or `none` |
| `passed` | The 3 cards each seat passed, or `null` when there was no pass |
| `tricks` | The tricks in order: `leader`, `cards` in the order they were played (the leader's card first), `winner`, `points` |
| `claim` | `null`, or a claim of the remaining tricks (see below): `player`, `cards` each seat still held, `points` in those cards |
| `shoot` | `null`, or `{type, player, subtract}` when a player shot the moon or the sun (see below) |
| `tricksTaken` | Tricks each seat took, claimed tricks included |
| `handPoints` | Points added to each seat's score this hand |
| `gameScores` | Each seat's total after this hand |

**Claims.** When the player who leads a trick holds only cards that are sure to win, the site offers a button that takes all the remaining tricks ("TRAM", the rest are mine). Those cards are then not played out, so the hand has fewer than 13 entries in `tricks`. 61% of the hands end with a claim.

**Shooting.** A player who takes all 26 points shoots the moon. A player who takes all 13 tricks shoots the sun (39 points). Normally each other seat gets 26 (or 39) points and the shooter gets 0. If that would not leave the shooter with the lowest score, the shooter loses 26 (or 39) points instead, and `subtract` is `true`. `handPoints` shows the result either way. There are 1,249 moons and 38 suns.

## Rules

Each heart is 1 point and the queen of spades is 13. The two of clubs leads the first trick. Players must follow suit. Nobody may play the queen of spades on the first trick. Hearts cannot be led until a heart has been played, unless the leader holds only hearts. The game ends when a seat reaches 100 points, and the lowest score wins (ties share the win).

Two table options change this:

- `allowFirstTurnHearts`: when `true`, hearts may be played on the first trick. When `false`, they may not, unless the player holds only point cards.
- `standardRulesHearts`: when `true`, the passes go left, right, across, none, and repeat. When `false`, there is no hand without a pass (left, right, across, repeat), and a player who holds only hearts and the queen of spades may lead a heart before hearts are broken.

| standardRulesHearts | allowFirstTurnHearts | Games |
|---|---|---|
| true | false | 1,801 |
| false | false | 205 |
| false | true | 14 |
| true | true | 10 |

## What was removed

Player names, table ids and the time of each move. 31 games that were recorded twice appear once.

## Use

Shared for non-commercial educational research. Please do not pass the files on, and credit WorldOfCardGames.com in anything you publish with them.
