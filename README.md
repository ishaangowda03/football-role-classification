# Predicting a Player's Position From Their Stats

A multiclass classifier that predicts a footballer's primary position (GK / DF / MF / FW) from their per-90 stat profile — then uses the model's *mistakes* as the actual finding. A player whose stats don't match their listed position isn't a model error; it's a player who plays differently than their label suggests.

## The question

FBref already hints that single-position labels are an oversimplification — about 17% of players in this dataset carry a dual tag (`MF,FW`, `DF,MF`, etc). If a model trained on pure per-90 stats gets a player "wrong," does that mistake usually land on the player's actual secondary position? If so, the model isn't failing — it's finding real stylistic overlap FBref already flagged.

## What I found

| Method | Accuracy |
|---|---|
| Logistic Regression | 81.1% |
| Random Forest | 80.3% |
| **Random Forest, soft accuracy*** | **88.6%** |

\*counts a prediction as correct if it matches *either* of a player's listed positions, not just the primary one.

Roughly a third of what looks like model error is the model picking up on a real secondary role FBref had already tagged. Goalkeepers are identified perfectly — no other position's stat profile overlaps with a keeper's. Defenders and midfielders get confused with each other in both directions about 18–19% of the time, which tracks: a deep-lying midfielder and a ball-playing center-back do similar defensive work. Forwards are the shakiest class — the model calls 34% of forwards midfielders, including recognizable names (Bukayo Saka, Claudio Echeverri, Mattia Zaccagni) whose actual game leans more "creator" than "finisher."

The five most important features were a mix of attacking and defensive signals (shot volume, interceptions, shots on target, tackles won, crossing) — which makes sense, since separating attacking from defensive roles is the whole task.

## Data

[Football Players Stats 2025-2026](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026) (Kaggle) — FBref data, Big 5 European leagues. Not included in this repo; see Setup below.

## Repo structure

```
position_prediction.ipynb     # the analysis
requirements.txt              # pinned dependencies
```

## Setup

```bash
pip install -r requirements.txt
```

Download `players_data-2025_2026.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/hubertsidorowicz/football-players-stats-2025-2026) and place it in the repo root, then run the notebook top to bottom.

## Method notes

- **Mid-season transfers merged into one row per player.** 151 players appear under two clubs after a mid-season move; counting stats are summed and rates recomputed rather than treating each stint as a separate, lower-signal data point.
- **Low-minute players dropped** (under 5 nineties played) — per-90 rates on a handful of appearances are noise, not signal.
- **Goalkeeper-only stats excluded from the feature set**, not zero-filled for outfield players — a outfielder didn't "save zero shots," they were never in goal, and treating that as a real zero would mislead the model.
- **No leakage risk by construction** — this predicts a current-season label from current-season stats; there's no future result to leak, unlike a fight-outcome or match-result model.

## Ideas for follow-up

- Add league (`Comp`) as a feature — playing styles vary by competition.
- Model dual positions as multi-label instead of collapsing to a single primary tag.
- Try gradient boosting to see if it closes the forward/midfielder gap.
