# CFB Playoff Upset Prediction

**Which first-round College Football Playoff games are most likely to end in an upset?**

I built a model in Python that gives each team's chance to win, tested it on seasons it was not trained on, found its weak spots, fixed them, and locked my four predictions before the first kickoff.

![First-round upset chances](excel/bracket.png)

The full story, with the code explained, is in the [full writeup](reports/CFB_Playoff_Upset_Writeup.pdf).

## The picks

Frozen December 16, 2026 at 12:37 a.m. ET, before the first game on December 18. An upset means the team with the larger seed number wins.

| Game | Pick | Win probability | Upset chance |
|---|---|---:|---:|
| No. 9 Indiana at No. 8 BYU | **Indiana (upset)** | 55.2% | Indiana 55.2% |
| No. 11 Iowa at No. 6 Tennessee | Tennessee | 54.0% | Iowa 46.0% |
| No. 12 Boise State at No. 5 Texas | Texas | 91.4% | Boise State 8.6% |
| No. 10 Texas Tech at No. 7 Miami (FL) | Miami | 68.8% | Texas Tech 31.2% |

The model expects about 1.4 upsets in four games, with an 84.8% chance of at least one. Those combined numbers assume the games do not affect each other.

The locked file is [`cfp_predictions.csv`](data/processed/cfp_predictions.csv). Its [freeze record](data/processed/cfp_predictions.freeze.json) holds the time and a SHA-256 hash of the predictions, so any later edit would show.

## Version 1 to version 2

I froze a first version, then checked the data and the model for problems. Two changes made it better.

| What I found | What I did | Result |
|---|---|---|
| Team strength came only from last season | Added a rating that moves after every game this season | Kept |
| The conference game input mixed even matchups with big schools hosting small ones | Replaced it with a big school against smaller school input | Kept |
| Three bowl games were listed as home games for the wrong team | Corrected them | Kept, almost no effect |
| Wins over lower-division (FCS) teams pad scoring margin | Tried leaving those games out | Dropped, it made 2025 worse |

I set the rule before looking at results: a change had to lower log loss in both 2024 and 2025. I checked 2026 once, after the choices were made. Log loss grades how good the probabilities are, and lower is better.

| Season tested | Version 1 log loss | Version 2 log loss | Version 1 accuracy | Version 2 accuracy |
|---|---:|---:|---:|---:|
| 2024, used to choose | 0.588 | **0.565** | 67.4% | 68.9% |
| 2025, used to choose | 0.554 | **0.534** | 71.2% | 70.9% |
| 2026, checked once | 0.583 | **0.558** | 70.6% | 71.9% |

Each season was tested by a model trained only on the seasons before it. The probabilities improved every year. The share of correct picks moved less, and dipped slightly in 2025.

The change flipped one playoff pick, from BYU to Indiana. Version 1 is still here in [`cfp_predictions_v1.csv`](data/processed/cfp_predictions_v1.csv).

## Does it beat simple rules?

Yes, in both seasons. Here the model trained on 2022 to 2024 only, which is why the 2026 number is slightly different from the table above.

| Share of games picked correctly | 2025 (808 games) | 2026 (775 games) |
|---|---:|---:|
| **My model** | **70.9%** | **71.5%** |
| Pick the team rated higher last season (SP+) | 67.2% | 66.2% |
| Always pick the home team | 59.5% | 59.7% |

Full results are in [`model_results.md`](reports/model_results.md).

## How it works

1. **Pull the data.** Six seasons of games, box scores, and team ratings from the CollegeFootballData API.
2. **Build the features.** One row per game, with the home team's numbers minus the away team's.
3. **Train the model.** Logistic regression with 12 inputs: last season's ratings, the season strength rating, this season's scoring margin and win rate, turnovers, rest, travel, home field, and big school against smaller school.
4. **Test it.** Split by season, never at random, so the model is always judged on later games.
5. **Refit and freeze.** Refit on 3,949 games from 2022 through 2026, then lock the four predictions.

**The season strength rating** is an Elo rating, the same idea used in chess. Every team starts at 1500 in 2021. Wins raise it, losses lower it, and beating a strong team counts more.

**Keeping future information out.** A model can look great by accident if it sees information from after the game. Ratings and season stats are recorded before each game's result is added, and SP+ comes from the season before. To check, I swapped the scores of every game after mid-October 2025 and rebuilt the data. None of the 3,490 earlier rows changed. You can run that check in [`leakage_test.py`](tests/leakage_test.py).

Betting lines are not used anywhere.

## Excel workbook

Download [`cfb_playoff_upset_workbook.xlsx`](excel/cfb_playoff_upset_workbook.xlsx) to:

- Pick any two FBS teams and get a live win probability
- See what pushed each playoff pick toward the home or away team
- Test how big a swing would flip a pick
- Simulate the first round 2,000 times

The workbook repeats the model's math in Excel formulas and checks it against the Python output.

## What to keep in mind

- **The Texas number depends on a judgment call.** I count Boise State as a smaller school because most big programs left the Pac-12 after 2023. Without that label, Texas drops from 91.4% to 74.4%. The pick stays the same. You can switch the label off in the workbook's Predictor sheet.
- **Indiana at BYU and Iowa at Tennessee are both close.** Neither favorite is above 56%.
- Injuries and player news are not in the model.
- Only about eight past games in the data are true playoff home games, so this is a regular-season model applied to the playoffs.
- Four games are too few to prove the model right or wrong.

## Run it yourself

```bash
pip install -r requirements.txt
python src/train_model.py
```

That retrains the model from the feature file in this repo. To rebuild everything from raw data, get a free key at [collegefootballdata.com](https://collegefootballdata.com/key), set it as the `CFBD_API_KEY` environment variable, and run:

```bash
python src/fetch_cfbd.py
python src/build_features.py
python src/train_model.py
python src/build_cfp_features.py
```

`src/predict_cfp.py` made the frozen file. It will not overwrite that file by default, and it will not run after the first kickoff.

## What is in this repo

| Folder | Contents |
|---|---|
| `src/` | Python scripts for the data pull, features, training, and predictions |
| `data/processed/` | Features, test scores, and the frozen predictions |
| `excel/` | The finished workbook |
| `reports/` | The full writeup and every model score |
| `tests/` | A check that no feature uses a later result. Needs the raw data. |

## Author

Matthew Oudeman, Butler University. B.S. in Business Technology and Analytics, minor in Computer Science, expected May 2027.
