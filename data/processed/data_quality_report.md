# Data quality report

Generated: 2026-12-16T05:33:44.539511+00:00

Games seen: 5489
Feature rows written: 4719
Skipped, not completed: 41
Skipped, missing score: 0
Skipped, not FBS vs FBS: 729
Missing home prior-season SP+: 811
Missing away prior-season SP+: 820
Games missing at least one box-score row: 0
Venues loaded: 806
Teams with inferred home venue: 138

## Rows by season

- 2021: 770
- 2022: 776
- 2023: 792
- 2024: 798
- 2025: 808
- 2026: 775

## Missing prior-season SP+ by season

- 2021: home 770, away 770
- 2022: home 5, away 5
- 2023: home 10, away 13
- 2024: home 5, away 6
- 2025: home 11, away 13
- 2026: home 10, away 13

2021 missing counts are expected. The pull starts in 2021, so 2021
games have no 2020 prior season, and 2021 rows are not used for
training. Judge the warning on 2022 and later. Large missing
counts there usually mean a team-name mismatch or a CFBD
field-name change. Run `python src/fetch_cfbd.py --inspect` to
see the raw field names.

## Leakage rule

Rolling features are snapshotted before the current game is added to team state. SP+, advanced stats, and PPA use season-1.
