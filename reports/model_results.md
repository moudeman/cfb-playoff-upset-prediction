# Model results

These numbers were computed by `src/train_model.py`. Do not edit them by hand.

## Split design

- Train: 2022-2024
- Validate: 2025
- Test: 2026 regular season
- High-stakes slices: week 13 onward plus postseason, judged separately
- Target: home team win
- Final prediction model: version 2, 12 features, refit on 2022-2026 after evaluation
- In the table below, logistic_reduced is version 2 and logistic_regression uses every feature

## Metrics

| split                          | model                    |   games |   home_win_rate |   accuracy |   log_loss |   brier_score |   mean_home_probability |   roc_auc |
|:-------------------------------|:-------------------------|--------:|----------------:|-----------:|-----------:|--------------:|------------------------:|----------:|
| train_2022_2024                | logistic_reduced         |    2366 |          0.5803 |     0.7092 |     0.5483 |        0.1859 |                  0.5803 |    0.7835 |
| train_2022_2024                | logistic_regression      |    2366 |          0.5803 |     0.7257 |     0.5382 |        0.1819 |                  0.5803 |    0.7934 |
| train_2022_2024                | baseline_always_home     |    2366 |          0.5803 |     0.5803 |     0.6802 |        0.2436 |                  0.5803 |    0.5000 |
| train_2022_2024                | baseline_higher_prior_sp |    2366 |          0.5803 |     0.6471 |     0.6118 |        0.2124 |                  0.5802 |    0.7084 |
| validation_2025                | logistic_reduced         |     808 |          0.5953 |     0.7092 |     0.5343 |        0.1816 |                  0.5766 |    0.7912 |
| validation_2025                | logistic_regression      |     808 |          0.5953 |     0.7054 |     0.5522 |        0.1888 |                  0.5781 |    0.7768 |
| validation_2025                | baseline_always_home     |     808 |          0.5953 |     0.5953 |     0.6753 |        0.2411 |                  0.5803 |    0.5000 |
| validation_2025                | baseline_higher_prior_sp |     808 |          0.5953 |     0.6720 |     0.5984 |        0.2061 |                  0.5779 |    0.7194 |
| test_2026_regular              | logistic_reduced         |     775 |          0.5974 |     0.7148 |     0.5585 |        0.1897 |                  0.5828 |    0.7693 |
| test_2026_regular              | logistic_regression      |     775 |          0.5974 |     0.7110 |     0.5653 |        0.1922 |                  0.5841 |    0.7628 |
| test_2026_regular              | baseline_always_home     |     775 |          0.5974 |     0.5974 |     0.6746 |        0.2408 |                  0.5803 |    0.5000 |
| test_2026_regular              | baseline_higher_prior_sp |     775 |          0.5974 |     0.6619 |     0.6021 |        0.2081 |                  0.5824 |    0.7150 |
| high_stakes_2025               | logistic_regression      |     183 |          0.5410 |     0.7104 |     0.5320 |        0.1805 |                  0.5541 |    0.8022 |
| high_stakes_2025               | baseline_always_home     |     183 |          0.5410 |     0.5410 |     0.6929 |        0.2499 |                  0.5803 |    0.5000 |
| high_stakes_2025               | baseline_higher_prior_sp |     183 |          0.5410 |     0.6393 |     0.6193 |        0.2144 |                  0.5666 |    0.7136 |
| high_stakes_2025               | logistic_reduced         |     183 |          0.5410 |     0.6885 |     0.5286 |        0.1794 |                  0.5528 |    0.8027 |
| high_stakes_2026_late_regular  | logistic_regression      |      80 |          0.5750 |     0.7375 |     0.5527 |        0.1842 |                  0.5638 |    0.7948 |
| high_stakes_2026_late_regular  | baseline_always_home     |      80 |          0.5750 |     0.5750 |     0.6819 |        0.2444 |                  0.5803 |    0.5000 |
| high_stakes_2026_late_regular  | baseline_higher_prior_sp |      80 |          0.5750 |     0.5875 |     0.6372 |        0.2250 |                  0.5714 |    0.6467 |
| high_stakes_2026_late_regular  | logistic_reduced         |      80 |          0.5750 |     0.8000 |     0.5420 |        0.1802 |                  0.5694 |    0.7960 |
| high_stakes_combined_2025_2026 | logistic_regression      |     263 |          0.5513 |     0.7186 |     0.5383 |        0.1816 |                  0.5570 |    0.7989 |
| high_stakes_combined_2025_2026 | baseline_always_home     |     263 |          0.5513 |     0.5513 |     0.6896 |        0.2482 |                  0.5803 |    0.5000 |
| high_stakes_combined_2025_2026 | baseline_higher_prior_sp |     263 |          0.5513 |     0.6236 |     0.6248 |        0.2176 |                  0.5681 |    0.6951 |
| high_stakes_combined_2025_2026 | logistic_reduced         |     263 |          0.5513 |     0.7224 |     0.5326 |        0.1796 |                  0.5578 |    0.8038 |

## Version 1 against version 2

Each season is tested by a model trained only on the seasons before it.
Version 2 was chosen on 2024 and 2025. 2026 was checked once, after the choice.

| split     | model     |   games |   accuracy |   log_loss |   brier_score |
|:----------|:----------|--------:|-----------:|-----------:|--------------:|
| test_2024 | version_1 |     798 |     0.6742 |     0.5882 |        0.2022 |
| test_2024 | version_2 |     798 |     0.6892 |     0.5651 |        0.1934 |
| test_2025 | version_1 |     808 |     0.7116 |     0.5537 |        0.1877 |
| test_2025 | version_2 |     808 |     0.7092 |     0.5343 |        0.1816 |
| test_2026 | version_1 |     775 |     0.7058 |     0.5831 |        0.1985 |
| test_2026 | version_2 |     775 |     0.7187 |     0.5578 |        0.1893 |

## Largest standardized coefficients, model with every feature

| feature                            |   standardized_coefficient |   absolute_coefficient |
|:-----------------------------------|---------------------------:|-----------------------:|
| strength_rating_diff               |                     0.7641 |                 0.7641 |
| power_level_diff                   |                     0.5021 |                 0.5021 |
| prior_ppa_offense_diff             |                    -0.3802 |                 0.3802 |
| prior_adv_def_success_rate_diff    |                    -0.3297 |                 0.3297 |
| roll_win_pct_diff                  |                    -0.2844 |                 0.2844 |
| prior_adv_off_havoc_diff           |                    -0.2612 |                 0.2612 |
| prior_adv_def_explosiveness_diff   |                    -0.2589 |                 0.2589 |
| roll_points_for_avg_diff           |                     0.2368 |                 0.2368 |
| prior_ppa_off_rushing_diff         |                    -0.2098 |                 0.2098 |
| prior_adv_off_explosiveness_diff   |                     0.2078 |                 0.2078 |
| prior_adv_off_rushing_success_diff |                     0.2043 |                 0.2043 |
| roll_recent_margin_avg_diff        |                     0.1946 |                 0.1946 |
| prior_adv_off_success_rate_diff    |                     0.1875 |                 0.1875 |
| prior_ppa_defense_diff             |                     0.1818 |                 0.1818 |
| roll_margin_avg_diff               |                     0.1802 |                 0.1802 |
| prior_adv_off_passing_success_diff |                     0.1682 |                 0.1682 |
| prior_ppa_def_passing_diff         |                     0.1339 |                 0.1339 |
| roll_yards_for_avg_diff            |                     0.1242 |                 0.1242 |
| matchup_def_success_vs_off         |                    -0.1195 |                 0.1195 |
| prior_sp_defense_diff              |                     0.1171 |                 0.1171 |

## How to read this

Lower log loss and Brier score are better. Accuracy only checks whether
the probability was on the correct side of 50 percent. Compare the model
with both baselines on the same split before making any claim.
