"""Train and validate the logistic regression upset model.

Split design:
- Train: 2022-2024
- Validate: 2025
- Test: 2026 regular season

The model predicts home-team win probability. Features are home-minus-away
differences plus home-field and game-context indicators. Prior-season team
metrics and pregame rolling stats are built in build_features.py.

Outputs:
- models/logistic_regression.pkl
- models/feature_columns.json
- data/processed/model_metrics.csv
- data/processed/model_predictions_validation_test.csv
- data/processed/calibration.csv
- data/processed/model_coefficients.csv
- data/processed/version_comparison.csv
- reports/model_results.md
"""

# How to read this file: feature selection first, then metrics and
# calibration helpers, then main. In main, the order is splits, full
# model, baselines, reduced model, judging every model on every split
# plus the high-stakes slices, saving outputs, and finally refitting the
# reduced model through 2026 for the frozen predictions. Evaluation
# numbers come from the 2022-2024 training split only.

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

EXCLUDE_COLUMNS = {
    "game_id",
    "season",
    "week",
    "season_type",
    "start_date",
    "home_team",
    "away_team",
    "home_conference",
    "away_conference",
    "home_points",
    "away_points",
    "home_win",
    "point_margin",
}


def select_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Use difference and context features, not raw home and away levels."""
    columns: list[str] = []
    for column in frame.columns:
        if column in EXCLUDE_COLUMNS:
            continue
        if column in {"conference_game", "home_field", "travel_miles_diff", "travel_log_diff", "venue_elevation"}:
            columns.append(column)
        elif column.endswith("_diff") or column.startswith("matchup_"):
            columns.append(column)
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    # Drop features that are entirely missing in the training years.
    train_mask = frame["season"].between(2022, 2024)
    usable = [c for c in columns if numeric.loc[train_mask, c].notna().sum() >= 50]
    if not usable:
        raise ValueError("No usable numeric feature columns were found.")
    return usable


def clip_probabilities(values: np.ndarray) -> np.ndarray:
    return np.clip(values.astype(float), 1e-6, 1 - 1e-6)


def metric_row(
    *,
    split: str,
    model_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

    probs = clip_probabilities(probabilities)
    predicted = (probs >= 0.5).astype(int)
    row: dict[str, Any] = {
        "split": split,
        "model": model_name,
        "games": int(len(y_true)),
        "home_win_rate": float(np.mean(y_true)),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "mean_home_probability": float(np.mean(probs)),
    }
    row["roc_auc"] = (
        float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) == 2 else None
    )
    return row


def calibration_table(
    frame: pd.DataFrame, probabilities: np.ndarray, split: str
) -> pd.DataFrame:
    work = pd.DataFrame(
        {
            "split": split,
            "home_win": frame["home_win"].astype(float).to_numpy(),
            "probability": clip_probabilities(probabilities),
        }
    )
    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    work["probability_bucket"] = pd.cut(
        work["probability"], bins=bins, include_lowest=True, right=True
    )
    grouped = (
        work.groupby("probability_bucket", observed=False)
        .agg(
            games=("home_win", "size"),
            mean_predicted_probability=("probability", "mean"),
            actual_home_win_rate=("home_win", "mean"),
        )
        .reset_index()
    )
    grouped.insert(0, "split", split)
    grouped["probability_bucket"] = grouped["probability_bucket"].astype(str)
    return grouped


VERSION_1_COLUMNS = [
    "prior_sp_rating_diff",
    "prior_sp_offense_diff",
    "prior_sp_defense_diff",
    "roll_margin_avg_diff",
    "roll_recent_margin_avg_diff",
    "roll_win_pct_diff",
    "roll_turnover_margin_avg_diff",
    "roll_rest_days_diff",
    "travel_log_diff",
    "home_field",
    "conference_game",
]


def compare_versions(frame: pd.DataFrame, version_2_columns: list[str], make_model) -> pd.DataFrame:
    """Test both versions on 2024, 2025, and 2026, one season at a time.

    Each test trains only on the seasons before it. Version 2 was chosen
    on 2024 and 2025. 2026 was checked once, after the choice was made.
    """
    rows = []
    for season in (2024, 2025, 2026):
        train = frame[frame["season"].between(2022, season - 1)]
        test = frame[frame["season"] == season]
        for name, columns in (("version_1", VERSION_1_COLUMNS), ("version_2", version_2_columns)):
            columns = [c for c in columns if c in frame.columns]
            x_train = train[columns].apply(pd.to_numeric, errors="coerce")
            x_test = test[columns].apply(pd.to_numeric, errors="coerce")
            fitted = make_model().fit(x_train, train["home_win"])
            rows.append(metric_row(
                split=f"test_{season}", model_name=name,
                y_true=test["home_win"].to_numpy(),
                probabilities=fitted.predict_proba(x_test)[:, 1],
            ))
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the logistic regression model.")
    parser.add_argument(
        "--features",
        type=Path,
        default=PROCESSED_DIR / "game_features.csv",
        help="Path to game_features.csv.",
    )
    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Logistic regression inverse regularization strength. Default: 1.0.",
    )
    args = parser.parse_args()

    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("ERROR: scikit-learn is not installed.")
        print("Windows: py -m pip install -r requirements.txt")
        print("Mac:     pip install -r requirements.txt")
        return 2

    if not args.features.exists():
        print(f"ERROR: feature file not found: {args.features}")
        print("Run python src/build_features.py first.")
        return 1

    frame = pd.read_csv(args.features, low_memory=False)
    required = {"season", "season_type", "home_win", "prior_sp_rating_diff"}
    missing = required.difference(frame.columns)
    if missing:
        print("ERROR: feature file is missing columns: " + ", ".join(sorted(missing)))
        return 1

    frame["season"] = pd.to_numeric(frame["season"], errors="coerce")
    frame["home_win"] = pd.to_numeric(frame["home_win"], errors="coerce")
    frame = frame.dropna(subset=["season", "home_win"]).copy()
    frame["season"] = frame["season"].astype(int)
    frame["home_win"] = frame["home_win"].astype(int)

    train = frame[frame["season"].between(2022, 2024)].copy()
    validation = frame[frame["season"] == 2025].copy()
    test = frame[
        (frame["season"] == 2026)
        & (frame["season_type"].astype(str).str.lower() == "regular")
    ].copy()

    for name, split in [("train", train), ("validation", validation), ("test", test)]:
        if len(split) < 50:
            print(f"ERROR: {name} split has only {len(split)} games.")
            print("Check the raw pull and data quality report before training.")
            return 1

    feature_columns = select_feature_columns(frame)
    for split in (train, validation, test):
        for column in feature_columns:
            split[column] = pd.to_numeric(split[column], errors="coerce")

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(C=args.c, max_iter=2000, solver="lbfgs"),
            ),
        ]
    )
    model.fit(train[feature_columns], train["home_win"])

    # Baseline 1: always pick the home team. For probability metrics, use the
    # training home win rate as a constant probability.
    train_home_rate = float(train["home_win"].mean())

    # Baseline 2: always pick the team with higher prior-season SP+. For
    # probability metrics, fit a one-variable logistic model on the training
    # SP+ difference. The pick rule remains higher SP+ wins.
    sp_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=1000, solver="lbfgs")),
        ]
    )
    sp_model.fit(train[["prior_sp_rating_diff"]], train["home_win"])

    # Version 2, the playoff model: prior SP+, current form, travel, home
    # field, a season strength rating, and level of program. The last two
    # were added after version 1. See compare_versions below.
    reduced_columns = [
        c for c in [
            "prior_sp_rating_diff",
            "prior_sp_offense_diff",
            "prior_sp_defense_diff",
            "roll_margin_avg_diff",
            "roll_recent_margin_avg_diff",
            "roll_win_pct_diff",
            "roll_turnover_margin_avg_diff",
            "roll_rest_days_diff",
            "travel_log_diff",
            "home_field",
            "strength_rating_diff",
            "power_level_diff",
        ] if c in feature_columns
    ]
    reduced_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(C=args.c, max_iter=2000, solver="lbfgs")),
        ]
    )
    reduced_model.fit(train[reduced_columns], train["home_win"])

    metrics: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    split_probabilities: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]] = {}

    for split_name, split in [
        ("train_2022_2024", train),
        ("validation_2025", validation),
        ("test_2026_regular", test),
    ]:
        y_true = split["home_win"].to_numpy()
        model_probs = model.predict_proba(split[feature_columns])[:, 1]
        home_probs = np.full(len(split), train_home_rate)
        sp_probs = sp_model.predict_proba(split[["prior_sp_rating_diff"]])[:, 1]
        reduced_probs = reduced_model.predict_proba(split[reduced_columns])[:, 1]
        split_probabilities[split_name] = (split, model_probs, home_probs, sp_probs, reduced_probs)
        metrics.append(metric_row(split=split_name, model_name="logistic_reduced", y_true=y_true, probabilities=reduced_probs))

        metrics.append(
            metric_row(
                split=split_name,
                model_name="logistic_regression",
                y_true=y_true,
                probabilities=model_probs,
            )
        )
        metrics.append(
            metric_row(
                split=split_name,
                model_name="baseline_always_home",
                y_true=y_true,
                probabilities=home_probs,
            )
        )
        metrics.append(
            metric_row(
                split=split_name,
                model_name="baseline_higher_prior_sp",
                y_true=y_true,
                probabilities=sp_probs,
            )
        )

        if split_name != "train_2022_2024":
            # Calibration must describe the reduced model, since that is
            # the final design used for the playoff predictions.
            calibration_frames.append(calibration_table(split, reduced_probs, split_name))
            output = split[
                [
                    "game_id",
                    "season",
                    "week",
                    "season_type",
                    "start_date",
                    "home_team",
                    "away_team",
                    "home_points",
                    "away_points",
                    "home_win",
                ]
            ].copy()
            output.insert(0, "split", split_name)
            output["model_home_win_probability"] = model_probs
            output["reduced_model_home_win_probability"] = reduced_probs
            output["baseline_home_probability"] = home_probs
            output["baseline_sp_home_probability"] = sp_probs
            output["model_pick"] = np.where(
                model_probs >= 0.5, output["home_team"], output["away_team"]
            )
            output["model_correct"] = (
                (model_probs >= 0.5).astype(int) == y_true
            ).astype(int)
            prediction_frames.append(output)

    # High-stakes test slices. The model trains broad on all games, then we
    # also judge it narrow on the kind of game it is meant to predict:
    # late regular-season weeks, conference championships, bowls, and
    # playoff games. Week 13 onward covers roughly the last three weeks.
    def is_high_stakes(frame: pd.DataFrame) -> pd.Series:
        season_type = frame["season_type"].astype(str).str.lower()
        week = pd.to_numeric(frame["week"], errors="coerce")
        return (season_type == "postseason") | (week >= 13)

    high_stakes_sources = {
        "high_stakes_2025": split_probabilities["validation_2025"],
        "high_stakes_2026_late_regular": split_probabilities["test_2026_regular"],
    }
    combined_parts = []
    for slice_name, (split, model_probs, home_probs, sp_probs, reduced_probs) in high_stakes_sources.items():
        mask = is_high_stakes(split).to_numpy()
        if mask.sum() < 20:
            continue
        combined_parts.append(
            (split[mask], model_probs[mask], home_probs[mask], sp_probs[mask], reduced_probs[mask])
        )
        y_slice = split.loc[mask, "home_win"].to_numpy()
        for model_name, probs in [
            ("logistic_regression", model_probs[mask]),
            ("baseline_always_home", home_probs[mask]),
            ("baseline_higher_prior_sp", sp_probs[mask]),
            ("logistic_reduced", reduced_probs[mask]),
        ]:
            metrics.append(
                metric_row(
                    split=slice_name,
                    model_name=model_name,
                    y_true=y_slice,
                    probabilities=probs,
                )
            )
    if combined_parts:
        y_combined = np.concatenate(
            [part[0]["home_win"].to_numpy() for part in combined_parts]
        )
        for index, model_name in enumerate(
            ["logistic_regression", "baseline_always_home", "baseline_higher_prior_sp", "logistic_reduced"],
            start=1,
        ):
            metrics.append(
                metric_row(
                    split="high_stakes_combined_2025_2026",
                    model_name=model_name,
                    y_true=y_combined,
                    probabilities=np.concatenate(
                        [part[index] for part in combined_parts]
                    ),
                )
            )

    metrics_frame = pd.DataFrame(metrics)
    versions = compare_versions(
        frame, reduced_columns,
        lambda: Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(C=args.c, max_iter=2000, solver="lbfgs")),
        ]),
    )
    calibration = pd.concat(calibration_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    logistic = model.named_steps["logistic"]
    coefficients = pd.DataFrame(
        {
            "feature": feature_columns,
            "standardized_coefficient": logistic.coef_[0],
            "absolute_coefficient": np.abs(logistic.coef_[0]),
        }
    ).sort_values("absolute_coefficient", ascending=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / "logistic_regression.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "train_seasons": [2022, 2023, 2024],
                "validation_season": 2025,
                "test_definition": "2026 regular season",
                "target": "home_win",
            },
            handle,
        )

    # Final refit for the frozen CFP predictions. Evaluation above stays
    # honest because it used only 2022-2024 for training. The final model
    # uses the same design refit on every completed season available
    # before the playoff games: 2022 through the 2026 regular season.
    final_train = frame[frame["season"].between(2022, 2026)].copy()
    for column in feature_columns:
        final_train[column] = pd.to_numeric(final_train[column], errors="coerce")
    final_model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(C=args.c, max_iter=2000, solver="lbfgs"),
            ),
        ]
    )
    final_model.fit(final_train[reduced_columns], final_train["home_win"])
    final_logistic = final_model.named_steps["logistic"]
    final_coefficients = pd.DataFrame(
        {
            "feature": reduced_columns,
            "standardized_coefficient": final_logistic.coef_[0],
            "absolute_coefficient": np.abs(final_logistic.coef_[0]),
        }
    ).sort_values("absolute_coefficient", ascending=False)
    final_model_path = MODELS_DIR / "logistic_regression_final.pkl"
    with final_model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": final_model,
                "feature_columns": reduced_columns,
                "model_design": "version 2, 12-feature logistic regression",
                "trained_at_utc": datetime.now(timezone.utc).isoformat(),
                "train_seasons": [2022, 2023, 2024, 2025, 2026],
                "train_games": int(len(final_train)),
                "evaluation_design": "Train 2022-2024, validate 2025, test 2026 regular season, plus high-stakes slices. Final model refit through 2026 after evaluation.",
                "target": "home_win",
            },
            handle,
        )
    final_coefficients.to_csv(
        PROCESSED_DIR / "model_coefficients_final.csv", index=False
    )
    # Export everything Excel needs to reproduce the model exactly:
    # median imputation, scaling, coefficients, and intercept.
    scaling = pd.DataFrame(
        {
            "feature": reduced_columns,
            "median": final_model.named_steps["imputer"].statistics_,
            "mean": final_model.named_steps["scaler"].mean_,
            "scale": final_model.named_steps["scaler"].scale_,
            "coefficient": final_logistic.coef_[0],
            "intercept": float(final_logistic.intercept_[0]),
        }
    )
    scaling.to_csv(PROCESSED_DIR / "model_scaling_final.csv", index=False)
    (MODELS_DIR / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2) + "\n", encoding="utf-8"
    )
    metrics_frame.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)
    predictions.to_csv(
        PROCESSED_DIR / "model_predictions_validation_test.csv", index=False
    )
    calibration.to_csv(PROCESSED_DIR / "calibration.csv", index=False)
    versions.to_csv(PROCESSED_DIR / "version_comparison.csv", index=False)
    coefficients.to_csv(PROCESSED_DIR / "model_coefficients.csv", index=False)

    report_lines = [
        "# Model results",
        "",
        "These numbers were computed by `src/train_model.py`. Do not edit them by hand.",
        "",
        "## Split design",
        "",
        "- Train: 2022-2024",
        "- Validate: 2025",
        "- Test: 2026 regular season",
        "- High-stakes slices: week 13 onward plus postseason, judged separately",
        "- Target: home team win",
        "- Final prediction model: version 2, 12 features, refit on 2022-2026 after evaluation",
        "- In the table below, logistic_reduced is version 2 and logistic_regression uses every feature",
        "",
        "## Metrics",
        "",
        metrics_frame.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Version 1 against version 2",
        "",
        "Each season is tested by a model trained only on the seasons before it.",
        "Version 2 was chosen on 2024 and 2025. 2026 was checked once, after the choice.",
        "",
        versions[["split", "model", "games", "accuracy", "log_loss", "brier_score"]].to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Largest standardized coefficients, model with every feature",
        "",
        coefficients.head(20).to_markdown(index=False, floatfmt=".4f"),
        "",
        "## How to read this",
        "",
        "Lower log loss and Brier score are better. Accuracy only checks whether",
        "the probability was on the correct side of 50 percent. Compare the model",
        "with both baselines on the same split before making any claim.",
        "",
    ]
    (REPORTS_DIR / "model_results.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    print(metrics_frame.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved evaluation model to {model_path}")
    print(f"Saved final refit model to {final_model_path} trained on {len(final_train)} games")
    print(f"Saved metrics to {PROCESSED_DIR / 'model_metrics.csv'}")
    print(f"Saved calibration to {PROCESSED_DIR / 'calibration.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
