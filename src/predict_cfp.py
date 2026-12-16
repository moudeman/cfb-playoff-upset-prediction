"""Generate and freeze CFP win probabilities.

The freeze file is not overwritten unless --overwrite is passed. A sidecar
JSON file records the freeze time and SHA-256 hashes for the feature file,
model file, and prediction file.
"""

# How to read this file: load the four matchup rows and the final model,
# compute home win probabilities, then either preview them or freeze
# them with a timestamp and file hashes. Frozen predictions are never
# overwritten by default.

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from common import MODELS_DIR, PROCESSED_DIR

FREEZE_DEADLINE = datetime(2026, 12, 18, 20, 0, tzinfo=ZoneInfo("America/New_York"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze CFP predictions.")
    parser.add_argument(
        "--features",
        type=Path,
        default=PROCESSED_DIR / "cfp_features.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODELS_DIR / "logistic_regression_final.pkl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "cfp_predictions.csv",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing frozen prediction file.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print probabilities without writing the frozen prediction file.",
    )
    parser.add_argument(
        "--allow-after-deadline",
        action="store_true",
        help="Testing only. Do not use for the published freeze.",
    )
    args = parser.parse_args()

    now_et = datetime.now(ZoneInfo("America/New_York"))
    if now_et >= FREEZE_DEADLINE and not args.allow_after_deadline:
        print("ERROR: the Dec 18, 2026 8:00 p.m. ET freeze deadline has passed.")
        print("Do not create or replace published predictions after kickoff.")
        return 2
    if args.output.exists() and not args.overwrite and not args.preview:
        print(f"ERROR: {args.output} already exists.")
        print("Frozen predictions are not overwritten by default.")
        print("Use --overwrite only before the deadline and only for a documented fix.")
        return 2
    if not args.features.exists():
        print(f"ERROR: CFP feature file not found: {args.features}")
        print("Run python src/build_cfp_features.py first.")
        return 1
    if not args.model.exists():
        print(f"ERROR: model file not found: {args.model}")
        print("Run python src/train_model.py first.")
        return 1

    features = pd.read_csv(args.features, low_memory=False)
    if len(features) != 4:
        print(f"ERROR: expected 4 CFP rows, found {len(features)}.")
        return 1

    with args.model.open("rb") as handle:
        bundle = pickle.load(handle)
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]
    for column in feature_columns:
        if column not in features.columns:
            features[column] = pd.NA
        features[column] = pd.to_numeric(features[column], errors="coerce")

    home_probabilities = model.predict_proba(features[feature_columns])[:, 1]
    frozen_at = now_et.isoformat()
    rows: list[dict[str, object]] = []
    for index, game in features.reset_index(drop=True).iterrows():
        home_probability = float(home_probabilities[index])
        away_probability = 1.0 - home_probability
        home_seed = int(game["home_seed"])
        away_seed = int(game["away_seed"])
        # A larger seed number is the underdog by seed.
        if home_seed > away_seed:
            upset_team = game["home_team"]
            upset_probability = home_probability
        else:
            upset_team = game["away_team"]
            upset_probability = away_probability
        predicted_winner = (
            game["home_team"] if home_probability >= 0.5 else game["away_team"]
        )
        rows.append(
            {
                "game_key": game["game_key"],
                "kickoff_et": game["kickoff_et"],
                "home_team": game["home_team"],
                "home_seed": home_seed,
                "away_team": game["away_team"],
                "away_seed": away_seed,
                "home_win_probability": round(home_probability, 6),
                "away_win_probability": round(away_probability, 6),
                "predicted_winner": predicted_winner,
                "upset_team_by_seed": upset_team,
                "upset_probability": round(float(upset_probability), 6),
                "model": "logistic_regression",
                "feature_cutoff": game.get("feature_cutoff"),
                "frozen_at_et": frozen_at,
            }
        )

    predictions = pd.DataFrame(rows)
    if args.preview:
        print("PREVIEW ONLY. Nothing was frozen or written.")
        print(predictions.to_string(index=False))
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)

    sidecar = {
        "frozen_at_et": frozen_at,
        "freeze_deadline_et": FREEZE_DEADLINE.isoformat(),
        "prediction_file": str(args.output),
        "prediction_sha256": sha256_file(args.output),
        "feature_file": str(args.features),
        "feature_sha256": sha256_file(args.features),
        "model_file": str(args.model),
        "model_sha256": sha256_file(args.model),
        "feature_columns": feature_columns,
    }
    sidecar_path = args.output.with_suffix(".freeze.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

    print(predictions.to_string(index=False))
    print(f"\nFrozen predictions written to {args.output}")
    print(f"Freeze record written to {sidecar_path}")
    print("Do not edit probabilities after kickoff.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
