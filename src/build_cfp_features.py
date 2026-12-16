"""Build feature rows for the four CFP first-round games.

Rolling stats use completed 2026 games before the cutoff. Team quality
metrics use the 2025 season, matching the prior-season design used in
training. The matchup list comes from common.CFP_GAMES.

Usage:
    python src/build_cfp_features.py
    python src/build_cfp_features.py --cutoff 2026-12-17T23:59:59-05:00
"""

# How to read this file: resolve the eight team names, replay the 2026
# season to build rolling form, then build one feature row per playoff
# game using the same functions as training. Warnings must be fixed
# before predictions are frozen.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from build_features import (
    StrengthRatings,
    build_feature_row,
    empty_rolling_state,
    home_field_flag,
    is_fbs_game,
    is_power_team,
    load_games,
    load_prior_season_metrics,
    load_team_game_stats,
    infer_home_venues,
    load_venues,
    rolling_snapshot,
    travel_features,
    update_rolling_state,
)
from common import CFP_GAMES, PROCESSED_DIR, normalize_team_name, resolve_team_name


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CFP matchup features.")
    parser.add_argument(
        "--cutoff",
        default="2026-12-17T23:59:59-05:00",
        help="Only completed games starting at or before this time update rolling stats.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "cfp_features.csv",
    )
    args = parser.parse_args()

    cutoff = pd.to_datetime(args.cutoff, errors="coerce", utc=True)
    if pd.isna(cutoff):
        print(f"ERROR: could not parse cutoff: {args.cutoff}")
        return 2

    try:
        games, _ = load_games()
        team_stats, _ = load_team_game_stats()
        prior_metrics, _ = load_prior_season_metrics()
        venues = load_venues()
        home_venues = infer_home_venues(games, venues)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    available_teams = sorted(
        set(games["home_team"].astype(str)) | set(games["away_team"].astype(str))
    )
    resolved: dict[str, str] = {}
    missing: list[str] = []
    for game in CFP_GAMES:
        for side in ("home_team", "away_team"):
            requested = game[side]
            exact = resolve_team_name(requested, available_teams)
            if exact is None:
                missing.append(requested)
            else:
                resolved[requested] = exact
    if missing:
        print("ERROR: these CFP teams were not found in the pulled games data:")
        for team in sorted(set(missing)):
            print(f"  - {team}")
        print("Check the exact CFBD spelling, especially Miami vs Miami (FL).")
        return 1

    states: dict[str, dict[str, Any]] = {}
    season_games = games[
        (games["season"] == 2026)
        & (games["start_date"].notna())
        & (games["start_date"] <= cutoff)
    ].sort_values(["start_date", "game_id"])

    used_games = 0
    for game in season_games.to_dict("records"):
        if game.get("completed") is False:
            continue
        if game.get("home_points") is None or game.get("away_points") is None:
            continue
        home_state = states.setdefault(
            normalize_team_name(game["home_team"]), empty_rolling_state()
        )
        away_state = states.setdefault(
            normalize_team_name(game["away_team"]), empty_rolling_state()
        )
        home_stats = team_stats.get(
            (str(game["game_id"]), normalize_team_name(game["home_team"]))
        )
        away_stats = team_stats.get(
            (str(game["game_id"]), normalize_team_name(game["away_team"]))
        )
        update_rolling_state(
            home_state,
            points_for=float(game["home_points"]),
            points_against=float(game["away_points"]),
            won=float(game["home_points"]) > float(game["away_points"]),
            game_date=game.get("start_date"),
            team_stats=home_stats,
            opponent_stats=away_stats,
        )
        update_rolling_state(
            away_state,
            points_for=float(game["away_points"]),
            points_against=float(game["home_points"]),
            won=float(game["away_points"]) > float(game["home_points"]),
            game_date=game.get("start_date"),
            team_stats=away_stats,
            opponent_stats=home_stats,
        )
        used_games += 1

    # Strength ratings: replay every season in order, the same way training
    # did, and stop at the cutoff.
    strength = StrengthRatings()
    conferences: dict[str, Any] = {}
    for game in games[games["start_date"].notna() & (games["start_date"] <= cutoff)].to_dict("records"):
        if game["season"] == 2026:
            conferences[game["home_team"]] = game["home_conference"]
            conferences[game["away_team"]] = game["away_conference"]
        if game.get("completed") is False or pd.isna(game["home_points"]) or pd.isna(game["away_points"]):
            continue
        if not is_fbs_game(game):
            continue
        strength.update(
            game["home_team"], game["away_team"], int(game["season"]),
            home_field_flag(game, travel_features(game, venues, home_venues)),
            float(game["home_points"]) - float(game["away_points"]),
        )

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for matchup in CFP_GAMES:
        home_team = resolved[matchup["home_team"]]
        away_team = resolved[matchup["away_team"]]
        kickoff = pd.to_datetime(matchup["kickoff_et"], utc=True)
        game = {
            "game_id": matchup["game_key"],
            "season": 2026,
            "week": None,
            "season_type": "postseason",
            "start_date": kickoff,
            "home_team": home_team,
            "away_team": away_team,
            "home_conference": conferences.get(home_team),
            "away_conference": conferences.get(away_team),
            "neutral_site": matchup["neutral_site"],
            "conference_game": False,
            "home_points": None,
            "away_points": None,
        }
        home_state = states.get(normalize_team_name(home_team), empty_rolling_state())
        away_state = states.get(normalize_team_name(away_team), empty_rolling_state())
        if home_state["games"] == 0:
            warnings.append(f"No completed 2026 rolling games found for {home_team}.")
        if away_state["games"] == 0:
            warnings.append(f"No completed 2026 rolling games found for {away_team}.")
        home_prior = prior_metrics.get((2025, normalize_team_name(home_team)), {})
        away_prior = prior_metrics.get((2025, normalize_team_name(away_team)), {})
        if home_prior.get("sp_rating") is None:
            warnings.append(f"Missing 2025 SP+ for {home_team}.")
        if away_prior.get("sp_rating") is None:
            warnings.append(f"Missing 2025 SP+ for {away_team}.")
        travel_check = travel_features(game, venues, home_venues)
        if travel_check.get("travel_miles_diff") is None:
            warnings.append(f"Missing travel distance for {away_team} at {home_team}. Check venues.json.")

        row = build_feature_row(
            game=game,
            home_rolling=rolling_snapshot(home_state, kickoff),
            away_rolling=rolling_snapshot(away_state, kickoff),
            home_prior=home_prior,
            away_prior=away_prior,
            travel=travel_check,
            home_rating=strength.get(home_team, 2026),
            away_rating=strength.get(away_team, 2026),
        )
        row.update(
            {
                "game_key": matchup["game_key"],
                "kickoff_et": matchup["kickoff_et"],
                "home_seed": matchup["home_seed"],
                "away_seed": matchup["away_seed"],
                "requested_home_team": matchup["home_team"],
                "requested_away_team": matchup["away_team"],
                "feature_cutoff": args.cutoff,
            }
        )
        rows.append(row)

    # Team snapshot for the Excel matchup predictor: every team with
    # completed 2026 games, prior-season SP+, and current rolling form.
    snapshot_rows = []
    cutoff_ts = pd.to_datetime(args.cutoff, utc=True)
    conference_by_key = {normalize_team_name(name): value for name, value in conferences.items()}
    for team_key, state in states.items():
        if state["games"] == 0:
            continue
        prior = prior_metrics.get((2025, team_key), {})
        snap = rolling_snapshot(state, cutoff_ts)
        snapshot_rows.append(
            {
                "team": team_key,
                "prior_sp_rating": prior.get("sp_rating"),
                "prior_sp_offense": prior.get("sp_offense"),
                "prior_sp_defense": prior.get("sp_defense"),
                "roll_margin_avg": snap.get("margin_avg"),
                "roll_recent_margin_avg": snap.get("recent_margin_avg"),
                "roll_win_pct": snap.get("win_pct"),
                "roll_turnover_margin_avg": snap.get("turnover_margin_avg"),
                "roll_rest_days": snap.get("rest_days"),
                "games_played": snap.get("games_played"),
                "strength_rating": strength.get(team_key, 2026) if team_key in strength.ratings else None,
                "power_level": is_power_team(team_key, conference_by_key.get(team_key), 2026),
            }
        )
    snapshot = pd.DataFrame(snapshot_rows).sort_values("team")
    snapshot.to_csv(PROCESSED_DIR / "team_snapshot.csv", index=False)
    print(f"Wrote team snapshot with {len(snapshot)} teams.")

    frame = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    metadata = {
        "cutoff": args.cutoff,
        "completed_2026_games_used_for_rolling_stats": used_games,
        "resolved_team_names": resolved,
        "warnings": warnings,
        "prior_metric_season": 2025,
    }
    metadata_path = PROCESSED_DIR / "cfp_features_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {args.output} with {len(frame)} matchup rows.")
    print("Resolved team names: " + json.dumps(resolved))
    for warning in warnings:
        print(f"WARN {warning}")
    if warnings:
        print("Fix warnings before freezing predictions.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
