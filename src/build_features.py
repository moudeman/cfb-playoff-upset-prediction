"""Build leakage-safe game features from raw CollegeFootballData JSON.

One output row represents one completed FBS-vs-FBS game from the home
team perspective. Rolling statistics use only earlier games in the same
season. SP+, advanced season stats, and PPA come from the prior season.
Current-game box score stats are used only to update later rolling values;
they are never placed on the current game row as predictors.

Usage:
    python src/build_features.py
    python src/build_features.py --inspect
"""

# How to read this file, top to bottom:
# 1. Field aliases and small parsing helpers.
# 2. Loaders that turn raw JSON into clean tables: games, box scores,
#    prior-season metrics, venues.
# 3. Rolling team state: snapshot before a game, update after it. That
#    order is the leakage control.
# 4. Travel distance from stadium locations.
# 5. Version 2 inputs: season strength rating, conference level, and a
#    home-field check for bowl games listed under the wrong home team.
# 6. build_feature_row: one game becomes one row of home-minus-away
#    difference features.
# 7. build_features: sample rules, quality counts, and the final table.

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from common import (
    PROCESSED_DIR,
    RAW_DIR,
    YEARS,
    first_value,
    inspect_raw_files,
    load_json_list,
    nested_value,
    normalize_team_name,
    raw_path,
    to_bool,
    to_float,
    to_int,
)

STAT_ALIASES = {
    "total_yards": ["totalYards", "total_yards", "total yards"],
    "rushing_yards": ["rushingYards", "rushing_yards", "rushing yards"],
    "passing_yards": [
        "netPassingYards",
        "net_passing_yards",
        "passingYards",
        "passing_yards",
        "net passing yards",
    ],
    "turnovers": ["turnovers", "turnover", "totalTurnovers"],
    "first_downs": ["firstDowns", "first_downs", "first downs"],
    "third_down_conversions": [
        "thirdDownConversions",
        "third_down_conversions",
    ],
    "third_down_attempts": ["thirdDownAttempts", "third_down_attempts"],
}


def parse_date(value: Any) -> pd.Timestamp | None:
    if value in (None, ""):
        return None
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed


def normalize_game(record: dict[str, Any], file_year: int) -> dict[str, Any] | None:
    game_id = first_value(record, ["id", "gameId", "game_id"])
    season = to_int(first_value(record, ["season", "year"])) or file_year
    home_team = first_value(record, ["homeTeam", "home_team", "homeSchool", "home_school"])
    away_team = first_value(record, ["awayTeam", "away_team", "awaySchool", "away_school"])
    if game_id is None or not home_team or not away_team:
        return None

    start = parse_date(
        first_value(record, ["startDate", "start_date", "date", "startTime", "start_time"])
    )
    return {
        "game_id": str(game_id),
        "season": season,
        "week": to_int(first_value(record, ["week"])),
        "season_type": str(
            first_value(record, ["seasonType", "season_type"], default="regular")
        ).lower(),
        "start_date": start,
        "completed": to_bool(first_value(record, ["completed", "isCompleted"])),
        "neutral_site": to_bool(
            first_value(record, ["neutralSite", "neutral_site"], default=False)
        ),
        "conference_game": to_bool(
            first_value(record, ["conferenceGame", "conference_game"], default=False)
        ),
        "home_team": str(home_team),
        "away_team": str(away_team),
        "home_id": first_value(record, ["homeId", "home_id"]),
        "away_id": first_value(record, ["awayId", "away_id"]),
        "home_conference": first_value(
            record, ["homeConference", "home_conference"]
        ),
        "away_conference": first_value(
            record, ["awayConference", "away_conference"]
        ),
        "home_classification": str(
            first_value(
                record,
                ["homeClassification", "home_classification"],
                default="",
            )
        ).lower(),
        "away_classification": str(
            first_value(
                record,
                ["awayClassification", "away_classification"],
                default="",
            )
        ).lower(),
        "venue_id": first_value(record, ["venueId", "venue_id"]),
        "venue": first_value(record, ["venue", "venueName", "venue_name"]),
        "home_points": to_float(
            first_value(record, ["homePoints", "home_points", "homeScore", "home_score"])
        ),
        "away_points": to_float(
            first_value(record, ["awayPoints", "away_points", "awayScore", "away_score"])
        ),
    }


def load_games() -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {"files": {}, "dropped_unparseable": 0}
    for year in YEARS:
        records = load_json_list(raw_path("games", year))
        parsed = 0
        for record in records:
            game = normalize_game(record, year)
            if game is None:
                report["dropped_unparseable"] += 1
                continue
            rows.append(game)
            parsed += 1
        report["files"][f"games_{year}.json"] = {
            "records": len(records),
            "parsed": parsed,
        }
    if not rows:
        raise ValueError("No games could be parsed. Run fetch_cfbd.py --inspect.")
    games = pd.DataFrame(rows).drop_duplicates(subset=["game_id"], keep="last")
    games = games.sort_values(["start_date", "season", "week", "game_id"]).reset_index(
        drop=True
    )
    return games, report


def extract_team_stats(team_record: dict[str, Any]) -> dict[str, float | None]:
    """Extract selected box-score stats from several possible layouts."""
    output: dict[str, float | None] = {key: None for key in STAT_ALIASES}

    # Layout 1: flat fields on the team record.
    for output_key, aliases in STAT_ALIASES.items():
        output[output_key] = to_float(first_value(team_record, aliases))

    # Layout 2: stats is a list of {category, stat} dictionaries.
    stats = first_value(team_record, ["stats", "statistics"], default=[])
    if isinstance(stats, list):
        by_category: dict[str, Any] = {}
        for item in stats:
            if not isinstance(item, dict):
                continue
            category = first_value(item, ["category", "name", "statName", "stat_name"])
            value = first_value(item, ["stat", "value", "statValue", "stat_value"])
            if category is not None:
                by_category[normalize_team_name(category)] = value
        for output_key, aliases in STAT_ALIASES.items():
            if output[output_key] is not None:
                continue
            for alias in aliases:
                value = by_category.get(normalize_team_name(alias))
                if value is not None:
                    output[output_key] = to_float(value)
                    break

    # Layout 3: stats is a dictionary.
    if isinstance(stats, dict):
        for output_key, aliases in STAT_ALIASES.items():
            if output[output_key] is None:
                output[output_key] = to_float(first_value(stats, aliases))

    # Third-down fields sometimes arrive as "5-12".
    third = first_value(
        team_record,
        ["thirdDownEff", "third_down_eff", "thirdDownEfficiency"],
    )
    if isinstance(third, str) and "-" in third:
        made, attempts = third.split("-", 1)
        if output["third_down_conversions"] is None:
            output["third_down_conversions"] = to_float(made)
        if output["third_down_attempts"] is None:
            output["third_down_attempts"] = to_float(attempts)
    return output


def load_team_game_stats() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, Any]]:
    """Map (game_id, normalized team) to that team's box-score stats."""
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    report: dict[str, Any] = {"files": {}, "team_rows": 0}
    for year in YEARS:
        records = load_json_list(raw_path("games_teams", year))
        count = 0
        for record in records:
            game_id = first_value(record, ["id", "gameId", "game_id"])
            if game_id is None:
                continue
            teams = first_value(record, ["teams", "teamStats", "team_stats"], default=[])
            if isinstance(teams, dict):
                teams = list(teams.values())
            if not isinstance(teams, list):
                teams = []
            # Some flattened variants put one team directly on the record.
            if not teams and first_value(record, ["school", "team", "teamName"]):
                teams = [record]
            for team_record in teams:
                if not isinstance(team_record, dict):
                    continue
                team = first_value(
                    team_record,
                    ["school", "team", "teamName", "team_name", "name"],
                )
                if not team:
                    continue
                stats = extract_team_stats(team_record)
                stats["points"] = to_float(
                    first_value(team_record, ["points", "score", "teamPoints"])
                )
                lookup[(str(game_id), normalize_team_name(team))] = stats
                count += 1
        report["files"][f"games_teams_{year}.json"] = {
            "records": len(records),
            "team_rows": count,
        }
        report["team_rows"] += count
    return lookup, report


def metric_from_paths(
    record: dict[str, Any], paths: list[str]
) -> float | None:
    return to_float(nested_value(record, paths))


def load_prior_season_metrics() -> tuple[dict[tuple[int, str], dict[str, float | None]], dict[str, Any]]:
    """Load SP+, advanced stats, and PPA by season and normalized team."""
    metrics: dict[tuple[int, str], dict[str, float | None]] = defaultdict(dict)
    report: dict[str, Any] = {"files": {}}

    for year in YEARS:
        sp_records = load_json_list(raw_path("ratings_sp", year))
        for record in sp_records:
            team = first_value(record, ["team", "school", "teamName", "team_name"])
            if not team:
                continue
            season = to_int(first_value(record, ["year", "season"])) or year
            key = (season, normalize_team_name(team))
            metrics[key].update(
                {
                    "sp_rating": metric_from_paths(
                        record, ["rating", "spRating", "sp_rating", "overall.rating"]
                    ),
                    "sp_offense": metric_from_paths(
                        record,
                        [
                            "offense.rating",
                            "offenseRating",
                            "offense_rating",
                            "offense",
                        ],
                    ),
                    "sp_defense": metric_from_paths(
                        record,
                        [
                            "defense.rating",
                            "defenseRating",
                            "defense_rating",
                            "defense",
                        ],
                    ),
                    "sp_special_teams": metric_from_paths(
                        record,
                        [
                            "specialTeams.rating",
                            "special_teams.rating",
                            "specialTeamsRating",
                            "special_teams_rating",
                        ],
                    ),
                }
            )
        report["files"][f"ratings_sp_{year}.json"] = len(sp_records)

        advanced_records = load_json_list(raw_path("advanced_season", year))
        for record in advanced_records:
            team = first_value(record, ["team", "school", "teamName", "team_name"])
            if not team:
                continue
            season = to_int(first_value(record, ["year", "season"])) or year
            key = (season, normalize_team_name(team))
            metrics[key].update(
                {
                    "adv_off_success_rate": metric_from_paths(
                        record,
                        [
                            "offense.successRate",
                            "offense.success_rate",
                            "offenseSuccessRate",
                        ],
                    ),
                    "adv_def_success_rate": metric_from_paths(
                        record,
                        [
                            "defense.successRate",
                            "defense.success_rate",
                            "defenseSuccessRate",
                        ],
                    ),
                    "adv_off_explosiveness": metric_from_paths(
                        record,
                        [
                            "offense.explosiveness",
                            "offenseExplosiveness",
                        ],
                    ),
                    "adv_def_explosiveness": metric_from_paths(
                        record,
                        [
                            "defense.explosiveness",
                            "defenseExplosiveness",
                        ],
                    ),
                    "adv_off_points_per_opp": metric_from_paths(
                        record,
                        [
                            "offense.pointsPerOpportunity",
                            "offense.points_per_opportunity",
                            "offensePointsPerOpportunity",
                        ],
                    ),
                    "adv_def_points_per_opp": metric_from_paths(
                        record,
                        [
                            "defense.pointsPerOpportunity",
                            "defense.points_per_opportunity",
                            "defensePointsPerOpportunity",
                        ],
                    ),
                    "adv_off_havoc": metric_from_paths(
                        record,
                        ["offense.havoc.total", "offense.havoc", "offenseHavoc"],
                    ),
                    "adv_def_havoc": metric_from_paths(
                        record,
                        ["defense.havoc.total", "defense.havoc", "defenseHavoc"],
                    ),
                    "adv_off_rushing_success": metric_from_paths(
                        record,
                        [
                            "offense.rushingPlays.successRate",
                            "offense.rushing_plays.success_rate",
                        ],
                    ),
                    "adv_off_passing_success": metric_from_paths(
                        record,
                        [
                            "offense.passingPlays.successRate",
                            "offense.passing_plays.success_rate",
                        ],
                    ),
                }
            )
        report["files"][f"advanced_season_{year}.json"] = len(advanced_records)

        ppa_records = load_json_list(raw_path("ppa_teams", year))
        for record in ppa_records:
            team = first_value(record, ["team", "school", "teamName", "team_name"])
            if not team:
                continue
            season = to_int(first_value(record, ["year", "season"])) or year
            key = (season, normalize_team_name(team))
            metrics[key].update(
                {
                    "ppa_offense": metric_from_paths(
                        record,
                        [
                            "offense.overall",
                            "offenseOverall",
                            "offense_overall",
                            "offense",
                        ],
                    ),
                    "ppa_defense": metric_from_paths(
                        record,
                        [
                            "defense.overall",
                            "defenseOverall",
                            "defense_overall",
                            "defense",
                        ],
                    ),
                    "ppa_off_passing": metric_from_paths(
                        record, ["offense.passing", "offensePassing"]
                    ),
                    "ppa_off_rushing": metric_from_paths(
                        record, ["offense.rushing", "offenseRushing"]
                    ),
                    "ppa_def_passing": metric_from_paths(
                        record, ["defense.passing", "defensePassing"]
                    ),
                    "ppa_def_rushing": metric_from_paths(
                        record, ["defense.rushing", "defenseRushing"]
                    ),
                }
            )
        report["files"][f"ppa_teams_{year}.json"] = len(ppa_records)

    return dict(metrics), report


PRIOR_METRIC_KEYS = [
    "sp_rating",
    "sp_offense",
    "sp_defense",
    "sp_special_teams",
    "adv_off_success_rate",
    "adv_def_success_rate",
    "adv_off_explosiveness",
    "adv_def_explosiveness",
    "adv_off_points_per_opp",
    "adv_def_points_per_opp",
    "adv_off_havoc",
    "adv_def_havoc",
    "adv_off_rushing_success",
    "adv_off_passing_success",
    "ppa_offense",
    "ppa_defense",
    "ppa_off_passing",
    "ppa_off_rushing",
    "ppa_def_passing",
    "ppa_def_rushing",
]


def empty_rolling_state() -> dict[str, Any]:
    return {
        "games": 0,
        "wins": 0.0,
        "points_for": 0.0,
        "points_against": 0.0,
        "margin": 0.0,
        "yards_for": 0.0,
        "yards_against": 0.0,
        "yards_games": 0,
        "turnovers_forced_proxy": 0.0,
        "turnovers_committed": 0.0,
        "turnover_games": 0,
        "last_game_date": None,
        "recent_margins": [],
    }


def rolling_snapshot(state: dict[str, Any], game_date: pd.Timestamp | None) -> dict[str, float | None]:
    games = state["games"]
    if games == 0:
        return {
            "games_played": 0.0,
            "win_pct": None,
            "points_for_avg": None,
            "points_against_avg": None,
            "margin_avg": None,
            "yards_for_avg": None,
            "yards_against_avg": None,
            "yards_margin_avg": None,
            "turnover_margin_avg": None,
            "recent_margin_avg": None,
            "rest_days": None,
        }
    yards_games = state["yards_games"]
    turnover_games = state["turnover_games"]
    rest_days = None
    if game_date is not None and state["last_game_date"] is not None:
        rest_days = float((game_date - state["last_game_date"]).days)
    recent = state["recent_margins"][-3:]
    return {
        "games_played": float(games),
        "win_pct": state["wins"] / games,
        "points_for_avg": state["points_for"] / games,
        "points_against_avg": state["points_against"] / games,
        "margin_avg": state["margin"] / games,
        "yards_for_avg": state["yards_for"] / yards_games if yards_games else None,
        "yards_against_avg": (
            state["yards_against"] / yards_games if yards_games else None
        ),
        "yards_margin_avg": (
            (state["yards_for"] - state["yards_against"]) / yards_games
            if yards_games
            else None
        ),
        "turnover_margin_avg": (
            (state["turnovers_forced_proxy"] - state["turnovers_committed"])
            / turnover_games
            if turnover_games
            else None
        ),
        "recent_margin_avg": sum(recent) / len(recent) if recent else None,
        "rest_days": rest_days,
    }


def update_rolling_state(
    state: dict[str, Any],
    *,
    points_for: float,
    points_against: float,
    won: bool,
    game_date: pd.Timestamp | None,
    team_stats: dict[str, Any] | None,
    opponent_stats: dict[str, Any] | None,
) -> None:
    state["games"] += 1
    state["wins"] += float(won)
    state["points_for"] += points_for
    state["points_against"] += points_against
    margin = points_for - points_against
    state["margin"] += margin
    state["recent_margins"].append(margin)
    state["last_game_date"] = game_date

    team_yards = (team_stats or {}).get("total_yards")
    opp_yards = (opponent_stats or {}).get("total_yards")
    if team_yards is not None and opp_yards is not None:
        state["yards_for"] += float(team_yards)
        state["yards_against"] += float(opp_yards)
        state["yards_games"] += 1

    team_turnovers = (team_stats or {}).get("turnovers")
    opp_turnovers = (opponent_stats or {}).get("turnovers")
    if team_turnovers is not None and opp_turnovers is not None:
        state["turnovers_committed"] += float(team_turnovers)
        state["turnovers_forced_proxy"] += float(opp_turnovers)
        state["turnover_games"] += 1


def difference(home: float | None, away: float | None) -> float | None:
    if home is None or away is None:
        return None
    return float(home) - float(away)


def load_venues() -> dict[str, dict[str, Any]]:
    """Load stadium locations keyed by venue id. Missing file means no travel."""
    path = RAW_DIR / "venues.json"
    if not path.exists():
        return {}
    venues: dict[str, dict[str, Any]] = {}
    for record in load_json_list(path):
        venue_id = first_value(record, ["id", "venueId", "venue_id"])
        lat = to_float(first_value(record, ["latitude", "lat"]))
        lon = to_float(first_value(record, ["longitude", "lon", "lng"]))
        if venue_id is None or lat is None or lon is None:
            continue
        location = first_value(record, ["location"], default={})
        if isinstance(location, dict):
            lat = lat if lat is not None else to_float(first_value(location, ["latitude", "lat"]))
            lon = lon if lon is not None else to_float(first_value(location, ["longitude", "lon", "lng"]))
        venues[str(venue_id)] = {
            "name": first_value(record, ["name", "venue", "venueName"]),
            "latitude": lat,
            "longitude": lon,
            "timezone": first_value(record, ["timezone", "timeZone"]),
            "elevation": to_float(first_value(record, ["elevation"])),
            "dome": to_bool(first_value(record, ["dome"])),
            "grass": to_bool(first_value(record, ["grass"])),
            "capacity": to_float(first_value(record, ["capacity"])),
        }
    return venues


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))


def infer_home_venues(games: pd.DataFrame, venues: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """A team's home stadium is where it plays most non-neutral home games."""
    counts: dict[str, dict[str, int]] = {}
    for game in games.to_dict("records"):
        if game.get("neutral_site"):
            continue
        venue_id = game.get("venue_id")
        if venue_id is None or str(venue_id) not in venues:
            continue
        team = normalize_team_name(game["home_team"])
        counts.setdefault(team, {})[str(venue_id)] = counts.setdefault(team, {}).get(str(venue_id), 0) + 1
    home_venues: dict[str, dict[str, Any]] = {}
    for team, venue_counts in counts.items():
        best_id = max(venue_counts, key=venue_counts.get)
        home_venues[team] = venues[best_id]
    return home_venues


def travel_features(game: dict[str, Any], venues: dict[str, dict[str, Any]], home_venues: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    """Away travel minus home travel. Positive favors the home team."""
    venue = venues.get(str(game.get("venue_id"))) if game.get("venue_id") is not None else None
    # CFP rows have no venue id; the game is at the home team's stadium.
    if venue is None and not game.get("neutral_site"):
        venue = home_venues.get(normalize_team_name(game.get("home_team")))
    home_base = home_venues.get(normalize_team_name(game.get("home_team")))
    away_base = home_venues.get(normalize_team_name(game.get("away_team")))
    if venue is None or home_base is None or away_base is None:
        return {"home_travel_miles": None, "away_travel_miles": None,
                "travel_miles_diff": None, "travel_log_diff": None,
                "venue_elevation": None if venue is None else venue.get("elevation")}
    home_miles = haversine_miles(home_base["latitude"], home_base["longitude"], venue["latitude"], venue["longitude"])
    away_miles = haversine_miles(away_base["latitude"], away_base["longitude"], venue["latitude"], venue["longitude"])
    return {
        "home_travel_miles": home_miles,
        "away_travel_miles": away_miles,
        "travel_miles_diff": away_miles - home_miles,
        "travel_log_diff": math.log1p(away_miles) - math.log1p(home_miles),
        "venue_elevation": venue.get("elevation"),
    }


# ---------------------------------------------------------------------------
# Version 2 inputs
# ---------------------------------------------------------------------------

# Conferences whose teams play at the top level. The Pac-12 counts through
# 2023. After that most of its members left for the other four.
POWER_CONFERENCES = {"SEC", "Big Ten", "Big 12", "ACC"}

# A home team that traveled farther than this is not really at home. This
# catches three bowl games listed as home games for the visiting side.
MAX_HOME_TRAVEL_MILES = 250

# Season strength rating settings. Chosen by log loss on 2022 and 2023
# games only, so 2024, 2025, and 2026 stayed out of the choice.
RATING_START = 1500.0      # every team starts here in 2021
RATING_K = 30.0            # how far one game can move a rating
RATING_HOME_EDGE = 45.0    # rating points added for a true home game
RATING_CARRYOVER = 0.7     # share of last season's rating that carries over


def is_power_team(team: Any, conference: Any, season: int) -> int:
    """1 for a top-level program, 0 otherwise. Notre Dame is independent."""
    if normalize_team_name(team) == "notre dame":
        return 1
    if conference == "Pac-12":
        return int(season <= 2023)
    return int(conference in POWER_CONFERENCES)


def home_field_flag(game: dict[str, Any], travel: dict[str, float | None]) -> float:
    """1 when the home team is truly at home, 0 otherwise."""
    if game.get("neutral_site"):
        return 0.0
    home_miles = travel.get("home_travel_miles")
    if home_miles is not None and home_miles > MAX_HOME_TRAVEL_MILES:
        return 0.0
    return 1.0


class StrengthRatings:
    """Elo-style team ratings that move after every game.

    Beating a strong team moves a rating more than beating a weak one, and
    a big win moves it more than a close one. Read a rating with get()
    before the game and call update() after it. That order keeps the
    result of a game out of its own row.
    """

    def __init__(self) -> None:
        self.ratings: dict[str, float] = {}
        self.seasons: dict[str, int] = {}

    def get(self, team: Any, season: int) -> float:
        key = normalize_team_name(team)
        if key not in self.ratings:
            self.ratings[key] = RATING_START
            self.seasons[key] = season
        # New season: pull the rating part of the way back to average.
        gap = season - self.seasons[key]
        if gap:
            self.ratings[key] = RATING_START + (self.ratings[key] - RATING_START) * RATING_CARRYOVER ** gap
            self.seasons[key] = season
        return self.ratings[key]

    def update(self, home: Any, away: Any, season: int, home_field: float, margin: float) -> None:
        # How much better the home team looked before kickoff.
        edge = self.get(home, season) - self.get(away, season) + RATING_HOME_EDGE * home_field
        expected = 1 / (1 + 10 ** (-edge / 400))
        home_won = margin > 0
        # Bigger wins count more, but each extra point counts less. The
        # second part keeps favorites from gaining too much on blowouts.
        winner_edge = edge if home_won else -edge
        size = math.log(abs(margin) + 1) * 2.2 / (winner_edge * 0.001 + 2.2)
        change = RATING_K * size * (float(home_won) - expected)
        self.ratings[normalize_team_name(home)] += change
        self.ratings[normalize_team_name(away)] -= change


def build_feature_row(
    *,
    game: dict[str, Any],
    home_rolling: dict[str, float | None],
    away_rolling: dict[str, float | None],
    home_prior: dict[str, float | None],
    away_prior: dict[str, float | None],
    travel: dict[str, float | None] | None = None,
    home_rating: float | None = None,
    away_rating: float | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "game_id": game.get("game_id"),
        "season": game.get("season"),
        "week": game.get("week"),
        "season_type": game.get("season_type"),
        "start_date": game.get("start_date"),
        "home_team": game.get("home_team"),
        "away_team": game.get("away_team"),
        "home_conference": game.get("home_conference"),
        "away_conference": game.get("away_conference"),
        "neutral_site": bool(game.get("neutral_site")),
        "conference_game": bool(game.get("conference_game")),
        "home_field": home_field_flag(game, travel or {}),
        "home_points": game.get("home_points"),
        "away_points": game.get("away_points"),
    }
    if game.get("home_points") is not None and game.get("away_points") is not None:
        row["home_win"] = int(float(game["home_points"]) > float(game["away_points"]))
        row["point_margin"] = float(game["home_points"]) - float(game["away_points"])
    else:
        row["home_win"] = None
        row["point_margin"] = None

    for key in home_rolling:
        row[f"home_roll_{key}"] = home_rolling.get(key)
        row[f"away_roll_{key}"] = away_rolling.get(key)
        row[f"roll_{key}_diff"] = difference(
            home_rolling.get(key), away_rolling.get(key)
        )

    for key in PRIOR_METRIC_KEYS:
        home_value = home_prior.get(key)
        away_value = away_prior.get(key)
        row[f"home_prior_{key}"] = home_value
        row[f"away_prior_{key}"] = away_value
        row[f"prior_{key}_diff"] = difference(home_value, away_value)

    # Matchup terms with a clear football meaning. Defensive success rate and
    # defensive PPA are better when lower, so the signs are set so a positive
    # value favors the home team.
    row["matchup_off_success_vs_def"] = difference(
        home_prior.get("adv_off_success_rate"),
        away_prior.get("adv_def_success_rate"),
    )
    row["matchup_def_success_vs_off"] = difference(
        away_prior.get("adv_off_success_rate"),
        home_prior.get("adv_def_success_rate"),
    )
    if row["matchup_def_success_vs_off"] is not None:
        row["matchup_def_success_vs_off"] = -row["matchup_def_success_vs_off"]
    row["matchup_ppa_off_vs_def"] = difference(
        home_prior.get("ppa_offense"), away_prior.get("ppa_defense")
    )
    travel = travel or {}
    row["home_travel_miles"] = travel.get("home_travel_miles")
    row["away_travel_miles"] = travel.get("away_travel_miles")
    row["travel_miles_diff"] = travel.get("travel_miles_diff")
    row["travel_log_diff"] = travel.get("travel_log_diff")
    row["venue_elevation"] = travel.get("venue_elevation")

    # Version 2: season strength and level of program, home minus away.
    season = int(game["season"])
    row["home_strength_rating"] = home_rating
    row["away_strength_rating"] = away_rating
    row["strength_rating_diff"] = difference(home_rating, away_rating)
    row["home_power"] = is_power_team(game.get("home_team"), game.get("home_conference"), season)
    row["away_power"] = is_power_team(game.get("away_team"), game.get("away_conference"), season)
    row["power_level_diff"] = float(row["home_power"] - row["away_power"])
    return row


def is_fbs_game(game: dict[str, Any]) -> bool:
    home_class = str(game.get("home_classification") or "").lower()
    away_class = str(game.get("away_classification") or "").lower()
    # The pull requests classification=fbs. If a response omits the fields,
    # keep the game and let the quality report show the missing rate.
    if not home_class and not away_class:
        return True
    return home_class == "fbs" and away_class == "fbs"


def build_features() -> tuple[pd.DataFrame, dict[str, Any]]:
    games, games_report = load_games()
    team_stats, stats_report = load_team_game_stats()
    prior_metrics, metrics_report = load_prior_season_metrics()
    venues = load_venues()
    home_venues = infer_home_venues(games, venues)

    rows: list[dict[str, Any]] = []
    states: dict[tuple[int, str], dict[str, Any]] = {}
    strength = StrengthRatings()
    quality: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "games": games_report,
        "team_game_stats": stats_report,
        "prior_season_metrics": metrics_report,
        "games_seen": int(len(games)),
        "games_written": 0,
        "skipped_not_completed": 0,
        "skipped_missing_score": 0,
        "skipped_not_fbs_vs_fbs": 0,
        "missing_home_prior_sp": 0,
        "missing_away_prior_sp": 0,
        # 2021 rows have no prior season in the pull by design (2021 metrics
        # are the prior season for 2022). Track missing SP+ by season so the
        # expected 2021 gap does not look like a team-name mismatch.
        "missing_prior_sp_by_season": {},
        "missing_team_box_score_rows": 0,
        "venues_loaded": len(venues),
        "teams_with_home_venue": len(home_venues),
        "leakage_rule": (
            "Rolling features are snapshotted before the current game is "
            "added to team state. SP+, advanced stats, and PPA use season-1."
        ),
    }

    for game in games.to_dict("records"):
        season = int(game["season"])
        home_key = (season, normalize_team_name(game["home_team"]))
        away_key = (season, normalize_team_name(game["away_team"]))
        home_state = states.setdefault(home_key, empty_rolling_state())
        away_state = states.setdefault(away_key, empty_rolling_state())

        completed = game.get("completed")
        has_score = game.get("home_points") is not None and game.get("away_points") is not None
        if completed is False:
            quality["skipped_not_completed"] += 1
            continue
        if not has_score:
            quality["skipped_missing_score"] += 1
            continue
        if not is_fbs_game(game):
            quality["skipped_not_fbs_vs_fbs"] += 1
            # Still update rolling state for the FBS team. A game against an
            # FCS opponent is real pregame information for later games.
        else:
            home_prior = prior_metrics.get(
                (season - 1, normalize_team_name(game["home_team"])), {}
            )
            away_prior = prior_metrics.get(
                (season - 1, normalize_team_name(game["away_team"])), {}
            )
            season_missing = quality["missing_prior_sp_by_season"].setdefault(
                str(season), {"home": 0, "away": 0}
            )
            if home_prior.get("sp_rating") is None:
                quality["missing_home_prior_sp"] += 1
                season_missing["home"] += 1
            if away_prior.get("sp_rating") is None:
                quality["missing_away_prior_sp"] += 1
                season_missing["away"] += 1
            travel = travel_features(game, venues, home_venues)
            rows.append(
                build_feature_row(
                    game=game,
                    home_rolling=rolling_snapshot(home_state, game.get("start_date")),
                    away_rolling=rolling_snapshot(away_state, game.get("start_date")),
                    home_prior=home_prior,
                    away_prior=away_prior,
                    travel=travel,
                    home_rating=strength.get(game["home_team"], season),
                    away_rating=strength.get(game["away_team"], season),
                )
            )
            # The row above is finished, so this result can now count.
            strength.update(
                game["home_team"], game["away_team"], season,
                home_field_flag(game, travel),
                float(game["home_points"]) - float(game["away_points"]),
            )

        home_stats = team_stats.get(
            (str(game["game_id"]), normalize_team_name(game["home_team"]))
        )
        away_stats = team_stats.get(
            (str(game["game_id"]), normalize_team_name(game["away_team"]))
        )
        if home_stats is None or away_stats is None:
            quality["missing_team_box_score_rows"] += 1

        # Update only after the feature row has been built.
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

    if not rows:
        raise ValueError(
            "No feature rows were built. Run python src/fetch_cfbd.py --inspect "
            "and check completed, classification, and score fields."
        )
    features = pd.DataFrame(rows).sort_values(
        ["season", "start_date", "game_id"]
    ).reset_index(drop=True)
    quality["games_written"] = int(len(features))
    quality["rows_by_season"] = {
        str(int(season)): int(count)
        for season, count in features.groupby("season").size().items()
    }
    quality["home_win_rate_by_season"] = {
        str(int(season)): float(rate)
        for season, rate in features.groupby("season")["home_win"].mean().items()
    }
    quality["missing_rate_top_columns"] = (
        features.isna().mean().sort_values(ascending=False).head(25).round(4).to_dict()
    )
    return features, quality


def write_quality_report(quality: dict[str, Any]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    json_path = PROCESSED_DIR / "data_quality_report.json"
    md_path = PROCESSED_DIR / "data_quality_report.md"
    json_path.write_text(json.dumps(quality, indent=2, default=str) + "\n", encoding="utf-8")
    lines = [
        "# Data quality report",
        "",
        f"Generated: {quality['generated_at_utc']}",
        "",
        f"Games seen: {quality['games_seen']}",
        f"Feature rows written: {quality['games_written']}",
        f"Skipped, not completed: {quality['skipped_not_completed']}",
        f"Skipped, missing score: {quality['skipped_missing_score']}",
        f"Skipped, not FBS vs FBS: {quality['skipped_not_fbs_vs_fbs']}",
        f"Missing home prior-season SP+: {quality['missing_home_prior_sp']}",
        f"Missing away prior-season SP+: {quality['missing_away_prior_sp']}",
        f"Games missing at least one box-score row: {quality['missing_team_box_score_rows']}",
        f"Venues loaded: {quality.get('venues_loaded', 0)}",
        f"Teams with inferred home venue: {quality.get('teams_with_home_venue', 0)}",
        "",
        "## Rows by season",
        "",
    ]
    for season, count in quality["rows_by_season"].items():
        lines.append(f"- {season}: {count}")
    lines.extend(["", "## Missing prior-season SP+ by season", ""])
    for season in sorted(quality.get("missing_prior_sp_by_season", {})):
        counts = quality["missing_prior_sp_by_season"][season]
        lines.append(f"- {season}: home {counts['home']}, away {counts['away']}")
    lines.extend(
        [
            "",
            "2021 missing counts are expected. The pull starts in 2021, so 2021",
            "games have no 2020 prior season, and 2021 rows are not used for",
            "training. Judge the warning on 2022 and later. Large missing",
            "counts there usually mean a team-name mismatch or a CFBD",
            "field-name change. Run `python src/fetch_cfbd.py --inspect` to",
            "see the raw field names.",
            "",
            "## Leakage rule",
            "",
            quality["leakage_rule"],
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-safe game features.")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print raw file field names and exit.",
    )
    args = parser.parse_args()
    if args.inspect:
        print(inspect_raw_files())
        return 0

    try:
        features, quality = build_features()
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "game_features.csv"
    features.to_csv(output, index=False)
    write_quality_report(quality)
    print(f"Wrote {output} with {len(features)} rows and {len(features.columns)} columns.")
    print("Rows by season: " + json.dumps(quality["rows_by_season"]))
    print(f"Wrote {PROCESSED_DIR / 'data_quality_report.md'}")
    missing_2022_onward = sum(
        counts["home"] + counts["away"]
        for season, counts in quality.get("missing_prior_sp_by_season", {}).items()
        if int(season) >= 2022
    )
    if missing_2022_onward:
        print(
            f"WARN {missing_2022_onward} prior-season SP+ values are missing "
            "in 2022 or later. Check team names and the data quality report "
            "before training. Missing 2021 values are expected and do not "
            "count here."
        )
    else:
        print(
            "Prior-season SP+ check passed for 2022 onward. Missing 2021 "
            "values are expected because the pull has no 2020 prior season."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
