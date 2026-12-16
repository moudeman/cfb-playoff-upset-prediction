"""Shared helpers for the CFB Playoff Upset Prediction project.

The CollegeFootballData API has changed field naming conventions over time
(camelCase in current responses, snake_case in some clients and older dumps).
These helpers deliberately accept both. They do not invent values: a missing
field returns None and downstream code reports the gap.
"""

# How to read this file: settings first, then the four playoff matchups,
# then small helpers that find fields and match team names. Nothing here
# touches the model. If a matchup, seed, or kickoff time changes, this is
# the one place to edit it.

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

YEARS = list(range(2021, 2027))

# The four first-round games. Matchups, seeds, and kickoff times were
# checked against the published bracket before the predictions were frozen.
CFP_GAMES = [
    {
        "game_key": "cfp_2026_01",
        "kickoff_et": "2026-12-18T20:00:00-05:00",
        "home_team": "BYU",
        "home_seed": 8,
        "away_team": "Indiana",
        "away_seed": 9,
        "neutral_site": False,
    },
    {
        "game_key": "cfp_2026_02",
        "kickoff_et": "2026-12-19T12:00:00-05:00",
        "home_team": "Tennessee",
        "home_seed": 6,
        "away_team": "Iowa",
        "away_seed": 11,
        "neutral_site": False,
    },
    {
        "game_key": "cfp_2026_03",
        "kickoff_et": "2026-12-19T15:30:00-05:00",
        "home_team": "Texas",
        "home_seed": 5,
        "away_team": "Boise State",
        "away_seed": 12,
        "neutral_site": False,
    },
    {
        "game_key": "cfp_2026_04",
        "kickoff_et": "2026-12-19T19:30:00-05:00",
        "home_team": "Miami (FL)",
        "home_seed": 7,
        "away_team": "Texas Tech",
        "away_seed": 10,
        "neutral_site": False,
    },
]

TEAM_ALIASES = {
    "miami": {"miami", "miami (fl)", "miami fl", "miami florida"},
    "miami (fl)": {"miami", "miami (fl)", "miami fl", "miami florida"},
    "boise state": {"boise state"},
    "texas tech": {"texas tech"},
}


def normalize_team_name(name: Any) -> str:
    if name is None:
        return ""
    text = str(name).strip().lower()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9() ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def team_names_match(left: Any, right: Any) -> bool:
    a = normalize_team_name(left)
    b = normalize_team_name(right)
    if a == b:
        return True
    return b in TEAM_ALIASES.get(a, set()) or a in TEAM_ALIASES.get(b, set())


def resolve_team_name(requested: str, available: Iterable[str]) -> str | None:
    """Return the exact API spelling for a requested team, if present."""
    available_list = [str(x) for x in available if x is not None]
    for candidate in available_list:
        if normalize_team_name(candidate) == normalize_team_name(requested):
            return candidate
    for candidate in available_list:
        if team_names_match(requested, candidate):
            return candidate
    return None


def first_value(record: dict[str, Any], names: Iterable[str], default: Any = None) -> Any:
    """Return the first present, non-empty value among field-name variants."""
    if not isinstance(record, dict):
        return default
    for name in names:
        if name in record and record[name] not in (None, ""):
            return record[name]
    # Last resort: case-insensitive key match.
    lowered = {str(k).lower(): v for k, v in record.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value not in (None, ""):
            return value
    return default


def nested_value(record: dict[str, Any], paths: Iterable[str], default: Any = None) -> Any:
    """Read dotted paths such as offense.successRate or offense.success_rate."""
    for path in paths:
        current: Any = record
        found = True
        for part in path.split("."):
            if isinstance(current, dict):
                value = first_value(current, [part], default=None)
                if value is None:
                    found = False
                    break
                current = value
            else:
                found = False
                break
        if found and current not in (None, ""):
            return current
    return default


def to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(str(value).replace(",", "").replace("%", ""))
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def to_int(value: Any) -> int | None:
    number = to_float(value)
    return None if number is None else int(number)


def to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    return None


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw file: {path}. Run src/fetch_cfbd.py first, or check "
            "the WARN line from the pull."
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ("data", "results", "items"):
            if isinstance(payload.get(key), list):
                return [row for row in payload[key] if isinstance(row, dict)]
    raise ValueError(f"{path} does not contain a JSON list of records.")


def raw_path(dataset: str, year: int) -> Path:
    return RAW_DIR / f"{dataset}_{year}.json"


def inspect_raw_files() -> str:
    """Summarize keys in each raw file without printing record values."""
    lines: list[str] = []
    if not RAW_DIR.exists():
        return f"Raw directory does not exist: {RAW_DIR}"
    files = sorted(RAW_DIR.glob("*.json"))
    if not files:
        return f"No JSON files found in {RAW_DIR}. Run the CFBD pull first."
    for path in files:
        try:
            records = load_json_list(path)
        except Exception as exc:  # inspection should report, not crash
            lines.append(f"{path.name}: ERROR {exc}")
            continue
        keys: set[str] = set()
        nested: set[str] = set()
        for record in records[:200]:
            for key, value in record.items():
                keys.add(str(key))
                if isinstance(value, dict):
                    for subkey in value:
                        nested.add(f"{key}.{subkey}")
                elif isinstance(value, list) and value and isinstance(value[0], dict):
                    for subkey in value[0]:
                        nested.add(f"{key}[].{subkey}")
        lines.append(f"{path.name}: {len(records)} records")
        lines.append("  keys: " + ", ".join(sorted(keys)))
        if nested:
            lines.append("  nested: " + ", ".join(sorted(nested)))
    return "\n".join(lines)
