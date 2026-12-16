"""Pull CollegeFootballData data for 2021-2026.

Usage:
    python src/fetch_cfbd.py
    python src/fetch_cfbd.py --inspect
    python src/fetch_cfbd.py --force

The API key is read only from the CFBD_API_KEY environment variable.
Never put the key in code or on GitHub.
"""

# How to read this file: DATASETS lists what to pull. request_list makes
# one API call and handles errors and rate limits. fetch_one pulls one
# dataset for one season, week by week for box scores. main loops over
# seasons and datasets, then pulls venues. Existing files are skipped, so
# rerunning is safe. The API key comes from the terminal session only.

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

from common import RAW_DIR, YEARS, inspect_raw_files, raw_path

BASE_URL = "https://api.collegefootballdata.com"

# Five datasets times six seasons equals 30 raw files. The games/teams
# endpoint requires a week, team, or conference filter, so that dataset is
# pulled week by week and combined into one file per season.
DATASETS = {
    "games": ("/games", {"classification": "fbs"}),
    "games_teams": ("/games/teams", {"classification": "fbs"}),
    "ratings_sp": ("/ratings/sp", {}),
    "advanced_season": ("/stats/season/advanced", {"excludeGarbageTime": "true"}),
    "ppa_teams": ("/ppa/teams", {}),
}


def request_list(session, dataset, year, params, timeout=60, endpoint_override=None):
    """Return (payload_or_None, made_api_call)."""
    endpoint = endpoint_override or DATASETS[dataset][0]
    try:
        response = session.get(BASE_URL + endpoint, params=params, timeout=timeout)
    except requests.RequestException as exc:
        print(f"WARN {dataset} {year}: request failed: {exc}")
        return None, True
    if response.status_code == 401:
        print(
            f"WARN {dataset} {year}: HTTP 401. The CFBD_API_KEY is missing, "
            "wrong, or was set in a different terminal window."
        )
        return None, True
    if response.status_code == 429:
        print(f"Rate limit hit on {dataset} {year}. Waiting 65 seconds, then retrying once.")
        time.sleep(65)
        try:
            response = session.get(BASE_URL + endpoint, params=params, timeout=timeout)
        except requests.RequestException as exc:
            print(f"WARN {dataset} {year}: request failed after wait: {exc}")
            return None, True
        if response.status_code == 429:
            print(f"WARN {dataset} {year}: HTTP 429 rate limit again. Stop and retry later.")
            return None, True
    if not response.ok:
        snippet = response.text[:300].replace("\n", " ")
        print(f"WARN {dataset} {year}: HTTP {response.status_code}: {snippet}")
        return None, True
    try:
        payload = response.json()
    except ValueError:
        print(f"WARN {dataset} {year}: response was not valid JSON")
        return None, True
    if not isinstance(payload, list):
        print(
            f"WARN {dataset} {year}: expected a JSON list, got "
            f"{type(payload).__name__}. File was not saved."
        )
        return None, True
    return payload, True


def save_payload(destination, payload):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(".json.tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temp_path.replace(destination)


def fetch_one(
    session: requests.Session,
    dataset: str,
    year: int,
    *,
    force: bool,
    timeout: int = 60,
) -> tuple[bool, bool]:
    """Return (success, made_api_call)."""
    endpoint, extra_params = DATASETS[dataset]
    destination = raw_path(dataset, year)

    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"SKIP {destination.name} already exists")
        return True, False

    if dataset == "games_teams":
        # The endpoint requires week, team, or conference. Pull every week
        # with seasonType=both so regular season and postseason box scores
        # land in one season file, then dedupe by game id.
        combined = []
        seen_ids = set()
        calls = 0
        for week in range(1, 21):
            params = {
                "year": year,
                "week": week,
                "seasonType": "both",
                **extra_params,
            }
            payload, made_call = request_list(
                session, dataset, year, params, timeout=timeout
            )
            calls += int(made_call)
            time.sleep(0.6)
            if payload is None:
                return False, calls
            for record in payload:
                game_id = record.get("id") if isinstance(record, dict) else None
                if game_id is not None:
                    if game_id in seen_ids:
                        continue
                    seen_ids.add(game_id)
                combined.append(record)
        if len(combined) == 0:
            print(f"WARN {dataset} {year}: API returned zero records. File was not saved.")
            return False, calls
        save_payload(destination, combined)
        print(f"OK   {destination.name}: {len(combined)} records ({calls} week calls)")
        return True, calls

    params = {"year": year, **extra_params}
    payload, made_call = request_list(session, dataset, year, params, timeout=timeout)
    if payload is None:
        return False, made_call
    if len(payload) == 0:
        print(f"WARN {dataset} {year}: API returned zero records. File was not saved.")
        return False, made_call
    save_payload(destination, payload)
    print(f"OK   {destination.name}: {len(payload)} records")
    return True, True


def main() -> int:
    parser = argparse.ArgumentParser(description="Pull CFBD data for 2021-2026.")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Print record counts and field names from existing raw files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to wait between API calls. Default: 0.25.",
    )
    args = parser.parse_args()

    if args.inspect:
        print(inspect_raw_files())
        return 0

    api_key = os.environ.get("CFBD_API_KEY", "").strip()
    if not api_key:
        print("ERROR: CFBD_API_KEY is not set in this terminal session.")
        print('Windows PowerShell: $env:CFBD_API_KEY="your-key-here"')
        print('Mac or Linux:       export CFBD_API_KEY="your-key-here"')
        print("Do not commit the key to GitHub.")
        return 2

    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "User-Agent": "cfb-playoff-upset-prediction/1.0",
        }
    )

    calls = 0
    failures: list[str] = []
    for year in YEARS:
        for dataset in DATASETS:
            success, made_call = fetch_one(session, dataset, year, force=args.force)
            calls += int(made_call)
            if not success:
                failures.append(f"{dataset}_{year}.json")
                # A bad key or rate limit will not fix itself on the next call.
                if calls and len(failures) == 1 and dataset == "games" and year == YEARS[0]:
                    print("Stopping after the first failure so the problem can be fixed.")
                    print(f"Done. API calls this run: {calls}")
                    return 1
            if made_call and args.sleep > 0:
                time.sleep(args.sleep)

    venues_path = RAW_DIR / "venues.json"
    if venues_path.exists() and venues_path.stat().st_size > 0 and not args.force:
        print("SKIP venues.json already exists")
    else:
        try:
            venues, made_call = request_list(session, "venues", 0, {}, timeout=60, endpoint_override="/venues")
            calls += int(made_call)
            if venues is None:
                raise RuntimeError("venues request failed, see WARN above")
            save_payload(venues_path, venues)
            print(f"OK venues.json: {len(venues)} records")
        except Exception as exc:
            failures.append("venues.json")
            print(f"WARN venues.json failed: {exc}")

    expected = [raw_path(dataset, year) for year in YEARS for dataset in DATASETS]
    present = [path for path in expected if path.exists() and path.stat().st_size > 0]
    print(f"Raw files present: {len(present)} of {len(expected)}")
    print(f"Done. API calls this run: {calls}")

    if failures:
        print("WARN failed files: " + ", ".join(failures))
        return 1
    if len(present) != len(expected):
        print("WARN pull is incomplete. Check the messages above.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
