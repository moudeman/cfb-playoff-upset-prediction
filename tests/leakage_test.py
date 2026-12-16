"""Does any feature see the future?

Build the features twice. The second time, swap the scores of every game
after a cutoff date, so winners become losers. Rows before the cutoff
should not change at all. If one does, it was using a later result.

Needs the raw files in data/raw.

Usage:
    python tests/leakage_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_features

CUTOFF = pd.Timestamp("2025-10-15", tz="UTC")


def main() -> int:
    before, _ = build_features.build_features()

    original_loader = build_features.load_games

    def load_games_with_swapped_scores():
        games, report = original_loader()
        later = games["start_date"] >= CUTOFF
        games.loc[later, ["home_points", "away_points"]] = games.loc[
            later, ["away_points", "home_points"]
        ].to_numpy()
        return games, report

    build_features.load_games = load_games_with_swapped_scores
    after, _ = build_features.build_features()
    build_features.load_games = original_loader

    before = before.set_index("game_id")
    after = after.set_index("game_id").loc[before.index]
    early = before["start_date"] < CUTOFF

    # Compare every column. Blank cells in both versions count as equal.
    same = (before == after) | (before.isna() & after.isna())
    changed_early = int((~same[early].all(axis=1)).sum())
    changed_late = int((~same[~early].all(axis=1)).sum())

    print(f"Rows before the cutoff: {int(early.sum()):,}. Changed: {changed_early:,}.")
    print(f"Rows after the cutoff: {int((~early).sum()):,}. Changed: {changed_late:,}.")
    if changed_early or not changed_late:
        print("FAIL")
        return 1
    print("PASS. Earlier rows never used a later result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
