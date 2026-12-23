"""Build data/vct_clean.csv from the raw Kaggle files. One row = one player on one map of one match.

Usage: python src/build_dataset.py path/to/vct_2025

Only needed to recreate the CSV. The raw files are not in this repo:
https://www.kaggle.com/datasets/ryanluong1/valorant-champion-tour-2021-2023-data
"""
import sys
from pathlib import Path

import pandas as pd

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "vct_clean.csv"

MATCH = ["Tournament", "Stage", "Match Type", "Match Name"]  # together these identify one match
MAP = MATCH + ["Map"]
CLUTCHES = ["1v1", "1v2", "1v3", "1v4", "1v5"]

# The source labels NRG with the name of a different, tier 2 team.
TEAM_FIXES = {"Mega Minors": "NRG"}

# Raw header -> clean name, in output order.
RENAME = {
    "match_id": "match_id",
    "Tournament": "tournament",
    "Stage": "stage",
    "Match Type": "match_type",
    "Match Name": "match_name",
    "Map": "map",
    "Player": "player",
    "Team": "team",
    "opponent": "opponent",
    "Agents": "agent",
    "rounds_played": "rounds_played",
    "Rating": "rating",
    "Average Combat Score": "acs",
    "Average Damage Per Round": "adr",
    "Kill, Assist, Trade, Survive %": "kast",
    "Headshot %": "headshot_rate",
    "Kills": "kills",
    "Deaths": "deaths",
    "Assists": "assists",
    "First Kills": "first_kills",
    "First Deaths": "first_deaths",
    "clutches_won": "clutches_won",
}
COUNTS = ["kills", "deaths", "assists", "first_kills", "first_deaths", "clutches_won"]


def load_player_maps(raw):
    """Read player stats, dropping totals: 'All Maps' rows and attack/defend splits."""
    stats = pd.read_csv(raw / "matches/overview.csv", low_memory=False)
    keep = (stats["Side"] == "both") & (stats["Map"] != "All Maps") & (stats["Stage"] != "Showmatch")
    return stats[keep]


def add_rounds_and_opponent(stats, raw):
    """Rounds on a map = both teams' scores added together."""
    scores = pd.read_csv(raw / "matches/maps_scores.csv")
    scores["rounds_played"] = scores["Team A Score"] + scores["Team B Score"]
    scores = scores[MAP + ["Team A", "Team B", "rounds_played"]]
    stats = stats.merge(scores, on=MAP, how="left", validate="many_to_one")
    is_team_a = stats["Team"] == stats["Team A"]
    stats["opponent"] = stats["Team B"].where(is_team_a, stats["Team A"])
    return stats


def add_clutches(stats, raw):
    """Add up 1v1 to 1v5 wins. Maps missing from the clutch file stay null, not 0."""
    clutches = pd.read_csv(raw / "matches/kills_stats.csv")
    clutches["clutches_won"] = clutches[CLUTCHES].fillna(0).sum(axis=1)
    clutches = clutches[MAP + ["Team", "Player", "clutches_won"]]
    return stats.merge(clutches, on=MAP + ["Team", "Player"], how="left", validate="one_to_one")


def clean(stats):
    stats = stats.copy()
    stats["match_id"] = stats.groupby(MATCH, sort=False).ngroup() + 1
    for column in ["Kill, Assist, Trade, Survive %", "Headshot %"]:
        stats[column] = (stats[column].str.rstrip("%").astype(float) / 100).round(2)
    for column in ["Team", "opponent"]:
        stats[column] = stats[column].replace(TEAM_FIXES)
    stats = stats[list(RENAME)].rename(columns=RENAME)
    # Int64 keeps whole numbers whole in columns that contain nulls.
    return stats.astype({column: "Int64" for column in COUNTS})


def check(stats):
    """Stop if the data breaks the 'one player on one map' rule."""
    assert not stats.duplicated(["match_id", "map", "player"]).any(), "duplicate player-map rows"
    assert (stats.groupby(["match_id", "map", "team"]).size() == 5).all(), "a team does not have 5 players"
    assert (stats.groupby("match_id")["team"].nunique() == 2).all(), "a match does not have 2 teams"
    assert stats["rounds_played"].min() >= 13, "a map has too few rounds"


def main():
    raw = Path(sys.argv[1])
    stats = load_player_maps(raw)
    stats = add_rounds_and_opponent(stats, raw)
    stats = add_clutches(stats, raw)
    stats = clean(stats)
    check(stats)
    stats.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(stats)} rows covering {stats['match_id'].nunique()} matches")


if __name__ == "__main__":
    main()
