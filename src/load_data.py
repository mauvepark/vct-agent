"""Load data/vct_clean.csv into a SQLite table called player_stats.

Usage: python src/load_data.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "vct_clean.csv"
DB_PATH = DATA_DIR / "vct.db"

# Data dictionary: column name -> meaning and unit.
# One row = one player on one map of one match.
COLUMNS = {
    "match_id": "Unique ID for one match (a series of 1 to 5 maps). Use it to group or count matches.",
    "tournament": "Event name, e.g. 'VCT 2025: EMEA Stage 1'. Regional events name their region.",
    "stage": "Part of the event: Group Stage, Swiss Stage, Main Event or Playoffs.",
    "match_type": "Round or week within the stage, e.g. 'Grand Final' or 'Week 3'.",
    "match_name": "The two teams, e.g. 'NRG vs FNATIC'. Not unique, because teams can meet more than once.",
    "map": "Map name, e.g. 'Ascent'.",
    "player": "Player's in-game name.",
    "team": "Team the player represented in this match. Some players changed teams during 2025.",
    "opponent": "The other team in this match.",
    "agent": "Agent the player used on this map, in lowercase.",
    "rounds_played": "Rounds on this map. Count. All 10 players have a row, so SUM gives player-rounds, not rounds.",
    "rating": "VLR overall performance rating, higher is better. Null when not recorded.",
    "acs": "Average combat score per round on this map. Weight by rounds_played when combining rows.",
    "adr": "Average damage dealt per round. Weight by rounds_played when combining rows.",
    "kast": "Fraction (0 to 1) of rounds with a kill, assist, survival or traded death. Weight by rounds_played.",
    "headshot_rate": "Fraction (0 to 1) of the player's hits that were headshots. Total hits are not in the data.",
    "kills": "Kills on this map. Count.",
    "deaths": "Deaths on this map. Count. K/D is SUM(kills) * 1.0 / SUM(deaths); without the 1.0, SQLite drops the decimals.",
    "assists": "Assists on this map. Count.",
    "first_kills": "Rounds where the player got the first kill. Count. Null when not recorded.",
    "first_deaths": "Rounds where the player died first. Count. Null when not recorded.",
    "clutches_won": "Rounds won as the last player alive (1v1 to 1v5). Count. Null when not recorded, including all China league events. Clutch attempts are not in the data.",
}


def read_csv():
    """Read the CSV, failing if its columns do not match the dictionary."""
    # Counts with nulls would otherwise become decimals (3 -> 3.0).
    counts = {"first_kills": "Int64", "first_deaths": "Int64", "clutches_won": "Int64"}
    stats = pd.read_csv(CSV_PATH, dtype=counts)
    if list(stats.columns) != list(COLUMNS):
        raise ValueError("CSV columns do not match COLUMNS")
    return stats


def main():
    stats = read_csv()
    connection = sqlite3.connect(DB_PATH)
    stats.to_sql("player_stats", connection, if_exists="replace", index=False)
    db_rows = connection.execute("SELECT COUNT(*) FROM player_stats").fetchone()[0]
    connection.close()

    print(f"CSV rows: {len(stats)}, SQLite rows: {db_rows}")
    if db_rows != len(stats):
        raise RuntimeError("Row counts do not match")


if __name__ == "__main__":
    main()
