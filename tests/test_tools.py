import hashlib

import pytest

import load_data
import tools

SLOW_QUERY = """
WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter)
SELECT COUNT(*) FROM counter
"""


@pytest.fixture(scope="module", autouse=True)
def database():
    load_data.main()


def file_hash():
    return hashlib.sha256(load_data.DB_PATH.read_bytes()).hexdigest()


def test_valid_query():
    result = tools.run_sql("SELECT COUNT(*) AS n FROM player_stats")
    assert result == {"columns": ["n"], "rows": [(12720,)], "truncated": False}


@pytest.mark.parametrize("query", [
    "WITH t AS (SELECT 1 AS n) SELECT n FROM t",
    "-- a comment first\nselect 1 AS n",
    "SELECT 1 AS n;",
])
def test_other_valid_forms(query):
    assert tools.run_sql(query)["rows"] == [(1,)]


def test_bad_column_name_is_explained():
    result = tools.run_sql("SELECT headshots FROM player_stats")
    assert result == {"error": "SQL error: no such column: headshots"}


@pytest.mark.parametrize("query", [
    "DROP TABLE player_stats",
    "UPDATE player_stats SET kills = 0",
    "PRAGMA table_info(player_stats)",
    "WITH t AS (SELECT 1) DELETE FROM player_stats",  # allowed first word, stopped by read-only mode
    "",
])
def test_blocked_queries_change_nothing(query):
    before = file_hash()
    assert "error" in tools.run_sql(query)
    assert file_hash() == before


def test_multiple_statements_are_blocked():
    result = tools.run_sql("SELECT 1; DROP TABLE player_stats")
    assert "one statement at a time" in result["error"]


def test_semicolon_inside_text_is_allowed():
    assert tools.run_sql("SELECT 'a;b'")["rows"] == [("a;b",)]


def test_slow_query_is_stopped(monkeypatch):
    monkeypatch.setattr(tools, "MAX_SECONDS", 0.2)
    assert "Query stopped" in tools.run_sql(SLOW_QUERY)["error"]


def test_huge_value_is_blocked():
    assert "error" in tools.run_sql("SELECT hex(zeroblob(10000000))")


def test_long_result_is_cut_off():
    result = tools.run_sql("SELECT player FROM player_stats")
    assert len(result["rows"]) == 50
    assert result["truncated"] is True
    assert "first 50 rows" in result["note"]


def test_exactly_50_rows_is_not_cut_off():
    assert tools.run_sql("SELECT player FROM player_stats LIMIT 50")["truncated"] is False


def test_get_schema():
    columns = {column["name"]: column for column in tools.get_schema()["columns"]}
    assert list(columns) == list(load_data.COLUMNS)
    assert columns["acs"]["type"] == "REAL"
    assert "NRG" in columns["team"]["all_values"]
    assert columns["player"]["distinct_count"] == 313
    assert len(columns["player"]["example_values"]) == 5


def test_final_answer():
    assert tools.final_answer("ZmjjKK", "ZmjjKK", True)["value"] == "ZmjjKK"
    assert tools.final_answer("Not in the data", 5, False)["value"] is None


def test_every_tool_schema_has_a_function():
    assert [tool["name"] for tool in tools.TOOLS] == list(tools.TOOL_FUNCTIONS)
