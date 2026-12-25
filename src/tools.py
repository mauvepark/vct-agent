"""The three tools the agent can use, and the schemas that describe them to Claude."""
import re
import sqlite3
import time
from contextlib import closing

from load_data import COLUMNS, DB_PATH

MAX_ROWS = 50
MAX_SECONDS = 5
MAX_CELL_BYTES = 100_000  # stops a query from building one enormous value

# A query must start with SELECT or WITH. Comment lines before it are fine.
READ_QUERY = re.compile(r"\s*(--[^\n]*\n\s*)*(select|with)\b", re.IGNORECASE)


def connect():
    """Open the database read-only, so no query can change the data."""
    connection = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)
    connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_CELL_BYTES)
    return connection


def get_schema():
    """Describe every column. Text columns also list their values, or 5 examples if there are many."""
    with closing(connect()) as connection:
        types = {row[1]: row[2] for row in connection.execute("PRAGMA table_info(player_stats)")}
        columns = []
        for name, meaning in COLUMNS.items():
            column = {"name": name, "type": types[name], "meaning": meaning}
            if types[name] == "TEXT":
                rows = connection.execute(f"SELECT DISTINCT {name} FROM player_stats ORDER BY {name}")
                values = [row[0] for row in rows]
                if len(values) <= MAX_ROWS:
                    column["all_values"] = values
                else:
                    column["example_values"] = values[:5]
                    column["distinct_count"] = len(values)
            columns.append(column)
    return {
        "table": "player_stats",
        "one_row_is": "one player on one map of one match",
        "columns": columns,
    }


def run_sql(query):
    """Run one read-only query. Returns columns and rows, or an error message Claude can act on."""
    if not READ_QUERY.match(query):
        return {"error": "Only a single SELECT or WITH query is allowed."}

    deadline = time.monotonic() + MAX_SECONDS
    try:
        with closing(connect()) as connection:
            # SQLite calls this every 10,000 steps and stops the query when it returns True.
            connection.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
            cursor = connection.execute(query)
            rows = cursor.fetchmany(MAX_ROWS + 1)  # one extra row shows whether there were more
            columns = [column[0] for column in cursor.description]
    except sqlite3.Error as error:
        if str(error) == "interrupted":
            return {"error": f"Query stopped after {MAX_SECONDS} seconds. Try a simpler query."}
        return {"error": f"SQL error: {error}"}

    result = {"columns": columns, "rows": rows[:MAX_ROWS], "truncated": len(rows) > MAX_ROWS}
    if result["truncated"]:
        result["note"] = f"Only the first {MAX_ROWS} rows are shown. Aggregate or filter to see the rest."
    return result


def final_answer(answer, value, answerable):
    """End the run with a structured result, or return an error if the result is malformed."""
    if "</" in answer or "<parameter" in answer:
        return {"error": "The answer text contains formatting tags. Send it again as plain text."}
    if answerable and value in (None, "", []):
        return {"error": "An answerable question needs a value. Send the answer again with one."}
    return {"answer": answer, "value": value if answerable else None, "answerable": answerable}


TOOL_FUNCTIONS = {"get_schema": get_schema, "run_sql": run_sql, "final_answer": final_answer}

# What Claude sees. "strict" makes Claude's inputs match these schemas exactly.
TOOLS = [
    {
        "name": "get_schema",
        "description": (
            "Get the columns of the player_stats table, with each column's type, meaning and "
            "values. Call this before writing any SQL."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite query against the player_stats table. Only a single SELECT "
            f"or WITH statement is allowed. Returns up to {MAX_ROWS} rows, and 'truncated' is true "
            "if there were more. If the query fails, returns an error message so you can fix it."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The SQLite query to run."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "final_answer",
        "description": (
            "Give the final answer and end the run. Call this exactly once, after your queries "
            "have finished, including when the data cannot answer the question."
        ),
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                # The answer text goes last: when it came first, the value sometimes leaked into it.
                "answerable": {
                    "type": "boolean",
                    "description": "False if the data cannot answer the question.",
                },
                "value": {
                    "description": (
                        "The key result on its own: a number (1513, not '1513'), a name, or a list "
                        "of names in ranked order. Null if the question is unanswerable."
                    ),
                    "anyOf": [
                        {"type": "number"},
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "null"},
                    ],
                },
                "answer": {
                    "type": "string",
                    "description": "Plain-English reply shown to the user.",
                },
            },
            "required": ["answerable", "value", "answer"],
            "additionalProperties": False,
        },
    },
]
