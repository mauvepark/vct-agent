"""Tests for the agent loop. A fake client plays Claude's part, so nothing here costs money."""
import json
from types import SimpleNamespace

import pytest

import agent
import load_data

GOOD_QUERY = "SELECT COUNT(*) AS n FROM player_stats"
BAD_QUERY = "SELECT headshots FROM player_stats"
ANSWER = {"answer": "There are 12,720 rows.", "value": 12720, "answerable": True}


@pytest.fixture(scope="module", autouse=True)
def database():
    load_data.main()


class FakeClient:
    """Returns scripted replies in order and remembers what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self  # so that client.messages.create() works

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        return self.replies.pop(0)


def reply(stop_reason, *content):
    usage = SimpleNamespace(input_tokens=100, output_tokens=10)
    return SimpleNamespace(stop_reason=stop_reason, content=list(content), usage=usage)


def text(words):
    return SimpleNamespace(type="text", text=words)


def tool(name, call_id="call_1", **inputs):
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=inputs)


def last_tool_results(client):
    """The tool results sent to Claude in the most recent request."""
    return client.requests[-1]["messages"][-1]["content"]


def test_normal_run():
    client = FakeClient(
        reply("tool_use", tool("get_schema")),
        reply("tool_use", tool("run_sql", query=GOOD_QUERY)),
        reply("tool_use", tool("final_answer", **ANSWER)),
    )
    result = agent.ask("How many rows?", client)

    assert result.status == "answered"
    assert (result.answer, result.value, result.answerable) == tuple(ANSWER.values())
    assert result.queries == [
        {"query": GOOD_QUERY, "columns": ["n"], "rows": [(12720,)], "truncated": False}
    ]
    assert (result.steps, result.input_tokens, result.output_tokens) == (3, 300, 30)
    # Claude was sent the real query result, matched to its call.
    sent = last_tool_results(client)[0]
    assert (sent["tool_use_id"], sent["is_error"]) == ("call_1", False)
    assert json.loads(sent["content"])["rows"] == [[12720]]


def test_recovers_from_sql_error():
    client = FakeClient(
        reply("tool_use", tool("run_sql", query=BAD_QUERY)),
        reply("tool_use", tool("run_sql", query=GOOD_QUERY)),
        reply("tool_use", tool("final_answer", **ANSWER)),
    )
    result = agent.ask("How many rows?", client)

    error_sent = client.requests[1]["messages"][-1]["content"][0]
    assert error_sent["is_error"] is True
    assert "no such column: headshots" in error_sent["content"]
    assert result.status == "answered"
    assert [entry["query"] for entry in result.queries] == [BAD_QUERY, GOOD_QUERY]


def test_stops_at_step_limit():
    replies = [reply("tool_use", tool("run_sql", query=GOOD_QUERY))] * (agent.MAX_STEPS + 1)
    client = FakeClient(*replies)
    result = agent.ask("How many rows?", client)

    assert result.status == "step_limit"
    assert result.steps == len(client.requests) == agent.MAX_STEPS
    assert "8 steps" in result.answer
    assert result.answerable is None


def test_plain_text_reply_is_unstructured():
    result = agent.ask("Hi", FakeClient(reply("end_turn", text("Hello!"))))
    assert (result.status, result.answer) == ("unstructured", "Hello!")
    assert result.answerable is None


def test_every_parallel_call_gets_a_result():
    client = FakeClient(
        reply("tool_use", tool("run_sql", "a", query=GOOD_QUERY), tool("run_sql", "b", query=BAD_QUERY)),
        reply("tool_use", tool("final_answer", **ANSWER)),
    )
    agent.ask("How many rows?", client)
    sent = [(item["tool_use_id"], item["is_error"]) for item in last_tool_results(client)]
    assert sent == [("a", False), ("b", True)]


def test_answer_sent_alongside_a_query_is_rejected():
    guess = {"answer": "A guess.", "value": 1, "answerable": True}
    client = FakeClient(
        reply("tool_use", tool("run_sql", "a", query=GOOD_QUERY), tool("final_answer", "b", **guess)),
        reply("tool_use", tool("final_answer", **ANSWER)),
    )
    result = agent.ask("How many rows?", client)
    assert last_tool_results(client)[1]["is_error"] is True
    assert result.value == 12720


@pytest.mark.parametrize("reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_early_stop_runs_no_tools(reason):
    client = FakeClient(reply(reason, text("Half an ans"), tool("run_sql", query=GOOD_QUERY)))
    result = agent.ask("How many rows?", client)
    assert result.status == "stopped"
    assert reason in result.answer
    assert result.queries == []


@pytest.mark.parametrize("malformed", [
    {"answer": "The top player is A.</answer>", "value": "A", "answerable": True},
    {"answer": "The top player is A.", "value": None, "answerable": True},
])
def test_malformed_answer_is_sent_back(malformed):
    client = FakeClient(
        reply("tool_use", tool("final_answer", **malformed)),
        reply("tool_use", tool("final_answer", **ANSWER)),
    )
    result = agent.ask("How many rows?", client)
    assert last_tool_results(client)[0]["is_error"] is True
    assert (result.answer, result.steps) == (ANSWER["answer"], 2)


def test_unanswerable_question():
    final = {"answer": "Dates are not in the data.", "value": None, "answerable": False}
    result = agent.ask("When was the final?", FakeClient(reply("tool_use", tool("final_answer", **final))))
    assert (result.status, result.value, result.answerable) == ("answered", None, False)


def test_model_can_be_changed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MODEL", "some-other-model")
    client = FakeClient(reply("end_turn", text("Hello!")))
    agent.ask("Hi", client)
    assert client.requests[0]["model"] == "some-other-model"
