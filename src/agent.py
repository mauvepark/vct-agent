"""The agent loop: Claude picks tools, we run them, until it gives a final answer.

Usage: python src/agent.py "Who had the most kills in 2025?"
"""
import json
import os
import sys
import time
from dataclasses import dataclass, field

import anthropic

from tools import TOOL_FUNCTIONS, TOOLS

DEFAULT_MODEL = "claude-haiku-5-5"
MAX_STEPS = 8  # one step = one request to Claude
MAX_TOKENS = 16_000  # per reply, including Claude's thinking

SYSTEM_PROMPT = """\
You answer questions about player statistics from the 2025 VALORANT Champions Tour (VCT), \
using only the player_stats table.

Rules:
1. Call get_schema before your first query.
2. Every number you state must come from a query you ran for this question. Never answer from \
general VALORANT knowledge.
3. When combining rows, weight averages (rating, acs, adr, kast) by rounds played and leave out \
rounds where the stat is null: \
SUM(acs * rounds_played) / SUM(CASE WHEN acs IS NOT NULL THEN rounds_played END).
4. When ranking by an average, rate or ratio, apply a minimum sample size and state it in your \
answer. Use the question's cutoff if it gives one. Otherwise use 200 total rounds, or a lower \
cutoff if the question covers too few rounds for that.
5. If the question is ambiguous, choose the most likely meaning and state your assumption in \
your answer.
6. If the data does not cover the question, set answerable to false and say what is missing. \
Do not substitute a different statistic for the one asked about.
7. Always finish by calling final_answer on its own, after you have seen your query results. \
Keep the answer to a few sentences.
"""


@dataclass
class Result:
    """Everything one run produced."""

    question: str
    status: str = "running"  # ends as: answered, unstructured, step_limit or stopped
    answer: str = ""
    value: object = None
    answerable: bool | None = None  # None when Claude never called final_answer
    queries: list = field(default_factory=list)  # each: query, plus run_sql's result
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


def ask(question, client=None):
    """Answer one question. Tests pass in a fake client; otherwise the real API is used."""
    client = client or anthropic.Anthropic()
    result = Result(question)
    messages = [{"role": "user", "content": question}]
    start = time.monotonic()

    while result.status == "running":
        if result.steps == MAX_STEPS:
            result.status = "step_limit"
            result.answer = f"I couldn't finish answering within {MAX_STEPS} steps. Try a simpler question."
            break

        response = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL),
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        result.steps += 1
        result.input_tokens += response.usage.input_tokens
        result.output_tokens += response.usage.output_tokens

        if response.stop_reason == "tool_use":
            tool_results = run_tools(response.content, result)
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})
        else:
            finish_without_tool(response, result)

    result.seconds = round(time.monotonic() - start, 2)
    return result


def run_tools(content, result):
    """Run every tool Claude asked for. Returns one tool_result per call, in one list."""
    calls = [block for block in content if block.type == "tool_use"]
    tool_results = []
    for call in calls:
        if call.name == "final_answer" and len(calls) > 1:
            # Claude wrote this answer before seeing the other tools' results.
            output = {"error": "Call final_answer on its own, after reading the other results."}
        else:
            output = TOOL_FUNCTIONS[call.name](**call.input)

        if call.name == "run_sql":
            result.queries.append({"query": call.input["query"], **output})
        if call.name == "final_answer" and "error" not in output:
            result.status = "answered"
            result.answer = output["answer"]
            result.value = output["value"]
            result.answerable = output["answerable"]

        tool_results.append({
            "type": "tool_result",
            "tool_use_id": call.id,
            "content": json.dumps(output, ensure_ascii=False, default=str),
            "is_error": "error" in output,
        })
    return tool_results


def finish_without_tool(response, result):
    """End a run where Claude stopped without calling final_answer."""
    text = "".join(block.text for block in response.content if block.type == "text")
    if response.stop_reason == "end_turn" and text:
        result.status = "unstructured"
        result.answer = text
    else:
        # For example max_tokens or refusal. Any text may be incomplete, so don't show it.
        result.status = "stopped"
        result.answer = f"Claude stopped before giving an answer (reason: {response.stop_reason})."


def print_trace(result):
    """Show every query and the outcome of one run."""
    print(f"QUESTION: {result.question}")
    for number, entry in enumerate(result.queries, start=1):
        print(f"\nQUERY {number}:\n{entry['query']}")
        if "error" in entry:
            print(f"-> {entry['error']}")
        else:
            print(f"-> {entry['columns']}")
            for row in entry["rows"]:
                print(f"   {row}")
    print(f"\nANSWER: {result.answer}")
    print(f"value={result.value!r} answerable={result.answerable} status={result.status}")
    print(
        f"steps={result.steps} input_tokens={result.input_tokens} "
        f"output_tokens={result.output_tokens} seconds={result.seconds}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Usage: python src/agent.py "your question"')
    print_trace(ask(sys.argv[1]))
