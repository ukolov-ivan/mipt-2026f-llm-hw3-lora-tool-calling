"""Prompt construction, output parsing, few-shot demo selection."""
import json

from score import normalize_calls

SYSTEM = (
    "Return only a JSON array of tool calls for the request: objects with keys "
    '"name" and "arguments". Use exact parameter names and JSON types; omit '
    "unspecified optional arguments. If no listed tool fits, return []. "
    "Do not invent tools."
)
# SYSTEM = (
#     "Select the tools needed to fulfill the request. Return only a JSON array of "
#     'objects with keys "name" and "arguments". Use the exact parameter names '
#     "and JSON types. Omit unspecified optional arguments. If no listed tool "
#     "can fulfill the request, return []. Do not invent tools."
# )
MAX_NEW = 320


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def user(row):
    return {"role": "user", "content": "Tools: " + compact(row["tools"]) + "\nRequest: " + row["query"]}


def prompt(tok, row, demos=()):
    messages = [{"role": "system", "content": SYSTEM}]
    for demo in demos:
        messages.extend([user(demo), {"role": "assistant", "content": compact(demo["answers"])}])
    messages.append(user(row))
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def negative(row):
    names = {call["name"] for call in row["answers"]}
    other = [tool for tool in row["tools"] if tool["name"] not in names]
    if not other or not names:
        return None
    return dict(row, id="neg_" + row["id"], tools=other, answers=[])


def examples(train):
    """Median-length single-call, multi-call, and refusal demos."""
    def median(rows):
        rows = sorted(rows, key=lambda r: len(compact(r)))
        return rows[len(rows) // 2]
    single = median([r for r in train if len(r["answers"]) == 1])
    multi = median([r for r in train if len(r["answers"]) >= 2])
    absent = median([n for r in train if (n := negative(r))])
    return [single, multi, absent]


def prediction(uid, text):
    try:
        calls = json.loads(text)
        if normalize_calls(calls) is None:
            calls = None
    except (ValueError, TypeError):
        calls = None
    return {"id": uid, "calls": calls}
