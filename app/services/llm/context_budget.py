"""Bound the final Talk wire request. Estimates are not provider tokenizer counts."""
import json

from app.core.logging import event


class ContextBudgetExceeded(ValueError):
    pass


def _estimate(value):
    # Approximation for mixed Russian, Latin and JSON, plus chat template overhead.
    return (len(value.encode("utf-8")) + 2) // 3


def fit_request(body):
    window = body.get("params", {}).get("num_ctx")
    messages = body["messages"]
    schema = body["response_format"]
    fixed = 128 + _estimate(json.dumps(schema, ensure_ascii=False))
    reserve = body["max_tokens"]
    size = fixed + sum(_estimate(row["content"]) + 8 for row in messages)
    removed = 0
    if window and size + reserve > window and messages:
        try:
            payload = json.loads(messages[-1]["content"])
        except ValueError:
            payload = {}
        if isinstance(payload, dict):
            # Reviewer wraps the same context one level deeper. Keep all source evidence,
            # corrections, the latest exchange, the current request and the output schema.
            context = payload.get("context", {})
            if isinstance(context, dict) and "proposed" in payload:
                context = context.get("context", {})
            short = context.get("short_term", {})
            for rows, keep in ((context.get("long_term"), 0), (short.get("summary"), 0),
                               (short.get("messages"), 1), (payload.get("recent"), 1)):
                while isinstance(rows, list) and len(rows) > keep and size + reserve > window:
                    rows.pop(0)
                    removed += 1
                    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    size = size - _estimate(messages[-1]["content"]) + _estimate(encoded)
                    messages = [*messages[:-1], {**messages[-1], "content": encoded}]
            body["messages"] = messages
    event("talk.context_budget", estimated_input_tokens=size, output_reserve=reserve,
          window=window, dropped_history_items=removed)
    if window and size + reserve > window and window - size >= 512:
        # Small configured windows can still fit a shorter structured response.
        body["max_tokens"] = body["params"]["max_tokens"] = window - size
    elif window and size + reserve > window:
        raise ContextBudgetExceeded("ContextBudget")
