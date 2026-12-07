"""Keep user statements as evidence; model summaries cannot establish user facts."""

import copy
import re

from app.services.chat.memory import _redact


def grounded_memory(memory, message, context, evidence=()):
    result = copy.deepcopy(memory)
    candidates = []
    for row in evidence:
        if isinstance(row, dict) and row.get("source") == "user" and isinstance(row.get("quote"), str):
            candidates.append(row["quote"])
    candidates.extend(row["content"] for row in context.get("short_term", {}).get("messages", [])
                      if row.get("role") == "user" and isinstance(row.get("content"), str))
    candidates.append(message)
    # Keep whole statements, including negation and conditions. Never clip a long statement
    # into apparent evidence; it remains available in the bounded conversation history.
    candidates = list(dict.fromkeys(_redact(text).strip() for text in candidates
                                   if isinstance(text, str) and 0 < len(text) <= 1000))
    facts = []
    for fact in result.get("facts", []):
        needle = " ".join(_redact(fact).casefold().split())
        if not needle or "[redacted]" in needle:
            continue
        for quote in reversed(candidates):
            normalized = " ".join(quote.casefold().split())
            if re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", normalized):
                if quote not in facts and sum(map(len, facts)) + len(quote) <= 4000:
                    facts.append(quote)
                break
    result["facts"] = facts[:12]
    return result, [{"source": "user", "quote": fact} for fact in result["facts"]]
