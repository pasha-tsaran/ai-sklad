"""Small, room-local task snapshots. Never restore permissions, sources or pending actions."""
import copy
import re
from datetime import datetime, timezone

from app.services.chat.memory import _redact
from app.services.chat.task_state import is_unknown_answer

_TOPICS = {"mail": r"\b(?:почт\w*|outlook|thunderbird)\b", "print": r"\b(?:принтер\w*|печат\w*)\b",
           "scan": r"\bсканер\w*\b"}
_FIELDS = {"os": r"\b(?:windows|виндовс|виндоус|win)\s*(?:10|11)\b",
           "mail_client": r"\b(?:outlook|thunderbird)\b"}
_RETURN = re.compile(r"^(?:давайте\s+)?(?:верн[её]мся|вернись|возвращаемся|продолжим)\s+(?:к\s+)?", re.I)


def topic(text):
    matches = [key for key, pattern in _TOPICS.items() if re.search(pattern, text, re.I)]
    return matches[0] if len(matches) == 1 else None


def returning(text):
    return topic(text) if _RETURN.match(text.strip()) else None


def update_card(previous, message, sequence):
    card = copy.deepcopy(previous)
    text = _redact(message).strip()
    if len(text) > 500 or "[REDACTED]" in text or "?" in text:
        return card
    # A correction can mention both versions. Only the explicit replacement is current.
    replacement = re.fullmatch(r"(?:у меня )?не (?:windows|win)\s*(?:10|11),? а ((?:(?:windows|win)\s*)?(?:10|11))[.!]?", text, re.I)
    if replacement:
        card["os"] = {"value": "Windows " + replacement[1][-2:], "status": "confirmed",
                      "sequence": sequence, "quote": text, "at": datetime.now(timezone.utc).isoformat()}
        card.pop("unknown", None)
        return card
    for key, pattern in _FIELDS.items():
        matches = list(re.finditer(pattern, text, re.I))
        if len(matches) != 1:
            continue
        match = matches[0]
        prefix = text[:match.start()].strip().casefold()
        # Only an explicit self-report or a short standalone answer is evidence.
        if not re.fullmatch(r"(?:(?:ошибся|ошиблась|поправка|на самом деле)[,:]?\s*)?"
                            r"(?:настроить почту на\s*)?"
                            r"(?:(?:у меня|на мо[её]м пк|я использую|стоит|установлена)\s*)?(?:не)?", prefix):
            continue
        suffix = text[match.end():].strip(" .!")
        if suffix and not (prefix.endswith("не") and suffix.startswith((",", "."))):
            continue
        value = match.group()
        if key == "os":
            value = "Windows " + value[-2:]
        status = "excluded" if prefix.endswith("не") else "confirmed"
        card[key] = {"value": value, "status": status, "sequence": sequence, "quote": text,
                     "at": datetime.now(timezone.utc).isoformat()}
    if is_unknown_answer(text):
        card["unknown"] = {"quote": text, "sequence": sequence}
    elif any(row["sequence"] == sequence for row in card.values()):
        card.pop("unknown", None)
    return card


def obsolete(text, card):
    for key, pattern in _FIELDS.items():
        if key not in card:
            continue
        row = card[key]
        for match in re.finditer(pattern, text, re.I):
            value = "Windows " + match.group()[-2:] if key == "os" else match.group()
            if value.casefold() != row["value"].casefold() or (
                    row["status"] == "excluded" and text.strip() != row["quote"]):
                return True
    return False


def filter_memory(memory, card):
    result = copy.deepcopy(memory)
    result["facts"] = [item for item in memory.get("facts", []) if not obsolete(item, card)]
    for key in ("goal", "current_step", "next_step", "expected_reply"):
        if obsolete(result.get(key, ""), card):
            result[key] = ""
    return result


def snapshot(agent):
    memory = agent.get("memory", {})
    key = agent.get("topic") or topic(memory.get("goal", ""))
    if not key:
        return None
    # A pointer to a past task must never replay its technical advice or authorize a write.
    evidence = agent.get("fact_evidence", [])[:4]
    return {"topic": key, "card": copy.deepcopy(agent.get("card", {})),
            "memory": {"goal": _redact(memory.get("goal", ""))[:500],
                       "facts": [item["quote"] for item in evidence]}, "fact_evidence": evidence}
