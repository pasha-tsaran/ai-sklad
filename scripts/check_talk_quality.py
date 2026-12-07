"""Exercise real model and approved catalogue, without polling, persistence or delivery to Talk."""
import argparse
import json
import logging
import statistics
import time

from app.core.config import get_settings
from app.db import session_factory
from app.services.chat.talk_dialogue import _text_turn
from app.services.chat.turn_budget import turn_budget
from app.services.llm.openwebui import OpenWebUILLM
from app.services.llm.profile import profile_settings
from app.services.rag.catalog import KnowledgeCatalog
from app.services.rag.talk import TalkKnowledge


# These are inputs and expected outcomes only. No example answer reaches the model.
CASES = {
    "mail": [("Мне нужно настроить почту на компьютере", "clarification"),
             ("Я не разбираюсь в компьютерах", "clarification"),
             ("Хочу выполнить первый вход в Outlook Classic на Windows 11", "instruction")],
    "program": [("Не могу зайти в программу", "clarification")],
    "print": [("У меня не печатает принтер", "clarification")],
    "scanner": [("Не работает сканер", "clarification")],
    "internet": [("У меня пропал интернет", "clarification")],
    "slow": [("Компьютер стал сильно тормозить", "clarification")],
    "connect": [("Мне нужно подключить принтер", "clarification")],
    "terminal": [("Не работает ТСД", "clarification")],
    "account": [("Не могу войти в свою учётную запись", "clarification")],
    "outlook": [("Мне нужно выполнить первый вход в Outlook Classic на Windows 11", "instruction")],
    "switch": [("Не могу открыть программу", "clarification"),
               ("Новая задача. Не работает принтер", "clarification")],
    "handoff": [("Позвать специалиста", "human")],
}


class Trace(logging.Handler):
    """Collect route and reason codes only, never prompts or draft text."""
    def __init__(self):
        super().__init__()
        self.events = []

    def emit(self, record):
        fields = getattr(record, "fields", {})
        if record.msg == "llm.instruction_response":
            self.events.append(fields.get("response_schema"))
        elif record.msg in {"talk.agent_action_rejected", "talk.agent_exhausted", "talk.model_request_failed"}:
            self.events.append(fields.get("error_code"))


def assess(turn, expected, previous, source_hint=""):
    text = " ".join(t for t, _ in turn.blocks if t).strip()
    if expected == "human":
        return turn.action in {"HUMAN", "FORM", "FORM_REQUEST"}
    if turn.action != "AGENT_REPLY" or turn.agent_kind != expected or not text:
        return False
    if expected == "clarification":
        return (not turn.agent_documents and not any(image for _, image in turn.blocks)
                and text.count("?") == 1 and text.casefold() != previous.casefold())
    return bool(turn.agent_documents) and any(
        source_hint.casefold() in doc.document["source"]["filename"].casefold() for doc in turn.agent_documents)


def dialogue(settings, factory, case, trial, trace, show):
    history, flow, previous = [], {}, ""
    for number, (question, expected) in enumerate(CASES[case], 1):
        trace.events.clear()
        started = time.monotonic()
        row = {"mode": "guided" if settings.talk_guided else "local", "case": case, "trial": trial,
               "turn": number, "expected": expected, "passed": False}
        try:
            knowledge = TalkKnowledge(settings, catalog=KnowledgeCatalog(settings, factory))
            with turn_budget(settings.talk_turn_budget_seconds):
                turn = _text_turn(question, flow, {"short_term": {"messages": history}}, None,
                                  OpenWebUILLM(settings), knowledge, settings)
            hint = "outlook" if case in {"mail", "outlook"} else ""
            row.update(actual=turn.agent_kind or turn.action, passed=assess(turn, expected, previous, hint),
                       sources=len(turn.agent_documents), images=sum(img is not None for _, img in turn.blocks))
            flow = turn.flow if turn.flow is not None else flow
            previous = " ".join(t for t, _ in turn.blocks if t).strip()
            history.append({"sequence": len(history)+1, "role": "user", "content": question})
            for text, _ in turn.blocks:
                if text:
                    history.append({"sequence": len(history)+1, "role": "assistant", "content": text})
            if show:
                row.update(question=question, answer=previous)
        except Exception as error:
            row["error"] = type(error).__name__
        row.update(seconds=round(time.monotonic()-started, 2), trace=list(trace.events))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Run current local and guided workflows")
    parser.add_argument("--show", action="store_true", help="Print answers locally, may contain internal details")
    parser.add_argument("--runs", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args(argv)
    base = get_settings()
    if (base.llm_backend != "openwebui" or base.talk_prompt_mode != "local"
            or base.talk_dialogue_mode != "agent" or base.knowledge_backend != "openwebui"):
        parser.error("Requires Open WebUI, agent mode and TALK_PROMPT_MODE=local")
    try:
        snapshot = profile_settings(base)
        factory = session_factory()
    except Exception as error:
        parser.error(type(error).__name__)
    if not snapshot.openwebui_knowledge_ids:
        parser.error("No approved knowledge collection")
    logger = logging.getLogger("ai-support")
    level = logger.level
    trace = Trace()
    logger.setLevel(logging.INFO)
    logger.addHandler(trace)
    try:
        results = {False: [], True: []} if args.compare else {True: []}
        for trial in range(1, args.runs+1):
            for case in args.case or CASES:
                for guided in (list(results) if trial % 2 else reversed(results)):
                    settings = snapshot.model_copy(update={"talk_guided": guided})
                    results[guided].extend(dialogue(settings, factory, case, trial, trace, args.show))
        for guided, rows in results.items():
            print(json.dumps({"mode": "guided" if guided else "local", "passed": sum(r["passed"] for r in rows),
                              "total": len(rows), "median_seconds": round(statistics.median(r["seconds"] for r in rows), 2),
                              "messages_sent": 0, "failed": [f"{r['case']}/{r['turn']}" for r in rows if not r["passed"]]}))
        return 0 if all(row["passed"] for row in results[True]) else 1
    finally:
        logger.removeHandler(trace)
        logger.setLevel(level)


if __name__ == "__main__":
    raise SystemExit(main())
