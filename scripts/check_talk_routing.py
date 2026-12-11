"""Exercise only Local V2 turn classification, without loading documents or sending messages."""
import json
from collections import Counter

from app.core.config import get_settings
from app.services.chat.local_v2 import classify, refine
from app.services.chat.policies import direct_intent
from app.services.chat.task_state import starts_new_task
from app.services.llm.openwebui import OpenWebUILLM
from app.services.llm.profile import profile_settings
from scripts.talk_scenarios import scenarios


def route(model, goal, message):
    if direct_intent(message) == "HUMAN":
        return "human"
    if starts_new_task(message):
        return "switch"
    plan = model.plan_turn(dict(goal=goal, reports=[goal], last_question="Что именно происходит?",
                                message=message))
    plan.intent = refine(plan, message)
    if classify(plan):
        return "switch"
    return "novice" if plan.intent == "difficulty" else "current"


def main():
    settings = get_settings()
    if settings.llm_backend != "openwebui" or settings.talk_prompt_mode != "local":
        raise SystemExit("Requires Open WebUI and TALK_PROMPT_MODE=local")
    model = OpenWebUILLM(profile_settings(settings))
    totals = Counter()
    failed = []
    for name, ((goal, _), (message, _)) in scenarios():
        expected = name.rsplit("_", 1)[-1]
        if expected in {"detail", "correction"}:
            expected = "current"
        totals[expected] += 1
        try:
            actual = route(model, goal, message)
        except Exception as error:
            actual = type(error).__name__
        if actual != expected:
            failed.append(dict(case=name, expected=expected, actual=actual))
    print(json.dumps(dict(routing_only=True, total=sum(totals.values()), expected=totals,
                          failed=failed, messages_sent=0)))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
