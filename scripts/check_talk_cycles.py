"""Run private, revision-anchored employee scenarios in SQLite with recorded Talk delivery."""
import argparse
import json
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.models import Escalation, Incident, SolutionAttempt, TalkRoom
from app.services.chat.talk_dialogue import FORM_ACTION
from app.services.llm.profile import profile_settings
from app.services.llm.support_agent import Contract
from scripts.check_support_dialogues import check
from scripts.evaluate_instruction_dialogues import EvaluationSession


class Case(Contract):
    source_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    question: str = Field(min_length=1, max_length=1000)
    details: list[str] = Field(default_factory=list, max_length=4)
    expected: Literal["instruction", "specialist"]
    failure: str = Field(default="Не помогло", min_length=1, max_length=500)
    require_picture: bool = False
    anchors: list[str] = Field(default_factory=list, max_length=16)


def coverage(cases, inventory):
    keys = {case.source_sha256 for case in cases}
    check(bool(cases) and keys == set(inventory), "IncompleteOrStaleCases")
    check(len({(case.source_sha256, case.question, tuple(case.details)) for case in cases}) == len(cases),
          "DuplicateScenario")


@contextmanager
def alternative(session):
    """Exercise another outcome from the same delivered response, then undo test-only writes."""
    previous = session.factory
    sequence = session.sequence
    writes = len(session.sender.writes)
    with session.engine.connect() as connection:
        connection.exec_driver_sql("BEGIN")
        factory = sessionmaker(connection, expire_on_commit=False, join_transaction_mode="create_savepoint")
        session.factory = session.catalog.factory = factory
        try:
            yield
        finally:
            connection.rollback()
            session.factory = session.catalog.factory = previous
            session.sequence = sequence
            del session.sender.writes[writes:]


def run_case(session, case, metrics):
    session.start_case(account_id=getattr(session, "cycle_account_id", None), employee_id="employee-" + uuid4().hex)
    session.cycle_account_id = session.account_id

    def send(text):
        start = len(session.sender.writes)
        result = session.turn(text)
        sent = session.sender.writes[start:]
        check(sent and len(sent) == len(result["blocks"]), "MissingDelivery")
        with session.factory() as db:
            room = db.get(TalkRoom, session.room_id)
            incident = db.get(Incident, room.incident_id)
            attempts = db.scalars(select(SolutionAttempt).where(SolutionAttempt.incident_id == incident.id)
                                  .order_by(SolutionAttempt.ordinal)).all()
            check(all(w["room"] == room.room_token and w["employee"] == room.employee_id
                      for w in sent), "WrongRecipient")
            check(not db.scalar(select(Escalation.id).where(Escalation.incident_id == incident.id)),
                  "EscalationWithoutConsent")
            result["attempts"] = [a.status for a in attempts]
            result["pending"] = incident.pending_action
        for block in result["blocks"]:
            source = block["source"]
            if source:
                check(case.expected == "instruction", "UnexpectedEmployeeProcedure")
                check(source == session.inventory[case.source_sha256]["source"], "WrongRevision")
            if block["image_sha256"]:
                check(source and block.get("image_numbers"), "UnverifiedImage")
        metrics["turns"] += 1
        return result

    def handoff():
        choice = send("Позвать специалиста")
        check(choice["pending"] == FORM_ACTION and choice["flow"].get("escalation", {}).get("stage") == "CHOICE",
              "MissingConsentMenu")
        check(choice["state"] != "RESOLVED", "FalseResolution")
        metrics["handoff"] = True

    first = send(case.question)
    for detail in case.details:
        check(first["state"] == "DIAGNOSING" and not first["attempts"] and first["pending"] != FORM_ACTION,
              "PrematureAnswer")
        check(any("?" in text for text in first["texts"]), "NoClarification")
        first = send(detail)
    if case.expected == "specialist":
        check(not first["attempts"] and first["state"] == "DIAGNOSING", "UnexpectedAttempt")
        check(first["pending"] == FORM_ACTION and first["flow"].get("escalation", {}).get("stage") == "CHOICE",
              "MissingSpecialistOffer")
        cancelled = send("Без заявки")
        check(cancelled["pending"] != FORM_ACTION and cancelled["state"] != "RESOLVED"
              and not cancelled["attempts"], "DeclineIgnored")
        metrics["handoff"] = True
        return
    check(first["state"] == "WAITING_FEEDBACK" and first["attempts"] == ["WAITING_FEEDBACK"],
          "MissingInstruction")
    content = "\n".join(b["text"] for b in first["blocks"] if b["source"] and b["text"]).casefold()
    check(content and all((word.casefold() in content if len(word) > 2
                           else re.search(r"(?<!\w)" + re.escape(word.casefold()) + r"(?!\w)", content))
                          for word in case.anchors), "MissingEvidence")
    metrics["pictures"] = len(first["photos"])
    check(not case.require_picture or metrics["pictures"], "MissingPicture")
    with alternative(session):
        failed = send(case.failure)
        check(failed["state"] == "DIAGNOSING" and failed["attempts"] == ["FAILED"], "LostNegative")
        check(not any(b["source"] for b in failed["blocks"]), "RepeatedFailedProcedure")
        check(any("?" in t for t in failed["texts"]), "MissingFailureDiagnosis")
        metrics["negative"] = True
        handoff()
    success = send("Да, всё получилось")
    check(success["state"] == "RESOLVED" and success["attempts"] == ["SUCCEEDED"] and not success["flow"],
          "ResolutionMissing")
    metrics["resolved"] = True


def evaluate(settings, cases):
    from scripts.check_support_dialogues import EvaluationFailure

    check(settings.talk_prompt_mode == "local" and settings.talk_dialogue_mode == "agent" and
          settings.knowledge_backend == settings.llm_backend == "openwebui", "LocalAgentRequired")
    engine = "local_v3" if settings.talk_dialogue_engine == "local_v3" else "local_v2"
    settings = settings.model_copy(update={"talk_dialogue_engine": engine, "talk_guided": False,
                                           "nextcloud_base_url": "https://evaluation.invalid"})
    session = EvaluationSession(settings, in_memory=True)
    session.settings.talk_confirm_understanding = False
    try:
        report = session.prepare()
        check(report["source_count"] == len(session.inventory), "DuplicateOriginal")
        coverage(cases, session.inventory)
        for index, case in enumerate(cases, 1):
            row = {"case": index, "expected": case.expected, "turns": 0, "passed": False}
            started = time.monotonic()
            try:
                run_case(session, case, row)
                row["passed"] = True
            except EvaluationFailure as exc:
                row["error"] = str(exc) if re.fullmatch("[A-Za-z]{1,64}", str(exc)) else "EvaluationFailure"
            except Exception as exc:
                row["error"] = type(exc).__name__
            row["seconds"] = round(time.monotonic() - started, 2)
            yield row
    finally:
        session.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="Private JSON array, keep outside Git")
    args = parser.parse_args()
    try:
        cases = TypeAdapter(list[Case]).validate_json(args.cases.read_bytes())
    except (OSError, ValueError):
        parser.error("Invalid private scenario file")
    passed = 0
    for row in evaluate(profile_settings(get_settings()), cases):
        print(json.dumps(row), flush=True)
        passed += row["passed"]
    print(json.dumps({"passed": passed, "total": len(cases), "external_messages": 0}))
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
