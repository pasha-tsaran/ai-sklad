import json

import httpx
import pytest

from app.services.chat.agent_dialogue import run_agent
from app.services.llm.openwebui import OpenWebUILLM
from tests.test_agent_dialogue import Sources, approved, settings

QUESTION = {"decision": "clarification", "text": "Что написано в окне?"}
SEARCH = {"decision": "search", "text": "подключение"}
PICK = {"decision": "read", "number": 1, "text": ""}
PLAN = {"decision": "answer", "steps": [{"text": "Выберите панель Альфа.", "lines": [2], "images": [1]}],
        "text": "", "next_step": "Бета"}
OK = {"applicability": "common", "user_quotes": [], "blocks": [{"index": 0, "verdict": "grounded"}]}
NEUTRAL = {"verdict": "neutral_question"}


def exercise(question, replies, knowledge=None, flow=None, history=None):
    config = settings(talk_prompt_mode="local", talk_guided=True, openwebui_api_key="test", openwebui_num_ctx=16384)
    calls = []
    knowledge = knowledge or Sources()

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        wire = json.loads(body["messages"][-1]["content"])
        calls.append((schema["title"], wire))
        assert not body["tools"]
        result = replies[len(calls) - 1]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    turn = run_agent(question, flow or {}, {"short_term": {"messages": history or []}},
                     OpenWebUILLM(config, httpx.MockTransport(handle)), knowledge, config)
    return turn, calls


@pytest.mark.parametrize("question", ["Не могу зайти", "Почта на компьютере", "Пропала печать", "Не подключается касса"])
def test_direct_clarification_never_opens_documents(question):
    knowledge = Sources()
    turn, calls = exercise(question, [QUESTION, NEUTRAL], knowledge)
    assert [name for name, _ in calls] == ["GuidedRoute", "DialogueReview"]
    assert not knowledge.searches and not knowledge.reads and turn.blocks == [(QUESTION["text"], None)]


def test_source_handles_resolve_to_exact_quotes_and_original_media():
    doc = approved()
    turn, calls = exercise("Выбрать панель Альфа", [SEARCH, PICK, PLAN, OK], Sources([doc]))
    assert [name for name, _ in calls] == ["GuidedRoute", "GuidedChoice", "GuidedAnswer", "InstructionReview"]
    assert "candidates" not in calls[2][1] and "tool_results" not in calls[2][1]
    assert calls[-1][1]["proposed"]["blocks"][0]["references"][0]["quote"] == "1. Выберите панель Альфа."
    assert turn.blocks[1][1].data == doc.illustrations[1].data
    assert turn.flow["agent"]["memory"]["next_step"] == "Бета"


def test_bad_document_number_never_reaches_reader():
    knowledge = Sources()
    turn, calls = exercise("Помогите", [SEARCH, dict(PICK, number=99), QUESTION, NEUTRAL], knowledge)
    assert not knowledge.reads and not turn.agent_documents
    assert calls[-1][0] == "DialogueReview"


def test_missing_conditions_close_search_and_force_a_reviewed_question():
    knowledge = Sources()
    turn, calls = exercise("Выбрать панель", [SEARCH, PICK, PLAN, dict(OK, applicability="unclear"),
                                              QUESTION, NEUTRAL], knowledge)
    assert len(knowledge.searches) == len(knowledge.reads) == 1
    assert not turn.agent_documents and turn.blocks == [(QUESTION["text"], None)]
    assert "lines" not in calls[-2][1]


def test_alternative_search_happens_only_once():
    class Empty(Sources):
        def search_candidates(self, query):
            self.searches.append(query)
            return {"candidates": [], "search_degraded": False}

    knowledge = Empty()
    retry = {"decision": "refine", "number": 0, "text": "другое название"}
    turn, calls = exercise("Не открывается клиент", [SEARCH, retry, QUESTION, NEUTRAL], knowledge)
    assert len(knowledge.searches) == 2 and not knowledge.reads
    assert calls[-1][0] == "DialogueReview" and not turn.agent_documents


def test_continuation_reopens_same_version_without_search():
    first, _ = exercise("Покажите панели", [SEARCH, PICK, PLAN, OK])
    knowledge = Sources()
    second, calls = exercise("Дальше", [{"relation": "current"}, {"decision": "resume", "text": "далее"}, PLAN, OK],
                             knowledge, first.flow)
    assert not knowledge.searches and len(knowledge.reads) == 1
    assert second.agent_documents and calls[2][1]["memory"]["next_step"] == "Бета"


def test_changed_original_is_not_resumed():
    first, _ = exercise("Покажите панели", [SEARCH, PICK, PLAN, OK])
    doc = approved()
    doc.document["source"]["sha256"] = "changed"
    turn, calls = exercise("Продолжить", [{"decision": "resume", "text": "далее"}, QUESTION, NEUTRAL],
                            Sources([doc]), first.flow)
    assert turn.agent_kind == "clarification" and not turn.agent_documents
    assert all(name != "GuidedAnswer" for name, _ in calls)


def test_invalid_evidence_cannot_be_delivered_or_loop_forever():
    bad = dict(PLAN, steps=[dict(PLAN["steps"][0], lines=[987])])
    turn, calls = exercise("Выбрать панель", [SEARCH, PICK, bad, bad])
    assert turn.action == "REPLY" and not turn.agent_documents and len(calls) == 4


def test_oversized_document_never_reaches_the_answer_model():
    doc = approved()
    doc.document["content"] = "Слишком большой документ.\n" * 1300
    turn, calls = exercise("Настроить устройство", [SEARCH, PICK, QUESTION, NEUTRAL], Sources([doc]))
    assert not turn.agent_documents and turn.agent_kind == "clarification"
    assert all("Слишком большой" not in str(wire) for _, wire in calls)


def test_real_quality_runner_compares_modes_in_isolation(monkeypatch, capsys):
    from scripts import check_talk_quality as runner

    cfg = settings(talk_prompt_mode="local", llm_backend="openwebui", openwebui_api_key="test")
    cfg.openwebui_knowledge_ids = ["test"]
    monkeypatch.setattr(runner, "get_settings", lambda: cfg)
    monkeypatch.setattr(runner, "session_factory", lambda: None)
    monkeypatch.setattr(runner, "KnowledgeCatalog", lambda *_: None)
    monkeypatch.setattr(runner, "TalkKnowledge", lambda *a, **kw: Sources())

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]["title"]
        assert schema in {"GuidedRoute", "Intake", "DialogueReview"}
        return httpx.Response(200, json={"choices": [{"message": {
            "content": json.dumps(NEUTRAL if schema == "DialogueReview" else QUESTION)}}]})

    monkeypatch.setattr(runner, "OpenWebUILLM", lambda s: OpenWebUILLM(s, httpx.MockTransport(handle)))
    assert runner.main(["--compare", "--runs", "2", "--case", "program", "--case", "handoff"]) == 0
    output = capsys.readouterr().out
    assert QUESTION["text"] not in output
    summaries = [json.loads(row) for row in output.splitlines()[-2:]]
    assert [row["mode"] for row in summaries] == ["local", "guided"]
    assert all(row["passed"] == row["total"] == 4 and not row["messages_sent"] for row in summaries)
