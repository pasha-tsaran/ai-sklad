"""V2 runs through the real Talk loop, including the review and outbox boundaries."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.core.config import Settings
from app.services.chat.agent_dialogue import run_agent
from app.services.chat.local_v2 import (
    Plan, competing_options, numbered_action, refine, selection,
)
from app.services.llm.openwebui import OpenWebUILLM
from app.services.llm.reply_review import review_selection, validate_review, ReplyReviewRejected
from app.services.llm.support_agent import AgentAction, ReplyBlock
from scripts.talk_scenarios import scenarios
from tests.test_talk_dialogue import talk as talk, assistants
from tests.test_agent_dialogue import Sources


def model(*responses):
    cfg = Settings(_env_file=None, talk_prompt_mode="local", talk_dialogue_engine="local_v2",
                   openwebui_api_key="test", openwebui_num_ctx=16384)
    calls = []

    def reply(request):
        body = json.loads(request.content)
        calls.append(json.loads(body["messages"][-1]["content"]))
        response = responses[len(calls)-1]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(response)}}]})

    return OpenWebUILLM(cfg, httpx.MockTransport(reply)), calls


def plan(intent="request", link="related", query=""):
    return dict(link=link, intent=intent, stage="diagnose", query=query)


def ask(text, field="symptom"):
    return dict(action="ask", field=field, text=text, document=0)


OK = {"verdict": "neutral_question"}


def test_unrelated_docs_cannot_bias_early_diagnosis():
    llm, calls = model(plan(), ask("Что видно на экране?"), OK)
    turn = run_agent("нет картинки", {}, {}, llm, Sources(), llm.settings)
    assert turn.agent_kind == "clarification"
    assert calls[1]["options"] == []
    assert turn.flow["agent"]["case"]["questions"] == ["Что видно на экране?"]
    assert "нет картинки" in turn.flow["agent"]["case"]["reports"]


def test_long_symptom_without_a_title_match_does_not_expose_random_options():
    llm, calls = model(plan(), ask("Куда вы пытаетесь войти?", "goal"), OK)
    k = SimpleNamespace(quick_candidates=lambda query: {"candidates": [
        {"file_id": str(i), "title": f"0{i}_Вход в {name}.docx"}
        for i, name in enumerate(["Alpha", "Beta"], 1)]})
    turn = run_agent("У меня проблема со входом", {}, {}, llm, k, llm.settings)
    assert turn.agent_kind == "clarification"
    assert calls[1]["options"] == []


def test_progress_after_unknown_and_same_axis_repair():
    llm, calls = model(plan(), ask("Какая модель?", "device"), OK,
                       plan("detail", "independent"), ask("Какая модель?", "device"),
                       ask("Что видно на экране?", "appearance"), OK)
    turn = run_agent("нет картинки", {}, {}, llm, Sources(), llm.settings)
    next_turn = run_agent("я не знаю", turn.flow, {}, llm, Sources(), llm.settings)
    assert next_turn.blocks[0][0] == "Что видно на экране?"
    assert calls[5]["avoid"] == "Какая модель?"
    assert next_turn.flow["agent"]["memory"]["goal"] == "нет картинки"
    assert next_turn.flow["agent"]["case"]["simple"]


def test_user_menu_selection_requires_fresh_membership():
    llm, calls = model(plan("catalogue"))
    k = SimpleNamespace(catalogue_titles=lambda: ["01_Настройка связи.docx", "ИТ_02_Внутренняя.docx"])
    turn = run_agent("Какие есть инструкции?", {}, {}, llm, k, llm.settings)
    assert len(calls) == 1 and turn.blocks == [("1. Настройка связи", None)]
    saved = turn.flow["agent"]
    assert selection("1", saved, k) == "Настройка связи"
    k.catalogue_titles = lambda: ["02_Подключение.docx"]
    assert not selection("1", saved, k)
    for choice in ("1", "99"):
        refreshed = run_agent(choice, turn.flow, {}, llm, k, llm.settings)
        assert refreshed.blocks == [("1. Подключение", None)]
        assert not refreshed.agent_documents and len(calls) == 1
    assert not turn.agent_documents


def test_known_device_survives_difficulty_and_rejects_generic_repeat():
    llm, calls = model(plan("difficulty"), ask("На каком устройстве это происходит?", "location"),
                       ask("Что написано в окне?", "appearance"), OK)
    turn = run_agent("На ПК, я не знаю как называется программа", {}, {}, llm, Sources(), llm.settings)
    assert turn.agent_kind == "clarification"
    assert turn.blocks[0][0] == "Что написано в окне?"
    assert "На ПК" in calls[2]["reports"][0]


def test_question_does_not_hide_missing_search():
    from app.services.chat.local_v2 import advance, decide

    llm, _ = model(dict(action="search", field="none", text="отчёт", document=0))
    case = advance({}, "отчёт", Plan(link="related", intent="request", stage="specific", query="отчёт"),
                   reset=True)
    action = decide(llm, {"context": {"case": case, "plain_language": False, "pause_questions": False},
                          "message": "отчёт", "memory": {"goal": "отчёт"}})
    assert action.action == "search_knowledge"


def test_two_rejected_questions_never_return_the_draft_or_loop():
    rejected = {"verdict": "technical_advice"}
    llm, calls = model(plan(), ask("Откройте папку?"), rejected,
                       ask("Перезапустите приложение?", "previous_action"), rejected)
    k = SimpleNamespace(catalogue_titles=lambda: ["01_Связь с отделом.docx"])
    turn = run_agent("Пропала связь", {}, {}, llm, k, llm.settings)
    assert turn.blocks == [("1. Связь с отделом", None)]
    assert len(calls) == 5 and not turn.agent_documents


def test_competing_products_are_not_inferred_from_retrieval():
    options = [{"title": f"0{i}_Вход в {name}.docx", "purpose": "Рабочая программа для отчётов"}
               for i, name in enumerate(["Alpha", "Beta"], 1)]
    assert competing_options(options, ["Нужен вход для отчётов"]) == options
    assert not competing_options(options, ["Открыть Alpha для отчётов"])


def test_original_sequence_warning_and_invalid_numbers():
    record = {"source": {"file_id": "f"}, "offset": 0, "complete": True, "images": [],
              "content": "Заголовок\nНазначение\nОписание\nПорядок\n1. Откройте окно.\n2. Найдите меню.\nНе закрывайте окно."}
    payload = {"context": {"case": {"intent": "request"}}}
    action = numbered_action(None, payload, record)
    assert [ref.quote for block in action.blocks for ref in block.references] == record["content"].splitlines()[4:]
    unsafe = dict(record, content=record["content"].replace("Порядок", "Только после согласования"))
    assert numbered_action(None, payload, unsafe) is None
    record["content"] = record["content"].replace("2.", "3.")
    assert numbered_action(None, payload, record) is None


@pytest.mark.parametrize("evidence,checks,exc", [
    ([0], ["grounded"], ValueError), ([2], ["grounded"], ValueError),
    ([1], ["unsafe_request"], ReplyReviewRejected), ([1], ["grounded", "grounded"], ValueError),
])
def test_review_cannot_fabricate_user_evidence_or_omit_a_check(evidence, checks, exc):
    result = dict(basis=f"user_{evidence[0]}", checks=checks)
    llm = SimpleNamespace(_request=lambda *args, **kwargs: json.dumps(result))
    action = AgentAction(action="reply", kind="instruction", blocks=[ReplyBlock(text="Описание")])
    with pytest.raises(exc):
        raw = review_selection(llm, {"proposed": action.model_dump(), "documents": [],
                                     "context": {"message": "помогите", "context": {}}})
        validate_review(action, raw)


@pytest.mark.parametrize("basis", ["common", "unclear", "user_1"])
def test_review_basis_is_atomic_and_scoped(basis):
    def reply(messages, selection_schema, **kwargs):
        assert selection_schema["properties"]["basis"]["enum"] == ["unclear", "common", "user_1"]
        return json.dumps({"basis": basis, "checks": ["grounded"]})

    action = AgentAction(action="reply", kind="instruction", blocks=[ReplyBlock(text="Описание")])
    context = {"short_term": {"messages": [{"role": "assistant", "content": "догадка"},
                                           {"role": "user", "content": "прежняя тема", "stale": True}]}}
    result = review_selection(SimpleNamespace(_request=reply), {
        "proposed": action.model_dump(), "documents": [],
        "context": {"message": "моя цель", "context": context}})
    assert result.applicability == ("confirmed" if basis == "user_1" else basis)
    assert result.user_quotes == (["моя цель"] if basis == "user_1" else [])


def test_obsolete_question_is_not_delivered_or_stored(talk):
    cfg = talk.settings
    cfg.talk_dialogue_mode = "agent"
    cfg.talk_prompt_mode = "local"
    cfg.talk_dialogue_engine = "local_v2"
    llm, calls = model(plan(), ask("Где возникает ошибка?"), OK,
                       plan("difficulty"), ask("Что видите на экране?", "appearance"), OK,
                       plan("detail"), ask("Когда появляется сообщение?", "timing"), OK)
    talk.incoming("Не получается войти")
    assert talk.process(Sources(), llm)
    talk.incoming("не знаю", 2)
    talk.incoming("В окне программы", 3)
    assert talk.process(Sources(), llm)
    assert talk.process(Sources(), llm)
    answers = assistants(talk.snapshot())
    assert [t for t, _ in answers] == ["Где возникает ошибка?", "Когда появляется сообщение?"]
    assert "не знаю" in calls[7]["recent"]


def test_matrix_has_unique_dialogues_and_controls():
    all_cases = dict(scenarios())
    assert len(all_cases) == len({tuple(rows) for rows in all_cases.values()}) == 150
    for name, rows in all_cases.items():
        if name.endswith("novice"):
            assert refine(Plan(**plan()), rows[1][0]) == "difficulty"
