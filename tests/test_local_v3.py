import pytest

from app.core.config import Settings
from app.services.chat.agent_dialogue import run_agent
from tests.test_agent_dialogue import Sources
from tests.test_local_v2_flow import OK, ask, model, plan
from tests.test_talk_dialogue import talk as talk


def test_engine_requires_local_unguided_agent():
    with pytest.raises(ValueError):
        Settings(_env_file=None, talk_dialogue_engine="local_v3")
    assert Settings(_env_file=None, talk_dialogue_engine="local_v3", talk_prompt_mode="local")


def test_comparison_runs_both_engines_and_counts_v3_failures(monkeypatch, capsys):
    import json

    from scripts import check_talk_quality as runner

    cfg = Settings(_env_file=None, talk_prompt_mode="local", llm_backend="openwebui",
                   knowledge_backend="openwebui", openwebui_api_key="test", openwebui_knowledge_ids=["test"])
    monkeypatch.setattr(runner, "get_settings", lambda: cfg)
    monkeypatch.setattr(runner, "session_factory", lambda: None)
    seen = []

    def dialogue(settings, factory, case, trial, *args):
        name = settings.talk_dialogue_engine
        seen.append(name)
        return [dict(case=case, trial=trial, turn=1, seconds=1, passed=name == "local_v2", trace=[])]

    monkeypatch.setattr(runner, "dialogue", dialogue)
    assert runner.main(["--compare-v3", "--case", "mail", "--runs", "2"]) == 1
    assert seen == ["local_v2", "local_v3", "local_v3", "local_v2"]
    totals = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(r["mode"], r["passed"], r["messages_sent"]) for r in totals] == [
        ("local_v2", 2, 0), ("local_v3", 0, 0)]
    assert cfg.talk_dialogue_engine == "local_v1"


@pytest.mark.parametrize(("spoken", "written"), [
    ("в аутлуке", "Outlook"), ("у виндовса", "Windows"), ("на ноуте", "ноутбук"),
    ("поддержка", "техподдержка"), ("Урово", "Urovo"),
])
def test_spoken_names_share_discovery_terms(spoken, written):
    from app.services.rag.local_vectors import features

    assert features(spoken) & features(written)


def test_service_boundary_does_not_block_safe_reference():
    from types import SimpleNamespace

    from app.services.rag.local_vectors import service_request

    assert service_request("Как откалибровать оборудование?")
    assert service_request("Нужно откалиборвать устройство")
    assert service_request("Как запустить батник для очистки?")
    assert not service_request("Что обозначает индикатор во время калибровки?")
    assert not service_request("Не могу открыть документы")
    entries = {"a": SimpleNamespace(source={"filename": "ИТ_VPN.docx"},
                                    card={"subject_terms": ["служб", "шлюз", "vpn", "зада", "толь"]}),
               "b": SimpleNamespace(source={"filename": "Офис.docx"}, card={"subject_terms": ["служб"]})}
    assert service_request("Шлюз VPN", entries, {"b": {}})
    assert not service_request("Службы VPN", entries, {"b": {}})
    assert not service_request("Задание пропадает только по утрам", entries, {"b": {}})


def test_correction_preserves_unrelated_facts_and_removes_obsolete_evidence():
    llm, calls = model(
        dict(plan("correction"), replaces=["Windows 11"]), ask("Что написано на экране?", "appearance"), OK,
    )
    llm.settings.talk_dialogue_engine = "local_v3"
    reports = ["Открыть почту", "Рабочий ящик", "Windows 11", "Outlook"]
    flow = {"agent": {"start_sequence": 1, "memory": {"goal": reports[0]},
                      "case": {"reports": reports}}}
    history = [{"sequence": i, "role": "user", "content": text} for i, text in enumerate(reports, 1)]
    turn = run_agent("Поправка, Windows 10", flow, {"short_term": {"messages": history}},
                     llm, Sources(), llm.settings)
    saved = turn.flow["agent"]
    assert saved["case"]["reports"] == [reports[0], reports[1], reports[3], "Поправка, Windows 10"]
    assert saved["memory"]["goal"] == reports[0]
    assert "Windows 11" not in calls[1]["recent"]
    assert turn.agent_kind == "clarification"


def test_replacement_requires_a_verbatim_clause_and_memory_is_bounded():
    from app.services.chat.local_v2 import RevisionPlan, advance

    saved = {"case": {"reports": ["Пропадает звук, кабинет 7", "Работаю с ноутбука"]}}
    correction = RevisionPlan(**plan("correction"), replaces=["кабинет 7", "звук"])
    state = advance(saved, "Кабинет 9", correction, reset=False, v3=True)
    assert state["reports"] == ["Пропадает звук", "Работаю с ноутбука", "Кабинет 9"]
    for i in range(10):
        state = advance({"case": state}, f"Наблюдение {i}", RevisionPlan(**plan("detail")), reset=False, v3=True)
    assert len(state["reports"]) == 8 and state["reports"][0] == "Пропадает звук"
    assert advance({"case": state}, "Новая проблема", correction, reset=True, v3=True)["reports"] == ["Новая проблема"]


def test_local_context_vectors_can_retrieve_a_related_section_without_word_overlap():
    from types import SimpleNamespace

    from app.services.rag.local_vectors import build_sections, rank_sections

    def entry(title, text):
        sections = [{"id": "s", "group_id": "g", "text": text, "image_numbers": [1]}]
        return SimpleNamespace(card={"title": title, "vectors": build_sections(title, sections)})

    corpus = {"a": entry("A", "Смартфон мобильное устройство"),
              "b": entry("B", "Мобильное устройство перезагрузка"),
              "c": entry("C", "Печать этикетки"),
              "d": entry("D", "Вход пользователя")}
    ranked, matches = rank_sections("Смартфон", corpus)
    assert ranked[:2] == ["a", "b"]
    assert matches["b"]["section"] == "s"
    assert "c" not in ranked
    assert rank_sections("Смартфон", {"b": corpus["b"]}) == ([], {})


def test_failure_grounded_in_last_delivery_does_not_restart_catalogue():
    llm, calls = model(ask("На каком шаге вы остановились?", "previous_action"), OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    source = {"sha256": "a" * 64, "filename": "07_Связь.docx", "file_id": "x", "knowledge_id": "k"}
    flow = {"source": source, "agent": {"start_sequence": 1, "sources": [source],
            "memory": {"goal": "Подключить связь"}, "case": {"reports": ["Подключить связь"]}}}
    context = {"agent_awaiting_outcome": True, "delivered_step": "2. Проверьте индикатор."}
    turn = run_agent("Не помогло", flow, context, llm, Sources(), llm.settings)
    assert calls[0]["last_delivered"] == context["delivered_step"]
    assert calls[1]["last_delivered"] == context["delivered_step"]
    assert calls[1]["user_reports"] == ["Подключить связь", "Не помогло"]
    assert "goal" not in calls[1] and not calls[1]["recent"]
    assert turn.flow["agent"]["case"]["failures"] == 1
    assert turn.agent_kind == "clarification"
    assert "menu" not in turn.flow["agent"]


def test_vague_question_never_autoreads_a_manual():
    from types import SimpleNamespace

    llm, calls = model(plan(), ask("На каком устройстве возникла проблема?", "device"), OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    knowledge = SimpleNamespace(quick_candidates=lambda query: {"candidates": [
        {"file_id": "a", "title": "СПРАВОЧНИК_12_ABC.docx", "description": {"purpose": "Лента рулона"}}]})
    turn = run_agent("Лента рулона перестала подаваться", {}, {}, llm, knowledge, llm.settings)
    assert turn.agent_kind == "clarification"
    assert not calls[1]["options"]


def test_success_requires_delivery_and_resolution_in_same_account(talk):
    from sqlalchemy import select

    from app.models import Delivery, SolutionAttempt
    from app.services.chat.talk_feedback import related_successes, solution_features, source_key
    from tests.test_agent_dialogue import Agent, answer, approved, read, search

    doc = approved()
    question = "Как подключить мобильный принтер через Bluetooth?"
    talk.settings.talk_dialogue_mode = "agent"
    talk.incoming(question)
    talk.process(Sources([doc]), Agent(search(), read(doc), answer(doc)))
    other = "Подключаю мобильный принтер по блютузу"
    with talk.env.factory() as db, db.begin():
        attempt = db.scalar(select(SolutionAttempt))
        attempt.evidence = {**attempt.evidence, "topics": solution_features(question, talk.account_id)}
        assert not related_successes(db, talk.account_id, other, 30)
        for delivery in db.scalars(select(Delivery)):
            delivery.status = "SENT"
    talk.incoming("Да, всё получилось", 2)
    talk.process(Sources([doc]), Agent())
    with talk.env.factory() as db:
        assert source_key(doc.document["source"]) in related_successes(db, talk.account_id, other, 30)
        assert not related_successes(db, "another", other, 30)
        assert not related_successes(db, talk.account_id, "Мобильный телефон разрядился", 30)


def test_single_planning_pass_for_diagnosis_still_reviews_question():
    first = dict(plan(), question="Что отображается на экране?", field="appearance")
    llm, calls = model(first, OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    turn = run_agent("Зависло", {}, {}, llm, Sources(), llm.settings)
    assert turn.agent_kind == "clarification"
    assert turn.blocks == [(first["question"], None)]
    assert len(calls) == 2


def test_proposed_question_with_advice_still_needs_review():
    first = dict(plan(), question="Перезагрузите устройство, помогло?", field="result")
    llm, calls = model(first, {"verdict": "technical_advice"}, ask("Что видно на экране?", "appearance"), OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    turn = run_agent("Зависло", {}, {}, llm, Sources(), llm.settings)
    assert "Перезагрузите" not in str(turn.blocks)
    assert turn.agent_kind == "clarification"
    assert len(calls) == 4
