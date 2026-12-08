"""Local behaviour across subjects, using real HTTP contract boundaries and no external services."""
import json
from io import StringIO

import httpx
import pytest

from app.services.chat.agent_dialogue import _attach_exact_evidence, run_agent
from app.services.llm.openwebui import OpenWebUILLM
from app.services.llm.support_agent import AgentAction
from scripts import check_talk_quality as runner
from tests.test_agent_dialogue import Sources, approved, settings
from tests.test_talk_knowledge import provider


def exercise(message, responses, flow=None, history=None, knowledge=None):
    config = settings(talk_prompt_mode="local", openwebui_num_ctx=16384, openwebui_api_key="test")
    requests = []

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        data = json.loads(body["messages"][-1]["content"])
        requests.append((schema, data))
        result = responses[len(requests) - 1]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    turn = run_agent(message, flow or {}, {"short_term": {"messages": history or []}},
                     OpenWebUILLM(config, httpx.MockTransport(handle)), knowledge or Sources(), config)
    return turn, requests


def ask(text):
    return {"decision": "clarification", "text": text}


OK = {"verdict": "neutral_question"}


def test_identical_rejected_draft_stops_without_delivery():
    turn, calls = exercise("Нет доступа", [ask("Сообщите код?"), {"verdict": "unsafe_request"}] * 2)
    assert turn.action == "REPLY" and len(calls) == 4
    assert "Сообщите код" not in str(turn.blocks)


def test_reviewed_question_labelled_social_enters_diagnosis():
    goal = "Не открывается программа"
    text = "Я могу помочь. О какой программе идёт речь?"
    turn, _ = exercise(goal, [{"decision": "conversation", "text": text}, OK])
    assert turn.agent_kind == "clarification"
    agent = turn.flow["agent"]
    assert agent["memory"]["goal"] == goal and agent["memory"]["expected_reply"] == text
    assert len(agent["clarifications"]) == 1
    next_turn, calls = exercise("Я не разбираюсь в компьютерах", [
        {"relation": "current"}, ask("Что видно на экране?"), OK], turn.flow)
    assert calls[1][1]["context"]["stalled_turns"] == 1
    assert len(next_turn.flow["agent"]["clarifications"]) == 2


def test_reclassification_cannot_bypass_repeat_limits():
    text = "О какой программе идёт речь?"
    first, _ = exercise("Не открывается программа", [ask(text), OK])
    second, _ = exercise("Не помню название", [
        {"relation": "current"}, {"decision": "conversation", "text": text}, OK,
        ask("Что видно на экране?"), OK], first.flow)
    assert second.blocks == [("Что видно на экране?", None)]


def rejected_procedure():
    return [
        {"decision": "search_knowledge", "text": "панель Альфа"},
        {"action": "read_instruction", "file_id": "doc1"},
        {"action": "reply", "kind": "instruction", "blocks": [
            {"text": "Измените параметры панели.", "references": [
                {"file_id": "doc1", "quote": "1. Выберите панель Альфа."}]}]},
        {"applicability": "common", "user_quotes": [],
         "blocks": [{"index": 0, "verdict": "reject", "reason": "unsupported_content"}]},
    ]


def test_repair_selects_exact_source_lines_then_reviews_again():
    turn, calls = exercise("Выбрать панель Альфа", [
        *rejected_procedure(), {"steps": [{"lines": [1, 3], "images": [1]}]},
        {"applicability": "common", "user_quotes": [], "blocks": [{"index": 0, "verdict": "grounded"}]},
    ], knowledge=Sources([approved()]))
    assert [schema["title"] for schema, _ in calls[-2:]] == ["SourceSelectionRepair", "InstructionReview"]
    assert turn.agent_kind == "instruction" and turn.agent_documents
    block = calls[-1][1]["proposed"]["blocks"][0]
    assert block["text"] == "\n".join(ref["quote"] for ref in block["references"])
    assert "Измените" not in block["text"] and len(turn.blocks) == 2


@pytest.mark.parametrize("lines,images", [([99], []), ([3, 1], []), ([3], [99]), ([3, 3], []), ([True], [])])
def test_invalid_selection_cannot_reach_user(lines, images):
    turn, calls = exercise("Выбрать панель Альфа", [
        *rejected_procedure(), {"steps": [{"lines": lines, "images": images}]},
        {"action": "reply", "kind": "clarification", "blocks": [{"text": "Какая панель видна?"}]}, OK,
    ], knowledge=Sources([approved()]))
    assert calls[5][0]["title"] == "AgentAction"
    assert turn.agent_kind == "clarification" and not turn.agent_documents


def test_extract_cannot_override_failed_review_or_trigger_loop():
    turn, calls = exercise("Выбрать панель Альфа", [
        *rejected_procedure(), {"steps": [{"lines": [3], "images": []}]}, rejected_procedure()[-1],
        *rejected_procedure()[-2:],
    ], knowledge=Sources([approved()]))
    assert turn.action == "REPLY" and not turn.agent_documents
    assert [s["title"] for s, _ in calls].count("SourceSelectionRepair") == 1


def test_quality_review_excludes_previous_task_after_switch():
    turn, _ = exercise("Не открывается программа", [ask("Какая программа?"), OK])
    turn.flow["agent"]["start_sequence"] = 3
    history = [{"sequence": 1, "role": "user", "content": "Другая тема"},
               {"sequence": 2, "role": "assistant", "content": "Какая модель?"},
               {"sequence": 3, "role": "user", "content": "Не открывается программа"},
               {"sequence": 4, "role": "assistant", "content": "Какая программа?"}]

    class Judge:
        def _request(self, messages, **kwargs):
            data = json.loads(messages[-1]["content"])
            assert [row["text"] for row in data["recent"]] == ["Не открывается программа", "Какая программа?"]
            assert data["earlier_questions"] == ["Какая программа?"]
            return json.dumps({"previous_fact": "название", "current_fact": "симптом",
                               "comparison": "different_fact", "verdict": "useful"})

    assert runner.judge(Judge(), history, "Не знаю", "Что видно на экране?", turn) == "useful"


@pytest.mark.parametrize("goal,unknown", [
    ("Настроить рабочую почту", "Я не разбираюсь в компьютерах"),
    ("Подключить терминал", "Не знаю, что это значит"),
    ("Открыть таблицу", "Объясните попроще, пожалуйста"),
])
def test_novice_receives_an_observable_question_and_keeps_goal(goal, unknown):
    first, _ = exercise(goal, [ask("Как называется программа?"), OK])
    second, calls = exercise(unknown, [{"relation": "current"}, ask("Что написано сверху в окне?"), OK],
                             first.flow)
    assert "search_knowledge" in calls[1][0]["properties"]["decision"]["enum"]
    assert calls[1][1]["context"]["plain_language"]
    assert calls[1][1]["context"]["previous_question"] == "Как называется программа?"
    assert second.flow["agent"]["memory"]["goal"] == goal
    assert second.flow["agent"]["plain_language"]
    assert second.agent_kind == "clarification"


@pytest.mark.parametrize("verdict", ["wrong_context", "premature_handoff"])
def test_review_forces_a_different_question(verdict):
    first = {"decision": "conversation", "text": "Передать специалисту?"} if verdict == "premature_handoff" else ask("Какая версия?")
    turn, calls = exercise("Приложение зависает", [first, {"verdict": verdict}, ask("Что видно на экране?"), OK])
    assert turn.blocks == [("Что видно на экране?", None)]
    assert calls[2][1]["review_feedback"][0]["reason"] == verdict
    assert "search_knowledge" in calls[2][0]["properties"]["decision"]["enum"]


def test_long_explicit_alternatives_keep_guards_and_exclude_unselected_steps():
    from app.services.chat.agent_dialogue import _focus_original

    doc = approved(count=1)
    doc.document["content"] = "\n".join([
        "Выберите один из следующих способов.", "### Способ 1. Панель Альфа",
        "Порядок действий для первой панели.", "### Способ 2. Панель Бета",
        "Другая процедура. " * 800, "Внимание: не прерывайте работу.", "## Проверка", "Общий итог.",
    ])
    doc.document["images"] = []
    doc.illustrations.clear()
    focused = _focus_original(doc, "У меня панель Альфа")
    assert focused is not doc and focused.candidate is doc.candidate
    assert "Другая процедура" not in focused.document["content"]
    assert "Внимание" in focused.document["content"] and "Порядок действий" in focused.document["content"]
    assert "Другая процедура" in doc.document["content"]
    assert "Общий итог" in focused.document["content"]
    for ambiguous in ("Не панель Альфа", "Панель Альфа или панель Бета", "Панель"):
        assert _focus_original(doc, ambiguous) is doc
    doc.document["content"] = doc.document["content"].split("## Проверка")[0]
    assert _focus_original(doc, "Панель Альфа") is doc


def test_model_chooses_search_and_validates_exact_step():
    doc = approved()
    step = "1. Выберите панель Альфа."
    source = Sources([doc])
    turn, calls = exercise("Выбрать панель Альфа", [
        {"decision": "search_knowledge", "text": "Выбрать панель Альфа"},
        {"action": "read_instruction", "file_id": "doc1"},
        {"action": "reply", "kind": "instruction", "blocks": [{"text": step}]},
        {"applicability": "confirmed", "user_quotes": ["Выбрать панель Альфа"],
         "blocks": [{"index": 0, "verdict": "grounded"}]},
    ], knowledge=source)
    assert source.searches == ["Выбрать панель Альфа"]
    assert len(calls) == 4 and turn.agent_documents
    assert calls[-1][1]["proposed"]["blocks"][0]["references"][0]["quote"] == step


def compact_source():
    source = Sources([approved(count=2)])
    source.quick_candidates = lambda query: {**source.search_candidates(query), "search_method": "local_cards"}
    return source


def test_compact_decision_binds_original_lines_and_sends_shared_photo_once():
    source = compact_source()
    message = "Как выбрать панели Альфа и Бета?"
    turn, calls = exercise(message, [
        {"action": "read_instruction", "document": 1, "text": ""},
        {"action": "instruction", "steps": [{"lines": [1, 2], "images": [1]}, {"lines": [3], "images": [1, 2]}],
         "text": "Текст модели не является доказательством."},
        {"applicability": "confirmed", "user_quotes": [message],
         "blocks": [{"index": i, "verdict": "grounded"} for i in range(2)]},
    ], knowledge=source)
    assert [c[0]["title"] for c in calls] == ["CardDecision", "DocumentDecision", "InstructionReview"]
    assert turn.agent_kind == "instruction" and len(source.checks) == 1
    assert [pic for _, pic in turn.blocks if pic] == list(source.documents[0].illustrations.values())
    assert "Текст модели" not in str(turn.blocks)
    assert calls[2][1]["proposed"]["blocks"][1]["references"][0]["quote"] == "2. Выберите панель Бета."


@pytest.mark.parametrize("steps", [
    [{"lines": [99], "images": []}], [{"lines": [2, 1], "images": []}],
    [{"lines": [2], "images": [99]}], [{"lines": [1, 1], "images": []}],
])
def test_invalid_compact_decision_never_delivers_unverified_advice(steps):
    source = compact_source()
    bad = {"action": "instruction", "text": "", "steps": steps}
    turn, _ = exercise("Выбрать панель", [{"action": "read_instruction", "document": 1, "text": ""},
                                        bad, bad], knowledge=source)
    assert turn.action == "REPLY" and not turn.agent_documents and not source.checks


def test_compact_decision_can_clarify_without_reading():
    source = compact_source()
    turn, _ = exercise("Пропала панель", [
        {"action": "clarification", "document": 0, "text": "В каком окне была панель?"}, OK,
    ], knowledge=source)
    assert turn.agent_kind == "clarification" and not source.reads


def test_first_step_cannot_repeat_a_reported_blocker():
    source = compact_source()
    source.documents[0].document["content"] = "1. Откройте приложение и проверьте параметры."
    turn, calls = exercise("Не могу открыть приложение", [
        {"action": "read_instruction", "document": 1, "text": ""},
        {"action": "instruction", "text": "", "steps": [{"lines": [1], "images": []}]},
        ask("Что видно при попытке запуска?"), OK,
    ], knowledge=source)
    assert calls[2][1]["previous_error"] == "BlockedFirstStep"
    assert turn.agent_kind == "clarification" and not turn.agent_documents


def test_local_cards_precede_model_and_allow_direct_read_with_full_review():
    source = Sources([approved()])
    source.quick_candidates = source.search_candidates
    turn, calls = exercise("Выбрать панель Альфа", [
        {"action": "read_instruction", "file_id": "doc1"},
        {"action": "reply", "kind": "instruction", "blocks": [{"text": "1. Выберите панель Альфа."}]},
        {"applicability": "confirmed", "user_quotes": ["Выбрать панель Альфа"],
         "blocks": [{"index": 0, "verdict": "grounded"}]},
    ], knowledge=source)
    assert calls[0][1]["tool_results"][0]["initial"] and turn.agent_documents
    assert len(source.searches) == len(source.reads) == len(source.checks) == 1
    assert len(calls) == 3


def test_local_cards_can_lead_to_question_without_opening_arbitrary_first_result():
    source = Sources()
    source.quick_candidates = source.search_candidates
    turn, calls = exercise("Выбор панели", [
        {"action": "reply", "kind": "clarification", "blocks": [{"text": "Что видно в окне?"}]}, OK,
    ], knowledge=source)
    assert turn.agent_kind == "clarification" and not source.reads
    assert calls[0][1]["tool_results"][0]["result"]["candidates"][0]["file_id"] == "doc1"


def test_discovery_does_not_consume_hybrid_retry_or_grant_source_authority():
    source = Sources()
    source.quick_candidates = source.search_candidates
    turn, calls = exercise("Выбор панели", [
        {"action": "search_knowledge", "query": "Выбор панели"},
        {"action": "reply", "kind": "clarification", "blocks": [{"text": "Где видна панель?"}]}, OK,
    ], knowledge=source)
    assert len(source.searches) == 2 and not turn.agent_documents
    assert len(calls[1][1]["tool_results"]) == 2


def test_neutral_label_cannot_authorize_steps_in_question():
    turn, _ = exercise("Не получается", [
        ask("Что видно? Попробуйте открыть меню."), OK, ask("Что видно на экране?"), OK,
    ])
    assert turn.blocks == [("Что видно на экране?", None)]


def test_compact_hints_only_use_current_collection_metadata():
    knowledge, state = provider(revoked=True)
    hints = knowledge.workplace_hints("Не печатается PDF в Acrobat")
    assert any("Acrobat" in title for title in hints)
    assert len(json.dumps(hints, ensure_ascii=False)) <= 900
    assert knowledge.workplace_hints("Не печатается PDF в Acrobat") == []
    assert all("/files/" not in str(request.url) for request in state["calls"])


def test_no_automatic_citations_for_substrings_or_ambiguous_lines():
    action = AgentAction(action="reply", kind="instruction", blocks=[
        {"text": "Выберите панель Альфа."}, {"text": "1. Выберите панель Альфа."}])
    _attach_exact_evidence(action, {"a": approved(file_id="a"), "b": approved(file_id="b")})
    assert not any(block.references for block in action.blocks)
    _attach_exact_evidence(action, {"a": approved(file_id="a")})
    assert not action.blocks[0].references
    assert action.blocks[1].references[0].file_id == "a"


def test_handoff_cannot_hide_behind_social_review():
    turn, calls = exercise("Компьютер тормозит", [
        {"decision": "conversation", "text": "Позвать специалиста?"}, {"verdict": "social"},
        ask("Когда вы замечаете замедление?"), OK])
    assert calls[2][1]["review_feedback"][0]["reason"] == "premature_handoff"
    assert turn.agent_kind == "clarification"


def test_unclear_after_difficulty_can_solve_a_complete_request_in_isolation():
    first, _ = exercise("Нужно настроить программу", [ask("Как она называется?"), OK])
    second, calls = exercise("Я не разбираюсь в компьютерах", [
        {"relation": "unclear"}, ask("Что написано вверху окна?"), OK], first.flow)
    assert "task_relation" not in calls[1][1]["context"]
    goal = "Хочу выбрать панель Альфа в настройках"
    source = Sources([approved()])
    third, calls = exercise(goal, [
        {"relation": "unclear"}, {"decision": "search_knowledge", "text": "Выбрать панель Альфа"},
        {"action": "read_instruction", "file_id": "doc1"},
        {"action": "reply", "kind": "instruction", "blocks": [{"text": "1. Выберите панель Альфа."}]},
        {"applicability": "confirmed", "user_quotes": [goal], "blocks": [{"index": 0, "verdict": "grounded"}]},
    ], second.flow, [{"role": "user", "sequence": 1, "content": "Старая тема"}], source)
    assert third.agent_kind == "instruction" and third.agent_documents
    assert source.searches == ["Выбрать панель Альфа"]
    assert calls[1][1]["memory"]["goal"] == ""
    assert not calls[1][1]["context"].get("short_term")
    assert "Старая тема" not in json.dumps(calls[1:], ensure_ascii=False)


def test_incomplete_independent_probe_never_starts_search_or_delivers_unreviewed_text():
    first, _ = exercise("Не работает приложение", [ask("Что на экране?"), OK])
    source = Sources()
    turn, calls = exercise("А как с этим?", [
        {"relation": "unclear"}, ask("Черновик?"), ask("Это про ту же программу?"), OK],
        first.flow, knowledge=source)
    assert not source.searches and turn.blocks == [("Это про ту же программу?", None)]
    assert calls[2][1]["clarify_only"]
    assert turn.flow["agent"]["memory"]["goal"] == "Не работает приложение"


@pytest.mark.parametrize("goal,detail", [
    ("Нужна почта", "Хочу выполнить первый вход в Outlook Classic на Windows 11"),
    ("Нужна печать", "Хочу подключить сетевой принтер по адресу на компьютере"),
])
def test_current_task_after_confusion_checks_new_request_without_losing_user_facts(goal, detail):
    first, _ = exercise(goal, [ask("Какую программу вы используете?"), OK])
    second, _ = exercise("Я не разбираюсь в компьютерах", [
        {"relation": "current"}, ask("Что написано в окне?"), OK], first.flow)
    source = Sources()
    history = [{"role": "user", "sequence": 1, "content": goal}]
    turn, calls = exercise(detail, [
        {"relation": "current"}, {"decision": "search_knowledge", "text": detail},
        {"action": "reply", "kind": "clarification", "blocks": [{"text": "Какая надпись видна?"}]}, OK,
    ], second.flow, history, source)
    assert source.searches == [detail]
    assert "search_knowledge" in calls[1][0]["properties"]["decision"]["enum"]
    assert calls[1][1]["context"]["short_term"]["messages"] == history
    assert calls[2][1]["context"]["short_term"]["messages"] == history
    assert calls[2][1]["context"]["plain_language"]
    assert turn.flow["agent"]["memory"]["goal"] == goal


def test_rejected_handoff_after_new_detail_can_reach_evidence_review():
    first, _ = exercise("Нужно выбрать панель", [ask("Какую панель?"), OK])
    source = Sources([approved()])
    turn, calls = exercise("Панель Альфа", [
        {"relation": "current"}, {"decision": "conversation", "text": "Позвать специалиста?"},
        {"verdict": "premature_handoff"}, {"decision": "search_knowledge", "text": "панель Альфа"},
        {"action": "read_instruction", "file_id": "doc1"},
        {"action": "reply", "kind": "instruction", "blocks": [{"text": "1. Выберите панель Альфа."}]},
        {"applicability": "confirmed", "user_quotes": ["Панель Альфа"],
         "blocks": [{"index": 0, "verdict": "grounded"}]},
    ], first.flow, knowledge=source)
    assert source.searches == ["панель Альфа"]
    assert calls[-1][0]["title"] == "InstructionReview" and turn.agent_documents


def test_model_can_clarify_again_by_a_different_method():
    first, _ = exercise("Не открывается программа", [ask("У вас компьютер или телефон?"), OK])
    turn, calls = exercise("Я не разбираюсь в компьютерах", [
        {"relation": "current"}, ask("Вы держите устройство в руках? Или оно стоит на столе?"), OK], first.flow)
    assert calls[1][1]["context"]["previous_question"] == "У вас компьютер или телефон?"
    assert turn.agent_kind == "clarification"


def test_fourth_question_with_progress_and_bounded_history():
    turn, _ = exercise("Пропадает звук", [ask("Когда это происходит?"), OK])
    for n in range(8):
        turn, calls = exercise(f"Уточнение номер {n}", [{"relation": "current"}, ask(f"Виден признак {n}?"), OK],
                               turn.flow)
        assert turn.agent_kind == "clarification"
        assert not calls[1][1]["context"]["pause_questions"]
    assert len(turn.flow["agent"]["clarifications"]) == len(turn.flow["agent"]["reply_keys"]) == 6


def test_repeated_uncertainty_stops_questions_but_new_facts_resume_them():
    turn, _ = exercise("Пропадает звук", [ask("Где пропал звук?"), OK])
    for question in ("Что вы слышите?", "Когда это началось?"):
        turn, _ = exercise("Не знаю", [{"relation": "current"}, ask(question), OK], turn.flow)
    turn, calls = exercise("Не знаю", [{"relation": "current"},
        {"decision": "conversation", "text": "Позвать специалиста?"}, {"verdict": "social"}], turn.flow)
    choices = calls[1][0]["properties"]["decision"]["enum"]
    assert "clarification" not in choices and "search_knowledge" in choices
    turn, calls = exercise("Только в наушниках", [{"relation": "current"}, ask("Где они подключены?"), OK], turn.flow)
    assert turn.agent_kind == "clarification" and calls[1][1]["context"]["stalled_turns"] == 0


@pytest.mark.parametrize("goal,previous,current", [
    ("Настроить почту", "У вас Windows, macOS или Linux?", "Вы обычно читаете письма на сайте или в программе?"),
    ("Подключить устройство", "Это сканер или принтер?", "Видите на нём кнопки или только экран?"),
])
def test_new_fact_with_choice_reaches_review_after_confusion(goal, previous, current):
    first, _ = exercise(goal, [ask(previous), OK])
    turn, calls = exercise("Я не разбираюсь в компьютерах", [
        {"relation": "current"}, ask(current), OK], first.flow)
    assert calls[2][0]["title"] == "DialogueReview"
    assert calls[2][1]["draft"] == current and calls[1][1]["context"]["previous_question"] == previous
    assert turn.agent_kind == "clarification" and turn.blocks == [(current, None)]
    assert turn.flow["agent"]["plain_language"] and turn.flow["agent"]["memory"]["goal"] == goal


@pytest.mark.parametrize("comparison,verdict,expected", [
    ("different_fact", "repeat", "needs_review"), ("same_request", "useful", "needs_review"),
    ("same_request", "repeat", "repeat"), ("different_fact", "too_complex", "too_complex"),
    ("new_method", "useful", "useful"),
])
def test_quality_comparison_does_not_turn_disagreement_into_success(comparison, verdict, expected):
    turn, _ = exercise("Запуск программы", [ask("Как называется программа?"), OK])
    history = [{"sequence": 1, "role": "assistant", "content": "Откуда вы её запускаете?"}]

    class Judge:
        def _request(self, messages, **kwargs):
            assert kwargs["selection_schema"]["title"] == "FollowupQuality"
            return json.dumps({"previous_fact": "место запуска", "current_fact": "название",
                               "comparison": comparison, "verdict": verdict})

    row = {}
    assert runner.judge(Judge(), history, "Не знаю", turn.blocks[0][0], turn, report=row) == expected
    assert row == {"comparison": comparison}


def test_new_subject_clears_difficulty_and_old_question():
    first, _ = exercise("Я новичок, нужна помощь с принтером", [ask("Что видно на экране?"), OK])
    assert first.flow["agent"]["plain_language"]
    _, calls = exercise("Теперь не открывается программа", [
        {"relation": "new"}, ask("Какая программа не открывается?"), OK], first.flow)
    context = calls[-2][1]["context"]
    assert not context["plain_language"] and "previous_question" not in context


def test_mixed_reply_and_catalogue_timeout_do_not_force_another_question():
    first, _ = exercise("Пропал доступ", [ask("Где возникла проблема?"), OK])
    source = Sources()

    def unavailable(_):
        raise httpx.ReadTimeout("metadata")

    source.workplace_hints = unavailable
    _, calls = exercise("Я не разбираюсь, но вижу ошибку 403", [
        {"relation": "current"}, ask("В какой программе видна ошибка?"), OK], first.flow, knowledge=source)
    assert "search_knowledge" in calls[1][0]["properties"]["decision"]["enum"]
    assert calls[1][1]["context"]["plain_language"]
    assert "workplace_topics" not in calls[1][1]["context"]


def test_offer_after_two_attempts_does_not_create_a_request():
    first, _ = exercise("Не открывается файл", [ask("Какой файл не открывается?"), OK])
    second, _ = exercise("Не знаю", [{"relation": "current"}, ask("Что видно рядом со значком?"), OK], first.flow)
    third, calls = exercise("На экране пусто", [{"relation": "current"},
                            {"decision": "conversation", "text": "Позвать специалиста?"}, {"verdict": "social"}],
                            second.flow)
    assert calls[-1][1]["allow_handoff"]
    assert third.action == "AGENT_REPLY" and third.agent_kind == "conversation"


@pytest.mark.parametrize("verdict,code", [("repeat", 1), ("useful", 0), ("invalid", 1)])
def test_custom_quality_run_uses_local_and_checks_meaning(monkeypatch, capsys, verdict, code):
    cfg = settings(talk_prompt_mode="local", talk_guided=True, llm_backend="openwebui", openwebui_api_key="test")
    cfg.openwebui_knowledge_ids = ["test"]
    monkeypatch.setattr(runner, "get_settings", lambda: cfg)
    monkeypatch.setattr(runner, "session_factory", lambda: None)
    monkeypatch.setattr(runner, "KnowledgeCatalog", lambda *_: None)
    monkeypatch.setattr(runner, "TalkKnowledge", lambda *a, **kw: Sources())
    monkeypatch.setattr(runner.sys, "stdin", StringIO('[{"message":"Исчез значок","expected":"clarification"}]'))

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]["title"]
        data = {"Intake": ask("Где раньше был значок?"), "DialogueReview": OK, "Quality": {"verdict": verdict}}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data[schema])}}]})

    monkeypatch.setattr(runner, "OpenWebUILLM", lambda s: OpenWebUILLM(s, httpx.MockTransport(handle)))
    assert runner.main(["--stdin", "--judge"]) == code
    output = capsys.readouterr().out
    assert "значок" not in output
    row, total = [json.loads(line) for line in output.splitlines()]
    assert row["quality"] == ("judge_error" if verdict == "invalid" else verdict)
    assert row["calls"]["model"] == row["calls"]["review"] == 1
    assert row["timings_ms"]["model"] >= 0
    assert total["mode"] == "local" and total["messages_sent"] == 0
    assert total["dialogues_passed"] == 1 - code
