import json

import httpx
import pytest

from app.services.chat.agent_dialogue import run_agent
from app.services.llm.openwebui import OpenWebUILLM
from tests.test_agent_dialogue import Agent, Sources, answer, approved, read, settings
from tests.test_talk_dialogue import assistants, talk as talk


def test_local_talk_fits_large_profile_and_lets_model_clarify_search_read_and_review(talk):
    from app.services.llm.context_budget import _estimate
    from tests.test_talk_dialogue import KB

    shared = "я" * 15732 + "a" * 4527
    assert len(shared) == 20259 and _estimate(shared) == 11997
    config = talk.settings
    config.talk_prompt_mode = "local"
    config.talk_dialogue_mode = "agent"
    config.llm_backend = "openwebui"
    config.openwebui_sync_profile = True
    config.openwebui_api_key = settings(openwebui_api_key="test").openwebui_api_key
    doc = approved()
    step = "В Outlook выберите пункт «Добавить учётную запись»."
    doc.document["content"] = step
    knowledge = Sources([doc])
    knowledge.prefetch_candidates = knowledge.search_candidates
    goal = "Мне нужно настроить почту на компьютере"
    questions = ["Как называется программа для почты?", "Что написано сверху в окне?"]
    reviews = []
    actions = []

    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={
                "id": config.openwebui_profile_id, "is_active": True, "base_model_id": "test-base",
                "params": {"system": shared, "num_ctx": 16384},
                "meta": {"knowledge": [{"type": "collection", "id": KB}]},
            })
        body = json.loads(request.content)
        assert body["model"] == "test-base"
        assert shared not in str(body) and body["params"]["num_ctx"] == 16384
        wire = json.loads(body["messages"][-1]["content"])
        if body["response_format"]["json_schema"]["schema"]["title"] == "DialogueReview":
            reviews.append(wire)
            result = {"verdict": "neutral_question"}
        elif "proposed" in wire:
            reviews.append(wire)
            verdict = "grounded" if wire["documents"] else "nontechnical"
            result = {"blocks": [{"index": 0, "verdict": verdict}]}
            if wire["documents"]:
                assert "applicability" in body["response_format"]["json_schema"]["schema"]["required"]
                result.update(applicability="confirmed", user_quotes=["У меня Outlook"])
        elif "recent" in wire:
            result = {"relation": "current"}
        else:
            actions.append(wire)
            if len(actions) <= 2:
                assert body["response_format"]["json_schema"]["schema"]["title"] == "Intake"
                question = questions[len(actions) - 1]
                result = {"decision": "clarification", "text": question}
            elif not wire.get("tool_results"):
                assert wire["memory"]["goal"] == goal
                assert wire["message"] == "У меня Outlook"
                result = {"decision": "search_knowledge", "text": "Настройка почты Outlook"}
            elif len(wire["tool_results"]) == 1:
                result = {"action": "read_instruction", "file_id": "doc1"}
            else:
                result = {"action": "reply", "kind": "instruction", "blocks": [
                    {"text": step, "references": [{"file_id": "doc1", "quote": step}]}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    llm = OpenWebUILLM(config, httpx.MockTransport(handle))
    for number, message in enumerate([goal, "Я не разбираюсь в компьютерах", "У меня Outlook"], 1):
        talk.incoming(message, number)
        assert talk.process(knowledge, llm)
    assert [text for text, _ in assistants(talk.snapshot())][:3] == [*questions, step]
    assert len(actions) == 5 and len(reviews) == 3
    assert knowledge.searches == ["Настройка почты Outlook"]
    assert reviews[-1]["documents"][0]["content"] == step


def test_large_document_recovers_with_a_reviewed_question_without_reusing_evidence():
    doc = approved()
    doc.document["content"] = "Большая страница " * 1700
    config = settings(openwebui_num_ctx=16384, openwebui_api_key="test", talk_prompt_mode="local")
    schemas = []

    def handle(request):
        body = json.loads(request.content)
        wire = json.loads(body["messages"][-1]["content"])
        schema = body["response_format"]["json_schema"]["schema"]["title"]
        schemas.append(schema)
        if len(schemas) == 1:
            result = {"decision": "search_knowledge", "text": "вход в программу"}
        elif schema == "AgentAction":
            offset = wire["tool_results"][-1]["result"].get("next_offset", 0)
            result = {"action": "read_instruction", "file_id": "doc1", "offset": offset}
        elif schema == "Intake":
            assert "Большая страница" not in str(wire)
            assert wire["clarify_only"]
            assert body["response_format"]["json_schema"]["schema"]["properties"]["decision"]["enum"] == [
                "clarification", "conversation"]
            result = {"decision": "clarification", "text": "Какая программа не открывается?"}
        else:
            assert schema == "DialogueReview" and "documents" not in wire
            result = {"verdict": "neutral_question"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    turn = run_agent("Не могу зайти в программу", {}, {}, OpenWebUILLM(config, httpx.MockTransport(handle)),
                     Sources([doc]), config)
    assert schemas == ["Intake", "AgentAction", "AgentAction", "Intake", "DialogueReview"]
    assert turn.blocks == [("Какая программа не открывается?", None)] and not turn.agent_documents


def test_rejected_procedure_switches_to_question_only_grammar():
    doc = approved()
    config = settings(openwebui_num_ctx=16384, openwebui_api_key="test", talk_prompt_mode="local")
    calls = []

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        wire = json.loads(body["messages"][-1]["content"])
        calls.append(schema["title"])
        if len(calls) == 1:
            result = {"decision": "search_knowledge", "text": "настройка почты"}
        elif len(calls) == 2:
            result = {"action": "read_instruction", "file_id": "doc1"}
        elif len(calls) == 3:
            result = answer(doc)
            result["blocks"][0]["references"][0]["file_id"] = "doc1"
            result["blocks"][0]["images"][0]["file_id"] = "doc1"
        elif len(calls) == 4:
            result = {"blocks": [{"index": 0, "verdict": "grounded"}],
                      "applicability": "unclear", "user_quotes": []}
        elif len(calls) == 5:
            assert wire["clarify_only"] and "tool_results" not in wire
            assert "search_knowledge" not in schema["properties"]["decision"]["enum"]
            result = {"decision": "clarification", "text": "Где хотите открывать письма?"}
        else:
            assert "documents" not in wire
            result = {"verdict": "neutral_question"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    turn = run_agent("Настроить почту", {}, {}, OpenWebUILLM(config, httpx.MockTransport(handle)),
                     Sources([doc]), config)
    assert calls == ["Intake", "AgentAction", "AgentAction", "InstructionReview", "Intake", "DialogueReview"]
    assert turn.blocks == [("Где хотите открывать письма?", None)]


@pytest.mark.parametrize("bad,verdict", [
    ("Попробуйте переустановить приложение. Помогло?", "technical_advice"),
    ("Какой у вас пароль?", "unsafe_request"),
    ("Я уже исправил ошибку. Получилось?", "unsupported_claim"),
])
def test_dialogue_review_rejects_disguised_advice_and_repairs_privately(bad, verdict, caplog):
    config = settings(openwebui_num_ctx=16384, openwebui_api_key="test", talk_prompt_mode="local")
    calls = []
    good = "Как называется программа, в которую вы не можете войти?"

    def handle(request):
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        wire = json.loads(body["messages"][-1]["content"])
        calls.append(schema["title"])
        if len(calls) in (1, 3):
            if len(calls) == 3:
                assert wire["rejected_text"] == bad and wire["review_feedback"]
                assert "search_knowledge" not in schema["properties"]["decision"]["enum"]
            result = {"decision": "clarification", "text": bad if len(calls) == 1 else good}
        else:
            assert schema["title"] == "DialogueReview"
            assert "grounded" not in schema["properties"]["verdict"]["enum"]
            assert "documents" not in wire and "memory" not in wire
            assert wire["draft"] == (bad if len(calls) == 2 else good)
            result = {"verdict": verdict if len(calls) == 2 else "neutral_question"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    knowledge = Sources()
    with caplog.at_level("INFO", logger="ai-support"):
        turn = run_agent("Не могу зайти в программу", {}, {}, OpenWebUILLM(config, httpx.MockTransport(handle)),
                         knowledge, config)
    assert not knowledge.searches and not knowledge.reads
    assert turn.blocks == [(good, None)] and len(calls) == 4
    assert bad not in str([getattr(r, "fields", {}) for r in caplog.records])


def test_second_document_evicts_first_without_authorizing_invisible_steps():
    from app.services.llm.context_budget import ContextBudgetExceeded

    older, newer = approved(file_id="older"), approved(file_id="newer")

    class Multi(Agent):
        def agent_action(self, payload):
            if sum(row.get("tool") == "read_instruction" for row in payload["tool_results"]) > 1:
                raise ContextBudgetExceeded("ContextBudget")
            return super().agent_action(payload)

    agent = Multi({"action": "search_knowledge", "query": "связь"}, read(older), read(newer), answer(older),
                  {"action": "reply", "kind": "clarification", "blocks": [{"text": "Где пропала связь?"}]})
    turn = run_agent("Нет связи", {}, {}, agent, Sources([older, newer]), settings(talk_prompt_mode="local"))
    assert agent.payloads[-1]["reply_repair"]["error_code"] == "UnreadReference"
    assert not turn.agent_documents


def test_dialogue_review_never_releases_an_unchecked_draft():
    config = settings(openwebui_num_ctx=16384, openwebui_api_key="test", talk_prompt_mode="local")
    attempts = []

    def handle(request):
        schema = json.loads(request.content)["response_format"]["json_schema"]["schema"]["title"]
        if schema == "Intake":
            result = {"decision": "clarification", "text": "Какой у вас пароль?"}
        else:
            assert schema == "DialogueReview"
            attempts.append(schema)
            result = {"verdict": "grounded" if len(attempts) == 1 else "unsafe_request"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    turn = run_agent("Не могу войти", {}, {}, OpenWebUILLM(config, httpx.MockTransport(handle)), Sources(), config)
    assert len(attempts) == 3 and turn.action == "REPLY"
    assert "пароль" not in str(turn.blocks)


def test_local_mode_requires_search_before_reporting_missing_instructions():
    knowledge = Sources()
    knowledge.prefetch_candidates = knowledge.search_candidates
    model = Agent({"action": "reply", "kind": "no_knowledge", "blocks": [{"text": "Нет инструкции."}]},
                  {"action": "reply", "kind": "clarification", "blocks": [{"text": "Что видно на экране?"}]})
    turn = run_agent("Мне нужно настроить почту на компьютере", {}, {}, model, knowledge,
                     settings(talk_prompt_mode="local"))
    assert model.payloads[1]["tool_results"][-1]["error"] == "SearchKnowledgeBeforeNoKnowledge"
    assert turn.blocks == [("Что видно на экране?", None)]


def test_local_mode_keeps_ambiguous_task_boundary():
    model = Agent({"action": "search_knowledge", "query": "old issue"},
                  {"action": "reply", "kind": "clarification", "blocks": [{"text": "Это про почту?"}]})
    model.classify_task_relation = lambda *args: "unclear"
    knowledge = Sources()
    flow = {"agent": {"memory": {"goal": "Настроить почту"}}}
    turn = run_agent("А здесь?", flow, {}, model, knowledge, settings(talk_prompt_mode="local"))
    assert not knowledge.searches and model.payloads[0]["context"]["task_relation"] == "unclear"
    assert turn.blocks == [("Это про почту?", None)]


def test_mail_setup_from_talk_after_user_says_they_do_not_know(talk):
    talk.settings.talk_dialogue_mode = "agent"
    talk.settings.openwebui_num_ctx = 16384
    knowledge = Sources()
    knowledge.prefetch_candidates = knowledge.search_candidates
    for number, (question, expected) in enumerate([
        ("Мне нужно настроить почту на компьютере", "браузер"),
        ("Я не разбираюсь в компьютерах", "строка с адресом"),
    ], 1):
        talk.incoming(question, number)
        assert talk.process(knowledge, Agent())
        assert expected in assistants(talk.snapshot())[-1][0]
    assert not knowledge.searches and not knowledge.reads
    talk.incoming("У меня Outlook", 3)
    model = Agent({"action": "reply", "kind": "clarification", "blocks": [{"text": "Что видно?"}]})
    assert talk.process(knowledge, model)
    assert "почту" in knowledge.searches[0] and "Outlook" in knowledge.searches[0]
    assert talk.snapshot()["flow"]["agent"]["card"]["mail_client"]["value"] == "Outlook"


def test_mail_setup_asks_before_search_and_carries_goal_to_short_answer():
    knowledge = Sources()
    knowledge.prefetch_candidates = knowledge.search_candidates
    first = run_agent("Мне нужно настроить почту на компьютере", {}, {}, Agent(), knowledge, settings())
    assert not knowledge.searches and not knowledge.reads
    assert "браузер" in first.blocks[0][0] and "программ" in first.blocks[0][0]
    follow = Agent({"action": "reply", "kind": "clarification", "blocks": [{"text": "Что видно?"}]})
    run_agent("Outlook", first.flow, {}, follow, knowledge, settings())
    assert "почту" in knowledge.searches[0] and "Outlook" in knowledge.searches[0]
    assert follow.payloads[0]["context"]["task_card"]["mail_client"]["value"] == "Outlook"


def test_16k_window_compacts_search_metadata_and_preserves_document_and_review():
    doc = approved()
    knowledge = Sources([doc])
    knowledge.prefetch_candidates = lambda _: {"candidates": [
        {**doc.document["source"], "title": "Настройка", "description": "Аннотация " * 3000}],
        "other_titles": {"secondary": "Другие документы " * 400}, "search_degraded": False}
    sent = []

    def handle(request):
        body = json.loads(request.content)
        wire = json.loads(body["messages"][-1]["content"])
        sent.append(wire)
        if "proposed" in wire:
            assert wire["documents"][0]["content"] == doc.document["content"]
            result = {"blocks": [{"index": 0, "verdict": "grounded"}]}
        else:
            assert "Аннотация" not in str(wire)
            assert wire["tool_results"][-1]["result"]["complete"]
            result = answer(doc)
            result["blocks"][0]["references"][0]["file_id"] = "doc1"
            result["blocks"][0]["images"][0]["file_id"] = "doc1"
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    config = settings(openwebui_num_ctx=16384, openwebui_api_key="test")
    turn = run_agent("Как выбрать панель?", {}, {}, OpenWebUILLM(config, httpx.MockTransport(handle)),
                     knowledge, config)
    assert turn.action == "AGENT_REPLY" and len(sent) == 2


def test_deferred_prefetch_cannot_authorize_invisible_document():
    from app.services.llm.context_budget import ContextBudgetExceeded

    doc = approved()
    knowledge = Sources([doc])
    knowledge.prefetch_candidates = lambda _: {"candidates": [doc.document["source"]], "search_degraded": False}

    class TooLarge(Agent):
        def agent_action(self, payload):
            if not self.payloads and any(row["tool"] == "read_instruction" for row in payload["tool_results"]):
                raise ContextBudgetExceeded("ContextBudget")
            return super().agent_action(payload)

    model = TooLarge(answer(doc), read(doc), answer(doc))
    turn = run_agent("Как выбрать панель?", {}, {}, model, knowledge, settings())
    assert len(model.payloads) == 3
    assert model.payloads[1]["tool_results"][-1]["error"] == "ReadFullInstructionBeforeReply"
    assert turn.agent_documents == [doc]
