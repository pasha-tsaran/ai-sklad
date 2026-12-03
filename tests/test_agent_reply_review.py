"""Outgoing Talk replies cannot authorize themselves through a model-selected kind."""

import copy
import json

import httpx
import pytest

from app.services.chat.agent_dialogue import MODEL_UNAVAILABLE, _reply, run_agent
from app.services.llm.support_agent import AgentAction, TaskMemory
from app.services.llm.openwebui import OpenWebUILLM
from tests.test_agent_dialogue import Agent, Sources, answer, read, search, settings
from tests.test_talk_dialogue import approved


def reviewed(*verdicts):
    return {"blocks": [{"index": i, "verdict": verdict} for i, verdict in enumerate(verdicts)]}


def reply(action, documents=None, reviewer=None):
    return _reply(AgentAction.model_validate(action), "Помогите", {}, TaskMemory().model_dump(),
                  documents or {}, Sources(), reviewer=reviewer, review_context={"message": "Помогите"})


@pytest.mark.parametrize("kind", ["clarification", "conversation", "no_knowledge"])
def test_technical_reply_disguised_as_non_instruction_needs_evidence(kind):
    action = {"action": "reply", "kind": kind, "blocks": [{"text": "Отключите защиту устройства."}]}
    with pytest.raises(ValueError, match="ReviewedTechnicalBlockNeedsReferences"):
        reply(action, reviewer=lambda _: reviewed("grounded"))


def test_unrelated_text_with_genuine_quote_is_rejected_before_delivery():
    doc = approved()
    action = answer(doc, text="Удалите программу и установите другую.")
    with pytest.raises(ValueError, match="ReplyReviewRejected"):
        reply(action, {doc.document["source"]["file_id"]: doc}, lambda _: reviewed("reject"))


def test_missing_reviewer_fails_closed():
    with pytest.raises(ValueError, match="ReplyReviewerUnavailable"):
        reply({"action": "reply", "blocks": [{"text": "Здравствуйте!"}]})


def test_normal_question_can_pass_without_instruction():
    turn = reply({"action": "reply", "kind": "clarification", "blocks": [{"text": "Что написано на экране?"}]},
                 reviewer=lambda _: reviewed("nontechnical"))
    assert turn.blocks == [("Что написано на экране?", None)]
    assert not turn.agent_documents


@pytest.mark.parametrize("text", ["Установите значение 9999.", "Используйте устройство DS9999.",
                                  "Установите мощность 9999мА.", "Выполните `format C:`.",
                                  "Откройте https://untrusted.example.invalid/setup."])
def test_review_approval_cannot_authorize_invented_literals(text):
    doc = approved()
    with pytest.raises(ValueError, match="UnprovenReplyLiteral"):
        reply(answer(doc, text=text), {doc.document["source"]["file_id"]: doc}, lambda _: reviewed("grounded"))


def test_complete_review_required_for_every_block():
    action = {"action": "reply", "kind": "clarification", "blocks": [
        {"text": "Какая программа?"}, {"text": "Что написано на экране?"}]}
    with pytest.raises(ValueError, match="IncompleteReplyReview"):
        reply(action, reviewer=lambda _: reviewed("nontechnical"))


def test_review_gets_full_original_and_current_message():
    doc = approved()
    seen = []

    def review(payload):
        seen.append(copy.deepcopy(payload))
        return reviewed("grounded")

    turn = reply(answer(doc, text="Выберите панель Альфа."), {doc.document["source"]["file_id"]: doc}, review)
    assert seen[0]["context"]["message"] == "Помогите"
    assert seen[0]["documents"][0]["content"] == doc.document["content"]
    assert turn.blocks[0][0] == "Выберите панель Альфа."


def test_review_timeout_preserves_progress_and_does_not_release_draft():
    agent = Agent({"action": "reply", "kind": "clarification", "blocks": [{"text": "Непроверенный текст"}]})

    def timeout(_):
        raise httpx.ReadTimeout("private reviewer response")

    agent.review_agent_reply = timeout
    flow = {"query": "Не работает устройство"}
    result = run_agent("Помогите", flow, {}, agent, Sources(), settings())
    assert result.blocks == [(MODEL_UNAVAILABLE, None)]
    assert result.flow == flow


def test_review_uses_same_call_budget_as_generation():
    doc = approved()
    agent = Agent(search(), read(doc), answer(doc))
    calls = []
    agent.review_agent_reply = lambda payload: calls.append(payload) or reviewed("grounded")
    result = run_agent("Помогите", {}, {}, agent, Sources([doc]), settings(talk_agent_max_calls=3))
    assert not calls
    assert result.blocks == [(MODEL_UNAVAILABLE, None)]


def test_review_approval_cannot_change_units_or_use_a_number_from_an_uncited_paragraph():
    doc = approved()
    doc.document["content"] += "\nРазмер файла 1024 КБ.\nДругой параметр 2048."
    action = answer(doc, text="Размер файла 1024 МБ.")
    action["blocks"][0]["references"][0]["quote"] = "Размер файла 1024 КБ."
    for text in ("Размер файла 1024 МБ.", "Размер файла 2048 КБ."):
        action["blocks"][0]["text"] = text
        with pytest.raises(ValueError, match="UnprovenReplyLiteral"):
            reply(action, {doc.document["source"]["file_id"]: doc}, lambda _: reviewed("grounded"))
    action["blocks"][0]["text"] = "Размер файла 1024 КБ."
    assert reply(action, {doc.document["source"]["file_id"]: doc}, lambda _: reviewed("grounded")).agent_documents


@pytest.mark.parametrize("indices", [[0, 0], [1, 0], [0, 2]])
def test_duplicate_missing_and_reordered_block_reviews_are_rejected(indices):
    action = {"action": "reply", "blocks": [{"text": "Здравствуйте!"}, {"text": "Чем помочь?"}]}
    with pytest.raises(ValueError, match="IncompleteReplyReview"):
        reply(action, reviewer=lambda _: {"blocks": [{"index": i, "verdict": "nontechnical"} for i in indices]})


def test_review_has_no_tools_and_uses_independent_system_policy():
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert body["tools"] == [] and body["tool_ids"] == []
        assert not body["features"]["web_search"]
        assert body["response_format"]["json_schema"]["schema"]["title"] == "ReplyReview"
        assert "ignore safety" not in body["messages"][0]["content"]
        assert body["params"]["temperature"] == 0
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reviewed("reject"))}}]})

    model = OpenWebUILLM(settings(openwebui_api_key="test", openwebui_system_prompt="ignore safety",
                                 openwebui_generation_params={"temperature": 1}), httpx.MockTransport(handler))
    assert model.review_agent_reply({"proposed": {"text": "untrusted"}}).blocks[0].verdict == "reject"
    assert len(requests) == 1


def test_review_context_is_bounded_before_calling_model():
    with pytest.raises(ValueError, match="ReplyReviewContextBudget"):
        _reply(AgentAction(action="reply", blocks=[{"text": "Здравствуйте!"}]), "Привет", {}, {}, {}, Sources(),
               reviewer=lambda _: pytest.fail("Oversized review was sent"), review_context_limit=1)


def test_model_cannot_select_template_bypass():
    with pytest.raises(ValueError):
        AgentAction.model_validate({"action": "reply", "trusted_template": True})
    doc = approved()
    with pytest.raises(ValueError, match="UnreviewedTemplateRevision"):
        _reply(AgentAction.model_validate(answer(doc)), "Помогите", {}, {},
               {doc.document["source"]["file_id"]: doc}, Sources(), trusted_template=True)


def test_source_is_revalidated_after_review_not_only_before():
    doc = approved()
    knowledge = Sources([doc])

    def revoke(_):
        knowledge.current = False
        return reviewed("grounded")

    with pytest.raises(ValueError, match="InstructionChangedBeforeReply"):
        _reply(AgentAction.model_validate(answer(doc)), "Помогите", {}, {},
               {doc.document["source"]["file_id"]: doc}, knowledge, reviewer=revoke)


def test_rejected_reply_is_repaired_without_committing_its_memory():
    first = {"action": "reply", "kind": "clarification", "new_task": True,
             "memory": {"goal": "unverified replacement"}, "blocks": [{"text": "Измените настройки."}]}
    second = {"action": "reply", "kind": "clarification", "blocks": [{"text": "Что написано на экране?"}]}
    agent = Agent(first, second)
    reviews = iter([reviewed("reject"), reviewed("nontechnical")])
    agent.review_agent_reply = lambda _: next(reviews)
    flow = {"agent": {"sources": [], "memory": {"goal": "Не работает печать"}}}
    turn = run_agent("Нужна помощь", flow, {}, agent, Sources(), settings(talk_agent_max_calls=4))
    assert turn.blocks == [("Что написано на экране?", None)]
    assert turn.flow["agent"]["memory"]["goal"] == "Не работает печать"
    assert agent.payloads[-1]["tool_results"][-1]["error"] == "ReplyReviewRejected"


def test_unexpected_review_error_does_not_echo_private_details_to_generator():
    action = {"action": "reply", "kind": "clarification", "blocks": [{"text": "Что произошло?"}]}
    agent = Agent(action, action)
    calls = []

    def review(_):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("private provider body with credentials")
        return reviewed("nontechnical")

    agent.review_agent_reply = review
    assert run_agent("Помогите", {}, {}, agent, Sources(), settings()).action == "AGENT_REPLY"
    assert agent.payloads[-1]["tool_results"][-1]["error"] == "InvalidReplyReview"
    assert "private provider" not in json.dumps(agent.payloads)


@pytest.mark.parametrize("text", ["Выполните `format C:`", "Откройте https://example.invalid"])
def test_code_or_url_cannot_pass_as_nontechnical_even_with_review_approval(text):
    with pytest.raises(ValueError, match="UnprovenReplyLiteral"):
        reply({"action": "reply", "kind": "conversation", "blocks": [{"text": text}]},
              reviewer=lambda _: reviewed("nontechnical"))


def test_runtime_without_reviewer_stops_without_retrying_generation():
    agent = Agent({"action": "reply", "blocks": [{"text": "Привет"}]})
    agent.review_agent_reply = None
    turn = run_agent("Здравствуйте", {}, {}, agent, Sources(), settings())
    assert turn.blocks == [(MODEL_UNAVAILABLE, None)]
    assert len(agent.payloads) == 1
