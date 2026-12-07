import json

import httpx

from app.services.chat.agent_dialogue import run_agent
from app.services.llm.openwebui import OpenWebUILLM
from tests.test_agent_dialogue import Agent, Sources, answer, approved, read, settings
from tests.test_talk_dialogue import assistants, talk as talk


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
