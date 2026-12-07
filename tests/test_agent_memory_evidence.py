import copy

from app.services.chat.agent_dialogue import _reply, run_agent
from app.services.llm.support_agent import AgentAction
from tests.test_agent_dialogue import Agent, Sources, settings


def clarify(facts):
    return {"action": "reply", "kind": "clarification", "blocks": [{"text": "Что написано на экране?"}],
            "memory": {"goal": "Настроить почту", "facts": facts}}


def accept(_):
    return {"blocks": [{"index": 0, "verdict": "nontechnical"}]}


def test_invented_user_facts_are_not_saved():
    turn = _reply(AgentAction.model_validate(clarify(["Пользователь подтвердил Outlook 2021 на Windows 11"])),
                  "Настроить почту на ПК", {}, {}, {}, Sources(), reviewer=accept)
    assert turn.flow["agent"]["memory"]["facts"] == []


def test_fact_selection_preserves_entire_user_statement_including_negation():
    turn = _reply(AgentAction.model_validate(clarify(["Outlook"])),
                  "У меня не Outlook, почта открывается в браузере.", {}, {}, {}, Sources(), reviewer=accept)
    assert turn.flow["agent"]["memory"]["facts"] == ["У меня не Outlook, почта открывается в браузере."]


def test_legacy_unproven_facts_are_not_sent_to_generator():
    flow = {"agent": {"memory": {"goal": "Почта", "facts": ["Подтверждена Windows 11"]}}}
    original = copy.deepcopy(flow)
    agent = Agent(clarify([]))
    run_agent("Помогите", flow, {}, agent, Sources(), settings())
    assert agent.payloads[0]["memory"]["facts"] == []
    assert flow == original


def test_assistant_history_cannot_authorize_fact():
    agent = Agent(clarify(["Windows 11"]))
    turn = run_agent("Помогите", {}, {"short_term": {"messages": [
        {"role": "assistant", "content": "У вас Windows 11"}]}}, agent, Sources(), settings())
    assert turn.flow["agent"]["memory"]["facts"] == []


def test_verified_statement_survives_history_window_and_correction_replaces_it():
    first = _reply(AgentAction.model_validate(clarify(["Outlook"])),
                   "У меня Outlook.", {}, {}, {}, Sources(), reviewer=accept)
    second = _reply(AgentAction(action="reply", kind="clarification", blocks=[{"text": "Что видно?"}]),
                    "Не знаю", first.flow, first.flow["agent"]["memory"], {}, Sources(), reviewer=accept)
    assert second.flow["agent"]["memory"]["facts"] == ["У меня Outlook."]
    corrected = _reply(AgentAction.model_validate(clarify(["браузере"])),
                       "Ошибся: почта в браузере.", second.flow, {}, {}, Sources(), reviewer=accept)
    assert corrected.flow["agent"]["memory"]["facts"] == ["Ошибся: почта в браузере."]


def test_new_task_does_not_import_previous_user_facts():
    action = clarify(["Outlook"])
    action["new_task"] = True
    turn = _reply(AgentAction.model_validate(action), "Теперь настроить принтер", {}, {}, {}, Sources(),
                  reviewer=accept, review_context={"context": {"short_term": {"messages": [
                      {"role": "user", "content": "У меня Outlook"}]}}})
    assert turn.flow["agent"]["memory"]["facts"] == []
