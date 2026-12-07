import json

from app.services.chat.agent_dialogue import run_agent
from tests.test_agent_dialogue import Agent, Sources, settings
from tests.test_talk_dialogue import talk as talk


def ask(message, flow, goal, facts=(), history=(), relation="current"):
    agent = Agent({"action": "reply", "kind": "clarification", "blocks": [{"text": "Что видно?"}],
                   "memory": {"goal": goal, "facts": list(facts)}})
    agent.classify_task_relation = lambda *_: relation
    turn = run_agent(message, flow, {"short_term": {"messages": list(history)}}, agent, Sources(), settings())
    return turn.flow, agent.payloads[0]


def test_correction_survives_stale_model_and_restart():
    flow, _ = ask("У меня Windows 11", {}, "Почта", ["Windows 11"])
    history = [{"sequence": 1, "role": "user", "content": "У меня Windows 11"}]
    flow, payload = ask("Ошибся, у меня Windows 10", json.loads(json.dumps(flow)), "Почта",
                        ["Windows 11"], history)
    assert "Windows 11" not in json.dumps(payload, ensure_ascii=False)
    assert flow["agent"]["card"]["os"]["value"] == "Windows 10"
    assert flow["agent"]["card"]["os"]["sequence"] == 2
    assert "Windows 11" not in str(flow["agent"]["memory"])
    _, payload = ask("Не знаю", flow, "Почта", history=history)
    assert "Windows 11" not in json.dumps(payload, ensure_ascii=False)


def test_topic_return_restores_only_selected_card():
    first, _ = ask("Настроить почту на Windows 10", {}, "Настроить почту", ["Windows 10"])
    second, payload = ask("Теперь не печатает принтер", first, "Принтер", relation="new")
    assert "Windows 10" not in str(payload)
    restored, payload = ask("Вернёмся к почте", json.loads(json.dumps(second)), "Настроить почту")
    assert "Windows 10" in str(payload)
    assert "Принтер" not in str(payload)
    assert restored["agent"]["card"]["os"]["value"] == "Windows 10"


def test_old_topic_cannot_reauthorize_stale_fact():
    flow = {"agent": {"start_sequence": 8, "memory": {"goal": "Печать", "facts": ["Outlook"]}}}
    _, payload = ask("Дальше", flow, "Печать", history=[
        {"sequence": 5, "role": "user", "content": "У меня Outlook"}])
    assert "Outlook" not in str(payload)


def test_negated_and_ambiguous_versions_do_not_confirm_os():
    for message in ("У меня не Windows 10", "Windows 10 или Windows 11?", "У меня Windows 10?"):
        flow, _ = ask(message, {}, "Почта")
        assert flow["agent"].get("card", {}).get("os", {}).get("status") != "confirmed"


def test_long_dialogue_explicit_replacement_and_isolation():
    flow, _ = ask("У меня Windows 11", {}, "Почта")
    flow, _ = ask("У меня не Windows 11, а 10", flow, "Почта")
    for n in range(40):
        flow, payload = ask("Дальше", json.loads(json.dumps(flow)), "Почта",
                            history=[{"sequence": n + 4, "role": "user", "content": "Дальше"}])
        assert payload["context"]["task_card"]["os"]["value"] == "Windows 10"
    assert len(json.dumps(flow, ensure_ascii=False)) < 2000
    _, other = ask("Дальше", {}, "Почта")
    assert "task_card" not in other["context"]


def test_unclear_relation_asks_even_with_search_results():
    sources = Sources()
    sources.prefetch_candidates = sources.search_candidates
    model = Agent()
    model.classify_task_relation = lambda *_: "unclear"
    flow = {"agent": {"memory": {"goal": "Почта"}}}
    result = run_agent("А там?", flow, {}, model, sources, settings())
    assert "новая задача" in result.blocks[0][0]
    assert result.flow == flow and not model.payloads


def test_worker_keeps_topic_on_explicit_switch_without_replaying_steps(talk):
    talk.settings.talk_dialogue_mode = "agent"
    for n, (message, goal) in enumerate([
        ("Настроить почту на Windows 10", "Почта"),
        ("Новая задача, не печатает принтер", "Принтер"),
        ("Вернёмся к почте", "Почта"),
    ], 1):
        talk.incoming(message, n)
        model = Agent({"action": "reply", "kind": "clarification", "memory": {"goal": goal},
                       "blocks": [{"text": "Что сейчас видно?"}]})
        assert talk.process(Sources(), model)
        if n == 2:
            assert "Windows 10" not in str(model.payloads)
        if n == 3:
            assert "Windows 10" in str(model.payloads)
            assert "Принтер" not in str(model.payloads)
            assert not model.payloads[0]["active_sources"]
    assert talk.snapshot()["flow"]["agent"]["topic"] == "mail"
