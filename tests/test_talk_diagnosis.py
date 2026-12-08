"""Exercise the same applicability gate for unrelated support topics."""
import pytest

from app.services.chat.agent_dialogue import run_agent
from tests.test_agent_dialogue import Agent, Sources, answer, approved, read, settings
from tests.test_talk_dialogue import talk as talk


def ask(text):
    return {"action": "reply", "kind": "clarification", "blocks": [{"text": text}]}


class Reviewer(Agent):
    def __init__(self, decision, *actions):
        super().__init__(*actions)
        self.decision = decision

    def review_agent_reply(self, payload):
        verdict = super().review_agent_reply(payload)
        if payload["documents"]:
            verdict.update(self.decision)
        return verdict


def run(message, model, flow=None, context=None):
    return run_agent(message, flow or {}, context or {}, model, Sources(), settings(talk_prompt_mode="local"))


@pytest.mark.parametrize("message,product,question", [
    ("Надо настроить почту", "Outlook", "Где хотите открывать письма?"),
    ("Не печатает", "Bluetooth", "С какого устройства печатаете?"),
    ("Не запускается программа", "Архиватор", "Как подписан значок?"),
    ("Нет связи", "Wi-Fi", "Где пропала связь?"),
])
def test_wrong_branch_never_delivers_steps_or_images(message, product, question):
    doc = approved()
    model = Reviewer({"applicability": "confirmed", "user_quotes": [product]},
                     {"action": "search_knowledge", "query": product}, read(doc),
                     answer(doc, text="Откройте " + product), ask(question))
    context = {"short_term": {"messages": [{"role": "assistant", "content": product, "sequence": 1}]}}
    turn = run(message, model, context=context)
    assert turn.blocks == [(question, None)] and not turn.agent_documents
    assert model.payloads[-1]["reply_repair"]["error_code"] == "ClarifyBeforeInstruction"
    assert model.payloads[-1]["reply_repair"]["blocks"] == []
    assert not any(row.get("result") for row in model.payloads[-1]["tool_results"])
    assert turn.flow["agent"]["memory"]["goal"] == message


@pytest.mark.parametrize("decision", [
    {"applicability": "unclear", "user_quotes": []},
    {"applicability": "confirmed", "user_quotes": []},
    {"applicability": "confirmed", "user_quotes": ["Outlook"]},
])
def test_missing_or_expired_condition_cannot_be_used(decision):
    doc = approved()
    model = Reviewer(decision, {"action": "search_knowledge", "query": "почта"}, read(doc),
                     answer(doc), ask("Как открываете почту?"))
    history = [{"role": "user", "sequence": 1, "content": "Outlook", "stale": True}]
    turn = run("Настройте почту", model, {"agent": {"start_sequence": 1}}, {"short_term": {"messages": history}})
    assert not turn.agent_documents and turn.blocks == [("Как открываете почту?", None)]


@pytest.mark.parametrize("decision", [
    {"applicability": "confirmed", "user_quotes": ["У меня Outlook"]},
    {"applicability": "common", "user_quotes": []},
])
def test_clear_or_common_steps_do_not_need_another_question(decision):
    doc = approved()
    model = Reviewer(decision, {"action": "search_knowledge", "query": "почта"}, read(doc), answer(doc))
    turn = run("У меня Outlook", model)
    assert turn.agent_documents and len(model.payloads) == 3


def test_repeated_questions_are_repaired_and_then_limited():
    first = run("Не работает приложение", Agent(ask("Как называется программа?")))
    model = Agent(ask("Как называется программа?"), ask("Что написано рядом со значком?"))
    second = run("Не знаю", model, first.flow)
    assert second.blocks == [("Что написано рядом со значком?", None)]
    third = run("Не вижу", Agent(ask("Как выглядит значок?")), second.flow)
    offer = {"action": "reply", "kind": "conversation", "blocks": [{"text": "Могу предложить помощь специалиста."}]}
    last = run("Не знаю", Agent(ask("Что ещё видите?"), offer), third.flow)
    assert last.blocks == [(offer["blocks"][0]["text"], None)]
    assert last.action == "AGENT_REPLY"


def test_cannot_turn_negation_into_a_positive_quote():
    doc = approved()
    model = Reviewer({"applicability": "confirmed", "user_quotes": ["Кабель"]},
                     {"action": "search_knowledge", "query": "подключение"}, read(doc), answer(doc),
                     ask("Как подключено устройство?"))
    turn = run("Это не кабель", model)
    assert not turn.agent_documents
    assert model.payloads[-1]["reply_repair"]["error_code"] == "ClarifyBeforeInstruction"


def test_new_request_cannot_reuse_evidence_or_question_limit():
    doc = approved()
    model = Reviewer({"applicability": "confirmed", "user_quotes": ["По кабелю"]},
                     {"action": "search_knowledge", "query": "связь"}, read(doc), answer(doc),
                     ask("Как подключено устройство?"))
    flow = {"agent": {"start_sequence": 1, "clarifications": ["a", "b", "c"]}}
    history = [{"role": "user", "sequence": 1, "content": "По кабелю"}]
    turn = run("Новый вопрос. Пропала связь", model, flow, {"short_term": {"messages": history}})
    assert not turn.agent_documents and len(turn.flow["agent"]["clarifications"]) == 1
    assert not model.payloads[0]["context"]["pause_questions"]
    assert model.payloads[0]["context"]["stalled_turns"] == 0


@pytest.mark.parametrize("rating,positive", [("Не помогло", False), ("Ответ понравился", True)])
def test_votes_match_original_problem_and_followup_together(talk, rating, positive):
    from app.services.chat.talk_feedback import learned_feedback, question_key, source_key

    talk.settings.talk_dialogue_mode = "agent"
    talk.settings.talk_prompt_mode = "local"
    doc = approved()
    knowledge = Sources([doc])
    goal = "Как подключить устройство?"
    talk.incoming(goal)
    assert talk.process(knowledge, Agent(ask("Какое подключение используете?")))
    talk.incoming("По кабелю", 2)
    model = Reviewer({"applicability": "confirmed", "user_quotes": [goal, "По кабелю"]},
                     {"action": "search_knowledge", "query": "кабель"}, read(doc), answer(doc))
    assert talk.process(knowledge, model)
    talk.incoming(rating, 3)
    assert talk.process(knowledge, Agent(ask("На каком этапе возникла трудность?")) if not positive else Agent())
    with talk.env.factory() as session:
        def votes(problem, followup):
            return learned_feedback(session, talk.account_id, followup, previous=question_key(problem))
        assert not votes("Другая задача", "По кабелю")
        assert not votes(goal, "Без проводов")
        assert not learned_feedback(session, talk.account_id, "По кабелю")
        assert votes(goal, "По кабелю") == {
            source_key(doc.document["source"]): {"helpful": int(positive), "unhelpful": int(not positive)}}
