import json

import httpx
import pytest
from sqlalchemy import select

from app.models import IncidentMemory
from app.services.chat.memory import load_context
from app.services.llm.openwebui import OpenWebUILLM
from tests.test_agent_dialogue import settings
from tests.test_memory import incident_for, message_for


def test_no_empty_or_unchanged_checkpoints(env):
    with env.factory() as session, session.begin():
        incident = incident_for(session)
        config = settings(memory_max_messages=4)
        load_context(session, incident, config)
        assert session.scalar(select(IncidentMemory)) is None
        for i in range(1, 20):
            message_for(session, incident, i, f"Шаг {i}")
        load_context(session, incident, config)
        check = session.scalar(select(IncidentMemory))
        when = check.updated_at
        load_context(session, incident, config)
        assert check.updated_at == when


def test_budget_protects_current_turn_and_documents():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    model = OpenWebUILLM(settings(openwebui_num_ctx=8192), httpx.MockTransport(handler))
    payload = {"message": "Последний вопрос", "context": {"short_term": {"messages": [
        {"role": "user", "content": "устарело " * 5000},
        {"role": "assistant", "content": "Какая программа?"}]}},
        "tool_results": [{"result": {"content": "Важное предупреждение"}}]}
    messages = [{"role": "system", "content": "Правила"}, {"role": "user", "content": json.dumps(payload)}]
    model._request(messages, selection_schema={"title": "AgentAction"}, max_output_tokens=4096, talk_agent=True)
    sent = json.loads(seen[0]["messages"][1]["content"])
    assert len(sent["context"]["short_term"]["messages"]) == 1
    assert sent["message"] == payload["message"] and sent["tool_results"] == payload["tool_results"]
    assert len(json.loads(messages[1]["content"])["context"]["short_term"]["messages"]) == 2
    messages[0]["content"] = "правило " * 6000
    with pytest.raises(ValueError, match="ContextBudget"):
        model._request(messages, selection_schema={"title": "AgentAction"}, max_output_tokens=4096, talk_agent=True)
    assert len(seen) == 1
