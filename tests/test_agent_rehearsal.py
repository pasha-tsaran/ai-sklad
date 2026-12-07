import sys
from types import SimpleNamespace

from app.core.config import Settings
from app.services.chat.turn_budget import remaining_seconds
from scripts import check_agent_dialogue as script


def test_profile_only_knowledge_and_per_turn_budget_match_runtime(monkeypatch, capsys):
    base = Settings(_env_file=None, llm_backend="openwebui", knowledge_backend="openwebui",
                    openwebui_api_key="test", openwebui_sync_profile=True, openwebui_knowledge_ids=[])
    profiles, seen = [], []

    def profile(config):
        profiles.append(config)
        return config.model_copy(update={"openwebui_knowledge_ids": ["approved"],
                                         "openwebui_model": f"model-{len(profiles)}"})

    monkeypatch.setattr(script, "Settings", lambda: base)
    monkeypatch.setattr("app.services.llm.profile.profile_settings", profile)
    monkeypatch.setattr(script, "OpenWebUILLM", lambda config: config.openwebui_model)
    monkeypatch.setattr(script, "TalkKnowledge", lambda config: config.openwebui_knowledge_ids)
    monkeypatch.setattr(sys, "argv", ["check", "--turn", "Почта", "--turn", "Продолжить"])

    def run(message, flow, context, model, knowledge, config):
        seen.append((model, knowledge, remaining_seconds()))
        return SimpleNamespace(flow={}, blocks=[("Уточнение", None)], block_sources=None, action="AGENT_REPLY")

    monkeypatch.setattr(script, "run_agent", run)
    script.main()
    assert len(profiles) == 2
    assert [row[0] for row in seen] == ["model-1", "model-2"]
    assert all(row[1] == ["approved"] and 0 < row[2] <= base.talk_turn_budget_seconds for row in seen)
    assert remaining_seconds() is None
    assert capsys.readouterr().out.count('"delivered": false') == 2
