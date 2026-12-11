from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.services.chat.local_v2 import Plan, advance, catalogue, classify, visible_title


def test_engine_is_opt_in():
    assert Settings(_env_file=None).talk_dialogue_engine == "local_v1"
    with pytest.raises(ValueError):
        Settings(_env_file=None, talk_dialogue_engine="local_v2", talk_prompt_mode="profile")


def test_no_false_reset_and_no_cross_task_leak():
    saved = {"case": {"reports": ["нет сигнала"], "asked": ["symptom"]}}
    plan = Plan(link="uncertain", intent="detail", query="монитор")
    state = advance(saved, "системный блок шумит", plan, reset=False)
    assert state["reports"] == ["нет сигнала", "системный блок шумит"]
    assert advance(saved, "другая задача", plan, reset=True)["reports"] == ["другая задача"]
    assert saved["case"]["reports"] == ["нет сигнала"]


def test_bounded_reports_and_no_secrets():
    plan = Plan(link="related", intent="detail", query="")
    saved = {}
    for i in range(20):
        saved = {"case": advance(saved, f"наблюдение {i}", plan, reset=False)}
    state = advance(saved, "пароль: abcdef", plan, reset=False)
    assert len(state["reports"]) <= 8
    assert "abcdef" not in str(state)


def test_catalogue_never_publishes_restricted_or_malformed_titles():
    for title in ["ИТ_12_Сброс.docx", "СПРАВОЧНИК_12_телефоны.docx",
                  "https://example.com/file.docx", "a@b.com.docx", "file\ntext.docx"]:
        assert not visible_title(title)
    assert visible_title("03_Работа с таблицами.docx") == "Работа с таблицами"
    knowledge = SimpleNamespace(catalogue_titles=lambda: ["03_Работа с таблицами.docx", "ИТ_12_Сброс.docx"])
    assert catalogue(knowledge, "таблицы") == ["Работа с таблицами"]


def test_intent_is_not_a_boundary_without_independent_goal():
    plan = Plan(link="independent", intent="catalogue", query="инструкции")
    assert not classify(plan)
    assert classify(Plan(link="independent", intent="request", query="другая цель"))


def test_discovery_does_not_confirm_equipment_or_permit_two_questions():
    from app.services.chat.local_v2 import repeated_or_complex

    state = {"choices": [{"title": "01_Alpha Beta.docx"}],
             "case": {"reports": ["Помогите подключиться"], "questions": [], "asked": [], "intent": "request"}}

    def rejected(question):
        return repeated_or_complex(SimpleNamespace(blocks=[SimpleNamespace(text=question)]), state)

    assert rejected("Какая у вас модель Alpha?")
    assert rejected("Когда вы подключались и что произошло?")
    assert rejected("У вас Alpha или Gamma?")
    assert not rejected("У вас Alpha или Beta?")
    state["case"]["reports"].append("У меня Alpha")
    assert not rejected("Какая у вас модель Alpha?")


def test_title_match_requires_unique_specific_user_words():
    from app.services.chat.local_v2 import specific_title

    first = {"title": "01_Пропала синхронизация папок проекта.docx"}
    another = {"title": "02_Пропала синхронизация папок проекта.docx"}
    hidden = {"title": "ИТ_03_Пропала синхронизация папок проекта.docx"}
    reports = ["В проекте пропала синхронизация папок"]
    assert specific_title([hidden, first], reports) == first
    assert specific_title([first, another], reports) is None
    assert specific_title([first], ["Пропала синхронизация"]) is None


def test_difficulty_needs_a_different_observation():
    from app.services.chat.local_v2 import repeated_or_complex

    state = {"choices": [], "case": {"reports": ["Не знаю"], "intent": "difficulty",
             "asked": ["appearance"], "questions": ["Что именно вы видите на экране?"]}}
    action = SimpleNamespace(blocks=[SimpleNamespace(text="Что именно вы видели на экране перед сбоем?")])
    assert repeated_or_complex(action, state)
    action.blocks[0].text = "У вас раньше получалось это сделать?"
    assert not repeated_or_complex(action, state)
    state["case"]["questions"] = ["Что именно стало мелким?"]
    action.blocks[0].text = "Мелкими стали буквы или значки?"
    assert not repeated_or_complex(action, state)
