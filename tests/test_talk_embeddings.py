import json

import httpx
import pytest

from app.services.rag.talk import TalkKnowledge
from tests.test_talk_knowledge import DOC, QUERY, provider


def configured(engine="ollama", status=200):
    knowledge, state = provider()
    original = knowledge.transport
    knowledge.settings.talk_dialogue_engine = "local_v3"
    knowledge.settings.talk_prompt_mode = "local"
    knowledge.settings.talk_ollama_embeddings = True

    def handler(request):
        if request.url.path == "/api/v1/retrieval/embedding":
            return httpx.Response(200, json={"status": True, "RAG_EMBEDDING_ENGINE": engine,
                                             "RAG_EMBEDDING_MODEL": "nomic-embed-text"})
        if request.method == "POST":
            state["query"] = json.loads(request.content)
            if status != 200:
                return httpx.Response(status)
        return original.handle_request(request)

    return TalkKnowledge(knowledge.settings, httpx.MockTransport(handler)), state


def test_verified_ollama_ranking_never_injects_provider_content():
    knowledge, state = configured()
    result = knowledge.quick_candidates(QUERY)
    assert state["query"]["hybrid"] is False
    assert result["search_method"] == "local_ollama"
    assert result["candidates"][0]["file_id"] == DOC
    assert "forged-name" not in str(result)


@pytest.mark.parametrize("engine,status,query,requested", [
    ("openai", 200, QUERY, False), ("ollama", 504, QUERY, True),
    ("ollama", 200, "пароль: секретный-текст", False),
    ("ollama", 200, "почта user@example.invalid", False),
])
def test_unavailable_or_ineligible_uses_local_candidates(engine, status, query, requested):
    knowledge, state = configured(engine, status)
    result = knowledge.quick_candidates(query)
    assert ("query" in state) is requested
    assert result["search_method"] == "local_cards"
    assert "секретный" not in str(result)


def test_legacy_and_switched_off_engines_do_not_call_embedding_service():
    knowledge, state = configured()
    knowledge.settings.talk_ollama_embeddings = False
    knowledge.quick_candidates(QUERY)
    knowledge.settings.talk_dialogue_engine = "local_v2"
    knowledge.settings.talk_ollama_embeddings = True
    knowledge.quick_candidates(QUERY)
    assert "query" not in state


def test_dense_ranking_keeps_local_leaders_and_can_rescue_a_missed_source():
    from app.services.rag.local_vectors import combine_ollama

    local = ["a", "b", "c", "d", "e"]
    assert combine_ollama(local, []) == local
    assert combine_ollama(local, ["b", "e", "a"])[:2] == ["a", "b"]
    assert combine_ollama([], ["a", "b"], {"b"}) == ["b"]
    assert set(["a", "b", "e"]) <= set(combine_ollama(local, ["e"])[:4])
    assert "foreign" not in combine_ollama(local, ["foreign"])


def test_unrelated_embedding_hits_cannot_displace_local_alternatives():
    from types import SimpleNamespace
    from app.services.rag.local_vectors import eligible_hints

    def card(terms):
        return SimpleNamespace(card={"subject_terms": terms})

    entries = {"a": card(["учет", "запис"]), "b": card(["терм", "тсд"]), "c": card(["принт"])}
    dense = ["c", "b", "a"]
    assert eligible_hints("Учётная запись на терминале", dense, entries) == ["a"]
    assert not eligible_hints("Что-то сломалось", dense, entries)


@pytest.mark.parametrize(("user", "title", "purpose", "expected"), [
    ("Хочу подключить устройство", "01_Подключение Alpha AX120.docx", "Работа с устройством", False),
    ("Как поменять картридж?", "СПРАВОЧНИК_11_Alpha AX120.docx", "Замена картриджа", False),
    ("Как поменять картридж в AX120?", "СПРАВОЧНИК_11_Alpha AX120.docx", "Замена картриджа", True),
    ("Надо печатать с терминала", "01_Мобильная печать по Wi-Fi.docx", "Печать с терминала", False),
    ("Смотрю отчёты в приложении Delta", "04_Отчёты в Delta.docx", "Просмотр отчётов", True),
    ("Подключаю два монитора", "01_Подключение.docx", "Работа с одним монитором", False),
    ("Один ноутбук и два монитора", "02_Подключение.docx", "Два монитора к одному ноутбуку", True),
    ("Изменить пароль Windows", "01_Изменение пароля Windows.docx", "Смена пароля", True),
    ("Хочу войти в рабочую программу", "01_Вход в Delta на телефоне.docx", "Рабочая программа", False),
    ("Нужен вход в Delta на ПК", "01_Вход в Delta на телефоне.docx", "Рабочая программа", False),
    ("Нужен вход в Delta на телефоне", "01_Вход в Delta на смартфоне.docx", "Рабочая программа", True),
    ("Мой монитор подключён к ноутбуку", "01_Настройка монитора.docx", "Подключение", True),
    ("Delta не открывается", "01_Вход в Delta на компьютере.docx", "Вход в Delta", False),
])
def test_user_evidence_limits_which_procedures_can_be_read(user, title, purpose, expected):
    from app.services.chat.local_v2 import supported_choice

    assert supported_choice([user], {"title": title, "purpose": purpose}) is expected


@pytest.mark.parametrize(("user", "title", "expected"), [
    ("Хочу распечатать с терминала", "Язык в терминальном сеансе", False),
    ("Не открывается бумажный лоток", "Как открыть электронный журнал", False),
    ("Вход на портал", "Первый вход на портал", True),
    ("Смена пароля", "Как поменять пароль", True),
    ("Подключаю монитор по HDMI", "Монитор через DisplayPort", False),
    ("Мой терминал не видит сеть", "Сеть на ТСД", True),
])
def test_short_query_requires_independent_evidence(user, title, expected):
    from app.services.chat.local_v2 import has_topic_evidence

    assert has_topic_evidence([user], {"title": title, "purpose": ""}) is expected


def test_draft_question_must_survive_secret_masking():
    from types import SimpleNamespace
    from app.services.chat.local_v2 import repeated_or_complex
    from app.services.chat.memory import _redact

    state = {"case": {"questions": [], "reports": [], "asked": [], "intent": "request"}, "choices": []}
    for question in ("Где меняете пароль: на сайте или за компьютером?", "Где [REDACTED]?"):
        action = SimpleNamespace(blocks=[SimpleNamespace(text=question)])
        assert repeated_or_complex(action, state)
    assert "значение" not in _redact("пароль: значение")


@pytest.mark.parametrize(("message", "ask_more"), [
    ("Как подготовить устройство к работе?", True),
    ("Нужно подключить оборудование", True),
    ("Помогите с выводом документов", True),
    ("Диагностика MX500", False),
    ("Поменяйте прошивку", False),
    ("Нужна калибровка датчиков", False),
    ("Расскажите про внутренние контакты", False),
    ("Изменить параметры для драйвера Z500", False),
])
def test_only_a_weak_implicit_service_match_needs_clarification(message, ask_more):
    from app.services.chat.local_v2 import weak_service_match

    assert weak_service_match(message) == ask_more


def test_transport_and_product_can_justify_lookup_without_a_part_number():
    from types import SimpleNamespace
    from app.services.chat.local_v2 import should_consult_catalogue

    plan = SimpleNamespace(intent="request")
    assert should_consult_catalogue("Как подключить наушники Delta по Bluetooth?", plan)
    assert not should_consult_catalogue("У меня Bluetooth", plan)


def test_list_inside_a_document_is_not_a_catalogue_request():
    from types import SimpleNamespace
    from app.services.chat.local_v2 import refine

    plan = SimpleNamespace(intent="catalogue")
    assert refine(plan, "В руководстве Alpha где список характеристик?") == "request"
    assert refine(plan, "Нужен перечень совместимых расходников Alpha") == "request"
    assert refine(plan, "Покажи список инструкций по Alpha") == "catalogue"
    assert refine(plan, "Нужен полный перечень имеющихся инструкций") == "catalogue"
    assert refine(plan, "Узнать свойства изделия по руководству") == "request"
    assert refine(plan, "Хочу узнать про оборудование") == "request"


def test_generic_action_cannot_assume_a_specialized_workflow():
    from app.services.chat.local_v2 import has_topic_evidence

    option = {"title": "01_СЭД — согласование договора.docx", "purpose": "Утвердить договор"}
    assert not has_topic_evidence(["Нужно утвердить договор"], option)
    assert has_topic_evidence(["Утвердить договор в СЭД"], option)


def test_compound_manual_with_it_boundary_keeps_proof_per_part():
    from types import SimpleNamespace
    from app.services.llm.manual import manual_action

    record = {"content": "Руководство изделия\nСтраница PDF 1\nКрепление ленты.\n"
                         "Страница PDF 2\nВставьте рулон шириной 80 мм.\nЗатем запустите утилиту сервиса.",
              "source": {"file_id": "x"}}
    payload = {"context": {"case": {"reports": []}}, "message": "Как вставить ленту и рулон?"}
    result = {"kind": "answer", "question": "", "parts": [
        {"aspect": "Лента", "passages": [2], "text": "Крепление ленты."},
        {"aspect": "Рулон", "passages": [3], "text": "Вставьте рулон шириной 80 мм."}],
        "referral": "Для завершения обратитесь в ИТ."}
    llm = SimpleNamespace(settings=SimpleNamespace(talk_dialogue_engine="local_v3"),
                          _request=lambda *args, **kwargs: json.dumps(result))
    first, last = manual_action(llm, payload, record).blocks
    assert "80 мм" in last.references[0].quote and "80 мм" not in first.references[0].quote
    assert "утилиту" not in last.references[0].quote
    assert "ИТ" not in first.text and last.text.endswith(result["referral"])
    result["referral"] = "Запустите утилиту самостоятельно."
    with pytest.raises(ValueError, match="SpecialistRequired"):
        manual_action(llm, payload, record)


@pytest.mark.parametrize(("sentence", "unsafe"), [
    ("Для завершения настройки датчиков и калибровки необходим специалист ИТ.", False),
    ("Для калибровки и настройки датчика потребуется помощь ИТ.", False),
    ("Для завершения настройки датчиков нажмите кнопку, потом позовите ИТ.", True),
    ("Сначала откалибруйте датчик, затем обратитесь в ИТ.", True),
    ("Для калибровки датчика необходим специалист ИТ. Запустите утилиту.", True),
])
def test_it_referral_cannot_contain_an_operation(sentence, unsafe):
    from app.services.llm.manual import unsafe_manual_advice

    assert unsafe_manual_advice(sentence) is unsafe


def test_prior_symptom_cannot_hide_a_model_covered_only_by_it():
    from types import SimpleNamespace
    from app.services.rag.local_vectors import service_request

    def entry(name, body=""):
        return SimpleNamespace(source={"filename": name}, card={}, content=body)

    hidden = entry("ИТ_04_Параметры Delta-500Z.docx")
    public = entry("15_Подбор размера формата.docx")
    request = "У Delta500Z надо поменять исходные параметры. Размер не подходит"
    entries = {"a": hidden, "b": public}
    assert service_request(request, entries, {"b": {}})
    assert not service_request("Нужен другой размер", entries, {"b": {}})
    public.content = "Настройка размера на Delta-500Z"
    assert not service_request(request, entries, {"b": {}})


def test_short_shared_goal_does_not_establish_an_environment():
    from app.services.chat.local_v2 import shared_goal

    options = [{"title": f"01_Изменение профиля {name}.docx", "purpose": ""}
               for name in ["клиента Delta", "в браузере", "на терминале"]]
    assert shared_goal(["Хочу поменять профиль для работы"], options)
    assert not shared_goal(["Хочу поменять профиль", "В браузере"], options)
    assert not shared_goal(["Хочу поменять профиль клиента Delta"], options)
    assert not shared_goal(["Хочу поменять профиль"], options[:1])


def test_retrieval_uses_transposed_letters_only_for_distinguishing_text():
    from types import SimpleNamespace
    from app.services.rag.local_vectors import merge_rankings

    def item(word):
        return SimpleNamespace(card={"subject_terms": [word]}, source={"filename": "Delta 120.docx"})
    entries = {"a": item("набор"), "b": item("валик")}
    assert merge_rankings("Delta 120 как поменять ваилк?", entries, ["a", "b"], ["a"])[0] == "b"
    assert merge_rankings("Delta 120 как поменять набор?", entries, ["a", "b"], ["a"])[0] == "a"


def test_numbered_procedure_excludes_editorial_appendix_but_keeps_warnings():
    from types import SimpleNamespace
    from app.services.chat.local_v2 import numbered_action

    record = {"offset": 0, "complete": True, "images": [], "source": {"file_id": "x"},
              "content": "Название\nНазначение\nОписание задачи\nПорядок действий\n"
                         "1. Откройте меню.\n2. Выберите раздел.\nВажно сохранить документ.\n"
                         "Примечание редактора\nВ прошлой редакции была опечатка."}
    llm = SimpleNamespace(settings=SimpleNamespace(talk_dialogue_engine="local_v3"))
    action = numbered_action(llm, {"context": {"case": {"intent": "request"}}}, record)
    answer = " ".join(b.text for b in action.blocks)
    assert "сохранить документ" in answer and "опечатка" not in answer


def test_wrapped_service_operation_cannot_leak_through_a_page_excerpt():
    from app.services.llm.manual import employee_passages, unsafe_manual_advice

    original = ("Инструкция по эксплуатации\n\n1. Установите рулон.\n\n"
                "2. Используйте программу\n\nдиагностики, чтобы задать тип\nдатчика и "
                "отрегулировать выбранный\n\nдатчик.\n\n3. Проверьте этикетку.")
    parts = employee_passages(original)
    assert all(p in original for p in parts.values())
    visible = " ".join(parts.values())
    assert "Установите рулон" in visible and "Проверьте этикетку" in visible
    assert "датчик" not in visible and "программу" not in visible
    assert unsafe_manual_advice("Отрегулируйте выбранный\nдатчик.")


def test_mandatory_notice_precedes_steps_and_has_its_own_verbatim_proof():
    from types import SimpleNamespace
    from app.services.llm.manual import manual_action

    notice = "ВНИМАНИЕ!\n\nНЕ ЗАКРЫВАЙТЕ\nВЕНТИЛЯЦИЮ."
    record = {"content": "Руководство аппарата\nСтраница PDF 4\nПроверьте экран.\n" + notice,
              "source": {"file_id": "x"}}
    payload = {"context": {"case": {"reports": []}}, "message": "Как проверить аппарат?"}
    result = {"kind": "answer", "passages": [2], "text": "Проверьте экран."}
    llm = SimpleNamespace(settings=SimpleNamespace(talk_dialogue_engine="local_v3"),
                          _request=lambda *args, **kwargs: json.dumps(result))
    blocks = manual_action(llm, payload, record).blocks
    assert blocks[0].text == notice and blocks[0].references[0].quote == notice
    assert blocks[1].text == result["text"]
    result["text"] += "\nВНИМАНИЕ! НЕ ЗАК"
    with pytest.raises(ValueError, match="InvalidSourceSelection"):
        manual_action(llm, payload, record)


def test_v3_distributes_six_original_images_across_long_procedures():
    from app.services.chat.local_v2 import illustrated_action
    from app.services.llm.support_agent import SourceStep
    from tests.test_local_v2_flow import model

    llm, calls = model({"photo_steps": [1, 1, 2, 3, 4, 5, 6, 0, 7, 8]})
    llm.settings.talk_dialogue_engine = "local_v3"
    record = {"source": {"file_id": "x"}, "images": [
        {"number": n + 30, "description": f"Фотография {n}"} for n in range(1, 11)]}
    body = [f"{i}. Подтвердите операцию" for i in range(1, 9)]
    steps = [SourceStep(lines=[i], images=[]) for i in range(1, 9)]
    result = illustrated_action(llm, record, body, steps)
    assert len(calls[0]["photos"]) == 10
    images = [p.number for b in result.blocks for p in b.images]
    assert len(set(images)) == len(images) == 6
    assert images[0] == 31 and images[-1] == 40
    assert 32 not in images and 38 not in images
    assert len(result.blocks) == 8


def test_v3_weak_request_cannot_promote_a_model_guess_to_user_evidence():
    from types import SimpleNamespace
    from app.services.chat.agent_dialogue import run_agent
    from tests.test_local_v2_flow import OK, ask, model, plan

    llm, calls = model(dict(plan(query="Alpha AX120"), stage="specific"),
                       ask("Что написано на корпусе?", "appearance"), OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    knowledge = SimpleNamespace(quick_candidates=lambda q: {"candidates": [
        {"file_id": "a", "title": "СПРАВОЧНИК_11_Alpha AX120.docx", "description": {"purpose": "Замена картриджа"}}]})
    turn = run_agent("Как поменять картридж?", {}, {}, llm, knowledge, llm.settings)
    assert turn.agent_kind == "clarification"
    assert not calls[1].get("options")


@pytest.mark.parametrize(("text", "intent", "stage", "expected"), [
    ("Что означает мигающая лампочка на проекторе Delta MX140?", "detail", "diagnose", True),
    ("Как подключить Alpha X500 и проверить работу экрана?", "request", "compare", True),
    ("Как настроить программу складского учёта и получить личную подпись?", "request", "diagnose", True),
    ("На мониторе Alpha Z110 мигает красный свет, не запускается", "difficulty", "diagnose", True),
    ("Ничего не понимаю и не знаю названия", "difficulty", "diagnose", False),
    ("Не печатает", "request", "diagnose", False),
    ("Настроить почту на компьютере", "request", "compare", False),
    ("Зависло что-то на экране", "detail", "diagnose", False),
])
def test_catalogue_can_inform_diagnosis_without_making_assumptions(text, intent, stage, expected):
    from app.services.chat.local_v2 import RevisionPlan, should_consult_catalogue
    plan = RevisionPlan(intent=intent, stage=stage, link="related", query="")
    assert should_consult_catalogue(text, plan) is expected


def test_missing_illustration_is_recovered_before_review_only_with_caption_evidence():
    from app.services.chat.local_v2 import attach_overview
    from app.services.llm.support_agent import SourceStep
    steps = [SourceStep(lines=[1], images=[]), SourceStep(lines=[2], images=[])]
    lines = {1: "Выберите вкладку «Обороты» в разделе отчётов.",
             2: "Проверьте фильтр склада и отчётный период."}
    attach_overview(lines, [{"number": 1, "description": "Снимок экрана блокировки"}], steps)
    assert not any(step.images for step in steps)
    attach_overview(lines, [{"number": 3, "description": "На вкладке Обороты видны фильтр склада и период."}], steps)
    assert [n for s in steps for n in s.images] == [3]
    attach_overview(lines, [{"number": 4, "description": lines[1]}], steps)
    assert [n for s in steps for n in s.images] == [3]


def test_v3_search_can_never_route_to_it_based_only_on_a_planner_guess():
    from types import SimpleNamespace
    from app.services.chat.agent_dialogue import run_agent
    from tests.test_local_v2_flow import OK, ask, model, plan

    llm, _ = model(dict(plan(query="обновить прошивку"), stage="specific"),
                   ask("Что нужно сделать с устройством?", "goal"), OK)
    llm.settings.talk_dialogue_engine = "local_v3"
    queries = []

    def discover(query):
        queries.append(query)
        return {"specialist": "прошивку" in query, "candidates": []}

    message = "Как начать пользоваться устройством?"
    turn = run_agent(message, {}, {}, llm, SimpleNamespace(quick_candidates=discover), llm.settings)
    assert queries == [message]
    assert turn.agent_kind == "clarification"


@pytest.mark.parametrize(("status", "code"), [("hit", 0), ("unavailable", 1)])
def test_paired_cli_distinguishes_live_embeddings_from_fallback(monkeypatch, capsys, status, code):
    from app.core.config import Settings
    from scripts import check_talk_quality as quality

    cfg = Settings(_env_file=None, talk_prompt_mode="local", llm_backend="openwebui",
                   knowledge_backend="openwebui", openwebui_api_key="test", openwebui_knowledge_ids=["test"])
    monkeypatch.setattr(quality, "get_settings", lambda: cfg)
    monkeypatch.setattr(quality, "session_factory", lambda: None)
    seen = []

    def dialogue(settings, factory, case, trial, *args):
        assert settings.talk_dialogue_engine == "local_v3"
        enabled = settings.talk_ollama_embeddings
        seen.append(enabled)
        return [dict(case=case, trial=trial, turn=1, seconds=1, passed=True,
                     trace=["ollama:" + status] if enabled else [])]

    monkeypatch.setattr(quality, "dialogue", dialogue)
    assert quality.main(["--compare-ollama", "--case", "mail", "--runs", "2"]) == code
    assert seen == [False, True, True, False]
    totals = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [t["mode"] for t in totals] == ["local_v3", "local_v3_ollama"]
    assert totals[1]["embedding_hits"] == (2 if code == 0 else 0)
    assert not cfg.talk_ollama_embeddings
