"""Synthetic documents only. Private corpora and transcripts stay outside Git."""
import json
from types import SimpleNamespace

import pytest

from app.models import TalkRoom
from app.services.chat.local_v2 import Plan, numbered_action, refine
from app.services.chat.talk_feedback import failed_followup
from app.services.llm.manual import employee_passages, manual_action, unsafe_manual_advice
from app.services.rag.audience import (
    employee_candidates, employee_revision, restricted_card, service_operation, staff_only,
)
from scripts.check_support_dialogues import EvaluationFailure
from scripts.check_talk_cycles import Case, coverage
from tests.test_agent_dialogue import Sources
from tests.test_local_v2_flow import OK, ask, model, plan
from tests.test_talk_dialogue import talk as talk


def test_employee_ranking_hides_service_cards_and_preserves_normal_use():
    files = {"a": {"filename": "Справочник_серия А.docx"}, "b": {"filename": "Настройка.docx"}}
    entries = {"b": SimpleNamespace(card={"purpose": [{"text": "Монтаж контроллера выполняет ИТ."}]})}
    result, ranked, blocked = employee_candidates("Монтаж контроллера", files, entries, ["b", "a"])
    assert blocked and list(result) == ranked == ["a"]
    assert not staff_only("Справочник_А.docx", "Замена бумаги. Сервисные команды выполняет ИТ.")
    assert staff_only("Справочник_А.docx", "Управление для специалиста")
    assert not employee_revision("ИТ_данные.md", b"anything")
    assert not employee_revision("Guide.docx", b"invalid")
    assert not employee_revision("Доступ.md", "Установку выполняет ИТ".encode())
    assert employee_revision("Доступ.md", "Откройте свой кабинет".encode())
    assert service_operation("как сбросить до заводских настроек?")
    assert not service_operation("Как поменять расходные материалы?")
    assert not restricted_card("Тема.docx", "Вход в приложение")
    assert restricted_card("Тема.docx", "Только для администратора")
    assert not restricted_card("Тема.docx", "Вход в приложение")


@pytest.mark.parametrize("text", [
    "Выполните сброс настроек. Затем обратитесь в ИТ.",
    "Для калибровки датчика обратитесь в ИТ. Используйте Diagnostic Tool.",
    "Отрегулируйте выбранный датчик и обратитесь в ИТ.",
    "Запустите утилиту для сброса параметров.",
])
def test_service_directions_cannot_be_disguised_as_a_referral(text):
    assert unsafe_manual_advice(text)
    assert not unsafe_manual_advice("Для калибровки датчика обратитесь в ИТ.")
    assert not unsafe_manual_advice("Отрегулируйте направляющие по ширине рулона.")


def test_catalogue_intent_does_not_override_a_concrete_request():
    decision = Plan(**plan("catalogue"))
    assert refine(decision, "Какие есть параметры команд контроллера серии XYZ?") == "request"
    assert refine(decision, "Какие есть инструкции по оборудованию?") == "catalogue"


@pytest.mark.parametrize("count", [9, 16, 24])
def test_grouped_source_is_lossless(count):
    body = [f"{i}. Точное действие номер {i}" for i in range(1, count + 1)]
    record = dict(content="\n".join(["Задача", "Назначение", "Описание", "Порядок действий", *body]),
                  source={"file_id": "doc"}, offset=0, complete=True, images=[])
    action = numbered_action(None, {"context": {"case": {"intent": "request"}}}, record)
    assert len(action.blocks) <= 8
    assert [ref.quote for block in action.blocks for ref in block.references] == body
    assert "\n".join(block.text for block in action.blocks) == "\n".join(body)


def test_illustrated_sheet_keeps_the_exact_image():
    record = dict(content="Тема\nНазначение\nОписание\nНазначение\nСхема органов управления\nФотографии и пояснения",
                  source={"file_id": "x"}, offset=0, complete=True, images=[{"number": 9}])
    action = numbered_action(None, {"context": {"case": {"intent": "request"}}}, record)
    assert action.blocks[0].images[0].number == 9


def test_service_sections_and_flattened_comparison_tables_are_not_evidence():
    content = ("Руководство по оборудованию\n2.1 Режим ожидания\nСиний означает ожидание\n"
               "Буфер 16 МБ       ○    -\nБуфер 128 МБ       -    ○\n"
               "2.2 Сервисный режим\nОперация для инженера\nСтраница PDF 12\n"
               "2.2.1 Последовательность\nСкрытая процедура\n"
               "2.3 Расходные материалы\nОткройте крышку лотка\n")
    passages = employee_passages(content)
    assert all(p in content for p in passages.values())
    selected = " ".join(passages.values())
    assert "ожидание" in selected and "крышку" in selected
    assert not any(t in selected for t in ("Буфер", "Скрытая", "инженера"))
    assert staff_only("Режимы.docx", "Настройка после согласования с ИТ.")
    assert staff_only("Сканер.docx", "Лист программирующих штрихкодов")


def test_multi_section_preserves_restarted_numbering_warning_and_photo():
    body = ["Первый раздел", *[f"{i}. Первая часть" for i in range(1, 5)],
            "Второй раздел", *[f"{i}. Вторая часть" for i in range(1, 6)], "Не пропускайте проверку."]
    record = dict(content="\n".join(["Задача", "Назначение", "Описание", *body]),
                  source={"file_id": "doc"}, offset=0, complete=True,
                  images=[{"number": 2, "description": "Действие второго раздела"}])
    llm = SimpleNamespace(_request=lambda *args, **kw: '{"photo_steps":[7]}')
    action = numbered_action(llm, {"context": {"case": {"intent": "request"}}}, record)
    assert [ref.quote for block in action.blocks for ref in block.references] == body
    assert [pic.number for block in action.blocks for pic in block.images] == [2]


def test_manual_requires_valid_passages_and_safe_employee_answer():
    payload = {"context": {"case": {"reports": []}}, "message": "Что значит индикатор?"}
    record = {"content": "Руководство XYZ123\nСтраница PDF 2\nСиний означает готовность.",
              "source": {"file_id": "doc"}}

    def answer(text, passages):
        llm = SimpleNamespace(_request=lambda *a, **kw: json.dumps(dict(kind="answer", text=text, passages=passages)))
        return manual_action(llm, payload, record)

    with pytest.raises(ValueError, match="InvalidSourceSelection"):
        answer("Индикатор синий", [100])
    with pytest.raises(ValueError, match="SpecialistRequired"):
        answer("Выполните сброс настроек", [2])
    block = answer("Синий у XYZ123 означает готовность", [2]).blocks[0]
    assert all(ref.quote in record["content"] for ref in block.references)
    assert len(block.references) == 2


def test_mixed_document_keeps_employee_steps_and_distinct_handoff():
    payload = {"context": {"case": {"reports": []}}, "message": "Как установить расходник?"}
    record = {"content": "Краткое руководство\nУстановите новый рулон.\nЗатем запустите утилиту сервиса.",
              "source": {"file_id": "x"}}

    def generate(messages, **kwargs):
        assert "запустите утилиту" not in messages[1]["content"]
        return json.dumps(dict(kind="answer", text="Установите новый рулон.", passages=[1],
                               referral="Обратитесь в ИТ для завершения настройки."))

    block = manual_action(SimpleNamespace(_request=generate), payload, record).blocks[0]
    assert "ИТ" in block.text and "новый рулон" in block.text
    assert "утилиту" not in block.references[0].quote


def test_compound_request_keeps_separate_citations_for_each_part():
    record = {"content": "Краткое руководство\nСтраница PDF 1\nВнутри упаковки кабель.\n"
                         "Страница PDF 2\nВыключите питание перед подключением.",
              "source": {"file_id": "x"}}
    payload = {"context": {"case": {"reports": []}}, "message": "Что в коробке и как подключить?"}
    parts = [dict(aspect="коробка", passages=[2], text="В коробке кабель."),
             dict(aspect="подключение", passages=[3], text="Сначала выключите питание.")]
    llm = SimpleNamespace(_request=lambda *a, **kw: json.dumps(dict(kind="answer", parts=parts, question="")))
    action = manual_action(llm, payload, record)
    assert len(action.blocks) == 2
    assert "кабель" in action.blocks[0].references[0].quote
    assert "питание" in action.blocks[1].references[0].quote
    parts[1]["passages"] = [123]
    with pytest.raises(ValueError, match="InvalidSourceSelection"):
        manual_action(llm, payload, record)


@pytest.mark.parametrize("tail", [
    "Далее используйте программу для настройки датчика.",
    "Для завершения работы нужен специалист ИТ.",
])
def test_final_service_step_is_delegated_once(tail):
    record = {"content": "Руководство по оборудованию\nУстановите держатель.\nЗатем откалибруйте датчик.",
              "source": {"file_id": "x"}}
    result = {"kind": "answer", "text": f"Установите держатель.\n\n{tail}", "passages": [1],
              "referral": "Для завершения работы нужен специалист ИТ."}
    action = manual_action(SimpleNamespace(_request=lambda *a, **kw: json.dumps(result)),
                           {"context": {"case": {"reports": []}}, "message": "Как установить держатель?"}, record)
    assert action.blocks[0].text == "Установите держатель.\n\n" + result["referral"]


def test_complete_checklist_survives_table_heavy_page_ranking():
    from dataclasses import dataclass
    from app.services.llm.manual import manual_excerpt

    @dataclass
    class Original:
        document: dict
        illustrations: dict

    table = "Серия X100        ○        -        ○\n" * 210
    checklist = "Упаковка содержит кабель питания и блок управления.\n" * 40
    content = f"Серия X100\nСтраница PDF 1\n{table}Страница PDF 2\n{checklist}"
    doc = Original({"content": content, "images": []}, {})
    excerpt = manual_excerpt(doc, "Что в комплекте X100?")
    assert checklist in excerpt.document["content"]
    assert len(excerpt.document["content"]) <= 8500
    assert doc.document["content"] == content


def test_negative_feedback_with_evidence_does_not_create_another_task():
    assert failed_followup("Не получилось. Вижу другое окно", awaiting=True)
    assert not failed_followup("Не помогло. Другой вопрос, где кабинет?", awaiting=True)
    assert not failed_followup("Не помогло", awaiting=False)


def test_cycle_requires_complete_current_revisions():
    case = Case(source_sha256="a"*64, question="Как войти?", expected="instruction")
    coverage([case], {"a"*64: {}})
    with pytest.raises(EvaluationFailure, match="DuplicateScenario"):
        coverage([case, case], {"a"*64: {}})
    for inventory in ({"b"*64: {}}, {"a"*64: {}, "b"*64: {}}):
        with pytest.raises(EvaluationFailure, match="IncompleteOrStaleCases"):
            coverage([case], inventory)


def test_interleaved_rooms_do_not_share_employee_memory(talk):
    talk.settings.talk_dialogue_mode = "agent"
    talk.settings.talk_prompt_mode = "local"
    talk.settings.talk_dialogue_engine = "local_v2"
    with talk.env.factory() as db, db.begin():
        other = TalkRoom(account_id=talk.account_id, room_token="another", employee_id="colleague")
        db.add(other)
        db.flush()
        other_id = other.id
    llm, calls = model(plan(), ask("Что видно на экране?"), OK,
                       plan(), ask("Когда пропал звук?", "timing"), OK,
                       plan("detail"), ask("Когда пропадает изображение?", "timing"), OK)
    talk.incoming("Нет изображения")
    assert talk.process(Sources(), llm)
    talk.incoming("Нет звука", target_room=other_id, sender="colleague")
    assert talk.process(Sources(), llm)
    talk.incoming("Белый экран", 2)
    assert talk.process(Sources(), llm)
    assert "Нет изображения" in str(calls[6:])
    assert "Нет звука" not in str(calls[6:])
    assert "Нет изображения" not in str(calls[3:6])
    with talk.env.factory() as db:
        assert db.get(TalkRoom, other_id).incident_id != db.get(TalkRoom, talk.room_id).incident_id
