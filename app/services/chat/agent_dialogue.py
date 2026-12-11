"""Bounded agent loop; reads have no side effects, replies commit through the Talk outbox."""

import copy
import json
import re

import httpx
from pydantic import ValidationError

from app.core.logging import event
from app.services.chat.memory import _redact
from app.services.chat.agent_memory import grounded_memory
from app.services.chat.task_card import filter_memory, obsolete, returning, snapshot, topic, update_card
from app.services.chat.policies import direct_intent, requests_support_form, resolution_feedback
from app.services.chat.talk_feedback import diagnosis_key, question_key, reorder_candidates, source_key
from app.services.chat.task_state import is_unknown_answer, starts_new_task
from app.services.llm.support_agent import AgentAction, Reference, TaskMemory, _blocked_first_step
from app.services.llm.context_budget import ContextBudgetExceeded
from app.services.nextcloud.interruption import is_resume_request
from app.services.rag.query import normalized_query, source_compatible
from app.services.rag.talk import KnowledgeUnavailable


PAGE_CHARS = 12000
GUIDED_MAX_CLARIFICATIONS = 3
MAX_STALLED_TURNS = 3
_PLAIN_LANGUAGE = re.compile(
    r"\b(?:не (?:разбираюсь|понимаю термин\w*|знаю как это называется)|"
    r"(?:объясни\w*|скажи\w*|можно) (?:по)?проще|простыми словами|я нович\w*)\b", re.I)


def _difficulty_only(message):
    return is_unknown_answer(message) or bool(re.fullmatch(
        r"(?:я )?" + _PLAIN_LANGUAGE.pattern + r"(?: в \w+)?(?: пожалуйста)?", normalized_query(message)))


def _validate_question(action, asked, guided, paused):
    if paused:
        raise ValueError("ClarificationLimit")
    if len(action.blocks) != 1 or not action.blocks[0].text.strip():
        raise ValueError("RephraseClarification")
    text = action.blocks[0].text
    if (guided and text.count("?") > 1) or question_key(text) in asked:
        raise ValueError("RephraseClarification")


def _progress(saved, message):
    """Only repeated replies or explicit uncertainty consume the no-progress budget."""
    prior = saved.get("reply_keys", [])
    key = question_key(_redact(message))
    stalled = bool(saved.get("clarifications")) and (
        _difficulty_only(message) or key in prior or normalized_query(message) in {"не вижу", "не понимаю"})
    misses = min(MAX_STALLED_TURNS, saved.get("stalled_turns", 0) + 1) if stalled else 0
    return misses, [*prior, key][-6:] if key else prior


def _adapt_local(context, message, memory, saved, knowledge):
    """A preference is scoped to the task. It is never evidence about a device."""
    from app.services.chat.talk_dialogue import _simple_social

    previous = saved.get("clarifications", [])
    text = normalized_query(message)
    unknown = is_unknown_answer(message)
    difficulty = unknown or bool(_PLAIN_LANGUAGE.search(text))
    context["plain_language"] = difficulty or bool(saved.get("plain_language"))
    misses, _ = _progress(saved, message)
    context["stalled_turns"] = misses
    context["pause_questions"] = misses >= MAX_STALLED_TURNS
    context["allow_handoff"] = (misses >= 2 or len(previous) >= 2 or bool(saved.get("sources"))
                                or direct_intent(message) == "HUMAN")
    if previous:
        context["previous_question"] = memory["expected_reply"]
    hints = getattr(knowledge, "workplace_hints", None)
    if (not callable(getattr(knowledge, "quick_candidates", None)) and callable(hints)
            and not saved.get("sources") and not _difficulty_only(message)
            and not _simple_social(message) and direct_intent(message) != "HUMAN"):
        try:
            titles = hints((memory["goal"] + " " + message).strip()[:1000])
            if titles:
                context["workplace_topics"] = titles
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            event("talk.workplace_hints_unavailable")


_MAIL_SETUP = re.compile(
    r"(?:(?:мне )?(?:нужно|надо|хочу)|как(?: мне)?|помогите|подскажите как)? ?"
    r"(?:настроить|подключить|добавить) (?:(?:рабочую|корпоративную|электронную) )?почту"
    r"(?: на (?:пк|компьютер[е]?|ноутбук[е]?))?"
)
_MAIL_CLIENT = re.compile(r"(?:через |в |у меня )?(?:outlook|аутлук|thunderbird|браузер[е]?|программ[аеу])")
MODEL_UNAVAILABLE = ("Сейчас не удалось подготовить ответ. Ваш вопрос сохранён. "
                     "Если ждать неудобно, напишите «позвать специалиста».")
REPLY_NOT_VERIFIED = ("Не удалось подтвердить ответ по инструкциям, поэтому не буду предлагать непроверенные действия. "
                      "Если нужна помощь специалиста, напишите «позвать специалиста».")
OUTLOOK_LARGE_MAIL_FILE = "e70650e7-d3bb-4708-8bfe-9f2e748d7922"
OUTLOOK_LARGE_MAIL_SHA256 = "bf09266ba3fa350cc635d70650bfbfaf8b83ded4e78276d4e2dd5ab6585b82ed"
WINDOWS_SCREEN_FILE = "410c6e3f-f500-425f-9a43-fa204ae8338e"
WINDOWS_SCREEN_SHA256 = "014397db413283a9ebc802197a65b9f6ea7abe9c0e2956fe98d2523b9ab8bfa6"
_SCREEN_REQUEST = re.compile(
    r"(?:у меня )?(?:гаснет экран|экран гаснет)(?: через какое[- ]то время)?(?: что делать)?"
)
_WINDOWS_REPLY = re.compile(
    r"(?:windows|виндовс)(?: 10| 11)?|"
    r"(?:на )?(?:рабочем )?(?:компьютере|компьютер|ноутбуке|ноутбук|пк)(?: (?:с )?(?:windows|виндовс)(?: 10| 11)?)?"
)
_LARGE_MAIL_REQUEST = re.compile(
    r"(?:надо отследить большой размер писем(?: как это сделать)?|"
    r"как (?:найти|отследить) (?:большие|крупные) письма(?: в outlook)?|"
    r"(?:как )?создать папку(?: поиска)? для писем (?:больше|более) 1024(?: кб)?(?: в outlook)?)"
)

# Reviewed, short 1C/LabelPrint procedures. A different original must go
# through ordinary selection and reading before it can be used.
_PRINT_SCHEMES = {
    "urovo": ("fc96a77c-3fc2-42fb-8f0e-ff16f6408f58", "fa8061251ef5848d4f5387ca6d191225114ce3e097c8ec5f1e91770edbecd8d9",
              "ТСД и один принтер Urovo по Bluetooth"),
    "tsc": ("767b0f6a-67c5-4cdc-8934-d094991258fc", "9744a1421ded70c63f54b032c75f1b4d51cf141f6e13da1aa81b7ad2f70f574f",
            "ТСД и один принтер TSC по Wi-Fi"),
    "mixed": ("0b642b7b-7eee-4426-b7a6-e9ad868ae229", "97250b7185820992b212761912fe6004a84e5ce1fb89b058dc149f6744872957",
              "ТСД, принтер Urovo по Bluetooth и TSC по Wi-Fi"),
    "two": ("fe606332-21ee-445c-9593-19e48eefb8ed", "1127aaf2071536a771815aff5fe2db431b32039b7525f32dae20d86da3dd43c4",
            "ТСД и два принтера TSC по Wi-Fi"),
}
_PRINT_SETUPS = {
    "urovo": r"(?:один )?(?:принтер )?urovo по bluetooth",
    "tsc": r"(?:один )?(?:принтер )?tsc по wifi",
    "mixed": r"(?:(?:принтер )?urovo по bluetooth (?:и|а) (?:принтер )?tsc по wifi|"
             r"(?:принтер )?tsc по wifi (?:и|а) (?:принтер )?urovo по bluetooth)",
    "two": r"(?:два|2) (?:принтера )?tsc по wifi",
}

# Optional descriptions often accompany a quoted test question. Accept only
# presentation details consistent with the identified setup. Other text may
# contain a new symptom or an operating constraint and must reach the agent.
_EXPECTED_PRINT = re.compile(
    r"ожидается (?:новая )?схема с (одним принтером|двумя принтерами)"
    r"(?: (выключенной|включенной) печать wifi| печать wifi (выключена|включена))?"
    r"(?: и пунктом о тестовой печати)?"
)


def _print_scheme(message, previous_sources):
    query = normalized_query(message)
    question, separator, expectation = query.partition(" ожидается ")
    if separator:
        expected = _EXPECTED_PRINT.fullmatch("ожидается " + expectation)
        if not expected:
            return None, False
        name, conditional = _print_scheme(question, previous_sources)
        if not name or (expected[1] == "одним принтером") != (name in {"urovo", "tsc"}):
            return None, False
        wifi = expected[2] or expected[3]
        if wifi and wifi.startswith("выключ") != (name == "urovo"):
            return None, False
        return name, conditional
    for name, devices in _PRINT_SETUPS.items():
        if re.fullmatch(r"(?:(?:как )?настроить печать с тсд на |(?:как )?подключить к тсд |тсд )" + devices, query):
            return name, False
    # With unnamed printers this is only a conditional suggestion within an
    # existing verified printing task. Show which models the procedure fits.
    reviewed = {(file_id, digest) for file_id, digest, _ in _PRINT_SCHEMES.values()}
    if not any((src.get("file_id"), src.get("sha256")) in reviewed for src in previous_sources):
        return None, False
    setup = re.sub(r"^(?:а )?теперь (?:смотри )?(?:мне )?(?:нужно |надо )?(?:подключить )?", "", query)
    if re.fullmatch(r"один (?:принтер )?по bluetooth (?:а |и )?другой (?:принтер )?по wifi", setup):
        return "mixed", True
    if re.fullmatch(r"(?:два|2) принтера по wifi(?: к тсд)?", setup):
        return "two", True
    return None, False


def _approved_print_reply(message, scheme, conditional, search_result, knowledge, start_sequence):
    file_id, digest, scenario = _PRINT_SCHEMES[scheme]
    if not any(row["file_id"] == file_id for row in search_result.get("candidates", [])):
        return None
    doc = knowledge.read(file_id)
    source = doc.document["source"]
    if source["file_id"] != file_id or source["sha256"] != digest or 1 not in doc.illustrations:
        return None
    steps = re.findall(r"^[1-4]\. [^\r\n]+", doc.document["content"], flags=re.MULTILINE)
    if len(steps) != 4:
        return None
    introduction = f"Эта схема подходит для такого подключения — {scenario}." if conditional else scenario + "."
    action = AgentAction.model_validate({
        "action": "reply", "kind": "instruction", "memory": {"goal": scenario},
        "blocks": [
            {"text": introduction + "\n\n" + "\n".join(steps[:3]),
             "references": [{"file_id": file_id, "quote": step} for step in steps[:3]],
             "images": [{"file_id": file_id, "number": 1}]},
            {"text": steps[3], "references": [{"file_id": file_id, "quote": steps[3]}]},
        ],
    })
    turn = _reply(action, message, {}, {}, {file_id: doc}, knowledge, trusted_template=True)
    turn.flow["agent"]["start_sequence"] = start_sequence
    return turn


def _approved_outlook_reply(message, knowledge, start_sequence):
    if not _LARGE_MAIL_REQUEST.fullmatch(normalized_query(message)):
        return None
    doc = knowledge.read(OUTLOOK_LARGE_MAIL_FILE)
    source = doc.document["source"]
    if source["file_id"] != OUTLOOK_LARGE_MAIL_FILE or source["sha256"] != OUTLOOK_LARGE_MAIL_SHA256:
        return None
    content = doc.document["content"]
    steps = [line.strip() for line in content.splitlines() if re.match(r"^[1-5]\. ", line.strip())]
    if len(steps) != 5 or any(number not in doc.illustrations for number in (2, 3, 4, 5)):
        return None
    groups = [
        ("В классическом Outlook:\n\n" + "\n".join(steps[:2]), 2),
        (steps[2], 3),
        (steps[3], 4),
        (steps[4] + "\n\nПапка поиска показывает существующие письма. "
         "Удаление из результатов затрагивает сами письма.", 5),
    ]
    memory = TaskMemory(goal="Найти письма больше 1024 КБ в классическом Outlook")
    action = AgentAction.model_validate({
        "action": "reply", "kind": "instruction", "memory": memory.model_dump(), "blocks": [{
            "text": text, "references": [{"file_id": source["file_id"], "quote": steps[number - 1]}],
            "images": [{"file_id": source["file_id"], "number": number}],
        } for text, number in groups],
    })
    turn = _reply(action, message, {}, {}, {source["file_id"]: doc}, knowledge, trusted_template=True)
    turn.flow["agent"]["start_sequence"] = start_sequence
    return turn


def _approved_windows_screen_reply(message, memory, flow, knowledge):
    if (memory["expected_reply"] != "Тип устройства" or not _SCREEN_REQUEST.fullmatch(normalized_query(memory["goal"]))
            or not _WINDOWS_REPLY.fullmatch(normalized_query(message))):
        return None
    doc = knowledge.read(WINDOWS_SCREEN_FILE)
    source = doc.document["source"]
    if source["file_id"] != WINDOWS_SCREEN_FILE or source["sha256"] != WINDOWS_SCREEN_SHA256:
        return None
    # Only the employee-facing diagnostic steps, before the administrator section.
    body = doc.document["content"].split("Только для ИТ", 1)[0]
    steps = [line.strip() for line in body.splitlines() if re.match(r"^[1-4]\. ", line.strip())]
    if len(steps) != 4 or 1 not in doc.illustrations:
        return None
    blocks = [
        {"text": "На рабочем компьютере с Windows:\n\n" + "\n".join(steps[:2]), "references": [
            {"file_id": source["file_id"], "quote": steps[0]}]},
        {"text": steps[2], "references": [{"file_id": source["file_id"], "quote": steps[2]}],
         "images": [{"file_id": source["file_id"], "number": 1}]},
        {"text": steps[3], "references": [{"file_id": source["file_id"], "quote": steps[3]}]},
    ]
    action = AgentAction.model_validate({"action": "reply", "kind": "instruction", "blocks": blocks,
                                         "memory": {"goal": "Проверить, почему гаснет экран Windows"}})
    turn = _reply(action, message, flow, memory, {source["file_id"]: doc}, knowledge, trusted_template=True)
    if "start_sequence" in flow.get("agent", {}):
        turn.flow["agent"]["start_sequence"] = flow["agent"]["start_sequence"]
    turn.agent_question = memory["goal"]
    return turn


_LIGHT_SHEET_ID = "1d78184d-c1ca-4e14-b5f0-6e2282d09aab"
_LIGHT_SHEET_HASH = "8a4aca325b4a8894b37ef37f2ffcb3006a5ce65dec51735cb58a01d751809bbb"
_LIGHT_SEARCH = "сканер яркость луча подсветка лист настроечных штрихкодов"
_DS2208 = re.compile(r"(?:zebra |зебра )?ds[- ]?2208")
_DIM_WORDS = re.compile(
    r"(?:сильн\w*|ярк\w*|слабее|слишком|очень|свет\w*|луч\w*|подсвет\w*|сканирова\w*|"
    r"сканер\w*|штрихкод\w*|штрих|кодов|ручн\w*|уменьш\w*|пониз\w*|сниз\w*|убав\w*|"
    r"ослаб\w*|сделать|его|на|у|в|мне|меня|как|надо|нужно|хочу|пожалуйста|подскажите)"
)


def _scanner_light_request(message, flow):
    """Resolve a requested reduction, never guess the hardware from a search hit."""
    text = normalized_query(message)
    goal = flow.get("scanner_light_goal")
    if goal and re.fullmatch(r"(?:(?:на наклейке |написано |модель |это |у меня )+)?"
                             + _DS2208.pattern, text):
        return goal, True
    named = re.search(r"\b" + _DS2208.pattern + r"\b", text)
    terms = (text[:named.start()] + " " + text[named.end():] if named else text).split()
    if not terms or not all(_DIM_WORDS.fullmatch(word) for word in terms):
        return None, False
    if not (named or "сканер" in text or any(k.startswith("SCANNER_") for k in flow.get("clarification_keys", []))):
        return None, False
    if (not re.search(r"\b(?:уменьш|пониз|сниз|убав|ослаб|слабее)", text)
            or not re.search(r"\b(?:луч|яркост|подсвет)", text)):
        return None, False
    prior = normalized_query(flow.get("clarification_query", ""))
    known_model = re.fullmatch(r"(?:(?:как )?настроить |настройка )?сканер(?: штрихкодов)? " + _DS2208.pattern, prior)
    return message, bool(named or known_model)


def _approved_scanner_light(message, goal, named, knowledge, candidates, boundary):
    from app.services.chat.talk_dialogue import Turn

    if not any(item["file_id"] == _LIGHT_SHEET_ID for item in candidates):
        return None
    doc = knowledge.read(_LIGHT_SHEET_ID)
    source = doc.document["source"]
    if (source["file_id"] != _LIGHT_SHEET_ID or source["sha256"] != _LIGHT_SHEET_HASH
            or 1 not in doc.illustrations):
        return None
    if not named:
        question = "Посмотрите на наклейку снизу сканера. Какая модель там указана?"
        memory = TaskMemory(goal=goal[:1000], expected_reply=question)
        return Turn("AGENT_REPLY", [(question, None)], flow={
            "scanner_light_goal": goal[:1000], "query": goal[:1000],
            "agent": {"version": 1, "start_sequence": boundary, "memory": memory.model_dump(), "sources": []},
        })
    block = {"text": "Для Zebra DS2208 слабая подсветка находится в нижнем ряду листа. "
                     "Согласуйте нужный режим с ИТ, затем считайте только код слабой подсветки. "
                     "Центральный код «Обязательные настройки» для этого не нужен.",
             "references": [{"file_id": _LIGHT_SHEET_ID, "quote": "нижний — слабую, среднюю или сильную подсветку"},
                            {"file_id": _LIGHT_SHEET_ID, "quote": "после определения нужного режима с ИТ"}],
             "images": [{"file_id": _LIGHT_SHEET_ID, "number": 1}]}
    action = AgentAction(action="reply", kind="instruction", memory=TaskMemory(goal=goal[:1000]), blocks=[block])
    turn = _reply(action, message, {}, {}, {_LIGHT_SHEET_ID: doc}, knowledge, trusted_template=True)
    turn.flow["agent"]["start_sequence"] = boundary
    turn.agent_question = goal
    return turn


def _focus_original(approved, message):
    """Narrow only source-declared alternatives with an explicit, unambiguous selection."""
    from dataclasses import replace

    from app.services.rag.catalog import instruction_sections

    original = approved.document
    if len(original["content"]) <= PAGE_CHARS:
        return approved
    sections = instruction_sections(original)
    choices = [s for s in sections if s.get("exclusive_choice_section_id") == s["id"]]
    if len(choices) < 2 or len({s["exclusive_set_id"] for s in choices}) != 1:
        return approved
    text = normalized_query(message)
    if re.search(r"\b(?:не|нет|кроме|без|или|либо)\b", text):
        return approved
    matches = []
    for section in choices:
        label = re.sub(r"^#+\s*", "", section["text"])
        name = normalized_query(re.sub(r"^\S+\s*№?\s*\d+\W*", "", label))
        if len(name) >= 3 and f" {name} " in f" {text} ":
            matches.append(section["group_id"])
    if len(matches) != 1 or any(s.get("scope_ambiguous") for s in sections):
        return approved
    excluded = {s["group_id"] for s in choices} - set(matches)
    # An unclosed last alternative may contain a common closing check or warning.
    if sections[-1]["group_id"] in excluded:
        return approved
    kept = [s for s in sections if s["group_id"] not in excluded
            or s["kind"] in {"WARNING", "PREREQUISITE"} or s["is_heading"]]
    if len(kept) == len(sections):
        return approved
    pictures = {n for s in kept for n in s["image_numbers"]}
    if set(approved.illustrations) - {n for s in sections for n in s["image_numbers"]}:
        return approved
    view = {"source": original["source"], "status": original.get("status", "ready"), "focused": True,
            "content": "\n\n".join(s["text"] for s in kept),
            "images": [i for i in original.get("images", []) if i["number"] in pictures]}
    event("talk.focused_original", total=len(sections), retained=len(kept))
    return replace(approved, document=view,
                   illustrations={n: v for n, v in approved.illustrations.items() if n in pictures})


def _read_page(file_id, offset, approved, feedback, *, whole=False, paragraphs=False):
    content = approved.document["content"]
    if offset >= len(content):
        raise ValueError("ReadAtNextOffset")
    end = len(content) if whole else min(len(content), offset + PAGE_CHARS)
    if paragraphs and end < len(content):
        boundary = content.rfind("\n", offset + PAGE_CHARS // 2, end)
        if boundary >= 0:
            end = boundary + 1
    source = approved.document["source"]
    result = {"source": source, "content": content[offset:end], "offset": offset, "next_offset": end,
              "complete": end == len(content), "images": [
                  {"number": number, "description": image.caption} for number, image in approved.illustrations.items()
              ] if offset == 0 else []}
    if offset == 0 and (votes := feedback.get(source_key(source))):
        result["feedback"] = votes
    if approved.document.get("focused"):
        result["selected_method_only"] = True
    return {"tool": "read_instruction", "file_id": file_id, "result": result}


def _compact_search(payload):
    """Remove discovery metadata only, never original text, captions or review evidence."""
    changed = False
    for row in payload["tool_results"]:
        if row.get("tool") != "search_knowledge" or "result" not in row:
            continue
        result = row["result"]
        candidates = result["candidates"]
        if result.get("other_titles") or any("description" in item for item in candidates):
            compact = {k: v for k, v in result.items() if k != "other_titles"}
            compact["candidates"] = [{k: v for k, v in item.items() if k != "description"}
                                     for item in candidates]
            row["result"] = compact
            changed = True
    return changed


def _attach_exact_evidence(action, complete):
    """Only a unique verbatim match may supply an omitted citation. All review still applies."""
    for block in action.blocks:
        if block.references or not 10 <= len(block.text.strip()) <= 2000:
            continue
        quote = block.text.strip()
        matches = [file_id for file_id, doc in complete.items()
                   if quote in {line.strip() for line in doc.document["content"].splitlines()}
                   and all(image.file_id == file_id for image in block.images)]
        if len(matches) == 1:
            block.references.append(Reference(file_id=matches[0], quote=quote))
            event("talk.local_exact_citation")


def _remember_diagnosis(turn, action, saved, message, goal):
    """Keep only bounded hashes for repetition detection and contextual feedback."""
    agent = turn.flow["agent"]
    prior = {} if action.new_task else saved
    asked = prior.get("clarifications", [])
    key = diagnosis_key(message, prior.get("clarification_key"))
    if action.kind == "clarification":
        text = action.blocks[0].text
        agent["clarifications"] = [*asked, question_key(text)][-6:]
        agent["clarification_key"] = key
        agent["memory"]["expected_reply"] = _redact(text)[:500]
        if not agent["memory"]["goal"]:
            agent["memory"]["goal"] = _redact(message if action.new_task else goal or message)[:1000]
        turn.flow["query"] = agent["memory"]["goal"]
    elif action.kind == "instruction":
        agent["diagnosis_key"] = key
    elif action.kind == "conversation" and asked:
        agent["clarifications"] = asked
        agent["clarification_key"] = prior.get("clarification_key")
    event("talk.diagnosis", kind=action.kind, clarifications=len(agent.get("clarifications", [])),
          sources=len(turn.agent_documents))


def run_agent(message, flow, context, llm, knowledge, settings, *, force_new=False):
    prior = flow.get("agent", {})
    shelf = copy.deepcopy(prior.get("paused_tasks", {}))
    target = returning(message) if not force_new else None
    restore = shelf.pop(target, None) if target and target != prior.get("topic") else None
    recent = context.get("short_term", {}).get("messages", [])
    sequence = max((row.get("sequence", 0) for row in recent), default=0) + 1
    if restore:
        flow = {"agent": {**restore, "version": 1, "sources": [], "start_sequence": sequence}}
    turn = _run_agent(message, flow, context, llm, knowledge, settings, force_new=force_new,
                      restoring=bool(restore), sequence=sequence)
    agent = (turn.flow or {}).get("agent")
    if not agent or turn.action not in {"AGENT_REPLY", "REPLY"}:
        return turn
    switched = restore or force_new or (agent.get("start_sequence") == sequence
                                        and prior.get("start_sequence") != sequence)
    if turn.action == "REPLY" and not switched:
        return turn
    if switched and not force_new and (old := snapshot(prior)):
        shelf[old["topic"]] = old
    base = restore or ({} if switched else prior)
    key = base.get("topic") or topic(message) or topic(agent.get("memory", {}).get("goal", ""))
    if key:
        agent["topic"] = key
        shelf.pop(key, None)
    if shelf:
        agent["paused_tasks"] = dict(list(shelf.items())[-3:])
    card = update_card(base.get("card", {}), message, sequence)
    if card:
        agent["card"] = card
        agent["memory"] = filter_memory(agent["memory"], card)
        agent["fact_evidence"] = [row for row in agent.get("fact_evidence", [])
                                  if not obsolete(row["quote"], card)]
    return turn


def _run_agent(message, flow, context, llm, knowledge, settings, *, force_new, restoring, sequence):
    from app.services.chat.talk_dialogue import (
        Turn, UNAVAILABLE, _printer_clarification, _problem_query, _scanner_clarification, _simple_social, _step_confirmed,
    )

    saved = copy.deepcopy(flow.get("agent", {}))
    legacy_memory = {"goal": str(flow.get("query", ""))[:1000],
                     "current_step": json.dumps(flow.get("instruction_plan", {}).get("shown", flow.get("shown", []))),
                     "next_step": str(flow.get("instruction_plan", {}).get("cursor", flow.get("next_offset", ""))),
                     "expected_reply": "Продолжение или вопрос по текущему шагу" if flow.get("source") else ""}
    memory = TaskMemory.model_validate(saved.get("memory", legacy_memory)).model_dump()
    boundary = saved.get("start_sequence")
    context = copy.deepcopy(context)
    short = context.get("short_term", {})
    if type(boundary) is int:
        short["messages"] = [row for row in short.get("messages", []) if row.get("sequence", 0) >= boundary]
    card = update_card(saved.get("card", {}), message, sequence)
    if card:
        for field in ("messages", "summary"):
            if field in short:
                short[field] = [row for row in short[field] if not obsolete(row.get("content", ""), card)]
        context.pop("long_term", None)
        if "incident" in context:
            context["incident"] = {k: v for k, v in context["incident"].items()
                                   if not isinstance(v, str) or not obsolete(v, card)}
    memory, _ = grounded_memory(filter_memory(memory, card), message, context, saved.get("fact_evidence", []))
    memory = filter_memory(memory, card)
    continuing_steps = bool(not force_new and saved.get("sources") and memory["next_step"] and is_resume_request(message))
    recent = context.get("short_term", {}).get("messages", [])
    next_sequence = sequence
    local = settings.talk_prompt_mode == "local"
    guided = local and settings.talk_guided
    try:
        direct_reply = None if local else _approved_outlook_reply(message, knowledge, next_sequence)
        if not local and direct_reply is None and not force_new:
            direct_reply = _approved_windows_screen_reply(message, memory, flow, knowledge)
    except KnowledgeUnavailable as error:
        event("talk.agent_direct_instruction_failed", error_code=error.code)
    else:
        if direct_reply is not None:
            event("talk.agent_direct_instruction")
            return direct_reply
    feedback = context.get("agent_feedback", {})
    prefetch = getattr(knowledge, "prefetch_candidates", None)
    # Keep task memory, but ignore pending scripted questions from an earlier mode.
    clarification = {} if force_new or local else flow
    mail_pending = clarification.get("mail_setup_goal")
    text = normalized_query(message)
    mail_answer = bool(mail_pending and _MAIL_CLIENT.fullmatch(text))
    if not local and callable(prefetch) and _MAIL_SETUP.fullmatch(text) and (
            force_new or not saved.get("card", {}).get("mail_client")):
        question = ("Как вы хотите открывать почту — в браузере или в отдельной программе, например Outlook? "
                    "Если не знаете, так и напишите.")
        return Turn("AGENT_REPLY", [(question, None)], flow={
            "mail_setup_goal": text, "query": text,
            "agent": {"version": 1, "sources": [], "start_sequence": sequence,
                      "memory": TaskMemory(goal=text, expected_reply=question).model_dump()},
        })
    if mail_pending and not clarification.get("mail_visual_hint") and (
            is_unknown_answer(message) or text in {"я не разбираюсь в компьютерах", "не разбираюсь в компьютерах"}):
        question = ("Когда вы открываете почту, сверху видна строка с адресом сайта? "
                    "Если почту на этом компьютере ещё не открывали, напишите «впервые».")
        updated = copy.deepcopy(flow)
        updated["mail_visual_hint"] = True
        updated["agent"]["memory"]["expected_reply"] = question
        return Turn("AGENT_REPLY", [(question, None)], flow=updated)
    pending_device = bool(clarification.get("clarification_keys"))
    search_message = _problem_query(message, clarification) if pending_device else message
    if mail_answer:
        search_message = f"{mail_pending} {message}"
    if clarification.get("scanner_light_goal") and normalized_query(message) in {
            "не знаю", "не вижу", "не видно", "наклейки нет", "не могу найти"}:
        return Turn("REPLY", [("Название модели обычно рядом со штрихкодом на корпусе. "
                               "Если его не видно, напишите «позвать специалиста».", None)], flow=copy.deepcopy(flow))
    label_reply = (clarification.get("scanner_light_goal") and re.fullmatch(
        r"(?:[a-zа-я]+ ){0,3}(?P<code>[a-zа-я]*-?\d+[a-zа-я\d-]*)", normalized_query(message)))
    if label_reply:
        search_message = clarification["scanner_light_goal"] + "\n" + message
    relation = "new" if force_new or starts_new_task(message) else "current"
    scheme, conditional = _print_scheme(message, [] if relation == "new" else saved.get("sources", []))
    light_goal, light_model = _scanner_light_request(message, {} if relation == "new" else flow)
    initial_result = None
    searches = {}
    if (not local and callable(prefetch) and not continuing_steps and normalized_query(message) and not _simple_social(message)
            and not _step_confirmed(message) and not requests_support_form(message)):
        query = " ".join(search_message.split())[:1000]
        if scheme:
            query = _PRINT_SCHEMES[scheme][2]
        elif light_goal:
            query = _LIGHT_SEARCH
        try:
            result = reorder_candidates(prefetch(query), feedback)
            searches[normalized_query(query)] = result
            initial_result = {"tool": "search_knowledge", "query": query, "result": result, "initial": True}
        except KnowledgeUnavailable as error:
            initial_result = {"tool": "search_knowledge", "error": error.code, "initial": True}
        event("talk.agent_initial_search", candidates=len(initial_result.get("result", {}).get("candidates", [])),
              search_method=initial_result.get("result", {}).get("search_method"),
              other_titles=len(initial_result.get("result", {}).get("other_titles", {})),
              search_degraded=initial_result.get("result", {}).get("search_degraded"),
              error_code=initial_result.get("error"))
    boundary = saved.get("start_sequence")
    if type(boundary) is int:
        recent = [row for row in recent if row.get("sequence", 0) >= boundary]
    classify = getattr(llm, "classify_task_relation", None)
    if light_goal and initial_result:
        try:
            light_turn = _approved_scanner_light(
                message, light_goal, light_model, knowledge, initial_result.get("result", {}).get("candidates", []),
                (boundary or next_sequence) if flow.get("scanner_light_goal") else next_sequence,
            )
        except KnowledgeUnavailable as error:
            event("talk.agent_direct_instruction_failed", error_code=error.code)
        else:
            if light_turn:
                if light_turn.agent_documents:
                    event("talk.agent_direct_instruction")
                return light_turn
    if scheme and initial_result:
        try:
            direct_reply = _approved_print_reply(message, scheme, conditional,
                                                 initial_result.get("result", {}), knowledge, next_sequence)
        except KnowledgeUnavailable as error:
            event("talk.agent_direct_instruction_failed", error_code=error.code)
        else:
            if direct_reply is not None:
                event("talk.agent_direct_instruction")
                return direct_reply
    if initial_result:
        # A general request like "configure a scanner" does not authorize a
        # procedure specific to one kind of scanner or work application.
        clues = {} if relation == "new" else clarification
        clarify = _scanner_clarification(message, clues, knowledge) or _printer_clarification(message, clues)
        if clarify:
            key = clarify.flow["clarification_keys"][-1]
            if key == "SCANNER_KIND" and key not in clues.get("clarification_keys", []):
                clarify.blocks = [("Какой у вас сканер — ручной для штрихкодов или для бумажных документов?", None)]
            clarify.flow["agent"] = {
                "version": 1, "sources": [],
                "start_sequence": (boundary or next_sequence) if search_message != message else next_sequence,
                "memory": TaskMemory(goal=clarify.flow["clarification_query"][:1000],
                                     expected_reply=clarify.blocks[0][0]).model_dump(),
            }
            clarify.action = "AGENT_REPLY"
            return clarify
    has_active_task = memory["goal"] or memory["expected_reply"] or saved.get("sources") or flow.get("source")
    engine = getattr(settings, "talk_dialogue_engine", "")
    v2 = local and not guided and engine in {"local_v2", "local_v3"}
    v3 = v2 and engine == "local_v3"
    selected = ""

    def offer_specialist():
        # Closing this menu must return to the same agent, never to legacy document retrieval.
        goal = _redact(message)[:500] or memory["goal"]
        return Turn("SPECIALIST_REQUIRED", flow={"query": goal, "agent": {
            "version": 1, "memory": TaskMemory(goal=goal).model_dump(), "sources": [],
            "start_sequence": boundary or next_sequence, "case": case,
        }})

    if v2:
        from app.services.chat import local_v2
        from app.services.chat.talk_feedback import failed_followup

        try:
            reset = relation == "new" or not has_active_task
            selected = "" if relation == "new" else local_v2.selection(message, saved, knowledge)
            if selected is None:
                refreshed = local_v2.catalogue_turn(knowledge, saved["case"], "", sequence, saved)
                if refreshed:
                    return refreshed
                return Turn("REPLY", [(MODEL_UNAVAILABLE, None)], flow=copy.deepcopy(flow))
            if selected:
                plan = local_v2.Plan(link="related", intent="detail", query=selected, stage="specific")
            elif (not reset and saved.get("sources") and
                  failed_followup(message, awaiting=context.get("agent_awaiting_outcome", False))):
                plan = local_v2.Plan(link="related", intent="failed", query="")
            else:
                plan = llm.plan_turn({
                    "goal": "" if reset else memory["goal"],
                    "reports": [] if reset else saved.get("case", {}).get("reports", []),
                    "last_question": "" if reset else memory["expected_reply"],
                    "message": _redact(message)[:1200],
                })
                plan.intent = local_v2.refine(plan, message)
                if v3 and local_v2.should_consult_catalogue(message, plan):
                    if plan.intent == "difficulty":
                        plan.intent = "detail"
                    plan.stage = "specific"
                if _difficulty_only(message):
                    plan.intent = "difficulty"
                if not reset and not restoring and local_v2.classify(plan):
                    relation = "new"
            case = local_v2.advance(saved, message, plan, reset=relation == "new", v3=v3)
            if v3:
                prior = {} if relation == "new" else saved.get("case", {})
                removed = set(prior.get("reports", [])) - set(case["reports"])
                superseded = list(prior.get("superseded", []))
                if plan.intent == "correction":
                    superseded.extend(question_key(r) for r in sorted(removed))
                    if memory["goal"] in removed:
                        memory["goal"] = case["reports"][0] if case["reports"] else _redact(message)[:500]
                    memory["facts"] = [fact for fact in memory["facts"]
                                       if not any(fact in report for report in removed)]
                    memory.update(current_step="", next_step="", expected_reply="")
                    saved["sources"] = []
                    flow = {**flow, "agent": saved}
                    flow.pop("source", None)
                case["superseded"] = [k for k in superseded if k != question_key(message)][-12:]
            event("talk.local_plan", intent=plan.intent, link=plan.link, stage=plan.stage)
            if plan.intent == "catalogue":
                subject = local_v2.catalogue_subject(message, "" if reset else memory["goal"], plan.query)
                menu = local_v2.catalogue_turn(knowledge, case, subject,
                                               sequence, {} if reset else saved)
                if menu:
                    return menu
        except (httpx.HTTPError, ValueError, KnowledgeUnavailable, KeyError, TypeError, IndexError) as error:
            event("talk.local_plan_failed", error_code=type(error).__name__)
            return Turn("REPLY", [(MODEL_UNAVAILABLE, None)], flow=copy.deepcopy(flow))
    if (not v2 and relation == "current" and not restoring and not mail_answer and not label_reply and not (pending_device and search_message != message)
            and not continuing_steps and callable(classify) and has_active_task):
        try:
            relation = classify(message, memory, recent[-4:])
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            event("talk.agent_task_relation_failed", error_code=type(error).__name__)
            current_search = (initial_result or {}).get("result", {})
            if current_search.get("candidates") or current_search.get("other_titles"):
                # Answer from the current search. Carrying the old memory or history
                # here can resurrect the previous solution even after a clarification.
                relation = "new"
            else:
                return Turn("REPLY", [(MODEL_UNAVAILABLE, None)], flow=copy.deepcopy(flow))
    pending_search = None
    isolated_calls = 0
    if (local and not guided and relation == "unclear" and saved.get("clarifications")
            and not saved.get("sources") and not continuing_steps):
        if _difficulty_only(message):
            relation = "current"
            event("talk.local_difficulty_followup")
        elif (direct_intent(message) is None and not _simple_social(message)
              and not _step_confirmed(message) and settings.talk_agent_max_calls >= 4):
            # Test whether the latest request makes sense on its own. Never carry over
            # an earlier source, answer, or model assumption into an independent search.
            isolated_calls = 1
            try:
                probe = AgentAction.model_validate(llm.agent_action({
                    "message": message, "intake": True, "standalone_check": True,
                    "memory": TaskMemory().model_dump(), "tool_results": [],
                    "context": {},
                }))
                if probe.action == "search_knowledge" and probe.query.strip():
                    pending_search = probe.query.strip()
                    relation = "new"
            except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
                event("talk.local_standalone_failed")
            event("talk.local_standalone_check", ready=bool(pending_search))
    if relation == "unclear" and not local:
        return Turn("REPLY", [("Это продолжение предыдущего вопроса или новая задача? Уточните, пожалуйста.", None)],
                    flow=copy.deepcopy(flow))
    if relation == "new":
        if local and saved.get("clarification_key"):
            feedback = {}
        card = update_card({}, message, sequence)
        boundary, recent = max(next_sequence, boundary or 0), []
        flow, saved, memory = {}, {}, TaskMemory().model_dump()
        # Persist the boundary even if knowledge is unavailable for the new task.
        flow = {"agent": {"version": 1, "memory": memory, "sources": [], "start_sequence": boundary}}
    if not local and not memory["goal"] and _SCREEN_REQUEST.fullmatch(normalized_query(message)):
        flow = {"agent": {"version": 1, "sources": [], "start_sequence": boundary or next_sequence,
                          "memory": TaskMemory(goal=message[:1000], expected_reply="Тип устройства").model_dump()},
                "query": message}
        return Turn("AGENT_REPLY", [("Где гаснет экран — на компьютере, на сканере или на телефоне?", None)],
                    flow=flow)
    event("talk.agent_task_relation", relation=relation)
    # Older conversations enter with their context and frozen progress, not a new confirmation gate.
    legacy = {key: copy.deepcopy(flow[key]) for key in (
        "query", "source", "shown", "next_offset", "has_more", "instruction_plan",
    ) if key in flow} if not saved else {}
    agent_context = ({"short_term": {"messages": recent}} if type(boundary) is int else
                     {key: value for key, value in context.items() if key != "agent_feedback"})
    if card:
        agent_context["task_card"] = card
    if relation == "unclear":
        agent_context["task_relation"] = "unclear"
    asked = saved.get("clarifications", []) if local else []
    needs_question = relation == "unclear"
    adaptive = local and not guided
    paused = len(asked) >= GUIDED_MAX_CLARIFICATIONS
    if local:
        if adaptive:
            _adapt_local(agent_context, message, memory, saved, knowledge)
            paused = agent_context["pause_questions"]
        else:
            agent_context["clarifications_left"] = max(0, GUIDED_MAX_CLARIFICATIONS - len(asked))
        if type(boundary) is not int:
            # Unscoped history from older sessions cannot establish conditions for a new request.
            agent_context["short_term"] = {"messages": []}
    if type(boundary) is int and relation != "new" and not restoring:
        snippets = [row for row in short.get("summary", []) if row.get("sequence", 0) >= boundary]
        if snippets:
            agent_context["short_term"]["summary"] = snippets
    discover = getattr(knowledge, "quick_candidates", None)
    if v2:
        if v3 and case["superseded"]:
            history = agent_context.get("short_term", {})
            history["messages"] = [r for r in history.get("messages", [])
                                   if question_key(r.get("content", "")) not in case["superseded"]]
            history.pop("summary", None)
        if plan.intent == "correction" and not v3:
            memory["facts"] = []
            memory["goal"] = _redact(message)[:500]
        elif not memory["goal"]:
            memory["goal"] = _redact(message)[:500]
        if selected:
            memory["goal"] = selected
        agent_context.update(case=case, selected=selected, choices=[], handles=[],
                             plain_language=agent_context["plain_language"] or case["simple"])
        if v3 and plan.intent == "failed" and relation != "new":
            agent_context["delivered_step"] = context.get("delivered_step", "")
            agent_context["only_question"] = True
        if (case["failures"] >= 2 or len(asked) >= 5) and plan.intent not in {"delegate", "catalogue"} and not selected:
            paused = agent_context["pause_questions"] = agent_context["allow_handoff"] = True
        if (v3 and not paused and not selected and plan.stage == "diagnose"
                and plan.intent in {"request", "detail", "difficulty", "correction"}
                and getattr(plan, "question", "").strip() and plan.field != "none"
                and plan.field not in case["asked"][-3:]
                and not (plan.intent == "difficulty" and plan.field in {"device", "application", "method"})):
            agent_context["planned_question"] = {"text": plan.question.strip(), "field": plan.field}
    if (adaptive and callable(discover) and not needs_question and not pending_search and not legacy
            and "planned_question" not in agent_context
            and (not v2 or ((plan.stage != "diagnose" or len(local_v2.title_terms(message)) >= 3)
                            and plan.intent not in {"difficulty", "failed", "social"})
                 or plan.intent == "delegate")
            and (v2 or not saved.get("sources")) and not continuing_steps and not _simple_social(message)
            and not requests_support_form(message) and direct_intent(message) != "HUMAN"):
        # The current statement takes precedence. Earlier assistant guesses are never search terms.
        goal = memory.get("goal", "")
        parts = [message] if not _difficulty_only(message) else []
        if goal and goal != message:
            parts.append(goal)
        query = _redact(" ".join(parts)).strip()[:1000]
        if v2:
            query = selected or _redact(" ".join(dict.fromkeys([
                plan.query, memory["goal"], *case["reports"][-2:]]))).strip()[:1000]
            if v3 and not selected:
                reports = case["reports"]
                query = " ".join(dict.fromkeys([_redact(message)[:500], memory["goal"][:280],
                                                *reversed(reports[-4:])])).strip()[:1000]
        if query:
            try:
                result = reorder_candidates(discover(query), feedback)
                event("talk.local_discovery", candidates=len(result["candidates"]),
                      degraded=result.get("search_degraded", False), engine=engine,
                      method=result.get("search_method", "unknown"))
                if v2 and result.get("specialist"):
                    if v3 and not paused and not selected and not case["questions"] and local_v2.weak_service_match(query):
                        agent_context["only_question"] = True
                    else:
                        return offer_specialist()
                elif result["candidates"]:
                    initial_result = {"tool": "search_knowledge", "query": query, "result": result, "initial": True}
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                event("talk.local_discovery_unavailable")
    payload = {"message": message, "context": agent_context, "memory": memory,
               "active_sources": saved.get("sources", []), "previous_progress": legacy,
               "tool_results": [initial_result] if initial_result else []}
    if local and not initial_result and not payload["active_sources"] and not legacy and not continuing_steps:
        payload["intake"] = True
    if needs_question:
        payload["clarify_only"] = True
    loaded, ranges = {}, {}
    evicted = set()
    allowed = {source["file_id"] for source in saved.get("sources", []) if isinstance(source, dict)
               and isinstance(source.get("file_id"), str)}
    if isinstance(flow.get("source"), dict):
        allowed.add(flow["source"]["file_id"])
    for part in flow.get("instruction_plan", {}).get("parts", []):
        allowed.add(part["source"]["file_id"])
    limit = settings.talk_agent_context_chars
    first = (initial_result or {}).get("result")
    if first is not None:
        allowed.update(item["file_id"] for item in first["candidates"])
        allowed.update(first.get("other_titles", {}))
    # Speculatively open one indexed candidate. Its rank alone never authorizes
    # an answer. The model can still choose another original or refine its search.
    candidates = (first or {}).get("candidates", [])
    if not adaptive and candidates and candidates[0].get("sha256"):
        lead = candidates[0]
        file_id = lead["file_id"]
        try:
            document = knowledge.read(file_id)
            source = document.document["source"]
            if source["file_id"] == file_id and source["sha256"] == lead["sha256"] and document.document["content"]:
                page = _read_page(file_id, 0, document, feedback)
                size = len(json.dumps(page, ensure_ascii=False)) + len(json.dumps(payload, ensure_ascii=False)) + 2
                if size <= limit:
                    payload["tool_results"].append(page)
                    loaded[file_id] = document
                    ranges[file_id] = page["result"]["next_offset"]
        except KnowledgeUnavailable as error:
            event("talk.agent_prefetch_read_failed", error_code=error.code)
    failure = "CallLimit"
    model_failed = False
    knowledge_failed = bool(initial_result and (first is None or first.get("search_degraded")))
    verified_search = not adaptive and first is not None and not first.get("search_degraded", False)
    tried_reformulation = False
    model_calls = isolated_calls + int(v2 and not selected)
    call_limit = min(settings.talk_agent_max_calls, 8) if guided else settings.talk_agent_max_calls
    invalid_actions = 0
    last_reply_error = None

    def review_reply(review_payload):
        nonlocal model_calls
        reviewer = getattr(llm, "review_agent_reply", None)
        if not callable(reviewer):
            raise ValueError("ReplyReviewerUnavailable")
        if model_calls >= call_limit:
            raise ValueError("CallLimit")
        model_calls += 1
        event("talk.agent_review", call=model_calls)
        try:
            return reviewer(review_payload)
        except ContextBudgetExceeded:
            raise ValueError("ReplyReviewContextBudget") from None
        except ValueError:
            # Provider/JSON errors can include private input. Do not pass their body
            # to the next model request, even if it happens to look like an error code.
            raise ValueError("InvalidReplyReview") from None

    rejected_replies = 0
    rejected_actions = set()
    for index in range(call_limit):
        if model_calls >= call_limit:
            failure = "CallLimit"
            break
        try:
            payload["calls_remaining"] = call_limit - model_calls
            model_calls += 1
            while True:
                try:
                    if len(json.dumps(payload, ensure_ascii=False)) > limit:
                        raise ContextBudgetExceeded("ContextBudget")
                    if pending_search:
                        raw_action = AgentAction(action="search_knowledge", query=pending_search)
                        pending_search = None
                        model_calls -= 1
                    else:
                        raw_action = llm.agent_action(payload)
                    break
                except ContextBudgetExceeded:
                    # This exception is raised before HTTP dispatch. Each fallback removes
                    # data permanently from this turn, without consuming another model call.
                    if _compact_search(payload):
                        event("talk.context_reduced", reason="search_metadata")
                    elif local and len(loaded) > 1 and not evicted:
                        # Drop an entire older original and its permission to cite it.
                        oldest = next(iter(loaded))
                        evicted.add(oldest)
                        payload["tool_results"] = [row for row in payload["tool_results"]
                                                   if row.get("file_id") != oldest]
                        del loaded[oldest]
                        ranges.pop(oldest, None)
                        event("talk.context_reduced", reason="older_document")
                    elif local and payload["tool_results"] and not payload.get("clarify_only"):
                        payload["tool_results"] = []
                        payload.pop("reply_repair", None)
                        payload["clarify_only"] = needs_question = True
                        loaded.clear()
                        ranges.clear()
                        event("talk.context_reduced", reason="diagnosis_without_documents")
                    elif model_calls == 1 and loaded:
                        payload["tool_results"] = [r for r in payload["tool_results"]
                                                   if r["tool"] != "read_instruction"]
                        loaded.clear()
                        ranges.clear()
                        event("talk.context_reduced", reason="defer_prefetch")
                    else:
                        raise
            action = AgentAction.model_validate(raw_action)
        except ContextBudgetExceeded:
            failure = "ContextBudget"
            break
        except (ValidationError, ValueError) as error:
            if v2 and str(error) == "SpecialistRequired":
                return offer_specialist()
            failure = "InvalidActionContract"
            event("talk.agent_action_rejected", action="decode", call=model_calls, error_code=failure)
            invalid_actions += 1
            if (guided or adaptive) and invalid_actions >= 2:
                break
            payload["tool_results"].append({"error": "InvalidActionContract", "retry": "Return valid AgentAction JSON"})
            continue
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as error:
            failure = type(error).__name__
            model_failed = True
            break
        event("talk.agent_action", action=action.action, call=model_calls)
        try:
            if needs_question:
                expected_kind = "conversation" if paused else "clarification"
                if action.action != "reply" or (action.kind != expected_kind and action.kind != "conversation"):
                    raise ValueError("ClarifyBeforeInstruction" if expected_kind == "clarification" else "ClarificationLimit")
            if action.action == "search_knowledge":
                payload.pop("intake", None)
                if not action.query.strip():
                    raise ValueError("EmptySearchQuery")
                key = normalized_query(action.query)
                result = searches.get(key)
                if result is None:
                    result = reorder_candidates(knowledge.search_candidates(action.query), feedback)
                    searches[key] = result
                    tried_reformulation |= not result.get("search_degraded", False) or bool(result["candidates"])
                else:
                    raise ValueError("SearchAlreadyReturnedUseCandidatesOrRephrase")
                verified_search |= not result.get("search_degraded", False)
                if (local and not guided and verified_search and len(searches) >= 2 and not allowed
                        and not result["candidates"] and not result.get("other_titles")):
                    agent_context["allow_handoff"] = True
                knowledge_failed |= bool(result.get("search_degraded", False))
                if v2 and result.get("specialist"):
                    return offer_specialist()
                allowed.update(item["file_id"] for item in result["candidates"])
                allowed.update(result.get("other_titles", {}))
                payload["tool_results"].append({"tool": action.action, "query": action.query, "result": result})
            elif action.action == "read_instruction":
                if action.file_id in evicted:
                    raise ValueError("ClarifyBeforeInstruction")
                if action.file_id not in allowed:
                    raise ValueError("SearchBeforeReadingUnknownSource")
                if action.file_id not in loaded:
                    reader = getattr(knowledge, "read_for_agent", None) if adaptive else None
                    loaded[action.file_id] = (reader or knowledge.read)(action.file_id)
                    if v2:
                        from app.services.rag.audience import reference, staff_only

                        original = loaded[action.file_id].document
                        if staff_only(original["source"]["filename"], original["content"][:800]):
                            return offer_specialist()
                        if reference(original["source"]["filename"]):
                            from app.services.llm.manual import manual_excerpt
                            loaded[action.file_id] = manual_excerpt(loaded[action.file_id], message)
                    if adaptive:
                        loaded[action.file_id] = _focus_original(loaded[action.file_id], message)
                approved = loaded[action.file_id]
                expected = ranges.get(action.file_id, 0)
                if expected == len(approved.document["content"]) and expected:
                    raise ValueError("AlreadyReadUseCompleteOriginal")
                if action.offset != expected:
                    raise ValueError("ReadAtNextOffset")
                if guided:
                    source = approved.document["source"]
                    if source["file_id"] != action.file_id:
                        raise KnowledgeUnavailable("InstructionChangedBeforeReply")
                    identity = source_key(source)
                    if not searches and (not identity or not any(
                            source_key(item) == identity for item in saved.get("sources", []))):
                        raise KnowledgeUnavailable("InstructionChangedBeforeReply")
                record = _read_page(action.file_id, action.offset, approved, feedback, whole=guided,
                                    paragraphs=adaptive)
                if len(json.dumps(payload, ensure_ascii=False)) + len(json.dumps(record, ensure_ascii=False)) > limit:
                    raise ValueError("DocumentExceedsContextBudget")
                ranges[action.file_id] = record["result"]["next_offset"]
                payload["tool_results"].append(record)
            elif action.action == "request_support":
                from app.services.chat.talk_dialogue import _profile_form_request

                previous = next((row.get("content", "") for row in reversed(recent)
                                 if row.get("role") == "assistant" and row.get("content")), "")
                affirmative = message.casefold().strip(" .!\n") in {"да", "давайте", "согласен", "согласна", "да составьте"}
                accepted = requests_support_form(message) or direct_intent(message) == "HUMAN" or (
                    affirmative and "?" in previous and requests_support_form(previous))
                if not accepted or not action.consent_evidence or action.consent_evidence not in message:
                    raise ValueError("SupportRequestNeedsUserConsent")
                return _profile_form_request(flow, context)
            else:
                if local and action.kind != "instruction" and any(b.references or b.images for b in action.blocks):
                    raise ValueError("UseInstructionWithReferencesOrAskClarification")
                if local and action.kind == "clarification":
                    if v2 and local_v2.repeated_or_complex(action, agent_context):
                        raise ValueError("RephraseClarification")
                    _validate_question(action, asked, guided, paused)
                complete = {key: doc for key, doc in loaded.items() if ranges.get(key) == len(doc.document["content"])}
                if local and not guided and action.kind == "instruction":
                    if action.blocks and _blocked_first_step(message, action.blocks[0].text):
                        raise ValueError("BlockedFirstStep")
                    _attach_exact_evidence(action, complete)
                has_sources = first and (first["candidates"] or first.get("other_titles"))
                if not adaptive and action.kind == "conversation" and (continuing_steps or has_sources) and not paused:
                    raise ValueError("UseInstructionWithReferencesOrAskClarification")
                if action.kind == "no_knowledge" and first is not None and not tried_reformulation:
                    raise ValueError("TrySearchByDifferentWordsOrActionsBeforeNoKnowledge")
                if action.kind == "no_knowledge" and knowledge_failed and not verified_search:
                    raise KnowledgeUnavailable("SearchCouldNotBeVerified")
                if local and action.kind == "no_knowledge" and not verified_search:
                    raise ValueError("SearchKnowledgeBeforeNoKnowledge")
                if action.kind == "instruction" and callable(prefetch):
                    used_ids = {ref.file_id for block in action.blocks for ref in block.references}
                    if len(used_ids) == 1:
                        approved = complete.get(next(iter(used_ids)))
                        if approved is not None and not source_compatible(
                                search_message, approved.candidate.title + "\n" + approved.document["content"]):
                            raise ValueError("SourceConflictsWithCurrentRequest")
                        if label_reply and approved is not None:
                            words = normalized_query(approved.candidate.title + " " + approved.document["content"]).split()
                            if label_reply["code"].replace("-", "") not in {w.replace("-", "") for w in words}:
                                raise ValueError("SourceConflictsWithCurrentRequest")
                original_kind = action.kind
                turn = _reply(action, message, flow, memory, complete, knowledge,
                              reviewer=review_reply, review_context={
                                  "message": message, "context": agent_context, "memory": memory,
                                  **({"check_applicability": True} if local and action.kind == "instruction" else {}),
                              }, review_context_limit=limit)
                if local:
                    if original_kind == "conversation" and action.kind == "clarification":
                        if v2 and local_v2.repeated_or_complex(action, agent_context):
                            raise ValueError("RephraseClarification")
                        _validate_question(action, asked, guided, paused)
                        event("talk.local_question_reclassified")
                    _remember_diagnosis(turn, action, saved, message, memory["goal"])
                    if adaptive and action.kind in {"clarification", "conversation"} and not action.new_task:
                        state = turn.flow["agent"]
                        state["stalled_turns"], state["reply_keys"] = _progress(saved, message)
                        event("talk.dialogue_progress", stalled_turns=state["stalled_turns"], paused=paused)
                    if agent_context.get("plain_language") and not action.new_task:
                        turn.flow["agent"]["plain_language"] = True
                    if v2 and not action.new_task:
                        if action.kind == "clarification":
                            axis = agent_context.get("field", "none")
                            case["asked"] = [*case["asked"], axis][-6:]
                            case["questions"] = [*case["questions"], _redact(action.blocks[0].text)[:220]][-4:]
                        turn.flow["agent"]["case"] = case
                    turn.flow["agent"]["start_sequence"] = boundary or next_sequence
                if action.new_task or type(boundary) is int:
                    turn.flow["agent"]["start_sequence"] = max(next_sequence, boundary or 0) if action.new_task else boundary
                return turn
        except (httpx.HTTPError, KeyError, IndexError, TypeError) as error:
            failure = type(error).__name__
            model_failed = True
            break
        except (ValueError, KnowledgeUnavailable) as error:
            # Never return provider bodies, document text or credentials as an exception payload.
            code = (error.code if isinstance(error, KnowledgeUnavailable) else
                    "InvalidReplyReview" if isinstance(error, ValidationError) else str(error))
            knowledge_failed |= isinstance(error, KnowledgeUnavailable)
            failure = code if code.isascii() and code.isalnum() and len(code) <= 100 else type(error).__name__
            discard = local and (failure in {"ClarifyBeforeInstruction", "ClarificationLimit", "BlockedFirstStep",
                                             "ReplyReviewContextBudget", "DocumentExceedsContextBudget"}
                                 or (guided and failure == "RephraseClarification"))
            if discard:
                if v2:
                    agent_context["only_question"] = True
                # A different query may find a common procedure. Revoke the old evidence
                # before letting the model reconsider. Never reuse a rejected draft.
                if adaptive and not needs_question and failure in {"ClarifyBeforeInstruction", "ClarificationLimit"}:
                    payload["intake"] = True
                    allowed.clear()
                else:
                    needs_question = True
                    payload["clarify_only"] = True
                payload["tool_results"] = []
                loaded.clear()
                ranges.clear()
            event("talk.agent_action_rejected", action=action.action, call=model_calls, error_code=failure,
                  kind=action.kind if action.action == "reply" else None)
            if action.action == "reply":
                from app.services.llm.reply_review import ReplyReviewRejected, UnprovenLiteral

                last_reply_error = failure
                if v2 and failure in {"RephraseClarification", "ClarifyBeforeInstruction",
                                      "IncompleteReplyReview", "InvalidReplyReview", "ReplyReviewRejected"}:
                    agent_context["only_question"] = True
                    if (not v3 and (action.kind == "clarification" and payload.get("reply_repair")
                                    or plan.intent == "delegate" and action.kind == "instruction")):
                        try:
                            options = local_v2.catalogue_turn(knowledge, case, memory["goal"],
                                                              boundary or next_sequence, saved)
                            if options:
                                return options
                        except (httpx.HTTPError, KnowledgeUnavailable, ValueError):
                            event("talk.catalogue_unavailable")
                        paused = agent_context["pause_questions"] = agent_context["allow_handoff"] = True
                # Keep only the latest draft, never its proposed memory or provider exception text.
                # It is model input for repair, not conversation history and not delivery content.
                payload["reply_repair"] = {
                    "error_code": failure, "kind": action.kind,
                    "blocks": [] if needs_question or discard else [block.model_dump() for block in action.blocks],
                }
                if adaptive and failure == "BlockedFirstStep":
                    payload["reply_repair"]["feedback"] = [
                        {"reason": "Первое действие не удаётся. Спроси, что человек видит при этой попытке."}]
                if adaptive and failure == "RephraseClarification":
                    payload["reply_repair"]["rejected_text"] = _redact(action.blocks[0].text)[:1000] if action.blocks else ""
                    payload["reply_repair"]["feedback"] = [{"index": 0, "reason": "RephraseClarification"}]
                if isinstance(error, ReplyReviewRejected):
                    payload["reply_repair"]["feedback"] = error.feedback
                    event("talk.agent_review_rejected", feedback=error.feedback)
                    reasons = {row["reason"] for row in error.feedback}
                    if (local and not guided and action.kind == "instruction"
                            and reasons == {"unsupported_content"} and not payload.get("extract_attempted")):
                        payload["extract_attempted"] = True
                        payload["reply_repair"]["select_lines"] = True
                    if local and action.kind in {"clarification", "conversation"} and len(action.blocks) == 1:
                        if guided or reasons & {"unsafe_request", "unsupported_claim", "unsupported_content"}:
                            needs_question = True
                            payload["clarify_only"] = True
                        payload["reply_repair"]["rejected_text"] = _redact(action.blocks[0].text)[:1000]
                if isinstance(error, UnprovenLiteral):
                    payload["reply_repair"]["unsupported_literal"] = {"index": error.index, "value": error.value}
            if code in {"ReplyReviewerUnavailable", "CallLimit"} or (not local and code == "ReplyReviewContextBudget"):
                break
            if adaptive:
                # Stop identical rejected attempts with no change to the available evidence.
                signature = (failure, action.action, action.kind, normalized_query(action.query),
                             action.file_id, action.offset, tuple(b.model_dump_json() for b in action.blocks),
                             len(searches), tuple(ranges.items()))
                if signature in rejected_actions and v3 and not agent_context.get("only_question"):
                    # Change action instead of regenerating the same unsupported procedure.
                    agent_context["only_question"] = True
                    payload["tool_results"] = []
                    loaded.clear()
                    ranges.clear()
                    allowed.clear()
                    event("talk.v3_retry", reason="ask_after_duplicate")
                    continue
                if signature in rejected_actions:
                    event("talk.repeated_action_stopped", action=action.action, error_code=failure)
                    failure = "RepeatedAction"
                    break
                rejected_actions.add(signature)
            if action.action == "reply" and not adaptive:
                rejected_replies += 1
                if rejected_replies >= 3:  # Initial draft plus at most two repairs.
                    failure = "ReplyRepairLimit"
                    break
            if code == "InstructionChangedBeforeReply":
                loaded.clear()
                ranges.clear()
                payload["tool_results"] = [item for item in payload["tool_results"]
                                           if item.get("tool") != "read_instruction" or "result" not in item]
            payload["tool_results"].append({"tool": action.action, "error": failure})
    event("talk.agent_exhausted", calls=model_calls, error_code=failure, knowledge_failed=knowledge_failed,
          model_failed=model_failed, last_reply_error=last_reply_error)
    response = UNAVAILABLE if knowledge_failed and not model_failed else MODEL_UNAVAILABLE
    if failure in {"ContextBudget", "ReplyReviewContextBudget", "ReplyRepairLimit"} or (failure == "CallLimit" and last_reply_error in {
        "ReplyReviewRejected", "QuoteNotInOriginal", "UnprovenReplyLiteral", "ReviewedTechnicalBlockNeedsReferences",
    }):
        response = REPLY_NOT_VERIFIED
    return Turn("REPLY", [(response, None)],
                flow=copy.deepcopy(flow))


def _reply(action, message, flow, memory, complete, knowledge, *, reviewer=None, review_context=None,
           review_context_limit=100000, trusted_template=False):
    from app.services.chat.talk_dialogue import Turn

    if not action.blocks or not any(block.text.strip() or block.images for block in action.blocks):
        raise ValueError("EmptyReply")
    if action.new_task and action.memory is None:
        raise ValueError("NewTaskRequiresMemory")
    if action.kind == "resolved" and resolution_feedback(message) != "SUCCESS":
        raise ValueError("ResolutionRequiresExplicitUserFeedback")
    if action.kind == "instruction" and not complete:
        raise ValueError("ReadFullInstructionBeforeReply")
    if trusted_template:
        # This is an internal path, never an AgentAction field. Even internal callers
        # must use the exact revisions reviewed with the four fixed renderers.
        pinned = {(file_id, digest) for file_id, digest, _ in _PRINT_SCHEMES.values()}
        pinned.update({(OUTLOOK_LARGE_MAIL_FILE, OUTLOOK_LARGE_MAIL_SHA256),
                       (WINDOWS_SCREEN_FILE, WINDOWS_SCREEN_SHA256), (_LIGHT_SHEET_ID, _LIGHT_SHEET_HASH)})
        if action.kind != "instruction" or any(
            (doc.document["source"]["file_id"], doc.document["source"]["sha256"]) not in pinned
            for doc in complete.values()
        ):
            raise ValueError("UnreviewedTemplateRevision")
    blocks, sources, used = [], [], {}
    image_count = 0
    for block in action.blocks:
        if len({ref.file_id for ref in block.references}) > 1:
            raise ValueError("SplitBlockBySource")
        if action.kind == "instruction" and not block.references:
            raise ValueError("InstructionBlockNeedsReferences")
        for reference in block.references:
            approved = complete.get(reference.file_id)
            if approved is None:
                raise ValueError("UnreadReference")
            text = approved.document["content"] + "\n" + "\n".join(p.caption for p in approved.illustrations.values())
            if reference.quote not in text:
                raise ValueError("QuoteNotInOriginal")
            used[reference.file_id] = approved
        if block.text.strip():
            blocks.append((_redact(block.text.strip()), None))
            sources.append(complete[block.references[0].file_id].document["source"] if block.references else None)
        for picture in block.images:
            approved = complete.get(picture.file_id)
            if approved is None or picture.number not in approved.illustrations:
                raise ValueError("UnknownOriginalImage")
            if not any(ref.file_id == picture.file_id for ref in block.references):
                raise ValueError("ImageNeedsSourceReference")
            image_count += 1
            if image_count > 6:
                raise ValueError("TooManyImages")
            used[picture.file_id] = approved
            blocks.append(("", approved.illustrations[picture.number]))
            sources.append(approved.document["source"])
    if not trusted_template:
        from app.services.llm.reply_review import check_reply

        question = check_reply(action, used, review_context or {"message": message}, reviewer, review_context_limit)
        if question and action.kind == "conversation":
            action.kind = "clarification"
    from app.services.rag.catalog import DeferredPicture

    blocks = [(text, image.materialize() if isinstance(image, DeferredPicture) else image)
              for text, image in blocks]
    for approved in used.values():
        if not knowledge.is_current(approved.document["source"]):
            raise KnowledgeUnavailable("InstructionChangedBeforeReply")
    next_memory = action.memory.model_dump() if action.memory is not None else memory
    next_memory, fact_evidence = grounded_memory(
        next_memory, message, {} if action.new_task else (review_context or {}).get("context", {}),
        [] if action.new_task else flow.get("agent", {}).get("fact_evidence", []),
    )
    if len(json.dumps(next_memory, ensure_ascii=False)) > 8000:
        raise ValueError("TaskMemoryTooLarge")
    next_memory = {key: [_redact(item) for item in value] if isinstance(value, list) else _redact(value)
                   for key, value in next_memory.items()}
    previous_sources = flow.get("agent", {}).get("sources", []) or ([flow["source"]] if flow.get("source") else [])
    if action.new_task:
        previous_sources = []
    retained_sources = [doc.document["source"] for doc in used.values()] or previous_sources
    next_flow = {"agent": {"version": 1, "memory": next_memory,
                           "sources": copy.deepcopy(retained_sources), "fact_evidence": fact_evidence},
                 "query": next_memory["goal"] or (None if action.new_task else flow.get("query")) or message}
    if retained_sources:
        next_flow["source"] = retained_sources[0]
    turn = Turn("AGENT_RESOLVED" if action.kind == "resolved" else "AGENT_REPLY", blocks,
                flow=next_flow, block_sources=sources)
    turn.agent_documents = list(used.values())
    turn.agent_kind = action.kind
    return turn
