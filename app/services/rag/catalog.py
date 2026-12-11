"""Persistent, source-grounded instruction discovery and verified parse caching."""

import copy
import hashlib
import io
import json
import math
import re
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta, timezone
from threading import Lock
from weakref import WeakKeyDictionary
from zipfile import ZipFile

from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import load_only

from app.models import KnowledgeIndex, KnowledgeIndexImage, now
from app.services.rag.documents import Illustration
from app.services.rag.evidence import build_evidence_registry
from app.services.rag.interface import Candidate
from app.services.rag.query import _terms, catalog_search_terms, normalized_query
from integrations.openwebui.approved_instruction_images import MAX_SOURCE_BYTES, W, WP, _member, _validate_archive, _xml

PARSER_VERSION = "source-catalog-v8"
_WARNING = re.compile(r"\b(?:внимание|осторожно|предупреждение|нельзя|запрещено|"
                      r"не\s+(?:удаляйте|сканируйте|выключайте|отключайте))\b", re.I)
_PREREQUISITE = re.compile(r"^(?:перед\s+(?:началом|настройкой|работой)|предварительн\w*|"
                           r"необходим\w*|требовани\w*|требуется|убедитесь|для\s+работы\s+понадобится)\b", re.I)
_CONDITION = re.compile(r"\b(?:если|когда|при\s+(?:первом|повторном)|для\s+(?:одного|двух)|"
                        r"перед\s+(?:началом|настройкой|работой))\b", re.I)
_EQUIPMENT = re.compile(r"\b(?:сканер\w*|принтер\w*|термопринтер\w*|терминал\w*|тсд|мфу|"
                        r"компьютер\w*|считывател\w*|маршрутизатор\w*)\b", re.I)
_APPLICATION = re.compile(r"\b(?:программ\w*|приложени\w*|сервис\w*|учетн\w*\s+запис\w*|"
                          r"учётн\w*\s+запис\w*)\b", re.I)
_SEQUENTIAL_HEADING = re.compile(r"^(?:(?:шаг|step|этап)\s*(?:№\s*)?\d+\b|\d+[.)](?:\s|$))", re.I)
_ILLUSTRATION_HEADING = re.compile(
    r"(?:фото|фотографии|иллюстрации|изображения|скриншоты)(?:\s+и\s+пояснения)?|"
    r"(?:photos|photographs|illustrations|images|screenshots)(?:\s+and\s+(?:explanations|captions))?", re.I,
)
_CONDITIONAL_METHOD = re.compile(
    r"^(?P<condition>(?:если|if)\b[\s\S]*?)(?P<method>"
    r"\b(?:отдельн\w*|альтернативн\w*|друг\w*)\s+(?:способ\w*|метод\w*|вариант\w*)\b|"
    r"\b(?:separate|alternative|another)\s+(?:method|procedure|way)\b)", re.I,
)
_EXCLUSIVE_METHODS = re.compile(
    r"\b(?:выберите|используйте|примените|выполните)\s+(?:только\s+)?один\s+"
    r"(?:из\s+(?:следующих\s+)?)?(?:способ\w*|метод\w*|вариант\w*)\b|"
    r"\b(?:choose|select|use)\s+(?:only\s+)?one\s+(?:of\s+(?:the\s+)?(?:following\s+)?)?"
    r"(?:methods?|options?|alternatives?|procedures?)\b", re.I,
)
_METHOD_HEADING = re.compile(r"^(?:способ|метод|вариант|method|option|alternative)\s*(?:№\s*)?\d+\b", re.I)
_PROCEDURE_SCOPE_METADATA = ("parent_group_id", "condition_section_id", "condition_text",
                             "exclusive_set_id", "exclusive_parent_group_id", "exclusive_choice_section_id")
_IMAGE_SCOPE_METADATA = (*_PROCEDURE_SCOPE_METADATA, "scope_ambiguous", "scope_group_ids")
_CAPTION_LABEL = re.compile(r"^(?:иллюстрация|фото|рисунок|figure|photo)\s*\d+[.)]?\s*", re.I)
_NUMBERED_CHAPTER = re.compile(r"^[1-9]\d?(?:\.\d{1,2}){1,4}\.?\s+(?P<title>[^\W\d_]{3,}\b[^\n]{0,150})$", re.U)
_MEASUREMENT_LABEL = re.compile(
    r"^(?:mm|cm|mm/s|dpi|ppm|volts?|watts?|seconds?|мкм|мм|см|кг|мс|"
    r"миллиметр(?:а|ов|ы)?|сантиметр(?:а|ов|ы)?|метр(?:а|ов|ы)?|вольт(?:а|ов)?|"
    r"ватт(?:а|ов)?|секунд(?:а|ы)?|градус(?:а|ов)?)\b", re.I,
)
_PDF_PAGE = re.compile(r"^(?:(?:страница|page)\s+pdf|pdf\s+page)\s+\d+\s*$", re.I)
_GALLERY_PLATFORMS = {
    "phone": re.compile(r"\b(?:на|с|со|для)\s+(?:мобильн\w*\s+)?(?:телефон\w*|смартфон\w*)\b|"
                        r"\bмобильн\w*\s+(?:приложен\w*|форм\w*|раздел\w*|выбор\w*|интерфейс\w*|верси\w*)\b|"
                        r"\b(?:on\s+(?:a\s+)?(?:phone|smartphone)|mobile\s+(?:app|form|interface|version))\b", re.I),
    "computer": re.compile(r"\b(?:на|с|для)\s+(?:рабоч\w*\s+)?(?:компьютер\w*|пк|ноутбук\w*)\b|"
                           r"\b(?:desktop|on\s+(?:a\s+)?computer)\b", re.I),
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _source_identity(source):
    return _digest({key: source[key] for key in ("file_id", "knowledge_id", "sha256")})


def read_docx_layout(original):
    """Retain original drawing positions and their exact body or alt-text anchors."""
    if not isinstance(original, bytes) or len(original) > MAX_SOURCE_BYTES:
        raise ValueError("InvalidLayoutSource")
    with ZipFile(io.BytesIO(original)) as archive:
        _validate_archive(archive)
        root = _xml(_member(archive, "word/document.xml", 5_000_000))
        body = root.find(W + "body")
        if body is None:
            raise ValueError("InvalidLayoutSource")
        numbers = {id(drawing): number for number, drawing in enumerate(root.iter(W + "drawing"), 1)}
        rows, seen = [], set()
        previous_body = None
        for ordinal, paragraph in enumerate(body.iter(W + "p"), 1):
            text = "".join(node.text or "" for node in paragraph.iter(W + "t")).strip()
            body_row = None
            if text:
                body_row = {"text": text, "paragraph": ordinal, "image_numbers": []}
                rows.append(body_row)
            for drawing in paragraph.iter(W + "drawing"):
                if id(drawing) in seen:
                    continue
                seen.add(id(drawing))
                number = numbers[id(drawing)]
                properties = next(drawing.iter(WP + "docPr"), None)
                caption = properties.get("descr", "").strip() if properties is not None else ""
                if caption and (not text or " ".join(caption.split()) not in " ".join(text.split())):
                    rows.append({"text": caption, "paragraph": ordinal, "image_numbers": [number]})
                else:
                    anchor = body_row if body_row is not None else previous_body
                    if anchor is not None:
                        anchor["image_numbers"].append(number)
            if body_row is not None:
                previous_body = body_row
        return {"content": "\n\n".join(row["text"] for row in rows), "paragraphs": rows}


def read_docx_headings(original):
    """Read explicit Word outline structure without inferring headings from text."""
    if not isinstance(original, bytes) or len(original) > MAX_SOURCE_BYTES:
        raise ValueError("InvalidHeadingSource")

    def outline(properties):
        node = properties.find(W + "outlineLvl") if properties is not None else None
        if node is None:
            return False, None
        value = node.get(W + "val", "")
        return True, int(value) + 1 if value.isdigit() and 0 <= int(value) <= 8 else None

    with ZipFile(io.BytesIO(original)) as archive:
        _validate_archive(archive)
        root = _xml(_member(archive, "word/document.xml", 5_000_000))
        body = root.find(W + "body")
        if body is None:
            raise ValueError("InvalidHeadingSource")
        styles = {}
        if "word/styles.xml" in archive.namelist():
            style_root = _xml(_member(archive, "word/styles.xml", 5_000_000))
            for style in style_root.findall(W + "style"):
                name, parent = style.find(W + "name"), style.find(W + "basedOn")
                styles[style.get(W + "styleId")] = {
                    "outline": outline(style.find(W + "pPr")),
                    "name": name.get(W + "val", "") if name is not None else "",
                    "parent": parent.get(W + "val") if parent is not None else None,
                }

        def style_level(style_id):
            seen = set()
            for _ in range(32):
                if not style_id or style_id in seen:
                    return None
                seen.add(style_id)
                style = styles.get(style_id, {})
                specified, level = style.get("outline", (False, None))
                if specified:
                    return level
                for name in (style.get("name", ""), style_id):
                    if re.fullmatch(r"(?:title|subtitle|заголовок|подзаголовок)", name, re.I):
                        return 0
                    match = re.fullmatch(r"(?:heading|заголовок)[ _-]*([1-9])", name, re.I)
                    if match:
                        return int(match.group(1))
                style_id = style.get("parent")
            return None

        occurrences, headings = Counter(), []
        for ordinal, paragraph in enumerate(body.iter(W + "p"), 1):
            text = "".join(node.text or "" for node in paragraph.iter(W + "t")).strip()
            if not text:
                continue
            occurrences[text] += 1
            properties = paragraph.find(W + "pPr")
            specified, level = outline(properties)
            if not specified and properties is not None:
                style = properties.find(W + "pStyle")
                level = style_level(style.get(W + "val")) if style is not None else None
            if level is not None:
                headings.append({"text": text, "occurrence": occurrences[text], "level": level, "paragraph": ordinal})
        return headings


def instruction_sections(document):
    """Preserve original paragraphs with stable, version-scoped delivery IDs."""
    source, content = document["source"], document["content"]
    identity = _source_identity(source)
    captions = {image["number"]: " ".join(image["caption"].split()) for image in document.get("images", [])}
    sections = []
    heading = ""
    group_id = "procedure-" + identity[:24]
    illustration_level = None
    galleries, current_gallery = [], None
    logical_groups = set()
    chapter_numbers = {}
    explicit_headings = {(item["text"], item["occurrence"]): item["level"] for item in document.get("headings", [])
                         if isinstance(item, dict) and isinstance(item.get("text"), str)
                         and type(item.get("occurrence")) is int and type(item.get("level")) is int
                         and item["occurrence"] > 0 and 0 <= item["level"] <= 9}
    positioned_headings = {(item["text"], item["paragraph"]): item["level"] for item in document.get("headings", [])
                           if isinstance(item, dict) and isinstance(item.get("text"), str)
                           and type(item.get("paragraph")) is int and type(item.get("level")) is int
                           and item["paragraph"] > 0 and 0 <= item["level"] <= 9}
    occurrences = Counter()
    mandatory_kind = None
    layout = document.get("layout")
    positioned = (isinstance(layout, list) and all(isinstance(row, dict) and isinstance(row.get("text"), str)
                  and type(row.get("paragraph")) is int and isinstance(row.get("image_numbers"), list)
                  for row in layout) and "\n\n".join(row["text"] for row in layout) == content)
    paragraphs = layout if positioned else [{"text": text} for text in content.splitlines()]
    for paragraph in paragraphs:
        text = paragraph["text"].strip()
        if not text:
            continue
        ordinal = len(sections) + 1
        normalized = " ".join(text.split())
        occurrences[text] += 1
        markdown = re.match(r"^(#{1,6})\s+\S", text)
        label = text.lstrip("# ")
        chapter = _NUMBERED_CHAPTER.fullmatch(label)
        if chapter and _MEASUREMENT_LABEL.match(chapter.group("title")):
            chapter = None
        navigation = bool(_PDF_PAGE.fullmatch(label))
        level = (positioned_headings.get((text, paragraph["paragraph"])) if positioned else
                 explicit_headings.get((text, occurrences[text])))
        if level is None and markdown:
            level = len(markdown.group(1))
        if level is None and chapter:
            level = min(label.split()[0].rstrip(".").count(".") + 1, 6)
        if positioned:
            images = [number for number in paragraph["image_numbers"] if type(number) is int and number in captions]
        else:
            images = [number for number, caption in captions.items()
                      if caption and (caption in normalized or len(normalized) >= 20 and normalized in caption)]
        kind = "TEXT"
        if _WARNING.search(label):
            kind = "WARNING"
        elif _PREREQUISITE.search(label):
            kind = "PREREQUISITE"
        elif images:
            kind = "IMAGE"
        is_heading = level is not None or len(text) <= 100 and text.endswith(":")
        if is_heading and not navigation:
            heading = text.lstrip("# ").rstrip(":")
            mandatory_kind = kind if kind in {"WARNING", "PREREQUISITE"} else None
        elif mandatory_kind and kind not in {"WARNING", "PREREQUISITE"}:
            kind = mandatory_kind
        suffix = _digest([identity, ordinal, text])[:24]
        if (illustration_level is not None and not navigation
                and (chapter or level is not None and level <= illustration_level)):
            illustration_level = None
            current_gallery = None
        if is_heading and _ILLUSTRATION_HEADING.fullmatch(" ".join(label.rstrip(":").split())):
            illustration_level = level or 2
            current_gallery = []
            galleries.append(current_gallery)
        elif (not navigation and (chapter or level is not None and level <= 2) and illustration_level is None
              and not _SEQUENTIAL_HEADING.match(label)):
            group_id = "procedure-" + suffix
            if chapter:
                logical_groups.add(group_id)
                chapter_numbers[group_id] = label.split()[0].rstrip(".")
        sections.append({"id": "section-" + suffix, "title": heading or text[:100], "text": text,
                         "kind": kind, "image_numbers": images, "ordinal": ordinal,
                         "is_heading": is_heading, "heading_level": level,
                         "group_id": group_id,
                         "step_ids": ["step-" + suffix],
                         "image_ids": [f"image-{identity[:24]}-{number}" for number in images]})
        if group_id in logical_groups:
            sections[-1]["logical_group_id"] = group_id
        if current_gallery is not None:
            current_gallery.append(sections[-1])
    sections = _gallery_sections(_conditional_method_sections(_exclusive_method_sections(sections), captions),
                                 captions, galleries)
    if any(_PDF_PAGE.fullmatch(section["text"]) for section in sections):
        _wrapped_guard_context(sections)
    _numbered_guard_scopes(sections, chapter_numbers)
    members = {}
    for section in sections:
        if (section["group_id"] in logical_groups or section.get("parent_group_id") in logical_groups
                or section.get("exclusive_set_id")):
            members.setdefault(section["group_id"], []).append(section["id"])
    digests = {group: _digest(ids) for group, ids in members.items()}
    for section in sections:
        if section["group_id"] in digests:
            section["group_membership_digest"] = digests[section["group_id"]]
    return sections


def _wrapped_guard_context(sections):
    """Classify a soft-wrapped sentence before making any fragment mandatory."""
    fence = None
    index = 0
    while index < len(sections):
        first = sections[index]
        marker = re.match(r"^\s*(`{3,}|~{3,})", first["text"])
        if marker:
            fence = None if fence == marker[1][0] else marker[1][0]
        if fence or marker or first["is_heading"] or first["image_numbers"]:
            index += 1
            continue
        unit = [first]
        while index + len(unit) < len(sections) and len(unit) < 12:
            following = sections[index + len(unit)]
            previous = unit[-1]
            if (following["group_id"] != first["group_id"] or following["is_heading"]
                    or following["image_numbers"] or len(previous["text"]) > 120 or len(following["text"]) > 120
                    or re.search(r"[.!?。！？:;]\s*$", previous["text"])
                    or _SEQUENTIAL_HEADING.match(following["text"])
                    or re.match(r"^\s*(?:`{3,}|~{3,}|[-*•]\s)", following["text"])
                    or not (following["text"][0].islower()
                            or re.search(r"\b(?:не|и|или|по|в|с|к|для|из|на|от|при|до|без)\s*$",
                                         previous["text"], re.I))):
                break
            unit.append(following)
        if len(unit) > 1:
            complete = " ".join(section["text"] for section in unit)
            title = first["title"]
            kind = ("WARNING" if _WARNING.search(complete) or _WARNING.search(title) else
                    "PREREQUISITE" if _PREREQUISITE.search(complete) or _PREREQUISITE.search(title) else "TEXT")
            for section in unit:
                section["kind"] = kind
        index += len(unit)


def _numbered_guard_scopes(sections, chapter_numbers):
    """Keep manual-chapter requirements inside their own original scope."""
    if not chapter_numbers:
        return
    first_chapter = min(section["ordinal"] for section in sections if section.get("logical_group_id"))
    for section in sections:
        if section["kind"] not in {"WARNING", "PREREQUISITE"} or section["ordinal"] < first_chapter:
            continue
        chapter = chapter_numbers.get(section.get("logical_group_id"))
        groups = {section["group_id"]}
        if chapter:
            groups.update(candidate["group_id"] for candidate in sections
                          if (number := chapter_numbers.get(candidate.get("logical_group_id")))
                          and (number == chapter or number.startswith(chapter + ".")))
        section["guard_scope_group_ids"] = sorted(groups)


def _exclusive_method_sections(sections):
    """Split numbered methods only when the original explicitly requires one choice."""
    for root in dict.fromkeys(section["group_id"] for section in sections):
        original = [section for section in sections if section["group_id"] == root]
        methods = [section for section in original if section["is_heading"]
                   and _METHOD_HEADING.match(section["text"].lstrip("# "))]
        if len(methods) < 2:
            continue
        first = methods[0]
        if not any(_EXCLUSIVE_METHODS.search(section["text"]) for section in original
                   if section["ordinal"] < first["ordinal"]):
            continue
        level = first["heading_level"]
        choices = {section["id"] for section in methods if section["heading_level"] == level}
        if len(choices) < 2:
            continue
        choice = None
        for section in original:
            if section["id"] in choices:
                choice = section["id"]
            elif section["is_heading"] and (section["heading_level"] or 6) <= (level or 6):
                choice = None
            if choice is not None:
                section.update(group_id="choice-" + choice.removeprefix("section-"),
                               exclusive_set_id=root, exclusive_parent_group_id=root,
                               exclusive_choice_section_id=choice)
    return sections


def instruction_scope_groups(sections, selected_groups, *, include_parents=True):
    """Resolve source-declared dependencies and shared alternative-method context."""
    parents = {}
    for section in sections:
        related = [section.get("exclusive_parent_group_id")]
        if include_parents:
            related.append(section.get("parent_group_id"))
        parents.setdefault(section["group_id"], set()).update(group for group in related if group)
    result = set(selected_groups)
    pending = list(result)
    while pending:
        for group in parents.get(pending.pop(), ()):
            if group not in result:
                result.add(group)
                pending.append(group)
    return result


def instruction_scope_guard(section, groups):
    return (section["kind"] in {"WARNING", "PREREQUISITE"}
            and not section["image_numbers"]
            and (not section.get("guard_scope_group_ids") or bool(set(section["guard_scope_group_ids"]) & groups))
            and (not section.get("exclusive_set_id") or section["group_id"] in groups))


def _caption_scope(caption, texts, *, strongest_unique=False):
    """Find source-backed action labels before falling back to lexical evidence."""
    normalized = normalized_query(caption)
    labels_present = {}
    for group, paragraphs in texts.items():
        labels = [normalized_query(label) for text in paragraphs
                  for quoted in re.findall(r'[«“"]([^»”"]+)[»”"]', text)
                  for label in re.split(r"\s*(?:→|->)\s*", quoted)]
        labels_present[group] = any(len(label) >= 8 and label in normalized for label in labels)
    matched = [group for group, present in labels_present.items() if present]
    if matched and (not strongest_unique or len(matched) == 1):
        return matched

    def triples(text):
        words = normalized_query(text).split()
        return set(zip(words, words[1:], words[2:]))

    caption_phrases = triples(caption)
    matched = [group for group, paragraphs in texts.items()
               if any(caption_phrases & triples(text) for text in paragraphs)]
    if matched and (not strongest_unique or len(matched) == 1):
        return matched
    terms = {group: _terms("\n".join(paragraphs)) for group, paragraphs in texts.items()}
    caption_terms = _terms(caption)
    scores = {group: (len((values - set().union(*(other for key, other in terms.items() if key != group)))
                         & caption_terms), len(values & caption_terms)) for group, values in terms.items()}
    if strongest_unique:
        best = max(scores.values(), default=(0, 0))
        return [group for group, score in scores.items() if score[0] and score == best]
    return [group for group, score in scores.items() if score[0] >= 2]


def _gallery_sections(sections, captions, galleries):
    """Associate a shared appendix with its original logical procedure, using source text only."""
    body_start = 0
    for gallery in galleries:
        body = sections[body_start:gallery[0]["ordinal"] - 1]
        body_start = gallery[-1]["ordinal"]
        texts, metadata = {}, {}
        for section in body:
            if not section["image_numbers"] and not _CAPTION_LABEL.match(section["text"]):
                texts.setdefault(section["group_id"], []).append(section["text"])
                metadata[section["group_id"]] = {key: section[key] for key in _PROCEDURE_SCOPE_METADATA
                                                  if key in section}
        body_groups = {section["group_id"] for section in body if not section["is_heading"]
                       and not section["image_numbers"] and not _CAPTION_LABEL.match(section["text"])}
        texts = {group: paragraphs for group, paragraphs in texts.items() if group in body_groups}
        if len(texts) < 2:
            continue
        numbered = any(_NUMBERED_CHAPTER.fullmatch(section["text"].lstrip("# ")) for section in body)
        platform_groups = {platform: [group for group, paragraphs in texts.items()
                                      if pattern.search("\n".join(paragraphs))]
                           for platform, pattern in _GALLERY_PLATFORMS.items()}
        pictures = [section for section in gallery if section["image_numbers"]]
        explicit_scopes = {}
        for index, section in enumerate(pictures):
            matched = {group for number in section["image_numbers"]
                       for platform, pattern in _GALLERY_PLATFORMS.items() if pattern.search(captions[number])
                       for group in platform_groups[platform]}
            if len(matched) == 1:
                explicit_scopes[index] = matched.pop()
        image_scopes = {}
        for index, section in enumerate(pictures):
            preceding = [position for position in explicit_scopes if position < index]
            following = [position for position in explicit_scopes if position > index]
            group = explicit_scopes.get(index)
            if group is None and preceding and following:
                before, after = explicit_scopes[max(preceding)], explicit_scopes[min(following)]
                if before == after:
                    group = before
            if all(re.match(r"^(?:логотип|logo)\b", captions[number], re.I) for number in section["image_numbers"]):
                scope = {"group_id": "decoration-" + section["id"].removeprefix("section-")}
            else:
                matched = ([group] if group is not None else list(dict.fromkeys(
                    candidate for number in section["image_numbers"]
                    for candidate in _caption_scope(captions[number], texts, strongest_unique=numbered))))
                if len(matched) == 1:
                    group = matched[0]
                    scope = {"group_id": group, **metadata[group]}
                else:
                    scope = {"group_id": "ambiguous-" + section["id"].removeprefix("section-"),
                             "scope_ambiguous": True, "scope_group_ids": matched or list(texts)}
            for key in _IMAGE_SCOPE_METADATA:
                section.pop(key, None)
            section.update(scope)
            for number in section["image_numbers"]:
                image_scopes[number] = scope
        for section in gallery:
            if section["image_numbers"]:
                continue
            text = normalized_query(section["text"])
            scopes = [scope for number, scope in image_scopes.items() if normalized_query(captions[number]) in text]
            if scopes and all(scope == scopes[0] for scope in scopes):
                for key in _IMAGE_SCOPE_METADATA:
                    section.pop(key, None)
                section.update(scopes[0])
    return sections


def _conditional_method_sections(sections, captions):
    """Keep explicitly conditional alternative methods outside their parent scope."""
    groups = dict.fromkeys(section["group_id"] for section in sections
                           if not section["image_numbers"] and _CONDITIONAL_METHOD.search(section["text"]))
    for root in groups:
        original = [section for section in sections if section["group_id"] == root]
        branches, texts, appendix = {}, {root: []}, set()
        current, in_appendix = root, False
        for section in original:
            label = section["text"].lstrip("# ").rstrip(":")
            if section["is_heading"] and _ILLUSTRATION_HEADING.fullmatch(" ".join(label.split())):
                in_appendix = True
            if in_appendix:
                appendix.add(section["id"])
            elif not section["image_numbers"] and (method := _CONDITIONAL_METHOD.search(section["text"])):
                current = "conditional-" + section["id"].removeprefix("section-")
                branches[current] = {**{key: section[key] for key in _PROCEDURE_SCOPE_METADATA if key in section},
                                     "parent_group_id": root, "condition_section_id": section["id"],
                                     "condition_text": method.group("condition").rstrip(" \t\r\n,;:—–-")}
                texts[current] = []
            if not in_appendix and current != root and section["kind"] not in {"WARNING", "PREREQUISITE"}:
                section.update(group_id=current, **branches[current])
            if (not in_appendix and not section["is_heading"] and not section["image_numbers"]
                    and not _CAPTION_LABEL.match(section["text"])):
                texts[section["group_id"]].append(section["text"])

        image_scopes = {}
        for section in original:
            if not section["image_numbers"]:
                continue
            matched = list(dict.fromkeys(group for number in section["image_numbers"]
                                         for group in _caption_scope(captions[number], texts)))
            if len(matched) == 1:
                group = matched[0]
                metadata = {"group_id": group, **branches.get(group, {})}
            else:
                metadata = {"group_id": "ambiguous-" + section["id"].removeprefix("section-"),
                            "scope_ambiguous": True, "scope_group_ids": matched or list(texts)}
            for key in _IMAGE_SCOPE_METADATA:
                section.pop(key, None)
            section.update(metadata)
            for number in section["image_numbers"]:
                image_scopes[number] = metadata

        for section in original:
            if section["image_numbers"] or not (section["id"] in appendix or _CAPTION_LABEL.match(section["text"])):
                continue
            normalized = normalized_query(section["text"])
            matching = [number for number in image_scopes if normalized_query(captions[number]) in normalized]
            if matching:
                scopes = [image_scopes[number] for number in matching]
                for key in _IMAGE_SCOPE_METADATA:
                    section.pop(key, None)
                if all(scope == scopes[0] for scope in scopes):
                    section.update(scopes[0])
                else:
                    section.update(group_id="ambiguous-" + section["id"].removeprefix("section-"),
                                   scope_ambiguous=True,
                                   scope_group_ids=list(dict.fromkeys(group for scope in scopes
                                                                      for group in scope.get("scope_group_ids", [scope["group_id"]]))))
    return sections


@dataclass(frozen=True)
class CatalogEntry:
    source: dict
    content: str
    card: dict
    sections: tuple[dict, ...]
    registry: dict
    remote_revision: str | None = None

    @property
    def evidence(self):
        return self.registry


def build_catalog_entry(approved):
    """Build discovery excerpts without generating instructions or conditions."""
    document = approved.document
    sections = instruction_sections(document)
    source = copy.deepcopy(document["source"])

    def excerpts(selected):
        return [{"section_id": section["id"], "text": section["text"][:400]} for section in selected[:4]]

    purpose_positions = {position for index, section in enumerate(sections)
                         if re.search(r"назначени|област\w*\s+применени", section["text"], re.I)
                         for position in (index, index + 1) if position < len(sections)}
    purpose = [section for index, section in enumerate(sections) if index in purpose_positions]
    card = {"source_id": "source-" + _source_identity(source)[:24], "title": approved.candidate.title,
            "purpose": excerpts(purpose or sections[:2]),
            "equipment": excerpts([section for section in sections if _EQUIPMENT.search(section["text"])]),
            "applications": excerpts([section for section in sections if _APPLICATION.search(section["text"])]),
            "conditions": excerpts([section for section in sections if _CONDITION.search(section["text"])]),
            "section_count": len(sections), "image_count": len(approved.illustrations), "version": PARSER_VERSION}
    card.update(_search_fields(card["title"], document["content"], sections))
    captions = {number: image.caption for number, image in approved.illustrations.items()}
    return CatalogEntry(source, document["content"], card, tuple(sections),
                        build_evidence_registry(document["content"], captions))


def _tokens(value):
    words = []
    for word in normalized_query(value).split():
        words.extend([word] if word.isdigit() else sorted(catalog_search_terms(word)))
    return words


def _search_fields(title, content, sections):
    def excerpts(items):
        return [{"section_id": s["id"], "text": s["text"][:240]} for s in items[:6]]

    return {"lexical_version": 1, "term_counts": dict(Counter(_tokens(title + "\n" + title + "\n" + content))),
            "headings": excerpts([s for s in sections if s.get("is_heading")]),
            "requirements": excerpts([s for s in sections if s.get("kind") in {"WARNING", "PREREQUISITE"}])}


def bm25_rank(query, entries, limit=None):
    """Rank the whole available catalogue with source-only lexical evidence."""
    query_terms = set(_tokens(query))
    if not query_terms or not entries:
        return []
    frequencies = {key: entry.card["term_counts"] if entry.card.get("lexical_version") == 1 else
                   Counter(_tokens(entry.card["title"] + "\n" + entry.card["title"] + "\n" + entry.content))
                   for key, entry in entries.items()}
    lengths = {key: sum(terms.values()) for key, terms in frequencies.items()}
    average_length = sum(lengths.values()) / len(lengths) or 1
    document_frequency = Counter(term for terms in frequencies.values() for term in query_terms if term in terms)
    scores = {}
    for key, terms in frequencies.items():
        score = 0.0
        for term in query_terms & terms.keys():
            inverse_frequency = math.log(1 + (len(entries) - document_frequency[term] + 0.5)
                                         / (document_frequency[term] + 0.5))
            frequency = terms[term]
            denominator = frequency + 1.2 * (0.25 + 0.75 * lengths[key] / average_length)
            score += inverse_frequency * frequency * 2.2 / denominator
        if score:
            scores[key] = score
    ranked = sorted(scores, key=lambda key: (-scores[key], key))
    return ranked if limit is None else ranked[:limit]


def reciprocal_rank_fusion(*rankings, k=60, limit=None):
    """Merge independent lexical and semantic rankings without mixing scores."""
    if type(k) is not int or k < 1:
        raise ValueError("InvalidRankFusionConstant")
    scores, first_seen = {}, {}
    for ranking in rankings:
        for position, item in enumerate(dict.fromkeys(ranking), 1):
            first_seen.setdefault(item, len(first_seen))
            scores[item] = scores.get(item, 0.0) + 1 / (k + position)
    ranked = sorted(scores, key=lambda item: (-scores[item], first_seen[item], item))
    return ranked if limit is None else ranked[:limit]


def remote_revision(item):
    """A discovery freshness hint, never proof of the original byte hash."""
    fields = {key: item[key] for key in ("hash", "updated_at", "size", "etag")
              if isinstance(item.get(key), (str, int, float)) and not isinstance(item.get(key), bool)}
    return _digest(fields) if fields else None


@dataclass(frozen=True)
class DeferredPicture:
    """Only the agent's verified cache path can create this handle."""
    filename: str
    caption: str
    content_type: str
    image_id: str
    sha256: str
    source_hash: str
    catalog: object

    def materialize(self):
        k, i = KnowledgeIndex, KnowledgeIndexImage
        with self.catalog.factory() as session:
            data = session.scalar(select(i.data).join(k, i.index_id == k.id).where(
                i.id == self.image_id, i.sha256 == self.sha256, k.scope_hash == self.catalog.scope_hash,
                k.active.is_(True), k.error_code.is_(None), k.parser_version == PARSER_VERSION,
                k.source_sha256 == self.source_hash))
        if data is None or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError("InstructionChangedBeforeReply")
        return Illustration(self.filename, self.caption, self.content_type, data)


_snapshots = WeakKeyDictionary()
_snapshot_lock = Lock()


class KnowledgeCatalog:
    def __init__(self, settings, factory):
        self.settings, self.factory = settings, factory
        self.scope_hash = _digest({"base": settings.openwebui_base_url.rstrip("/"),
                                   "collections": sorted(set(settings.openwebui_knowledge_ids))})

    @staticmethod
    def _matches(row, files):
        item = files.get(row.file_id)
        return bool(item and item.get("filename") == row.filename
                    and item.get("knowledge_id") == row.knowledge_id)

    def _entry(self, row):
        return CatalogEntry(copy.deepcopy(row.source), row.content, copy.deepcopy(row.card),
                            tuple(copy.deepcopy(row.sections)), copy.deepcopy(row.evidence), row.remote_revision)

    def reconcile(self, files):
        changed = 0
        with self.factory() as session, session.begin():
            rows = session.scalars(select(KnowledgeIndex).options(
                load_only(KnowledgeIndex.file_id, KnowledgeIndex.filename, KnowledgeIndex.knowledge_id,
                          KnowledgeIndex.active)).where(KnowledgeIndex.scope_hash == self.scope_hash)).all()
            for row in rows:
                if row.active and not self._matches(row, files):
                    row.active = False
                    changed += 1
        return changed

    def entries(self, files):
        with self.factory() as session:
            rows = session.scalars(select(KnowledgeIndex).where(
                KnowledgeIndex.scope_hash == self.scope_hash, KnowledgeIndex.active.is_(True),
                KnowledgeIndex.parser_version == PARSER_VERSION, KnowledgeIndex.error_code.is_(None),
            )).all()
            return {row.file_id: self._entry(row) for row in rows if self._matches(row, files)
                    and (remote_revision(files[row.file_id]) is None
                         or row.remote_revision == remote_revision(files[row.file_id]))}

    def discovery_entries(self, files):
        """Read only discovery fields. Older cards work before the first maintenance pass."""
        if self.settings.talk_dialogue_engine != "local_v3" or not 0 < len(files) <= 512:
            return self._read_discovery(files)
        # One read-only snapshot per worker session factory. Always recheck live
        # membership and database revisions. This cache cannot authorize delivery.
        status = self._status(files)
        version = (self.scope_hash, tuple(sorted(
            (key, r.filename, r.knowledge_id, r.remote_revision, r.checked_at, r.source["sha256"])
            for key, r in status.items())))
        with _snapshot_lock:
            previous = _snapshots.get(self.factory)
            if previous and previous[0] == version:
                return previous[1].copy()
        entries = self._read_discovery(files)
        if entries.keys() == status.keys() and all(
                entry.card.get("vector_version") == 1 and entry.source == status[key].source
                for key, entry in entries.items()):
            with _snapshot_lock:
                _snapshots[self.factory] = (version, entries.copy())
        return entries

    def _read_discovery(self, files):
        k = KnowledgeIndex
        with self.factory() as session:
            rows = session.scalars(select(k).options(load_only(
                k.file_id, k.filename, k.knowledge_id, k.source, k.card, k.remote_revision,
            )).where(k.scope_hash == self.scope_hash, k.active.is_(True),
                     k.parser_version == PARSER_VERSION, k.error_code.is_(None))).all()
            return {r.file_id: CatalogEntry(r.source, "" if r.card.get("lexical_version") == 1 else r.content,
                                            r.card, (), {}, r.remote_revision)
                    for r in rows if self._matches(r, files)
                    and remote_revision(files[r.file_id]) == r.remote_revision}

    def _upgrade_cards(self, files):
        # Upgrade the derived JSON only. No parser migration or image rewrite.
        k = KnowledgeIndex
        needs_update = k.card["lexical_version"].as_integer().is_(None)
        v3 = self.settings.talk_dialogue_engine == "local_v3"
        if v3:
            needs_update = or_(needs_update, k.card["vector_version"].as_integer().is_distinct_from(1))
        with self.factory() as session, session.begin():
            rows = session.scalars(select(k).options(load_only(
                k.file_id, k.filename, k.knowledge_id, k.card, k.content, k.sections, k.remote_revision,
            )).where(k.scope_hash == self.scope_hash, k.active.is_(True), k.parser_version == PARSER_VERSION,
                     k.error_code.is_(None), needs_update).with_for_update())
            for row in rows:
                if self._matches(row, files) and remote_revision(files[row.file_id]) == row.remote_revision:
                    row.card = {**row.card, **_search_fields(row.card["title"], row.content, row.sections)}
                    if v3:
                        from app.services.rag.local_vectors import build_sections, subject_terms

                        row.card = {**row.card, "vector_version": 1,
                                    "subject_terms": subject_terms(row.filename, row.card),
                                    "vectors": build_sections(row.filename, row.sections)}

    def revision(self, files):
        entries = self.entries(files)
        return _digest({"version": PARSER_VERSION, "scope": self.scope_hash,
                        "sources": {key: entry.source for key, entry in sorted(entries.items())}})

    def load_verified(self, file_id, original, files, *, defer_images=False):
        """Only current original bytes can authorize reuse of a parsed snapshot."""
        if not isinstance(original, bytes):
            raise ValueError("OriginalBytesRequired")
        digest = hashlib.sha256(original).hexdigest()
        # One SQL snapshot prevents combining an old card with replacement photos.
        with self.factory() as session:
            statement = select(KnowledgeIndex, KnowledgeIndexImage).outerjoin(
                KnowledgeIndexImage, KnowledgeIndexImage.index_id == KnowledgeIndex.id,
            ).where(KnowledgeIndex.scope_hash == self.scope_hash, KnowledgeIndex.file_id == file_id,
                    KnowledgeIndex.active.is_(True), KnowledgeIndex.parser_version == PARSER_VERSION,
                    KnowledgeIndex.error_code.is_(None),
                    KnowledgeIndex.source_sha256 == digest).order_by(KnowledgeIndexImage.number)
            if defer_images:
                i = KnowledgeIndexImage
                statement = statement.options(load_only(i.number, i.filename, i.caption, i.content_type, i.sha256))
            rows = session.execute(statement).all()
            if not rows or not self._matches(rows[0][0], files):
                return None
            row = rows[0][0]
            expected = {"file_id": file_id, "filename": row.filename, "knowledge_id": row.knowledge_id, "sha256": digest}
            if row.source != expected:
                return None
            images = {}
            for _, image in rows:
                if image is not None:
                    if defer_images:
                        images[image.number] = DeferredPicture(image.filename, image.caption, image.content_type,
                                                               image.id, image.sha256, digest, self)
                        continue
                    if hashlib.sha256(image.data).hexdigest() != image.sha256:
                        return None
                    images[image.number] = Illustration(image.filename, image.caption, image.content_type, image.data)
            candidate = Candidate(content=row.content, illustrations=list(images.values()), **copy.deepcopy(row.candidate_meta))
            document = {**copy.deepcopy(row.document_meta), "content": row.content}
        from app.services.rag.talk import ApprovedTalkDocument

        return ApprovedTalkDocument(document, images, candidate)

    def store(self, approved, *, remote_revision=None):
        entry = build_catalog_entry(approved)
        source = entry.source
        if source["knowledge_id"] not in self.settings.openwebui_knowledge_ids:
            raise ValueError("KnowledgeScopeMismatch")
        if self.settings.talk_dialogue_engine == "local_v3":
            from app.services.rag.local_vectors import build_sections, subject_terms

            entry.card.update(vector_version=1, vectors=build_sections(source["filename"], entry.sections),
                              subject_terms=subject_terms(source["filename"], entry.card))
        candidate = approved.candidate
        candidate_meta = {key: copy.deepcopy(getattr(candidate, key)) for key in
                          ("solution_id", "title", "version", "chunk_id", "steps", "score", "source")}
        for attempt in range(2):
            try:
                with self.factory() as session, session.begin():
                    row = session.scalar(select(KnowledgeIndex).where(
                        KnowledgeIndex.scope_hash == self.scope_hash, KnowledgeIndex.file_id == source["file_id"],
                    ).with_for_update())
                    if row is None:
                        row = KnowledgeIndex(scope_hash=self.scope_hash, file_id=source["file_id"])
                        session.add(row)
                    same_source = row.source_sha256 == source["sha256"]
                    row.remote_revision = (remote_revision if remote_revision is not None
                                           else row.remote_revision if same_source else None)
                    row.knowledge_id, row.filename = source["knowledge_id"], source["filename"]
                    row.source_sha256, row.parser_version = source["sha256"], PARSER_VERSION
                    row.active, row.error_code, row.checked_at = True, None, now()
                    row.content, row.source = entry.content, copy.deepcopy(source)
                    row.document_meta = {key: copy.deepcopy(value) for key, value in approved.document.items() if key != "content"}
                    row.candidate_meta = candidate_meta
                    row.card, row.sections, row.evidence = entry.card, list(entry.sections), entry.registry
                    session.flush()
                    session.execute(delete(KnowledgeIndexImage).where(KnowledgeIndexImage.index_id == row.id))
                    for number, image in approved.illustrations.items():
                        session.add(KnowledgeIndexImage(index_id=row.id, number=number, filename=image.filename,
                                                       caption=image.caption, content_type=image.content_type,
                                                       sha256=hashlib.sha256(image.data).hexdigest(), data=image.data))
                return entry
            except IntegrityError:
                if attempt:
                    raise

    def _mark_error(self, file_id, code):
        with self.factory() as session, session.begin():
            row = session.scalar(select(KnowledgeIndex).where(
                KnowledgeIndex.scope_hash == self.scope_hash, KnowledgeIndex.file_id == file_id,
            ).with_for_update())
            if row is not None:
                row.error_code, row.checked_at = code, now()

    def _status(self, files):
        k = KnowledgeIndex
        with self.factory() as session:
            rows = session.execute(select(k.file_id, k.filename, k.knowledge_id, k.remote_revision,
                                          k.checked_at, k.source).where(
                k.scope_hash == self.scope_hash, k.active.is_(True), k.parser_version == PARSER_VERSION,
                k.error_code.is_(None)))
            return {row.file_id: row for row in rows if self._matches(row, files)
                    and remote_revision(files[row.file_id]) == row.remote_revision}

    def sync(self, knowledge, client=None, files=None, *, refresh=False):
        """Index new or changed sources using the existing bounded original reader."""
        errors, reads = {}, 0
        with nullcontext(client) if client is not None else knowledge._client() as active_client:
            current = knowledge._files(active_client) if files is None else files
            self.reconcile(current)
            known = self._status(current)
            for file_id, item in current.items():
                if not refresh and file_id in known:
                    checked = known[file_id].checked_at
                    if checked.tzinfo is None:
                        checked = checked.replace(tzinfo=timezone.utc)
                    reliable = any(item.get(k) for k in ("hash", "updated_at", "etag"))
                    interval = timedelta(hours=24) if reliable else timedelta(minutes=30)
                    if timedelta(0) <= now() - checked < interval:
                        continue
                try:
                    approved = knowledge._read(active_client, file_id, current)
                    if getattr(knowledge, "catalog", None) is self:
                        # _read has verified the existing snapshot or stored a new one.
                        # Never rewrite unchanged images or bless a concurrent replacement.
                        k = KnowledgeIndex
                        with self.factory() as session, session.begin():
                            session.execute(update(k).where(
                                k.scope_hash == self.scope_hash, k.file_id == file_id,
                                k.knowledge_id == item["knowledge_id"], k.filename == item["filename"],
                                k.source_sha256 == approved.document["source"]["sha256"],
                                k.active.is_(True), k.parser_version == PARSER_VERSION, k.error_code.is_(None),
                            ).values(checked_at=now(), remote_revision=remote_revision(item)))
                    else:
                        self.store(approved, remote_revision=remote_revision(item))
                    reads += 1
                except Exception as error:
                    from app.services.rag.talk import KnowledgeUnavailable

                    code = error.code if isinstance(error, KnowledgeUnavailable) else type(error).__name__
                    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", code):
                        code = type(error).__name__
                    errors[file_id] = code
                    self._mark_error(file_id, code)
            final_files = knowledge._files(active_client)
            self.reconcile(final_files)
            self._upgrade_cards(final_files)
            entries = self._status(final_files)
            errors = {key: code for key, code in errors.items() if key in final_files}
        return {"status": "ready" if len(entries) == len(final_files) and not errors else "partial",
                "source_count": len(final_files), "indexed_count": len(entries), "read_count": reads,
                "complete": len(entries) == len(final_files) and not errors, "errors": errors,
                "revision": _digest({"version": PARSER_VERSION, "scope": self.scope_hash,
                                     "sources": {key: entry.source for key, entry in sorted(entries.items())}})}
