"""Employee-facing retrieval policy. Collection authorization is still required."""
import re
import unicodedata
from functools import lru_cache

from app.services.rag.query import normalized_query


_STAFF = re.compile(
    r"^(?:ит|it|admin|служебн\w*|внутренн\w*|закрыт\w*)[ _.-]|"
    r"\b(?:только для|для) (?:ит|специалист\w*|администратор\w*)\b|"
    r"\bвыполня(?:ется|ет|ют) (?:только )?(?:сотрудник\w* )?(?:ит|администратор\w*|специалист\w*)\b|"
    r"\b(?:после (?:согласования|определения)[^.]{0,60} с ит|программирующ\w+ штрихкод\w*|"
    r"настроечн\w+ (?:штрих)?код\w*|(?:вкладк\w+|раздел\w*|меню) [«\"]?сервис[»\"]?[^.]{0,120}калибровк\w*)\b|"
    r"\b(?:телефонн\w+ справочник|добавочн\w+ телефон\w*|внутренн\w+ контакт\w*)\b", re.I)
_SERVICE = re.compile(
    r"\b(?:инициализац\w*|инициализир\w*|перепрош\w*|прошивк\w*|firmware|initialization|"
    r"сброс\w* (?:к |до )?(?:заводск\w*|настро\w*|параметр\w*)|"
    r"заводск\w+ настройк\w*|(?:сервисн\w+|программирующ\w+) команд\w*|"
    r"калибровк\w* датчик\w*|откалибр\w* датчик\w*|"
    r"измен\w+ прав\w* служб\w*|настройк\w* датчик\w*)\b", re.I)


def staff_only(filename, scope=""):
    name = unicodedata.normalize("NFKC", filename).strip().casefold()
    # A manual can separate routine use from service tasks in the next paragraph.
    # Only the declared purpose controls access to the whole volume.
    if reference(name):
        scope = re.sub(r"\bсервисные команды выполняет (?:только )?ит\b", "", scope, flags=re.I)
    return bool(_STAFF.search(name) or _STAFF.search(name.replace("_", " ")) or
                _STAFF.search(" ".join(scope.split()).casefold()))


def reference(filename):
    return bool(re.match(r"^(?:справочник|reference|manual)[ _.\-]", filename.strip(), re.I))


def employee_revision(filename, original):
    from zipfile import BadZipFile
    from xml.etree.ElementTree import ParseError
    from app.services.rag.catalog import read_docx_layout

    if staff_only(filename):
        return False
    try:
        if filename.casefold().endswith(".docx"):
            content = read_docx_layout(original)["content"]
        elif filename.casefold().endswith((".txt", ".md", ".pdf")):
            content = original.decode("utf-8-sig")
        else:
            return False
    except (BadZipFile, ParseError, ValueError, KeyError):
        return False
    return bool(content.strip()) and not staff_only(filename, content[:800])


def service_operation(text):
    return bool(_SERVICE.search(normalized_query(text)))


def purpose(entry):
    if not entry:
        return ""
    return " ".join(p["text"] for p in entry.card.get("purpose", []))


def _terms(text):
    return {t[:5] if re.fullmatch("[а-яё]{6,}", t) else t for t in normalized_query(text).split()
            if (len(t) >= 4 or (len(t) == 3 and t.isascii()) or any(c.isdigit() for c in t)) and t[:4] not in
            {"како", "помо", "инст", "нужн", "хочу", "можн", "меня", "сдел", "наст"}}


@lru_cache(maxsize=8192)
def restricted_card(filename, declared_purpose):
    # Only derived discovery metadata. Never cache user queries or collection membership.
    return staff_only(filename, declared_purpose)


def employee_candidates(query, files, entries, ranked):
    """Keep restricted identifiers and excerpts out of model inputs, including fallback searches."""
    excluded = {key for key, item in files.items() if restricted_card(item["filename"], purpose(entries.get(key)))}
    public = {key: item for key, item in files.items() if key not in excluded}
    terms = _terms(query)

    def score(key):
        title = files[key]["filename"].rsplit(".", 1)[0].replace("_", " ")
        return len(terms & _terms(title + " " + purpose(entries.get(key))))

    # A repeated family name alone cannot decide between volumes of a manual.
    top = ranked[:24]
    scores = {k: score(k) for k in top}
    best = max((scores[k] for k in top if k in public), default=0)
    blocked = max((scores[k] for k in top if k in excluded), default=0)
    restricted = service_operation(query) or (blocked >= 2 and blocked > best)
    visible = [k for k in ranked if k in public]
    if visible and best >= 2:
        relevant = [k for k in top if k in public and scores[k] == best]
        visible = relevant + [k for k in visible if k not in relevant]
    return public, visible, restricted
