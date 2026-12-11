"""Sparse distributional vectors for Talk. Learn word context from permitted sections only."""
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from app.services.rag.audience import reference, service_operation, staff_only
from app.services.rag.query import catalog_search_terms, normalized_query


# Aliases are search features only. They never supply answers, permissions or user facts.
_ALIASES = (
    (("аутлук", "оутлук", "аутлок"), "outlo"), (("урово",), "urovo"),
    (("виндов", "виндоуз", "винда", "винды", "винде"), "windo"),
    (("ноут", "компьютер", "компе", "компа", "пк"), "комп"),
    (("поддерж", "техподдерж"), "подде"), (("браузер", "webmail", "вебмейл", "вебпоч", "сайт"), "веб"),
    (("почист", "очист"), "очист"), (("кэш", "кеш"), "кэш"),
    (("смен", "менят", "поменя", "замен", "измен"), "смен"),
    (("впервы", "перв", "никогда"), "перв"),
    (("тяжел", "больш", "крупн"), "размер"),
    (("письм", "сообщени"), "письм"),
)


def service_request(text, entries=None, visible=None):
    """Explicit service actions, as distinct from asking what a status indicator means."""
    # Use the action stem so a typo in the ending cannot turn maintenance
    # into a permitted procedure. A noun describing the status stays distinct.
    if re.search(r"\b(?:откалиб\w*|калибровать|батник\w*|bat|powershell)\b", normalized_query(text)):
        return True
    if not entries or visible is None:
        return False
    from app.services.rag.query import _identifiers

    # Broad symptom words from prior turns must not turn a staff-only model
    # into a similar, unrelated public procedure. A shared model is not restricted.
    identifiers, _ = _identifiers(text)
    if identifiers:
        hidden = set()
        for key in entries.keys() - visible.keys():
            name = entries[key].source["filename"].rsplit(".", 1)[0].replace("_", " ")
            hidden.update(identifiers.intersection(_identifiers(name)[0]))
        if hidden:
            for key in entries.keys() & visible.keys():
                entry = entries[key]
                name = entry.source["filename"].rsplit(".", 1)[0].replace("_", " ")
                scope = name + " " + getattr(entry, "content", "")
                hidden.difference_update(_identifiers(scope)[0])
                if not hidden:
                    break
            if hidden:
                return True
    # A combination of two independent, exclusively internal descriptors can
    # identify a restricted procedure even when its title is misspelled.
    terms = features(text)
    for key in visible:
        if key in entries:
            terms.difference_update(entries[key].card.get("subject_terms", ()))
    for key in entries.keys() - visible.keys():
        common = terms.intersection(entries[key].card.get("subject_terms", ()))
        # Incidental words from the purpose alone do not identify a service task.
        title = entries[key].source["filename"].rsplit(".", 1)[0]
        if len({t[:4] for t in common}) >= 2 and common.intersection(_title_terms(title)):
            return True
    return False


def features(text):
    terms = catalog_search_terms(text)
    # Normalise common units of comparison, preserving distinct product IDs.
    for word in normalized_query(text).split():
        for prefixes, alias in _ALIASES:
            if word.startswith(prefixes):
                terms.add(alias)
        if word in {"войти", "входить", "заходить", "зайти"}:
            terms.add("вход")
        if word.startswith(("смартфон", "телефон")):
            terms.add("телеф")
        if word in {"оба", "обе", "две", "двух", "два", "2", "пара", "пару", "паре"}:
            terms.add("два")
        if len(word) >= 5 and re.fullmatch("[а-я]+", word):
            terms.add(word[:4])
    return {term for term in terms if (len(term) >= 3 or any(c.isdigit() for c in term))
            and term[:4] not in {"свое", "свои", "чтоб", "кото", "чере", "можн", "нужн", "како"}}


def subject_terms(title, card):
    text = " ".join(p["text"] for p in card.get("purpose", []))
    return sorted(features(title.replace("_", " ") + " " + text))


@lru_cache(maxsize=1024)
def _title_terms(title):
    return frozenset(features(title.replace("_", " ")))


def merge_rankings(query, entries, lexical, vectors):
    from app.services.rag.catalog import reciprocal_rank_fusion

    joint = reciprocal_rank_fusion(lexical, vectors, k=8)
    terms = features(query)
    shortlist = list(dict.fromkeys([*lexical[:12], *joint[:8], *vectors[:8]]))
    vocabulary = {term for key in shortlist if key in entries
                  for term in entries[key].card.get("subject_terms", [])}
    # Only break ties. Never edit the report, a model identifier, or a known word.
    corrections = set()
    for word in terms - vocabulary:
        if re.fullmatch("[а-я]{4,5}", word):
            variants = {word[:i] + word[i:i+2][::-1] + word[i+2:] for i in range(len(word)-1)}
            if len(matches := vocabulary & variants) == 1:
                corrections.update(matches)
    # Distinguishing attributes in a title or purpose outweigh incidental mentions
    # in a long manual. Keep the lexical leader within the bounded result.
    def score(key):
        attributes = entries[key].card.get("subject_terms", []) if key in entries else []
        overlap = terms.intersection(attributes)
        title = entries[key].source["filename"].rsplit(".", 1)[0] if key in entries else ""
        named = terms & _title_terms(title)
        # A stem and its longer form describe the same attribute. Model codes
        # and explicitly named products are more discriminating than prose.
        concepts = {term if term.isascii() else term[:4] for term in overlap}
        names = {term if term.isascii() else term[:4] for term in named}
        tie_break = 0.5 if corrections.intersection(attributes) else 0
        return len(concepts) + 3 * len(names) + 2 * sum(term.isascii() for term in names) + tie_break

    scores = {key: score(key) for key in shortlist}
    preferred = sorted(shortlist, key=scores.get, reverse=True)
    if preferred and scores[preferred[0]] >= 2:
        return list(dict.fromkeys([preferred[0], *lexical[:1], *preferred[1:2], *lexical[1:2], *joint]))
    return list(dict.fromkeys([*lexical[:1], *joint]))


def independent_features(text, scope, ignore=()):
    """Count two distinct observations, not two aliases of one word."""
    matched = set()
    for word in normalized_query(text).split():
        roots = {term[:4] for term in features(word) & scope if term[:4] not in ignore and not term.isdigit()}
        if roots:
            if matched and roots.isdisjoint(matched):
                return True
            matched.update(roots)
    return False


def eligible_hints(query, dense, entries):
    """A vector-only resemblance cannot evict a concrete local alternative."""
    return [key for key in dense if key in entries and
            independent_features(query, set(entries[key].card.get("subject_terms", ())))]


def combine_ollama(local, dense, allowed=None):
    """Fuse ranks, preserving two local leaders and room for a semantic-only hit."""
    from app.services.rag.catalog import reciprocal_rank_fusion

    allowed = set(local) if allowed is None else allowed
    dense = [key for key in dense if key in allowed]
    if not dense:
        return local
    fused = reciprocal_rank_fusion(local, dense, k=5)
    # Semantic similarity can confuse neighbouring procedures for the same device.
    # Keep the order of the two most specific local hits and expand the shortlist.
    return list(dict.fromkeys([*local[:2], *dense[:1], *fused]))


def build_sections(title, sections):
    """Store a searchable window and a pointer into the immutable original, never new steps."""
    if staff_only(title):
        return []
    safe = None
    if reference(title):
        from app.services.llm.manual import employee_passages

        safe = "\n".join(employee_passages("\n".join(s["text"] for s in sections)).values())
    groups = []
    for section in sections:
        text = section["text"].strip()
        if not text or service_operation(text) or staff_only("", text) or (safe is not None and text not in safe):
            continue
        for start in range(0, len(text), 700):
            fragment = text[start:start + 700]
            group = section.get("group_id") or section["id"]
            if (not groups or groups[-1]["group"] != group or section.get("is_heading")
                    or len(groups[-1]["text"]) + len(fragment) > 700):
                groups.append({"group": group, "section": section["id"], "text": fragment})
            else:
                groups[-1]["text"] += " " + fragment
    result = []
    for row in groups:
        terms = sorted(features(row["text"]))
        if terms:
            result.append({"section": row["section"], "terms": terms, "excerpt": row["text"][:200]})
    return result


def rank_sections(query, entries):
    """Embed terms in their section contexts and expand through shared neighbours.

    Never learn from unapproved documents or use a previous collection's vocabulary.
    Rare terms carry more weight. Only direct hits can contribute to expansion.
    """
    query_terms = features(query)
    if not query_terms:
        return [], {}
    rows = [(key, row) for key, entry in entries.items() for row in entry.card.get("vectors", [])]
    frequency = Counter(term for _, row in rows for term in row["terms"])
    idf = {term: math.log1p(len(rows) / count) for term, count in frequency.items()}
    direct = query_terms & frequency.keys()
    if not direct:
        return [], {}
    query_vector = {term: idf[term] for term in direct}
    related = defaultdict(float)
    for _, row in rows:
        terms = row["terms"]
        overlap = direct.intersection(terms)
        if not overlap:
            continue
        strength = sum(idf[t] for t in overlap) / math.sqrt(len(terms))
        for term in terms:
            if term not in direct and frequency[term] >= 2 and not any(c.isdigit() for c in term):
                related[term] += strength / math.sqrt(frequency[term])
    for term, score in Counter(related).most_common(24):
        query_vector[term] = min(0.4, score) * idf[term]
    scores, best = {}, {}
    for key, row in rows:
        terms = row["terms"]
        shared = query_vector.keys() & set(terms)
        if not shared or (not direct.intersection(terms) and len(shared) < 2):
            continue
        # Query norm is constant for every section in this ranking.
        score = sum(query_vector[t] * idf[t] for t in shared) / math.sqrt(sum(idf[t] ** 2 for t in terms))
        if score > scores.get(key, 0):
            scores[key], best[key] = score, row
    return sorted(scores, key=lambda key: (-scores[key], key)), best
