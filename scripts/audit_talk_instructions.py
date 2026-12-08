"""Inspect the current approved catalogue without synchronizing it or sending messages."""
import argparse
import json
import logging
import re
import time
from collections import Counter

from app.core.config import get_settings
from app.db import session_factory
from app.services.chat.agent_dialogue import PAGE_CHARS
from app.services.llm.profile import profile_settings
from app.services.rag.catalog import KnowledgeCatalog, bm25_rank
from app.services.rag.talk import TalkKnowledge


def report(files, entries, queries=(), *, show=False):
    current = {key: entries[key] for key in files if key in entries}
    names = {key: item["filename"] for key, item in files.items()}
    titles = {key: re.sub(r"^\d+[\s._-]+", "", name.rsplit(".", 1)[0].strip().casefold())
              for key, name in names.items()}
    duplicates = Counter(titles.values())
    counts = Counter()
    details = []
    for key, name in names.items():
        flags = []
        if duplicates[titles[key]] > 1:
            flags.append("duplicate_title")
        if key not in current:
            flags.append("missing_current_index")
        else:
            entry = current[key]
            lines = [line.strip() for line in entry.content.splitlines() if line.strip()]
            if len(entry.content) > PAGE_CHARS:
                flags.append("over_page_size")
            if any(len(line) > 2000 for line in lines):
                flags.append("long_line")
            if not any(10 <= len(line) <= 2000 for line in lines):
                flags.append("no_short_extract")
            if not any(re.search(r"назначени|област\w*\s+применени", s["text"], re.I)
                       for s in entry.sections):
                flags.append("no_purpose_marker")
            if not entry.card.get("conditions"):
                flags.append("no_condition_marker")
            if entry.card.get("image_count", 0) > 6:
                flags.append("over_six_images")
        counts.update(flags)
        if show and flags:
            details.append({"filename": name, "flags": flags})
    result = {"approved": len(files), "indexed": len(current), "flags": dict(counts)}
    if show:
        result["details"] = details
    if queries:
        result["lexical"] = []
        for i, query in enumerate(queries, 1):
            start = time.monotonic()
            ranked = bm25_rank(query, current)
            row = {"number": i, "matches": len(ranked), "bm25_ms": round((time.monotonic()-start)*1000, 2)}
            if show:
                row["top"] = [names[key] for key in ranked[:5]]
            result["lexical"].append(row)
    return result


def inspect(settings, factory, queries, show):
    catalog = KnowledgeCatalog(settings, factory)
    knowledge = TalkKnowledge(settings, catalog=catalog)
    start = time.monotonic()
    with knowledge._client() as client:
        files = knowledge._files(client)
    listed = time.monotonic()
    entries = catalog.entries(files)
    loaded = time.monotonic()
    result = report(files, entries, queries, show=show)
    result.update(metadata_ms=round((listed-start)*1000, 2), catalog_ms=round((loaded-listed)*1000, 2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Include private filenames in local output")
    parser.add_argument("--query", action="append", default=[], help="Test local BM25 on current entries only")
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        base = get_settings()
        if base.llm_backend != "openwebui" or base.knowledge_backend != "openwebui":
            parser.error("Open WebUI is required")
        result = inspect(profile_settings(base), session_factory(), args.query, args.show)
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}))
        return 1
    finally:
        logging.disable(previous)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
