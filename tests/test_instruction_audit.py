import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from scripts import audit_talk_instructions as audit


def test_benchmark_scores_missing_results_and_rejects_ambiguous_labels():
    files = {"a": {"filename": "Аудио.docx"}}
    entry = SimpleNamespace(card={"title": "Гарнитура"}, content="Микрофон")
    cases = [{"query": q, "filename": "Аудио.docx"} for q in ("Микрофон", "Дисплей")]
    score = audit.benchmark(files, {"a": entry, "other": entry}, cases)
    assert score["top1"] == score["top3"] == 1 and score["ranks"] == [1, None]
    assert "Аудио" not in str(score)
    with pytest.raises(ValueError):
        audit.benchmark({**files, "b": files["a"]}, {}, cases)


def test_audit_scopes_entries_and_protects_names():
    files = {"id-a": {"filename": "01_Гарнитура.docx"}, "id-b": {"filename": "02_Гарнитура.docx"}}
    entry = SimpleNamespace(card={"title": "Гарнитура", "image_count": 7}, sections=(),
                            content="Документ. Приватный абзац\n" + "я" * 12001)
    entries = {"id-a": entry, "revoked": entry}
    row = audit.report(files, entries, ["Гарнитура"])
    assert row["approved"] == 2 and row["indexed"] == 1
    assert row["flags"] == {"duplicate_title": 2, "missing_current_index": 1, "over_page_size": 1,
                            "no_purpose_marker": 1, "no_condition_marker": 1, "long_line": 1, "over_six_images": 1}
    assert row["lexical"][0]["matches"] == 1
    assert audit.report(files, entries, ["Документ"])["lexical"][0]["matches"] == 0
    assert not any(s in json.dumps(row, ensure_ascii=False) for s in ("Гарнитура", "Приватный", "id-a"))
    shown = audit.report(files, entries, ["Гарнитура"], show=True)
    assert shown["lexical"][0]["top"] == ["01_Гарнитура.docx"]
    assert "Приватный" not in str(shown)


def test_read_only_audit(monkeypatch, capsys):
    settings = SimpleNamespace(llm_backend="openwebui", knowledge_backend="openwebui")
    monkeypatch.setattr(audit, "get_settings", lambda: settings)
    monkeypatch.setattr(audit, "profile_settings", lambda s: s)
    monkeypatch.setattr(audit, "session_factory", lambda: None)
    monkeypatch.setattr(audit, "KnowledgeCatalog", lambda *_: SimpleNamespace(entries=lambda files: {}))
    client = SimpleNamespace(_client=lambda: nullcontext(), _files=lambda _: {"abc": {"filename": "secret.docx"}})
    monkeypatch.setattr(audit, "TalkKnowledge", lambda *a, **kw: client)
    assert audit.main([]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["flags"] == {"missing_current_index": 1} and "secret" not in str(row)
    assert row["metadata_ms"] >= 0 and row["catalog_ms"] >= 0
    monkeypatch.setattr(audit, "session_factory", lambda: 1 / 0)
    assert audit.main([]) == 1
    assert json.loads(capsys.readouterr().out) == {"error": "ZeroDivisionError"}
