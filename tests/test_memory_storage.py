from datetime import timedelta

import pytest
from sqlalchemy import select

from app.models import Delivery, Incident, IncidentMemory, Message, MessageAttachment, TalkInbox, now
from tests.test_talk_delivery import bind, enqueue, photograph


def prepare(factory, status="SENT", days=200):
    bound = bind(factory)
    ids = enqueue(factory, bound, [("private content", photograph())])
    with factory() as session, session.begin():
        incident = session.get(Incident, bound.incident)
        incident.state, incident.closed_at = "RESOLVED", now() - timedelta(days=days)
        for i in ids:
            session.get(Delivery, i).status = status
        session.add(IncidentMemory(incident_id=incident.id, summary=[{"content": "private"}], through_sequence=1))
        session.add(TalkInbox(room_id=bound.room, remote_sequence=1, remote_message_id="original",
                              sender_id="employee", content="private input", occurred_at=incident.closed_at,
                              created_at=incident.closed_at, status="DONE"))


def test_report_then_compaction_keeps_keys_and_is_idempotent(env):
    from app.memory_storage import maintain

    prepare(env.factory)
    with env.factory() as session, session.begin():
        report = maintain(session)
        assert report["attachment_bytes"] > 0 and report["message_bytes"] > 0
        assert "private" not in str(report)
        assert session.scalar(select(MessageAttachment)) is not None
        assert maintain(session, apply=True)["messages"] == report["messages"]
    with env.factory() as session, session.begin():
        assert session.scalar(select(MessageAttachment)) is None
        assert session.scalar(select(IncidentMemory)) is None
        assert session.scalar(select(TalkInbox)).remote_message_id == "original"
        assert session.scalar(select(TalkInbox)).content == ""
        assert session.scalar(select(Delivery)).status == "SENT"
        assert session.scalar(select(Message)).content == ""
        assert maintain(session, apply=True)["messages"] == 0


@pytest.mark.parametrize("status", ["PENDING", "UNKNOWN", "SENDING", "PAUSED"])
def test_unfinished_delivery_protects_whole_incident(env, status):
    from app.memory_storage import maintain

    prepare(env.factory, status)
    with env.factory() as session, session.begin():
        assert maintain(session, apply=True)["messages"] == 0
        assert session.scalar(select(MessageAttachment)) is not None
        assert session.scalar(select(TalkInbox)).content == "private input"


def test_recent_and_active_incidents_are_protected(env):
    from app.memory_storage import maintain

    prepare(env.factory, days=10)
    with env.factory() as session, session.begin():
        assert maintain(session, apply=True)["messages"] == 0
        incident = session.scalar(select(Incident))
        incident.state = "DIAGNOSING"
        incident.closed_at = now() - timedelta(days=200)
        assert maintain(session, apply=True)["messages"] == 0
        assert session.scalar(select(MessageAttachment)) is not None
