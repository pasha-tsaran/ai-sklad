"""Report first. Explicit --apply compacts one bounded batch of closed Talk data."""
import argparse
import json
from datetime import timedelta

from sqlalchemy import LargeBinary, cast, delete, exists, func, or_, select, text, update

from app.db import session_factory
from app.models import (Conversation, Delivery, Escalation, Incident, IncidentMemory, Job, Message,
                        MessageAttachment, ResolutionMemory, SolutionAttempt, SuccessfulRetrieval,
                        TalkInbox, TalkRoom, now)


def _eligible(cutoff):
    blocked = exists(select(Delivery.id).join(Message).where(
        Message.incident_id == Incident.id, Delivery.status.not_in(("SENT", "CANCELLED"))))
    return (
        Incident.state == "RESOLVED", Incident.closed_at < cutoff, Incident.pending_action.is_(None),
        Incident.conversation_id.in_(select(Conversation.id).where(Conversation.channel == "nextcloud_talk")),
        ~blocked,
        ~exists().where(Job.incident_id == Incident.id, Job.status != "DONE"),
        ~exists().where(Escalation.incident_id == Incident.id),
        ~exists().where(SolutionAttempt.incident_id == Incident.id, SolutionAttempt.status == "WAITING_FEEDBACK"),
    )


def maintain(session, *, apply=False, batch=50, days=90):
    if not 1 <= batch <= 200 or not 30 <= days <= 3650:
        raise ValueError("InvalidRetentionOptions")
    instant = now()
    cutoff = instant - timedelta(days=days)
    summary_cutoff = instant - timedelta(days=max(180, days))
    due = or_(exists().where(Message.incident_id == Incident.id, Message.content != ""),
              exists(select(MessageAttachment.id).join(Message).where(Message.incident_id == Incident.id)),
              (Incident.closed_at < summary_cutoff) & exists().where(IncidentMemory.incident_id == Incident.id))
    candidates = select(Incident.id).where(*_eligible(cutoff), due).order_by(
        Incident.closed_at, Incident.id).limit(batch)
    ids = session.scalars(candidates.with_for_update(skip_locked=True) if apply else candidates).all()
    message_ids = select(Message.id).where(Message.incident_id.in_(ids))
    attachments = MessageAttachment.message_id.in_(message_ids)
    messages = (Message.incident_id.in_(ids)) & (Message.content != "")
    summaries = IncidentMemory.incident_id.in_(select(Incident.id).where(
        Incident.id.in_(ids), Incident.closed_at < summary_cutoff))
    # Inbox has no direct incident FK. Only compact duplicates in inactive rooms
    # with a closed current incident and no uncertain output anywhere in the room.
    rooms = select(TalkRoom.id).where(
        TalkRoom.incident_id.in_(select(Incident.id).where(*_eligible(cutoff))),
        ~exists().where(Delivery.account_id == TalkRoom.account_id, Delivery.room_token == TalkRoom.room_token,
                        Delivery.status.not_in(("SENT", "CANCELLED"))))
    inbox = select(TalkInbox.id).where(
        TalkInbox.status.in_(("DONE", "IGNORED")), TalkInbox.created_at < cutoff,
        TalkInbox.room_id.in_(rooms), TalkInbox.content != "").order_by(TalkInbox.created_at, TalkInbox.id).limit(batch)
    inbox_ids = session.scalars(inbox.with_for_update(skip_locked=True) if apply else inbox).all()
    result = {"mode": "apply" if apply else "report", "days": days, "batch_limit": batch,
              "incidents": len(ids), "inbox": len(inbox_ids)}
    for name, col, condition in (("message", Message.content, messages),
                                 ("attachment", MessageAttachment.data, attachments),
                                 ("inbox", TalkInbox.content, TalkInbox.id.in_(inbox_ids))):
        size = func.octet_length(col) if session.bind.dialect.name == "postgresql" else func.length(cast(col, LargeBinary))
        count, total = session.execute(select(func.count(), func.sum(size)).where(condition)).one()
        result[name + "_bytes"] = total or 0
        if name != "inbox":
            result[name + "s"] = count
    result["summaries"] = session.scalar(select(func.count(IncidentMemory.id)).where(summaries))
    for model in (ResolutionMemory, SuccessfulRetrieval):
        expired = select(model.id).where(model.expires_at <= instant).order_by(model.expires_at, model.id).limit(batch)
        keys = session.scalars(expired.with_for_update(skip_locked=True) if apply else expired).all()
        result["expired_" + model.__tablename__] = len(keys)
        if apply:
            session.execute(delete(model).where(model.id.in_(keys)))
    if apply:
        session.execute(delete(MessageAttachment).where(attachments).execution_options(synchronize_session=False))
        session.execute(update(Message).where(messages).values(content=""))
        session.execute(delete(IncidentMemory).where(summaries).execution_options(synchronize_session=False))
        session.execute(update(TalkInbox).where(TalkInbox.id.in_(inbox_ids)).values(content="", media={}, progress={}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Irreversibly compact one batch")
    parser.add_argument("--batch", type=int, default=50)
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    with session_factory()() as session, session.begin():
        if session.bind.dialect.name == "postgresql":
            if not args.apply:
                session.execute(text("SET TRANSACTION READ ONLY"))
            session.execute(text("SET LOCAL lock_timeout = '2s'"))
            session.execute(text("SET LOCAL statement_timeout = '30s'"))
        report = maintain(session, apply=args.apply, batch=args.batch, days=args.days)
        if session.bind.dialect.name == "postgresql":
            report["database_bytes"] = session.scalar(text("SELECT pg_database_size(current_database())"))
            report["table_bytes"] = dict(session.execute(text(
                "SELECT relname, pg_total_relation_size(relid) FROM pg_stat_user_tables "
                "WHERE schemaname = current_schema() ORDER BY 2 DESC")).all())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
