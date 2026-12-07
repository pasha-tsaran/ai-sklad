"""Authenticated operational snapshot; deliberately not a worker/LLM liveness probe."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select

from app.api.dependencies import authenticate, get_session
from app.models import Delivery, TalkInbox

router = APIRouter()
STALE_SECONDS = 300


def _queue(session, model, active):
    counts = dict(session.execute(select(model.status, func.count()).group_by(model.status)).all())
    oldest = session.scalar(select(func.min(model.created_at)).where(model.status.in_(active)))
    age = None
    if oldest is not None:
        if oldest.tzinfo is None:  # SQLite stores naive UTC, PostgreSQL keeps timezone.
            oldest = oldest.replace(tzinfo=timezone.utc)
        age = max(0, int((datetime.now(timezone.utc) - oldest).total_seconds()))
    return {"counts": counts, "oldest_active_seconds": age}


@router.get('/health/talk', dependencies=[Depends(authenticate)])
def talk_health(session=Depends(get_session)):
    inbox = _queue(session, TalkInbox, ('PENDING', 'RUNNING'))
    deliveries = _queue(session, Delivery, ('PENDING', 'SENDING', 'UNKNOWN'))
    signals = []
    if deliveries['counts'].get('UNKNOWN', 0):
        signals.append('ambiguous_delivery')
    if inbox['counts'].get('FAILED', 0):
        signals.append('failed_inbox')
    for name, queue in (('inbox', inbox), ('deliveries', deliveries)):
        if (queue['oldest_active_seconds'] or 0) >= STALE_SECONDS:
            signals.append('stale_' + name)
    active = any(inbox['counts'].get(s, 0) for s in ('PENDING', 'RUNNING')) or any(
        deliveries['counts'].get(s, 0) for s in ('PENDING', 'SENDING', 'UNKNOWN'))
    return {
        'status': 'attention_required' if signals else 'backlog' if active else 'no_backlog',
        'worker_health': 'not_measured', 'model_health': 'not_measured',
        'stale_after_seconds': STALE_SECONDS, 'signals': signals,
        'inbox': inbox, 'deliveries': deliveries,
    }
