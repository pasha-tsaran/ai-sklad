from datetime import datetime, timedelta, timezone

from app.models import Delivery, TalkInbox
from tests.test_talk_delivery import bind, enqueue


def test_talk_health_requires_authentication(env):
    response = env.client.get('/health/talk', headers={'Authorization': 'Bearer wrong'})
    assert response.status_code == 401


def test_empty_queue_does_not_claim_worker_or_model_is_healthy(env):
    response = env.client.get('/health/talk')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'no_backlog'
    assert body['worker_health'] == 'not_measured'
    assert body['model_health'] == 'not_measured'
    assert body['inbox']['oldest_active_seconds'] is None


def test_talk_health_reports_blocking_delivery_and_old_queue_without_content(env):
    bound = bind(env.factory)
    delivery_id = enqueue(env.factory, bound, [('private message must not appear', None)])[0]
    with env.factory() as session, session.begin():
        session.get(Delivery, delivery_id).status = 'UNKNOWN'
        session.add(TalkInbox(room_id=bound.room, remote_message_id='1', remote_sequence=1,
                              sender_id='private-person', content='secret-question',
                              occurred_at=datetime.now(timezone.utc), status='PENDING',
                              created_at=datetime.now(timezone.utc) - timedelta(minutes=10)))
    response = env.client.get('/health/talk')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'attention_required'
    assert body['deliveries']['counts']['UNKNOWN'] == 1
    assert body['inbox']['counts']['PENDING'] == 1
    assert body['inbox']['oldest_active_seconds'] >= 599
    assert 'ambiguous_delivery' in body['signals']
    assert 'stale_inbox' in body['signals']
    assert 'secret-question' not in response.text
    assert 'private-person' not in response.text
    assert bound.room not in response.text
