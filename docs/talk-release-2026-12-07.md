# Улучшение Talk — 7 декабря 2026

Память хранит подтверждённые пользовательские высказывания с отрицаниями. Отказ до
отправки отделён от неопределённого результата отправки. Ошибка проверки источника
отменяет неотправленный остаток ответа. Повторное исправление черновика ограничено
двумя попытками. Пробный диалог использует общий профиль и бюджет времени.
Добавлен защищённый снимок очередей `GET /health/talk`.

Схема БД, зависимости и Compose не изменены. Новые миграции не нужны.
Старые доставки UNKNOWN автоматически не переотправляются: результат отправки неизвестен.
Их требуется отдельно сопоставить с историей Talk; этот выпуск не исправляет их задним числом.

## Обновление Debian с сохранением работающих образов

Выполнить в одной Bash-сессии. При ошибке не переходить к следующему блоку.
Скрипт deploy-talk-review.sh от 3 декабря закреплён на старом выпуске — для этого
обновления его не использовать.

```bash
cd /opt/ai-support
git status --short
# Если вывод не пуст, сначала сохраните локальные изменения.
backup="$HOME/ai-support-backups/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$backup"
chmod 700 "$backup"
git rev-parse HEAD > "$backup/old-commit"
for svc in api worker talk; do
  cid=$(sudo docker compose --profile talk ps -q "$svc") || break
  image=$(sudo docker inspect --format '{{.Image}}' "$cid") || break
  sudo docker image tag "$image" "ai-support-rollback-$svc:20261207" || break
done
sudo docker image save -o "$backup/images.tar" \
  ai-support-rollback-api:20261207 ai-support-rollback-worker:20261207 ai-support-rollback-talk:20261207
printf 'Резервная копия: %s\n' "$backup"
```

```bash
git pull --ff-only origin main
sudo docker compose --profile talk up -d --build --no-deps api worker talk
sudo docker compose --profile talk ps
curl -fsS http://127.0.0.1:8000/health/ready
sudo docker compose --profile talk logs --since=10m --tail=100 api worker talk
```

Снимок очередей из контейнера, без вывода API-токена:

```bash
sudo docker compose exec -T api python -c 'import httpx; from app.core.config import get_settings; s=get_settings(); r=httpx.get("http://127.0.0.1:8000/health/talk",headers={"Authorization":"Bearer "+s.api_token.get_secret_value()}); r.raise_for_status(); print(r.text)'
```

`attention_required` и `signals` указывают на UNKNOWN, FAILED либо возраст активной
очереди от 300 секунд. HTTP 200 означает успешное получение снимка. Пустая очередь
не доказывает работоспособность worker/модели: их здоровье отмечено `not_measured`.
Счётчики включают исторические записи, а возраст считается только для активных статусов.

## Откат работающего приложения

Использовать сохранённый выше путь `$backup` (в новой сессии задать его вручную).
Не удалять образы и каталог резервирования до приёмки. Возврат не отменяет уже
отправленные сообщения и не восстанавливает прежнюю память диалогов.

```bash
cd /opt/ai-support
sudo docker image load -i "$backup/images.tar"
cat > "$backup/rollback.yaml" <<'YAML'
services:
  api:
    image: ai-support-rollback-api:20261207
    pull_policy: never
  worker:
    image: ai-support-rollback-worker:20261207
    pull_policy: never
  talk:
    image: ai-support-rollback-talk:20261207
    pull_policy: never
YAML
sudo docker compose -f compose.yaml -f "$backup/rollback.yaml" --profile talk \
  up -d --no-deps --no-build --pull never api worker talk
sudo docker compose --profile talk ps
curl -fsS http://127.0.0.1:8000/health/ready
```

Этот откат использует прежние образы при неизменных Compose и окружении и сохраняет
новые обращения в БД. Checkout остаётся на новом коде; не запускать обычный build/up
до решения о повторном обновлении. SHA прежнего кода находится в `old-commit`.

## Приёмка в личном тестовом диалоге Nextcloud

1. «Настроить почту на ПК» — бот уточняет программу, если её нельзя определить из слов пользователя.
2. «У меня не Outlook, а другая программа» — не утверждает, что у пользователя Outlook.
3. Вопрос по действующей инструкции — проверить правильность шагов, ссылок и иллюстраций по оригиналу.
4. Поправка в середине инструкции — бот учитывает её, не продолжает отменённый остаток.
5. Вопрос без ответа в знаниях — нет выдуманной команды; допустим уточняющий вопрос или помощь специалиста.
6. «Позвать специалиста» — появляется существующий сценарий обращения; реальную заявку не подтверждать без необходимости.

Локальные тесты не заменяют эти проверки на действующих инструкциях, Qwen и PostgreSQL.
План и результаты: [improvements-2026-12-07.md](improvements-2026-12-07.md).
