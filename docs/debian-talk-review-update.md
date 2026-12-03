# Обновление Debian с сохранением текущей работающей версии

Выпуск от 3 декабря 2026: коммит кода `5061a3fccd4cc2d4208cdc6fbcc9e68f53f12cf1`.
GitHub: https://github.com/pasha-tsaran/ai-sklad
Ветка публикации: `codex/talk-reply-review-2026-12-03`.

Выпуск основан на существующем GitHub main `ea0db7d4310f6817a722b91c6cd94e726dbdde9e`.
Ветка main не перезаписывается. Старые локальные коммиты с внутренними документами не публикуются.
Поэтому здесь используется fetch и переключение на конкретный коммит, а не git pull.

Для выполнения разделов 1–3 одним запуском предусмотрен `scripts/deploy-talk-review.sh`.
Запускайте его через Bash из файла вне checkout: `bash /путь/deploy-talk-review.sh /opt/ai-support`.
Скрипт остановится при первой ошибке и напечатает путь резервной копии. Автоматического отката нет.
Откат выполняет `bash /путь/rollback-talk-review.sh /путь/к/резервной-копии`.

Команды рассчитаны на стандартную установку `/opt/ai-support` из compose.yaml: работают api,
worker, talk и db, схема БД уже 0011, нет дополнительных bind mounts приложения.
Выполнять в Bash под владельцем checkout, с доступом к `sudo docker`, установленными Python 3,
Git и Docker Compose V2. При ошибке остановиться: не переходить вручную к следующему блоку.

Это инструкции оператору, а не отчёт о выполненном обновлении. Сервер в этой работе не обновлялся.
Реальная модель ещё не прошла приёмочные проверки нового reviewer; это первый подэтап улучшений.

## 1. Проверка и резервирование — до переключения исходников

Не закрывайте Bash до окончания обновления: переменные используются в следующих блоках.
Резервная копия содержит секреты, не публикуйте её. Проверьте свободное место: сохраняются Docker-образы
и дамп PostgreSQL. При недостатке места шаг завершится до замены контейнеров.

```bash
set -euo pipefail
cd /opt/ai-support
sudo -v
test -f .env
test -z "$(git status --porcelain)" || { echo 'Есть локальные изменения. Сначала сохраните их.'; exit 1; }
command -v python3 >/dev/null
sudo docker compose version
stamp=$(date -u +%Y%m%dT%H%M%SZ)
umask 077
backup="$HOME/ai-support-backups/$stamp"
mkdir -p "$backup"
printf '%s\n' "$PWD" > "$backup/checkout-path"
git rev-parse HEAD > "$backup/old-commit"
git symbolic-ref --short -q HEAD > "$backup/old-branch" || true
cp -p .env "$backup/env.before"
chmod 600 "$backup/env.before"
sudo docker compose --profile talk config --format json > "$backup/compose.before.json"

# Требуется уже установленная схема: миграции в этом обновлении не запускаются.
revision=$(sudo docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "SELECT version_num FROM alembic_version"')
test "$revision" = '0011' || { echo 'Схема БД не 0011. Нужен отдельный план миграции; обновление остановлено.'; exit 1; }

for svc in api worker talk; do
  cid=$(sudo docker compose --profile talk ps -q "$svc")
  test -n "$cid" || { echo "Не работает сервис $svc; остановка."; exit 1; }
  sudo docker inspect "$cid" > "$backup/$svc.inspect.json"
  image_id=$(sudo docker inspect --format '{{.Image}}' "$cid")
  sudo docker image tag "$image_id" "ai-support-rollback-$svc:$stamp"
done

# Снимок конфигурации отката использует именно работающие образы и их окружение.
python3 - "$backup" "$stamp" <<'PY'
import json, pathlib, sys
root, stamp = pathlib.Path(sys.argv[1]), sys.argv[2]
config = json.loads((root / 'compose.before.json').read_text())
projects = set()
for name in ('api', 'worker', 'talk'):
    rows = json.loads((root / f'{name}.inspect.json').read_text())
    if len(rows) != 1 or not rows[0]['State']['Running']:
        raise SystemExit(f'Expected exactly one running {name} container')
    actual = rows[0]['Config']
    project = actual.get('Labels', {}).get('com.docker.compose.project')
    if not project:
        raise SystemExit('Missing Compose project label')
    projects.add(project)
    service = config['services'][name]
    if rows[0].get('Mounts') or service.get('volumes') or service.get('configs') or service.get('secrets'):
        raise SystemExit('Custom application mounts require a separate backup plan')
    service.pop('build', None)
    service.pop('env_file', None)
    service['image'] = f'ai-support-rollback-{name}:{stamp}'
    service['pull_policy'] = 'never'
    service['environment'] = dict(item.split('=', 1) for item in actual.get('Env', []) if '=' in item)
    service['command'] = actual.get('Cmd')
    service['entrypoint'] = actual.get('Entrypoint')
if len(projects) != 1 or config.get('name') not in projects:
    raise SystemExit('Compose project mismatch; use the original deployment configuration')
(root / 'project').write_text(next(iter(projects)) + '\n')
def literal(value):
    if isinstance(value, str):
        return value.replace('$', '$$')
    if isinstance(value, list):
        return [literal(item) for item in value]
    if isinstance(value, dict):
        return {key: literal(item) for key, item in value.items()}
    return value
(root / 'compose.rollback.json').write_text(json.dumps(literal(config), indent=2) + '\n')
PY
sudo docker image save -o "$backup/images.tar" \
  "ai-support-rollback-api:$stamp" \
  "ai-support-rollback-worker:$stamp" \
  "ai-support-rollback-talk:$stamp"
sudo docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$backup/database.dump"
test -s "$backup/database.dump"
printf 'Резервная копия: %s\n' "$backup"
```

Запишите напечатанный путь. Не удаляйте каталог и не запускайте очистку образов до приёмки.
Теги защищают образы от обычной очистки dangling images; images.tar позволяет восстановить их даже после удаления тегов.

## 2. Получить опубликованный коммит и проверить новый образ

Старые контейнеры продолжают работать во время сборки и предварительных проверок.
Рабочую `.env` и профиль Open WebUI эти команды не изменяют. Если новая конфигурация невалидна,
исправление нужно рассмотреть отдельно; не копируйте локальную `.env` на сервер.

```bash
test -s "$backup/compose.rollback.json"
test -s "$backup/images.tar"
git fetch https://github.com/pasha-tsaran/ai-sklad.git \
  refs/heads/codex/talk-reply-review-2026-12-03
release='5061a3fccd4cc2d4208cdc6fbcc9e68f53f12cf1'
git cat-file -e "$release^{commit}"
git merge-base --is-ancestor "$release" FETCH_HEAD

# Для более старой/изменённой установки не допускаем скрытую миграцию или смену инфраструктуры.
git diff --quiet HEAD "$release" -- migrations compose.yaml Dockerfile pyproject.toml uv.lock || {
  echo 'Сервер отличается по схеме/сборке/Compose. Нужна отдельная проверка обновления.'
  exit 1
}
git switch --detach "$release"
sudo docker compose --profile talk build api worker talk
sudo docker compose --profile talk run --rm --no-deps -T api \
  python -c 'from app.core.config import Settings; Settings(); print("Settings OK")'
sudo docker compose --profile talk run --rm --no-deps -T talk \
  python -m app.talk_worker --check-profile
sudo docker compose --profile talk run --rm --no-deps -T talk \
  python -m app.talk_worker --check-knowledge
sudo docker compose --profile talk run --rm --no-deps -T talk \
  python -m app.talk_worker --check-model
sudo docker compose --profile talk run --rm --no-deps -T talk \
  python -m app.talk_worker --check
```

Проверки обращаются к уже настроенным профилю, знаниям и модели. Они не запускают цикл Talk и не отправляют сообщения сотрудникам.
`--check-model` подтверждает доступность, но не заменяет оценку качества нового reviewer.

## 3. Переключить только приложение

Будет короткий перерыв в работе приложения. PostgreSQL, migrate и тома не пересоздаются.
`--no-deps` запрещает запуск зависимостей, `--no-build` исключает неожиданную пересборку,
`--pull never` исключает скачивание другого образа во время переключения.

```bash
sudo docker compose --profile talk stop -t 180 api worker talk
sudo docker compose --profile talk up -d --no-deps --no-build --pull never api worker talk
sudo docker compose --profile talk ps
curl --fail --silent --show-error --retry 12 --retry-connrefused --retry-delay 5 \
  http://127.0.0.1:8000/health/ready
sudo docker compose --profile talk logs --tail=80 api worker talk
printf 'Для отката используйте каталог: %s\n' "$backup"
```

Проверьте отсутствие restart loop и новых ошибок, а затем тестовый диалог в согласованном тестовом чате.
Health проверяет приложение и БД, а не смысл ответов. Не запускайте `docker compose down -v` и не запускайте migrate.
Если запуск или проверка завершились ошибкой, выполните откат ниже. Автоматический откат этими блоками не выполняется.

## 4. Откат к сохранённым работающим образам

Работает и в новом Bash. Подставьте путь, напечатанный на шаге 1, вместо примера.
Сначала проверьте, что это каталог нужного обновления. Файл конфигурации содержит секреты: не выводите его в чат.

```bash
set -euo pipefail
backup="$HOME/ai-support-backups/ЗАМЕНИТЕ_НА_СОХРАНЕННУЮ_ДАТУ"
test -s "$backup/compose.rollback.json"
test -s "$backup/images.tar"
project=$(cat "$backup/project")
checkout=$(cat "$backup/checkout-path")
cd "$checkout"
sudo docker image load -i "$backup/images.tar"
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk \
  stop -t 180 api worker talk
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk \
  up -d --no-deps --no-build --pull never api worker talk
sudo docker compose -p "$project" -f "$backup/compose.rollback.json" --profile talk ps
curl --fail --silent --show-error --retry 12 --retry-connrefused --retry-delay 5 \
  http://127.0.0.1:8000/health/ready
```

Это возвращает старые образы и сохранённое окружение приложения, оставляя текущую БД.
Восстанавливать database.dump для обычного отката кода не нужно: это потеряло бы новые обращения.
Дамп предназначен для отдельного восстановления после повреждения данных.

После восстановления контейнеров можно вернуть исходники к прежнему коммиту, если нет новых локальных изменений:

```bash
test -z "$(git status --porcelain)" || { echo 'Исходники изменены; переключение отменено.'; exit 1; }
git switch --detach "$(cat "$backup/old-commit")"
```

Окружение уже восстановлено через снимок Compose. Оригинальная `.env` лежит в env.before, но автоматически
перезаписывать рабочую `.env` не нужно. При последующем обычном `docker compose up` используйте согласованную
конфигурацию и нужные образы: обычная пересборка может снова заменить восстановленный образ.

## Источники по Docker Compose

- https://docs.docker.com/reference/cli/docker/compose/up/
- https://docs.docker.com/reference/cli/docker/compose/config/
- https://docs.docker.com/reference/cli/docker/image/save/

Python-блок резервирования проверен локально на тестовых данных; Bash-скрипты проверяются через bash -n.
Docker на этой машине недоступен; реальное выполнение на Debian не производилось.
