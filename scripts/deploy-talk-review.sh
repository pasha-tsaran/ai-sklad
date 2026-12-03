#!/usr/bin/env bash
# Run from outside the application checkout. Never executes database migrations.
set -Eeuo pipefail
trap 'printf "Update stopped at line %s. Backup directory: %s\n" "$LINENO" "${backup:-not created}" >&2' ERR
cd "${1:-/opt/ai-support}"
sudo -v
test -f .env
test -z "$(git status --porcelain)" || { echo 'Есть локальные изменения. Сначала сохраните их.'; exit 1; }
command -v python3 >/dev/null
command -v curl >/dev/null
command -v git >/dev/null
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

sudo docker compose --profile talk stop -t 180 api worker talk
sudo docker compose --profile talk up -d --no-deps --no-build --pull never api worker talk
sudo docker compose --profile talk ps
curl --fail --silent --show-error --retry 12 --retry-connrefused --retry-delay 5 \
  http://127.0.0.1:8000/health/ready
sudo docker compose --profile talk logs --tail=80 api worker talk
printf 'Для отката используйте каталог: %s\n' "$backup"
