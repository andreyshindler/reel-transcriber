#!/usr/bin/env bash
# Writes the bot's state and recent logs to one file, which nginx serves.
# setup-log-access.sh runs this from cron every minute.
set -uo pipefail
cd "$(dirname "$0")/.."
out=${LOG_EXPORT_DIR:-/var/lib/reel-transcriber-logs}/log.txt

{
    echo "== exported $(date '+%F %T %Z')"
    echo "== code: $(git log -1 --format='%h %s')"
    echo "== container"
    docker inspect reel-transcriber --format \
        'status={{.State.Status}} started={{.State.StartedAt}} restarts={{.RestartCount}} oom={{.State.OOMKilled}}'
    echo "== deploy.log"
    tail -n 100 .deploy/deploy.log
    echo "== bot log"
    docker logs --timestamps --tail 500 reel-transcriber
} 2>&1 |
    # The bot does not log its tokens. This is a second line of defence.
    sed -E 's/[0-9]{6,}:[A-Za-z0-9_-]{30,}/[token]/g; s/sk-ant-[A-Za-z0-9_-]+/[token]/g' >"$out.tmp"
chmod 640 "$out.tmp"
mv "$out.tmp" "$out"
