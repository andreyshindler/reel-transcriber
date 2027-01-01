#!/usr/bin/env bash
# Writes the bot's state and recent logs to one file, which nginx serves, and keeps a
# history of the server's memory. setup-log-access.sh runs this from cron every minute.
set -uo pipefail
cd "$(dirname "$0")/.."
out=${LOG_EXPORT_DIR:-/var/lib/reel-transcriber-logs}/log.txt
memory=.deploy/memory.log

# On a server that is stuck, runs must not pile up and make it worse.
mkdir -p .deploy
exec 9>.deploy/export.lock
flock -n 9 || exit 0

{
    echo "== exported $(date '+%F %T %Z')"
    echo "== code: $(git log -1 --format='%h %s')"
    echo "== container"
    state=$(docker inspect reel-transcriber --format \
        'status={{.State.Status}} started={{.State.StartedAt}} restarts={{.RestartCount}} oom={{.State.OOMKilled}}')
    echo "$state"
    echo "== memory, the last day"
    tail -n 288 "$memory"
    echo "== deploy.log"
    tail -n 100 .deploy/deploy.log
    echo "== bot log"
    if [ -f logs/bot.log ]; then
        cat logs/bot.log.1 logs/bot.log 2>/dev/null | tail -n 500
    fi
    # A crash is only in the output of the container.
    if [ ! -f logs/bot.log ] || [[ $state != "status=running "*" restarts=0 "* ]]; then
        echo "== container output"
        docker logs --timestamps --tail 100 reel-transcriber
    fi
} 2>&1 |
    # The bot does not log its tokens. This is a second line of defence.
    sed -E 's/[0-9]{6,}:[A-Za-z0-9_-]{30,}/[token]/g; s/sk-ant-[A-Za-z0-9_-]+/[token]/g' >"$out.tmp"
chmod 640 "$out.tmp"
mv "$out.tmp" "$out"

# Every 5 minutes: how much memory is left, and which containers and programs use most.
[ -n "$(find "$memory" -mmin -4.5 2>/dev/null)" ] && exit 0
join() { paste -sd, | sed 's/,/, /g'; }
free=$(free -m | awk '/^Mem/ {printf "%d MB available of %d", $7, $2}
                      /^Swap/ {printf ", swap %d MB used", $3}')
containers=$(timeout 40 docker stats --no-stream --format '{{.MemUsage}} {{.Name}}' |
    awk '{print $1, $4}' | sort -rh | head -n 3 | join)
# Only the names of programs: their arguments can hold secrets.
programs=$(ps -eo rss=,comm= | awk '{rss = $1; $1 = ""; sum[$0] += rss; count[$0]++}
    END {for (name in sum) printf "%dMB%s x%d\n", sum[name] / 1024, name, count[name]}' |
    sort -rn | head -n 4 | join)
echo "$(date '+%F %T') $free | containers: $containers | programs: $programs" >>"$memory"
if [ "$(wc -l <"$memory")" -gt 9000 ]; then # a month
    tail -n 8000 "$memory" >"$memory.tmp" && mv "$memory.tmp" "$memory"
fi
