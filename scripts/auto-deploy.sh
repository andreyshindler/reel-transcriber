#!/usr/bin/env bash
# Deploys origin/main when it has changed, and the newest yt-dlp once a week. Meant
# for cron: silent when idle. Waits while the bot is working on something.
# If the new version does not start, it brings back the previous one. Updates and
# failures are sent to the owner on Telegram. To try that: auto-deploy.sh --test-alert
set -euo pipefail
cd "$(dirname "$0")/.."

bot=reel-transcriber
previous=$bot:previous

mkdir -p .deploy
log() { echo "$(date '+%F %T') $*"; }

setting() { sed -n "s/^$1=//p" .env | tail -n 1 | tr -d "\"' \r"; }

# send <text> [<silent: true or false>]: message the first user in ALLOWED_USER_IDS. A failure to send
# is only logged.
send() {
    local token chat
    token=$(setting TELEGRAM_BOT_TOKEN)
    chat=$(setting ALLOWED_USER_IDS | cut -d, -f1)
    # The address holds the token, so pass it where "ps" does not show it.
    if printf 'url = "https://api.telegram.org/bot%s/sendMessage"\n' "$token" |
        curl --silent --show-error --fail --max-time 30 --output /dev/null \
            --config - --data "chat_id=$chat" \
            --data "disable_notification=${2:-false}" --data-urlencode "text=$1"; then
        log "Sent a message on Telegram"
    else
        log "Could not send a message on Telegram"
        return 1
    fi
}

if [ "${1:-}" = --test-alert ]; then
    send "✅ בדיקה: כך תקבל הודעה אם עדכון של הבוט ייכשל."
    exit
fi

exec 9>.deploy/lock
flock -n 9 || exit 0

# Alert once about each problem, and not on every retry.
alert() {
    [ "$1" = "$(cat .deploy/alerted 2>/dev/null)" ] && return
    send "$1" && echo "$1" >.deploy/alerted || true
}

if ! git fetch --quiet origin +refs/heads/main:refs/remotes/origin/main; then
    # GitHub is sometimes down for a moment. A whole day is a problem.
    if [ -n "$(find .deploy/fetched -mmin +1440 2>/dev/null)" ]; then
        alert "⚠️ כבר יותר מיממה אי אפשר לבדוק אם יש עדכונים לבוט ב-GitHub. הבוט ממשיך לעבוד בגרסה הקיימת."
    fi
    exit 1
fi
touch .deploy/fetched
sha=$(git rev-parse origin/main)
YT_DLP_WEEK=$(date +%G-%V)
export YT_DLP_WEEK
target="$sha $YT_DLP_WEEK"
version="${sha:0:7}, yt-dlp of week $YT_DLP_WEEK"

# Compare with what was deployed, not with the checkout: a manual git pull
# updates the code but not the running container.
[ "$target" = "$(cat .deploy/deployed 2>/dev/null)" ] && exit 0

# After a failure, wait an hour before trying the same version again.
if [ "$target" = "$(cat .deploy/failed 2>/dev/null)" ] &&
    [ -n "$(find .deploy/failed -mmin -60)" ]; then
    exit 0
fi

# fail <reason for the log> <reason in Hebrew> [<what runs now, in Hebrew>]
fail() {
    echo "$target" >.deploy/failed
    log "FAILED: $1"
    alert "⚠️ העדכון של הבוט נכשל: $2.
${3:-הבוט ממשיך לעבוד בגרסה הקודמת.}

גרסה: $version
הפרטים בלוג העדכונים."
    exit 1
}

branch=$(git branch --show-current)
[ "$branch" = main ] ||
    fail "the checkout is on '$branch', not main" "התיקייה בשרת לא נמצאת על main"

# A restart would throw away a long transcription. Ignore a file older than 6 hours.
busy() {
    [ -n "$(docker exec "$bot" \
        find /tmp/reel-transcriber-busy -mmin -360 2>/dev/null)" ]
}
busy && exit 0

# Wait until the bot has connected to Telegram and stayed up for a few seconds.
started() {
    local restarts since seen=
    for _ in $(seq 120); do
        sleep 5
        read -r restarts since < <(docker inspect "$bot" \
            --format '{{.RestartCount}} {{.State.StartedAt}}') || return 1
        # Docker restarts it after every crash. One can be a moment without network.
        [ "$restarts" -ge 3 ] && return 1
        if [[ $(docker logs --since "$since" "$bot" 2>&1) == *"Application started"* ]]; then
            [ "$seen" = "$since" ] && return 0
            seen=$since
        fi
    done
    return 1
}

log "Deploying $version"
git merge --quiet --ff-only origin/main ||
    fail "cannot fast-forward to origin/main" "יש בשרת שינויים מקומיים שמתנגשים עם main"

# Keep the running version under a name of its own: building takes over the usual one.
image=$(docker inspect --format '{{.Config.Image}}' "$bot" 2>/dev/null) || image=
if [ -n "$image" ] &&
    ! docker tag "$(docker inspect --format '{{.Image}}' "$bot")" "$previous"; then
    image=
fi

# Build first, so that a broken build never stops the running bot.
docker compose build --quiet || fail "build error" "הבנייה נכשלה"
if busy; then
    log "The bot is working. Trying again later."
    exit 0
fi

yt_dlp_version() { docker exec "$bot" yt-dlp --version 2>/dev/null || true; }
old_yt_dlp=$(yt_dlp_version)
old_sha=$(cut -d' ' -f1 .deploy/deployed 2>/dev/null) || old_sha=

if ! docker compose up -d || ! started; then
    log "The new version did not start. Its last lines:"
    docker logs --tail 20 "$bot" 2>&1 || true
    now="אין גרסה קודמת לחזור אליה, והבוט לא פעיל."
    if [ -n "$image" ]; then
        log "Going back to the previous version"
        if docker tag "$previous" "$image" &&
            docker compose up -d --no-build --force-recreate && started; then
            now="הגרסה הקודמת הוחזרה, והבוט עובד."
        else
            now="גם הגרסה הקודמת לא עולה, והבוט לא פעיל."
        fi
    fi
    # Every try stops the bot for a while, so wait a day and not an hour.
    trap 'touch -d "+23 hours" .deploy/failed' EXIT
    fail "the new version did not start" "הגרסה החדשה לא עלתה" "$now"
fi

echo "$target" >.deploy/deployed
rm -f .deploy/failed
docker image prune --force --filter label=project=reel-transcriber >/dev/null || true
log "Deployed $version"

new_yt_dlp=$(yt_dlp_version)
text="✅ הבוט עודכן ועובד."
if [ "$old_yt_dlp" = "$new_yt_dlp" ]; then
    text+=$'\n'"רכיב ההורדה (yt-dlp) נשאר בגרסה $new_yt_dlp"
else
    text+=$'\n'"רכיב ההורדה (yt-dlp) עודכן לגרסה $new_yt_dlp${old_yt_dlp:+ (הקודמת: $old_yt_dlp)}"
fi
[ "$old_sha" = "$sha" ] || text+=$'\n'"עלו גם שינויים בבוט עצמו."
[ ! -f .deploy/alerted ] || text+=$'\n'"התקלה הקודמת בעדכון נפתרה."
rm -f .deploy/alerted
# The weekly update runs at midnight, so do not make a sound.
send "$text" true || true
