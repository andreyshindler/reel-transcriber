#!/usr/bin/env bash
# Deploys origin/main when it has changed, and the newest yt-dlp once a week. Meant
# for cron: silent when idle. Waits while the bot is working on something.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p .deploy
exec 9>.deploy/lock
flock -n 9 || exit 0

log() { echo "$(date '+%F %T') $*"; }

git fetch --quiet origin +refs/heads/main:refs/remotes/origin/main
sha=$(git rev-parse origin/main)
YT_DLP_WEEK=$(date +%G-%V)
export YT_DLP_WEEK
target="$sha $YT_DLP_WEEK"

# Compare with what was deployed, not with the checkout: a manual git pull
# updates the code but not the running container.
[ "$target" = "$(cat .deploy/deployed 2>/dev/null)" ] && exit 0

# After a failure, wait an hour before trying the same commit again.
if [ "$target" = "$(cat .deploy/failed 2>/dev/null)" ] &&
    [ -n "$(find .deploy/failed -mmin -60)" ]; then
    exit 0
fi

fail() {
    echo "$target" >.deploy/failed
    log "FAILED: $1. The previous version keeps running."
    exit 1
}

branch=$(git branch --show-current)
[ "$branch" = main ] || fail "the checkout is on '$branch', not main"

# A restart would throw away a long transcription. Ignore a file older than 6 hours.
busy() {
    [ -n "$(docker exec reel-transcriber \
        find /tmp/reel-transcriber-busy -mmin -360 2>/dev/null)" ]
}
busy && exit 0

log "Deploying ${sha:0:7}, yt-dlp of week $YT_DLP_WEEK"
git merge --quiet --ff-only origin/main || fail "cannot fast-forward to origin/main"
# Build first, so that a broken build never stops the running bot.
docker compose build --quiet || fail "build error"
if busy; then
    log "The bot is working. Trying again later."
    exit 0
fi
docker compose up -d || fail "could not start the container"

echo "$target" >.deploy/deployed
rm -f .deploy/failed
docker image prune --force --filter label=project=reel-transcriber >/dev/null || true
log "Deployed ${sha:0:7}, yt-dlp of week $YT_DLP_WEEK"
