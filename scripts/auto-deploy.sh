#!/usr/bin/env bash
# Deploys origin/main when it has changed. Meant for cron: silent when idle.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p .deploy
exec 9>.deploy/lock
flock -n 9 || exit 0

log() { echo "$(date '+%F %T') $*"; }

git fetch --quiet origin +refs/heads/main:refs/remotes/origin/main
target=$(git rev-parse origin/main)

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

log "Deploying ${target:0:7}"
git merge --quiet --ff-only origin/main || fail "cannot fast-forward to origin/main"
# Build first, so that a broken build never stops the running bot.
docker compose build --quiet || fail "build error"
docker compose up -d || fail "could not start the container"

echo "$target" >.deploy/deployed
rm -f .deploy/failed
log "Deployed ${target:0:7}"
