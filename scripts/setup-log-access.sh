#!/usr/bin/env bash
# One-time setup, run with sudo: lets someone with a password read this bot's logs
# over HTTPS, and nothing else. Safe to run again. It never edits existing nginx
# files: it writes a snippet, and you add the include line yourself.
set -euo pipefail

[ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] || {
    echo "Run this with sudo, from your own user." >&2
    exit 1
}
repo=$(cd "$(dirname "$0")/.." && pwd)
dir=/var/lib/reel-transcriber-logs
htpasswd=/etc/nginx/reel-transcriber-logs.htpasswd
snippet=/etc/nginx/snippets/reel-transcriber-logs.conf
password_file=$(getent passwd "$SUDO_USER" | cut -d: -f6)/.reel-transcriber-logs-password

# setgid makes new files belong to www-data, the group nginx runs as.
install -d -o "$SUDO_USER" -g www-data -m 2750 "$dir"

if [ ! -s "$password_file" ]; then
    install -o "$SUDO_USER" -m 600 /dev/null "$password_file"
    openssl rand -hex 24 >"$password_file"
fi
install -o root -g www-data -m 640 /dev/null "$htpasswd"
echo "logs:$(openssl passwd -apr1 -stdin <"$password_file")" >"$htpasswd"

mkdir -p "$(dirname "$snippet")"
cat >"$snippet" <<EOF
location = /reel-transcriber/logs {
    auth_basic "logs";
    auth_basic_user_file $htpasswd;
    limit_except GET { deny all; }
    alias $dir/log.txt;
    default_type "text/plain; charset=utf-8";
    types { }
    add_header Cache-Control no-store;
}
EOF

job="* * * * * $repo/scripts/export-logs.sh"
# Only "no crontab" may count as empty: any other error must not wipe the jobs.
if ! jobs=$(LC_ALL=C crontab -u "$SUDO_USER" -l 2>&1); then
    grep -q "^no crontab for" <<<"$jobs" || { echo "$jobs" >&2; exit 1; }
    jobs=
fi
if ! grep -qF "$repo/scripts/export-logs.sh" <<<"$jobs"; then
    printf '%s\n' "$jobs" "$job" | sed '/./,$!d' | crontab -u "$SUDO_USER" -
fi

echo "Ready. Add this line inside the HTTPS server block of the nginx site:"
echo "    include $snippet;"
echo "The user name is 'logs'. The password is in $password_file."
