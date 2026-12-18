#!/bin/sh
set -eu
export LC_ALL=C
case "$WEB_USER" in
    ""|-*|*[!a-zA-Z0-9_.-]*) echo "Use letters, digits, dots, underscores or hyphens for WEB_USER." >&2; exit 1 ;;
esac
if [ -z "$WEB_PASSWORD" ] || [ "${#WEB_PASSWORD}" -gt 72 ] || [ "$(printf '%s' "$WEB_PASSWORD" | wc -l)" -ne 0 ]; then
    echo "Set WEB_PASSWORD to a single line of 1 to 72 bytes." >&2
    exit 1
fi
umask 027
printf '%s\n' "$WEB_PASSWORD" | htpasswd -niB -C 10 "$WEB_USER" > /run/dubbing.htpasswd
chgrp nginx /run/dubbing.htpasswd
