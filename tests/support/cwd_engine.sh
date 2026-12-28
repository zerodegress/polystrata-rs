#!/usr/bin/env bash
set -u
here="$(cd "$(dirname "$0")" && pwd -P)"
if [ "$(pwd -P)" != "$here" ]; then
  printf 'ERR wrong cwd\n'
  exit 2
fi
printf 'READY 256 stop\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
  esac
done
exit 0
