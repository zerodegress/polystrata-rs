#!/usr/bin/env bash
set -u
count=0
for arg in "$@"; do
  if [ "$arg" = "--serve" ]; then count=$((count + 1)); fi
done
if [ "$count" -ne 1 ]; then
  printf 'ERR serve count %s\n' "$count"
  exit 2
fi
printf 'READY 321 stop extra\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
  esac
done
exit 0
