#!/usr/bin/env bash
set -u
printf 'READY 0 stop\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
  esac
done
exit 0
