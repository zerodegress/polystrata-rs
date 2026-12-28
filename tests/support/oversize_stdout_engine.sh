#!/usr/bin/env bash
set -u
head -c 1100000 /dev/zero | tr '\0' 'A'
printf '\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
  esac
done
exit 0
