#!/usr/bin/env bash
set -u
printf 'READY 512 stop\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
    "GEN "*) printf 'T\t5\n' ;;
    *) ;;
  esac
done
exit 0
