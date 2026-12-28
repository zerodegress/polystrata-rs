#!/usr/bin/env bash
set -u
printf 'READY 512 stop\n'
cancel_pending=0
ignore_stop=0
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
    "GEN 7 "*) cancel_pending=1 ;;
    "GEN 9 "*) ignore_stop=1 ;;
    "GEN 11 "*)
      for index in 1 2 3 4 5 6; do
        sleep 0.05
        printf 'PP %s 6 0 0.0\n' "$index"
      done
      printf 'T 65\nDONE 1 20 0 0 stop\n'
      ;;
    "GEN 5 "*) cancel_pending=1; printf 'T 65\n' ;;
    STOP)
      if [ "$ignore_stop" -eq 1 ]; then
        continue
      fi
      if [ "$cancel_pending" -eq 1 ]; then
        printf 'T 88\nDONE 2 20 0 0 cancel\n'
        cancel_pending=0
      else
        printf 'ERR unexpected test command\n'
      fi
      ;;
    "GEN 3 "*) printf 'T 258\nT 82\nT 259\nDONE 3 21 0 0 length\n' ;;
    "GEN 2 "*)
      if [ "$cancel_pending" -eq 0 ]; then
        printf 'T 79\nT 75\nDONE 2 20 0 0 length\n'
      else
        printf 'ERR unexpected test command\n'
      fi
      ;;
    *) printf 'ERR unexpected test command\n' ;;
  esac
done
exit 0
