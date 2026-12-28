#!/usr/bin/env bash
set -u
while [ "$#" -gt 0 ]; do
  case "$1" in
    --mmproj) shift 2 || true ;;
    *) shift ;;
  esac
done
printf 'READY mock\n'
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    QUIT) exit 0 ;;
    "ENC "*)
      rest="${line#ENC }"
      img="${rest%% *}"
      rec="${rest#* }"
      content="$(cat "$img" 2>/dev/null || true)"
      if [ "$content" = "FAIL" ]; then
        printf 'ERR bad image\n'
        continue
      fi
      if [ "$content" = "BADREC" ]; then
        printf 'BAD!' > "$rec"
        printf 'OK 2\n'
        continue
      fi
      case "$img" in
        *image0) rows=2 ;;
        *image1) rows=3 ;;
        *) rows=2 ;;
      esac
      if [ "$rows" = 2 ]; then
        printf 'SVE1\x02\x00\x00\x00\x02\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00' > "$rec"
      else
        printf 'SVE1\x03\x00\x00\x00\x03\x00\x00\x00\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00' > "$rec"
      fi
      printf 'OK %s\n' "$rows"
      ;;
    *) printf 'ERR unexpected command\n' ;;
  esac
done
exit 0
