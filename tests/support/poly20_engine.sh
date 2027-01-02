#!/bin/sh
set -u
cr=$(printf '\r')
printf 'INFO context=512 expert_slots=8 experts=16 all_cached=0 expert_cache_mib=64 pool_workers=2 conversation_cache_mib=0\n'
printf 'READY 512 stop\n'
while IFS= read -r line || [ -n "$line" ]; do
  line=${line%"$cr"}
  case "$line" in
    QUIT) exit 0 ;;
    GEN*|GENI*)
      printf '%s\n' 'CSTAT expert_slots=8 experts=16 all_cached=1 expert_cache_mib=128 vram_free_mib=1024 vram_used_mib=2048'
      printf '%s\n' 'TTRACE {"kind":"request_start"}'
      printf '%s\n' 'RESUME 4'
      printf '%s\n' 'PP 4 4 1 1'
      printf '%s\n' 'SERR invalid 0 ignored'
      printf '%s\n' 'T 65'
      printf '%s\n' 'T 66'
      printf '%s\n' 'CSTAT expert_slots=8 experts=16 all_cached=0 expert_cache_mib=64 vram_free_mib=1024 vram_used_mib=1024'
      printf '%s\n' 'DONE 2 4 1.5 2.5 stop 0 0 0 0 0 0 0 0.0 4 0'
      ;;
    *) ;;
  esac
done
exit 0
