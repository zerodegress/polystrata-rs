#!/usr/bin/env bash
set -u
head -c 5000 /dev/zero | tr '\0' 'x' >&2
printf 'TAILMARK\n' >&2
printf 'ERR startup boom\n'
exit 3
