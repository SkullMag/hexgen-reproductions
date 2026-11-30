#!/usr/bin/env bash
set -uo pipefail
run="$1"
trace="$2"
rc=0
bash replay-openr1.sh hexgen "$run" online --duration 180 --arrivals "schedules/$run.json" \
    --trace "$trace" --request-timeout 180 --drain-timeout 190 || rc=$?
printf '%s\n' "$rc" > "driver-status/$run.rc.tmp"
mv "driver-status/$run.rc.tmp" "driver-status/$run.rc"
