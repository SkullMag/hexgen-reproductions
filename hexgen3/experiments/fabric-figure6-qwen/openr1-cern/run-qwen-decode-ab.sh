#!/usr/bin/env bash
# Compare the two HexGen-2 dispatch paths on the same slice and frozen arrivals.
set -euo pipefail
gpu="$(realpath "$1")"
cpu="$(realpath "$2")"
output="$3"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$output"
prefix="decode-ab-$(date -u +%Y%m%dT%H%M%SZ)"
single_trace="$prefix-single.jsonl"
control=(bash "$here/switch-openr1.sh" "$gpu" "$cpu")
runtime=
port=29690

invoke() {
    local command
    printf -v command '%q ' "$@"
    printf '%s\n' "${command% }" >>"$output/commands.log"
    "$@"
}

stop() {
    if [[ -n "$runtime" ]]; then
        invoke "${control[@]}" stop hexgen2 "$runtime" >&2 || return
        runtime=
    fi
}
trap stop EXIT
invoke bash "$cpu" "cd ~/openr1-controller && head -n 1 workload/measured-s997.jsonl > $single_trace"

run_arm() {
    local seed="$1" mode="$2" reference="$3"
    local schedule="openr1-r085-s$seed"
    runtime="$prefix-$mode-s$seed"
    invoke env OPENR1_BATCH_ONE=0 OPENR1_REFERENCE_QWEN_MOE="$reference" \
        "${control[@]}" start hexgen2 "$runtime" "$port"
    port=$((port + 1))
    invoke bash "$cpu" "cd ~/openr1-controller && bash replay-openr1.sh hexgen2 warm-$runtime finite --request-timeout 100"
    invoke bash "$cpu" "cd ~/openr1-controller && bash replay-openr1.sh hexgen2 single-$runtime finite \
        --trace $single_trace --inflight 1 --request-timeout 450"
    local replay_status=0
    invoke bash "$cpu" "cd ~/openr1-controller && bash replay-openr1.sh hexgen2 $runtime online \
        --arrivals schedules/$schedule.json --duration 480 --request-timeout 450 --drain-timeout 460" || replay_status=$?
    invoke bash "$cpu" "cd ~/openr1-controller && tar -czf - -C runs $runtime warm-$runtime single-$runtime" \
        >"$output/$runtime-client.tgz"
    local role
    for role in prefill decode-1 decode-2; do
        invoke bash "$gpu" "$role" "cd ~/hexgen2-qwen && tar -czf - $runtime" >"$output/$runtime-$role.tgz"
    done
    stop
    return "$replay_status"
}

run_arm 997 reference 1
run_arm 997 routed 0
run_arm 305 routed 0
run_arm 305 reference 1
