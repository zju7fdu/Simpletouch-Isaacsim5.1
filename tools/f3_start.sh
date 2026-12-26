#!/usr/bin/env bash
# Single portable launcher. Only public configuration may be embedded in this file.
set +x
set +a
set -euo pipefail
umask 077
ulimit -c 0
# F3_RELEASE_CONFIG

fail() { printf '%s\n' "$*" >&2; exit 2; }
unset download_key upload_key single_key
download_key=${F3_HF_DOWNLOAD_TOKEN:-}
upload_key=${F3_HF_UPLOAD_TOKEN:-}
single_key=${F3_HF_TOKEN:-}
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN F3_HF_DOWNLOAD_TOKEN F3_HF_UPLOAD_TOKEN F3_HF_TOKEN
export F3_RUN=${F3_RUN:-hole-f3-01} ST_GPUS=${ST_GPUS:-8}
[[ ${F3_CODE:-} =~ ^[0-9a-f]{40}$ && ${F3_INPUT_REV:-} =~ ^[0-9a-f]{40}$ ]] || fail 'Set the exact F3_CODE and published F3_INPUT_REV.'
[[ ${HF_OWNER:-} =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && $F3_RUN =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || fail 'Check HF_OWNER and F3_RUN.'
[[ $ST_GPUS == 4 || $ST_GPUS == 8 ]] || fail 'Use 4 or 8 GPUs per host.'
export F3_CODE HF_OWNER F3_INPUT_REV
source_url=https://github.com/zju7fdu/Simpletouch-Isaacsim5.1.git

# Only the launcher and public pins travel over SSH. Workers supply their own
# secrets through their job environments. No keys are forwarded by this script.
dispatch_node() {
    local host=$1 node=$2
    {
        printf 'export HF_OWNER=%q F3_RUN=%q ST_GPUS=%q F3_CODE=%q F3_INPUT_REV=%q\n' \
            "$HF_OWNER" "$F3_RUN" "$ST_GPUS" "$F3_CODE" "$F3_INPUT_REV"
        cat "$0"
    } | ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -- "$host" "bash -s -- $node"
}

case ${1:-} in
    plan)
        printf 'Git %s\nInputs %s/SimpleTouch-F3-inputs @ %s\nOutput %s/SimpleTouch-F3-runs/runs/%s\nGPUs per node %s\n' \
            "$F3_CODE" "$HF_OWNER" "$F3_INPUT_REV" "$HF_OWNER" "$F3_RUN" "$ST_GPUS"
        exit ;;
    ssh)
        [[ $# == 2 && -f $2 && -f $0 ]] || fail 'Use bash start-f3.sh ssh hosts.txt'
        mapfile -t hosts < <(awk '!/^[[:space:]]*(#|$)/ {print}' "$2")
        [[ ${#hosts[@]} == 2 && ${hosts[0]} != "${hosts[1]}" ]] || fail 'Expected two distinct SSH aliases, A then B.'
        for host in "${hosts[@]}"; do
            [[ $host =~ ^([A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || fail 'Use one SSH alias per line.'
        done
        dispatch_node "${hosts[0]}" a & pid_a=$!
        dispatch_node "${hosts[1]}" b & pid_b=$!
        rc_a=0; rc_b=0
        wait "$pid_a" || rc_a=$?
        wait "$pid_b" || rc_b=$?
        printf 'Host A exit %d, host B exit %d\n' "$rc_a" "$rc_b"
        [[ $rc_a == 0 && $rc_b == 0 ]] || exit 1
        exit ;;
    a|b|both) [[ $# == 1 ]] || fail 'Supply only the node role.' ;;
    *) fail 'Usage: bash start-f3.sh a | b | both | ssh hosts.txt | plan' ;;
esac

if [[ -n $single_key ]]; then
    [[ -z $download_key && -z $upload_key ]] || fail 'Set either F3_HF_TOKEN or the two scoped tokens.'
    download_key=$single_key
    upload_key=$single_key
fi
unset single_key
if [[ -z $download_key || -z $upload_key ]]; then
    [[ -t 0 ]] || fail 'Provide F3_HF_DOWNLOAD_TOKEN and F3_HF_UPLOAD_TOKEN on each worker, or explicitly set F3_HF_TOKEN.'
    if [[ -z $download_key ]]; then
        read -rsp 'HF download token: ' download_key
        echo
    fi
    if [[ -z $upload_key ]]; then
        read -rsp 'HF runs upload token: ' upload_key
        echo
    fi
fi
[[ -n $download_key && -n $upload_key ]] || fail 'Missing Hub credential.'

parent=${F3_WORKDIR:-$PWD}
mkdir -p -- "$parent"
cd "$parent"
dir="SimpleTouch-$F3_RUN-$1"
exec 7>>".$dir.lock"
flock -n 7 || fail 'Another launcher is using this run and role.'
if [[ ! -e $dir ]]; then
    tmp=$(mktemp -d ".$dir.clone.XXXXXXXX")
    git clone --no-checkout --branch f3 --single-branch "$source_url" "$tmp"
    git -C "$tmp" checkout --detach "$F3_CODE"
    mv -T -- "$tmp" "$dir"
fi
[[ -d $dir/.git && ! -L $dir ]] || fail 'Use a dedicated F3 checkout.'
cd "$dir"
[[ $(git rev-parse HEAD) == "$F3_CODE" ]] || fail 'Existing checkout is a different version.'
git diff --quiet HEAD -- f3 tools patches || fail 'Unexpected code changes in checkout.'
[[ -z $(git ls-files --others --exclude-standard -- f3) ]] || fail 'Unexpected files under f3/.'
printf 'F3 %s node %s at %s\n' "$F3_RUN" "$1" "$PWD"
if [[ ! -x .venv/bin/python || ! -s .work/prepared.json ]] || ! cmp -s .work/job.json .work/prepared.json; then
    HF_TOKEN="$download_key" bash f3/cloud.sh prepare
fi
unset download_key
roles=("pair-$1")
if [[ $1 == both ]]; then roles=(pair-a pair-b); fi
for role in "${roles[@]}"; do
    HF_TOKEN="$upload_key" bash f3/cloud.sh auto "$role"
done
unset upload_key
