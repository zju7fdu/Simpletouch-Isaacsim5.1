#!/usr/bin/env bash
# Hermetic launcher test. No real Hub, SSH, GPU, datasets or model.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd)
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
cd "$temp"
mkdir -p bin source/f3
cp "$root/f3/cloud.sh" source/f3/
cp "$root/tools/f3_start.sh" launch.sh
cat > bin/clean-environment <<'CHECK'
#!/bin/bash
set -eu
for name in HF_TOKEN HUGGING_FACE_HUB_TOKEN F3_HF_TOKEN F3_HF_DOWNLOAD_TOKEN F3_HF_UPLOAD_TOKEN f3_hub_auth download_key upload_key; do
    [[ ! -v $name ]] || { echo "Credential leak in $1: $name"; exit 98; }
done
CHECK
cat > bin/git <<'GIT'
#!/bin/bash
clean-environment git || exit 98
exec "$GIT_REAL" "$@"
GIT
cat > bin/python3.11 <<'VENV'
#!/bin/bash
set -eu
clean-environment bootstrap
mkdir -p "$3/bin"
cp "$HOME/bin/fake-python" "$3/bin/python"
VENV
cat > bin/fake-python <<'PY'
#!/bin/bash
set -eu
if [[ ${2:-} != f3/cloud.py ]]; then
    clean-environment hardware
    exit 0
fi
op=$3
if [[ $op == prepare ]];then
    [[ $HF_TOKEN == mock-reader || $HF_TOKEN == mock-combined ]]
else
    [[ $HF_TOKEN == mock-writer || $HF_TOKEN == mock-combined ]]
fi
unset HF_TOKEN
clean-environment hub
echo "$op ${4:-}" >> events
case "$op" in
    prepare) echo ready > .work/job.json ;;
    next)
        if [[ -e "$4.sent" ]]; then echo uploaded
        elif [[ -e "$4.done" ]]; then echo send
        else echo train; fi ;;
    before) ;;
    send) [[ -e "$4.done" ]] && [[ ${FAIL_UPLOAD:-} != 1 ]] || exit 41; touch "$4.sent" ;;
    collect-ready) touch checked ;;
    *) exit 91 ;;
esac
PY
cat > source/f3/run.sh <<'RUN'
set -eu
clean-environment run
echo "run $1" >> events
if [[ $1 == test ]];then echo ok > audit.json;else touch "$1.done";fi
RUN
echo 'clean-environment setup' > source/f3/setup.sh
echo 'clean-environment verify' > source/f3/prepare.sh
cat > bin/ssh <<'SSH'
#!/bin/bash
set -eu
clean-environment ssh
[[ "${!#}" == "bash -s -- a" || "${!#}" == "bash -s -- b" ]]
node=${!#}
script=$(cat)
[[ $script != *mock-reader* && $script != *mock-writer* && $script != *mock-combined* ]]
export F3_HF_DOWNLOAD_TOKEN=mock-reader F3_HF_UPLOAD_TOKEN=mock-writer
bash -s -- "${node: -1}" <<< "$script"
SSH
chmod +x bin/*
export GIT_REAL=$(command -v git)
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_ALLOW_PROTOCOL=file
git -C source init -q -b f3
git -C source add f3
git -C source -c user.name=test -c user.email=test@example.invalid -c commit.gpgSign=false commit -qm fixture
code=$(git -C source rev-parse HEAD)
run() {
    env -i HOME="$temp" PATH="$temp/bin:/usr/bin:/bin" GIT_REAL="$GIT_REAL" \
        GIT_ALLOW_PROTOCOL=file GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null \
        GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file://$temp/source.insteadOf" \
        GIT_CONFIG_VALUE_0=https://github.com/zju7fdu/Simpletouch-Isaacsim5.1.git \
        F3_CODE="$code" F3_INPUT_REV="$code" HF_OWNER=local "$@" </dev/null >>log 2>&1
}
split=(F3_HF_DOWNLOAD_TOKEN=mock-reader F3_HF_UPLOAD_TOKEN=mock-writer)
run bash launch.sh plan
if run bash launch.sh a; then exit 1;fi
if run "${split[@]}" F3_HF_TOKEN=mock-combined bash launch.sh a;then exit 1;fi
if run "${split[@]}" FAIL_UPLOAD=1 bash launch.sh a;then exit 1;else [[ $? -eq 41 ]];fi
run "${split[@]}" bash launch.sh a
run "${split[@]}" bash launch.sh a
a=SimpleTouch-hole-f3-01-a
[[ -e $a/pair-a.sent && -e $a/checked ]]
[[ $(grep -c '^run pair-a' "$a/events") == 1 && $(grep -c '^prepare' "$a/events") == 1 ]]
[[ $(grep -c '^send pair-a' "$a/events") == 2 ]]
run F3_HF_TOKEN=mock-combined F3_RUN=serial bash launch.sh both
[[ -e SimpleTouch-serial-both/pair-a.sent && -e SimpleTouch-serial-both/pair-b.sent ]]
printf 'host-a\nhost-b\n' > hosts.txt
run "${split[@]}" F3_RUN=parallel bash launch.sh ssh hosts.txt
[[ -e SimpleTouch-parallel-a/pair-a.sent && -e SimpleTouch-parallel-b/pair-b.sent ]]
if grep -E 'mock-(reader|writer|combined)|Credential leak' log; then exit 1;fi
echo 'PASS offline local Git clone, scoped and single tokens, mock SSH pair, no credential forwarding, upload-only retry, completed skip'
