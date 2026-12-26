#!/usr/bin/env bash
# Verify pinned policy files, private asset indices & weights. ZIPs are verified in audit.py.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
[[ -s inputs/s0.sha256 ]] || { echo 'Copy the private inputs/ into this clone first (see f3/README.md)'; exit 2; }
if [[ ! -d src ]]; then
    if [[ ${1:-} == verify ]]; then echo 'Run bash f3/setup.sh first'; exit 2; fi
    S0_WORK="$PWD" bash tools/bootstrap.sh policy
fi
if [[ -e .git ]]; then
    git diff --quiet HEAD -- f3 tools/bootstrap.sh patches/simpletouch.patch || { echo "Use a clean F3 commit"; exit 2; }
    [[ -z $(git ls-files --others --exclude-standard -- f3) ]] || { echo "Unexpected files in f3/"; exit 2; }
fi
export LC_ALL=C
tmp=$(mktemp .manifest.XXXXXXXX)
trap 'rm -f -- "$tmp"' EXIT
{
    cat f3/pinned.sha256
    sha256sum f3/*.py f3/*.sh f3/*.txt f3/pinned.sha256 tools/bootstrap.sh patches/simpletouch.patch
} > "$tmp"
if [[ -e manifest.sha256 ]]; then
    cmp "$tmp" manifest.sha256 || { echo 'Code or file pins changed. Use a fresh clone for a different run.'; exit 2; }
elif [[ ${1:-} == verify || -e results ]]; then
    echo 'Missing manifest. Run setup in a fresh checkout.'; exit 2
fi
sha256sum --quiet -c "$tmp"
# A stray module can shadow a file with a correct digest.
extra=$(comm -23 <(find -H src/ -type f \( -name '*.py' -o -name '*.so' -o -name '*.pyc' \) ! -path '*/__pycache__/*' ! -path 'src/tests/*' | sort) <(cut -c67- f3/pinned.sha256 | sort))
[[ -z "$extra" ]] || { echo "Unexpected policy files $extra"; exit 2; }
if [[ ! -e manifest.sha256 ]]; then mv "$tmp" manifest.sha256; fi
echo "Verified F3 manifest $(sha256sum manifest.sha256 | cut -c1-64)"
