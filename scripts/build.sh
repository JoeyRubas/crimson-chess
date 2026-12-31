#!/bin/bash
# build.sh OUT NET : release build tuned on a recording of the engine at work (profile-guided optimisation), about a minute.
set -e
cd "$(dirname "$0")/../engine"
out=$1; net=$2; cpu=${BLOOD_CPU:-native}
export PATH="$PWD/../.tools/blood:$PATH"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
prof=$(command -v llvm-profdata || xcrun -f llvm-profdata)
BLOOD_CPU=$cpu blood build --opt 3 --lto full --pgo generate="$tmp" -o "$tmp/gen" > /dev/null
"$tmp/gen" bench 12 "$net" > /dev/null
"$prof" merge -o "$tmp/m.profdata" "$tmp"/*.profraw
BLOOD_CPU=$cpu blood build --opt 3 --lto full --pgo use="$tmp/m.profdata" -o "$out" 2>&1 | tail -1
