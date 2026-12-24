#!/usr/bin/env bash
# Run from docs/h20-optimization/. Set QWEN36, QWEN35, QWEN4, BENCH_CACHE, VENV
# and SGLANG_BASE (baseline sglang tree) before running. Use a fresh output directory.
set -euo pipefail
phase=${1:-text}
case $phase in text|matrix|routes|sweep|check|all) ;; *) exit 2;; esac
run=$(mktemp -d "${TMPDIR:-/tmp}/h20-moe.XXXXXXXX")
printf 'Outputs: %s\n' "$run"
cp scripts/moe-up/{measure,run,sweep,verify,report}.py "$run/"
mkdir "$run/A" "$run/B"
git -C "${SGLANG_BASE:?Set SGLANG_BASE to a baseline sglang tree}" archive 215710f142 python | tar -x -C "$run/A"
cp -r "$run/A/python" "$run/B/"
git -C "$run/B" apply --whitespace=error "$PWD/patches/h20-moe-up.patch"
export BASE="$run/A"
source scripts/moe-up/env.sh
v=${QWEN36:?Set QWEN36 to the Qwen3.6-35B-A3B model directory}
w=${QWEN35:?Set QWEN35 to the Qwen3.5-35B-A3B model directory}
q=${QWEN4:?Set QWEN4 to the Qwen4-35B-A3B-FP8 model directory}
idle() {
    local free
    free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
    [[ $free -gt 96000 ]] || { printf 'GPU 0 not idle: %s MiB free\n' "$free" >&2; exit 1; }
}
launch() {
    local tag=$1 side=$2 model
    shift 2
    case $tag in v*) model=$v;; w*) model=$w;; q*) model=$q;; esac
    idle
    printf 'Running %s on %s\n' "$tag" "$side"
    python "$run/run.py" "$tag" "$run/$side" "$model" "$@"
}
unset NO_TRACE
if [[ $phase == sweep || $phase == all ]]; then
    idle
    python "$run/sweep.py" "$q" "$run/q-sweep.jsonl"
    python "$run/sweep.py" "$v" "$run/v-sweep.jsonl"
    python "$run/sweep.py" "$v" "$run/v-wide.jsonl" 1 2 3 4 5 6 7 8 10 12 13 16 24 32 48 64 96 128 256 512 1024 1536 2048 3072 4096
fi
if [[ $phase == check || $phase == all ]]; then
    idle
    PYTHONPATH="$run/B/python" python "$run/verify.py" "$v" "$run/v-check.jsonl"
    PYTHONPATH="$run/B/python" python "$run/verify.py" "$w" "$run/w-check.jsonl"
fi
if [[ $phase == matrix || $phase == all ]]; then
    for tag in qA1 vA1 wA1 vB1 wB1 qB1 vB2 vA2 wB2 wA2; do
        if [[ $tag == *2 ]]; then export NO_TRACE=1; fi
        launch "$tag" "${tag:1:1}"
    done
    unset NO_TRACE
fi
if [[ $phase == routes || $phase == all ]]; then
    for tag in vRA wRB wRA vRB; do launch "$tag" "${tag:2:1}" --enable-return-routed-experts; done
fi
if [[ $phase == text || $phase == all ]]; then
    for tag in vTA1 vTB1 wTB1 wTA1 vTB2 vTA2 wTA2 wTB2; do launch "$tag" "${tag:2:1}"; done
fi
python "$run/report.py"
