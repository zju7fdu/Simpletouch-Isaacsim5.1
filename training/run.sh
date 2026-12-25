#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
sha256sum --quiet -c "$REPO/configs/policy.sha256"
mkdir -p "$S0"/{audit,base,index,logs}
exec 8>>"$S0/train.lock"
flock -n 8 || exit 3
case ${1:-help} in
    fetch) unset HF_HUB_OFFLINE; exec "$PY" "$REPO/training/fetch.py" ;;
    data)
        "$PY" "$REPO/training/prepare_data.py"
        "$PY" "$REPO/training/tactile_stats.py"
        norm_args=()
        if [[ -e $SIMPLETOUCH_NORM_STATS_PATH ]];then norm_args+=(--validate-only);fi
        "$PY" scripts/univtac/recompute_norm_stats.py "${norm_args[@]}" --task insert_hole --data-root "$SIMPLETOUCH_DATA_ROOT" --episode-start 0 --episode-end 49 --output "$SIMPLETOUCH_NORM_STATS_PATH"
        "$PY" "$REPO/tools/check_stats.py" "$REPO/configs/norm_stats.json" "$SIMPLETOUCH_NORM_STATS_PATH"
        exit ;;
    convert) export JAX_PLATFORMS=cpu; exec "$PY" "$REPO/training/convert.py" ;;
    cache)
        exec "$PY" scripts/univtac/cache_t3_latents.py --task insert_hole --data-root "$SIMPLETOUCH_DATA_ROOT" --output-root "$SIMPLETOUCH_FUTURE_CACHE_ROOT" --tactile-encoder "$SIMPLETOUCH_T3_PATH" --tactile-preprocess-profile "$PROFILE" --episode-start 0 --episode-end 49 --pool-grid 6 --batch-size 24 --validate-samples 4 ;;
    dry-run)
        export SIMPLETOUCH_DRY_RUN=1
        exec bash "$REPO/training/train_univtac.sh" "${ARGS[@]}" actor.gradient_diagnostics_interval=0 ;;
    audit|check|train) mode=$1 ;;
    *) echo 'Usage: bash training/run.sh fetch|data|convert|cache|dry-run|audit|check|train'; exit 2 ;;
esac
[[ ${ST_GPUS:-4} == 4 ]] || exit 2
export S0_OUTPUT="$SIMPLETOUCH_OUTPUT_ROOT"
log=$(mktemp "$S0/logs/${mode}.XXXXXXXX")
exec > >(tee "$log") 2>&1
mkdir -p "$S0_OUTPUT" "$S0/inference"
final="$S0/inference/global_step_20000"
[[ $mode != train || ! -e "$final" ]] || { echo "Export exists: $final"; exit 3; }
# The extra post-update gradient probes caused OOM. Keep the actual joint losses.
ARGS+=("actor.gradient_diagnostics_interval=0")
echo "S0 override actor.gradient_diagnostics_interval=0"
unset SIMPLETOUCH_DRY_RUN
root="$S0_OUTPUT/s0_insert_hole_51/checkpoints"
step=0
for n in 20000 15000 10000 5000; do
    if [[ -s "$root/global_step_$n/_SUCCESS" ]]; then
        step=$n
        break
    fi
done
if (( step > 0 && step < 20000 )); then
    ARGS+=("runner.resume_dir=$root/global_step_$step")
    echo "Validating resume at $step"
fi
if [[ $mode == audit ]]; then
    "$PY" -Bu "$REPO/training/preflight.py" audit "${ARGS[@]}"
    exit 0
fi
if (( step < 20000 )) || [[ $mode == check ]]; then
    remaining=$(( (4-step/5000)*64 + 8 ))
    free=$(df -B1 --output=avail "$S0_OUTPUT" |tail -1)
    if (( free < remaining*1024**3 )); then
        echo "Budget $remaining GiB after preparation for remaining DCP + full weights. Use S0_WORK on a larger local disk."
        exit 3
    fi
    "$PY" -Bu "$REPO/training/preflight.py" check "${ARGS[@]}"
    [[ $mode == train ]] || exit 0
    cp "$S0/audit/fingerprint.json" "$log.fingerprint.json"
    echo "S0 full SFT: ranks=4, micro=8, accumulation=2, global=64, 20000 steps"
    [[ -z ${RAY_ADDRESS:-} ]] || { echo 'A standalone single-node job without RAY_ADDRESS is required'; exit 2; }
    unset S0_LOCAL_PROBE
    RAY_TMPDIR=$(mktemp -d /tmp/s0local.XXXXXX)
    export RAY_TMPDIR PYTHONFAULTHANDLER=1 RAY_OVERRIDE_RESOURCES='{"CPU":12}'
    echo "S0 local worker environment, Ray temp $RAY_TMPDIR"
    bash "$REPO/training/train_univtac.sh" "${ARGS[@]}"
fi
ckpt="$root/global_step_20000"
"$PY" -B -c 'import sys; from scripts.simpletouch.checkpoint import validate_checkpoint_completion; validate_checkpoint_completion(sys.argv[1])' "$ckpt"
"$PY" -Bu scripts/simpletouch/export_checkpoint.py \
    --weights "$ckpt/actor/model_state_dict/full_weights.pt" \
    --config "$ckpt/config.yaml" --norm-stats "$ckpt/norm_stats.json" \
    --tokenizer "$SIMPLETOUCH_TOKENIZER_PATH" --task insert_hole \
    --source 's0_isaac51_insert_hole_rgb_v1' --output "$final"
(
    cd "$S0/inference"
    sha256sum global_step_20000/{actor/model_state_dict/full_weights.pt,config.yaml,norm_stats.json,_SUCCESS} > SHA256SUMS.tmp
    cmp -s "$ckpt/actor/model_state_dict/full_weights.pt" "$final/actor/model_state_dict/full_weights.pt"
    mv SHA256SUMS.tmp SHA256SUMS
)
echo "TRAIN AND EXPORT COMPLETE $final"
