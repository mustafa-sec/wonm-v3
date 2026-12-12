#!/usr/bin/env bash
# Local DGX Spark 128 GB Pure-BF16 Paper 1 (WONM v3) Scaling Suite
# Runs zero-NF4 Pure-BF16 Qwen3-8B (already cached) + Qwen3-14B using
# the locked `colab/run_colab_multiseed_bf16.py` runner with native torch.optim.AdamW.
#
# Usage on Spark (ONLY when vLLM / REST-EM training is NOT using the GPU):
#   bash scripts/run_paper1_spark_bf16.sh [qwen8b|qwen14b|both]
set -euo pipefail

MODE="${1:-both}"
IMG="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
HOST_REPO="/home/mustafa/fortress-lab/qwen4-cyber-sota"
HOST_HF="/home/mustafa/fortress-lab/hf-cache"
OUT_DIR="${HOST_REPO}/artifacts/paper1_spark_bf16"
DATA_DIR="${HOST_REPO}/ablations/win_rtx3060_ablation/data"

mkdir -p "${OUT_DIR}"

run_model() {
  local MODEL_ID="$1"
  local OFFLINE_FLAG="$2"
  local EVAL_BS="$3"
  local CNAME="paper1-bf16-$(echo "${MODEL_ID}" | tr '/.' '--' | tr '[:upper:]' '[:lower:]')"
  echo "=== [SPARK PURE-BF16] Launching ${MODEL_ID} (eval_bs=${EVAL_BS}, offline=${OFFLINE_FLAG}) ==="
  docker rm -f "${CNAME}" 2>/dev/null || true
  local EXTRA_ARGS=()
  local EXTRA_ENV=()
  if [ "${OFFLINE_FLAG}" = "1" ]; then
    EXTRA_ARGS+=(--local-files-only)
    EXTRA_ENV+=(-e HF_HUB_OFFLINE=1)
  fi
  docker run --rm --name "${CNAME}" --gpus all --ipc host --entrypoint python3 \
    -e OPENBLAS_NUM_THREADS=4 \
    -e MKL_NUM_THREADS=4 \
    -e OMP_NUM_THREADS=4 \
    -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e PYTHONPATH="/overlay:${HOST_REPO}" \
    -e HF_HOME="${HOST_HF}" \
    -e HF_HUB_DISABLE_TELEMETRY=1 \
    -e TOKENIZERS_PARALLELISM=false \
    "${EXTRA_ENV[@]}" \
    -v /home/mustafa/fortress-lab/spark-py-overlay-fla:/overlay:ro \
    -v "${HOST_REPO}:${HOST_REPO}" \
    -v "${HOST_HF}:${HOST_HF}" \
    -w "${HOST_REPO}" \
    "${IMG}" \
    -u "${HOST_REPO}/colab/run_colab_multiseed_bf16.py" \
    --models "${MODEL_ID}" \
    --seeds 42 \
    --arms arm0,arm4a,arm4c,arm4d,arm4e \
    --data-dir "${DATA_DIR}" \
    --out-dir "${OUT_DIR}" \
    --no-drive-sync \
    --optimizer-type adamw \
    --eval-batch-size "${EVAL_BS}" \
    "${EXTRA_ARGS[@]}"
}

case "${MODE}" in
  qwen8b)
    run_model "Qwen/Qwen3-8B" "0" "24"
    ;;
  qwen14b)
    run_model "Qwen/Qwen3-14B" "0" "16"
    ;;
  both)
    run_model "Qwen/Qwen3-8B" "0" "24"
    run_model "Qwen/Qwen3-14B" "0" "16"
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected qwen8b|qwen14b|both)" >&2
    exit 2
    ;;
esac
echo "=== [SPARK PURE-BF16] COMPLETE (${MODE}) -> ${OUT_DIR} ==="
