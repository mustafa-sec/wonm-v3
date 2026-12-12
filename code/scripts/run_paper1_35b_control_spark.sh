#!/usr/bin/env bash
# Matched 35B MoE+GDN Pure-BF16 Naive AdamW Control (WONM v3 disabled) on DGX Spark GB10.
# Replays the EXACT verified corpus, rollout ledger (`attempts_ledger_b14_clean.jsonl`),
# replay SFT/DPO datasets, BF16 + 87.36x FLA + mmap_disk PLE + eager experts + torch.optim.AdamW
# hyperparameters as locked `Sec-35B-A3B-iter2` (`run_20261207T065932Z_ef8ea29c`), differing
# ONLY in `WONMv3ConsolidationConfig(enabled=False)`.
#
# Usage on Spark:
#   bash scripts/run_paper1_35b_control_spark.sh [--dry-run|--execute]
set -euo pipefail

MODE="${1:---dry-run}"
if [[ "${MODE}" != "--dry-run" && "${MODE}" != "--execute" ]]; then
  echo "Usage: $0 [--dry-run|--execute]" >&2
  exit 2
fi

IMG="sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
HOST_REPO="/home/mustafa/fortress-lab/qwen4-cyber-sota"
HOST_HF="/home/mustafa/fortress-lab/hf-cache"
OUT_DIR="${HOST_REPO}/artifacts/paper1_spark_35b_naive_control"
CNAME="paper1-35b-naive-control"

mkdir -p "${OUT_DIR}"
docker rm -f "${CNAME}" 2>/dev/null || true

EXTRA_GPU=()
if [[ "${MODE}" == "--execute" ]]; then
  EXTRA_GPU=(--gpus all)
fi

docker run --rm --name "${CNAME}" "${EXTRA_GPU[@]}" --network host --ipc host --entrypoint python3 \
  -e OPENBLAS_NUM_THREADS=4 \
  -e MKL_NUM_THREADS=4 \
  -e OMP_NUM_THREADS=4 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONPATH="/overlay:${HOST_REPO}" \
  -e TRITON_CACHE_DIR=/root/.triton/cache \
  -e FLA_USE_TMA=0 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e HF_HUB_OFFLINE=1 \
  -e HF_HOME="${HOST_HF}" \
  -v /usr/bin/docker:/usr/bin/docker:ro \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /home/mustafa/fortress-lab/spark-py-overlay-fla:/overlay:ro \
  -v /home/mustafa/fortress-lab/triton-cache:/root/.triton/cache \
  -v "${HOST_REPO}:${HOST_REPO}" \
  -v "${HOST_HF}:${HOST_HF}" \
  -v "${HOST_HF}:/root/.cache/huggingface" \
  -w "${HOST_REPO}" \
  "${IMG}" \
  -u "${HOST_REPO}/scripts/run_35b_naive_control.py" "${MODE}" \
  --corpus "${HOST_REPO}/artifacts/spark_arm64_iter2_verified_v3.jsonl" \
  --dual-manifest "${HOST_REPO}/moonshot_rlvr/dual_exclusion_manifest.json" \
  --dual-certificate "${HOST_REPO}/artifacts/spark_arm64_iter2_certificate_v3.json" \
  --release-manifest "${HOST_REPO}/artifacts/spark_arm64_iter2_release_v3.json" \
  --prevalidation-report "${HOST_REPO}/artifacts/spark_arm64_iter2_report_v3.json" \
  --split-manifest "${HOST_REPO}/moonshot_rlvr/split_manifest.json" \
  --model-snapshot-path "${HOST_HF}/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c06f0c19d9411aba77f8d5948f69ae825c7161cb" \
  --vllm-image "vllm/vllm-openai:qwen4" \
  --vllm-model-path "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c06f0c19d9411aba77f8d5948f69ae825c7161cb" \
  --hf-cache-dir "${HOST_HF}" \
  --trainer-hf-cache-dir "${HOST_HF}/hub" \
  --host-workspace-dir "${HOST_REPO}" \
  --container-workspace-dir "${HOST_REPO}" \
  --experts-implementation eager \
  --engram-storage mmap_disk \
  --engram-mmap-dir "${HOST_REPO}/artifacts/engram_mmap_cache" \
  --max-memory-gb 116.0 \
  --dpo-beta 0.25 \
  --max-turns 16 \
  --max-seq-tokens 12288 \
  --max-train-steps 160 \
  --decontam-shingle-policy strict_entity_and_substantive_span \
  --require-dpo-pairs \
  --base-url http://127.0.0.1:8000/v1 \
  --retention-baseline-json "${HOST_REPO}/artifacts/base_retention_164_100_receipt.json" \
  --output-dir "${OUT_DIR}" \
  --resume-rollouts-ledger "${HOST_REPO}/artifacts/sec_35b_a3b_rest_em_iter2_v3/run_20261206T183040Z_01ea239c/iter_1/attempts_ledger_b14_clean.jsonl" \
  --extra-sft-jsonl "${HOST_REPO}/artifacts/sec_35b_a3b_rest_em_iter1_promoted/run_20261205T201201Z_32b74983/iter_1/verified_sft.jsonl" \
  --extra-dpo-jsonl "${HOST_REPO}/artifacts/sec_35b_a3b_rest_em_iter1_promoted/run_20261205T201201Z_32b74983/iter_1/paired_dpo.jsonl" \
  --extra-sft-jsonl "${HOST_REPO}/artifacts/evchts_distilled_iter2_v3/verified_sft.jsonl"
