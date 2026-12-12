#!/usr/bin/env python3
"""35B MoE+GDN Pure-BF16 Naive AdamW Control for Paper 1 (WONM v3).

Replays the EXACT verified Phase-1 attempts_ledger.jsonl + replay SFT/DPO corpus
from `Sec-35B-A3B-iter2` on DGX Spark with `WONMv3ConsolidationConfig(enabled=False)`,
keeping EVERY other hyperparameter (base checkpoint, BF16 + 87.36x FLA + mmap PLE,
LoRA rank/alpha/targets, LR, steps, batch, seed, DPO beta, HumanEval-164 + GSM8K-100
retention gate) 100% IDENTICAL to the `WONM v3` run, without modifying a single byte
of frozen `moonshot_rlvr/run_rest_em_spark.py`!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lever_b.train_rlvr_recipe import WONMv3ConsolidationConfig
from moonshot_rlvr.run_rest_em_spark import (
    DEFAULT_DUAL_MANIFEST,
    DEFAULT_PREVALIDATION_REPORT,
    DEFAULT_SANDBOX_DOCKER_IMAGE,
    DEFAULT_SPARK_VLLM_IMAGE,
    DEFAULT_SPLIT_MANIFEST,
    DEFAULT_VERIFIED_CERT,
    DEFAULT_VERIFIED_CORPUS,
    DEFAULT_VERIFIED_RELEASE_MANIFEST,
    QWEN4_35B_A3B_PINNED_REVISION,
    RestEMSparkConfig,
    VLLMLifecycleController,
    run_dry_run,
    run_execute,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Matched 35B MoE+GDN Pure-BF16 Naive AdamW Control (WONM v3 disabled) on DGX Spark."
    )
    ap.add_argument("--resume-rollouts-ledger", type=pathlib.Path, required=True)
    ap.add_argument("--retention-baseline-json", type=pathlib.Path, required=True)
    ap.add_argument("--output-dir", type=pathlib.Path, required=True)
    ap.add_argument("--corpus", default=str(DEFAULT_VERIFIED_CORPUS))
    ap.add_argument("--dual-manifest", default=str(DEFAULT_DUAL_MANIFEST))
    ap.add_argument("--dual-certificate", default=str(DEFAULT_VERIFIED_CERT))
    ap.add_argument("--release-manifest", default=str(DEFAULT_VERIFIED_RELEASE_MANIFEST))
    ap.add_argument("--prevalidation-report", default=str(DEFAULT_PREVALIDATION_REPORT))
    ap.add_argument("--split-manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    ap.add_argument("--extra-sft-jsonl", action="append", default=[])
    ap.add_argument("--extra-dpo-jsonl", action="append", default=[])
    ap.add_argument("--model-snapshot-path", default=None)
    ap.add_argument("--vllm-model-path", default="")
    ap.add_argument("--hf-cache-dir", default="/home/mustafa/fortress-lab/hf-cache")
    ap.add_argument("--trainer-hf-cache-dir", default=None)
    ap.add_argument("--host-workspace-dir", default=None)
    ap.add_argument("--container-workspace-dir", default=None)
    ap.add_argument("--engram-storage", default="mmap_disk")
    ap.add_argument("--engram-mmap-dir", default=None)
    ap.add_argument("--experts-implementation", default="eager")
    ap.add_argument("--max-memory-gb", type=float, default=116.0)
    ap.add_argument("--max-train-steps", type=int, default=160)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--dpo-beta", type=float, default=0.25)
    ap.add_argument("--max-seq-tokens", type=int, default=12288)
    ap.add_argument("--decontam-shingle-policy", default="strict_entity_and_substantive_span")
    ap.add_argument("--require-dpo-pairs", action="store_true")
    ap.add_argument("--vllm-image", default=DEFAULT_SPARK_VLLM_IMAGE)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    if args.dry_run == args.execute:
        raise SystemExit("Pass exactly one of --dry-run or --execute")

    cfg = RestEMSparkConfig(
        model_id="Qwen/Qwen4-35B-A3B",
        model_revision=QWEN4_35B_A3B_PINNED_REVISION,
        model_snapshot_path=args.model_snapshot_path,
        served_model_name="Qwen/Qwen4-35B-A3B",
        vllm_image=args.vllm_image,
        vllm_model_path=args.vllm_model_path,
        hf_cache_dir=args.hf_cache_dir,
        trainer_hf_cache_dir=args.trainer_hf_cache_dir,
        host_workspace_dir=args.host_workspace_dir,
        container_workspace_dir=args.container_workspace_dir,
        quantization="bf16",
        expert_storage="bf16",
        experts_implementation=args.experts_implementation,
        engram_storage=args.engram_storage,
        engram_mmap_dir=args.engram_mmap_dir,
        offload_engram_tables_to_cpu=True,
        max_memory_gb=args.max_memory_gb,
        vllm_base_url=args.base_url,
        corpus_path=args.corpus,
        dual_manifest_path=args.dual_manifest,
        dual_certificate_path=args.dual_certificate,
        release_manifest_path=args.release_manifest,
        prevalidation_report_path=args.prevalidation_report,
        split_manifest_path=args.split_manifest,
        output_dir=str(args.output_dir),
        iterations=1,
        rollout_k=2,
        max_turns=args.max_turns,
        extra_sft_jsonl=tuple(args.extra_sft_jsonl or ()),
        extra_dpo_jsonl=tuple(args.extra_dpo_jsonl or ()),
        dpo_beta=args.dpo_beta,
        max_seq_tokens=args.max_seq_tokens,
        decontam_shingle_policy=args.decontam_shingle_policy,
        require_dpo_pairs=bool(args.require_dpo_pairs),
        humaneval_limit=164,
        gsm8k_limit=100,
        sandbox_mode="docker",
        sandbox_docker_image=DEFAULT_SANDBOX_DOCKER_IMAGE,
        wonm_v3=WONMv3ConsolidationConfig(enabled=False),
        wonm_disable_norm_clamp=True,
        wonm_consolidation_scale=1.0,
    )

    if args.dry_run:
        summary = run_dry_run(cfg)
        print(json.dumps({"control": "35b_naive_adamw", "wonm_enabled": cfg.wonm_v3.enabled, "status": "DRY_RUN_OK", "corpus_tasks": summary.get("corpus_task_count")}, indent=2))
        return 0

    # When starting from a clean/stopped GPU (e.g. after standalone BF16 sweeps), qwen4-cyber-vllm
    # is already absent; allow_missing_container=True verifies GPU/RAM headroom directly without
    # modifying frozen moonshot_rlvr/run_rest_em_spark.py.
    _orig_pause = VLLMLifecycleController.pause_vllm

    def _pause_allow_missing(self, *p_args, **p_kwargs):
        p_kwargs.setdefault("allow_missing_container", True)
        return _orig_pause(self, *p_args, **p_kwargs)

    VLLMLifecycleController.pause_vllm = _pause_allow_missing  # type: ignore[method-assign]

    try:
        summary = run_execute(
            cfg,
            retention_baseline_json=args.retention_baseline_json,
            max_train_steps=args.max_train_steps,
            resume_rollouts_ledger=args.resume_rollouts_ledger,
            manage_vllm_lifecycle=True,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    except Exception as exc:
        # Even if Naive AdamW FAILS the <=1.0pp retention gate (an expected control outcome!),
        # Phase-3 retention_gate_report_*.json and iteration_summary.json are already written!
        reports = sorted(args.output_dir.rglob("retention_gate_report_*.json"))
        if reports:
            rep = json.loads(reports[-1].read_text(encoding="utf-8"))
            print(
                json.dumps(
                    {
                        "control": "35b_naive_adamw",
                        "status": "RETENTION_REPORT_CAPTURED",
                        "exception": f"{type(exc).__name__}: {exc}",
                        "retention_report_path": str(reports[-1]),
                        "humaneval_passed": rep.get("humaneval_passed"),
                        "humaneval_pct": rep.get("humaneval_pct"),
                        "gsm8k_passed": rep.get("gsm8k_passed"),
                        "gsm8k_pct": rep.get("gsm8k_pct"),
                        "retention_gate_passed": rep.get("retention_gate_passed"),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
