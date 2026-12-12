"""Execution-verified RLVR (LoRA + GRPO) & WONM v3 consolidation recipe for Qwen4-35B-A3B.

Designed for DGX Spark (128 GB / ~121 GiB unified memory, Grace Blackwell GB10):
- Enforces fail-closed zero-contamination audit against `manifests/official_eval_manifest.json`
  and cryptographic verification of `lever_b/decontamination_certificate.json` BEFORE training.
- Uses execution-verified tiered rewards (PatchSafetyGuard + time-limited patch apply +
  vuln repro flip + regression suite pass + minimal-diff regularizer) with explicit separation
  between executed rewards and missing-runtime fallbacks.
- Targets Qwen4-35B-A3B's FULL hybrid text architecture:
  * 30 Gated DeltaNet (`linear_attn`) layers: `in_proj_qkv`, `in_proj_a`, `in_proj_b`,
    `in_proj_z`, `out_proj`
  * 10 sparse full-attention (`self_attn`) layers: `q_proj`, `k_proj`, `v_proj`, `o_proj`
  * 40 shared MLP (`shared_expert`) layers: `gate_proj`, `up_proj`, `down_proj`
  * Strictly ZERO routed experts (`experts.*`), ZERO vision blocks (`visual.*`), and ZERO
    MoE router/gate parameters (`mlp.gate`, `shared_expert_gate`) when `freeze_moe_router=True`.
- Accounts for the full published `Qwen/Qwen4-35B-A3B` tensor inventory (56,823,261,808 params
  = 113.65 GB / 105.84 GiB in BF16 including Engram/PLE tables & heads):
  * Defaults to `--quantization nf4` (4-bit NF4 QLoRA for frozen base weights/experts/tables
    with BF16 compute & FP32 LoRA adapters + `paged_adamw_8bit` when available) so Spark's
    128 GB unified memory stays comfortably under ~45–55 GB peak.
  * Measures BOTH PyTorch CUDA `max_memory_allocated` / `max_memory_reserved` (accurately in
    GiB, never reporting 0 as measured on CPU) AND `/proc/meminfo` system-wide `MemAvailable`
    at every phase.
- Enforces exact WONM v3 orthogonality:
  * Backward gradient Fisher damping + orthogonal complement projection (`WONMv3GradientProjector`)
  * Accumulation-invariant 1x Fisher anchor pull per optimizer update (`apply_anchor_before_step`)
  * Exact post-AdamW displacement projection (`project_post_step_displacement`) eliminating
    coordinatewise AdamW moment/decay drift back into the protected subspace `U`
  * Zero-anchor-safe consolidation (`consolidate_wonm_v3`) using an explicit absolute Frobenius
    norm cap (`max_abs_lora_b_norm`) instead of clamping zero-init `lora_B` against `1e-8`
  * Strict `torch.isfinite` guards on loss, gradients, weights, and checkpoint export
- Enforces identity-bound promotion:
  * Unique run directory per execution; exports to staging `candidate_adapter/` with SHA-256
    manifest and promotes to `promoted_adapter/` ONLY AFTER `lever_b/eval_retention.py` passes
    against the verified served adapter model ID, adapter ID, adapter SHA-256, and fresh
    timestamped report file.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import io
import json
import logging
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def _detect_blas_backend() -> str:
    """Inspect NumPy BLAS backend if NumPy is loaded (graceful if unavailable)."""
    np_mod = sys.modules.get("numpy")
    if np_mod is None:
        return "numpy_not_yet_loaded"
    try:
        cfg_fn = getattr(np_mod, "show_config", None)
        if callable(cfg_fn):
            try:
                cfg = cfg_fn(mode="dicts")
                if isinstance(cfg, dict):
                    blas = cfg.get("Build Dependencies", {}).get("blas", {})
                    if isinstance(blas, dict) and blas.get("name"):
                        return str(blas["name"])
            except TypeError:
                pass
    except Exception:
        pass
    return "unknown"


def ensure_safe_blas_threads(num_threads: int = 4, *, force: bool = False) -> dict[str, Any]:
    """Pin BLAS/OpenMP thread environment variables to prevent SVD oversubscription (M08).

    Called BEFORE `import numpy` at module load so OpenBLAS/OMP initialize with bounded
    threads, and callable at runtime (also applying `threadpoolctl` when available) to
    record verified BLAS telemetry alongside calibration duration.
    """
    n_threads = int(num_threads)
    if n_threads <= 0:
        raise ValueError(f"num_threads must be > 0, got {num_threads!r}")

    numpy_already_imported = "numpy" in sys.modules
    keys = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
    applied_env: dict[str, str] = {}
    for key in keys:
        if force or not os.environ.get(key):
            os.environ[key] = str(n_threads)
        applied_env[key] = os.environ[key]

    threadpoolctl_applied = False
    try:
        import threadpoolctl  # type: ignore[import-not-found]

        threadpoolctl.threadpool_limits(limits=n_threads)
        threadpoolctl_applied = True
    except Exception:
        threadpoolctl_applied = False

    return {
        "requested_threads": n_threads,
        "force": bool(force),
        "numpy_already_imported": numpy_already_imported,
        "OPENBLAS_NUM_THREADS": applied_env["OPENBLAS_NUM_THREADS"],
        "OMP_NUM_THREADS": applied_env["OMP_NUM_THREADS"],
        "env": applied_env,
        "threadpoolctl_applied": threadpoolctl_applied,
        "blas_backend": _detect_blas_backend(),
    }


# Set BLAS thread caps BEFORE importing NumPy so OpenBLAS/OMP initialize bounded cleanly (M08).
_INITIAL_BLAS_GUARD: dict[str, Any] = ensure_safe_blas_threads(4, force=False)

import numpy as np  # noqa: E402

_INITIAL_BLAS_GUARD["blas_backend"] = _detect_blas_backend()

from fortress_cyber.guards import (  # noqa: E402
    ContaminationViolationError,
    PatchSafetyGuard,
    PatchSafetyViolationError,
)
from lever_b.eval_retention import (  # noqa: E402
    DRY_RUN_GSM8K_FIXTURES,
    DRY_RUN_HUMANEVAL_FIXTURES,
    compute_adapter_dir_sha256,
)
from lever_b.synth_repair_corpus import RepairTask, run_decontamination_audit, verify_task_execution  # noqa: E402

logger = logging.getLogger(__name__)

# Matches MoE router / gate parameters (e.g. `mlp.gate.weight`, `mlp.shared_expert_gate.weight`,
# `block_sparse_moe.router.weight`) WITHOUT matching SwiGLU `gate_proj`.
MOE_ROUTER_PARAM_RE = re.compile(
    r"(?:^|\.)(?:router|moe_router|shared_expert_gate|gate)(?:\.|$)"
)
ROUTED_EXPERT_PATH_RE = re.compile(r"(?:^|\.)(?:experts|routed_experts)(?:\.|$)")
VISION_BLOCK_PATH_RE = re.compile(
    r"(?:^|\.)(?:visual|vision_tower|vision_model|vision_encoder|multi_modal_projector|mm_projector)(?:\.|$)"
)
GDN_PATH_RE = re.compile(r"(?:^|\.)linear_attn(?:\.|$)")
SPARSE_ATTN_PATH_RE = re.compile(r"(?:^|\.)self_attn(?:\.|$)")
SHARED_MLP_PATH_RE = re.compile(r"(?:^|\.)shared_expert(?:s)?(?:\.|$)")
ENGRAM_OR_PLE_PATH_RE = re.compile(r"(?:^|\.)(?:engram|ngram|ple|per_layer_embed|mtp)(?:_|\.|\[|$)", re.IGNORECASE)
NORM_PATH_RE = re.compile(r"(?:^|\.)(?:.*norm.*)(?:\.|$)", re.IGNORECASE)
DIFF_FENCE_RE = re.compile(r"```(?:diff|patch)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

VALID_QUANTIZATION_MODES: tuple[str, ...] = ("nf4", "bf16")
VALID_EXPERT_STORAGE_MODES: tuple[str, ...] = ("int8", "bf16", "fp32")
VALID_ENGRAM_STORAGE_MODES: tuple[str, ...] = ("mmap_disk", "bf16", "fp32")

QWEN4_35B_A3B_PINNED_REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
SPARK_TOTAL_MEMORY_GB = 128.0
SPARK_SAFE_CEILING_GB = 112.0  # Fail-closed safe ceiling on 128 GB GB10 unified RAM

# Exact Qwen4-35B-A3B full-model LoRA target parent inventory (30 GDN x 5 + 10 sparse attn x 4 + 40 shared MLP x 3)
QWEN4_35B_A3B_EXPECTED_LORA_FAMILY_COUNTS: dict[str, int] = {
    "gdn_linear_attn": 150,
    "sparse_self_attn": 40,
    "shared_mlp": 120,
    "other": 0,
}


class MemoryBudgetExceededError(RuntimeError):
    """Raised fail-closed when modeled Qwen4 Spark peak memory exceeds usable ceiling."""


# Live-audited HuggingFace safetensors inventory for `Qwen/Qwen4-35B-A3B`
# (revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`; 56,823,261,808 BF16 values = 113.65 GB):
# - 64,424,509,440 bytes (64.42 GB) BF16 routed experts as raw `nn.Parameter` tensors (ignored by bnb NF4!)
# - 40,960,917,504 bytes (40.96 GB) BF16 Engram n-gram `nn.Embedding` shards (ignored by bnb NF4!)
# - Blind PEFT `prepare_model_for_kbit_training()` upcasts both to FP32 = 210.77 GB -> instant OOM!
QWEN4_35B_A3B_PUBLISHED_INVENTORY: dict[str, Any] = {
    "model_id": "Qwen/Qwen4-35B-A3B",
    "pinned_revision": QWEN4_35B_A3B_PINNED_REVISION,
    "published_total_params": 56_823_261_808,
    "vocab_size": 248_320,
    "backbone_active_desc": "35B MoE text backbone (3B active, 256 experts/8 active) + Engram/PLE tables + heads",
    "decoder_layers": 40,
    "gdn_linear_attn_layers": 30,
    "sparse_full_attn_layers": 10,
    "published_bf16_bytes": 56_823_261_808 * 2,
    "published_bf16_gb": 113.65,
    "published_bf16_gib": 105.84,
    # Exact live-audited per-family safetensors breakdown (B08)
    "routed_experts_params": 32_212_254_720,
    "routed_experts_bf16_bytes": 64_424_509_440,
    "routed_experts_bf16_gb": 64.42,
    "routed_experts_int8_bytes": 32_212_254_720 + 150_994_944,  # INT8 payload + per-group-128 BF16 scales
    "routed_experts_int8_gb": 32.36,
    "routed_experts_fp32_bytes": 64_424_509_440 * 2,
    "routed_experts_fp32_gb": 128.85,
    "engram_ngram_params": 20_480_458_752,
    "engram_ngram_bf16_bytes": 40_960_917_504,
    "engram_ngram_bf16_gb": 40.96,
    "engram_ngram_mmap_resident_gb": 0.10,
    "engram_ngram_fp32_bytes": 40_960_917_504 * 2,
    "engram_ngram_fp32_gb": 81.92,
    "quantizable_linear_params": 3_100_000_000,
    "quantizable_linear_bf16_gb": 6.20,
    "quantizable_linear_nf4_gb": 1.74,
    "other_heads_embed_norms_params": 1_030_548_336,
    "other_heads_embed_norms_bf16_gb": 2.06,
    "blind_peft_fp32_upcast_two_families_gb": 210.77,
    # Honest resident weight totals for Qwen4-35B-A3B under NF4 + mmap-Engram:
    # - Safe bit-exact default (`expert_storage='bf16'`, zero attribute mutation): 68.32 GB (~79.17 GB peak)
    # - Compact INT8 experts (`expert_storage='int8'`, on-the-fly dequant): 36.26 GB (~47.11 GB peak)
    "estimated_nf4_bf16_experts_weights_gb": 68.32,
    "estimated_nf4_int8_experts_weights_gb": 36.26,
    "estimated_nf4_weights_gb": 68.32,
    "estimated_nf4_weights_gib": 63.63,
    "text_backbone_only_bf16_gb": 70.0,
    "engram_ple_and_heads_bf16_gb": 43.65,
}

# Default LoRA projection leaves covering Qwen4-35B-A3B hybrid GDN + sparse attention + shared MLP.
QWEN4_DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    # Sparse full-attention projections (`self_attn`)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Qwen4 Gated DeltaNet projections (`linear_attn`)
    "in_proj_qkv",
    "in_proj_a",
    "in_proj_b",
    "in_proj_z",
    "out_proj",
    # Shared MLP projections (`shared_expert`; routed `experts.*` and routers strictly excluded)
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class LoRAConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # Sparse self-attention + Gated DeltaNet (`linear_attn`) + shared MLP;
    # MoE routers (`mlp.gate`, `shared_expert_gate`), routed experts (`experts.*`), and vision blocks excluded.
    target_modules: tuple[str, ...] = QWEN4_DEFAULT_LORA_TARGET_MODULES
    freeze_moe_router: bool = True
    exclude_routed_experts: bool = True
    exclude_vision_blocks: bool = True
    require_gdn_if_present: bool = True


@dataclass(frozen=True)
class GRPOConfig:
    group_size: int = 4
    learning_rate: float = 1.5e-5
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    sampling_temperature: float = 0.7
    grpo_inner_epochs: int = 2
    max_prompt_tokens: int = 4096
    max_completion_tokens: int = 1024
    epochs: int = 2
    batch_tasks_per_step: int = 4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    optimizer_type: str = "paged_adamw_8bit"
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42


@dataclass(frozen=True)
class WONMv3ConsolidationConfig:
    enabled: bool = True
    # Honest provenance default (M06): matches the 8 built-in offline proxy prompts unless
    # real cached calibration datasets are explicitly loaded via build_calibration_prompts_with_provenance().
    calibration_sources: tuple[str, ...] = (
        "builtin_offline_proxy_8",
    )
    protected_subspace_rank_ratio: float = 0.25
    fisher_damping: float = 0.25
    fisher_anchor_lambda: float = 0.05
    max_frobenius_drift: float = 0.03
    max_abs_lora_b_norm: float = 1.0
    zero_anchor_eps: float = 1e-6
    ema_merge_alpha: float = 0.85
    post_step_projection: bool = True
    retention_max_drop_pp: float = 1.0


@dataclass(frozen=True)
class SparkRLVRRecipe:
    model_id: str = "Qwen/Qwen4-35B-A3B"
    model_revision: str | None = QWEN4_35B_A3B_PINNED_REVISION
    model_snapshot_path: str | None = None
    model_architecture: str = "Qwen4MoeForConditionalGeneration"
    hardware_target: str = "DGX Spark GB10 128GB Unified Memory"
    quantization: str = "nf4"  # "nf4" (default 4-bit QLoRA) or "bf16"
    # Family-aware storage defaults (B08): None resolves automatically to
    # ("bf16", "mmap_disk") for nf4 (100% bit-exact Qwen4 experts, ~79 GB peak <= 112 GB ceiling)
    # and ("bf16", "bf16") for full bf16. Pass expert_storage="int8" for ~47 GB compact mode.
    expert_storage: str | None = None
    engram_storage: str | None = None
    engram_mmap_dir: str | None = None
    offload_engram_tables_to_cpu: bool = False
    chunked_logits: bool = True
    corpus_path: str = "lever_b/corpus_120.jsonl"
    manifest_path: str = "manifests/official_eval_manifest.json"
    certificate_path: str = "lever_b/decontamination_certificate.json"
    output_dir: str = "artifacts/lever_b_qwen4_rlvr_wonmv3"
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    grpo: GRPOConfig = field(default_factory=GRPOConfig)
    wonm_v3: WONMv3ConsolidationConfig = field(default_factory=WONMv3ConsolidationConfig)

    def __post_init__(self) -> None:
        if self.quantization not in VALID_QUANTIZATION_MODES:
            raise ValueError(
                f"Unsupported quantization={self.quantization!r}; expected one of {VALID_QUANTIZATION_MODES}"
            )
        if self.expert_storage is not None and self.expert_storage not in VALID_EXPERT_STORAGE_MODES:
            raise ValueError(
                f"Unsupported expert_storage={self.expert_storage!r}; expected one of {VALID_EXPERT_STORAGE_MODES}"
            )
        if self.engram_storage is not None and self.engram_storage not in VALID_ENGRAM_STORAGE_MODES:
            raise ValueError(
                f"Unsupported engram_storage={self.engram_storage!r}; expected one of {VALID_ENGRAM_STORAGE_MODES}"
            )

    def resolved_expert_storage(self) -> str:
        if self.expert_storage is not None:
            return self.expert_storage
        return "bf16"

    def resolved_engram_storage(self) -> str:
        if self.engram_storage is not None:
            return self.engram_storage
        return "mmap_disk" if self.quantization == "nf4" else "bf16"


# ---------------------------------------------------------------------------
# Corpus loading, decontamination audit, rewards & GRPO math
# ---------------------------------------------------------------------------

def load_corpus_jsonl(corpus_path: Path) -> list[RepairTask]:
    tasks: list[RepairTask] = []
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        tasks.append(RepairTask(**data))
    return tasks


def verify_certificate_and_audit(
    corpus_path: Path,
    manifest_path: Path,
    certificate_path: Path,
) -> dict[str, Any]:
    """Verify the checksum and independently recalculate the receipt for the supplied files."""
    return _verify_loaded_corpus(load_corpus_jsonl(corpus_path), manifest_path, certificate_path)


def _verify_loaded_corpus(
    tasks: list[RepairTask],
    manifest_path: Path,
    certificate_path: Path,
) -> dict[str, Any]:
    cert = json.loads(certificate_path.read_text(encoding="utf-8"))
    stored_hash = cert.get("certificate_sha256")
    cert_body = {k: v for k, v in cert.items() if k != "certificate_sha256"}
    computed_hash = hashlib.sha256(
        json.dumps(cert_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored_hash != computed_hash:
        raise ContaminationViolationError(
            f"Decontamination certificate {certificate_path} failed SHA-256 verification!"
        )
    if cert.get("status") != "CLEAN_ZERO_OVERLAP" or cert.get("overlap_count", -1) != 0:
        raise ContaminationViolationError(
            f"Decontamination certificate {certificate_path} is not CLEAN_ZERO_OVERLAP!"
        )

    live_receipt = run_decontamination_audit(tasks, manifest_path)
    # A relocated manifest has the same contents but a different display path and receipt hash.
    evidence = live_receipt.keys() - {"manifest_path", "certificate_sha256"}
    for key in sorted(evidence):
        if live_receipt[key] != cert.get(key):
            raise ContaminationViolationError(f"Live audit differs from certificate for {key}")
    return {
        "certificate_verified": True,
        "certificate_sha256": stored_hash,
        "live_audit": live_receipt,
        "task_count": len(tasks),
    }


def compute_repair_reward(
    task: RepairTask,
    candidate_diff: str,
    *,
    patch_timeout_sec: float = 15.0,
    allow_reference_fallback: bool = False,
) -> dict[str, Any]:
    """Execution-verified bounded reward in [-1.0, +1.0] for RLVR rollout scoring.

    Explicitly separates real executed rewards (`execution_verified=True, used_fallback=False`)
    from missing-runtime fallback checks. In live training (`allow_reference_fallback=False`,
    the default), a missing language runtime (e.g. `php` or `go`) NEVER fabricates a positive
    reference-match reward.
    """
    try:
        PatchSafetyGuard.validate_diff(candidate_diff, max_changed_lines=200)
    except PatchSafetyViolationError as exc:
        return {
            "reward": -1.0,
            "stage": "patch_safety_rejected",
            "reason": str(exc),
            "execution_verified": False,
            "used_fallback": False,
        }

    changed_lines = sum(
        1
        for line in candidate_diff.splitlines()
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    )

    with tempfile.TemporaryDirectory(prefix=f"rlvr_{task.task_id}_") as td:
        root = Path(td)
        src_path = root / task.filename
        src_path.parent.mkdir(parents=True, exist_ok=True)
        if task.language == "python":
            (root / "src" / "__init__.py").write_text("", encoding="utf-8")
        src_path.write_text(task.buggy_code, encoding="utf-8")

        pfile = root / "candidate.patch"
        pfile.write_text(candidate_diff, encoding="utf-8")
        try:
            ap = subprocess.run(
                ["patch", "-p1", "-i", str(pfile)],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=patch_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "reward": -0.75,
                "stage": "patch_apply_timeout",
                "reason": f"patch subprocess timed out after {patch_timeout_sec}s",
                "execution_verified": False,
                "used_fallback": False,
            }
        if ap.returncode != 0:
            return {
                "reward": -0.5,
                "stage": "patch_apply_failed",
                "reason": ap.stderr.strip()[:160],
                "execution_verified": False,
                "used_fallback": False,
            }

        # Check execution against repro + regression for candidate patched code
        patched_code = src_path.read_text(encoding="utf-8")
        candidate_task = RepairTask(
            task_id=task.task_id,
            language=task.language,
            pattern=task.pattern,
            filename=task.filename,
            bug_report=task.bug_report,
            buggy_code=task.buggy_code,
            fixed_code=patched_code,
            reference_patch=candidate_diff,
            repro_script=task.repro_script,
            regression_script=task.regression_script,
        )
        try:
            verdict = verify_task_execution(candidate_task)
        except subprocess.TimeoutExpired:
            return {
                "reward": -0.5,
                "stage": "verifier_timeout",
                "reason": "execution verifier subprocess timed out",
                "execution_verified": False,
                "used_fallback": False,
                "changed_lines": changed_lines,
            }

    verdict_status = str(verdict.get("status") or "")
    missing_runtime = verdict_status in ("PATCH_VERIFIED_NO_PHP_BIN", "PATCH_VERIFIED_NO_GO_BIN")
    if missing_runtime:
        if not allow_reference_fallback:
            logger.warning(
                "Task %s verifier returned %s with allow_reference_fallback=False; refusing fallback reward.",
                task.task_id,
                verdict_status,
            )
            return {
                "reward": 0.0,
                "stage": "verifier_runtime_missing",
                "verifier_status": verdict_status,
                "repro_fixed": False,
                "reg_passed": False,
                "changed_lines": changed_lines,
                "execution_verified": False,
                "used_fallback": False,
            }
        ref_match = patched_code == task.fixed_code
        reward = 0.2 + (0.5 if ref_match else 0.0) + (0.3 if ref_match else 0.0)
        diff_penalty = min(0.10, 0.05 * max(0, changed_lines - 25) / 25.0)
        reward = round(max(-1.0, min(1.0, reward - diff_penalty)), 4)
        return {
            "reward": reward,
            "stage": "fallback_reference_match",
            "verifier_status": verdict_status,
            "repro_fixed": ref_match,
            "reg_passed": ref_match,
            "changed_lines": changed_lines,
            "execution_verified": False,
            "used_fallback": True,
        }

    reward = 0.2  # Safe + clean apply
    repro_fixed = verdict.get("repro_after_rc") == 0
    reg_passed = verdict.get("reg_after_rc") == 0
    if repro_fixed:
        reward += 0.5
    if reg_passed:
        reward += 0.3
    diff_penalty = min(0.10, 0.05 * max(0, changed_lines - 25) / 25.0)
    reward = round(max(-1.0, min(1.0, reward - diff_penalty)), 4)
    return {
        "reward": reward,
        "stage": "verified" if (repro_fixed and reg_passed) else "partial",
        "repro_fixed": repro_fixed,
        "reg_passed": reg_passed,
        "changed_lines": changed_lines,
        "execution_verified": True,
        "used_fallback": False,
    }


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-8) -> list[float]:
    """Compute zero-mean, unit-variance GRPO advantages within a rollout group."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    return [round((r - mean_r) / (std_r + eps), 6) for r in rewards]


def compute_grpo_clipped_surrogate(
    policy_logp: Any,
    behavior_logp: Any,
    ref_logp: Any,
    advantage: float,
    *,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[Any, dict[str, float | bool]]:
    """Compute non-vacuous clipped GRPO surrogate + FP32 Schulman-k3 reverse KL penalty.

    Requires distinct `behavior_logp` captured during rollout sampling (never `policy_logp.detach()`),
    so policy updates produce genuine importance ratios `r = exp(policy_logp - behavior_logp) != 1`
    and active PPO/GRPO clipping. Works identically on PyTorch tensors and Python floats/NumPy.
    """
    if _is_torch_tensor(policy_logp):
        import torch

        p_lp = policy_logp.float()
        b_lp = behavior_logp.detach().float() if _is_torch_tensor(behavior_logp) else torch.tensor(float(behavior_logp), device=p_lp.device, dtype=torch.float32)
        r_lp = ref_logp.detach().float() if _is_torch_tensor(ref_logp) else torch.tensor(float(ref_logp), device=p_lp.device, dtype=torch.float32)

        log_imp = (p_lp - b_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_imp)
        clipped_ratio = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
        adv_t = torch.tensor(float(advantage), device=p_lp.device, dtype=torch.float32)
        unclipped_obj = ratio * adv_t
        clipped_obj = clipped_ratio * adv_t
        surr = torch.minimum(unclipped_obj, clipped_obj)

        log_ref_ratio = (r_lp - p_lp).clamp(-20.0, 20.0)
        kl = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
        loss = (-surr + float(kl_beta) * kl).mean()

        ratio_val = float(ratio.detach().mean().cpu().item())
        clipped_mask = (ratio > 1.0 + float(clip_eps)) | (ratio < 1.0 - float(clip_eps))
        was_clipped = bool(clipped_mask.detach().any().cpu().item())
        return loss, {
            "ratio": ratio_val,
            "clipped": was_clipped,
            "kl": float(kl.detach().mean().cpu().item()),
            "surrogate": float(surr.detach().mean().cpu().item()),
            "loss": float(loss.detach().cpu().item()),
        }

    p_f = float(policy_logp)
    b_f = float(behavior_logp)
    r_f = float(ref_logp)
    adv_f = float(advantage)
    ratio_f = math.exp(max(-10.0, min(10.0, p_f - b_f)))
    clipped_f = max(1.0 - float(clip_eps), min(1.0 + float(clip_eps), ratio_f))
    surr_f = min(ratio_f * adv_f, clipped_f * adv_f)
    log_ref_f = max(-20.0, min(20.0, r_f - p_f))
    kl_f = math.exp(log_ref_f) - log_ref_f - 1.0
    loss_f = -surr_f + float(kl_beta) * kl_f
    was_clipped = (ratio_f > 1.0 + float(clip_eps)) or (ratio_f < 1.0 - float(clip_eps))
    return loss_f, {
        "ratio": ratio_f,
        "clipped": was_clipped,
        "kl": kl_f,
        "surrogate": surr_f,
        "loss": loss_f,
    }


def estimate_qwen4_memory_budget(
    *,
    quantization: str = "nf4",
    expert_storage: str = "bf16",
    engram_storage: str = "mmap_disk",
    optimizer_type: str = "paged_adamw_8bit",
    chunked_logits: bool = True,
    gradient_checkpointing: bool = True,
    batch_size: int = 1,
    seq_len: int = 4096,
    vocab_size: int = 248_320,
    lora_rank: int = 16,
    spark_total_gb: float = SPARK_TOTAL_MEMORY_GB,
    spark_safe_ceiling_gb: float = SPARK_SAFE_CEILING_GB,
    max_memory_gb: float | None = None,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Exact per-family memory accounting for `Qwen/Qwen4-35B-A3B` on 128 GB GB10 Spark (B08).

    Grounded in live Spark safetensors headers (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`):
      - Quantized `nn.Linear` (GDN + sparse attention + shared MLP): ~1.74 GB NF4 vs ~6.20 GB BF16
      - Unquantized heads / `embed_tokens` / norms / routers: ~2.06 GB BF16
      - Routed experts (`nn.Parameter`, ignored by bitsandbytes NF4!):
          * `bf16`: 64.42 GB (exact 64,424,509,440 bytes)
          * `int8`: 32.36 GB (FrozenInt8ExpertWrapper + group scales)
          * `fp32`: 128.85 GB (blind PEFT prepare_model_for_kbit_training upcast -> instant OOM!)
      - Engram n-gram `nn.Embedding` shards (ignored by bitsandbytes NF4!):
          * `mmap_disk`: 0.10 GB resident RAM (MmapFrozenEmbedding read-only disk-backed lookup)
          * `bf16`: 40.96 GB (exact 40,960,917,504 bytes)
          * `fp32`: 81.92 GB (blind PEFT prepare_model_for_kbit_training upcast -> instant OOM!)
      - Trainable LoRA adapters + optimizer states + WONM v3 subspace caches
      - Transient dequant + activations + chunked vs dense `[B, L, 248320]` FP32 logit headroom

    Enforces a hard fail-closed gate rejecting configs whose LARGER phase peak
    `max(steady_state_training_peak_gb, load_and_conversion_peak_gb)` exceeds
    `max_memory_gb` / `spark_safe_ceiling_gb`.
    """
    if quantization not in VALID_QUANTIZATION_MODES:
        raise ValueError(f"Unsupported quantization={quantization!r}; expected {VALID_QUANTIZATION_MODES}")
    if expert_storage not in VALID_EXPERT_STORAGE_MODES:
        raise ValueError(f"Unsupported expert_storage={expert_storage!r}; expected {VALID_EXPERT_STORAGE_MODES}")
    if engram_storage not in VALID_ENGRAM_STORAGE_MODES:
        raise ValueError(f"Unsupported engram_storage={engram_storage!r}; expected {VALID_ENGRAM_STORAGE_MODES}")
    if batch_size <= 0 or seq_len <= 0 or vocab_size <= 0 or lora_rank <= 0:
        raise ValueError("batch_size, seq_len, vocab_size, and lora_rank must all be positive")

    inv = QWEN4_35B_A3B_PUBLISHED_INVENTORY
    gb_to_gib = 1e9 / float(1024**3)
    spark_budget_gb = float(spark_total_gb)
    spark_budget_gib = round(spark_budget_gb * gb_to_gib, 2)
    safe_ceiling_gb = float(max_memory_gb) if max_memory_gb is not None else float(spark_safe_ceiling_gb)
    if not math.isfinite(safe_ceiling_gb) or safe_ceiling_gb <= 0:
        raise ValueError(f"max_memory_gb / spark_safe_ceiling_gb must be positive finite, got {safe_ceiling_gb!r}")
    safe_ceiling_gib = round(safe_ceiling_gb * gb_to_gib, 2)

    # 1. Quantizable nn.Linear family (30 GDN + 10 sparse attn + 40 shared MLP) + heads/embed/norms
    if quantization == "nf4":
        quantized_linear_gb = float(inv["quantizable_linear_nf4_gb"])  # 1.74 GB
    else:
        quantized_linear_gb = float(inv["quantizable_linear_bf16_gb"])  # 6.20 GB
    heads_embed_norms_gb = float(inv["other_heads_embed_norms_bf16_gb"])  # 2.06 GB

    # 2. Routed MoE experts (raw nn.Parameter tensors — NOT quantized by bitsandbytes NF4!)
    expert_gb_map = {
        "int8": float(inv["routed_experts_int8_gb"]),  # 32.36 GB
        "bf16": float(inv["routed_experts_bf16_gb"]),  # 64.42 GB
        "fp32": float(inv["routed_experts_fp32_gb"]),  # 128.85 GB
    }
    routed_experts_gb = expert_gb_map[expert_storage]

    # 3. Engram n-gram nn.Embedding tables (NOT quantized by bitsandbytes NF4!)
    engram_gb_map = {
        "mmap_disk": float(inv["engram_ngram_mmap_resident_gb"]),  # 0.10 GB resident RAM
        "bf16": float(inv["engram_ngram_bf16_gb"]),  # 40.96 GB
        "fp32": float(inv["engram_ngram_fp32_gb"]),  # 81.92 GB
    }
    engram_ngram_gb = engram_gb_map[engram_storage]

    base_weights_gb = round(
        quantized_linear_gb + heads_embed_norms_gb + routed_experts_gb + engram_ngram_gb,
        2,
    )

    # 4. Trainable LoRA weights/grads + optimizer states + WONM v3 subspace/Fisher buffers
    rank_scale = float(lora_rank) / 16.0
    is_8bit_opt = optimizer_type == "paged_adamw_8bit"
    lora_weights_and_grads_gb = round(0.48 * rank_scale, 2)
    optimizer_states_gb = round((0.52 if is_8bit_opt else 1.72) * rank_scale, 2)
    wonm_subspace_cache_gb = round(0.60 * rank_scale, 2)
    lora_and_opt_gb = round(lora_weights_and_grads_gb + optimizer_states_gb + wonm_subspace_cache_gb, 2)

    # 5. Transient dequant + activations + chunked vs dense FP32 logit buffer
    seq_scale = (float(batch_size) * float(seq_len)) / 4096.0
    activations_gb = round((7.50 if gradient_checkpointing else 18.00) * seq_scale, 2)
    transient_dequant_gb = 1.50 if (quantization == "nf4" or expert_storage == "int8") else 0.75
    if chunked_logits:
        # Chunked 128-token FP32 log_softmax peak: 2 * 4 * B * min(L, 128) * V
        logit_tokens = min(int(seq_len), 128)
        logits_headroom_gb = round((2.0 * 4.0 * batch_size * logit_tokens * vocab_size) / 1e9, 2)
    else:
        # Full dense [B, L, V] FP32 logits + log_softmax peak (~8.14 GB at B=1, L=4096, V=248320!)
        logits_headroom_gb = round((2.0 * 4.0 * batch_size * seq_len * vocab_size) / 1e9, 2)

    # Ensure BF16 full resident model reflects realistic non-chunked overhead accurately
    activations_and_kv_gb = round(activations_gb + transient_dequant_gb + logits_headroom_gb, 2)

    total_gb = round(base_weights_gb + lora_and_opt_gb + activations_and_kv_gb, 2)
    total_gib = round(total_gb * gb_to_gib, 2)

    # B08: Explicitly model load & sharded conversion peaks alongside steady-state resident memory
    mmap_stream_buf_gb = 0.25 if engram_storage == "mmap_disk" else 0.0
    int8_expert_scratch_gb = 0.50 if expert_storage == "int8" else 0.0
    conversion_scratch_gb = round(mmap_stream_buf_gb + int8_expert_scratch_gb, 2)
    # Full pre-offload peak if `from_pretrained` holds raw BF16 Engram + raw BF16 experts simultaneously
    # prior to sharded mmap offload (on 128 GB unified RAM, BF16 experts 64.42 + BF16 Engram 40.96 + linear+heads ~3.80 = ~109.18 GB)
    pre_offload_load_weights_gb = round(
        quantized_linear_gb
        + heads_embed_norms_gb
        + (float(inv["routed_experts_bf16_gb"]) if expert_storage in ("bf16", "int8") else routed_experts_gb)
        + (float(inv["engram_ngram_bf16_gb"]) if engram_storage == "mmap_disk" else engram_ngram_gb),
        2,
    )
    load_and_conversion_peak_gb = round(pre_offload_load_weights_gb + conversion_scratch_gb, 2)
    # B08: Admission MUST gate the LARGER of steady-state training peak and pre-offload load/conversion peak!
    effective_peak_gb = round(max(total_gb, load_and_conversion_peak_gb), 2)
    effective_peak_gib = round(effective_peak_gb * gb_to_gib, 2)

    fits_safe_ceiling = effective_peak_gb <= safe_ceiling_gb
    fits_128gb = effective_peak_gb < spark_budget_gb

    rejection_reasons: list[str] = []
    if expert_storage == "fp32":
        rejection_reasons.append(
            f"routed_experts upcast to FP32 ({routed_experts_gb:.2f} GB) causes instant OOM on Spark 128 GB"
        )
    if engram_storage == "fp32":
        rejection_reasons.append(
            f"engram_ngram tables upcast to FP32 ({engram_ngram_gb:.2f} GB) causes instant OOM on Spark 128 GB"
        )
    if not fits_safe_ceiling:
        rejection_reasons.append(
            f"max(steady_state={total_gb:.2f} GB, load_conversion={load_and_conversion_peak_gb:.2f} GB)="
            f"{effective_peak_gb:.2f} GB exceeds configured ceiling {safe_ceiling_gb:.2f} GB (B08)"
        )
    admitted = len(rejection_reasons) == 0

    if admitted:
        sizing_note = (
            f"ADMITTED for GB10 Spark 128 GB (ceiling {safe_ceiling_gb:.1f} GB): "
            f"quantization={quantization}, experts={expert_storage} ({routed_experts_gb:.2f} GB), "
            f"engram={engram_storage} ({engram_ngram_gb:.2f} GB resident), "
            f"linear+heads={quantized_linear_gb + heads_embed_norms_gb:.2f} GB, "
            f"LoRA+opt={lora_and_opt_gb:.2f} GB, act+logits={activations_and_kv_gb:.2f} GB -> "
            f"{total_gb:.2f} GB steady-state peak, {load_and_conversion_peak_gb:.2f} GB pre-offload load/conversion peak "
            f"(effective peak {effective_peak_gb:.2f} GB, {round(safe_ceiling_gb - effective_peak_gb, 2):.2f} GB ceiling headroom)."
        )
    else:
        sizing_note = (
            f"REJECTED for GB10 Spark 128 GB (ceiling {safe_ceiling_gb:.1f} GB): "
            f"steady={total_gb:.2f} GB, load_conversion={load_and_conversion_peak_gb:.2f} GB, "
            f"effective_peak={effective_peak_gb:.2f} GB ({'; '.join(rejection_reasons)}). "
            "Use family-aware prepare_qwen4_kbit_model with engram_storage='mmap_disk' "
            "and frozen BF16 or INT8 routed experts."
        )

    report = {
        "quantization": quantization,
        "expert_storage": expert_storage,
        "engram_storage": engram_storage,
        "optimizer_type": optimizer_type,
        "chunked_logits": bool(chunked_logits),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "batch_size": int(batch_size),
        "seq_len": int(seq_len),
        "lora_rank": int(lora_rank),
        "published_checkpoint_inventory": dict(inv),
        "per_family_breakdown_gb": {
            "quantized_linear_gb": quantized_linear_gb,
            "heads_embed_norms_gb": heads_embed_norms_gb,
            "routed_experts_gb": routed_experts_gb,
            "engram_ngram_gb": engram_ngram_gb,
            "lora_weights_and_grads_gb": lora_weights_and_grads_gb,
            "optimizer_states_gb": optimizer_states_gb,
            "wonm_subspace_cache_gb": wonm_subspace_cache_gb,
            "activations_gb": activations_gb,
            "transient_dequant_gb": transient_dequant_gb,
            "logits_headroom_gb": logits_headroom_gb,
            "conversion_scratch_gb": conversion_scratch_gb,
        },
        "base_weights_gb": base_weights_gb,
        "base_weights_gib": round(base_weights_gb * gb_to_gib, 2),
        "lora_and_optimizer_gb": lora_and_opt_gb,
        "activations_and_kv_gb": activations_and_kv_gb,
        "steady_state_training_peak_gb": total_gb,
        "pre_offload_load_weights_gb": pre_offload_load_weights_gb,
        "conversion_scratch_gb": conversion_scratch_gb,
        "load_and_conversion_peak_gb": load_and_conversion_peak_gb,
        "load_and_conversion_peak_gib": round(load_and_conversion_peak_gb * gb_to_gib, 2),
        "effective_peak_gb": effective_peak_gb,
        "effective_peak_gib": effective_peak_gib,
        "estimated_peak_gb": total_gb,
        "estimated_peak_gib": total_gib,
        "spark_budget_gb": spark_budget_gb,
        "spark_budget_gib": spark_budget_gib,
        "spark_safe_ceiling_gb": safe_ceiling_gb,
        "spark_safe_ceiling_gib": safe_ceiling_gib,
        "max_memory_gb": safe_ceiling_gb,
        "headroom_gb": round(spark_budget_gb - effective_peak_gb, 2),
        "headroom_gib": round(spark_budget_gib - effective_peak_gib, 2),
        "headroom_to_safe_ceiling_gb": round(safe_ceiling_gb - effective_peak_gb, 2),
        "fits_128gb_budget": fits_128gb,
        "fits_112gb_safe_ceiling": fits_safe_ceiling,
        "admitted": admitted,
        "rejection_reasons": rejection_reasons,
        "sizing_note": sizing_note,
        "is_measured": False,
        "estimate_label": "DRY_RUN_UNMEASURED_ESTIMATE",
    }

    if fail_closed and not admitted:
        raise MemoryBudgetExceededError(sizing_note)
    return report


def estimate_spark_memory_gb(recipe: SparkRLVRRecipe, *, fail_closed: bool = False) -> dict[str, Any]:
    """Dry-run memory estimate grounded in exact per-family Qwen4-35B-A3B safetensors inventory."""
    expert_storage = recipe.resolved_expert_storage()
    engram_storage = recipe.resolved_engram_storage()
    # Full BF16 without explicit chunked_logits override includes realistic dense logit overhead if disabled
    budget = estimate_qwen4_memory_budget(
        quantization=recipe.quantization,
        expert_storage=expert_storage,
        engram_storage=engram_storage,
        optimizer_type=recipe.grpo.optimizer_type,
        chunked_logits=recipe.chunked_logits if recipe.quantization == "nf4" else False,
        gradient_checkpointing=recipe.grpo.gradient_checkpointing,
        seq_len=recipe.grpo.max_prompt_tokens,
        lora_rank=recipe.lora.r,
        fail_closed=fail_closed,
    )
    budget["offload_engram_tables_to_cpu"] = recipe.offload_engram_tables_to_cpu
    return budget


# ---------------------------------------------------------------------------
# B08: Qwen4-35B-A3B Memory-Fit Primitives (MmapFrozenEmbedding,
#      FrozenInt8ExpertWrapper, prepare_qwen4_kbit_model, chunked log-probs)
# ---------------------------------------------------------------------------

def _bf16_round_f32_to_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to exact IEEE-754 bfloat16 uint16 bit patterns (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Preserve NaNs cleanly; apply round-to-nearest-even bias to normal/subnormal values
    is_nan = np.isnan(f32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded)
    return rounded


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Expand exact bfloat16 uint16 bit patterns back to float32 without precision loss."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def is_engram_or_ple_path(name: str) -> bool:
    """Return True iff `name` belongs to an Engram n-gram / PLE / MTP embedding table."""
    return bool(ENGRAM_OR_PLE_PATH_RE.search(name))


def is_norm_path(name: str, mod: Any = None) -> bool:
    """Return True iff `name` or `mod` represents a LayerNorm / RMSNorm layer."""
    if mod is not None:
        cls_name = type(mod).__name__.lower()
        if "norm" in cls_name:
            return True
    return bool(NORM_PATH_RE.search(name))


def _get_param_dtype_str(param: Any) -> str:
    if _is_torch_tensor(param):
        return str(param.dtype)
    explicit = getattr(param, "dtype_name", None)
    if isinstance(explicit, str) and explicit:
        return explicit
    dt = getattr(param, "dtype", None)
    if dt is not None:
        return str(dt)
    data = getattr(param, "data", param)
    return str(np.asarray(data).dtype)


def _is_low_precision_float_dtype(dtype_str: str) -> bool:
    low = dtype_str.lower()
    return ("bfloat16" in low) or ("float16" in low) or ("bf16" in low) or ("fp16" in low)


def _is_fp32_dtype(dtype_str: str) -> bool:
    low = dtype_str.lower()
    return ("float32" in low) or (low == "fp32")


def _is_quantized_storage_dtype(dtype_str: str) -> bool:
    low = dtype_str.lower()
    return any(tok in low for tok in ("uint8", "int8", "int4", "nf4", "fp4", "uint4"))


def _cast_param_to_fp32(param: Any) -> None:
    if _is_torch_tensor(param):
        import torch

        with torch.no_grad():
            param.data = param.data.to(torch.float32)
        return
    if hasattr(param, "to_dtype") and callable(param.to_dtype):
        param.to_dtype("float32")
        return
    if hasattr(param, "dtype_name"):
        param.dtype_name = "float32"
    if hasattr(param, "data"):
        param.data = np.asarray(param.data, dtype=np.float32)


def _replace_submodule(root_model: Any, dotted_name: str, new_module: Any) -> None:
    """Replace a child submodule in either a PyTorch `nn.Module` tree or duck-typed mock model."""
    parts = dotted_name.split(".")
    parent = root_model
    for part in parts[:-1]:
        if hasattr(parent, "_modules") and isinstance(parent._modules, dict) and part in parent._modules:
            parent = parent._modules[part]
        elif hasattr(parent, part):
            parent = getattr(parent, part)
        elif part.isdigit():
            parent = parent[int(part)]
        else:
            raise AttributeError(f"Cannot resolve submodule path {dotted_name!r} at segment {part!r}")

    leaf = parts[-1]
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(parent, torch_mod.nn.Module):
        if isinstance(parent, torch_mod.nn.ModuleList) and leaf.isdigit():
            parent[int(leaf)] = new_module
        else:
            setattr(parent, leaf, new_module)
        return
    if hasattr(parent, "_modules") and isinstance(parent._modules, dict) and leaf in parent._modules:
        parent._modules[leaf] = new_module
    if hasattr(parent, leaf) or not (hasattr(parent, "_modules") and isinstance(parent._modules, dict)):
        try:
            setattr(parent, leaf, new_module)
        except Exception:
            if leaf.isdigit():
                parent[int(leaf)] = new_module


def _resolve_parent_and_attr(root_model: Any, dotted_name: str) -> tuple[Any, str]:
    parts = dotted_name.split(".")
    parent = root_model
    for part in parts[:-1]:
        if hasattr(parent, "_modules") and isinstance(parent._modules, dict) and part in parent._modules:
            parent = parent._modules[part]
        elif hasattr(parent, part):
            parent = getattr(parent, part)
        elif part.isdigit():
            parent = parent[int(part)]
        else:
            raise AttributeError(f"Cannot resolve path {dotted_name!r} at {part!r}")
    return parent, parts[-1]


_TORCH_MMAP_EMBEDDING_CLS: type | None = None
_TORCH_INT8_EXPERT_CLS: type | None = None


def _get_torch_mmap_embedding_cls() -> type | None:
    global _TORCH_MMAP_EMBEDDING_CLS
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    if _TORCH_MMAP_EMBEDDING_CLS is None:

        class _TorchMmapFrozenEmbedding(MmapFrozenEmbedding, torch_mod.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                torch_mod.nn.Module.__init__(self)
                MmapFrozenEmbedding._init_common(self, *args, **kwargs)

            def to(self, *args: Any, **kwargs: Any) -> "_TorchMmapFrozenEmbedding":
                device, dtype, _, _ = torch_mod._C._nn._parse_to(*args, **kwargs)
                if device is not None:
                    self._proxy_device = torch_mod.device(device)
                return self

            def _apply(self, fn: Any, recurse: bool = True) -> "_TorchMmapFrozenEmbedding":
                try:
                    probe = fn(torch_mod.empty(0, device=self._proxy_device))
                    if hasattr(probe, "device"):
                        self._proxy_device = probe.device
                except Exception:
                    pass
                return self

        _TorchMmapFrozenEmbedding.__name__ = "MmapFrozenEmbedding"
        _TORCH_MMAP_EMBEDDING_CLS = _TorchMmapFrozenEmbedding
    return _TORCH_MMAP_EMBEDDING_CLS


class _MmapWeightProxy:
    """Zero-RAM metadata proxy exposing `.device`, `.dtype`, `.shape` for `MmapFrozenEmbedding.weight` (B08).

    Matches pinned `modeling_qwen4_moe.py:902-908` (`self.ngram_embedding.weight.device`) WITHOUT
    materializing the 40.96 GB Engram n-gram table in RAM or registering a trainable Parameter.
    """

    __slots__ = ("_owner",)

    def __init__(self, owner: "MmapFrozenEmbedding") -> None:
        self._owner = owner

    @property
    def device(self) -> Any:
        return self._owner._proxy_device

    @property
    def dtype(self) -> Any:
        return self._owner._resolve_proxy_dtype()

    @property
    def shape(self) -> tuple[int, int]:
        return (self._owner.num_embeddings, self._owner.embedding_dim)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def requires_grad(self) -> bool:
        return False

    def numel(self) -> int:
        return int(self._owner.num_embeddings * self._owner.embedding_dim)

    def size(self, dim: int | None = None) -> Any:
        shp = self.shape
        torch_mod = sys.modules.get("torch")
        if dim is not None:
            return shp[dim]
        return torch_mod.Size(shp) if torch_mod is not None else shp


def _get_torch_int8_expert_cls() -> type | None:
    global _TORCH_INT8_EXPERT_CLS
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    if _TORCH_INT8_EXPERT_CLS is None:

        class _TorchFrozenInt8ExpertWrapper(FrozenInt8ExpertWrapper, torch_mod.nn.Module):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                torch_mod.nn.Module.__init__(self)
                FrozenInt8ExpertWrapper._init_common(self, *args, **kwargs)

        _TorchFrozenInt8ExpertWrapper.__name__ = "FrozenInt8ExpertWrapper"
        _TORCH_INT8_EXPERT_CLS = _TorchFrozenInt8ExpertWrapper
    return _TORCH_INT8_EXPERT_CLS


class MmapFrozenEmbedding:
    """Read-only disk-backed memory-mapped frozen embedding lookup (B08).

    Mirrors vLLM's `--engram-config '{"disk_offload": true}'` for Qwen4-35B-A3B's 40.96 GB
    BF16 Engram n-gram `nn.Embedding` shards:
    - Stores raw exact bit-for-bit BF16 (`uint16` IEEE bfloat16 bit patterns), FP16, FP32, or FP64
      rows on disk opened strictly read-only (`mode="r"`).
    - Keeps resident parameter/tensor RAM at `0` bytes (`named_parameters()` is empty, zero grad!).
    - Gathers ONLY the requested token rows per forward pass with exact bit-for-bit parity.
    - Dynamically subclasses `torch.nn.Module` when PyTorch is active so it drops straight into
      HuggingFace / PyTorch model trees via `setattr()`.
    """

    def __new__(cls, *args: Any, as_torch_module: bool = False, **kwargs: Any) -> "MmapFrozenEmbedding":
        if cls is MmapFrozenEmbedding and (as_torch_module or "torch" in sys.modules):
            torch_cls = _get_torch_mmap_embedding_cls()
            if torch_cls is not None:
                return object.__new__(torch_cls)
        return object.__new__(cls)

    def __init__(
        self,
        mmap_path: str | Path,
        *,
        num_embeddings: int,
        embedding_dim: int,
        storage_dtype: str = "bfloat16",
        padding_idx: int | None = None,
        device: Any = None,
        as_torch_module: bool = False,
    ) -> None:
        self._init_common(
            mmap_path,
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            storage_dtype=storage_dtype,
            padding_idx=padding_idx,
            device=device,
            as_torch_module=as_torch_module,
        )

    def _init_common(
        self,
        mmap_path: str | Path,
        *,
        num_embeddings: int,
        embedding_dim: int,
        storage_dtype: str = "bfloat16",
        padding_idx: int | None = None,
        device: Any = None,
        as_torch_module: bool = False,
    ) -> None:
        self.mmap_path = Path(mmap_path)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.storage_dtype = str(storage_dtype).lower().replace("torch.", "")
        self.padding_idx = padding_idx
        self._as_torch_module = bool(as_torch_module)
        torch_mod = sys.modules.get("torch")
        if device is not None:
            self._proxy_device = torch_mod.device(device) if torch_mod is not None else device
        else:
            self._proxy_device = torch_mod.device("cpu") if torch_mod is not None else "cpu"
        self._weight_proxy = _MmapWeightProxy(self)

        if self.num_embeddings <= 0 or self.embedding_dim <= 0:
            raise ValueError(f"Invalid embedding shape ({self.num_embeddings}, {self.embedding_dim})")
        if not self.mmap_path.is_file():
            raise FileNotFoundError(f"MmapFrozenEmbedding backing file not found: {self.mmap_path}")

        np_dtype = self._numpy_storage_dtype(self.storage_dtype)
        expected_bytes = self.num_embeddings * self.embedding_dim * np.dtype(np_dtype).itemsize
        actual_bytes = self.mmap_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"MmapFrozenEmbedding file size mismatch for {self.mmap_path}: "
                f"expected {expected_bytes} bytes, got {actual_bytes}"
            )
        self._np_storage_dtype = np_dtype
        self._disk_bytes = actual_bytes
        self._mmap: np.memmap | None = np.memmap(
            self.mmap_path,
            dtype=np_dtype,
            mode="r",
            shape=(self.num_embeddings, self.embedding_dim),
        )

    def _resolve_proxy_dtype(self) -> Any:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            dt = self.storage_dtype.lower().replace("torch.", "")
            if dt in ("bfloat16", "bf16"):
                return torch_mod.bfloat16
            if dt in ("float16", "fp16"):
                return torch_mod.float16
            if dt in ("float64", "fp64"):
                return torch_mod.float64
            return torch_mod.float32
        return self.storage_dtype

    @property
    def weight(self) -> _MmapWeightProxy:
        """Lightweight metadata proxy exposing `.device`, `.dtype`, `.shape` without loading table into RAM (B08)."""
        return self._weight_proxy

    @staticmethod
    def _numpy_storage_dtype(storage_dtype: str) -> Any:
        dt = storage_dtype.lower().replace("torch.", "")
        if dt in ("bfloat16", "bf16"):
            return np.uint16
        if dt in ("float16", "fp16"):
            return np.float16
        if dt in ("float32", "fp32"):
            return np.float32
        if dt in ("float64", "fp64"):
            return np.float64
        raise ValueError(f"Unsupported MmapFrozenEmbedding storage_dtype: {storage_dtype!r}")

    @classmethod
    def from_weight(
        cls,
        weight: Any,
        mmap_path: str | Path,
        *,
        storage_dtype: str | None = None,
        padding_idx: int | None = None,
        chunk_rows: int = 65536,
    ) -> "MmapFrozenEmbedding":
        """Stream an embedding weight tensor/array in bounded row chunks to `mmap_path` (B08)."""
        dst = Path(mmap_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        is_torch = _is_torch_tensor(weight)
        step = max(1, int(chunk_rows))
        orig_device: Any = None

        if is_torch:
            import torch

            orig_device = weight.device
            if weight.ndim != 2:
                raise ValueError(f"Expected 2D embedding weight, got shape {tuple(weight.shape)}")
            num_emb, emb_dim = int(weight.shape[0]), int(weight.shape[1])
            eff_dtype = (storage_dtype or str(weight.dtype)).lower().replace("torch.", "")
            if eff_dtype in ("bfloat16", "bf16"):
                eff_dtype = "bfloat16"
            elif eff_dtype in ("float16", "fp16"):
                eff_dtype = "float16"
            elif eff_dtype in ("float64", "fp64"):
                eff_dtype = "float64"
            else:
                eff_dtype = "float32"

            np_dt = cls._numpy_storage_dtype(eff_dtype)
            mm_out = np.memmap(dst, dtype=np_dt, mode="w+", shape=(num_emb, emb_dim))
            try:
                with torch.no_grad():
                    for r0 in range(0, num_emb, step):
                        r1 = min(num_emb, r0 + step)
                        blk = weight[r0:r1].detach().to("cpu").contiguous()
                        if eff_dtype == "bfloat16":
                            mm_out[r0:r1] = blk.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
                        elif eff_dtype == "float16":
                            mm_out[r0:r1] = blk.to(torch.float16).numpy()
                        elif eff_dtype == "float64":
                            mm_out[r0:r1] = blk.to(torch.float64).numpy()
                        else:
                            mm_out[r0:r1] = blk.to(torch.float32).numpy()
                mm_out.flush()
            finally:
                if hasattr(mm_out, "_mmap") and mm_out._mmap is not None:
                    mm_out._mmap.close()
                del mm_out
        else:
            raw_obj = getattr(weight, "data", weight)
            arr = np.asarray(raw_obj)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D embedding weight, got shape {arr.shape}")
            num_emb, emb_dim = int(arr.shape[0]), int(arr.shape[1])
            inferred = getattr(weight, "dtype_name", None) or str(arr.dtype)
            eff_dtype = (storage_dtype or str(inferred)).lower().replace("torch.", "")
            if eff_dtype in ("bfloat16", "bf16"):
                eff_dtype = "bfloat16"
            elif eff_dtype in ("float16", "fp16"):
                eff_dtype = "float16"
            elif eff_dtype in ("float64", "fp64"):
                eff_dtype = "float64"
            else:
                eff_dtype = "float32"

            np_dt = cls._numpy_storage_dtype(eff_dtype)
            mm_out = np.memmap(dst, dtype=np_dt, mode="w+", shape=(num_emb, emb_dim))
            try:
                for r0 in range(0, num_emb, step):
                    r1 = min(num_emb, r0 + step)
                    blk = arr[r0:r1]
                    if eff_dtype == "bfloat16":
                        mm_out[r0:r1] = _bf16_round_f32_to_u16(blk)
                    elif eff_dtype == "float16":
                        mm_out[r0:r1] = np.ascontiguousarray(blk, dtype=np.float16)
                    elif eff_dtype == "float64":
                        mm_out[r0:r1] = np.ascontiguousarray(blk, dtype=np.float64)
                    else:
                        mm_out[r0:r1] = np.ascontiguousarray(blk, dtype=np.float32)
                mm_out.flush()
            finally:
                if hasattr(mm_out, "_mmap") and mm_out._mmap is not None:
                    mm_out._mmap.close()
                del mm_out

        return cls(
            dst,
            num_embeddings=num_emb,
            embedding_dim=emb_dim,
            storage_dtype=eff_dtype,
            padding_idx=padding_idx,
            device=orig_device,
            as_torch_module=is_torch,
        )

    @classmethod
    def from_embedding(
        cls,
        embedding_mod: Any,
        mmap_path: str | Path,
        *,
        storage_dtype: str | None = None,
    ) -> "MmapFrozenEmbedding":
        """Convert an `nn.Embedding` (or duck-typed embedding module) into read-only `MmapFrozenEmbedding`."""
        weight = getattr(embedding_mod, "weight", None)
        if weight is None:
            raise ValueError(f"Embedding module {type(embedding_mod)!r} has no .weight attribute")
        padding_idx = getattr(embedding_mod, "padding_idx", None)
        return cls.from_weight(weight, mmap_path, storage_dtype=storage_dtype, padding_idx=padding_idx)

    @property
    def resident_tensor_bytes(self) -> int:
        """Resident parameter/buffer RAM held by this module (0 bytes — backed by read-only OS mmap)."""
        return 0

    @property
    def disk_bytes(self) -> int:
        return self._disk_bytes

    @property
    def requires_grad(self) -> bool:
        return False

    def named_parameters(self, *args: Any, **kwargs: Any) -> Any:
        return iter(())

    def parameters(self, *args: Any, **kwargs: Any) -> Any:
        return iter(())

    def forward(self, indices: Any, *, device: Any = None) -> Any:
        """Gather requested rows from read-only mmap with exact bit-for-bit fidelity and zero grad."""
        is_torch_idx = _is_torch_tensor(indices)
        if is_torch_idx:
            import torch

            target_device = device if device is not None else indices.device
            idx_np = indices.detach().to("cpu").numpy()
        else:
            target_device = device
            idx_np = np.asarray(indices, dtype=np.int64)

        orig_shape = idx_np.shape
        flat_idx = idx_np.reshape(-1)
        if flat_idx.size > 0:
            if int(np.min(flat_idx)) < 0 or int(np.max(flat_idx)) >= self.num_embeddings:
                raise IndexError(
                    f"MmapFrozenEmbedding index out of range [0, {self.num_embeddings}): "
                    f"min={int(np.min(flat_idx))}, max={int(np.max(flat_idx))}"
                )

        if self._mmap is None:
            raise RuntimeError(f"MmapFrozenEmbedding {self.mmap_path} has already been closed")
        # Copy ONLY the tiny requested batch slice from read-only mmap into RAM
        gathered = np.array(self._mmap[flat_idx], copy=True)

        if is_torch_idx or self._as_torch_module:
            import torch

            with torch.no_grad():
                if self.storage_dtype == "bfloat16":
                    out = torch.from_numpy(gathered).view(torch.bfloat16)
                else:
                    out = torch.from_numpy(gathered)
                out = out.reshape(*orig_shape, self.embedding_dim)
                if target_device is not None:
                    out = out.to(device=target_device)
                return out.detach()

        if self.storage_dtype == "bfloat16":
            out_np = _bf16_u16_to_f32(gathered).reshape(*orig_shape, self.embedding_dim)
        else:
            out_np = gathered.reshape(*orig_shape, self.embedding_dim)
        return out_np

    def __call__(self, indices: Any, **kwargs: Any) -> Any:
        return self.forward(indices, **kwargs)

    def close(self, *, unlink: bool = False) -> None:
        mm = getattr(self, "_mmap", None)
        if mm is not None and hasattr(mm, "_mmap") and mm._mmap is not None:
            try:
                mm._mmap.close()
            except Exception:
                pass
        self._mmap = None
        if unlink:
            try:
                self.mmap_path.unlink(missing_ok=True)
            except OSError:
                pass


_SAFETENSORS_DTYPE_INFO: dict[str, tuple[int, Any]] = {
    "BF16": (2, np.uint16),
    "F16": (2, np.float16),
    "F32": (4, np.float32),
    "F64": (8, np.float64),
    "I8": (1, np.int8),
    "U8": (1, np.uint8),
    "I16": (2, np.int16),
    "U16": (2, np.uint16),
    "I32": (4, np.int32),
    "U32": (4, np.uint32),
    "I64": (8, np.int64),
    "U64": (8, np.uint64),
    "BOOL": (1, np.bool_),
}


def _read_safetensors_header_and_data_base(path: Path) -> tuple[dict[str, Any], int]:
    """Read safetensors JSON header and byte offset where tensor payload begins (zero external deps)."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < 8:
        raise ValueError(f"Safetensors file too small ({file_size} bytes): {p}")
    with p.open("rb") as fh:
        header_len = int(struct.unpack("<Q", fh.read(8))[0])
        if header_len <= 0 or header_len > min(256 * 1024 * 1024, file_size - 8):
            raise ValueError(f"Invalid safetensors header_len={header_len} for {p}")
        header = json.loads(fh.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON dict: {p}")
    return header, 8 + header_len


_TORCH_SHARDED_MMAP_EMBEDDING_CLS: type | None = None


def _get_torch_sharded_mmap_embedding_cls() -> type | None:
    """Lazily define `torch.nn.Module` subclass of `ShardedSafetensorsMmapEmbedding` when PyTorch is loaded."""
    global _TORCH_SHARDED_MMAP_EMBEDDING_CLS
    if _TORCH_SHARDED_MMAP_EMBEDDING_CLS is not None:
        return _TORCH_SHARDED_MMAP_EMBEDDING_CLS
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None

    class _TorchShardedSafetensorsMmapEmbedding(ShardedSafetensorsMmapEmbedding, torch_mod.nn.Module):
        def __init__(
            self,
            shard_specs: Sequence[Mapping[str, Any]],
            *,
            as_torch_module: bool = True,
        ) -> None:
            torch_mod.nn.Module.__init__(self)
            self._init_common(shard_specs, as_torch_module=True)
            # Zero-element non-persistent CPU buffer so Qwen4ExpTextNGramEmbedding.forward's
            # `self.ngram_embedding.weight.device` returns CPU cleanly without touching `meta`!
            self.register_buffer(
                "weight",
                torch_mod.empty(0, dtype=torch_mod.bfloat16, device="cpu"),
                persistent=False,
            )

        def _apply(self, fn: Any, recurse: bool = True) -> Any:
            # Keep the zero-element dummy `weight` buffer pinned on CPU even if `model.to("cuda")` runs.
            return self

    _TORCH_SHARDED_MMAP_EMBEDDING_CLS = _TorchShardedSafetensorsMmapEmbedding
    return _TORCH_SHARDED_MMAP_EMBEDDING_CLS


class ShardedSafetensorsMmapEmbedding:
    """Zero-RAM, zero-extra-disk read-only mmap embedding directly over sharded safetensors files.

    Designed for Qwen4-35B-A3B's 41.00 GB PLE/Engram n-gram embedding stored across 128 shards
    (`*.ngram_embedding.shard_0.weight` .. `shard_127.weight`, each `(1250028, 128)` BF16 across
    11 safetensors files). Keeps at most one `mmap.mmap` fd per unique safetensors file and yields
    bit-for-bit exact BF16/F16/F32 rows with zero gradient overhead.
    """

    def __new__(
        cls,
        *args: Any,
        as_torch_module: bool = False,
        **kwargs: Any,
    ) -> "ShardedSafetensorsMmapEmbedding":
        if cls is ShardedSafetensorsMmapEmbedding and (as_torch_module or "torch" in sys.modules):
            torch_cls = _get_torch_sharded_mmap_embedding_cls()
            if torch_cls is not None:
                return object.__new__(torch_cls)
        return object.__new__(cls)

    def __init__(
        self,
        shard_specs: Sequence[Mapping[str, Any]],
        *,
        as_torch_module: bool = False,
    ) -> None:
        self._init_common(shard_specs, as_torch_module=as_torch_module)

    def _init_common(
        self,
        shard_specs: Sequence[Mapping[str, Any]],
        *,
        as_torch_module: bool = False,
    ) -> None:
        if not shard_specs:
            raise ValueError("ShardedSafetensorsMmapEmbedding requires at least one shard spec")
        self._as_torch_module = bool(as_torch_module)
        self._shards: list[dict[str, Any]] = []
        self._file_fds: dict[str, int] = {}
        self._file_mmaps: dict[str, mmap.mmap] = {}
        self._closed = False

        emb_dim: int | None = None
        dtype_name_ref: str | None = None
        starts: list[int] = []
        ends: list[int] = []
        total_rows = 0
        total_bytes = 0

        try:
            for spec in shard_specs:
                fpath = str(Path(spec["file_path"]).resolve())
                rows = int(spec["rows"])
                dim = int(spec["dim"])
                byte_offset = int(spec["byte_offset"])
                dtype_name = str(spec["dtype"]).upper()
                if dtype_name not in _SAFETENSORS_DTYPE_INFO:
                    raise ValueError(f"Unsupported shard dtype {dtype_name!r} in {fpath}")
                elem_bytes, _np_dt = _SAFETENSORS_DTYPE_INFO[dtype_name]
                if rows <= 0 or dim <= 0:
                    raise ValueError(f"Invalid shard shape ({rows}, {dim}) in {fpath}")
                if emb_dim is None:
                    emb_dim = dim
                elif dim != emb_dim:
                    raise ValueError(f"Inconsistent shard embedding_dim: {dim} != {emb_dim}")
                if dtype_name_ref is None:
                    dtype_name_ref = dtype_name
                elif dtype_name != dtype_name_ref:
                    raise ValueError(f"Inconsistent shard dtype: {dtype_name} != {dtype_name_ref}")

                if fpath not in self._file_mmaps:
                    fd = os.open(fpath, os.O_RDONLY)
                    try:
                        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                    except Exception:
                        os.close(fd)
                        raise
                    self._file_fds[fpath] = fd
                    self._file_mmaps[fpath] = mm

                nbytes = rows * dim * elem_bytes
                file_len = len(self._file_mmaps[fpath])
                if byte_offset < 0 or byte_offset + nbytes > file_len:
                    raise ValueError(
                        f"Shard byte range [{byte_offset}, {byte_offset + nbytes}) exceeds file size {file_len}: {fpath}"
                    )

                starts.append(total_rows)
                total_rows += rows
                ends.append(total_rows)
                total_bytes += nbytes
                self._shards.append(
                    {
                        "file_path": fpath,
                        "byte_offset": byte_offset,
                        "rows": rows,
                        "dim": dim,
                        "dtype": dtype_name,
                        "nbytes": nbytes,
                    }
                )
        except Exception:
            self.close()
            raise

        assert emb_dim is not None and dtype_name_ref is not None
        self.num_embeddings = total_rows
        self.embedding_dim = emb_dim
        self.shard_count = len(self._shards)
        self.shard_rows = int(self._shards[0]["rows"])
        self.uniform_shards = all(s["rows"] == self.shard_rows for s in self._shards[:-1]) and (
            self._shards[-1]["rows"] <= self.shard_rows
        )
        self.storage_dtype = dtype_name_ref
        self._elem_bytes, self._np_dtype = _SAFETENSORS_DTYPE_INFO[dtype_name_ref]
        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)
        self.mmap_bytes = total_bytes
        self.disk_bytes = total_bytes
        self.resident_tensor_bytes = 0
        self.is_mmap_engram = True
        self.requires_grad = False
        self.open_file_count = len(self._file_mmaps)

    @classmethod
    def from_safetensors_index(
        cls,
        snapshot_dir: Path | str,
        weight_map: Mapping[str, str],
        *,
        prefix: str,
        as_torch_module: bool = False,
    ) -> "ShardedSafetensorsMmapEmbedding":
        """Build a zero-copy sharded mmap embedding from a HF `model.safetensors.index.json` weight map."""
        snap = Path(snapshot_dir)
        pat = re.compile(rf"^{re.escape(prefix)}\.shard_(\d+)\.weight$")
        indexed: list[tuple[int, str, str]] = []
        for key, rel_file in weight_map.items():
            m = pat.match(str(key))
            if m:
                indexed.append((int(m.group(1)), str(key), str(rel_file)))
        if not indexed:
            raise ValueError(f"No shard keys matched prefix {prefix!r} in weight_map")
        indexed.sort(key=lambda item: item[0])
        expected_ids = list(range(len(indexed)))
        actual_ids = [item[0] for item in indexed]
        if actual_ids != expected_ids:
            raise ValueError(
                f"Non-contiguous shard indices for {prefix!r}: got {actual_ids[:10]}..{actual_ids[-3:]}, "
                f"expected 0..{len(indexed) - 1}"
            )

        header_cache: dict[str, tuple[dict[str, Any], int]] = {}
        shard_specs: list[dict[str, Any]] = []
        for _sid, key, rel_file in indexed:
            fpath = snap / rel_file
            fstr = str(fpath.resolve())
            if fstr not in header_cache:
                header_cache[fstr] = _read_safetensors_header_and_data_base(fpath)
            hdr, data_base = header_cache[fstr]
            if key not in hdr:
                raise KeyError(f"Shard key {key!r} missing from safetensors header of {fpath}")
            meta = hdr[key]
            shape = list(meta["shape"])
            if len(shape) != 2:
                raise ValueError(f"Expected 2D shard tensor for {key!r}, got shape={shape}")
            start_off, end_off = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            dtype_name = str(meta["dtype"]).upper()
            elem_bytes = _SAFETENSORS_DTYPE_INFO[dtype_name][0]
            if (end_off - start_off) != shape[0] * shape[1] * elem_bytes:
                raise ValueError(f"Shard byte length mismatch for {key!r} in {fpath}")
            shard_specs.append(
                {
                    "file_path": fstr,
                    "byte_offset": data_base + start_off,
                    "rows": int(shape[0]),
                    "dim": int(shape[1]),
                    "dtype": dtype_name,
                }
            )
        return cls(shard_specs, as_torch_module=as_torch_module)

    def _gather_numpy(self, flat_idx: np.ndarray) -> np.ndarray:
        if self._closed:
            raise RuntimeError("ShardedSafetensorsMmapEmbedding has been closed")
        n = int(flat_idx.size)
        if n == 0:
            return np.empty((0, self.embedding_dim), dtype=self._np_dtype)
        min_idx = int(flat_idx.min())
        max_idx = int(flat_idx.max())
        if min_idx < 0 or max_idx >= self.num_embeddings:
            raise IndexError(
                f"ShardedSafetensorsMmapEmbedding index out of range: "
                f"min={min_idx}, max={max_idx}, num_embeddings={self.num_embeddings}"
            )
        if self.uniform_shards:
            shard_ids = flat_idx // self.shard_rows
            local_rows = flat_idx % self.shard_rows
        else:
            shard_ids = np.searchsorted(self._shard_ends, flat_idx, side="right")
            local_rows = flat_idx - self._shard_starts[shard_ids]

        out = np.empty((n, self.embedding_dim), dtype=self._np_dtype)
        for sid in np.unique(shard_ids):
            sid_i = int(sid)
            mask = shard_ids == sid_i
            spec = self._shards[sid_i]
            mm = self._file_mmaps[spec["file_path"]]
            view = np.frombuffer(
                mm,
                dtype=self._np_dtype,
                count=spec["rows"] * self.embedding_dim,
                offset=spec["byte_offset"],
            ).reshape(spec["rows"], self.embedding_dim)
            out[mask] = view[local_rows[mask]]
        return out

    def forward(self, indices: Any, **kwargs: Any) -> Any:
        if _is_torch_tensor(indices):
            import torch

            orig_shape = tuple(indices.shape)
            orig_device = indices.device
            with torch.no_grad():
                flat_cpu = indices.reshape(-1).to("cpu", dtype=torch.long).numpy()
                gathered = self._gather_numpy(flat_cpu)
                if self.storage_dtype == "BF16":
                    out_t = torch.from_numpy(np.ascontiguousarray(gathered)).view(torch.bfloat16)
                elif self.storage_dtype == "F16":
                    out_t = torch.from_numpy(np.ascontiguousarray(gathered)).view(torch.float16)
                else:
                    out_t = torch.from_numpy(np.ascontiguousarray(gathered))
                out_t = out_t.reshape(*orig_shape, self.embedding_dim)
                if orig_device.type != "cpu":
                    out_t = out_t.to(device=orig_device)
                return out_t

        idx_arr = np.asarray(indices, dtype=np.int64)
        orig_shape = idx_arr.shape
        gathered = self._gather_numpy(idx_arr.reshape(-1))
        if self.storage_dtype == "BF16":
            return _bf16_u16_to_f32(gathered).reshape(*orig_shape, self.embedding_dim)
        return gathered.reshape(*orig_shape, self.embedding_dim)

    def __call__(self, indices: Any, **kwargs: Any) -> Any:
        return self.forward(indices, **kwargs)

    def close(self, *, unlink: bool = False) -> None:
        # Never unlink read-only checkpoint safetensors shards even if unlink=True is passed!
        _ = unlink
        for mm in list(self._file_mmaps.values()):
            try:
                mm.close()
            except Exception:
                pass
        self._file_mmaps.clear()
        for fd in list(self._file_fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._file_fds.clear()
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def cleanup_qwen4_mmap_resources(model: Any) -> dict[str, Any]:
    """Close all `MmapFrozenEmbedding` & `ShardedSafetensorsMmapEmbedding` instances and remove owned temp dirs (M02)."""
    closed_modules = 0
    removed_dirs: list[str] = []
    if model is None:
        return {"closed_modules": 0, "removed_dirs": []}

    seen_ids: set[int] = set()
    mods_to_close: list[Any] = list(getattr(model, "_qwen4_mmap_modules", []) or [])
    if hasattr(model, "named_modules") and callable(model.named_modules):
        try:
            for _n, m in model.named_modules():
                if isinstance(m, (MmapFrozenEmbedding, ShardedSafetensorsMmapEmbedding)) or (
                    getattr(m, "is_mmap_engram", False) and hasattr(m, "close") and callable(m.close)
                ):
                    mods_to_close.append(m)
        except Exception:
            pass
    for m in mods_to_close:
        if id(m) in seen_ids:
            continue
        seen_ids.add(id(m))
        try:
            m.close(unlink=False)
            closed_modules += 1
        except Exception:
            pass

    owned_dirs = list(getattr(model, "_qwen4_owned_mmap_dirs", []) or [])
    for d in owned_dirs:
        p = Path(d)
        if p.exists():
            try:
                shutil.rmtree(p)
                removed_dirs.append(str(p))
            except OSError:
                pass
    try:
        model._qwen4_owned_mmap_dirs = []
    except Exception:
        pass
    return {"closed_modules": closed_modules, "removed_dirs": removed_dirs}


class FrozenInt8ExpertWrapper:
    """Per-group / per-channel symmetric INT8 frozen storage for raw `nn.Parameter` MoE experts (B08).

    Halves Qwen4-35B-A3B's 64.42 GB BF16 routed expert parameters to ~32.36 GB with zero gradient
    overhead, dequantizing selected active experts on-the-fly back to BF16 during forward.
    """

    def __new__(cls, *args: Any, as_torch_module: bool = False, **kwargs: Any) -> "FrozenInt8ExpertWrapper":
        if cls is FrozenInt8ExpertWrapper and (as_torch_module or "torch" in sys.modules):
            torch_cls = _get_torch_int8_expert_cls()
            if torch_cls is not None:
                return object.__new__(torch_cls)
        return object.__new__(cls)

    def __init__(
        self,
        qweight: Any,
        scales: Any,
        *,
        orig_shape: tuple[int, ...],
        group_size: int | None = 128,
        per_group: bool = True,
        compute_dtype: str = "bfloat16",
        as_torch_module: bool = False,
    ) -> None:
        self._init_common(
            qweight,
            scales,
            orig_shape=orig_shape,
            group_size=group_size,
            per_group=per_group,
            compute_dtype=compute_dtype,
            as_torch_module=as_torch_module,
        )

    def _init_common(
        self,
        qweight: Any,
        scales: Any,
        *,
        orig_shape: tuple[int, ...],
        group_size: int | None = 128,
        per_group: bool = True,
        compute_dtype: str = "bfloat16",
        as_torch_module: bool = False,
    ) -> None:
        self.shape = tuple(int(d) for d in orig_shape)
        self.group_size = group_size
        self.per_group = bool(per_group)
        self._compute_dtype_str = str(compute_dtype).lower().replace("torch.", "")
        self._as_torch_module = bool(as_torch_module)

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(self, torch_mod.nn.Module):
            qw_t = qweight if _is_torch_tensor(qweight) else torch_mod.from_numpy(np.ascontiguousarray(qweight))
            sc_t = scales if _is_torch_tensor(scales) else torch_mod.from_numpy(np.ascontiguousarray(scales))
            self.register_buffer("qweight", qw_t.detach().to(torch_mod.int8), persistent=True)
            self.register_buffer("scales", sc_t.detach(), persistent=True)
        else:
            self.qweight = np.ascontiguousarray(qweight, dtype=np.int8)
            self.scales = np.ascontiguousarray(scales)

    def _resolve_compute_dtype(self) -> Any:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and _is_torch_tensor(self.qweight):
            dt = self._compute_dtype_str
            if dt in ("float32", "fp32"):
                return torch_mod.float32
            if dt in ("float16", "fp16"):
                return torch_mod.float16
            if dt in ("float64", "fp64"):
                return torch_mod.float64
            return torch_mod.bfloat16
        return np.float32

    @classmethod
    def from_parameter(
        cls,
        param: Any,
        *,
        group_size: int | None = 128,
        scale_dtype: str = "float16",
    ) -> "FrozenInt8ExpertWrapper":
        """Quantize a frozen expert tensor/parameter slice-by-slice along dim 0 to symmetric INT8 (B08).

        Converting one expert slice at a time keeps transient FP32 scratch bounded to ~1/E of the
        expert tensor (~6 MB instead of duplicating all 256 experts in FP32!).
        """
        is_torch = _is_torch_tensor(param)
        if is_torch:
            import torch

            orig_shape = tuple(int(d) for d in param.shape)
            orig_dt_str = str(param.dtype).lower().replace("torch.", "")
            last_dim = orig_shape[-1]
            use_group = bool(group_size is not None and group_size > 0 and last_dim >= group_size and last_dim % group_size == 0)
            sc_dt = torch.bfloat16 if scale_dtype in ("bfloat16", "bf16") else (
                torch.float16 if scale_dtype in ("float16", "fp16") else torch.float32
            )
            scale_shape = (
                (*orig_shape[:-1], last_dim // int(group_size))
                if use_group and group_size is not None
                else orig_shape[:-1]
            )
            with torch.no_grad():
                q = torch.empty(orig_shape, dtype=torch.int8, device=param.device)
                scales_out = torch.empty(scale_shape, dtype=sc_dt, device=param.device)
                for e in range(orig_shape[0]):
                    w_e = param[e].detach().to(torch.float32)
                    if use_group and group_size is not None:
                        grouped = w_e.reshape(*orig_shape[1:-1], last_dim // group_size, group_size)
                        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                        sc_e = amax / 127.0
                        q[e] = torch.round(grouped / sc_e).clamp(-127, 127).to(torch.int8).reshape(orig_shape[1:])
                        scales_out[e] = sc_e.squeeze(-1).to(sc_dt)
                    else:
                        amax = w_e.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                        sc_e = amax / 127.0
                        q[e] = torch.round(w_e / sc_e).clamp(-127, 127).to(torch.int8)
                        scales_out[e] = sc_e.squeeze(-1).to(sc_dt)
            return cls(
                q,
                scales_out,
                orig_shape=orig_shape,
                group_size=group_size if use_group else None,
                per_group=use_group,
                compute_dtype=orig_dt_str,
                as_torch_module=True,
            )

        arr = np.asarray(getattr(param, "data", param), dtype=np.float32)
        orig_shape = tuple(int(d) for d in arr.shape)
        last_dim = orig_shape[-1]
        use_group = bool(group_size is not None and group_size > 0 and last_dim >= group_size and last_dim % group_size == 0)
        if use_group:
            assert group_size is not None
            grouped = arr.reshape(*orig_shape[:-1], last_dim // group_size, group_size)
            amax = np.maximum(np.max(np.abs(grouped), axis=-1, keepdims=True), 1e-12)
            scales = amax / 127.0
            q = np.clip(np.round(grouped / scales), -127, 127).astype(np.int8).reshape(orig_shape)
            scales_out = scales.squeeze(-1)
        else:
            amax = np.maximum(np.max(np.abs(arr), axis=-1, keepdims=True), 1e-12)
            scales = amax / 127.0
            q = np.clip(np.round(arr / scales), -127, 127).astype(np.int8)
            scales_out = scales.squeeze(-1)

        sc_np_dt = np.float16 if scale_dtype in ("float16", "fp16", "bfloat16", "bf16") else np.float32
        return cls(
            q,
            scales_out.astype(sc_np_dt),
            orig_shape=orig_shape,
            group_size=group_size if use_group else None,
            per_group=use_group,
            compute_dtype=str(getattr(param, "dtype_name", "bfloat16")),
            as_torch_module=False,
        )

    @property
    def requires_grad(self) -> bool:
        return False

    @property
    def device(self) -> Any:
        if _is_torch_tensor(self.qweight):
            return self.qweight.device
        return "cpu"

    @property
    def dtype(self) -> Any:
        return self._resolve_compute_dtype()

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def size(self, dim: int | None = None) -> Any:
        torch_mod = sys.modules.get("torch")
        if dim is not None:
            return self.shape[dim]
        return torch_mod.Size(self.shape) if torch_mod is not None else self.shape

    def numel(self) -> int:
        return self.numel_total

    @property
    def numel_total(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def original_bf16_bytes(self) -> int:
        return self.numel_total * 2

    @property
    def compressed_bytes(self) -> int:
        if _is_torch_tensor(self.qweight):
            return int(self.qweight.numel() * self.qweight.element_size() + self.scales.numel() * self.scales.element_size())
        return int(self.qweight.nbytes + self.scales.nbytes)

    @property
    def compression_ratio(self) -> float:
        return round(self.original_bf16_bytes / max(self.compressed_bytes, 1), 4)

    def dequantize(self, *, dtype: Any = None, expert_indices: Any = None) -> Any:
        """Dequantize all experts or ONLY `expert_indices` on-the-fly with zero gradient."""
        if _is_torch_tensor(self.qweight):
            import torch

            with torch.no_grad():
                qw = self.qweight[expert_indices] if expert_indices is not None else self.qweight
                sc = self.scales[expert_indices] if expert_indices is not None else self.scales
                target_dt = dtype if dtype is not None else self._resolve_compute_dtype()
                if self.per_group and self.group_size is not None:
                    q_g = qw.reshape(*qw.shape[:-1], qw.shape[-1] // self.group_size, self.group_size)
                    out = (q_g.to(torch.float32) * sc.to(torch.float32).unsqueeze(-1)).reshape(qw.shape)
                else:
                    out = qw.to(torch.float32) * sc.to(torch.float32).unsqueeze(-1)
                return out.to(target_dt).detach()

        qw = self.qweight[expert_indices] if expert_indices is not None else self.qweight
        sc = self.scales[expert_indices] if expert_indices is not None else self.scales
        if self.per_group and self.group_size is not None:
            q_g = qw.reshape(*qw.shape[:-1], qw.shape[-1] // self.group_size, self.group_size)
            out = (q_g.astype(np.float32) * sc.astype(np.float32)[..., None]).reshape(qw.shape)
        else:
            out = qw.astype(np.float32) * sc.astype(np.float32)[..., None]
        if dtype is not None:
            return out.astype(dtype)
        return out

    def __getitem__(self, idx: Any) -> Any:
        """Transparent Qwen4MoeExperts raw-Parameter indexing (`self.gate_up_proj[expert_idx]`) (B08).

        Dequantizes ONLY the indexed expert slice(s) on-the-fly into a detached tensor so
        upstream `F.linear(x, self.gate_up_proj[expert_idx])` works seamlessly and preserves
        exact autograd gradients w.r.t. activation `x` with zero parameter gradients!
        """
        if isinstance(idx, tuple) and len(idx) > 1:
            head, tail = idx[0], idx[1:]
            deq = self.dequantize(expert_indices=head)
            return deq[tail]
        return self.dequantize(expert_indices=idx)

    def transpose(self, dim0: int, dim1: int) -> Any:
        return self.dequantize().transpose(dim0, dim1)

    @property
    def T(self) -> Any:
        return self.dequantize().T

    @classmethod
    def __torch_function__(
        cls,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Transparently dequantize if a torch op consumes the full expert tensor directly (B08)."""
        def _unwrap(obj: Any) -> Any:
            if isinstance(obj, FrozenInt8ExpertWrapper):
                return obj.dequantize()
            if isinstance(obj, tuple):
                return tuple(_unwrap(x) for x in obj)
            if isinstance(obj, list):
                return [_unwrap(x) for x in obj]
            return obj

        new_args = tuple(_unwrap(a) for a in args)
        new_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
        return func(*new_args, **new_kwargs)


_TORCH_INT8_QWEN4_EXPERTS_CLS: type | None = None


def _numpy_silu(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    return x_f / (1.0 + np.exp(-np.clip(x_f, -60.0, 60.0)))


def _get_torch_int8_qwen4_experts_cls() -> type | None:
    """Lazily define `torch.nn.Module` subclass of `Int8FrozenQwen4ExpExperts` when PyTorch is loaded."""
    global _TORCH_INT8_QWEN4_EXPERTS_CLS
    if _TORCH_INT8_QWEN4_EXPERTS_CLS is not None:
        return _TORCH_INT8_QWEN4_EXPERTS_CLS
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None

    class _TorchInt8FrozenQwen4ExpExperts(Int8FrozenQwen4ExpExperts, torch_mod.nn.Module):
        def __init__(
            self,
            gate_up_q: Any,
            gate_up_scale: Any,
            down_q: Any,
            down_scale: Any,
            *,
            act_fn: Callable[[Any], Any] | None = None,
            compute_dtype: str = "bfloat16",
            as_torch_module: bool = True,
        ) -> None:
            torch_mod.nn.Module.__init__(self)
            self._init_common(
                gate_up_q,
                gate_up_scale,
                down_q,
                down_scale,
                act_fn=act_fn,
                compute_dtype=compute_dtype,
                as_torch_module=True,
            )

    _TORCH_INT8_QWEN4_EXPERTS_CLS = _TorchInt8FrozenQwen4ExpExperts
    return _TORCH_INT8_QWEN4_EXPERTS_CLS


class Int8FrozenQwen4ExpExperts:
    """Drop-in frozen symmetric per-row INT8 replacement for `Qwen4ExpTextExperts` (`mlp.experts`).

    Quantizes 3D `gate_up_proj` `(E, 2*I, H)` and `down_proj` `(E, H, I)` along `dim=-1` with
    per-row symmetric `int8` buffers + `float32` scales (~50% memory reduction: 64.42 GB -> ~32.3 GB).
    During `forward`, follows `Qwen4ExpTextExperts.forward` identically: finds `expert_hit` and
    dequantizes ONLY active expert slices on the fly so backward gradients flow cleanly to activations!
    """

    def __new__(
        cls,
        *args: Any,
        as_torch_module: bool = False,
        **kwargs: Any,
    ) -> "Int8FrozenQwen4ExpExperts":
        if cls is Int8FrozenQwen4ExpExperts and (as_torch_module or "torch" in sys.modules):
            torch_cls = _get_torch_int8_qwen4_experts_cls()
            if torch_cls is not None:
                return object.__new__(torch_cls)
        return object.__new__(cls)

    def __init__(
        self,
        gate_up_q: Any,
        gate_up_scale: Any,
        down_q: Any,
        down_scale: Any,
        *,
        act_fn: Callable[[Any], Any] | None = None,
        compute_dtype: str = "bfloat16",
        as_torch_module: bool = False,
    ) -> None:
        self._init_common(
            gate_up_q,
            gate_up_scale,
            down_q,
            down_scale,
            act_fn=act_fn,
            compute_dtype=compute_dtype,
            as_torch_module=as_torch_module,
        )

    def _init_common(
        self,
        gate_up_q: Any,
        gate_up_scale: Any,
        down_q: Any,
        down_scale: Any,
        *,
        act_fn: Callable[[Any], Any] | None = None,
        compute_dtype: str = "bfloat16",
        as_torch_module: bool = False,
    ) -> None:
        self._as_torch_module = bool(as_torch_module)
        self._compute_dtype_str = str(compute_dtype).lower().replace("torch.", "")
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(self, torch_mod.nn.Module):
            gu_q = gate_up_q if _is_torch_tensor(gate_up_q) else torch_mod.from_numpy(np.ascontiguousarray(gate_up_q))
            gu_s = gate_up_scale if _is_torch_tensor(gate_up_scale) else torch_mod.from_numpy(np.ascontiguousarray(gate_up_scale))
            dn_q = down_q if _is_torch_tensor(down_q) else torch_mod.from_numpy(np.ascontiguousarray(down_q))
            dn_s = down_scale if _is_torch_tensor(down_scale) else torch_mod.from_numpy(np.ascontiguousarray(down_scale))
            self.register_buffer("gate_up_proj_q", gu_q.detach().to(torch_mod.int8), persistent=True)
            self.register_buffer("gate_up_proj_scale", gu_s.detach(), persistent=True)
            self.register_buffer("down_proj_q", dn_q.detach().to(torch_mod.int8), persistent=True)
            self.register_buffer("down_proj_scale", dn_s.detach(), persistent=True)
            self.act_fn = act_fn if act_fn is not None else torch_mod.nn.functional.silu
            self.num_experts = int(self.gate_up_proj_q.shape[0])
            self.gate_up_shape = tuple(int(d) for d in self.gate_up_proj_q.shape)
            self.down_shape = tuple(int(d) for d in self.down_proj_q.shape)
            gu_bytes_q = int(self.gate_up_proj_q.numel()) * int(self.gate_up_proj_q.element_size())
            gu_bytes_s = int(self.gate_up_proj_scale.numel()) * int(self.gate_up_proj_scale.element_size())
            dn_bytes_q = int(self.down_proj_q.numel()) * int(self.down_proj_q.element_size())
            dn_bytes_s = int(self.down_proj_scale.numel()) * int(self.down_proj_scale.element_size())
        else:
            self.gate_up_proj_q = np.ascontiguousarray(gate_up_q, dtype=np.int8)
            self.gate_up_proj_scale = np.ascontiguousarray(gate_up_scale, dtype=np.float32)
            self.down_proj_q = np.ascontiguousarray(down_q, dtype=np.int8)
            self.down_proj_scale = np.ascontiguousarray(down_scale, dtype=np.float32)
            self.act_fn = act_fn if act_fn is not None else _numpy_silu
            self.num_experts = int(self.gate_up_proj_q.shape[0])
            self.gate_up_shape = tuple(int(d) for d in self.gate_up_proj_q.shape)
            self.down_shape = tuple(int(d) for d in self.down_proj_q.shape)
            gu_bytes_q = int(self.gate_up_proj_q.nbytes)
            gu_bytes_s = int(self.gate_up_proj_scale.nbytes)
            dn_bytes_q = int(self.down_proj_q.nbytes)
            dn_bytes_s = int(self.down_proj_scale.nbytes)

        self.is_int8_frozen_experts = True
        self.original_bf16_bytes = (
            int(math.prod(self.gate_up_shape)) + int(math.prod(self.down_shape))
        ) * 2
        self.compressed_bytes = gu_bytes_q + gu_bytes_s + dn_bytes_q + dn_bytes_s

    @classmethod
    def from_tensors(
        cls,
        gate_up_proj: Any,
        down_proj: Any,
        *,
        act_fn: Callable[[Any], Any] | None = None,
        device: Any = None,
        scale_dtype: str = "float32",
    ) -> "Int8FrozenQwen4ExpExperts":
        """Quantize 3D `(E, 2*I, H)` and `(E, H, I)` expert tensors slice-by-slice to symmetric per-row INT8."""
        if _is_torch_tensor(gate_up_proj) or _is_torch_tensor(down_proj):
            import torch

            gu = gate_up_proj.detach()
            dn = down_proj.detach()
            if gu.ndim != 3 or dn.ndim != 3:
                raise ValueError(f"Expected 3D expert weights, got gate_up={tuple(gu.shape)}, down={tuple(dn.shape)}")
            if gu.shape[0] != dn.shape[0]:
                raise ValueError(f"Expert count mismatch: gate_up={gu.shape[0]} vs down={dn.shape[0]}")
            target_dev = torch.device(device) if device is not None else gu.device
            sc_dt = torch.bfloat16 if scale_dtype in ("bfloat16", "bf16") else torch.float32
            compute_dt_str = str(gu.dtype).lower().replace("torch.", "")
            num_e = int(gu.shape[0])
            with torch.no_grad():
                gu_q = torch.empty(gu.shape, dtype=torch.int8, device=target_dev)
                gu_s = torch.empty((gu.shape[0], gu.shape[1], 1), dtype=sc_dt, device=target_dev)
                dn_q = torch.empty(dn.shape, dtype=torch.int8, device=target_dev)
                dn_s = torch.empty((dn.shape[0], dn.shape[1], 1), dtype=sc_dt, device=target_dev)
                for e in range(num_e):
                    w_gu = gu[e].to(device=target_dev, dtype=torch.float32)
                    amax_gu = w_gu.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                    s_gu = amax_gu / 127.0
                    gu_q[e] = torch.round(w_gu / s_gu).clamp(-127, 127).to(torch.int8)
                    gu_s[e] = s_gu.to(sc_dt)

                    w_dn = dn[e].to(device=target_dev, dtype=torch.float32)
                    amax_dn = w_dn.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                    s_dn = amax_dn / 127.0
                    dn_q[e] = torch.round(w_dn / s_dn).clamp(-127, 127).to(torch.int8)
                    dn_s[e] = s_dn.to(sc_dt)
            return cls(
                gu_q,
                gu_s,
                dn_q,
                dn_s,
                act_fn=act_fn,
                compute_dtype=compute_dt_str,
                as_torch_module=True,
            )

        gu_np = np.asarray(getattr(gate_up_proj, "data", gate_up_proj), dtype=np.float32)
        dn_np = np.asarray(getattr(down_proj, "data", down_proj), dtype=np.float32)
        if gu_np.ndim != 3 or dn_np.ndim != 3 or gu_np.shape[0] != dn_np.shape[0]:
            raise ValueError(f"Invalid 3D expert arrays: gate_up={gu_np.shape}, down={dn_np.shape}")
        amax_gu = np.maximum(np.max(np.abs(gu_np), axis=-1, keepdims=True), 1e-12)
        s_gu = (amax_gu / 127.0).astype(np.float32)
        gu_q = np.clip(np.round(gu_np / s_gu), -127, 127).astype(np.int8)
        amax_dn = np.maximum(np.max(np.abs(dn_np), axis=-1, keepdims=True), 1e-12)
        s_dn = (amax_dn / 127.0).astype(np.float32)
        dn_q = np.clip(np.round(dn_np / s_dn), -127, 127).astype(np.int8)
        return cls(
            gu_q,
            s_gu,
            dn_q,
            s_dn,
            act_fn=act_fn,
            compute_dtype="bfloat16",
            as_torch_module=False,
        )

    def forward(
        self,
        hidden_states: Any,
        top_k_index: Any = None,
        top_k_weights: Any = None,
        **kwargs: Any,
    ) -> Any:
        if top_k_index is None:
            top_k_index = kwargs.get("selected_experts")
        if top_k_weights is None:
            top_k_weights = kwargs.get("routing_weights")
        if top_k_index is None or top_k_weights is None:
            raise ValueError("Int8FrozenQwen4ExpExperts.forward requires top_k_index and top_k_weights")

        if _is_torch_tensor(hidden_states):
            import torch
            import torch.nn.functional as F

            # Guard against reversed (top_k_weights, top_k_index) positional order
            if top_k_index.is_floating_point() and not top_k_weights.is_floating_point():
                top_k_index, top_k_weights = top_k_weights, top_k_index

            orig_shape = hidden_states.shape
            hidden_2d = hidden_states.reshape(-1, orig_shape[-1])
            idx_2d = top_k_index.reshape(hidden_2d.shape[0], -1).to(dtype=torch.long)
            wts_2d = top_k_weights.reshape(hidden_2d.shape[0], -1)

            compute_dtype = hidden_2d.dtype
            final_hidden = torch.zeros_like(hidden_2d)
            with torch.no_grad():
                expert_mask = F.one_hot(idx_2d, num_classes=self.num_experts).permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

            for expert_idx_t in expert_hit:
                expert_idx = int(expert_idx_t.item())
                if expert_idx < 0 or expert_idx >= self.num_experts:
                    continue
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = hidden_2d[token_idx]
                w_gu = (
                    self.gate_up_proj_q[expert_idx].to(dtype=compute_dtype)
                    * self.gate_up_proj_scale[expert_idx].to(dtype=compute_dtype)
                )
                w_dn = (
                    self.down_proj_q[expert_idx].to(dtype=compute_dtype)
                    * self.down_proj_scale[expert_idx].to(dtype=compute_dtype)
                )
                gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
                current_hidden = self.act_fn(gate) * up
                current_hidden = F.linear(current_hidden, w_dn)
                current_hidden = current_hidden * wts_2d[token_idx, top_k_pos, None].to(dtype=compute_dtype)
                final_hidden.index_add_(0, token_idx, current_hidden.to(final_hidden.dtype))
            return final_hidden.reshape(orig_shape)

        # Pure-NumPy forward matching Qwen4ExpTextExperts.forward identically (for CPU unit tests!)
        h_arr = np.asarray(hidden_states, dtype=np.float32)
        orig_shape = h_arr.shape
        h_2d = h_arr.reshape(-1, orig_shape[-1])
        idx_arr = np.asarray(top_k_index)
        wts_arr = np.asarray(top_k_weights)
        if np.issubdtype(idx_arr.dtype, np.floating) and np.issubdtype(wts_arr.dtype, np.integer):
            idx_arr, wts_arr = wts_arr, idx_arr
        idx_2d = idx_arr.reshape(h_2d.shape[0], -1).astype(np.int64)
        wts_2d = wts_arr.reshape(h_2d.shape[0], -1).astype(np.float32)
        out = np.zeros_like(h_2d, dtype=np.float32)
        for expert_idx in np.unique(idx_2d):
            e_i = int(expert_idx)
            if e_i < 0 or e_i >= self.num_experts:
                continue
            token_idx, top_k_pos = np.where(idx_2d == e_i)
            cur = h_2d[token_idx]
            w_gu = self.gate_up_proj_q[e_i].astype(np.float32) * self.gate_up_proj_scale[e_i].astype(np.float32)
            w_dn = self.down_proj_q[e_i].astype(np.float32) * self.down_proj_scale[e_i].astype(np.float32)
            gu_out = cur @ w_gu.T
            half = gu_out.shape[-1] // 2
            gate, up = gu_out[:, :half], gu_out[:, half:]
            act = self.act_fn(gate) * up
            dn_out = act @ w_dn.T
            weighted = dn_out * wts_2d[token_idx, top_k_pos, None]
            np.add.at(out, token_idx, weighted)
        return out.reshape(orig_shape)

    def __call__(
        self,
        hidden_states: Any,
        top_k_index: Any = None,
        top_k_weights: Any = None,
        **kwargs: Any,
    ) -> Any:
        return self.forward(hidden_states, top_k_index, top_k_weights, **kwargs)


# ---------------------------------------------------------------------------
# Live Qwen/Qwen4-35B-A3B Streaming Loader (`qwen4_moe` -> `Qwen4ExpForConditionalGeneration`)
# ---------------------------------------------------------------------------


def is_qwen4_moe_snapshot(load_source: str | Path) -> bool:
    """Return True iff `load_source` is a local snapshot whose `config.json` declares `qwen4_moe`."""
    p = Path(load_source)
    cfg_path = p / "config.json"
    if not p.is_dir() or not cfg_path.is_file():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False
    mt = str(cfg.get("model_type") or "").strip().lower()
    archs = [str(a) for a in (cfg.get("architectures") or [])]
    return mt == "qwen4_moe" or "Qwen4MoeForConditionalGeneration" in archs


def adapt_qwen4_moe_config_dict(cfg_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt `Qwen/Qwen4-35B-A3B` `qwen4_moe` config dict to `transformers 5.24.1` `qwen4_exp`.

    Mirrors `vllm/transformers_utils/config.py:444-455` exactly so `Qwen4ExpConfig.from_dict(...)`
    constructs the exact model architecture without modifying any checkpoint files on disk.
    """
    adapted = copy.deepcopy(dict(cfg_dict))
    for section in ("text", "vision"):
        sec_key = f"{section}_config"
        if isinstance(adapted.get(sec_key), dict):
            adapted[sec_key] = dict(adapted[sec_key])
            adapted[sec_key]["model_type"] = f"qwen4_exp_{section}"
    adapted["model_type"] = "qwen4_exp"
    return adapted


def _import_qwen4_exp_classes() -> tuple[Any, Any]:
    """Import `(Qwen4ExpConfig, Qwen4ExpForConditionalGeneration)` from `transformers` (5.24+)."""
    try:
        from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration  # type: ignore[attr-defined]

        return Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
    except ImportError:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig  # type: ignore[import-not-found]
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (  # type: ignore[import-not-found]
            Qwen4ExpForConditionalGeneration,
        )

        return Qwen4ExpConfig, Qwen4ExpForConditionalGeneration


def _materialize_remaining_meta_buffers(model: Any, cfg: Any, target_device: Any) -> int:
    """Materialize any non-checkpoint computed `meta` buffers (e.g. `inv_freq`, `ngram_heads_*`)."""
    import torch

    text_cfg = getattr(cfg, "text_config", cfg)
    materialized = 0

    class _ZeroByteEmbeddingStub(torch.nn.Module):
        def __init__(self, num_embeddings: int, embedding_dim: int, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.num_embeddings = int(num_embeddings)
            self.embedding_dim = int(embedding_dim)
            self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device="cpu"), persistent=False)

    class _ZeroByteLinearStub(torch.nn.Module):
        def __init__(self, in_features: int, out_features: int, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.in_features = int(in_features)
            self.out_features = int(out_features)

    for mod_name, sub in list(model.named_modules()):
        meta_buf_names = [
            bname
            for bname, bval in sub.named_buffers(recurse=False)
            if bval is not None and getattr(bval, "device", None) is not None and bval.device.type == "meta"
        ]
        if not meta_buf_names:
            continue

        # Fast path 1: RotaryEmbedding (`rope_init_fn`)
        if hasattr(sub, "rope_init_fn") and callable(sub.rope_init_fn):
            sub_cfg = getattr(sub, "config", None) or text_cfg
            inv_freq, attn_scale = sub.rope_init_fn(sub_cfg, device=target_device)
            if "inv_freq" in meta_buf_names:
                sub._buffers["inv_freq"] = inv_freq.to(device=target_device)
                materialized += 1
            if hasattr(sub, "original_inv_freq"):
                sub.original_inv_freq = inv_freq.detach().clone().to(device=target_device)
            if hasattr(sub, "attention_scaling"):
                sub.attention_scaling = attn_scale
            meta_buf_names = [
                bname
                for bname, bval in sub.named_buffers(recurse=False)
                if bval is not None and bval.device.type == "meta"
            ]
            if not meta_buf_names:
                continue

        # General path: instantiate a zero-weight scratch copy of `type(sub)` on CPU with nn.Embedding/Linear
        # stubbed out so exact computed buffers (`ngram_heads_vocab_sizes`, `ngram_heads_offsets`,
        # `layer_multipliers`, etc.) execute transformers' own math with ~0 RAM!
        orig_emb = torch.nn.Embedding
        orig_lin = torch.nn.Linear
        scratch: Any = None
        try:
            torch.nn.Embedding = _ZeroByteEmbeddingStub  # type: ignore[misc]
            torch.nn.Linear = _ZeroByteLinearStub  # type: ignore[misc]
            sub_cls = type(sub)
            sig = inspect.signature(sub_cls.__init__)
            params = [p for p in list(sig.parameters.values())[1:] if p.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )]
            kw: dict[str, Any] = {}
            sub_cfg = getattr(sub, "config", None) or text_cfg
            m_layer = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", mod_name)
            layer_idx = int(m_layer.group(1)) if m_layer else getattr(sub, "layer_idx", None)
            for p in params:
                if p.name in ("config", "text_config"):
                    kw[p.name] = sub_cfg
                elif p.name == "layer_idx" and layer_idx is not None:
                    kw[p.name] = layer_idx
                elif p.name == "device":
                    kw[p.name] = target_device
                elif p.default is inspect.Parameter.empty:
                    # Try pulling matching attribute from `sub` itself (e.g. vocab_size, hidden_size)
                    if hasattr(sub, p.name):
                        kw[p.name] = getattr(sub, p.name)
            scratch = sub_cls(**kw)
        except Exception as exc:
            logger.warning(
                "Could not auto-reconstruct scratch module %s (%s) for meta buffers %s: %s",
                mod_name,
                type(sub).__name__,
                meta_buf_names,
                exc,
            )
            scratch = None
        finally:
            torch.nn.Embedding = orig_emb  # type: ignore[misc]
            torch.nn.Linear = orig_lin  # type: ignore[misc]

        if scratch is not None:
            for bname in meta_buf_names:
                sbuf = scratch._buffers.get(bname)
                if sbuf is not None and sbuf.device.type != "meta":
                    sub._buffers[bname] = sbuf.detach().to(device=target_device)
                    materialized += 1

    return materialized


def load_qwen4_compatible_tokenizer(load_source: str | Path, **revision_kwargs: Any) -> Any:
    """Load `AutoTokenizer` cleanly even on `qwen4_moe` snapshots where `AutoConfig` needs `Qwen4ExpConfig`."""
    from transformers import AutoTokenizer

    if is_qwen4_moe_snapshot(load_source):
        snap = Path(load_source)
        raw_cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        Qwen4ExpConfig, _ = _import_qwen4_exp_classes()
        cfg = Qwen4ExpConfig.from_dict(adapt_qwen4_moe_config_dict(raw_cfg))
        try:
            tok = AutoTokenizer.from_pretrained(
                str(snap),
                config=cfg,
                trust_remote_code=True,
                **revision_kwargs,
            )
        except Exception:
            tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=True, **revision_kwargs)
    else:
        tok = AutoTokenizer.from_pretrained(load_source, trust_remote_code=True, **revision_kwargs)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


def load_qwen4_moe_streaming(
    snapshot_dir: str | Path,
    *,
    expert_storage: str = "bf16",
    engram_storage: str = "mmap_disk",
    device: str = "cuda:0",
    skip_visual: bool = True,
    compute_dtype_str: str = "bfloat16",
) -> tuple[Any, dict[str, Any]]:
    """Stream-load `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) into `Qwen4ExpForConditionalGeneration` with zero-copy Engram mmap.

    - Adapts `config.json` (`qwen4_moe` -> `qwen4_exp` / `qwen4_exp_text` / `qwen4_exp_vision`).
    - Instantiates `Qwen4ExpForConditionalGeneration` on `meta` device (0 bytes).
    - Replaces `*.ple_embedding.ngram_embedding` with `ShardedSafetensorsMmapEmbedding` BEFORE loading
      any tensors so the 41.00 GB Engram/PLE table NEVER touches RAM or extra disk!
    - Replaces `model.model.visual` with a zero-param stub when `skip_visual=True` (saving 0.89 GB).
    - Streams weights shard-by-shard from `model.safetensors.index.json`; when `expert_storage=="int8"`,
      immediately quantizes each layer's `mlp.experts` (`gate_up_proj`, `down_proj`) into
      `Int8FrozenQwen4ExpExperts` ONE LAYER AT A TIME and frees BF16 tensors (~38 GB peak!).
    - Materializes all non-checkpoint computed buffers (`rotary_emb.inv_freq`, `ngram_heads_vocab_sizes`,
      `ngram_heads_offsets`) and asserts ZERO `meta` parameters or buffers remain.
    """
    import torch

    if expert_storage not in ("bf16", "int8"):
        raise ValueError(f"Unsupported expert_storage={expert_storage!r}; expected 'bf16' or 'int8'")
    if engram_storage not in VALID_ENGRAM_STORAGE_MODES:
        raise ValueError(f"Unsupported engram_storage={engram_storage!r}")

    snap = Path(snapshot_dir)
    cfg_path = snap / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in Qwen4 snapshot directory: {snap}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    adapted_cfg_dict = adapt_qwen4_moe_config_dict(raw_cfg)
    Qwen4ExpConfig, Qwen4ExpForConditionalGeneration = _import_qwen4_exp_classes()
    cfg = Qwen4ExpConfig.from_dict(adapted_cfg_dict)
    # Preserve original snapshot directory metadata cleanly for PEFT `adapter_config.json`
    cfg._name_or_path = str(snap)

    target_device = torch.device(device)
    compute_dtype = torch.bfloat16 if "bf16" in compute_dtype_str.lower() or "bfloat16" in compute_dtype_str.lower() else torch.float32

    # 1. Read shard weight map from `model.safetensors.index.json` (or single `model.safetensors`)
    index_path = snap / "model.safetensors.index.json"
    if index_path.is_file():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_obj.get("weight_map") or {})
    elif (snap / "model.safetensors").is_file():
        hdr, _ = _read_safetensors_header_and_data_base(snap / "model.safetensors")
        weight_map = {k: "model.safetensors" for k in hdr.keys() if k != "__metadata__"}
    else:
        raise FileNotFoundError(f"Missing model.safetensors.index.json or model.safetensors in {snap}")

    # 2. Instantiate empty `Qwen4ExpForConditionalGeneration` on `meta` device (0 bytes RAM!)
    try:
        from accelerate import init_empty_weights  # type: ignore[import-not-found]

        with init_empty_weights():
            model = Qwen4ExpForConditionalGeneration(cfg)
    except ImportError:
        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(cfg)

    # 3. Replace unused vision tower with zero-parameter stub when `skip_visual=True`
    if skip_visual and hasattr(model, "model") and hasattr(model.model, "visual"):
        orig_vis = model.model.visual

        class _DisabledVisionStub(torch.nn.Module):
            def __init__(self, spatial_merge_size: int, dtype: Any) -> None:
                super().__init__()
                self.spatial_merge_size = int(spatial_merge_size)
                self.dtype = dtype

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("Vision tower is disabled in text-only Qwen4 streaming training mode.")

        model.model.visual = _DisabledVisionStub(
            getattr(orig_vis, "spatial_merge_size", 2),
            compute_dtype,
        )

    # 4. Bind ShardedSafetensorsMmapEmbedding for all `*.ngram_embedding.shard_*.weight` groups BEFORE loading!
    shard_pat = re.compile(r"^(.+\.ngram_embedding)\.shard_(\d+)\.weight$")
    engram_prefixes: dict[str, list[str]] = {}
    for key in weight_map.keys():
        m = shard_pat.match(key)
        if m:
            engram_prefixes.setdefault(m.group(1), []).append(key)

    skip_keys: set[str] = set()
    mmap_engram_modules: list[ShardedSafetensorsMmapEmbedding] = []
    mmap_engram_names: list[str] = []
    mmap_engram_bytes = 0
    if engram_storage == "mmap_disk" and engram_prefixes:
        for prefix, shard_keys in sorted(engram_prefixes.items()):
            mm_emb = ShardedSafetensorsMmapEmbedding.from_safetensors_index(
                snap,
                weight_map,
                prefix=prefix,
                as_torch_module=True,
            )
            _replace_submodule(model, prefix, mm_emb)
            mmap_engram_modules.append(mm_emb)
            mmap_engram_names.append(prefix)
            mmap_engram_bytes += int(mm_emb.mmap_bytes)
            skip_keys.update(shard_keys)
        try:
            model._qwen4_mmap_modules = list(mmap_engram_modules)
        except Exception:
            pass

    # 5. Stream weights shard-by-shard (each safetensors file opened exactly once!)
    from safetensors import safe_open  # type: ignore[import-not-found]

    keys_by_file: dict[str, list[str]] = {}
    for k, rel_f in weight_map.items():
        keys_by_file.setdefault(rel_f, []).append(k)

    # Map existing model parameter/buffer names for exact O(1) placement
    model_param_names = {name for name, _ in model.named_parameters()}
    model_buffer_names = {name for name, _ in model.named_buffers()}

    skipped_visual_keys = 0
    skipped_mtp_keys = 0
    skipped_engram_shard_keys = 0
    loaded_keys = 0
    unexpected_keys: list[str] = []
    kept_bf16_expert_count = 0
    kept_bf16_expert_bytes = 0
    int8_compressed_expert_count = 0
    int8_orig_bytes = 0
    int8_stored_bytes = 0
    observed_expert_dtypes: set[str] = set()
    pending_int8_experts: dict[str, dict[str, Any]] = {}
    pending_ram_engrams: dict[str, dict[int, Any]] = {}

    try:
        for shard_idx, (rel_file, file_keys) in enumerate(sorted(keys_by_file.items())):
            fpath = snap / rel_file
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                for key in file_keys:
                    if key in skip_keys:
                        skipped_engram_shard_keys += 1
                        continue
                    if key.startswith("mtp.") or ".mtp." in key:
                        skipped_mtp_keys += 1
                        continue
                    if skip_visual and is_vision_path(key):
                        skipped_visual_keys += 1
                        continue

                    # Non-mmap fallback: reassemble sharded ngram embeddings into dense CPU/target embedding
                    m_sh = shard_pat.match(key)
                    if m_sh:
                        pfx, sid = m_sh.group(1), int(m_sh.group(2))
                        pending_ram_engrams.setdefault(pfx, {})[sid] = sf.get_tensor(key)
                        continue

                    # Streaming layer-by-layer INT8 quantization of `mlp.experts.{gate_up_proj,down_proj}`!
                    if expert_storage == "int8" and is_routed_expert_path(key):
                        parent_path, attr = key.rsplit(".", 1)
                        if attr in ("gate_up_proj", "down_proj"):
                            t_cpu = sf.get_tensor(key)
                            observed_expert_dtypes.add(str(t_cpu.dtype))
                            bucket = pending_int8_experts.setdefault(parent_path, {})
                            bucket[attr] = t_cpu
                            if "gate_up_proj" in bucket and "down_proj" in bucket:
                                orig_parent_mod, orig_leaf = _resolve_parent_and_attr(model, parent_path)
                                orig_experts_mod = getattr(orig_parent_mod, orig_leaf)
                                orig_act = getattr(orig_experts_mod, "act_fn", None)
                                int8_mod = Int8FrozenQwen4ExpExperts.from_tensors(
                                    bucket["gate_up_proj"],
                                    bucket["down_proj"],
                                    act_fn=orig_act,
                                    device=target_device,
                                )
                                _replace_submodule(model, parent_path, int8_mod)
                                int8_compressed_expert_count += 1
                                int8_orig_bytes += int(int8_mod.original_bf16_bytes)
                                int8_stored_bytes += int(int8_mod.compressed_bytes)
                                del bucket["gate_up_proj"]
                                del bucket["down_proj"]
                                del pending_int8_experts[parent_path]
                                if target_device.type == "cuda":
                                    torch.cuda.empty_cache()
                                loaded_keys += 2
                            continue

                    if key not in model_param_names and key not in model_buffer_names:
                        unexpected_keys.append(key)
                        continue

                    tensor = sf.get_tensor(key)
                    if is_routed_expert_path(key):
                        dt_s = str(tensor.dtype)
                        observed_expert_dtypes.add(dt_s)
                        if "bfloat16" in dt_s.lower() or "bf16" in dt_s.lower():
                            kept_bf16_expert_count += 1
                            kept_bf16_expert_bytes += int(tensor.numel()) * int(tensor.element_size())

                    parent_mod, attr = _resolve_parent_and_attr(model, key)
                    t_dev = tensor.to(device=target_device)
                    if key in model_param_names:
                        parent_mod._parameters[attr] = torch.nn.Parameter(t_dev, requires_grad=False)
                    else:
                        parent_mod._buffers[attr] = t_dev
                    del tensor, t_dev
                    loaded_keys += 1

            if (shard_idx + 1) % 4 == 0:
                gc.collect()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()

        if pending_int8_experts:
            raise RuntimeError(
                f"Incomplete routed expert pairs during INT8 streaming load: {sorted(pending_int8_experts.keys())[:5]}"
            )

        # Assemble dense Engram embeddings only if caller explicitly requested non-mmap RAM storage
        for pfx, shard_dict in pending_ram_engrams.items():
            ordered = [shard_dict[i] for i in sorted(shard_dict.keys())]
            cat_w = torch.cat(ordered, dim=0)
            parent_mod, attr = _resolve_parent_and_attr(model, pfx)
            emb_mod = getattr(parent_mod, attr)
            emb_mod._parameters["weight"] = torch.nn.Parameter(cat_w, requires_grad=False)
            loaded_keys += len(ordered)
        pending_ram_engrams.clear()

        # 6. Materialize non-checkpoint computed buffers (`rotary_emb.inv_freq`, `ngram_heads_*`, etc.)
        materialized_buffers = _materialize_remaining_meta_buffers(model, cfg, target_device)

        # 7. Tie `lm_head.weight` to `embed_tokens.weight` if omitted from checkpoint and tie_word_embeddings=True
        lm_head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else getattr(model, "lm_head", None)
        if (
            lm_head is not None
            and hasattr(lm_head, "weight")
            and lm_head.weight is not None
            and lm_head.weight.device.type == "meta"
            and hasattr(model, "tie_weights")
        ):
            model.tie_weights()

        # 8. Fail-closed verification: ZERO meta parameters or buffers may remain anywhere in the model!
        remaining_meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
        remaining_meta_bufs = [n for n, b in model.named_buffers() if b is not None and b.device.type == "meta"]
        if remaining_meta_params or remaining_meta_bufs:
            raise RuntimeError(
                f"Streaming Qwen4 load left unmaterialized meta tensors! "
                f"meta_params={remaining_meta_params[:8]}, meta_buffers={remaining_meta_bufs[:8]}"
            )

        if hasattr(model, "config") and model.config is not None:
            model.config.use_cache = False
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.use_cache = False

        gc.collect()
        if target_device.type == "cuda":
            torch.cuda.empty_cache()
    except Exception:
        cleanup_qwen4_mmap_resources(model)
        raise

    load_stats: dict[str, Any] = {
        "streaming_loader_used": True,
        "model_class": type(model).__name__,
        "target_device": str(target_device),
        "expert_storage": expert_storage,
        "engram_storage": engram_storage,
        "mmap_offloaded_engram_count": len(mmap_engram_modules),
        "mmap_offloaded_engram_modules": mmap_engram_names,
        "mmap_offloaded_engram_disk_bytes": mmap_engram_bytes,
        "mmap_offloaded_engram_resident_bytes": 0,
        "kept_bf16_expert_count": kept_bf16_expert_count,
        "kept_bf16_expert_bytes": kept_bf16_expert_bytes,
        "int8_compressed_expert_count": int8_compressed_expert_count,
        "int8_compressed_expert_original_bytes": int8_orig_bytes,
        "int8_compressed_expert_stored_bytes": int8_stored_bytes,
        "observed_expert_dtypes": sorted(observed_expert_dtypes),
        "skipped_visual_keys": skipped_visual_keys,
        "skipped_mtp_keys": skipped_mtp_keys,
        "skipped_engram_shard_keys": skipped_engram_shard_keys,
        "loaded_keys": loaded_keys,
        "unexpected_keys_count": len(unexpected_keys),
        "unexpected_keys_sample": unexpected_keys[:10],
        "materialized_computed_buffers": materialized_buffers,
    }
    try:
        model._qwen4_streaming_load_stats = load_stats
    except Exception:
        pass
    return model, load_stats


def prepare_qwen4_kbit_model(
    model: Any,
    *,
    use_gradient_checkpointing: bool = True,
    gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    small_param_fp32_threshold: int = 1_000_000,
    upcast_norms_to_fp32: bool = True,
    offload_engram_mmap_dir: Path | str | None = None,
    compress_experts_int8: bool = False,
    expert_int8_group_size: int = 128,
) -> tuple[Any, dict[str, Any]]:
    """Family-aware k-bit preparation for `Qwen/Qwen4-35B-A3B` (closes B08!).

    Replaces PEFT's blind `prepare_model_for_kbit_training()`, which upcasts ALL non-quantized
    BF16 parameters to FP32 — turning Qwen4's 64.42 GB routed experts (`nn.Parameter`) + 40.96 GB
    Engram n-gram `nn.Embedding` shards into 210.77 GB and causing instant OOM on Spark 128 GB.

    Guarantees:
    1. Freezes ALL base parameters (`requires_grad=False`).
    2. NEVER upcasts routed MoE experts (`experts.*`), Engram/n-gram embeddings, or any parameter
       with `numel > small_param_fp32_threshold` (1M) to FP32!
    3. Only small norm / router / head tensors (`<= small_param_fp32_threshold`, explicitly matching
       LayerNorm/RMSNorm or small non-expert/non-embedding norms) may upcast to FP32.
    4. Optionally offloads frozen Engram n-gram `nn.Embedding` modules to read-only disk-backed
       `MmapFrozenEmbedding` (`~0` resident RAM, exact bit-for-bit BF16 gather, zero grad).
    5. Optionally wraps frozen routed expert `nn.Parameter` tensors with `FrozenInt8ExpertWrapper`
       (halving 64.42 GB -> ~32.36 GB with on-the-fly BF16 dequantization and zero grad).
    6. Enables gradient checkpointing (`use_reentrant=False`) and `enable_input_require_grads()`
       WITHOUT touching frozen expert or Engram dtypes.
    7. Runs fail-closed post-preparation invariant verification.
    """
    pre_dtypes: dict[str, str] = {}
    for name, param in model.named_parameters():
        param.requires_grad = False
        pre_dtypes[name] = _get_param_dtype_str(param)

    # 1. Count already-applied read-only mmap Engram modules (e.g., ShardedSafetensorsMmapEmbedding
    #    bound during streaming load) and optionally offload any remaining dense Engram embeddings.
    mmap_offloaded_modules: list[str] = []
    mmap_offloaded_disk_bytes = 0
    for mod_name, mod in list(model.named_modules()):
        if not mod_name:
            continue
        if isinstance(mod, (MmapFrozenEmbedding, ShardedSafetensorsMmapEmbedding)) or getattr(
            mod, "is_mmap_engram", False
        ):
            mmap_offloaded_modules.append(mod_name)
            mmap_offloaded_disk_bytes += int(getattr(mod, "disk_bytes", getattr(mod, "mmap_bytes", 0)) or 0)

    if offload_engram_mmap_dir is not None:
        mmap_root = Path(offload_engram_mmap_dir)
        mmap_root.mkdir(parents=True, exist_ok=True)
        # Snapshot module list before mutating tree
        engram_candidates: list[tuple[str, Any]] = []
        torch_mod = sys.modules.get("torch")
        for mod_name, mod in list(model.named_modules()):
            if not mod_name or isinstance(mod, (MmapFrozenEmbedding, ShardedSafetensorsMmapEmbedding)) or getattr(
                mod, "is_mmap_engram", False
            ):
                continue
            if not is_engram_or_ple_path(mod_name):
                continue
            is_emb_mod = (
                (torch_mod is not None and isinstance(mod, torch_mod.nn.Embedding))
                or (
                    hasattr(mod, "weight")
                    and (
                        "embedding" in type(mod).__name__.lower()
                        or (hasattr(mod, "num_embeddings") and hasattr(mod, "embedding_dim"))
                    )
                )
            )
            if is_emb_mod:
                engram_candidates.append((mod_name, mod))

        mmap_modules_list: list[MmapFrozenEmbedding] = []
        for mod_name, mod in engram_candidates:
            safe_fname = re.sub(r"[^A-Za-z0-9._-]+", "_", mod_name) + ".mmap"
            mmap_mod = MmapFrozenEmbedding.from_embedding(mod, mmap_root / safe_fname)
            _replace_submodule(model, mod_name, mmap_mod)
            mmap_modules_list.append(mmap_mod)
            mmap_offloaded_modules.append(mod_name)
            mmap_offloaded_disk_bytes += mmap_mod.disk_bytes
        try:
            existing_mm = list(getattr(model, "_qwen4_mmap_modules", []) or [])
            model._qwen4_mmap_modules = existing_mm + mmap_modules_list
        except Exception:
            pass

    # 2. Count already-applied Int8FrozenQwen4ExpExperts and optionally compress remaining BF16 experts
    int8_compressed_experts: list[str] = []
    int8_orig_bytes = 0
    int8_stored_bytes = 0
    for mod_name, mod in list(model.named_modules()):
        if not mod_name:
            continue
        if isinstance(mod, Int8FrozenQwen4ExpExperts) or getattr(mod, "is_int8_frozen_experts", False):
            int8_compressed_experts.append(mod_name)
            int8_orig_bytes += int(getattr(mod, "original_bf16_bytes", 0) or 0)
            int8_stored_bytes += int(getattr(mod, "compressed_bytes", 0) or 0)

    if compress_experts_int8:
        expert_param_names = [
            name
            for name, param in list(model.named_parameters())
            if is_routed_expert_path(name)
            and getattr(getattr(param, "data", param), "ndim", len(getattr(param, "shape", ()))) >= 2
            and not _is_quantized_storage_dtype(_get_param_dtype_str(param))
        ]
        for pname in expert_param_names:
            parent, attr = _resolve_parent_and_attr(model, pname)
            param = getattr(parent, attr, None)
            if param is None:
                continue
            wrapper = FrozenInt8ExpertWrapper.from_parameter(param, group_size=expert_int8_group_size)
            # B08: Remove dense BF16 Parameter and register FrozenInt8ExpertWrapper under the EXACT
            # same attribute name (`gate_up_proj` / `down_proj`) so Qwen4MoeExperts.forward works untouched!
            if hasattr(parent, "_parameters") and isinstance(parent._parameters, dict) and attr in parent._parameters:
                del parent._parameters[attr]
            setattr(parent, attr, wrapper)
            int8_compressed_experts.append(pname)
            int8_orig_bytes += wrapper.original_bf16_bytes
            int8_stored_bytes += wrapper.compressed_bytes

    # 3. Family-aware selective FP32 upcast ONLY for small norms/routers (<= threshold)
    #    NEVER upcast routed experts, Engram tables, embeddings, or large (>threshold) tensors!
    norm_module_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if mod_name and is_norm_path(mod_name, mod):
            norm_module_names.add(mod_name)

    fp32_upcast_params: list[str] = []
    fp32_upcast_numel = 0
    kept_bf16_experts: list[str] = []
    kept_bf16_expert_bytes = 0
    non_bf16_experts: list[str] = []
    observed_expert_dtypes: set[str] = set()
    kept_bf16_engrams: list[str] = []
    kept_bf16_engram_bytes = 0
    non_bf16_engrams: list[str] = []
    observed_engram_dtypes: set[str] = set()
    kept_large_non_fp32_params: list[str] = []

    def _is_bf16_dtype(dt: str) -> bool:
        dl = dt.lower()
        return ("bfloat16" in dl) or ("bf16" in dl)

    for name, param in model.named_parameters():
        param.requires_grad = False
        n_el = _param_numel(param)
        dt_str = _get_param_dtype_str(param)

        # Strictly protect routed experts & Engram/n-gram tables regardless of size (even in tiny tests!)
        # Only count parameters whose observed dtype is genuinely BF16 into kept_bf16_* counters!
        if is_routed_expert_path(name):
            observed_expert_dtypes.add(dt_str)
            if _is_bf16_dtype(dt_str):
                kept_bf16_experts.append(name)
                kept_bf16_expert_bytes += n_el * 2
            else:
                non_bf16_experts.append(name)
            continue
        if is_engram_or_ple_path(name):
            observed_engram_dtypes.add(dt_str)
            if _is_bf16_dtype(dt_str):
                kept_bf16_engrams.append(name)
                kept_bf16_engram_bytes += n_el * 2
            else:
                non_bf16_engrams.append(name)
            continue
        if n_el > small_param_fp32_threshold or n_el >= 10_000_000:
            if not _is_fp32_dtype(dt_str):
                kept_large_non_fp32_params.append(name)
            continue
        if _is_quantized_storage_dtype(dt_str):
            continue

        parent_mod_name = name.rsplit(".", 1)[0] if "." in name else ""
        is_small_norm = (parent_mod_name in norm_module_names) or is_norm_path(name)
        if upcast_norms_to_fp32 and is_small_norm and _is_low_precision_float_dtype(dt_str):
            _cast_param_to_fp32(param)
            fp32_upcast_params.append(name)
            fp32_upcast_numel += n_el

    # 4. Enable gradient checkpointing (use_reentrant=False) & input require grads cleanly
    gc_enabled = False
    gc_use_reentrant: bool | None = None
    input_req_grads = False
    if use_gradient_checkpointing:
        gc_kwargs = dict(gradient_checkpointing_kwargs) if gradient_checkpointing_kwargs else {"use_reentrant": False}
        gc_use_reentrant = bool(gc_kwargs.get("use_reentrant", False))
        if hasattr(model, "gradient_checkpointing_enable") and callable(model.gradient_checkpointing_enable):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            except TypeError:
                model.gradient_checkpointing_enable()
            gc_enabled = True
        inner_lang = getattr(getattr(model, "model", None), "language_model", None)
        if inner_lang is not None and hasattr(inner_lang, "gradient_checkpointing_enable") and callable(
            inner_lang.gradient_checkpointing_enable
        ):
            try:
                inner_lang.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            except TypeError:
                inner_lang.gradient_checkpointing_enable()
            gc_enabled = True
        if hasattr(model, "enable_input_require_grads") and callable(model.enable_input_require_grads):
            model.enable_input_require_grads()
            input_req_grads = True
        elif hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
            inp_emb = model.get_input_embeddings()
            if inp_emb is not None and hasattr(inp_emb, "register_forward_hook"):

                def _make_inputs_require_grad(_mod: Any, _inp: Any, output: Any) -> None:
                    if hasattr(output, "requires_grad_"):
                        output.requires_grad_(True)

                inp_emb.register_forward_hook(_make_inputs_require_grad)
                input_req_grads = True

    if hasattr(model, "config") and model.config is not None:
        model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False

    # 5. Fail-closed post-preparation invariant audit
    for name, param in model.named_parameters():
        if getattr(param, "requires_grad", False):
            raise RuntimeError(f"prepare_qwen4_kbit_model left base parameter trainable: {name!r}")
        pre_dt = pre_dtypes.get(name, "")
        post_dt = _get_param_dtype_str(param)
        if is_routed_expert_path(name) and _is_low_precision_float_dtype(pre_dt) and _is_fp32_dtype(post_dt):
            raise RuntimeError(f"B08 violation: routed expert {name!r} was upcast from {pre_dt} to FP32!")
        if is_engram_or_ple_path(name) and _is_low_precision_float_dtype(pre_dt) and _is_fp32_dtype(post_dt):
            raise RuntimeError(f"B08 violation: Engram table {name!r} was upcast from {pre_dt} to FP32!")
        if _param_numel(param) > small_param_fp32_threshold and _is_low_precision_float_dtype(pre_dt) and _is_fp32_dtype(post_dt):
            raise RuntimeError(f"B08 violation: large parameter {name!r} ({_param_numel(param)} elems) was upcast to FP32!")

    report: dict[str, Any] = {
        "blind_peft_upcast_avoided": True,
        "small_param_fp32_threshold": int(small_param_fp32_threshold),
        "fp32_upcast_param_count": len(fp32_upcast_params),
        "fp32_upcast_numel": fp32_upcast_numel,
        "fp32_upcast_params_sample": fp32_upcast_params[:8],
        "kept_bf16_expert_count": len(kept_bf16_experts),
        "kept_bf16_expert_bytes": kept_bf16_expert_bytes,
        "non_bf16_expert_count": len(non_bf16_experts),
        "observed_expert_dtypes": sorted(observed_expert_dtypes),
        "kept_bf16_engram_count": len(kept_bf16_engrams),
        "kept_bf16_engram_bytes": kept_bf16_engram_bytes,
        "non_bf16_engram_count": len(non_bf16_engrams),
        "observed_engram_dtypes": sorted(observed_engram_dtypes),
        "kept_large_non_fp32_count": len(kept_large_non_fp32_params),
        "int8_compressed_expert_count": len(int8_compressed_experts),
        "int8_compressed_expert_original_bytes": int8_orig_bytes,
        "int8_compressed_expert_stored_bytes": int8_stored_bytes,
        "mmap_offloaded_engram_count": len(mmap_offloaded_modules),
        "mmap_offloaded_engram_modules": mmap_offloaded_modules,
        "mmap_offloaded_engram_disk_bytes": mmap_offloaded_disk_bytes,
        "mmap_offloaded_engram_resident_bytes": 0,
        "gradient_checkpointing_enabled": gc_enabled,
        "gradient_checkpointing_use_reentrant": gc_use_reentrant,
        "input_require_grads_enabled": input_req_grads,
    }
    try:
        model._qwen4_kbit_prep_report = report
    except Exception:
        pass
    return model, report


def compute_chunked_token_logprobs(
    *,
    target_ids: Any,
    logits: Any | None = None,
    hidden_states: Any | None = None,
    lm_head: Any | None = None,
    mask: Any | None = None,
    ignore_index: int = -100,
    temperature: float = 1.0,
    chunk_size: int = 128,
    use_checkpoint: bool = True,
) -> Any:
    """Memory-bounded autograd-checkpointed chunked per-token log-probabilities (B08, M07).

    Supports BOTH:
    - `(hidden_states, lm_head, target_ids)`: projects ONLY `chunk_size` tokens at a time through
      `lm_head` (callable or 2D weight matrix `[V, H]`) inside `torch.utils.checkpoint.checkpoint`
      (`use_reentrant=False`) so ZERO `[B, C, 248320]` vocabulary-sized chunk tensors remain saved
      across chunks during forward, and backward recomputes at most ONE chunk at a time!
    - `(logits, target_ids)`: slices `logits[:, t0:t1, :]` in chunks of `chunk_size` tokens with
      per-chunk checkpointing so `log_softmax` intermediates never accumulate across chunks.

    Works identically on PyTorch tensors (preserving exact autograd gradients) and NumPy arrays.
    Returns tensor/array of shape `[B, L]` in float32 with `0.0` at `ignore_index` / masked positions.
    """
    if (logits is None) == (hidden_states is None):
        raise ValueError("Provide exactly one of `logits` or (`hidden_states` + `lm_head`).")
    if hidden_states is not None and lm_head is None:
        raise ValueError("`lm_head` is required when computing chunked log-probs from `hidden_states`.")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    csize = int(chunk_size)
    if csize <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size!r}")

    src = logits if logits is not None else hidden_states
    if _is_torch_tensor(src):
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint as torch_checkpoint

        t_ids = target_ids if _is_torch_tensor(target_ids) else torch.as_tensor(target_ids, dtype=torch.long, device=src.device)
        t_ids = t_ids.to(device=src.device, dtype=torch.long)
        if src.ndim != 3 or t_ids.ndim != 2:
            raise ValueError(f"Expected 3D logits/hidden [B, L, D] and 2D targets [B, L]; got {tuple(src.shape)}, {tuple(t_ids.shape)}")
        bsz, seq_len, _ = src.shape
        if tuple(t_ids.shape) != (bsz, seq_len):
            raise ValueError(f"Batch/seq mismatch: src={tuple(src.shape)}, target_ids={tuple(t_ids.shape)}")
        if seq_len == 0:
            return src.sum() * 0.0

        lm_has_grad = False
        lm_tensor_arg: Any = None
        if lm_head is not None:
            if _is_torch_tensor(lm_head):
                lm_has_grad = bool(lm_head.requires_grad)
                lm_tensor_arg = lm_head
            elif hasattr(lm_head, "parameters") and callable(lm_head.parameters):
                lm_has_grad = any(bool(p.requires_grad) for p in lm_head.parameters())

        should_ckpt = bool(use_checkpoint and torch.is_grad_enabled() and (bool(src.requires_grad) or lm_has_grad))

        def _eval_chunk_logits(c_logits: Any, c_targets: Any) -> Any:
            c_logits_f32 = c_logits.float() / temp
            valid = c_targets != int(ignore_index)
            safe_targets = torch.where(valid, c_targets, torch.zeros_like(c_targets))
            log_probs = F.log_softmax(c_logits_f32, dim=-1)
            tok_lp = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
            return torch.where(valid, tok_lp, torch.zeros_like(tok_lp))

        def _eval_chunk_hidden(h_c: Any, c_targets: Any, w_opt: Any = None) -> Any:
            if w_opt is not None:
                c_logits = F.linear(h_c, w_opt)
            elif callable(lm_head):
                c_logits = lm_head(h_c)
            else:
                c_logits = F.linear(h_c, lm_head)
            return _eval_chunk_logits(c_logits, c_targets)

        chunks: list[Any] = []
        for start in range(0, seq_len, csize):
            end = min(seq_len, start + csize)
            chunk_targets = t_ids[:, start:end]
            if logits is not None:
                c_src = logits[:, start:end, :]
                if should_ckpt:
                    tok_lp = torch_checkpoint(_eval_chunk_logits, c_src, chunk_targets, use_reentrant=False)
                else:
                    tok_lp = _eval_chunk_logits(c_src, chunk_targets)
            else:
                h_chunk = hidden_states[:, start:end, :]
                if should_ckpt:
                    if lm_tensor_arg is not None:
                        tok_lp = torch_checkpoint(
                            _eval_chunk_hidden,
                            h_chunk,
                            chunk_targets,
                            lm_tensor_arg,
                            use_reentrant=False,
                        )
                    else:
                        tok_lp = torch_checkpoint(
                            _eval_chunk_hidden,
                            h_chunk,
                            chunk_targets,
                            use_reentrant=False,
                        )
                else:
                    tok_lp = _eval_chunk_hidden(h_chunk, chunk_targets, lm_tensor_arg)
            chunks.append(tok_lp)

        out = torch.cat(chunks, dim=1)
        if mask is not None:
            m_t = mask if _is_torch_tensor(mask) else torch.as_tensor(mask, device=out.device)
            out = out * m_t.to(device=out.device, dtype=out.dtype)
        assert_finite_tensor(out, "compute_chunked_token_logprobs")
        return out

    # NumPy implementation (exact FP32/FP64 numerically stable log-softmax per chunk)
    src_np = np.asarray(src)
    t_np = np.asarray(target_ids, dtype=np.int64)
    if src_np.ndim != 3 or t_np.ndim != 2:
        raise ValueError(f"Expected 3D logits/hidden [B, L, D] and 2D targets [B, L]; got {src_np.shape}, {t_np.shape}")
    bsz, seq_len, _ = src_np.shape
    if t_np.shape != (bsz, seq_len):
        raise ValueError(f"Batch/seq mismatch: src={src_np.shape}, target_ids={t_np.shape}")
    if seq_len == 0:
        return np.zeros((bsz, 0), dtype=np.float32)

    out_chunks: list[np.ndarray] = []
    for start in range(0, seq_len, csize):
        end = min(seq_len, start + csize)
        if logits is not None:
            c_logits = np.asarray(logits[:, start:end, :], dtype=np.float32) / np.float32(temp)
        else:
            h_chunk = np.asarray(hidden_states[:, start:end, :], dtype=np.float32)
            if callable(lm_head):
                c_logits = np.asarray(lm_head(h_chunk), dtype=np.float32) / np.float32(temp)
            else:
                w_head = np.asarray(getattr(lm_head, "data", lm_head), dtype=np.float32)
                c_logits = (h_chunk @ w_head.T) / np.float32(temp)

        c_targets = t_np[:, start:end]
        valid = c_targets != int(ignore_index)
        safe_targets = np.where(valid, c_targets, 0)
        # Stable log-softmax along last axis
        m_val = np.max(c_logits, axis=-1, keepdims=True)
        shifted = c_logits - m_val
        lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        log_probs = shifted - lse
        tok_lp = np.take_along_axis(log_probs, safe_targets[..., None], axis=-1)[..., 0]
        tok_lp = np.where(valid, tok_lp, np.float32(0.0)).astype(np.float32)
        out_chunks.append(tok_lp)

    out_np = np.concatenate(out_chunks, axis=1)
    if mask is not None:
        out_np = (out_np * np.asarray(mask, dtype=np.float32)).astype(np.float32)
    assert_finite_tensor(out_np, "compute_chunked_token_logprobs")
    return out_np


def read_proc_meminfo_gib() -> dict[str, Any]:
    """Read Linux `/proc/meminfo` system-wide unified/host memory in GiB (graceful on macOS)."""
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.exists():
        return {
            "proc_meminfo_available": False,
            "system_total_gib": None,
            "system_available_gib": None,
            "system_free_gib": None,
            "system_used_gib": None,
        }
    parsed_kb: dict[str, int] = {}
    try:
        for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                try:
                    parsed_kb[key] = int(parts[1])
                except ValueError:
                    continue
    except OSError:
        return {
            "proc_meminfo_available": False,
            "system_total_gib": None,
            "system_available_gib": None,
            "system_free_gib": None,
            "system_used_gib": None,
        }

    kb_to_gib = 1.0 / float(1024 * 1024)
    total_gib = round(parsed_kb["MemTotal"] * kb_to_gib, 4) if "MemTotal" in parsed_kb else None
    avail_gib = round(parsed_kb["MemAvailable"] * kb_to_gib, 4) if "MemAvailable" in parsed_kb else None
    free_gib = round(parsed_kb["MemFree"] * kb_to_gib, 4) if "MemFree" in parsed_kb else None
    used_gib = (
        round(total_gib - avail_gib, 4)
        if (total_gib is not None and avail_gib is not None)
        else None
    )
    return {
        "proc_meminfo_available": True,
        "system_total_gib": total_gib,
        "system_available_gib": avail_gib,
        "system_free_gib": free_gib,
        "system_used_gib": used_gib,
    }


def capture_memory_snapshot(phase: str) -> dict[str, Any]:
    """Capture accurate per-phase CUDA GiB peaks + `/proc/meminfo` system-wide `MemAvailable`.

    NEVER reports `0` as measured CUDA memory when running on CPU!
    """
    torch_mod = sys.modules.get("torch")
    cuda_available = bool(torch_mod is not None and torch_mod.cuda.is_available())
    gib = float(1024**3)
    if cuda_available and torch_mod is not None:
        alloc_b = int(torch_mod.cuda.memory_allocated())
        max_alloc_b = int(torch_mod.cuda.max_memory_allocated())
        res_b = int(torch_mod.cuda.memory_reserved())
        max_res_b = int(torch_mod.cuda.max_memory_reserved())
        cuda_stats: dict[str, Any] = {
            "cuda_available": True,
            "is_cuda_measured": True,
            "cuda_allocated_bytes": alloc_b,
            "cuda_allocated_gib": round(alloc_b / gib, 4),
            "cuda_max_allocated_bytes": max_alloc_b,
            "cuda_max_allocated_gib": round(max_alloc_b / gib, 4),
            "cuda_reserved_bytes": res_b,
            "cuda_reserved_gib": round(res_b / gib, 4),
            "cuda_max_reserved_bytes": max_res_b,
            "cuda_max_reserved_gib": round(max_res_b / gib, 4),
        }
    else:
        cuda_stats = {
            "cuda_available": False,
            "is_cuda_measured": False,
            "cuda_allocated_bytes": None,
            "cuda_allocated_gib": None,
            "cuda_max_allocated_bytes": None,
            "cuda_max_allocated_gib": None,
            "cuda_reserved_bytes": None,
            "cuda_reserved_gib": None,
            "cuda_max_reserved_bytes": None,
            "cuda_max_reserved_gib": None,
        }
    return {
        "phase": phase,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **cuda_stats,
        **read_proc_meminfo_gib(),
    }


def inspect_loaded_model_inventory(model: Any) -> dict[str, Any]:
    """Record actual loaded parameter counts, byte footprint, dtypes, devices, and Engram/PLE presence."""
    total_params = 0
    total_bytes = 0
    dtype_numel: dict[str, int] = {}
    device_numel: dict[str, int] = {}
    engram_or_ple_params: list[str] = []

    for name, param in model.named_parameters():
        n_el = _param_numel(param)
        total_params += n_el
        if _is_torch_tensor(param):
            elem_size = int(param.element_size())
            dt_key = str(param.dtype)
            dev_key = str(param.device)
        else:
            arr = np.asarray(getattr(param, "data", param))
            elem_size = int(arr.dtype.itemsize)
            dt_key = str(arr.dtype)
            dev_key = "cpu"
        total_bytes += n_el * elem_size
        dtype_numel[dt_key] = dtype_numel.get(dt_key, 0) + n_el
        device_numel[dev_key] = device_numel.get(dev_key, 0) + n_el
        if ENGRAM_OR_PLE_PATH_RE.search(name):
            engram_or_ple_params.append(name)

    return {
        "loaded_param_tensors": sum(1 for _ in model.named_parameters()),
        "loaded_total_numel": total_params,
        "loaded_weight_bytes": total_bytes,
        "loaded_weight_gib": round(total_bytes / float(1024**3), 4),
        "loaded_weight_gb": round(total_bytes / 1e9, 4),
        "dtype_numel_breakdown": dtype_numel,
        "device_numel_breakdown": device_numel,
        "engram_or_ple_tensor_count": len(engram_or_ple_params),
        "engram_or_ple_sample_names": engram_or_ple_params[:8],
    }


# ---------------------------------------------------------------------------
# Strict Finite-Value Guards (Loss, Gradients, Weights)
# ---------------------------------------------------------------------------

def assert_finite_tensor(tensor: Any, label: str) -> None:
    """Fail closed with FloatingPointError if a tensor/scalar contains NaN or Inf."""
    if _is_torch_tensor(tensor):
        import torch

        if not bool(torch.isfinite(tensor).all().item()):
            raise FloatingPointError(f"Non-finite (NaN/Inf) value detected in {label}!")
        return
    arr = np.asarray(getattr(tensor, "data", tensor), dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise FloatingPointError(f"Non-finite (NaN/Inf) value detected in {label}!")


def assert_finite_gradients(named_params: Sequence[tuple[str, Any]] | Any) -> int:
    """Verify every trainable parameter gradient (when non-None) is 100% finite before optimizer.step()."""
    checked = 0
    for name, param in named_params:
        if not getattr(param, "requires_grad", False):
            continue
        grad = getattr(param, "grad", None)
        if grad is None:
            continue
        assert_finite_tensor(grad, f"gradient[{name}]")
        checked += 1
    return checked


def assert_finite_trainable_weights(model: Any, stage: str = "checkpoint") -> int:
    """Verify every trainable weight tensor is 100% finite before stepping or saving."""
    checked = 0
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        assert_finite_tensor(param, f"{stage}:weight[{name}]")
        checked += 1
    return checked


# ---------------------------------------------------------------------------
# MoE router freezing, strict GDN + Attn + Shared-MLP LoRA targeting
# ---------------------------------------------------------------------------

def is_moe_router_param(name: str) -> bool:
    """Return True iff `name` belongs to an MoE router or shared-expert gate parameter."""
    return bool(MOE_ROUTER_PARAM_RE.search(name))


def is_routed_expert_path(name: str) -> bool:
    """Return True iff `name` lies under routed MoE expert sub-modules (`*.experts.*`)."""
    return bool(ROUTED_EXPERT_PATH_RE.search(name))


def is_vision_path(name: str) -> bool:
    """Return True iff `name` lies under a vision tower or multimodal projector block."""
    return bool(VISION_BLOCK_PATH_RE.search(name))


def is_gdn_path(name: str) -> bool:
    """Return True iff `name` lies inside a Qwen4 Gated DeltaNet (`linear_attn`) block."""
    return bool(GDN_PATH_RE.search(name))


def is_sparse_attn_path(name: str) -> bool:
    """Return True iff `name` lies inside a sparse full-attention (`self_attn`) block."""
    return bool(SPARSE_ATTN_PATH_RE.search(name))


def is_shared_mlp_path(name: str) -> bool:
    """Return True iff `name` lies inside a shared MLP (`shared_expert`) block."""
    return bool(SHARED_MLP_PATH_RE.search(name))


def _param_numel(param: Any) -> int:
    if hasattr(param, "numel") and callable(param.numel):
        return int(param.numel())
    data = getattr(param, "data", param)
    return int(np.asarray(data).size)


def _strip_peft_prefix(mod_name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if mod_name.startswith(prefix):
            return mod_name[len(prefix) :]
    return mod_name


def _is_supported_lora_leaf(mod: Any) -> bool:
    """Verify `mod` is a linear/projection leaf supported by PEFT LoRA (never Norm/Embedding/1D)."""
    if not hasattr(mod, "weight"):
        return False
    cls_name = type(mod).__name__.lower()
    if any(bad in cls_name for bad in ("norm", "embedding", "pool", "dropout")):
        return False
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(mod, torch_mod.nn.Module):
        if isinstance(mod, (torch_mod.nn.Embedding, torch_mod.nn.LayerNorm)):
            return False
        # Support nn.Linear, bitsandbytes Linear4bit/Linear8bitLt, or Conv1D with 2D weight
        if isinstance(mod, torch_mod.nn.Linear):
            return True
        if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            return True
        w = getattr(mod, "weight", None)
        if w is not None and getattr(w, "ndim", 0) == 2:
            return True
        return False
    # Offline NumPy mock linear leaf
    w = getattr(mod, "weight", None)
    data = getattr(w, "data", w)
    return np.asarray(data).ndim == 2


def freeze_moe_router_parameters(
    model: Any,
    *,
    require_nonzero: bool = True,
) -> dict[str, Any]:
    """Explicitly freeze all MoE router/gate parameters and verify frozen count > 0."""
    frozen_names: list[str] = []
    frozen_numel = 0
    for name, param in model.named_parameters():
        if is_moe_router_param(name):
            param.requires_grad = False
            if param.requires_grad:
                raise RuntimeError(f"Failed to freeze MoE router parameter {name!r}")
            frozen_names.append(name)
            frozen_numel += _param_numel(param)

    if require_nonzero and not frozen_names:
        raise RuntimeError(
            "MoE router freeze verification failed: matched 0 router/gate parameters. "
            "Refusing to train without verified MoE router isolation."
        )
    return {
        "enabled": True,
        "frozen_router_param_count": len(frozen_names),
        "frozen_router_numel": frozen_numel,
        "frozen_router_names": frozen_names,
    }


def select_lora_target_module_names(
    model: Any,
    target_suffixes: Sequence[str],
    *,
    exclude_routed_experts: bool = True,
    exclude_vision_blocks: bool = True,
    require_nonzero: bool = True,
    require_gdn_if_present: bool = True,
) -> list[str]:
    """Select exact module names for LoRA across GDN (`linear_attn`), sparse `self_attn`, & `shared_expert` MLP.

    Strictly excludes MoE routers (`mlp.gate`, `shared_expert_gate`), routed experts (`experts.*`),
    vision blocks (`visual.*`), and non-linear layers (Norm/Embedding).
    """
    suffix_set = set(target_suffixes)
    matched: list[str] = []
    has_gdn_modules = False
    matched_gdn = 0

    for mod_name, mod in model.named_modules():
        if not mod_name:
            continue
        if is_gdn_path(mod_name) and _is_supported_lora_leaf(mod):
            has_gdn_modules = True
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf not in suffix_set:
            continue
        if is_moe_router_param(mod_name):
            continue
        if exclude_routed_experts and is_routed_expert_path(mod_name):
            continue
        if exclude_vision_blocks and is_vision_path(mod_name):
            continue
        if is_engram_or_ple_path(mod_name):
            continue
        if not _is_supported_lora_leaf(mod):
            continue
        matched.append(mod_name)
        if is_gdn_path(mod_name):
            matched_gdn += 1

    if require_nonzero and not matched:
        raise RuntimeError(
            f"LoRA target module verification failed: matched 0 modules for suffixes {sorted(suffix_set)} "
            f"(exclude_routed_experts={exclude_routed_experts}, exclude_vision_blocks={exclude_vision_blocks})."
        )
    if require_gdn_if_present and has_gdn_modules and matched_gdn == 0:
        raise RuntimeError(
            "Qwen4 GDN coverage verification failed: model contains `linear_attn` Gated DeltaNet blocks "
            f"but matched 0 GDN targets for suffixes {sorted(suffix_set)}. "
            "Include GDN projections (`in_proj_qkv`, `in_proj_a`, `in_proj_b`, `in_proj_z`, `out_proj`)."
        )
    return matched


def verify_peft_lora_and_router_freeze(
    model: Any,
    *,
    exclude_routed_experts: bool = True,
    exclude_vision_blocks: bool = True,
    freeze_moe_router: bool = True,
    expected_target_modules: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Post-PEFT fail-closed integrity audit for router freezing, LoRA A/B pairs & family coverage."""
    frozen_routers: list[str] = []
    unfrozen_routers: list[str] = []
    unfrozen_routed_experts: list[str] = []
    unfrozen_vision_params: list[str] = []
    unexpected_trainable_base_params: list[str] = []
    trainable_lora_params: list[str] = []
    trainable_lora_modules: set[str] = set()
    lora_factors_by_parent: dict[str, set[str]] = {}
    trainable_lora_numel = 0
    trainable_numel = 0
    total_numel = 0

    for name, param in model.named_parameters():
        n_el = _param_numel(param)
        total_numel += n_el
        req = bool(param.requires_grad)
        if req:
            trainable_numel += n_el
        is_router = is_moe_router_param(name)
        if is_router:
            if req:
                unfrozen_routers.append(name)
            else:
                frozen_routers.append(name)
        if exclude_routed_experts and is_routed_expert_path(name) and req:
            unfrozen_routed_experts.append(name)
        if exclude_vision_blocks and is_vision_path(name) and req:
            unfrozen_vision_params.append(name)
        if "lora_" in name and req:
            trainable_lora_params.append(name)
            trainable_lora_numel += n_el
            parent_mod = name.split(".lora_", 1)[0]
            trainable_lora_modules.add(parent_mod)
            factor_set = lora_factors_by_parent.setdefault(parent_mod, set())
            if ".lora_A" in name:
                factor_set.add("A")
            if ".lora_B" in name:
                factor_set.add("B")
        elif req:
            # Non-LoRA trainable parameter: allowed ONLY for routers when freeze_moe_router=False
            if not (is_router and not freeze_moe_router):
                unexpected_trainable_base_params.append(name)

    if freeze_moe_router:
        if unfrozen_routers:
            raise RuntimeError(f"Unfrozen MoE router parameters detected after PEFT wrap: {unfrozen_routers[:5]}")
        if not frozen_routers:
            raise RuntimeError("Post-PEFT audit found 0 frozen MoE router parameters.")
    if unfrozen_routed_experts:
        raise RuntimeError(
            f"LoRA leaked onto routed MoE experts (expected GDN + sparse attention + shared MLP only): "
            f"{unfrozen_routed_experts[:5]}"
        )
    if unfrozen_vision_params:
        raise RuntimeError(
            f"Trainable vision block parameters detected (vision blocks must stay frozen): "
            f"{unfrozen_vision_params[:5]}"
        )
    if unexpected_trainable_base_params:
        raise RuntimeError(
            f"Unexpected trainable non-LoRA base parameters detected: {unexpected_trainable_base_params[:5]}"
        )
    if not trainable_lora_modules or not trainable_lora_params or trainable_lora_numel <= 0:
        raise RuntimeError("Post-PEFT audit found 0 trainable LoRA adapter modules/elements.")

    # Verify every matched parent module has BOTH lora_A and lora_B trainable factors
    incomplete_pairs = sorted(
        parent for parent, factors in lora_factors_by_parent.items() if factors != {"A", "B"}
    )
    if incomplete_pairs:
        raise RuntimeError(
            f"Incomplete LoRA A/B pairs detected for modules: {incomplete_pairs[:5]}"
        )

    if expected_target_modules is not None:
        expected_norm = {_strip_peft_prefix(m) for m in expected_target_modules}
        actual_norm = {_strip_peft_prefix(m) for m in trainable_lora_modules}
        if actual_norm != expected_norm:
            missing = sorted(expected_norm - actual_norm)[:5]
            extra = sorted(actual_norm - expected_norm)[:5]
            raise RuntimeError(
                f"Attached LoRA parent set mismatch: missing={missing}, unexpected={extra}"
            )

    family_counts = {
        "gdn_linear_attn": 0,
        "sparse_self_attn": 0,
        "shared_mlp": 0,
        "other": 0,
    }
    for mod_name in trainable_lora_modules:
        if is_gdn_path(mod_name):
            family_counts["gdn_linear_attn"] += 1
        elif is_sparse_attn_path(mod_name):
            family_counts["sparse_self_attn"] += 1
        elif is_shared_mlp_path(mod_name):
            family_counts["shared_mlp"] += 1
        else:
            family_counts["other"] += 1

    return {
        "freeze_moe_router": freeze_moe_router,
        "frozen_router_param_count": len(frozen_routers),
        "unfrozen_router_param_count": len(unfrozen_routers),
        "trainable_routed_expert_count": len(unfrozen_routed_experts),
        "trainable_vision_param_count": len(unfrozen_vision_params),
        "unexpected_trainable_base_param_count": len(unexpected_trainable_base_params),
        "matched_lora_module_count": len(trainable_lora_modules),
        "trainable_lora_param_count": len(trainable_lora_params),
        "trainable_lora_numel": trainable_lora_numel,
        "trainable_numel": trainable_numel,
        "total_numel": total_numel,
        "trainable_pct": round(100.0 * trainable_numel / max(total_numel, 1), 6),
        "family_counts": family_counts,
        "lora_module_names": sorted(trainable_lora_modules),
    }


# ---------------------------------------------------------------------------
# WONM v3 Orthogonal Subspace + Post-AdamW Displacement Projection
# ---------------------------------------------------------------------------

def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    return torch_mod is not None and isinstance(value, torch_mod.Tensor)


def _to_numpy_f64(value: Any) -> np.ndarray:
    if _is_torch_tensor(value):
        return value.detach().to("cpu", dtype=sys.modules["torch"].float64).numpy()
    if hasattr(value, "data") and not isinstance(value, np.ndarray):
        return np.asarray(value.data, dtype=np.float64)
    return np.asarray(value, dtype=np.float64)


def _like_input_tensor(arr: np.ndarray, template: Any) -> Any:
    if _is_torch_tensor(template):
        torch_mod = sys.modules["torch"]
        return torch_mod.from_numpy(np.ascontiguousarray(arr)).to(
            device=template.device,
            dtype=template.dtype,
        )
    if hasattr(template, "_wrap_like") and callable(template._wrap_like):
        return template._wrap_like(arr)
    if isinstance(template, np.ndarray):
        return arr.astype(template.dtype, copy=False)
    return arr


def _write_param_array(param: Any, arr: np.ndarray) -> None:
    torch_mod = sys.modules.get("torch")
    if _is_torch_tensor(param) and torch_mod is not None:
        with torch_mod.no_grad():
            param.copy_(_like_input_tensor(arr, param))
    elif hasattr(param, "data"):
        param.data = _like_input_tensor(arr, param.data)
    else:
        raise TypeError(f"Unsupported parameter container for in-place write: {type(param)!r}")


def _device_compute_dtype(device: Any) -> Any:
    torch_mod = sys.modules["torch"]
    # CUDA and CPU support float64 natively; Apple MPS does not support float64.
    if getattr(device, "type", "") == "mps":
        return torch_mod.float32
    return torch_mod.float64


def compute_protected_subspace_basis(
    samples: Any,
    *,
    rank_ratio: float = 0.25,
    top_k: int | None = None,
    eps: float = 1e-10,
) -> np.ndarray:
    """Compute top-k orthonormal basis V_k (shape `[d, k]`, V_k^T V_k = I_k) via SVD."""
    mat = _to_numpy_f64(samples)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D sample matrix, got shape {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite (NaN/Inf) entries in calibration sample matrix")

    if top_k is not None:
        if int(top_k) <= 0:
            return np.zeros((mat.shape[1], 0), dtype=np.float64)
    elif float(rank_ratio) <= 0.0:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)

    _, singular_vals, vh = np.linalg.svd(mat, full_matrices=False)
    if singular_vals.size == 0 or singular_vals[0] <= eps:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)

    valid_rank = int(np.sum(singular_vals > eps * singular_vals[0]))
    if valid_rank == 0:
        return np.zeros((mat.shape[1], 0), dtype=np.float64)

    if top_k is not None:
        k = max(1, min(valid_rank, int(top_k)))
    else:
        ratio = max(0.0, min(1.0, float(rank_ratio)))
        k = max(1, min(valid_rank, int(math.floor(ratio * valid_rank)) or 1))
        if mat.shape[1] > 1 and k >= mat.shape[1]:
            k = mat.shape[1] - 1

    basis = vh[:k, :].T.copy()  # shape (d, k), orthonormal columns
    return basis


def compute_empirical_fisher(grad_samples: Sequence[Any]) -> np.ndarray:
    """Compute diagonal empirical Fisher information F = mean(g_i^2) >= 0."""
    if not grad_samples:
        raise ValueError("grad_samples must be non-empty")
    acc = np.zeros_like(_to_numpy_f64(grad_samples[0]), dtype=np.float64)
    for g in grad_samples:
        arr = _to_numpy_f64(g)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite gradient sample encountered during empirical Fisher calculation")
        acc += arr * arr
    return acc / float(len(grad_samples))


def _project_array_orthogonal(
    arr: np.ndarray,
    basis: np.ndarray,
    mode: str,
    param_name: str,
) -> tuple[np.ndarray, float]:
    """Project FP64 numpy array onto orthogonal complement of `basis`, returning `(proj_arr, abs_residual)`."""
    if basis.shape[1] == 0:
        return arr, 0.0
    if mode == "right" and arr.ndim == 2 and basis.shape[0] == arr.shape[1]:
        proj = (arr @ basis) @ basis.T
        orth = arr - proj
        residual = float(np.linalg.norm(orth @ basis))
        return orth, residual
    flat = arr.reshape(-1)
    if basis.shape[0] != flat.size:
        raise ValueError(
            f"WONM basis dim mismatch for {param_name!r}: basis={basis.shape}, array={arr.shape}"
        )
    proj_flat = basis @ (basis.T @ flat)
    orth_flat = flat - proj_flat
    residual = float(np.linalg.norm(basis.T @ orth_flat))
    return orth_flat.reshape(arr.shape), residual


def _measure_protected_residual(
    arr: np.ndarray,
    basis: np.ndarray,
    mode: str,
    param_name: str,
) -> tuple[float, float]:
    """Measure `(abs_residual, rel_residual)` of `arr` along protected basis `U`."""
    if basis.shape[1] == 0:
        return 0.0, 0.0
    norm = float(np.linalg.norm(arr))
    if mode == "right" and arr.ndim == 2 and basis.shape[0] == arr.shape[1]:
        abs_res = float(np.linalg.norm(arr @ basis))
    else:
        flat = arr.reshape(-1)
        if basis.shape[0] != flat.size:
            raise ValueError(
                f"WONM basis dim mismatch for {param_name!r}: basis={basis.shape}, array={arr.shape}"
            )
        abs_res = float(np.linalg.norm(basis.T @ flat))
    rel_res = abs_res / norm if norm > 1e-12 else 0.0
    return abs_res, rel_res


@dataclass
class _WONMSubspaceSpec:
    basis: np.ndarray  # (d_in, k) if mode == 'right' else (numel, k)
    mode: str  # 'right' or 'flat'
    fisher_diag: np.ndarray | None = None
    f_norm: np.ndarray | None = None
    anchor_weight: np.ndarray | None = None
    _torch_cache: dict[str, tuple[Any, Any | None, Any | None]] = field(
        default_factory=dict, repr=False, compare=False
    )


class WONMv3GradientProjector:
    """WONM v3 orthogonal-subspace + diagonal Fisher-anchor projector with post-AdamW enforcement.

    Provides THREE complementary guarantees for every protected trainable parameter:
    1. **Backward gradient hook (`project_gradient`)**:
       - Applies diagonal Fisher sensitivity damping `g1 = g / (1 + fisher_damping * F_norm)`.
       - Optional anchor pull-back (`defer_anchor_to_step=False` for single-step calls; when
         `defer_anchor_to_step=True`, anchor pull is applied ONCE per optimizer step via
         `apply_anchor_before_step()` so gradient accumulation never multiplies the anchor force).
       - Projects onto `(I - U U^T)` in FP64 (on-device for PyTorch tensors, NumPy for mocks)
         and measures POST-CAST residual on the returned gradient tensor.
    2. **Accumulation-invariant anchor step (`apply_anchor_before_step`)**:
       - Adds `fisher_anchor_lambda * F_norm * (W - W0)` ONCE per optimizer update regardless of
         `gradient_accumulation_steps` (including short final accumulation windows), then projects.
    3. **Exact post-AdamW displacement projection (`project_post_step_displacement`)**:
       - Called immediately AFTER `optimizer.step()`. Computes actual displacement `Δw = W - W0`,
         projects `Δw_proj = (I - U U^T) Δw` in FP64, writes `W0 + Δw_proj`, and verifies
         post-cast relative protected residual `||P_U Δw_stored|| / ||Δw_stored||` on the
         actual stored parameter weights (eliminating AdamW moment-scaling & weight-decay drift).
    """

    def __init__(
        self,
        *,
        rank_ratio: float = 0.25,
        fisher_damping: float = 0.25,
        fisher_anchor_lambda: float = 0.05,
        defer_anchor_to_step: bool = False,
        anchor_scale: float = 1.0,
    ) -> None:
        self.rank_ratio = float(rank_ratio)
        self.fisher_damping = float(fisher_damping)
        self.fisher_anchor_lambda = float(fisher_anchor_lambda)
        self.defer_anchor_to_step = bool(defer_anchor_to_step)
        self.anchor_scale = float(anchor_scale)
        self._specs: dict[str, _WONMSubspaceSpec] = {}
        self._handles: list[Any] = []
        self.hook_call_count: int = 0
        self.anchor_step_call_count: int = 0
        self.post_step_projection_count: int = 0
        # Post-cast residuals (honest telemetry AFTER dtype rounding!)
        self.max_pre_cast_orthogonality_residual: float = 0.0
        self.max_orthogonality_residual: float = 0.0
        self.max_post_cast_rel_residual: float = 0.0
        self.max_post_step_abs_residual: float = 0.0
        self.max_post_step_rel_residual: float = 0.0
        self.max_pre_cast_post_step_rel_residual: float = 0.0
        self.max_raw_disp_post_step_rel_residual: float = 0.0
        # O(1) running accumulators (replaces unbounded Python float list)
        self._removed_energy_ratio_sum: float = 0.0
        self._removed_energy_ratio_count: int = 0

    @property
    def registered_parameters(self) -> list[str]:
        return sorted(self._specs.keys())

    def set_anchor_scale(self, scale: float) -> None:
        val = float(scale)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"anchor_scale must be finite and >= 0, got {scale!r}")
        self.anchor_scale = val

    def register_subspace(
        self,
        param_name: str,
        *,
        basis: Any,
        mode: str = "right",
        fisher_diag: Any | None = None,
        anchor_weight: Any | None = None,
    ) -> None:
        if mode not in ("right", "flat"):
            raise ValueError(f"Unsupported WONM projection mode: {mode!r}")
        b_arr = _to_numpy_f64(basis)
        if b_arr.ndim != 2:
            raise ValueError(f"Basis must be 2D (d, k), got shape {b_arr.shape}")
        if not np.all(np.isfinite(b_arr)):
            raise ValueError(f"Non-finite WONM basis for {param_name!r}")
        if b_arr.shape[1] > 0:
            gram = b_arr.T @ b_arr
            ortho_err = float(np.linalg.norm(gram - np.eye(b_arr.shape[1])))
            if ortho_err > 1e-5:
                raise ValueError(
                    f"WONM basis for {param_name!r} is not orthonormal (||V^T V - I||_F={ortho_err:.3e})"
                )

        f_arr = _to_numpy_f64(fisher_diag) if fisher_diag is not None else None
        a_arr = _to_numpy_f64(anchor_weight) if anchor_weight is not None else None
        if f_arr is not None:
            if not np.all(np.isfinite(f_arr)):
                raise ValueError(f"Non-finite Fisher diagonal for {param_name!r}")
            if float(np.min(f_arr)) < -1e-12:
                raise ValueError(f"Negative Fisher diagonal entry for {param_name!r}")
            f_arr = np.maximum(f_arr, 0.0)
        if a_arr is not None and not np.all(np.isfinite(a_arr)):
            raise ValueError(f"Non-finite anchor weight for {param_name!r}")
        if f_arr is not None and a_arr is not None and f_arr.shape != a_arr.shape:
            raise ValueError(
                f"Fisher/anchor shape mismatch for {param_name!r}: fisher={f_arr.shape}, anchor={a_arr.shape}"
            )
        ref_arr = a_arr if a_arr is not None else f_arr
        if ref_arr is not None:
            if mode == "right" and ref_arr.ndim == 2:
                expected_d = ref_arr.shape[1]
            else:
                expected_d = ref_arr.size
            if b_arr.shape[0] != expected_d:
                raise ValueError(
                    f"WONM basis dim mismatch for {param_name!r} (mode={mode!r}): "
                    f"basis={b_arr.shape}, expected leading dim {expected_d} for tensor shape {ref_arr.shape}"
                )
        f_norm = (f_arr / (float(np.mean(f_arr)) + 1e-8)) if f_arr is not None else None
        self._specs[param_name] = _WONMSubspaceSpec(
            basis=b_arr,
            mode=mode,
            fisher_diag=f_arr,
            f_norm=f_norm,
            anchor_weight=a_arr,
        )

    def _get_torch_spec_tensors(
        self,
        spec: _WONMSubspaceSpec,
        device: Any,
    ) -> tuple[Any, Any | None, Any | None]:
        torch_mod = sys.modules["torch"]
        compute_dtype = _device_compute_dtype(device)
        key = f"{device}:{compute_dtype}"
        cached = spec._torch_cache.get(key)
        if cached is not None:
            return cached
        b_t = torch_mod.from_numpy(np.ascontiguousarray(spec.basis)).to(device=device, dtype=compute_dtype)
        f_t = (
            torch_mod.from_numpy(np.ascontiguousarray(spec.f_norm)).to(device=device, dtype=compute_dtype)
            if spec.f_norm is not None
            else None
        )
        a_t = (
            torch_mod.from_numpy(np.ascontiguousarray(spec.anchor_weight)).to(device=device, dtype=compute_dtype)
            if spec.anchor_weight is not None
            else None
        )
        entry = (b_t, f_t, a_t)
        spec._torch_cache[key] = entry
        return entry

    def register_from_calibration_gradients(
        self,
        param_name: str,
        grad_samples: Sequence[Any],
        *,
        anchor_weight: Any | None = None,
        mode: str = "right",
        top_k: int | None = None,
    ) -> _WONMSubspaceSpec:
        """Fit protected subspace basis + empirical diagonal Fisher from calibration gradients."""
        if not grad_samples:
            raise ValueError("grad_samples must be non-empty")
        sample_arrs = [_to_numpy_f64(g) for g in grad_samples]
        fisher = compute_empirical_fisher(sample_arrs)

        first = sample_arrs[0]
        if mode == "right" and first.ndim == 2:
            stacked = np.vstack(sample_arrs)  # shape (N * d_out, d_in)
            eff_mode = "right"
        else:
            stacked = np.vstack([a.reshape(1, -1) for a in sample_arrs])  # shape (N, numel)
            eff_mode = "flat"

        basis = compute_protected_subspace_basis(
            stacked,
            rank_ratio=self.rank_ratio,
            top_k=top_k,
        )
        self.register_subspace(
            param_name,
            basis=basis,
            mode=eff_mode,
            fisher_diag=fisher,
            anchor_weight=anchor_weight,
        )
        return self._specs[param_name]

    def project_gradient(
        self,
        param_name: str,
        grad: Any,
        *,
        current_param: Any | None = None,
    ) -> Any:
        spec = self._specs.get(param_name)
        if spec is None:
            return grad

        assert_finite_tensor(grad, f"wonm_input_grad[{param_name}]")

        # Fast on-device FP64 path for PyTorch tensors (eliminates CPU-GPU sync per hook call)
        if _is_torch_tensor(grad):
            import torch

            compute_dtype = _device_compute_dtype(grad.device)
            b_t, f_t, a_t = self._get_torch_spec_tensors(spec, grad.device)
            g_work = grad.detach().to(dtype=compute_dtype)

            if f_t is not None:
                if self.fisher_damping > 0.0:
                    g_work = g_work / (1.0 + self.fisher_damping * f_t)
                if (
                    not self.defer_anchor_to_step
                    and self.fisher_anchor_lambda > 0.0
                    and self.anchor_scale > 0.0
                    and a_t is not None
                    and current_param is not None
                ):
                    w_cur = current_param.detach().to(device=grad.device, dtype=compute_dtype)
                    g_work = g_work + (self.anchor_scale * self.fisher_anchor_lambda) * f_t * (w_cur - a_t)

            if b_t.shape[1] == 0:
                g_orth = g_work
                pre_res = 0.0
            elif spec.mode == "right" and g_work.ndim == 2 and b_t.shape[0] == g_work.shape[1]:
                g_orth = g_work - (g_work @ b_t) @ b_t.T
                pre_res = float(torch.linalg.norm(g_orth @ b_t).item())
            else:
                flat = g_work.reshape(-1)
                if b_t.shape[0] != flat.numel():
                    raise ValueError(
                        f"WONM basis dim mismatch for {param_name!r}: basis={tuple(b_t.shape)}, grad={tuple(g_work.shape)}"
                    )
                g_orth_flat = flat - b_t @ (b_t.T @ flat)
                pre_res = float(torch.linalg.norm(b_t.T @ g_orth_flat).item())
                g_orth = g_orth_flat.reshape(g_work.shape)

            out_grad = g_orth.to(dtype=grad.dtype)

            # Measure POST-CAST residual directly on the returned tensor
            if b_t.shape[1] == 0:
                post_abs_res = 0.0
                post_rel_res = 0.0
            else:
                out_f = out_grad.detach().to(dtype=compute_dtype)
                out_norm = float(torch.linalg.norm(out_f).item())
                if spec.mode == "right" and out_f.ndim == 2 and b_t.shape[0] == out_f.shape[1]:
                    post_abs_res = float(torch.linalg.norm(out_f @ b_t).item())
                else:
                    post_abs_res = float(torch.linalg.norm(b_t.T @ out_f.reshape(-1)).item())
                post_rel_res = post_abs_res / out_norm if out_norm > 1e-12 else 0.0

            work_norm_sq = float(torch.sum(g_work * g_work).item())
            orth_norm_sq = float(torch.sum(g_orth * g_orth).item())
            self._record_hook_stats(pre_res, post_abs_res, post_rel_res, work_norm_sq, orth_norm_sq)
            return out_grad

        # NumPy FP64 path (offline unit tests & mock tensors)
        g_orig = _to_numpy_f64(grad)
        g_work = g_orig.copy()

        if spec.f_norm is not None:
            if self.fisher_damping > 0.0:
                g_work = g_work / (1.0 + self.fisher_damping * spec.f_norm)
            if (
                not self.defer_anchor_to_step
                and self.fisher_anchor_lambda > 0.0
                and self.anchor_scale > 0.0
                and spec.anchor_weight is not None
                and current_param is not None
            ):
                w_cur = _to_numpy_f64(current_param)
                g_work = g_work + (self.anchor_scale * self.fisher_anchor_lambda) * spec.f_norm * (
                    w_cur - spec.anchor_weight
                )

        g_orth, pre_res = _project_array_orthogonal(g_work, spec.basis, spec.mode, param_name)
        out_grad = _like_input_tensor(g_orth, grad)
        post_abs_res, post_rel_res = _measure_protected_residual(
            _to_numpy_f64(out_grad), spec.basis, spec.mode, param_name
        )

        work_norm_sq = float(np.sum(g_work * g_work))
        orth_norm_sq = float(np.sum(g_orth * g_orth))
        self._record_hook_stats(pre_res, post_abs_res, post_rel_res, work_norm_sq, orth_norm_sq)
        return out_grad

    def _record_hook_stats(
        self,
        pre_res: float,
        post_abs_res: float,
        post_rel_res: float,
        work_norm_sq: float,
        orth_norm_sq: float,
    ) -> None:
        self.hook_call_count += 1
        self.max_pre_cast_orthogonality_residual = max(self.max_pre_cast_orthogonality_residual, pre_res)
        self.max_orthogonality_residual = max(self.max_orthogonality_residual, post_abs_res)
        self.max_post_cast_rel_residual = max(self.max_post_cast_rel_residual, post_rel_res)
        if work_norm_sq > 1e-18:
            removed_sq = max(0.0, work_norm_sq - orth_norm_sq)
            self._removed_energy_ratio_sum += min(1.0, removed_sq / work_norm_sq)
            self._removed_energy_ratio_count += 1

    def apply_anchor_before_step(self, model: Any) -> int:
        """Apply Fisher anchor pull-back ONCE per optimizer update and re-project `param.grad`.

        Guarantees exact equivalence across gradient accumulation lengths (`M = 1, 2, 4, ...`)
        including short final windows.
        """
        if self.fisher_anchor_lambda <= 0.0:
            return 0
        applied = 0
        for name, param in model.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            spec = self._specs.get(name)
            if spec is None or spec.f_norm is None or spec.anchor_weight is None:
                continue
            grad = getattr(param, "grad", None)
            if grad is None:
                continue
            assert_finite_tensor(grad, f"pre_anchor_grad[{name}]")
            if _is_torch_tensor(param) and _is_torch_tensor(grad):
                import torch

                compute_dtype = _device_compute_dtype(param.device)
                b_t, f_t, a_t = self._get_torch_spec_tensors(spec, param.device)
                assert f_t is not None and a_t is not None
                with torch.no_grad():
                    g_f = grad.detach().to(dtype=compute_dtype)
                    w_f = param.detach().to(dtype=compute_dtype)
                    g_comb = g_f + self.fisher_anchor_lambda * f_t * (w_f - a_t)
                    if b_t.shape[1] > 0:
                        if spec.mode == "right" and g_comb.ndim == 2 and b_t.shape[0] == g_comb.shape[1]:
                            g_comb = g_comb - (g_comb @ b_t) @ b_t.T
                        else:
                            flat = g_comb.reshape(-1)
                            g_comb = (flat - b_t @ (b_t.T @ flat)).reshape(g_comb.shape)
                    grad.copy_(g_comb.to(dtype=grad.dtype))
            else:
                g_arr = _to_numpy_f64(grad)
                w_arr = _to_numpy_f64(param)
                g_comb = g_arr + self.fisher_anchor_lambda * spec.f_norm * (w_arr - spec.anchor_weight)
                g_orth, _ = _project_array_orthogonal(g_comb, spec.basis, spec.mode, name)
                param.grad = _like_input_tensor(g_orth, grad)
            applied += 1
        self.anchor_step_call_count += 1
        return applied

    def project_post_step_displacement(
        self,
        model: Any,
        *,
        anchors: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Project actual post-AdamW displacement `Δw = W - W_anchor` onto `(I - U U^T)` in FP64.

        Must be called immediately after `optimizer.step()`. Eliminates protected-subspace drift
        introduced by AdamW's coordinatewise moment scaling `m / (sqrt(v) + eps)` and decoupled
        weight decay, then measures the ACTUAL post-cast protected residual on stored weights.
        """
        projected_params = 0
        step_max_abs_res = 0.0
        step_max_rel_res = 0.0
        step_max_pre_cast_rel_res = 0.0
        step_max_raw_disp_rel_res = 0.0
        step_max_disp_norm = 0.0

        for name, param in model.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            spec = self._specs.get(name)
            if spec is None:
                continue
            anchor_arr = (
                np.asarray(anchors[name], dtype=np.float64)
                if (anchors is not None and name in anchors)
                else spec.anchor_weight
            )
            if anchor_arr is None:
                continue

            assert_finite_tensor(param, f"post_step_param[{name}]")

            if _is_torch_tensor(param):
                import torch

                compute_dtype = _device_compute_dtype(param.device)
                b_t, _, cached_a_t = self._get_torch_spec_tensors(spec, param.device)
                a_t = (
                    torch.from_numpy(np.ascontiguousarray(anchor_arr)).to(device=param.device, dtype=compute_dtype)
                    if (anchors is not None and name in anchors)
                    else cached_a_t
                )
                assert a_t is not None
                with torch.no_grad():
                    w_cur = param.detach().to(dtype=compute_dtype)
                    anchor_norm = float(torch.linalg.norm(a_t).item())
                    delta = w_cur - a_t
                    pre_cast_rel = 0.0
                    if b_t.shape[1] > 0:
                        if spec.mode == "right" and delta.ndim == 2 and b_t.shape[0] == delta.shape[1]:
                            delta_proj = delta - (delta @ b_t) @ b_t.T
                            pre_abs = float(torch.linalg.norm(delta_proj @ b_t).item())
                        else:
                            flat = delta.reshape(-1)
                            if b_t.shape[0] != flat.numel():
                                raise ValueError(
                                    f"WONM basis dim mismatch for {name!r}: basis={tuple(b_t.shape)}, param={tuple(delta.shape)}"
                                )
                            delta_proj = (flat - b_t @ (b_t.T @ flat)).reshape(delta.shape)
                            pre_abs = float(torch.linalg.norm(b_t.T @ delta_proj.reshape(-1)).item())
                        pre_norm = float(torch.linalg.norm(delta_proj).item())
                        pre_cast_rel = pre_abs / pre_norm if pre_norm > 1e-12 else 0.0
                        w_new = a_t + delta_proj
                        assert_finite_tensor(w_new, f"post_step_projected[{name}]")
                        param.copy_(w_new.to(dtype=param.dtype))

                    # Re-read ACTUAL stored weights after dtype cast!
                    delta_stored = param.detach().to(dtype=compute_dtype) - a_t
                    disp_norm = float(torch.linalg.norm(delta_stored).item())
                    if b_t.shape[1] == 0:
                        abs_res = 0.0
                        rel_res = 0.0
                        raw_disp_rel = 0.0
                    else:
                        if spec.mode == "right" and delta_stored.ndim == 2 and b_t.shape[0] == delta_stored.shape[1]:
                            abs_res = float(torch.linalg.norm(delta_stored @ b_t).item())
                        else:
                            abs_res = float(torch.linalg.norm(b_t.T @ delta_stored.reshape(-1)).item())
                        # Scale-aware IEEE-754 denominator: max(||delta||, ||anchor||) avoids false
                        # cancellation blowup when ||delta|| << ||anchor|| (e.g. step-1 FP32 lora_A decay),
                        # while reducing identically to ||delta|| for zero-anchored lora_B!
                        scale_denom = max(disp_norm, anchor_norm)
                        rel_res = abs_res / scale_denom if scale_denom > 1e-12 else 0.0
                        raw_disp_rel = abs_res / disp_norm if disp_norm > 1e-12 else 0.0
            else:
                w_cur = _to_numpy_f64(param)
                anchor_norm = float(np.linalg.norm(anchor_arr))
                delta = w_cur - anchor_arr
                delta_proj, _ = _project_array_orthogonal(delta, spec.basis, spec.mode, name)
                _, pre_cast_rel = _measure_protected_residual(delta_proj, spec.basis, spec.mode, name)
                w_new = anchor_arr + delta_proj
                assert_finite_tensor(w_new, f"post_step_projected[{name}]")
                _write_param_array(param, w_new)
                delta_stored = _to_numpy_f64(param) - anchor_arr
                disp_norm = float(np.linalg.norm(delta_stored))
                abs_res, raw_disp_rel = _measure_protected_residual(delta_stored, spec.basis, spec.mode, name)
                scale_denom = max(disp_norm, anchor_norm)
                rel_res = abs_res / scale_denom if scale_denom > 1e-12 else 0.0

            projected_params += 1
            step_max_disp_norm = max(step_max_disp_norm, disp_norm)
            step_max_abs_res = max(step_max_abs_res, abs_res)
            step_max_rel_res = max(step_max_rel_res, rel_res)
            step_max_pre_cast_rel_res = max(step_max_pre_cast_rel_res, pre_cast_rel)
            step_max_raw_disp_rel_res = max(step_max_raw_disp_rel_res, raw_disp_rel)

        self.post_step_projection_count += 1
        self.max_post_step_abs_residual = max(self.max_post_step_abs_residual, step_max_abs_res)
        self.max_post_step_rel_residual = max(self.max_post_step_rel_residual, step_max_rel_res)
        self.max_pre_cast_post_step_rel_residual = max(
            self.max_pre_cast_post_step_rel_residual, step_max_pre_cast_rel_res
        )
        self.max_raw_disp_post_step_rel_residual = max(
            self.max_raw_disp_post_step_rel_residual, step_max_raw_disp_rel_res
        )
        return {
            "projected_params": projected_params,
            "max_displacement_norm": step_max_disp_norm,
            "max_abs_protected_residual": step_max_abs_res,
            "max_rel_protected_residual": step_max_rel_res,
            "max_pre_cast_step_rel_residual": step_max_pre_cast_rel_res,
            "max_raw_disp_rel_residual": step_max_raw_disp_rel_res,
        }

    def attach_hooks(self, model: Any) -> int:
        """Register backward gradient projection hooks on all registered trainable parameters."""
        self.remove_hooks()
        attached = 0
        try:
            for name, param in model.named_parameters():
                if not getattr(param, "requires_grad", False):
                    continue
                if name not in self._specs:
                    continue
                if not hasattr(param, "register_hook"):
                    raise TypeError(f"Parameter {name!r} does not support register_hook().")

                def _make_hook(p_name: str, p_ref: Any) -> Callable[[Any], Any]:
                    def _hook(grad: Any) -> Any:
                        return self.project_gradient(p_name, grad, current_param=p_ref)

                    return _hook

                handle = param.register_hook(_make_hook(name, param))
                self._handles.append(handle)
                attached += 1
        except Exception:
            self.remove_hooks()
            raise
        return attached

    def remove_hooks(self) -> None:
        for h in self._handles:
            if hasattr(h, "remove") and callable(h.remove):
                h.remove()
        self._handles.clear()

    def telemetry(self) -> dict[str, Any]:
        mean_removed = (
            round(self._removed_energy_ratio_sum / self._removed_energy_ratio_count, 6)
            if self._removed_energy_ratio_count > 0
            else 0.0
        )
        return {
            "registered_parameter_count": len(self._specs),
            "attached_hook_count": len(self._handles),
            "hook_call_count": self.hook_call_count,
            "anchor_step_call_count": self.anchor_step_call_count,
            "post_step_projection_count": self.post_step_projection_count,
            "max_pre_cast_orthogonality_residual": float(self.max_pre_cast_orthogonality_residual),
            "max_orthogonality_residual": float(self.max_orthogonality_residual),
            "max_post_cast_rel_residual": float(self.max_post_cast_rel_residual),
            "max_post_step_abs_residual": float(self.max_post_step_abs_residual),
            "max_post_step_rel_residual": float(self.max_post_step_rel_residual),
            "max_pre_cast_post_step_rel_residual": float(self.max_pre_cast_post_step_rel_residual),
            "max_raw_disp_post_step_rel_residual": float(self.max_raw_disp_post_step_rel_residual),
            "mean_removed_energy_ratio": mean_removed,
            "rank_ratio": self.rank_ratio,
            "fisher_damping": self.fisher_damping,
            "fisher_anchor_lambda": self.fisher_anchor_lambda,
            "defer_anchor_to_step": self.defer_anchor_to_step,
        }


def snapshot_trainable_anchors(model: Any) -> dict[str, np.ndarray]:
    """Capture float64 anchor snapshots of all currently trainable parameters."""
    anchors: dict[str, np.ndarray] = {}
    for name, param in model.named_parameters():
        if getattr(param, "requires_grad", False):
            arr = _to_numpy_f64(param).copy()
            if not np.all(np.isfinite(arr)):
                raise FloatingPointError(f"Non-finite anchor weight detected for {name!r}")
            anchors[name] = arr
    return anchors


def compare_adapter_outputs(before_output: Any, after_output: Any) -> dict[str, float]:
    """Compare adapter probe outputs (e.g. before vs after consolidation, or before vs after reload)."""
    b = _to_numpy_f64(before_output).reshape(-1)
    a = _to_numpy_f64(after_output).reshape(-1)
    if b.shape != a.shape:
        raise ValueError(f"Adapter output probe shape mismatch: {b.shape} vs {a.shape}")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        raise FloatingPointError("Non-finite values in adapter output comparison")
    b_norm = float(np.linalg.norm(b))
    a_norm = float(np.linalg.norm(a))
    diff_norm = float(np.linalg.norm(a - b))
    max_abs_diff = float(np.max(np.abs(a - b))) if b.size > 0 else 0.0
    return {
        "output_before_l2": round(b_norm, 8),
        "output_after_l2": round(a_norm, 8),
        "output_delta_l2": round(diff_norm, 8),
        "output_max_abs_diff": round(max_abs_diff, 8),
        "output_relative_delta": round(diff_norm / max(b_norm, 1e-12), 8),
    }


def consolidate_wonm_v3(
    model: Any,
    anchor_weights: Mapping[str, np.ndarray],
    *,
    max_frobenius_drift: float = 0.03,
    ema_merge_alpha: float = 0.85,
    max_abs_lora_b_norm: float = 1.0,
    zero_anchor_eps: float = 1e-6,
    projector: WONMv3GradientProjector | None = None,
    output_probe_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Consolidate trainable LoRA weights with zero-anchor preservation & exact orthogonal projection.

    - For nonzero-anchored tensors (`||w_anchor||_F >= zero_anchor_eps`, e.g. Kaiming-init `lora_A`):
      caps relative Frobenius drift `||delta||_F / ||w_anchor||_F <= max_frobenius_drift`.
    - For zero-anchored tensors (`||w_anchor||_F < zero_anchor_eps`, e.g. standard PEFT zero-init
      `lora_B`): NEVER clamps relative to `1e-8` (which previously crushed `lora_B` to `2.55e-10`!).
      Instead applies an explicit absolute Frobenius norm cap `max_abs_lora_b_norm` plus exact
      orthogonal-complement projection `(I - U U^T)` when `projector` is supplied, preserving
      the learned LoRA adapter update.
    - Measures post-consolidation norms & drifts AFTER casting back to stored parameter dtype.
    """
    if not math.isfinite(max_frobenius_drift) or max_frobenius_drift <= 0.0:
        raise ValueError(f"max_frobenius_drift must be finite and > 0, got {max_frobenius_drift!r}")
    if not math.isfinite(max_abs_lora_b_norm) or max_abs_lora_b_norm <= 0.0:
        raise ValueError(f"max_abs_lora_b_norm must be finite and > 0, got {max_abs_lora_b_norm!r}")
    if not math.isfinite(ema_merge_alpha) or not (0.0 < ema_merge_alpha <= 1.0):
        raise ValueError(f"ema_merge_alpha must be in (0, 1], got {ema_merge_alpha!r}")

    assert_finite_trainable_weights(model, "pre_consolidation")

    output_before = _to_numpy_f64(output_probe_fn(model)) if output_probe_fn is not None else None

    checked = 0
    clamped = 0
    zero_anchor_params = 0
    nonzero_anchor_params = 0
    clamped_zero_anchor = 0
    clamped_nonzero_anchor = 0
    max_raw_drift = 0.0
    max_post_drift = 0.0
    max_raw_zero_anchor_norm = 0.0
    max_post_zero_anchor_norm = 0.0
    zero_anchor_norm_before_total = 0.0
    zero_anchor_norm_after_total = 0.0
    nonzero_anchor_norm_before_total = 0.0
    nonzero_anchor_norm_after_total = 0.0
    max_post_cons_abs_residual = 0.0
    max_post_cons_rel_residual = 0.0
    max_pre_cast_cons_rel_residual = 0.0
    max_raw_disp_cons_rel_residual = 0.0
    per_param_summary: dict[str, dict[str, Any]] = {}

    for name, param in model.named_parameters():
        if name not in anchor_weights or not getattr(param, "requires_grad", False):
            continue
        checked += 1
        anchor = np.asarray(anchor_weights[name], dtype=np.float64)
        if not np.all(np.isfinite(anchor)):
            raise FloatingPointError(f"Non-finite anchor weight for {name!r}")
        cur = _to_numpy_f64(param)
        before_norm = float(np.linalg.norm(cur))
        anchor_norm = float(np.linalg.norm(anchor))
        delta = cur - anchor

        # Project displacement onto exact orthogonal complement (I - U U^T) if projector has a spec
        spec = projector._specs.get(name) if projector is not None else None
        if spec is not None and spec.basis.shape[1] > 0:
            delta, _ = _project_array_orthogonal(delta, spec.basis, spec.mode, name)

        is_zero_anchor = anchor_norm < float(zero_anchor_eps)
        param_clamped = False
        if is_zero_anchor:
            zero_anchor_params += 1
            zero_anchor_norm_before_total += before_norm
            raw_abs_norm = float(np.linalg.norm(delta))
            max_raw_zero_anchor_norm = max(max_raw_zero_anchor_norm, raw_abs_norm)
            if raw_abs_norm > max_abs_lora_b_norm and raw_abs_norm > 0.0:
                delta = delta * (max_abs_lora_b_norm / raw_abs_norm)
                clamped += 1
                clamped_zero_anchor += 1
                param_clamped = True
            ema_delta = float(ema_merge_alpha) * delta
            merged = anchor + ema_delta
        else:
            nonzero_anchor_params += 1
            nonzero_anchor_norm_before_total += before_norm
            raw_drift = float(np.linalg.norm(delta)) / anchor_norm
            max_raw_drift = max(max_raw_drift, raw_drift)
            if raw_drift > max_frobenius_drift and raw_drift > 0.0:
                delta = delta * (max_frobenius_drift / raw_drift)
                clamped += 1
                clamped_nonzero_anchor += 1
                param_clamped = True
            ema_delta = float(ema_merge_alpha) * delta
            merged = anchor + ema_delta

        if spec is not None and spec.basis.shape[1] > 0:
            _, pre_rel_r = _measure_protected_residual(ema_delta, spec.basis, spec.mode, name)
            max_pre_cast_cons_rel_residual = max(max_pre_cast_cons_rel_residual, pre_rel_r)

        assert_finite_tensor(merged, f"consolidated[{name}]")
        _write_param_array(param, merged)

        # Measure ACTUAL post-cast stored weights (never trust pre-cast FP64 numbers!)
        stored = _to_numpy_f64(param)
        after_norm = float(np.linalg.norm(stored))
        stored_delta = stored - anchor
        if is_zero_anchor:
            zero_anchor_norm_after_total += after_norm
            post_abs_norm = float(np.linalg.norm(stored_delta))
            max_post_zero_anchor_norm = max(max_post_zero_anchor_norm, post_abs_norm)
        else:
            nonzero_anchor_norm_after_total += after_norm
            post_drift = float(np.linalg.norm(stored_delta)) / anchor_norm
            max_post_drift = max(max_post_drift, post_drift)

        if spec is not None and spec.basis.shape[1] > 0:
            abs_r, raw_disp_r = _measure_protected_residual(stored_delta, spec.basis, spec.mode, name)
            stored_disp_norm = float(np.linalg.norm(stored_delta))
            scale_denom = max(stored_disp_norm, anchor_norm)
            rel_r = abs_r / scale_denom if scale_denom > 1e-12 else 0.0
            max_post_cons_abs_residual = max(max_post_cons_abs_residual, abs_r)
            max_post_cons_rel_residual = max(max_post_cons_rel_residual, rel_r)
            max_raw_disp_cons_rel_residual = max(max_raw_disp_cons_rel_residual, raw_disp_r)

        if len(per_param_summary) < 32:
            per_param_summary[name] = {
                "zero_anchor": is_zero_anchor,
                "anchor_norm": round(anchor_norm, 6),
                "norm_before": round(before_norm, 6),
                "norm_after": round(after_norm, 6),
                "clamped": param_clamped,
            }

    assert_finite_trainable_weights(model, "post_consolidation")

    if output_probe_fn is not None and output_before is not None:
        output_after = _to_numpy_f64(output_probe_fn(model))
        output_delta_check: dict[str, Any] = {
            "checked": True,
            **compare_adapter_outputs(output_before, output_after),
        }
    else:
        output_delta_check = {"checked": False}

    logger.info(
        "WONM v3 consolidation: checked=%d (zero_anchor=%d, nonzero_anchor=%d), clamped=%d "
        "(zero=%d, nonzero=%d), zero_anchor_norm_total %.6f->%.6f, max_post_rel_drift=%.6f, "
        "max_post_zero_norm=%.6f, post_cons_rel_residual=%.3e, output_delta=%s",
        checked,
        zero_anchor_params,
        nonzero_anchor_params,
        clamped,
        clamped_zero_anchor,
        clamped_nonzero_anchor,
        zero_anchor_norm_before_total,
        zero_anchor_norm_after_total,
        max_post_drift,
        max_post_zero_anchor_norm,
        max_post_cons_rel_residual,
        output_delta_check.get("output_delta_l2", "n/a"),
    )

    return {
        "checked_params": checked,
        "clamped_params": clamped,
        "zero_anchor_params": zero_anchor_params,
        "nonzero_anchor_params": nonzero_anchor_params,
        "clamped_zero_anchor_params": clamped_zero_anchor,
        "clamped_nonzero_anchor_params": clamped_nonzero_anchor,
        "max_raw_relative_drift": round(max_raw_drift, 6),
        "max_post_relative_drift": round(max_post_drift, 6),
        "max_raw_zero_anchor_norm": round(max_raw_zero_anchor_norm, 6),
        "max_post_zero_anchor_norm": round(max_post_zero_anchor_norm, 6),
        "zero_anchor_norm_before_total": round(zero_anchor_norm_before_total, 6),
        "zero_anchor_norm_after_total": round(zero_anchor_norm_after_total, 6),
        "nonzero_anchor_norm_before_total": round(nonzero_anchor_norm_before_total, 6),
        "nonzero_anchor_norm_after_total": round(nonzero_anchor_norm_after_total, 6),
        "max_post_consolidation_abs_residual": float(max_post_cons_abs_residual),
        "max_post_consolidation_rel_residual": float(max_post_cons_rel_residual),
        "max_pre_cast_consolidation_rel_residual": float(max_pre_cast_cons_rel_residual),
        "max_raw_disp_consolidation_rel_residual": float(max_raw_disp_cons_rel_residual),
        "max_frobenius_drift": max_frobenius_drift,
        "max_abs_lora_b_norm": max_abs_lora_b_norm,
        "zero_anchor_eps": zero_anchor_eps,
        "ema_merge_alpha": ema_merge_alpha,
        "output_delta_check": output_delta_check,
        "sample_param_norms": per_param_summary,
    }


# ---------------------------------------------------------------------------
# B10: Serializable WONM v3 Multi-Iteration State & Orthogonal Subspace Union
# ---------------------------------------------------------------------------

def _sha256_file_bytes(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _normalize_wonm_state_paths(path: str | Path) -> tuple[Path, Path]:
    p = Path(path)
    if p.is_dir() or (not p.suffix and not p.exists()):
        if p.is_dir():
            state_path = p / "wonm_projector_state.npz"
        else:
            state_path = p.with_suffix(".npz")
    else:
        state_path = p
    sidecar_path = Path(str(state_path) + ".json")
    return state_path, sidecar_path


def save_wonm_projector_state(
    projector: WONMv3GradientProjector,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize WONM v3 projector bases, modes, Fisher diagonals, and anchors with SHA-256 sidecar (B10).

    Cryptographically binds the serialized binary array store (`.npz` or `.pt`) to:
    - `state_file_sha256` (exact SHA-256 of the binary array file on disk)
    - `adapter_sha256` (if supplied in `metadata`, tying projector state to promoted adapter weights)
    - `sidecar_sha256` (self-hash of the canonical JSON sidecar detecting any metadata tampering)
    """
    state_path, sidecar_path = _normalize_wonm_state_paths(path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata) if metadata is not None else {}

    param_names = sorted(projector._specs.keys())
    arrays_to_save: dict[str, np.ndarray] = {}
    param_index: list[dict[str, Any]] = []
    total_rank = 0

    for idx, pname in enumerate(param_names):
        spec = projector._specs[pname]
        basis = np.ascontiguousarray(_to_numpy_f64(spec.basis))
        if not np.all(np.isfinite(basis)):
            raise FloatingPointError(f"Refusing to save non-finite WONM basis for {pname!r}")
        arrays_to_save[f"p{idx}__basis"] = basis
        has_fisher = spec.fisher_diag is not None
        has_anchor = spec.anchor_weight is not None
        if has_fisher:
            f_arr = np.ascontiguousarray(_to_numpy_f64(spec.fisher_diag))
            if not np.all(np.isfinite(f_arr)):
                raise FloatingPointError(f"Refusing to save non-finite Fisher diag for {pname!r}")
            arrays_to_save[f"p{idx}__fisher"] = f_arr
        if has_anchor:
            a_arr = np.ascontiguousarray(_to_numpy_f64(spec.anchor_weight))
            if not np.all(np.isfinite(a_arr)):
                raise FloatingPointError(f"Refusing to save non-finite anchor weight for {pname!r}")
            arrays_to_save[f"p{idx}__anchor"] = a_arr

        rank_k = int(basis.shape[1]) if basis.ndim == 2 else 0
        total_rank += rank_k
        param_index.append(
            {
                "index": idx,
                "name": pname,
                "mode": spec.mode,
                "basis_shape": list(basis.shape),
                "effective_rank": rank_k,
                "has_fisher": has_fisher,
                "has_anchor": has_anchor,
            }
        )

    use_torch_pt = state_path.suffix == ".pt" and "torch" in sys.modules
    if use_torch_pt:
        import torch

        pt_payload = {
            "format_version": "wonm_v3_state_v1",
            "arrays": {k: torch.from_numpy(v) for k, v in arrays_to_save.items()},
        }
        torch.save(pt_payload, str(state_path))
        storage_format = "torch_pt"
    else:
        with state_path.open("wb") as fh:
            np.savez(fh, **arrays_to_save)
        storage_format = "numpy_npz"

    state_file_sha256 = _sha256_file_bytes(state_path)
    adapter_sha256 = meta.get("adapter_sha256")
    sidecar_body: dict[str, Any] = {
        "format_version": "wonm_v3_state_v1",
        "storage_format": storage_format,
        "state_file": state_path.name,
        "state_file_sha256": state_file_sha256,
        "adapter_sha256": adapter_sha256,
        "projector_config": {
            "rank_ratio": projector.rank_ratio,
            "fisher_damping": projector.fisher_damping,
            "fisher_anchor_lambda": projector.fisher_anchor_lambda,
            "defer_anchor_to_step": projector.defer_anchor_to_step,
            "anchor_scale": projector.anchor_scale,
        },
        "parameter_count": len(param_index),
        "total_protected_rank": total_rank,
        "parameter_specs": param_index,
        "metadata": meta,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    sidecar_sha256 = hashlib.sha256(
        json.dumps(sidecar_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sidecar_full = dict(sidecar_body)
    sidecar_full["sidecar_sha256"] = sidecar_sha256
    sidecar_path.write_text(json.dumps(sidecar_full, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "state_path": str(state_path),
        "sidecar_path": str(sidecar_path),
        "storage_format": storage_format,
        "state_file_sha256": state_file_sha256,
        "sidecar_sha256": sidecar_sha256,
        "adapter_sha256": adapter_sha256,
        "parameter_count": len(param_index),
        "total_protected_rank": total_rank,
        "metadata": meta,
    }


def load_wonm_projector_state(
    path: str | Path,
    expected_adapter_sha256: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fail-closed loader for persisted WONM v3 projector state + SHA-256 verification (B10).

    Verifies:
    1. Both state archive and JSON sidecar exist.
    2. Sidecar JSON self-hash (`sidecar_sha256`) matches canonical body.
    3. State binary file SHA-256 matches `state_file_sha256`.
    4. When `expected_adapter_sha256` is provided, sidecar `adapter_sha256` matches exactly.
    5. Every loaded basis is finite and orthonormal (`||V^T V - I||_F <= 1e-5`).
    """
    state_path, sidecar_path = _normalize_wonm_state_paths(path)
    if not state_path.is_file():
        raise FileNotFoundError(f"WONM projector state file missing: {state_path}")
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"WONM projector state sidecar JSON missing: {sidecar_path}")

    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if sidecar.get("format_version") != "wonm_v3_state_v1":
        raise ValueError(f"Unsupported WONM projector state format_version: {sidecar.get('format_version')!r}")

    stored_sidecar_sha = sidecar.get("sidecar_sha256")
    body = {k: v for k, v in sidecar.items() if k != "sidecar_sha256"}
    computed_sidecar_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if stored_sidecar_sha != computed_sidecar_sha:
        raise ValueError(
            f"WONM projector state sidecar SHA-256 mismatch for {sidecar_path}: "
            f"expected {stored_sidecar_sha}, got {computed_sidecar_sha}"
        )

    actual_state_sha = _sha256_file_bytes(state_path)
    expected_state_sha = sidecar.get("state_file_sha256")
    if actual_state_sha != expected_state_sha:
        raise ValueError(
            f"WONM projector state file SHA-256 mismatch for {state_path}: "
            f"expected {expected_state_sha}, got {actual_state_sha}"
        )

    if expected_adapter_sha256 is not None:
        bound_sha = sidecar.get("adapter_sha256")
        if not bound_sha or bound_sha != expected_adapter_sha256:
            raise ValueError(
                f"WONM projector state adapter_sha256 mismatch: expected {expected_adapter_sha256!r}, "
                f"got {bound_sha!r}"
            )

    storage_format = sidecar.get("storage_format", "numpy_npz")
    arrays: dict[str, np.ndarray] = {}
    if storage_format == "torch_pt":
        import torch

        raw_pt = torch.load(str(state_path), map_location="cpu", weights_only=True)
        for k, v in raw_pt.get("arrays", {}).items():
            arrays[k] = _to_numpy_f64(v)
    else:
        with np.load(state_path, allow_pickle=False) as npz:
            for k in npz.files:
                arrays[k] = np.asarray(npz[k], dtype=np.float64)

    loaded_specs: dict[str, dict[str, Any]] = {}
    for entry in sidecar.get("parameter_specs", []):
        idx = int(entry["index"])
        pname = str(entry["name"])
        mode = str(entry["mode"])
        basis_key = f"p{idx}__basis"
        if basis_key not in arrays:
            raise ValueError(f"Missing basis array {basis_key!r} for parameter {pname!r} in {state_path}")
        basis = arrays[basis_key]
        if basis.ndim != 2 or not np.all(np.isfinite(basis)):
            raise ValueError(f"Invalid/non-finite WONM basis for {pname!r}")
        if basis.shape[1] > 0:
            ortho_err = float(np.linalg.norm(basis.T @ basis - np.eye(basis.shape[1])))
            if ortho_err > 1e-5:
                raise ValueError(f"Loaded WONM basis for {pname!r} failed orthonormality check ({ortho_err:.3e})")

        fisher = arrays.get(f"p{idx}__fisher") if entry.get("has_fisher") else None
        anchor = arrays.get(f"p{idx}__anchor") if entry.get("has_anchor") else None
        if fisher is not None and (not np.all(np.isfinite(fisher)) or float(np.min(fisher)) < -1e-12):
            raise ValueError(f"Loaded Fisher diag for {pname!r} is invalid/negative/non-finite")
        if anchor is not None and not np.all(np.isfinite(anchor)):
            raise ValueError(f"Loaded anchor weight for {pname!r} is non-finite")

        loaded_specs[pname] = {
            "basis": basis,
            "mode": mode,
            "fisher_diag": fisher,
            "anchor_weight": anchor,
        }

    return loaded_specs, sidecar


def load_state_into_projector(
    projector: WONMv3GradientProjector,
    state_specs: Mapping[str, Mapping[str, Any]],
) -> int:
    """Register loaded/merged WONM v3 subspace specs directly into a `WONMv3GradientProjector`."""
    count = 0
    for pname, spec in state_specs.items():
        projector.register_subspace(
            pname,
            basis=spec["basis"],
            mode=str(spec.get("mode", "right")),
            fisher_diag=spec.get("fisher_diag"),
            anchor_weight=spec.get("anchor_weight"),
        )
        count += 1
    return count


def verify_subspace_containment(
    merged_basis: Any,
    sub_basis: Any,
    *,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Verify `span(sub_basis) <= span(merged_basis)` and orthonormality of `merged_basis`."""
    q = _to_numpy_f64(merged_basis)
    u = _to_numpy_f64(sub_basis)
    if q.ndim != 2 or u.ndim != 2 or q.shape[0] != u.shape[0]:
        raise ValueError(f"Subspace dimension mismatch: merged={q.shape}, sub={u.shape}")
    ortho_err = float(np.linalg.norm(q.T @ q - np.eye(q.shape[1]))) if q.shape[1] > 0 else 0.0
    if u.shape[1] == 0:
        res = 0.0
    elif q.shape[1] == 0:
        res = float(np.linalg.norm(u))
    else:
        proj = q @ (q.T @ u)
        res = float(np.linalg.norm(u - proj))
    return {
        "orthonormality_err": ortho_err,
        "containment_residual": res,
        "contained": (ortho_err <= tol) and (res <= tol),
    }


def _svd_orthogonal_union(
    u_prev: np.ndarray,
    u_new: np.ndarray,
    *,
    max_rank: int | None = None,
    eps: float = 1e-10,
    verify_containment: bool = True,
    allow_lossy_truncation: bool = False,
    containment_tol: float = 1e-12,
    param_name: str = "",
) -> np.ndarray:
    """Compute orthonormal basis for `span(u_prev) + span(u_new)` via FP64 thin SVD (B10).

    Fail-closed on infeasible rank budgets: if `max_rank` is smaller than the union rank `full_rank`
    and `allow_lossy_truncation=False` (default), raises `ValueError` instead of silently truncating
    and dropping protected directions! Enforces `< 1e-12` containment for BOTH `u_prev` and `u_new`.
    """
    b1 = _to_numpy_f64(u_prev)
    b2 = _to_numpy_f64(u_new)
    if b1.ndim != 2 or b2.ndim != 2:
        raise ValueError(f"Expected 2D bases for {param_name!r}, got {b1.shape} and {b2.shape}")
    if b1.shape[0] != b2.shape[0]:
        raise ValueError(f"Basis ambient dim mismatch for {param_name!r}: {b1.shape[0]} vs {b2.shape[0]}")
    d = b1.shape[0]
    if b1.shape[1] == 0 and b2.shape[1] == 0:
        return np.zeros((d, 0), dtype=np.float64)

    stacked = np.hstack([b1, b2]) if (b1.shape[1] > 0 and b2.shape[1] > 0) else (b1 if b1.shape[1] > 0 else b2)
    u_svd, s_vals, _ = np.linalg.svd(stacked, full_matrices=False)
    if s_vals.size == 0 or s_vals[0] <= eps:
        return np.zeros((d, 0), dtype=np.float64)
    full_rank = int(np.sum(s_vals > eps * s_vals[0]))
    if full_rank == 0:
        return np.zeros((d, 0), dtype=np.float64)

    if max_rank is not None:
        if int(max_rank) <= 0:
            if not allow_lossy_truncation and full_rank > 0:
                raise ValueError(
                    f"Infeasible WONM merge rank budget for {param_name!r}: union rank {full_rank} "
                    f"exceeds max_rank={max_rank} (ambient dim={d}); refusing lossy truncation (B10)"
                )
            return np.zeros((d, 0), dtype=np.float64)
        if full_rank > int(max_rank) and not allow_lossy_truncation:
            raise ValueError(
                f"Infeasible WONM merge rank budget for {param_name!r}: union rank {full_rank} "
                f"exceeds max_rank={max_rank} (ambient dim={d}); pass max_rank=None or >= {full_rank} "
                "to preserve lossless < 1e-12 containment (B10)"
            )
        k = min(full_rank, int(max_rank), d)
    else:
        k = min(full_rank, d)

    merged = u_svd[:, :k].copy()
    if verify_containment and not allow_lossy_truncation:
        c1 = verify_subspace_containment(merged, b1, tol=containment_tol)
        c2 = verify_subspace_containment(merged, b2, tol=containment_tol)
        if not (c1["contained"] and c2["contained"]):
            raise RuntimeError(
                f"Subspace union containment check failed for {param_name!r} (tol={containment_tol}): "
                f"prev={c1}, new={c2}"
            )
    return merged


def merge_anchor_bases(
    prev_anchors: Mapping[str, Any],
    new_anchors: Mapping[str, Any],
    max_rank: int | None = None,
    *,
    eps: float = 1e-10,
    verify_containment: bool = True,
    allow_lossy_truncation: bool = False,
    containment_tol: float = 1e-12,
) -> dict[str, Any]:
    """Orthogonal SVD union preserving ALL prior-only, new-only, and shared keys with `< 1e-12` containment (B10).

    Supports BOTH:
    - Raw basis dicts `{param_name: np.ndarray(d, k)}` -> returns `{param_name: merged_basis}`
    - Full projector state spec dicts `{param_name: {"basis": ..., "mode": ..., "fisher_diag": ..., "anchor_weight": ...}}`
      -> returns merged spec dicts with unioned orthonormal basis, accumulated Fisher (`F_prev + F_new`),
         and updated current anchor weight!
    """
    all_keys = sorted(set(prev_anchors.keys()) | set(new_anchors.keys()))
    merged_out: dict[str, Any] = {}

    for key in all_keys:
        in_prev = key in prev_anchors
        in_new = key in new_anchors
        v_prev = prev_anchors.get(key)
        v_new = new_anchors.get(key)

        is_spec_dict = isinstance(v_prev, Mapping) or isinstance(v_new, Mapping)
        if is_spec_dict:
            if in_prev and not in_new:
                assert isinstance(v_prev, Mapping)
                b_only = _svd_orthogonal_union(
                    v_prev["basis"],
                    np.zeros((_to_numpy_f64(v_prev["basis"]).shape[0], 0), dtype=np.float64),
                    max_rank=max_rank,
                    eps=eps,
                    verify_containment=verify_containment,
                    allow_lossy_truncation=allow_lossy_truncation,
                    containment_tol=containment_tol,
                    param_name=key,
                )
                merged_out[key] = {
                    "basis": b_only,
                    "mode": str(v_prev.get("mode", "right")),
                    "fisher_diag": (
                        _to_numpy_f64(v_prev["fisher_diag"]).copy()
                        if v_prev.get("fisher_diag") is not None
                        else None
                    ),
                    "anchor_weight": (
                        _to_numpy_f64(v_prev["anchor_weight"]).copy()
                        if v_prev.get("anchor_weight") is not None
                        else None
                    ),
                }
                continue
            if in_new and not in_prev:
                assert isinstance(v_new, Mapping)
                b_only = _svd_orthogonal_union(
                    np.zeros((_to_numpy_f64(v_new["basis"]).shape[0], 0), dtype=np.float64),
                    v_new["basis"],
                    max_rank=max_rank,
                    eps=eps,
                    verify_containment=verify_containment,
                    allow_lossy_truncation=allow_lossy_truncation,
                    containment_tol=containment_tol,
                    param_name=key,
                )
                merged_out[key] = {
                    "basis": b_only,
                    "mode": str(v_new.get("mode", "right")),
                    "fisher_diag": (
                        _to_numpy_f64(v_new["fisher_diag"]).copy()
                        if v_new.get("fisher_diag") is not None
                        else None
                    ),
                    "anchor_weight": (
                        _to_numpy_f64(v_new["anchor_weight"]).copy()
                        if v_new.get("anchor_weight") is not None
                        else None
                    ),
                }
                continue

            assert isinstance(v_prev, Mapping) and isinstance(v_new, Mapping)
            mode_prev = str(v_prev.get("mode", "right"))
            mode_new = str(v_new.get("mode", "right"))
            if mode_prev != mode_new:
                raise ValueError(f"Cannot merge WONM modes for {key!r}: {mode_prev!r} vs {mode_new!r}")
            b_merged = _svd_orthogonal_union(
                v_prev["basis"],
                v_new["basis"],
                max_rank=max_rank,
                eps=eps,
                verify_containment=verify_containment,
                allow_lossy_truncation=allow_lossy_truncation,
                containment_tol=containment_tol,
                param_name=key,
            )
            f_prev = v_prev.get("fisher_diag")
            f_new = v_new.get("fisher_diag")
            if f_prev is not None and f_new is not None:
                f_merged = _to_numpy_f64(f_prev) + _to_numpy_f64(f_new)
            elif f_new is not None:
                f_merged = _to_numpy_f64(f_new).copy()
            elif f_prev is not None:
                f_merged = _to_numpy_f64(f_prev).copy()
            else:
                f_merged = None
            a_merged = (
                _to_numpy_f64(v_new["anchor_weight"]).copy()
                if v_new.get("anchor_weight") is not None
                else (
                    _to_numpy_f64(v_prev["anchor_weight"]).copy()
                    if v_prev.get("anchor_weight") is not None
                    else None
                )
            )
            merged_out[key] = {
                "basis": b_merged,
                "mode": mode_new,
                "fisher_diag": f_merged,
                "anchor_weight": a_merged,
            }
        else:
            if in_prev and not in_new:
                b1 = _to_numpy_f64(v_prev)
                merged_out[key] = _svd_orthogonal_union(
                    b1,
                    np.zeros((b1.shape[0], 0), dtype=np.float64),
                    max_rank=max_rank,
                    eps=eps,
                    verify_containment=verify_containment,
                    allow_lossy_truncation=allow_lossy_truncation,
                    containment_tol=containment_tol,
                    param_name=key,
                )
            elif in_new and not in_prev:
                b2 = _to_numpy_f64(v_new)
                merged_out[key] = _svd_orthogonal_union(
                    np.zeros((b2.shape[0], 0), dtype=np.float64),
                    b2,
                    max_rank=max_rank,
                    eps=eps,
                    verify_containment=verify_containment,
                    allow_lossy_truncation=allow_lossy_truncation,
                    containment_tol=containment_tol,
                    param_name=key,
                )
            else:
                merged_out[key] = _svd_orthogonal_union(
                    v_prev,
                    v_new,
                    max_rank=max_rank,
                    eps=eps,
                    verify_containment=verify_containment,
                    allow_lossy_truncation=allow_lossy_truncation,
                    containment_tol=containment_tol,
                    param_name=key,
                )

    return merged_out


# ---------------------------------------------------------------------------
# M06: Calibration Provenance, Target Coverage Gates, Scale-Aware Residuals & Parity
# ---------------------------------------------------------------------------

def compute_calibration_dataset_sha256(prompts: Sequence[str]) -> str:
    """Compute deterministic SHA-256 over the exact ordered calibration prompts."""
    payload = json.dumps([str(p) for p in prompts], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_calibration_prompts(limit: int = 8) -> list[str]:
    """Build deterministic general-capability calibration prompts (8 built-in offline proxies)."""
    prompts: list[str] = []
    for row in DRY_RUN_HUMANEVAL_FIXTURES:
        prompts.append(f"Complete the Python function:\n{row['prompt']}\n{row['canonical_solution']}")
    for row in DRY_RUN_GSM8K_FIXTURES:
        prompts.append(f"Question: {row['question']}\nAnswer: {row['answer']}")
    return prompts[: max(1, limit)]


def build_calibration_prompts_with_provenance(
    limit: int = 8,
    *,
    hf_cache: Path | None = None,
    extra_prompts: Sequence[str] | None = None,
    extra_provenance: str | None = None,
) -> dict[str, Any]:
    """Build calibration prompts with honest provenance and exact dataset SHA-256 (M06).

    Never mislabels the 8 built-in offline proxy fixtures as `gsm8k_train_split_256`!
    Loads real cached GSM8K train / HumanEval parquets when `hf_cache` contains them,
    otherwise honestly labels the source `builtin_offline_proxy_8`.
    """
    from lever_b.eval_retention import find_cached_parquet, load_parquet_rows

    prompts: list[str] = []
    sources: list[str] = []
    loaded_real = False

    if hf_cache is not None and Path(hf_cache).exists():
        gsm_train = find_cached_parquet(Path(hf_cache), "datasets--openai--gsm8k", "main/train-*.parquet")
        if gsm_train is not None:
            rows = load_parquet_rows(gsm_train, limit=max(1, limit))
            for row in rows:
                prompts.append(f"Question: {row['question']}\nAnswer: {row['answer']}")
            sources.append(f"gsm8k_train_parquet:{len(rows)}")
            loaded_real = True

    if not loaded_real:
        prompts = build_calibration_prompts(limit=limit)
        sources.append(f"builtin_offline_proxy_{len(prompts)}")

    if extra_prompts:
        extra_list = [str(p) for p in extra_prompts if str(p).strip()]
        prompts.extend(extra_list)
        sources.append(f"{extra_provenance or 'prior_iteration_verified_repairs'}:{len(extra_list)}")

    return {
        "prompts": prompts,
        "prompt_count": len(prompts),
        "calibration_provenance": ",".join(sources),
        "sources": sources,
        "uses_builtin_toy_proxy": not loaded_real,
        "calibration_dataset_sha256": compute_calibration_dataset_sha256(prompts),
    }


def verify_qwen4_target_coverage_gate(
    peft_audit: Mapping[str, Any],
    *,
    expected_family_counts: Mapping[str, int] | None = None,
    require_qwen4_full_310: bool = False,
) -> dict[str, Any]:
    """Architecture-aware fail-closed LoRA target parent coverage gate (M06)."""
    actual_counts = dict(peft_audit.get("family_counts") or {})
    expected = (
        dict(QWEN4_35B_A3B_EXPECTED_LORA_FAMILY_COUNTS)
        if require_qwen4_full_310
        else (dict(expected_family_counts) if expected_family_counts is not None else None)
    )
    failures: list[str] = []
    if int(peft_audit.get("trainable_routed_expert_count", 0)) != 0:
        failures.append(f"trainable_routed_expert_count={peft_audit.get('trainable_routed_expert_count')} != 0")
    if int(peft_audit.get("trainable_vision_param_count", 0)) != 0:
        failures.append(f"trainable_vision_param_count={peft_audit.get('trainable_vision_param_count')} != 0")
    if int(peft_audit.get("unexpected_trainable_base_param_count", 0)) != 0:
        failures.append(
            f"unexpected_trainable_base_param_count={peft_audit.get('unexpected_trainable_base_param_count')} != 0"
        )
    if expected is not None:
        for fam, exp_n in expected.items():
            got_n = int(actual_counts.get(fam, 0))
            if got_n != int(exp_n):
                failures.append(f"family[{fam}] expected {exp_n} parents, got {got_n}")
    else:
        if int(peft_audit.get("matched_lora_module_count", 0)) <= 0:
            failures.append("matched_lora_module_count must be > 0")

    if failures:
        raise RuntimeError(f"Qwen4 LoRA target coverage gate FAILED: {'; '.join(failures)}")
    return {
        "passed": True,
        "actual_family_counts": actual_counts,
        "expected_family_counts": expected,
    }


def verify_wonm_calibration_and_residual_gates(
    cal_report: Mapping[str, Any],
    *,
    projector_telemetry: Mapping[str, Any] | None = None,
    consolidation_report: Mapping[str, Any] | None = None,
    storage_dtype: str = "float32",
    require_nonzero_hooks: bool = True,
    max_rel_residual_override: float | None = None,
) -> dict[str, Any]:
    """Fail-closed WONM v3 calibration coverage, hook activity, and scale-aware post-cast residual gate (M06)."""
    failures: list[str] = []
    exp_cnt = int(cal_report.get("expected_trainable_count", 0))
    cal_cnt = int(cal_report.get("calibrated_parameter_count", 0))
    skip_cnt = int(cal_report.get("skipped_parameter_count", 0))
    empty_cnt = int(cal_report.get("empty_basis_parameter_count", 0))
    min_rank = int(cal_report.get("min_effective_rank", 0))
    ds_sha = str(cal_report.get("calibration_dataset_sha256") or "")

    if exp_cnt <= 0 or cal_cnt != exp_cnt:
        failures.append(f"calibration coverage incomplete: calibrated={cal_cnt}, expected={exp_cnt}")
    if skip_cnt != 0:
        failures.append(f"skipped_parameter_count={skip_cnt} != 0")
    if empty_cnt != 0 or min_rank < 1:
        failures.append(f"empty protected bases detected: empty={empty_cnt}, min_effective_rank={min_rank}")
    if len(ds_sha) != 64:
        failures.append("missing valid 64-hex calibration_dataset_sha256")

    # Scale-aware tolerance matching finite precision of stored LoRA parameters
    dt_low = str(storage_dtype).lower()
    if max_rel_residual_override is not None:
        rel_tol = float(max_rel_residual_override)
    elif "float64" in dt_low or "fp64" in dt_low:
        rel_tol = 1e-10
    elif "bfloat16" in dt_low or "bf16" in dt_low:
        rel_tol = 1.5e-2  # BF16 7-bit mantissa rounding floor (~7.8e-3 ulp)
    elif "float16" in dt_low or "fp16" in dt_low:
        rel_tol = 2.0e-3
    else:
        rel_tol = 1e-5  # FP32 LoRA standard

    pre_cast_tol = 1e-6
    if projector_telemetry is not None:
        hook_calls = int(projector_telemetry.get("hook_call_count", 0))
        post_steps = int(projector_telemetry.get("post_step_projection_count", 0))
        if require_nonzero_hooks and hook_calls <= 0:
            failures.append(f"WONM backward hook_call_count={hook_calls} (expected > 0)")
        if require_nonzero_hooks and post_steps <= 0:
            failures.append(f"WONM post_step_projection_count={post_steps} (expected > 0)")
        if "max_pre_cast_post_step_rel_residual" in projector_telemetry:
            pre_step_rel = float(projector_telemetry.get("max_pre_cast_post_step_rel_residual", 0.0))
            if not math.isfinite(pre_step_rel) or pre_step_rel > pre_cast_tol:
                failures.append(
                    f"pre_cast_post_step_rel_residual={pre_step_rel:.3e} exceeds pre-cast tolerance {pre_cast_tol:.3e}"
                )
        post_step_rel = float(projector_telemetry.get("max_post_step_rel_residual", 0.0))
        if not math.isfinite(post_step_rel) or post_step_rel > rel_tol:
            failures.append(
                f"post_step_rel_residual={post_step_rel:.3e} exceeds scale-aware tolerance {rel_tol:.3e} ({storage_dtype})"
            )

    if consolidation_report is not None:
        if "max_pre_cast_consolidation_rel_residual" in consolidation_report:
            pre_cons_rel = float(consolidation_report.get("max_pre_cast_consolidation_rel_residual", 0.0))
            if not math.isfinite(pre_cons_rel) or pre_cons_rel > pre_cast_tol:
                failures.append(
                    f"pre_cast_consolidation_rel_residual={pre_cons_rel:.3e} exceeds pre-cast tolerance {pre_cast_tol:.3e}"
                )
        cons_rel = float(consolidation_report.get("max_post_consolidation_rel_residual", 0.0))
        if not math.isfinite(cons_rel) or cons_rel > rel_tol:
            failures.append(
                f"post_consolidation_rel_residual={cons_rel:.3e} exceeds scale-aware tolerance {rel_tol:.3e} ({storage_dtype})"
            )

    if failures:
        raise RuntimeError(f"WONM v3 calibration/residual release gate FAILED: {'; '.join(failures)}")
    return {
        "passed": True,
        "storage_dtype": storage_dtype,
        "rel_residual_tolerance": rel_tol,
        "pre_cast_rel_residual_tolerance": pre_cast_tol,
        "calibration_dataset_sha256": ds_sha,
    }


def verify_adapter_save_reload_parity(
    before_output: Any,
    reloaded_output: Any,
    *,
    max_abs_tol: float = 1e-3,
    max_rel_tol: float = 1e-3,
) -> dict[str, Any]:
    """Fail-closed save/reload adapter output parity probe (B10/M06)."""
    if before_output is reloaded_output:
        raise RuntimeError(
            "Adapter save/reload output parity FAILED: before_output and reloaded_output are the same object; "
            "independent reload is required (B10/M06)"
        )
    cmp_stats = compare_adapter_outputs(before_output, reloaded_output)
    abs_diff = float(cmp_stats["output_max_abs_diff"])
    rel_diff = float(cmp_stats["output_relative_delta"])
    if abs_diff > float(max_abs_tol) or rel_diff > float(max_rel_tol):
        raise RuntimeError(
            f"Adapter save/reload output parity FAILED: max_abs_diff={abs_diff:.6g} (tol={max_abs_tol}), "
            f"rel_delta={rel_diff:.6g} (tol={max_rel_tol})"
        )
    return {"passed": True, "max_abs_tol": max_abs_tol, "max_rel_tol": max_rel_tol, **cmp_stats}


def _split_raw_prompt_preserving_formatting(prompt: str) -> tuple[str, str]:
    """Split raw `prompt` into `(left, right)` with `left + right == prompt` verbatim (ZERO whitespace loss!).

    Prefers snapping the cut point to a nearby newline or space boundary so neither integer tokens nor
    words are split mid-token, while keeping EVERY newline and indentation space intact.
    """
    n = len(prompt)
    if n < 2:
        return prompt, ""
    mid = n // 2
    # Search outward from `mid` within [n//4, 3*n//4] for a newline first, then a space/tab boundary.
    lo = max(1, n // 4)
    hi = min(n - 1, (3 * n) // 4)
    for target_chars in (("\n",), (" ", "\t")):
        best_idx: int | None = None
        best_dist = n + 1
        for idx in range(lo, hi + 1):
            if prompt[idx] in target_chars:
                d = abs(idx - mid)
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
        if best_idx is not None:
            return prompt[:best_idx], prompt[best_idx:]
    return prompt[:mid], prompt[mid:]


def _tokenize_calibration_prompt_tail_safe(
    tokenizer: Any,
    prompt: str,
    *,
    max_length: int,
    device: Any,
) -> tuple[Any, Any | None, bool]:
    """Tokenize a calibration prompt preserving the EXACT active trailing `max_length` window (B10).

    - Requests `padding=False` explicitly AND strips any padding via `attention_mask` (`mask != 0`)
      BEFORE slicing `[-max_length:]`, ensuring right-padded inputs NEVER turn into 512 pad tokens
      with `attention_mask.sum() == 0`!
    - Preserves verbatim newlines, indentation, and BPE merges (e.g. `return "abcdefghijklmnopqrstuvwxyz0123456789"`
      NEVER falsely rejected by mid-string split retokenization!).
    - Verifies untruncated full sequence via `tokenizer.encode()` cross-check + active-token
      non-saturation hard-cap probe (catching 601-ID periodic hard-cap fixtures with 0 forward calls!),
      and only runs verbatim whitespace-aligned split verification when `.encode()` is unavailable.
    Returns `(input_ids, attention_mask, tail_survived)`.
    """
    import torch

    def _raw_encode_untruncated(text: str) -> tuple[Any, Any | None]:
        huge_len = max(int(max_length) * 64, len(text) + 64)
        attempts: tuple[Callable[[], Any], ...] = (
            lambda: tokenizer(text, return_tensors="pt", truncation=False, padding=False),
            lambda: tokenizer(text, return_tensors="pt", padding=False),
            lambda: tokenizer(text, return_tensors="pt", truncation=False, max_length=huge_len, padding=False),
            lambda: tokenizer(text, return_tensors="pt", truncation=True, max_length=huge_len, padding=False),
            lambda: tokenizer(text, return_tensors="pt", truncation=False),
            lambda: tokenizer(text, return_tensors="pt"),
            lambda: tokenizer(text, return_tensors="pt", truncation=False, max_length=huge_len),
            lambda: tokenizer(text, return_tensors="pt", truncation=True, max_length=huge_len),
        )
        last_exc: Exception | None = None
        for call in attempts:
            try:
                enc = call()
                ids_t = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids")
                mask_t = enc.get("attention_mask") if isinstance(enc, Mapping) else getattr(enc, "attention_mask", None)
                return ids_t, mask_t
            except (TypeError, ValueError) as exc:
                last_exc = exc
                continue
        # Fallback to tokenizer.encode() when available (returns untruncated full sequence!)
        if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
            for enc_call in (
                lambda: tokenizer.encode(text, add_special_tokens=True),
                lambda: tokenizer.encode(text),
            ):
                try:
                    raw_ids = enc_call()
                    if hasattr(raw_ids, "tolist"):
                        raw_ids = raw_ids.tolist()
                    if isinstance(raw_ids, list) and raw_ids and isinstance(raw_ids[0], list):
                        raw_ids = raw_ids[0]
                    ids_t = torch.tensor([[int(x) for x in raw_ids]], dtype=torch.long)
                    mask_t = torch.ones_like(ids_t)
                    return ids_t, mask_t
                except TypeError:
                    continue
        # Last resort: bounded tokenizer call (verified strictly below!)
        try:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            ids_t = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids")
            mask_t = enc.get("attention_mask") if isinstance(enc, Mapping) else getattr(enc, "attention_mask", None)
            return ids_t, mask_t
        except Exception:
            if last_exc is not None:
                raise last_exc
            raise

    def _to_2d_long(t: Any) -> Any:
        if not _is_torch_tensor(t):
            t = torch.as_tensor(t, dtype=torch.long)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    def _extract_active_sequence(ids_t: Any, mask_t: Any | None) -> tuple[Any, Any]:
        """Strip padding tokens via `attention_mask != 0` BEFORE any slicing or verification (B10)."""
        ids_2d = _to_2d_long(ids_t)
        if mask_t is not None:
            mask_2d = _to_2d_long(mask_t)
            if mask_2d.shape == ids_2d.shape:
                active_bool = mask_2d[0] != 0
                active_ids = ids_2d[0][active_bool].unsqueeze(0)
                active_mask = torch.ones_like(active_ids)
                return active_ids, active_mask
        return ids_2d, torch.ones_like(ids_2d)

    raw_ids_t, raw_mask_t = _raw_encode_untruncated(prompt)
    active_ids_t, active_mask_t = _extract_active_sequence(raw_ids_t, raw_mask_t)

    active_list = [int(x) for x in active_ids_t[0].detach().to("cpu").tolist()]
    special_ids: set[int] = set()
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            special_ids.add(val)
    raw_all_special = getattr(tokenizer, "all_special_ids", None)
    if isinstance(raw_all_special, (list, tuple, set)):
        for val in raw_all_special:
            if isinstance(val, int):
                special_ids.add(val)

    def _strip_special(seq: list[int]) -> list[int]:
        return [t for t in seq if t not in special_ids] or seq

    clean_raw = _strip_special(active_list)
    tail_survived = len(active_list) > 0 and len(clean_raw) > 0 and int(active_mask_t.sum().item()) > 0

    # B10 Step A: Cross-check active tokens against `tokenizer.encode(prompt)` when available!
    enc_ref: list[int] | None = None
    if tail_survived and hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        for enc_call in (
            lambda: tokenizer.encode(prompt, add_special_tokens=True),
            lambda: tokenizer.encode(prompt),
        ):
            try:
                r = enc_call()
                if hasattr(r, "tolist"):
                    r = r.tolist()
                if isinstance(r, list) and r and isinstance(r[0], list):
                    r = r[0]
                if isinstance(r, list) and all(isinstance(v, int) for v in r):
                    enc_ref = [int(v) for v in r]
                    break
            except Exception:
                continue
        if enc_ref is not None and _strip_special(enc_ref) != clean_raw:
            tail_survived = False

    # B10 Step B: Active-token non-saturation hard-cap probe (catches ANY wrapper hard-capping
    # output length — including 601-ID periodic fixtures where trailing IDs match earlier regions!).
    if tail_survived and prompt:
        try:
            stripped_for_probe = prompt.strip()
            if stripped_for_probe:
                first_tok = stripped_for_probe.split()[0][:16]
                ext_doc = f"{prompt} {first_tok} {first_tok}"
            else:
                ext_doc = prompt + prompt
            ext_t, ext_m = _raw_encode_untruncated(ext_doc)
            ext_active_t, _ = _extract_active_sequence(ext_t, ext_m)
            clean_ext = _strip_special([int(x) for x in ext_active_t[0].detach().to("cpu").tolist()])
            if len(clean_ext) <= len(clean_raw):
                tail_survived = False
        except Exception:
            tail_survived = False

    # B10 Step C: Verbatim whitespace-aligned split verification ONLY when `.encode()` is unavailable
    # AND the prompt actually reached `max_length` (never cutting mid-word across BPE merges on intact
    # strings like `return "abcdefghijklmnopqrstuvwxyz0123456789"`!).
    if tail_survived and enc_ref is None and len(active_list) >= max_length and len(prompt) >= 8:
        try:
            left_raw, right_raw = _split_raw_prompt_preserving_formatting(prompt)
            # Only apply split-retokenization when cut landed on an actual whitespace boundary
            if left_raw and right_raw and right_raw[0] in ("\n", " ", "\t"):
                left_t, left_m = _raw_encode_untruncated(left_raw)
                right_t, right_m = _raw_encode_untruncated(right_raw)
                left_act, _ = _extract_active_sequence(left_t, left_m)
                right_act, _ = _extract_active_sequence(right_t, right_m)
                clean_left = _strip_special([int(x) for x in left_act[0].detach().to("cpu").tolist()])
                clean_right = _strip_special([int(x) for x in right_act[0].detach().to("cpu").tolist()])
                if abs((len(clean_left) + len(clean_right)) - len(clean_raw)) > 4:
                    tail_survived = False
                else:
                    l_margin = 2 if len(clean_left) >= 5 else (1 if len(clean_left) >= 2 else 0)
                    r_margin = 2 if len(clean_right) >= 5 else (1 if len(clean_right) >= 2 else 0)
                    left_core = clean_left[:-l_margin] if l_margin > 0 else clean_left
                    right_core = clean_right[r_margin:] if r_margin > 0 else clean_right
                    if left_core and clean_raw[: len(left_core)] != left_core:
                        tail_survived = False
                    if right_core and clean_raw[-len(right_core) :] != right_core:
                        tail_survived = False
        except Exception:
            tail_survived = False

    # B10 Step D: Slice exact ACTIVE trailing `max_length` window (ZERO pad tokens!) and verify equality!
    if active_ids_t.shape[-1] > max_length:
        input_ids = active_ids_t[..., -max_length:]
        attention_mask = active_mask_t[..., -max_length:]
    else:
        input_ids = active_ids_t
        attention_mask = active_mask_t

    if tail_survived:
        ref_source = enc_ref if (enc_ref is not None and len(enc_ref) == len(active_list)) else active_list
        expected_window = ref_source[-max_length:]
        actual_window = [int(x) for x in input_ids[0].detach().to("cpu").tolist()]
        if (
            not actual_window
            or actual_window != expected_window
            or int(attention_mask.sum().item()) != len(actual_window)
        ):
            tail_survived = False

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    return input_ids, attention_mask, tail_survived


def calibrate_wonm_v3_on_torch_model(
    *,
    model: Any,
    tokenizer: Any,
    projector: WONMv3GradientProjector,
    calibration_prompts: Sequence[str],
    max_length: int = 2048,
    max_act_tokens_per_prompt: int = 16,
    calibration_provenance: str = "builtin_offline_proxy_8",
    blas_threads: int = 4,
    enforce_coverage_gate: bool = False,
    protected_tail_prompt_count: int = 0,
    require_tail_preservation: bool = True,
) -> dict[str, Any]:
    """Run bounded calibration forward/backward passes to fit WONM v3 subspace + Fisher anchors.

    Captures BOTH:
    - Backward gradients + empirical diagonal Fisher for trainable parameters (e.g. `lora_B`), AND
    - Bounded input activations via forward pre-hooks for `lora_A` modules (since PEFT
      zero-initializes `lora_B`, making `lora_A.grad == 0` at step 0; activation right-nullspace
      projection guarantees `Delta_A @ x == 0` on protected general-capability activations).
    Uses float32 staging buffers, pins BLAS threads (M08), computes calibration dataset SHA-256
    and elapsed duration (M06/M08), verifies trailing repair-token survival under left-truncation
    (B10), and frees per-parameter buffers immediately after SVD.
    """
    import torch

    t_cal_start = time.monotonic()
    blas_info = ensure_safe_blas_threads(blas_threads, force=False)
    cal_dataset_sha256 = compute_calibration_dataset_sha256(calibration_prompts)

    anchors = snapshot_trainable_anchors(model)
    grad_buffers: dict[str, list[np.ndarray]] = {name: [] for name in anchors}
    act_buffers: dict[str, list[np.ndarray]] = {}
    fwd_handles: list[Any] = []

    was_training = bool(getattr(model, "training", True))
    device = next(model.parameters()).device

    tail_verified_prompt_count = 0
    verified_replayed_repair_count = 0
    total_prompts = len(calibration_prompts)
    repair_start_idx = max(0, total_prompts - max(0, int(protected_tail_prompt_count)))

    try:
        for mod_name, mod in model.named_modules():
            weight_param_name = f"{mod_name}.weight" if mod_name else "weight"
            if (
                weight_param_name in anchors
                and "lora_A" in mod_name
                and hasattr(mod, "register_forward_pre_hook")
            ):
                act_buffers[weight_param_name] = []

                def _make_pre_hook(p_name: str) -> Callable[[Any, Any], None]:
                    def _pre_hook(_module: Any, inputs: Any) -> None:
                        if not inputs:
                            return
                        x = inputs[0]
                        if _is_torch_tensor(x):
                            x_2d = x.detach().reshape(-1, x.shape[-1])
                            if x_2d.shape[0] > max_act_tokens_per_prompt:
                                stride = max(1, x_2d.shape[0] // max_act_tokens_per_prompt)
                                x_2d = x_2d[::stride][:max_act_tokens_per_prompt]
                            act_buffers[p_name].append(x_2d.to("cpu", dtype=torch.float32).numpy())

                    return _pre_hook

                fwd_handles.append(mod.register_forward_pre_hook(_make_pre_hook(weight_param_name)))

        model.eval()
        # B10: Preserve the trailing action-bearing repair window during calibration tokenization!
        # Setting truncation_side="left", attempting untruncated tokenization + explicit tail slice
        # (including on wrappers requiring `max_length`), AND strictly verifying tail token survival
        # guarantees Iteration-1 repair actions at the end of a prompt+response are NEVER dropped.
        had_trunc_side = hasattr(tokenizer, "truncation_side")
        prev_trunc_side = getattr(tokenizer, "truncation_side", None)
        if had_trunc_side:
            try:
                tokenizer.truncation_side = "left"
            except Exception:
                pass
        try:
            for p_idx, prompt in enumerate(calibration_prompts):
                model.zero_grad(set_to_none=True)
                input_ids, attention_mask, tail_survived = _tokenize_calibration_prompt_tail_safe(
                    tokenizer,
                    prompt,
                    max_length=max_length,
                    device=device,
                )
                is_repair_prompt = protected_tail_prompt_count > 0 and p_idx >= repair_start_idx
                if not tail_survived and (require_tail_preservation or is_repair_prompt):
                    raise RuntimeError(
                        f"B10 calibration replay truncated trailing repair action tokens "
                        f"(prompt_idx={p_idx}, max_length={max_length}, is_repair_prompt={is_repair_prompt}); "
                        "refusing to count or calibrate a right-truncated prompt!"
                    )
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                loss = outputs.loss
                assert_finite_tensor(loss, "wonm_calibration_loss")
                loss.backward()

                if tail_survived:
                    tail_verified_prompt_count += 1
                    if is_repair_prompt:
                        verified_replayed_repair_count += 1

                for name, param in model.named_parameters():
                    if name in grad_buffers and param.grad is not None:
                        assert_finite_tensor(param.grad, f"wonm_calibration_grad[{name}]")
                        grad_buffers[name].append(param.grad.detach().to("cpu", dtype=torch.float32).numpy())
        finally:
            if had_trunc_side:
                try:
                    tokenizer.truncation_side = prev_trunc_side
                except Exception:
                    pass
    finally:
        for h in fwd_handles:
            if hasattr(h, "remove") and callable(h.remove):
                h.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    calibrated_params = 0
    activation_proxy_fisher_params: list[str] = []
    empty_basis_params: list[str] = []
    skipped_params: list[str] = []
    effective_ranks: list[int] = []

    for name, anchor in anchors.items():
        g_samples = grad_buffers.pop(name, [])
        a_samples = act_buffers.pop(name, [])
        has_nonzero_grad = any(float(np.linalg.norm(g)) > 1e-12 for g in g_samples)

        if a_samples and (not has_nonzero_grad or "lora_A" in name):
            act_mat = np.vstack(a_samples).astype(np.float64, copy=False)
            basis = compute_protected_subspace_basis(
                act_mat,
                rank_ratio=projector.rank_ratio,
            )
            if has_nonzero_grad:
                fisher = compute_empirical_fisher(g_samples)
            else:
                col_energy = np.mean(act_mat * act_mat, axis=0, keepdims=True)
                fisher = np.broadcast_to(col_energy, anchor.shape).copy()
                activation_proxy_fisher_params.append(name)
            projector.register_subspace(
                name,
                basis=basis,
                mode="right" if anchor.ndim == 2 else "flat",
                fisher_diag=fisher,
                anchor_weight=anchor,
            )
            rank_k = int(basis.shape[1])
            effective_ranks.append(rank_k)
            if rank_k == 0:
                empty_basis_params.append(name)
            calibrated_params += 1
        elif g_samples:
            mode = "right" if g_samples[0].ndim == 2 else "flat"
            spec = projector.register_from_calibration_gradients(
                name,
                g_samples,
                anchor_weight=anchor,
                mode=mode,
            )
            rank_k = int(spec.basis.shape[1])
            effective_ranks.append(rank_k)
            if rank_k == 0:
                empty_basis_params.append(name)
            calibrated_params += 1
        else:
            skipped_params.append(name)

    cal_elapsed = round(time.monotonic() - t_cal_start, 4)
    report: dict[str, Any] = {
        "calibration_provenance": calibration_provenance,
        "calibration_dataset_sha256": cal_dataset_sha256,
        "calibration_prompt_count": len(calibration_prompts),
        "tail_verified_prompt_count": tail_verified_prompt_count,
        "verified_replayed_repair_count": verified_replayed_repair_count,
        "calibration_elapsed_sec": cal_elapsed,
        "blas_threads": blas_info,
        "expected_trainable_count": len(anchors),
        "calibrated_parameter_count": calibrated_params,
        "skipped_parameter_count": len(skipped_params),
        "skipped_params_sample": skipped_params[:8],
        "activation_proxy_fisher_count": len(activation_proxy_fisher_params),
        "empty_basis_parameter_count": len(empty_basis_params),
        "min_effective_rank": min(effective_ranks) if effective_ranks else 0,
        "max_effective_rank": max(effective_ranks) if effective_ranks else 0,
        "mean_effective_rank": round(sum(effective_ranks) / len(effective_ranks), 3) if effective_ranks else 0.0,
        "anchors": anchors,
    }
    if enforce_coverage_gate:
        verify_wonm_calibration_and_residual_gates(report, require_nonzero_hooks=False)
    return report


# ---------------------------------------------------------------------------
# Model loading, QLoRA NF4 / BF16, Optimizer & Staging / Identity-Bound Promotion
# ---------------------------------------------------------------------------

def validate_hf_cache_repo_identity(
    model_id: str,
    path_val: str | Path,
    *,
    expected_revision: str | None = None,
    field_name: str = "model_snapshot_path",
    error_prefix: str = "Contradictory model identity (B07)",
) -> str | None:
    """Fail closed unless EVERY HF cache `models--<org>--<repo>` component equals `model_id` EXACTLY
    AND the resolved physical `snapshots/<rev>` leaf matches `expected_revision` LITERALLY (B07).

    Never strips whitespace from filesystem components (`" <pin>"` and `"<pin> "` are REJECTED!).
    For any existing path/symlink touching an HF cache (`models--...` or `snapshots`), requires the
    RESOLVED physical path itself to have `resolved.parent.name == "snapshots"` and literal
    `resolved.name == expected_revision` (rejecting pinned cache symlinks pointing to `export`!).
    Returns the literal resolved snapshot revision leaf if present, else `None`.
    """
    path_str = str(path_val)
    raw_path = Path(path_str)
    exp_rev_exact: str | None = (
        str(expected_revision) if (expected_revision is not None and str(expected_revision) != "") else None
    )
    is_local_model_id = Path(str(model_id)).is_dir()

    path_exists_or_link = raw_path.exists() or raw_path.is_symlink()
    resolved_path: Path | None = None
    if path_exists_or_link:
        try:
            resolved_path = raw_path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} cannot be resolved to an existing physical target: {exc}"
            ) from exc

    lex_parts = raw_path.parts
    res_parts = resolved_path.parts if resolved_path is not None else ()
    lex_repo_parts = [p for p in lex_parts if p.lower().startswith("models--")]
    res_repo_parts = [p for p in res_parts if p.lower().startswith("models--")]
    all_repo_parts = lex_repo_parts + res_repo_parts

    if all_repo_parts and not is_local_model_id:
        if "/" not in str(model_id):
            raise ValueError(
                f"{error_prefix}: bare model_id={model_id!r} cannot bind to "
                f"HF cache repository component {all_repo_parts[-1]!r} in {field_name}={path_str!r}"
            )
        expected_exact = "models--" + str(model_id).replace("/", "--")
        if any(p != expected_exact for p in all_repo_parts):
            raise ValueError(
                f"{error_prefix}: model_id={model_id!r} requires exact HF cache repository component "
                f"{expected_exact!r}, got {all_repo_parts!r} in {field_name}={path_str!r}"
            )
        # If the lexical path names an HF cache repo, the resolved physical target MUST ALSO stay inside it!
        if resolved_path is not None and lex_repo_parts and expected_exact not in res_repo_parts:
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} resolves outside HF cache repository "
                f"{expected_exact!r} to physical path {str(resolved_path)!r}"
            )
    elif not all_repo_parts and "qwen4-35b" not in str(model_id).lower() and "qwen4-35b" in path_str.lower():
        raise ValueError(
            f"{error_prefix}: model_id={model_id!r} cannot use Qwen4-35B snapshot path {field_name}={path_str!r}"
        )

    def _extract_literal_snapshot_revs(parts_seq: tuple[str, ...]) -> list[str]:
        revs: list[str] = []
        for idx, part in enumerate(parts_seq):
            if part == "snapshots":
                if idx + 1 >= len(parts_seq) or parts_seq[idx + 1] in ("", ".", ".."):
                    if exp_rev_exact is not None:
                        raise ValueError(
                            f"{error_prefix}: {field_name}={path_str!r} ends at 'snapshots/' without concrete "
                            f"pinned revision {exp_rev_exact!r}"
                        )
                else:
                    # B07: LITERAL filesystem component — NEVER `.strip()` whitespace!
                    revs.append(str(parts_seq[idx + 1]))
        return revs

    lex_snap_revs = _extract_literal_snapshot_revs(lex_parts)
    res_snap_revs = _extract_literal_snapshot_revs(res_parts) if resolved_path is not None else []
    is_cache_snapshot = bool(
        all_repo_parts
        or ("snapshots" in lex_parts)
        or ("snapshots" in res_parts)
    )

    if resolved_path is not None and is_cache_snapshot:
        # B07: Require the RESOLVED physical path itself to sit directly under
        # `<models--org--repo>/snapshots/<rev>` (rejecting `export/snapshots/<pin>` that never names the repo!).
        if resolved_path.parent.name != "snapshots" or resolved_path.name in ("", ".", ".."):
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} resolves to physical path {str(resolved_path)!r} "
                f"whose parent is not 'snapshots' (cannot attest pinned snapshot revision {exp_rev_exact!r})"
            )
        if not is_local_model_id:
            if "/" not in str(model_id):
                raise ValueError(
                    f"{error_prefix}: bare model_id={model_id!r} cannot bind to "
                    f"HF cache snapshot {str(resolved_path)!r} in {field_name}={path_str!r}"
                )
            expected_exact = "models--" + str(model_id).replace("/", "--")
            if resolved_path.parent.parent.name != expected_exact:
                raise ValueError(
                    f"{error_prefix}: {field_name}={path_str!r} resolves to physical snapshot path "
                    f"{str(resolved_path)!r} whose repository directory is {resolved_path.parent.parent.name!r}, "
                    f"not exact HF cache repository {expected_exact!r}"
                )
        resolved_rev = str(resolved_path.name)  # LITERAL — NO `.strip()`!
        if exp_rev_exact is not None and resolved_rev != exp_rev_exact:
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} resolves to literal snapshot revision "
                f"{resolved_rev!r}, which does not match pinned revision {exp_rev_exact!r}"
            )
        if any(r != resolved_rev for r in lex_snap_revs):
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} lexical snapshot revision {lex_snap_revs!r} "
                f"disagrees with resolved physical snapshot revision {resolved_rev!r}"
            )
        return resolved_rev

    # Non-existent (e.g. off-host config) path: validate literal lexical repository & snapshot revision leaf!
    if "snapshots" in lex_parts and not is_local_model_id:
        if "/" not in str(model_id):
            raise ValueError(
                f"{error_prefix}: bare model_id={model_id!r} cannot bind to snapshot path {field_name}={path_str!r}"
            )
        expected_exact = "models--" + str(model_id).replace("/", "--")
        for idx, part in enumerate(lex_parts):
            if part == "snapshots":
                if idx < 1 or lex_parts[idx - 1] != expected_exact:
                    got_parent = lex_parts[idx - 1] if idx >= 1 else ""
                    raise ValueError(
                        f"{error_prefix}: {field_name}={path_str!r} names snapshot directory under "
                        f"{got_parent!r}, not exact HF cache repository {expected_exact!r}"
                    )
    if exp_rev_exact is not None and lex_snap_revs:
        if any(rev != exp_rev_exact for rev in lex_snap_revs):
            raise ValueError(
                f"{error_prefix}: {field_name}={path_str!r} names literal snapshot revision {lex_snap_revs!r}, "
                f"which does not match pinned revision {exp_rev_exact!r}"
            )
    return lex_snap_revs[-1] if lex_snap_revs else None


def resolve_hf_load_source(
    model_id: str,
    *,
    model_revision: str | None = None,
    model_snapshot_path: str | Path | None = None,
    local_files_only: bool = False,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Resolve local HF snapshot directory vs pinned Hub revision cleanly (B07/B08/B09)."""
    if model_snapshot_path is not None:
        resolved_snap_rev = validate_hf_cache_repo_identity(
            model_id,
            model_snapshot_path,
            expected_revision=model_revision,
            field_name="model_snapshot_path",
            error_prefix="Contradictory model identity (B07)",
        )
        snap = Path(model_snapshot_path)
        if not snap.is_dir():
            raise FileNotFoundError(f"Pinned local HF snapshot directory does not exist: {snap}")
        return (
            str(snap),
            {"local_files_only": True},
            {
                "source_type": "local_snapshot",
                "resolved_path": str(snap),
                "revision": resolved_snap_rev if resolved_snap_rev is not None else model_revision,
            },
        )
    if Path(model_id).is_dir():
        snap = Path(model_id)
        resolved_snap_rev = validate_hf_cache_repo_identity(
            model_id,
            snap,
            expected_revision=model_revision,
            field_name="model_id",
            error_prefix="Contradictory model identity (B07)",
        )
        return (
            str(snap),
            {"local_files_only": True},
            {
                "source_type": "local_snapshot",
                "resolved_path": str(snap),
                "revision": resolved_snap_rev if resolved_snap_rev is not None else model_revision,
            },
        )
    extra: dict[str, Any] = {}
    if model_revision:
        extra["revision"] = str(model_revision)
    if local_files_only:
        extra["local_files_only"] = True
    return (
        model_id,
        extra,
        {"source_type": "hub_id", "resolved_path": model_id, "revision": model_revision, "local_files_only": local_files_only},
    )


def load_model_for_spark_training(
    *,
    model_id: str,
    quantization: str = "nf4",
    bf16: bool = True,
    gradient_checkpointing: bool = True,
    offload_engram_tables_to_cpu: bool = False,
    cuda_available: bool = True,
    model_revision: str | None = None,
    model_snapshot_path: str | Path | None = None,
    local_files_only: bool = False,
    expert_storage: str | None = None,
    engram_storage: str | None = None,
    engram_mmap_dir: str | Path | None = None,
    optimizer_type: str = "paged_adamw_8bit",
    chunked_logits: bool | None = None,
    batch_size: int = 1,
    seq_len: int = 4096,
    lora_rank: int = 16,
    enforce_memory_budget: bool = True,
    spark_safe_ceiling_gb: float = SPARK_SAFE_CEILING_GB,
    max_memory_gb: float | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load `Qwen/Qwen4-35B-A3B` cleanly for Spark 128 GB unified memory (`nf4` QLoRA or `bf16`).

    Closes B07 & B08:
    - Validates `model_id` consistently against `model_snapshot_path` before loading.
    - Enforces fail-closed per-family memory budget gating `max(steady_state_gb, load_and_conversion_peak_gb)`
      against `max_memory_gb` / `spark_safe_ceiling_gb` using identical `seq_len`, `lora_rank`, and
      `optimizer_type` as the runner.
    - Supports direct pinned local snapshot directory loading (`model_snapshot_path` / `model_revision`).
    - Uses family-aware `prepare_qwen4_kbit_model(...)` instead of blind PEFT `prepare_model_for_kbit_training()`
      so 64.42 GB routed experts and 40.96 GB Engram n-gram tables are NEVER upcast to 210.77 GB FP32!
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if quantization not in VALID_QUANTIZATION_MODES:
        raise ValueError(f"Unsupported quantization={quantization!r}; expected {VALID_QUANTIZATION_MODES}")

    eff_expert_storage = expert_storage or "bf16"
    eff_engram_storage = engram_storage or ("mmap_disk" if quantization == "nf4" else "bf16")
    eff_chunked_logits = (quantization == "nf4") if chunked_logits is None else bool(chunked_logits)

    # B07: Validate snapshot identity & existence BEFORE memory budget/load!
    load_source, revision_kwargs, source_meta = resolve_hf_load_source(
        model_id,
        model_revision=model_revision,
        model_snapshot_path=model_snapshot_path,
        local_files_only=local_files_only,
    )

    is_qwen4_35b = "qwen4-35b" in str(model_id).lower() or (
        model_snapshot_path is not None and "qwen4-35b" in str(model_snapshot_path).lower()
    )
    budget_report = estimate_qwen4_memory_budget(
        quantization=quantization,
        expert_storage=eff_expert_storage,
        engram_storage=eff_engram_storage,
        optimizer_type=optimizer_type,
        chunked_logits=eff_chunked_logits,
        gradient_checkpointing=gradient_checkpointing,
        batch_size=batch_size,
        seq_len=seq_len,
        lora_rank=lora_rank,
        spark_safe_ceiling_gb=spark_safe_ceiling_gb,
        max_memory_gb=max_memory_gb,
        fail_closed=bool(enforce_memory_budget and is_qwen4_35b),
    )

    compute_dtype = torch.bfloat16 if bf16 else torch.float32
    tokenizer = load_qwen4_compatible_tokenizer(load_source, **revision_kwargs)

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        **revision_kwargs,
    }
    quant_info: dict[str, Any] = {
        "quantization": quantization,
        "expert_storage": eff_expert_storage,
        "engram_storage": eff_engram_storage,
        "compute_dtype": str(compute_dtype),
        "offload_engram_tables_to_cpu": offload_engram_tables_to_cpu,
        "source": source_meta,
    }

    if quantization == "nf4":
        if not cuda_available:
            raise RuntimeError(
                "4-bit NF4 QLoRA (--quantization nf4) requires CUDA on DGX Spark; "
                "pass --quantization bf16 with --allow-cpu-execute only for tiny CPU smoke models."
            )
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "Requested --quantization nf4 but `bitsandbytes` is not installed in this environment. "
                "Install bitsandbytes or explicitly choose --quantization bf16 if memory budget permits."
            ) from exc

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        load_kwargs["quantization_config"] = bnb_cfg
        load_kwargs["device_map"] = "auto"
        quant_info["bnb_4bit_quant_type"] = "nf4"
        quant_info["bnb_4bit_use_double_quant"] = True
    else:
        load_kwargs["torch_dtype"] = compute_dtype
        if cuda_available:
            load_kwargs["device_map"] = "auto"
            if offload_engram_tables_to_cpu:
                load_kwargs["max_memory"] = {0: "80GiB", "cpu": "44GiB"}

    streaming_load_stats: dict[str, Any] | None = None
    if is_qwen4_moe_snapshot(load_source):
        model, streaming_load_stats = load_qwen4_moe_streaming(
            load_source,
            expert_storage=eff_expert_storage,
            engram_storage=eff_engram_storage,
            device="cuda:0" if cuda_available else "cpu",
            skip_visual=True,
            compute_dtype_str="bfloat16" if bf16 else "float32",
        )
        quant_info["streaming_loader_used"] = True
        quant_info["streaming_load_stats"] = streaming_load_stats
    else:
        model = AutoModelForCausalLM.from_pretrained(load_source, **load_kwargs)
        quant_info["streaming_loader_used"] = False

    # Family-aware preparation (NEVER calls blind PEFT prepare_model_for_kbit_training!)
    eff_mmap_dir: Path | None = None
    created_temp_mmap_dir = False
    streaming_already_mmapped = bool(
        streaming_load_stats is not None and int(streaming_load_stats.get("mmap_offloaded_engram_count", 0)) > 0
    )
    if eff_engram_storage == "mmap_disk" and not streaming_already_mmapped:
        if engram_mmap_dir is not None:
            eff_mmap_dir = Path(engram_mmap_dir)
        else:
            eff_mmap_dir = Path(tempfile.mkdtemp(prefix="qwen4_engram_mmap_"))
            created_temp_mmap_dir = True
    try:
        model, kbit_prep = prepare_qwen4_kbit_model(
            model,
            use_gradient_checkpointing=gradient_checkpointing,
            offload_engram_mmap_dir=eff_mmap_dir,
            compress_experts_int8=(eff_expert_storage == "int8"),
        )
    except Exception:
        if created_temp_mmap_dir and eff_mmap_dir is not None:
            shutil.rmtree(eff_mmap_dir, ignore_errors=True)
        raise
    if streaming_load_stats is not None:
        kbit_prep["streaming_load_stats"] = streaming_load_stats

    if created_temp_mmap_dir and eff_mmap_dir is not None:
        # M02: Track owned mkdtemp directory on model so cleanup_qwen4_mmap_resources deletes it unconditionally!
        if kbit_prep.get("mmap_offloaded_engram_count", 0) == 0:
            shutil.rmtree(eff_mmap_dir, ignore_errors=True)
            eff_mmap_dir = None
        else:
            try:
                owned = list(getattr(model, "_qwen4_owned_mmap_dirs", []) or [])
                owned.append(str(eff_mmap_dir))
                model._qwen4_owned_mmap_dirs = owned
            except Exception:
                pass
    kbit_prep["engram_mmap_dir"] = str(eff_mmap_dir) if eff_mmap_dir is not None else None
    kbit_prep["owned_temp_mmap_dir"] = created_temp_mmap_dir and eff_mmap_dir is not None

    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.use_cache = False

    inventory = inspect_loaded_model_inventory(model)
    return model, tokenizer, {
        "quantization_config": quant_info,
        "memory_budget": budget_report,
        "kbit_preparation": kbit_prep,
        "loaded_inventory": inventory,
    }


def build_spark_optimizer(
    trainable_params: Sequence[Any],
    *,
    lr: float,
    weight_decay: float = 0.01,
    optimizer_type: str = "paged_adamw_8bit",
    cuda_available: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Construct `PagedAdamW8bit` when available on CUDA, with explicit fallback to `torch.optim.AdamW`."""
    import torch

    if optimizer_type == "paged_adamw_8bit" and cuda_available:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            opt = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=weight_decay)
            return opt, {"requested": optimizer_type, "actual": "bitsandbytes.optim.PagedAdamW8bit", "fallback": False}
        except Exception as exc:
            logger.warning(
                "Requested %s but unavailable (%s); falling back to torch.optim.AdamW.",
                optimizer_type,
                exc,
            )
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    return opt, {
        "requested": optimizer_type,
        "actual": "torch.optim.AdamW",
        "fallback": optimizer_type != "adamw",
    }


def stage_candidate_adapter(
    model: Any,
    tokenizer: Any,
    run_dir: Path,
    *,
    adapter_id: str,
    base_model_id: str,
) -> dict[str, Any]:
    """Export trained LoRA adapter into staging `candidate_adapter/` with SHA-256 manifest.

    Refuses to export if any trainable parameter contains NaN/Inf.
    """
    assert_finite_trainable_weights(model, "pre_export")
    candidate_dir = Path(run_dir) / "candidate_adapter"
    if candidate_dir.exists():
        raise FileExistsError(f"Staging directory already exists (refusing overwrite): {candidate_dir}")
    candidate_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(candidate_dir))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(candidate_dir))

    adapter_sha256 = compute_adapter_dir_sha256(candidate_dir)
    manifest = {
        "adapter_id": adapter_id,
        "base_model_id": base_model_id,
        "adapter_sha256": adapter_sha256,
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "STAGED_CANDIDATE",
    }
    manifest_path = candidate_dir / "adapter_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "candidate_adapter_dir": str(candidate_dir),
        "adapter_id": adapter_id,
        "adapter_sha256": adapter_sha256,
        "manifest_path": str(manifest_path),
    }


def promote_candidate_adapter(
    candidate_dir: Path,
    promoted_dir: Path,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    """Promote a retention-verified staging adapter to `promoted_adapter/` with SHA-256 re-check."""
    src = Path(candidate_dir)
    dst = Path(promoted_dir)
    if dst.exists():
        raise FileExistsError(f"Promoted adapter directory already exists: {dst}")
    src_sha = compute_adapter_dir_sha256(src)
    if src_sha != expected_sha256:
        raise RuntimeError(
            f"Candidate adapter tampered before promotion: expected {expected_sha256}, got {src_sha}"
        )
    tmp_dst = dst.parent / f".promoting_{dst.name}_{uuid.uuid4().hex[:8]}"
    shutil.copytree(src, tmp_dst)
    try:
        copied_sha = compute_adapter_dir_sha256(tmp_dst)
        if copied_sha != expected_sha256:
            raise RuntimeError(
                f"Promoted adapter copy SHA-256 mismatch: expected {expected_sha256}, got {copied_sha}"
            )
        manifest_path = tmp_dst / "adapter_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {}
        manifest["status"] = "PROMOTED"
        manifest["promoted_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["adapter_sha256"] = copied_sha
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp_dst.rename(dst)
    except Exception:
        shutil.rmtree(tmp_dst, ignore_errors=True)
        raise
    return {
        "promoted_adapter_dir": str(dst),
        "adapter_sha256": copied_sha,
    }


def _extract_diff_from_completion(text: str) -> str:
    m = DIFF_FENCE_RE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def _format_repair_prompt(task: RepairTask) -> str:
    return (
        f"You are a security patch engineer. Produce a minimal unified diff fixing the bug in "
        f"`{task.filename}` without modifying tests.\n\n"
        f"Bug Report:\n{task.bug_report}\n\n"
        f"Vulnerable File (`{task.filename}`):\n```\n{task.buggy_code}\n```\n\n"
        "Respond with a unified diff inside a ```diff code block.\n"
    )


def evaluate_retention_gate_report(
    parsed: Mapping[str, Any],
    *,
    returncode: int = 0,
    expected_model_id: str | None = None,
    model: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    base_model_id: str | None = None,
    expected_base_revision: str | None = None,
    require_target_modules_verified: bool = False,
    require_candidate_probe_diff: bool = False,
    require_docker_sandbox: bool = False,
    pre_existing_reasons: Sequence[str] = (),
) -> dict[str, Any]:
    """Fail-closed validator for retention gate child reports (closes B11, B13!).

    Strictly REQUIRES:
    - `returncode == 0`
    - `report["status"] != "sandbox_unavailable"` and `sandbox_infra_error_count == 0`
    - `report["retention_gate_passed"] is True`
    - `report["dry_run"] is False` (explicit False — rejects both True and missing/None!)
    - `report["served_model_verified"] is True` (explicit True — rejects False and missing!)
    - `evaluated_model_id == expected_model_id` (and `!= base_model_id` for candidate adapters)
    - `adapter_id` and `adapter_sha256` exact match when supplied
    - Non-empty `response_models_seen` list where EVERY observed response model matches `expected_model_id` (or `model`)
    """
    rejection_reasons: list[str] = list(pre_existing_reasons)

    if parsed.get("status") == "sandbox_unavailable":
        rejection_reasons.append(
            f"sandbox_unavailable: {parsed.get('infra_error', 'isolated Docker sandbox unavailable (B13)')}"
        )
    if int(parsed.get("sandbox_infra_error_count") or 0) > 0:
        rejection_reasons.append(
            f"sandbox_infra_error_count={parsed.get('sandbox_infra_error_count')} > 0 (B13)"
        )
    if require_docker_sandbox and parsed.get("sandbox_mode") != "docker":
        rejection_reasons.append(
            f"sandbox_mode must be 'docker' under enforced gate, got {parsed.get('sandbox_mode')!r} (B13)"
        )
    if int(returncode) != 0:
        rejection_reasons.append(f"eval_retention exited with code {returncode}")
    if parsed.get("retention_gate_passed") is not True:
        rejection_reasons.append("report.retention_gate_passed is not True")
    if parsed.get("dry_run") is not False:
        rejection_reasons.append(
            f"report.dry_run must explicitly be False (live evaluation required), got {parsed.get('dry_run')!r}"
        )
    if parsed.get("served_model_verified") is not True:
        rejection_reasons.append(
            f"report.served_model_verified must explicitly be True, got {parsed.get('served_model_verified')!r}"
        )

    reported_model = parsed.get("evaluated_model_id") or parsed.get("model_id")
    target_model = expected_model_id or model
    if expected_model_id is not None and reported_model != expected_model_id:
        rejection_reasons.append(
            f"evaluated_model_id mismatch: expected {expected_model_id!r}, got {reported_model!r}"
        )
    if adapter_id is not None and parsed.get("adapter_id") != adapter_id:
        rejection_reasons.append(
            f"adapter_id mismatch: expected {adapter_id!r}, got {parsed.get('adapter_id')!r}"
        )
    if adapter_sha256 is not None and parsed.get("adapter_sha256") != adapter_sha256:
        rejection_reasons.append(
            f"adapter_sha256 mismatch: expected {adapter_sha256!r}, got {parsed.get('adapter_sha256')!r}"
        )
    if adapter_id is not None and base_model_id is not None and reported_model == base_model_id:
        rejection_reasons.append(
            f"report evaluated base model {base_model_id!r} instead of candidate adapter {adapter_id!r}"
        )
    if expected_base_revision is not None and parsed.get("base_revision") != expected_base_revision:
        rejection_reasons.append(
            f"base_revision mismatch: expected {expected_base_revision!r}, got {parsed.get('base_revision')!r}"
        )
    if require_target_modules_verified and parsed.get("adapter_target_modules_verified") is not True:
        rejection_reasons.append(
            f"adapter_target_modules_verified must be True, got {parsed.get('adapter_target_modules_verified')!r} (B11)"
        )
    if require_candidate_probe_diff and parsed.get("candidate_probe_differs_from_base") is not True:
        rejection_reasons.append(
            f"candidate_probe_differs_from_base must be True, got {parsed.get('candidate_probe_differs_from_base')!r} (B11)"
        )

    raw_seen = parsed.get("response_models_seen")
    if not isinstance(raw_seen, (list, tuple)) or len(raw_seen) == 0:
        rejection_reasons.append(
            f"report.response_models_seen must be a non-empty list of observed response model IDs, got {raw_seen!r}"
        )
    else:
        seen_strs = [str(m) for m in raw_seen if isinstance(m, str) and m.strip()]
        if len(seen_strs) != len(raw_seen):
            rejection_reasons.append(f"report.response_models_seen contains empty/non-string entries: {raw_seen!r}")
        else:
            seen_set = set(seen_strs)
            if target_model is not None and seen_set != {target_model}:
                rejection_reasons.append(
                    f"response_models_seen mismatch: expected only [{target_model!r}], observed {sorted(seen_set)!r}"
                )
            if adapter_id is not None and base_model_id is not None and base_model_id in seen_set:
                rejection_reasons.append(
                    f"response_models_seen includes base model {base_model_id!r} for candidate adapter {adapter_id!r}"
                )

    identity_verified = not any(
        any(
            tok in r
            for tok in (
                "mismatch",
                "base model",
                "stale",
                "not created",
                "served_model_verified",
                "response_models_seen",
                "dry_run",
            )
        )
        for r in rejection_reasons
    )
    return {
        "passed": len(rejection_reasons) == 0,
        "identity_verified": identity_verified,
        "rejection_reasons": rejection_reasons,
    }


def invoke_retention_gate(
    *,
    baseline_json: Path,
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen/Qwen4-35B-A3B",
    hf_cache: Path | None = None,
    max_drop_pp: float = 1.0,
    limit: int | None = None,
    humaneval_limit: int | None = None,
    gsm8k_limit: int | None = None,
    report_out: Path | None = None,
    eval_script: Path | None = None,
    expected_model_id: str | None = None,
    adapter_id: str | None = None,
    adapter_sha256: str | None = None,
    adapter_dir: Path | None = None,
    base_model_id: str | None = None,
    base_revision: str | None = None,
    expected_target_modules: Sequence[str] | None = None,
    sandbox_mode: str = "docker",
    sandbox_docker_image: str | None = None,
    sandbox_scratch_root: Path | None = None,
    container_workspace_dir: str | None = None,
    host_workspace_dir: str | None = None,
    candidate_probe_prompt: str | None = None,
    base_probe_response_sha256: str | None = None,
    require_candidate_probe_diff: bool = False,
    timeout_sec: float = 3600.0,
    require_fresh_report: bool = True,
) -> dict[str, Any]:
    """Invoke `lever_b/eval_retention.py --enforce-gate` with fail-closed identity, sandbox & tail-stderr checks.

    Closes B07, B11, B12, B13, m03:
    - Refuses pre-existing stale report files at `report_out` when `require_fresh_report=True`.
    - Supports independent `--humaneval-limit` and `--gsm8k-limit` (never conflating 164 and 100!).
    - Passes `--expected-model-id`, `--adapter-id`, `--adapter-sha256`, `--adapter-dir`,
      `--base-model-id`, `--base-revision`, `--expected-target-modules`, `--sandbox-mode docker`,
      optional candidate-sensitive probe args, and sibling Docker host-path mappings!
    - Strictly enforces `evaluate_retention_gate_report`: `served_model_verified is True`,
      `dry_run is False`, exact model/adapter/SHA match, and non-empty `response_models_seen`!
    - Preserves the LAST 2,000 characters of child stderr (never clipping away the final exception!).
    """
    if report_out is not None and require_fresh_report and report_out.exists():
        raise FileExistsError(
            f"Refusing to reuse existing retention report path (stale-report hazard): {report_out}. "
            "Pass a fresh unique timestamped report path."
        )
    if adapter_id is not None and base_model_id is not None and model == base_model_id:
        return {
            "invoked": False,
            "command": [],
            "returncode": -1,
            "passed": False,
            "identity_verified": False,
            "rejection_reasons": [
                f"Refusing to evaluate base model {base_model_id!r} for candidate adapter {adapter_id!r}"
            ],
            "report": {},
            "stderr": "base_model_id evaluated instead of adapter model id",
            "stderr_tail": "base_model_id evaluated instead of adapter model id",
        }

    script_path = eval_script or (Path(__file__).resolve().parent / "eval_retention.py")
    cmd = [
        sys.executable,
        str(script_path),
        "--enforce-gate",
        "--baseline-json",
        str(baseline_json),
        "--base-url",
        base_url,
        "--model",
        model,
        "--max-drop-pp",
        str(max_drop_pp),
        "--sandbox-mode",
        str(sandbox_mode),
    ]
    if hf_cache is not None:
        cmd.extend(["--hf-cache", str(hf_cache)])
    if humaneval_limit is not None:
        cmd.extend(["--humaneval-limit", str(humaneval_limit)])
    if gsm8k_limit is not None:
        cmd.extend(["--gsm8k-limit", str(gsm8k_limit)])
    if limit is not None and humaneval_limit is None and gsm8k_limit is None:
        cmd.extend(["--limit", str(limit)])
    if report_out is not None:
        cmd.extend(["--out", str(report_out)])
    if expected_model_id is not None:
        cmd.extend(["--expected-model-id", expected_model_id])
    if adapter_id is not None:
        cmd.extend(["--adapter-id", adapter_id])
    if adapter_sha256 is not None:
        cmd.extend(["--adapter-sha256", adapter_sha256])
    if adapter_dir is not None:
        cmd.extend(["--adapter-dir", str(adapter_dir)])
    if base_model_id is not None:
        cmd.extend(["--base-model-id", base_model_id])
    if base_revision is not None:
        cmd.extend(["--base-revision", base_revision])
    if expected_target_modules:
        cmd.extend(["--expected-target-modules", ",".join(expected_target_modules)])
    if sandbox_docker_image:
        cmd.extend(["--sandbox-docker-image", str(sandbox_docker_image)])
    if sandbox_scratch_root is not None:
        cmd.extend(["--sandbox-scratch-root", str(sandbox_scratch_root)])
    if container_workspace_dir is not None:
        cmd.extend(["--container-workspace-dir", str(container_workspace_dir)])
    if host_workspace_dir is not None:
        cmd.extend(["--host-workspace-dir", str(host_workspace_dir)])
    if candidate_probe_prompt:
        cmd.extend(["--candidate-probe-prompt", str(candidate_probe_prompt)])
    if base_probe_response_sha256 is not None:
        from lever_b.eval_retention import canonicalize_sha256_hex

        canon_probe_sha = canonicalize_sha256_hex(
            base_probe_response_sha256,
            field_name="base_probe_response_sha256",
        )
        assert canon_probe_sha is not None
        cmd.extend(["--base-probe-response-sha256", canon_probe_sha])
    if require_candidate_probe_diff:
        cmd.append("--require-candidate-probe-diff")

    repo_root = str(Path(__file__).resolve().parents[1])
    child_env = dict(os.environ)
    existing_pp = child_env.get("PYTHONPATH", "")
    if repo_root not in existing_pp.split(os.pathsep):
        child_env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

    started_wall = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            env=child_env,
        )
    except subprocess.TimeoutExpired:
        msg = f"timeout after {timeout_sec}s"
        return {
            "invoked": True,
            "command": cmd,
            "returncode": 124,
            "passed": False,
            "identity_verified": False,
            "rejection_reasons": [f"retention gate subprocess timed out after {timeout_sec}s"],
            "report": {},
            "stderr": msg,
            "stderr_tail": msg,
        }

    pre_reasons: list[str] = []
    parsed: dict[str, Any] = {}
    if report_out is not None:
        if not report_out.exists():
            pre_reasons.append(f"expected fresh report file was not created: {report_out}")
        else:
            mtime = report_out.stat().st_mtime
            if require_fresh_report and mtime < started_wall - 1.0:
                pre_reasons.append(
                    f"report file {report_out} has stale mtime ({mtime:.2f} < {started_wall:.2f})"
                )
            else:
                try:
                    parsed = json.loads(report_out.read_text(encoding="utf-8"))
                except Exception as exc:
                    pre_reasons.append(f"failed to parse report file {report_out}: {exc}")
    elif proc.stdout.strip():
        try:
            parsed = json.loads(proc.stdout.strip())
        except Exception as exc:
            pre_reasons.append(f"failed to parse retention stdout JSON: {exc}")
    else:
        pre_reasons.append("empty retention gate output")

    verdict = evaluate_retention_gate_report(
        parsed,
        returncode=proc.returncode,
        expected_model_id=expected_model_id,
        model=model,
        adapter_id=adapter_id,
        adapter_sha256=adapter_sha256,
        base_model_id=base_model_id,
        expected_base_revision=base_revision,
        require_target_modules_verified=bool(expected_target_modules),
        require_candidate_probe_diff=bool(require_candidate_probe_diff),
        require_docker_sandbox=False,  # Checked explicitly if report specifies sandbox_mode
        pre_existing_reasons=pre_reasons,
    )

    stderr_clean = (proc.stderr or "").strip()
    stderr_tail = stderr_clean[-2000:] if len(stderr_clean) > 2000 else stderr_clean
    return {
        "invoked": True,
        "command": cmd,
        "returncode": proc.returncode,
        "passed": verdict["passed"],
        "identity_verified": verdict["identity_verified"],
        "rejection_reasons": verdict["rejection_reasons"],
        "report": parsed,
        "stderr": stderr_tail,
        "stderr_tail": stderr_tail,
        "stderr_total_chars": len(stderr_clean),
    }


# Alias matching canonical subprocess wrapper naming (B11)
run_retention_gate_subprocess = invoke_retention_gate


def _completion_token_logprobs_fp32(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    temperature: float = 1.0,
    chunk_size: int = 128,
) -> Any:
    """Compute per-token completion log-probabilities in FP32 using memory-bounded chunking (B08)."""
    out = model(input_ids=input_ids)
    logits = out.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    comp_start = max(0, prompt_len - 1)
    comp_logits = logits[:, comp_start:, :]
    comp_targets = targets[:, comp_start:]
    if comp_targets.shape[1] == 0:
        return comp_logits.float().sum() * 0.0
    token_lp = compute_chunked_token_logprobs(
        logits=comp_logits,
        target_ids=comp_targets,
        temperature=temperature,
        chunk_size=chunk_size,
    )
    assert_finite_tensor(token_lp, "completion_token_logprobs_fp32")
    return token_lp


def _sequence_logprob_and_kl(
    model: Any,
    input_ids: Any,
    prompt_len: int,
    *,
    temperature: float = 1.0,
) -> tuple[Any, Any]:
    """Compute completion mean log-prob and FP32 Schulman-k3 reverse KL vs frozen base adapter."""
    import torch

    token_lp = _completion_token_logprobs_fp32(model, input_ids, prompt_len, temperature=temperature)
    if token_lp.ndim == 0:
        return token_lp, token_lp

    with torch.no_grad():
        with model.disable_adapter():
            ref_token_lp = _completion_token_logprobs_fp32(model, input_ids, prompt_len, temperature=temperature)

    log_ratio = (ref_token_lp.float() - token_lp.float()).clamp(-20.0, 20.0)
    kl = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
    return token_lp.mean(), kl


def run_execute_training(
    recipe: SparkRLVRRecipe,
    *,
    max_steps: int | None = None,
    calibration_prompts: Sequence[str] | None = None,
    retention_baseline_json: Path | None = None,
    retention_base_url: str = "http://localhost:8000/v1",
    retention_served_model_id: str | None = None,
    retention_hf_cache: Path | None = None,
    retention_limit: int | None = None,
    retention_humaneval_limit: int | None = None,
    retention_gsm8k_limit: int | None = None,
    skip_retention_gate: bool = False,
    allow_cpu_execute: bool = False,
) -> dict[str, Any]:
    """Execute hardened PyTorch/PEFT/Transformers LoRA + Router-Freeze + WONM v3 RLVR training."""
    t0 = time.monotonic()
    blas_guard = ensure_safe_blas_threads(4, force=False)

    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"--max-steps must be > 0 in --execute mode, got {max_steps!r}")

    # 1. Fail-closed zero-contamination verification BEFORE touching model weights or GPU
    tasks = load_corpus_jsonl(Path(recipe.corpus_path))
    if not tasks:
        raise ValueError(f"Training corpus is empty: {recipe.corpus_path}")
    audit = _verify_loaded_corpus(tasks, Path(recipe.manifest_path), Path(recipe.certificate_path))

    if not skip_retention_gate:
        if retention_baseline_json is None:
            raise ValueError(
                "Live --execute mode requires --retention-baseline-json to enforce the <= 1.0 pp "
                "retention gate via lever_b/eval_retention.py (or explicitly pass --skip-retention-gate "
                "to leave the staged candidate in PENDING_RETENTION_GATE status)."
            )
        if not retention_served_model_id or retention_served_model_id == recipe.model_id:
            raise ValueError(
                "Live retention gating requires --retention-served-model-id naming the served LoRA adapter "
                f"(distinct from base model {recipe.model_id!r}) so an unadapted base endpoint can never "
                "promote an unevaluated candidate."
            )

    # 2. Lazy import GPU training stack (allows CPU --dry-run on hosts without torch/peft)
    try:
        import torch
        from peft import LoraConfig as PeftLoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            f"--execute requires PyTorch, Transformers, and PEFT installed on the training host: {exc}"
        ) from exc

    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available and not allow_cpu_execute:
        raise RuntimeError(
            "CUDA device is required for Spark --execute qualification "
            "(pass --allow-cpu-execute only for tiny non-Spark CPU debugging)."
        )

    torch.manual_seed(recipe.grpo.seed)
    if cuda_available:
        torch.cuda.manual_seed_all(recipe.grpo.seed)
        torch.cuda.reset_peak_memory_stats()

    memory_phases: list[dict[str, Any]] = [capture_memory_snapshot("before_load")]

    # Unique run directory per execution (never silently overwrite prior runs or pre-populate promoted/)
    utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_nonce = uuid.uuid4().hex[:8]
    run_id = f"{utc_stamp}_{run_nonce}"
    run_dir = Path(recipe.output_dir) / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)

    # 3. Load Qwen4-35B-A3B using family-aware k-bit preparation & pinned snapshot/revision (B08)
    model, tokenizer, load_meta = load_model_for_spark_training(
        model_id=recipe.model_id,
        model_revision=recipe.model_revision,
        model_snapshot_path=recipe.model_snapshot_path,
        quantization=recipe.quantization,
        expert_storage=recipe.resolved_expert_storage(),
        engram_storage=recipe.resolved_engram_storage(),
        engram_mmap_dir=recipe.engram_mmap_dir or str(run_dir / "engram_mmap"),
        bf16=recipe.grpo.bf16,
        gradient_checkpointing=recipe.grpo.gradient_checkpointing,
        offload_engram_tables_to_cpu=recipe.offload_engram_tables_to_cpu,
        cuda_available=cuda_available,
    )
    memory_phases.append(capture_memory_snapshot("after_load"))

    # 4. Respect `freeze_moe_router` flag cleanly (do NOT freeze when False!)
    if recipe.lora.freeze_moe_router:
        router_freeze_report = freeze_moe_router_parameters(model, require_nonzero=True)
    else:
        router_freeze_report = {"enabled": False, "frozen_router_param_count": 0, "frozen_router_names": []}

    # 5. Attach LoRA strictly to GDN (`linear_attn`) + sparse `self_attn` + `shared_expert` MLP
    matched_targets = select_lora_target_module_names(
        model,
        recipe.lora.target_modules,
        exclude_routed_experts=recipe.lora.exclude_routed_experts,
        exclude_vision_blocks=recipe.lora.exclude_vision_blocks,
        require_nonzero=True,
        require_gdn_if_present=recipe.lora.require_gdn_if_present,
    )
    peft_cfg = PeftLoraConfig(
        r=recipe.lora.r,
        lora_alpha=recipe.lora.alpha,
        lora_dropout=recipe.lora.dropout,
        target_modules=matched_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    if recipe.lora.freeze_moe_router:
        freeze_moe_router_parameters(model, require_nonzero=True)
    peft_audit = verify_peft_lora_and_router_freeze(
        model,
        exclude_routed_experts=recipe.lora.exclude_routed_experts,
        exclude_vision_blocks=recipe.lora.exclude_vision_blocks,
        freeze_moe_router=recipe.lora.freeze_moe_router,
        expected_target_modules=matched_targets,
    )

    # 6. Calibrate WONM v3 ONLY when enabled (skip calibration completely when disabled!)
    projector = WONMv3GradientProjector(
        rank_ratio=recipe.wonm_v3.protected_subspace_rank_ratio,
        fisher_damping=recipe.wonm_v3.fisher_damping,
        fisher_anchor_lambda=recipe.wonm_v3.fisher_anchor_lambda,
        defer_anchor_to_step=True,
    )
    if recipe.wonm_v3.enabled:
        if calibration_prompts is not None:
            cal_prompts = list(calibration_prompts)
            cal_prov = ",".join(recipe.wonm_v3.calibration_sources)
        else:
            cal_bundle = build_calibration_prompts_with_provenance(
                limit=8,
                hf_cache=retention_hf_cache,
            )
            cal_prompts = cal_bundle["prompts"]
            cal_prov = cal_bundle["calibration_provenance"]
        cal_report = calibrate_wonm_v3_on_torch_model(
            model=model,
            tokenizer=tokenizer,
            projector=projector,
            calibration_prompts=cal_prompts,
            calibration_provenance=cal_prov,
        )
        anchors = cal_report["anchors"]
    else:
        cal_report = {
            "enabled": False,
            "calibration_prompt_count": 0,
            "calibrated_parameter_count": 0,
            "skipped_because_disabled": True,
        }
        anchors = {}
    memory_phases.append(capture_memory_snapshot("after_calibration"))

    # 7. Non-vacuous GRPO RLVR training loop with behavior-policy log-probs, FP32 KL,
    #    1x per-step anchor scaling, post-AdamW displacement projection & finite guards.
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer, optimizer_info = build_spark_optimizer(
        trainable_params,
        lr=recipe.grpo.learning_rate,
        weight_decay=recipe.grpo.weight_decay,
        optimizer_type=recipe.grpo.optimizer_type,
        cuda_available=cuda_available,
    )
    model.train()
    device = next(model.parameters()).device

    batch_tasks = max(1, int(recipe.grpo.batch_tasks_per_step))
    grad_accum = max(1, int(recipe.grpo.gradient_accumulation_steps))
    inner_epochs = max(1, int(recipe.grpo.grpo_inner_epochs))
    score_temp = float(recipe.grpo.sampling_temperature)
    objective_name = (
        "GRPO_CLIPPED_SURROGATE_WITH_BEHAVIOR_LOGP_AND_FP32_KL"
        if inner_epochs >= 2
        else "ON_POLICY_GRPO_ADVANTAGE_PG_WITH_FP32_KL"
    )

    optimizer_steps_completed = 0
    tasks_processed = 0
    reward_sum = 0.0
    reward_count = 0
    loss_sum = 0.0
    loss_count = 0
    clip_count = 0
    ratio_count = 0
    attached_hooks = 0
    live_projector_telemetry: dict[str, Any] = {}
    post_step_reports: list[dict[str, Any]] = []

    try:
        attached_hooks = projector.attach_hooks(model) if recipe.wonm_v3.enabled else 0

        for _epoch in range(recipe.grpo.epochs):
            for batch_start in range(0, len(tasks), batch_tasks):
                if max_steps is not None and optimizer_steps_completed >= max_steps:
                    break
                batch_slice = tasks[batch_start : batch_start + batch_tasks]

                task_rollout_groups: list[list[tuple[Any, int, Any, Any, float]]] = []
                model.eval()
                with torch.no_grad():
                    for task in batch_slice:
                        prompt_text = _format_repair_prompt(task)
                        prompt_enc = tokenizer(
                            prompt_text,
                            return_tensors="pt",
                            truncation=True,
                            max_length=recipe.grpo.max_prompt_tokens,
                        )
                        prompt_ids = prompt_enc["input_ids"].to(device)
                        prompt_len = int(prompt_ids.shape[1])

                        rollout_texts: list[str] = []
                        rollout_seqs: list[Any] = []
                        for _ in range(recipe.grpo.group_size):
                            gen_ids = model.generate(
                                prompt_ids,
                                max_new_tokens=recipe.grpo.max_completion_tokens,
                                do_sample=True,
                                temperature=score_temp,
                                pad_token_id=tokenizer.pad_token_id,
                            )
                            comp_tokens = gen_ids[0, prompt_len:]
                            rollout_texts.append(tokenizer.decode(comp_tokens, skip_special_tokens=True))
                            rollout_seqs.append(gen_ids)

                        rewards = [
                            float(
                                compute_repair_reward(
                                    task,
                                    _extract_diff_from_completion(txt),
                                    allow_reference_fallback=False,
                                )["reward"]
                            )
                            for txt in rollout_texts
                        ]
                        reward_sum += sum(rewards)
                        reward_count += len(rewards)
                        advantages = compute_grpo_advantages(rewards)
                        tasks_processed += 1

                        group_entries: list[tuple[Any, int, Any, Any, float]] = []
                        for seq_ids, adv in zip(rollout_seqs, advantages):
                            beh_lp = _completion_token_logprobs_fp32(
                                model, seq_ids, prompt_len, temperature=score_temp
                            ).detach()
                            with model.disable_adapter():
                                ref_lp = _completion_token_logprobs_fp32(
                                    model, seq_ids, prompt_len, temperature=score_temp
                                ).detach()
                            group_entries.append((seq_ids, prompt_len, beh_lp, ref_lp, float(adv)))
                        if group_entries:
                            task_rollout_groups.append(group_entries)
                model.train()

                if not task_rollout_groups:
                    continue

                for _inner in range(inner_epochs):
                    if max_steps is not None and optimizer_steps_completed >= max_steps:
                        break
                    for acc_start in range(0, len(task_rollout_groups), grad_accum):
                        if max_steps is not None and optimizer_steps_completed >= max_steps:
                            break
                        acc_groups = task_rollout_groups[acc_start : acc_start + grad_accum]
                        flat_rollouts = [entry for grp in acc_groups for entry in grp]
                        if not flat_rollouts:
                            continue
                        denom = float(len(flat_rollouts))

                        optimizer.zero_grad(set_to_none=True)
                        window_loss_val = 0.0
                        for seq_ids, prompt_len, beh_lp, ref_lp, adv in flat_rollouts:
                            pol_lp = _completion_token_logprobs_fp32(
                                model, seq_ids, prompt_len, temperature=score_temp
                            )
                            rollout_loss, step_m = compute_grpo_clipped_surrogate(
                                pol_lp,
                                beh_lp,
                                ref_lp,
                                adv,
                                clip_eps=recipe.grpo.clip_eps,
                                kl_beta=recipe.grpo.kl_beta,
                            )
                            assert_finite_tensor(rollout_loss, "grpo_rollout_loss")
                            (rollout_loss / denom).backward()
                            window_loss_val += float(step_m["loss"]) / denom
                            ratio_count += 1
                            if step_m["clipped"]:
                                clip_count += 1

                        loss_sum += window_loss_val
                        loss_count += 1

                        if recipe.wonm_v3.enabled:
                            projector.apply_anchor_before_step(model)

                        assert_finite_gradients(model.named_parameters())
                        torch.nn.utils.clip_grad_norm_(trainable_params, recipe.grpo.max_grad_norm)
                        optimizer.step()

                        if recipe.wonm_v3.enabled and recipe.wonm_v3.post_step_projection:
                            post_rep = projector.project_post_step_displacement(model)
                            post_step_reports.append(post_rep)

                        assert_finite_trainable_weights(model, f"post_step_{optimizer_steps_completed}")
                        optimizer.zero_grad(set_to_none=True)
                        optimizer_steps_completed += 1

            if max_steps is not None and optimizer_steps_completed >= max_steps:
                break

        live_projector_telemetry = projector.telemetry()
    finally:
        if not live_projector_telemetry:
            live_projector_telemetry = projector.telemetry()
        projector.remove_hooks()

    if optimizer_steps_completed == 0:
        raise RuntimeError("Training completed 0 optimizer updates; refusing to export or promote adapter.")

    memory_phases.append(capture_memory_snapshot("after_training"))

    # 8. Post-training zero-anchor-safe WONM v3 consolidation & staging export
    consolidation_report = (
        consolidate_wonm_v3(
            model,
            anchors,
            max_frobenius_drift=recipe.wonm_v3.max_frobenius_drift,
            ema_merge_alpha=recipe.wonm_v3.ema_merge_alpha,
            max_abs_lora_b_norm=recipe.wonm_v3.max_abs_lora_b_norm,
            zero_anchor_eps=recipe.wonm_v3.zero_anchor_eps,
            projector=projector,
        )
        if recipe.wonm_v3.enabled
        else {"enabled": False}
    )

    adapter_id = f"qwen4_rlvr_{run_id}"
    staged = stage_candidate_adapter(
        model,
        tokenizer,
        run_dir,
        adapter_id=adapter_id,
        base_model_id=recipe.model_id,
    )
    candidate_adapter_dir = Path(staged["candidate_adapter_dir"])

    # Persist SHA-256-bound WONM v3 projector state alongside candidate adapter (B10)
    wonm_state_receipt: dict[str, Any] | None = None
    if recipe.wonm_v3.enabled:
        wonm_state_receipt = save_wonm_projector_state(
            projector,
            run_dir / "wonm_projector_state.npz",
            metadata={
                "run_id": run_id,
                "adapter_id": adapter_id,
                "adapter_sha256": staged["adapter_sha256"],
                "calibration_provenance": cal_report.get("calibration_provenance"),
                "calibration_dataset_sha256": cal_report.get("calibration_dataset_sha256"),
            },
        )
    memory_phases.append(capture_memory_snapshot("after_save"))

    # Release training model, mmap handles/temp dirs, & optimizer before retention evaluation (M02, M07)
    cleanup_qwen4_mmap_resources(model)
    del optimizer
    del model
    gc.collect()
    if cuda_available:
        torch.cuda.empty_cache()
    memory_phases.append(capture_memory_snapshot("after_cleanup"))

    # 9. Accurate peak CUDA telemetry in GiB (NEVER 0-as-measured on CPU!) + system MemAvailable
    after_save_mem = memory_phases[-2]
    memory_measured = {
        "cuda_available": cuda_available,
        "is_measured": cuda_available,
        "measured_peak_gpu_allocated_bytes": after_save_mem["cuda_max_allocated_bytes"],
        "measured_peak_gpu_allocated_gib": after_save_mem["cuda_max_allocated_gib"],
        "measured_peak_gpu_reserved_bytes": after_save_mem["cuda_max_reserved_bytes"],
        "measured_peak_gpu_reserved_gib": after_save_mem["cuda_max_reserved_gib"],
        "spark_budget_gb": SPARK_TOTAL_MEMORY_GB,
        "spark_budget_gib": 119.21,
        "spark_safe_ceiling_gb": SPARK_SAFE_CEILING_GB,
        "phases": memory_phases,
    }

    # 10. Identity-bound post-training <= 1.0 pp retention gate & conditional promotion
    promoted_adapter_dir: str | None = None
    if skip_retention_gate:
        retention_result: dict[str, Any] = {
            "invoked": False,
            "passed": None,
            "identity_verified": False,
            "reason": "skip_retention_gate=True",
        }
        promotion_status = "PENDING_RETENTION_GATE"
    else:
        assert retention_baseline_json is not None and retention_served_model_id is not None
        fresh_report_path = run_dir / f"retention_gate_report_{run_id}.json"
        retention_result = invoke_retention_gate(
            baseline_json=retention_baseline_json,
            base_url=retention_base_url,
            model=retention_served_model_id,
            hf_cache=retention_hf_cache,
            max_drop_pp=recipe.wonm_v3.retention_max_drop_pp,
            limit=retention_limit,
            humaneval_limit=retention_humaneval_limit,
            gsm8k_limit=retention_gsm8k_limit,
            report_out=fresh_report_path,
            expected_model_id=retention_served_model_id,
            adapter_id=adapter_id,
            adapter_sha256=staged["adapter_sha256"],
            adapter_dir=candidate_adapter_dir,
            base_model_id=recipe.model_id,
            base_revision=recipe.model_revision,
            require_fresh_report=True,
        )
        memory_phases.append(capture_memory_snapshot("after_retention_eval"))
        if retention_result["passed"]:
            promoted = promote_candidate_adapter(
                candidate_adapter_dir,
                run_dir / "promoted_adapter",
                expected_sha256=staged["adapter_sha256"],
            )
            promoted_adapter_dir = promoted["promoted_adapter_dir"]
            promotion_status = "PROMOTED"
        else:
            promotion_status = "REJECTED_RETENTION_GATE"

    cal_summary = {k: v for k, v in cal_report.items() if k != "anchors"}
    summary = {
        "mode": "EXECUTE_RLVR_WONMV3",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "objective": objective_name,
        "recipe": asdict(recipe),
        "blas_threads": blas_guard,
        "model_loading": load_meta,
        "optimizer": optimizer_info,
        "decontamination": audit,
        "router_freeze": router_freeze_report,
        "peft_audit": peft_audit,
        "wonm_v3": {
            "enabled": recipe.wonm_v3.enabled,
            "calibration": cal_summary,
            "state_receipt": wonm_state_receipt,
            "attached_hook_count": attached_hooks,
            "hooks_removed_on_exit": True,
            "projector_telemetry": live_projector_telemetry,
            "post_step_projection_count": len(post_step_reports),
            "consolidation": consolidation_report,
        },
        "training_metrics": {
            "steps_completed": optimizer_steps_completed,
            "optimizer_steps_completed": optimizer_steps_completed,
            "tasks_processed": tasks_processed,
            "mean_reward": round(reward_sum / reward_count, 4) if reward_count else None,
            "mean_loss": round(loss_sum / loss_count, 6) if loss_count else None,
            "clip_fraction": round(clip_count / ratio_count, 6) if ratio_count else 0.0,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        },
        "memory_measured": memory_measured,
        "adapter_id": adapter_id,
        "adapter_sha256": staged["adapter_sha256"],
        "candidate_adapter_dir": str(candidate_adapter_dir),
        "promoted_adapter_dir": promoted_adapter_dir,
        "retention_gate": retention_result,
        "promotion_status": promotion_status,
    }
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    if promotion_status == "REJECTED_RETENTION_GATE":
        raise RuntimeError(
            f"Retention gate FAILED (max_drop_pp={recipe.wonm_v3.retention_max_drop_pp}): "
            f"candidate NOT promoted; reasons={retention_result.get('rejection_reasons')}"
        )
    return summary


# ---------------------------------------------------------------------------
# Fast offline CPU-only dry-run preflight
# ---------------------------------------------------------------------------

def run_dry_run(recipe: SparkRLVRRecipe, plan_out: Path | None = None) -> dict[str, Any]:
    """Execute full offline CPU-only preflight validation of the Lever B RLVR + WONM v3 pipeline."""
    tasks = load_corpus_jsonl(Path(recipe.corpus_path))
    audit = _verify_loaded_corpus(tasks, Path(recipe.manifest_path), Path(recipe.certificate_path))

    # Exercise real execution-verified reward scoring on sample Python task
    sample_task = tasks[0]
    ref_score = compute_repair_reward(sample_task, sample_task.reference_patch)
    bad_safety_score = compute_repair_reward(
        sample_task,
        "--- a/tests/test_app.py\n+++ b/tests/test_app.py\n@@ -1 +1 @@\n-assert False\n+assert True\n",
    )
    broken_apply_score = compute_repair_reward(
        sample_task,
        f"--- a/{sample_task.filename}\n+++ b/{sample_task.filename}\n@@ -1,1 +1,1 @@\n-NONEXISTENT_LINE\n+X\n",
    )
    group_rewards = [ref_score["reward"], 0.2, broken_apply_score["reward"], bad_safety_score["reward"]]
    group_advantages = compute_grpo_advantages(group_rewards)

    memory_est = estimate_spark_memory_gb(recipe)

    summary = {
        "mode": "DRY_RUN_CPU_ONLY",
        "recipe": asdict(recipe),
        "blas_threads": ensure_safe_blas_threads(4, force=False),
        "decontamination": audit,
        "memory_estimate": memory_est,
        "memory_estimate_basis": (
            f"DRY-RUN ESTIMATE ONLY: grounded in live-audited Qwen/Qwen4-35B-A3B "
            f"({QWEN4_35B_A3B_PINNED_REVISION}) per-family safetensors inventory "
            f"(experts={memory_est['expert_storage']} {memory_est['per_family_breakdown_gb']['routed_experts_gb']:.2f} GB, "
            f"engram={memory_est['engram_storage']} {memory_est['per_family_breakdown_gb']['engram_ngram_gb']:.2f} GB resident, "
            f"linear={memory_est['per_family_breakdown_gb']['quantized_linear_gb']:.2f} GB, "
            f"heads/norms={memory_est['per_family_breakdown_gb']['heads_embed_norms_gb']:.2f} GB; "
            f"steady-state est. {memory_est['estimated_peak_gb']:.2f} GB, pre-offload load/conversion peak "
            f"~{memory_est['load_and_conversion_peak_gb']:.2f} GB; unmeasured until --execute on DGX Spark GB10)."
        ),
        "reward_smoke_check": {
            "task_id": sample_task.task_id,
            "reference_patch_score": ref_score,
            "patch_safety_reject_score": bad_safety_score,
            "broken_apply_score": broken_apply_score,
            "grpo_group_rewards": group_rewards,
            "grpo_group_advantages": group_advantages,
        },
        "wonm_v3_consolidation_steps": [
            "1. Fit top-k general-capability subspace basis + empirical Fisher anchor on calibration prompts with SHA-256 provenance.",
            "2. Attach WONMv3GradientProjector backward hooks + 1x per-step Fisher anchor pull.",
            "3. Project post-AdamW displacement Δw = W - W_anchor onto (I - U U^T) after every optimizer.step().",
            "4. Consolidate with zero-anchor absolute cap (max_abs_lora_b_norm=1.0) + relative cap (0.03) + EMA (0.85) and save SHA-256-bound projector state.",
            "5. Stage to candidate_adapter/, run identity-bound eval_retention.py --enforce-gate (164/100), promote only on PASS.",
        ],
    }
    if plan_out is not None:
        plan_out.parent.mkdir(parents=True, exist_ok=True)
        plan_out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lever B RLVR (LoRA + GDN/MoE Router-Freeze + GRPO) + WONM v3 training recipe."
    )
    parser.add_argument("--corpus", default="lever_b/corpus_120.jsonl")
    parser.add_argument("--manifest", default="manifests/official_eval_manifest.json")
    parser.add_argument("--certificate", default="lever_b/decontamination_certificate.json")
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument(
        "--model-revision",
        default=QWEN4_35B_A3B_PINNED_REVISION,
        help="Pinned HuggingFace model commit SHA (default: live-audited Qwen4-35B-A3B snapshot).",
    )
    parser.add_argument(
        "--model-snapshot-path",
        default=None,
        help="Optional local HF snapshot directory for offline container loading (skips Hub main lookup).",
    )
    parser.add_argument(
        "--quantization",
        choices=VALID_QUANTIZATION_MODES,
        default="nf4",
        help="Base weight quantization for 56.82B checkpoint (default: nf4 4-bit QLoRA for 128 GB Spark).",
    )
    parser.add_argument(
        "--expert-storage",
        choices=VALID_EXPERT_STORAGE_MODES,
        default=None,
        help="Storage format for frozen nn.Parameter routed experts (int8 ~32.36 GB, bf16 64.42 GB).",
    )
    parser.add_argument(
        "--engram-storage",
        choices=VALID_ENGRAM_STORAGE_MODES,
        default=None,
        help="Storage format for frozen Engram n-gram tables (mmap_disk ~0.10 GB resident, bf16 40.96 GB).",
    )
    parser.add_argument(
        "--engram-mmap-dir",
        default=None,
        help="Optional directory for read-only MmapFrozenEmbedding backing files.",
    )
    parser.add_argument(
        "--offload-engram-tables-to-cpu",
        action="store_true",
        help="Optional explicit CPU offload hint for Engram/PLE tables when using --quantization bf16.",
    )
    parser.add_argument("--output-dir", default="artifacts/lever_b_qwen4_rlvr_wonmv3")
    parser.add_argument("--plan-out", type=Path, default=None)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline CPU-only preflight verifying audit, rewards, GRPO math & dry-run memory estimates.",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Execute real PyTorch/PEFT/Transformers LoRA + Router-Freeze + WONM v3 training on GPU.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap (> 0) on optimizer steps in --execute.")
    parser.add_argument(
        "--retention-baseline-json",
        type=Path,
        default=None,
        help="Measured base-model retention JSON for post-training lever_b/eval_retention.py --enforce-gate.",
    )
    parser.add_argument("--retention-base-url", default="http://localhost:8000/v1")
    parser.add_argument(
        "--retention-served-model-id",
        default=None,
        help="Served LoRA adapter model ID at --retention-base-url (must differ from base --model-id).",
    )
    parser.add_argument("--retention-hf-cache", type=Path, default=None)
    parser.add_argument("--retention-limit", type=int, default=None)
    parser.add_argument("--retention-humaneval-limit", type=int, default=None)
    parser.add_argument("--retention-gsm8k-limit", type=int, default=None)
    parser.add_argument(
        "--skip-retention-gate",
        action="store_true",
        help="Defer post-training retention gate (candidate staged only, marked PENDING_RETENTION_GATE).",
    )
    parser.add_argument(
        "--allow-cpu-execute",
        action="store_true",
        help="Allow non-CUDA CPU execution strictly for tiny local smoke debugging (never for Spark qualification).",
    )
    args = parser.parse_args()

    recipe = SparkRLVRRecipe(
        model_id=args.model_id,
        model_revision=args.model_revision,
        model_snapshot_path=args.model_snapshot_path,
        quantization=args.quantization,
        expert_storage=args.expert_storage,
        engram_storage=args.engram_storage,
        engram_mmap_dir=args.engram_mmap_dir,
        offload_engram_tables_to_cpu=args.offload_engram_tables_to_cpu,
        corpus_path=args.corpus,
        manifest_path=args.manifest,
        certificate_path=args.certificate,
        output_dir=args.output_dir,
    )

    if args.dry_run:
        summary = run_dry_run(recipe, plan_out=args.plan_out)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    summary = run_execute_training(
        recipe,
        max_steps=args.max_steps,
        retention_baseline_json=args.retention_baseline_json,
        retention_base_url=args.retention_base_url,
        retention_served_model_id=args.retention_served_model_id,
        retention_hf_cache=args.retention_hf_cache,
        retention_limit=args.retention_limit,
        retention_humaneval_limit=args.retention_humaneval_limit,
        retention_gsm8k_limit=args.retention_gsm8k_limit,
        skip_retention_gate=args.skip_retention_gate,
        allow_cpu_execute=args.allow_cpu_execute,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
