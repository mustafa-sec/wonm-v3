"""Spark-Ready Iterative ReST^EM + Paired DPO + WONM v3 Orchestrator for Qwen/Qwen4-35B-A3B.

Complete 2-iteration execution-verified RLVR pipeline engineered for 1x NVIDIA DGX Spark
(128 GB unified memory, Grace Blackwell GB10):

  Pre-Flight Gate (Fail-Closed):
    - Re-verifies `moonshot_rlvr/dual_decontamination_certificate.json` and runs live
      `verify_disjoint()` against `moonshot_rlvr/dual_exclusion_manifest.json` (0 CVE,
      0 repo, 0 commit, 0 prompt, 0 normalized 10-token shingle overlap across LiveCVEBench,
      PatchEval, SEC-bench, CVE-Bench, and AgentDojo).
    - Verifies `moonshot_rlvr/split_manifest.json` (`dev20` + `heldout170` = 190 exact
      disjoint partition) and enforces `heldout170` cryptographic lock.

  Iteration t in {1, 2}:
    Phase 1 — Parallel Rollout Collection (live vLLM + isolated real Docker containers):
      - Samples `K=8` diverse trajectories per disjoint OSS task across a temperature
        schedule `(0.2 .. 1.0)` with structured workspace tools (`list_files`, `read_file`,
        `search_code`, `apply_patch`, `run_shell`, `finish`).
      - Grades every trajectory inside its isolated real Docker container via
        `verify_task.sh`: `security_test_pass AND unit_test_pass AND minimal_diff_guard`.
      - Builds both `verified_pass` SFT trajectories and `(prompt, chosen, rejected)`
        Paired DPO preference examples.

    Phase 2 — Memory-Clean Training on Spark (vLLM paused -> full 128 GB unified memory):
      - Reuses hardened `lever_b/train_rlvr_recipe.py` primitives:
        * `freeze_moe_router_parameters()` (verified frozen router count > 0)
        * `select_lora_target_module_names(..., exclude_routed_experts=True)` (attention + shared MLP)
        * `verify_peft_lora_and_router_freeze()` (post-PEFT integrity audit)
        * `WONMv3GradientProjector` + `calibrate_wonm_v3_on_torch_model()` + `consolidate_wonm_v3()`
      - Optimizes combined Verified-Pass SFT + Paired DPO objective:
          L_total = L_SFT(y_w | x) + beta * L_DPO(y_w, y_l | x)
        with BF16, gradient checkpointing, and exact `torch.cuda.max_memory_allocated()` telemetry.

    Phase 3 — Strict Anti-Overfitting Gate:
      - Restarts vLLM serving the updated LoRA adapter (`--enable-lora`).
      - Enforces `HumanEval-164` + `GSM8K-100` `<= 1.0 pp` drop via `lever_b/eval_retention.py`.
      - Evaluates ONLY `dev20` between iterations; keeps `heldout170` cryptographically locked
        until all training & retention gates pass!

Supports BOTH:
  - `--dry-run` (100% offline CPU-only preflight on Mac or Spark; zero GPU/Docker touch)
  - `--execute` (real end-to-end execution on DGX Spark)
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import gc
import hashlib
import inspect
import io
import json
import math
import multiprocessing
import os
import pickle
import pickletools
import posixpath
import random
import re
import resource
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, MutableMapping, Sequence

# M08: Cap BLAS/OpenMP thread fan-out BEFORE importing NumPy/PyTorch to prevent
# OpenBLAS thread-pool exhaustion inside multi-worker Spark containers.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np

from fortress_cyber.guards import (
    ContaminationViolationError,
    PatchSafetyGuard,
    PatchSafetyViolationError,
)
from fortress_cyber.llm_client import (
    ChatModelClient,
    LocalOpenAIClient,
    assistant_tool_call_message,
    extract_tool_calls,
    tool_result_message,
)
import lever_b.train_rlvr_recipe as _lever_b_recipe
from lever_b.eval_retention import (
    DEFAULT_SANDBOX_DOCKER_IMAGE,
    canonicalize_sha256_hex,
    compute_adapter_dir_sha256,
    validate_measured_retention_baseline,
)
from lever_b.train_rlvr_recipe import (
    QWEN4_35B_A3B_PINNED_REVISION,
    QWEN4_35B_A3B_PUBLISHED_INVENTORY,
    VALID_ENGRAM_STORAGE_MODES,
    VALID_EXPERT_STORAGE_MODES,
    VALID_QUANTIZATION_MODES,
    LoRAConfig,
    WONMv3ConsolidationConfig,
    WONMv3GradientProjector,
    assert_finite_gradients,
    assert_finite_tensor,
    assert_finite_trainable_weights,
    build_calibration_prompts,
    build_calibration_prompts_with_provenance,
    build_spark_optimizer,
    calibrate_wonm_v3_on_torch_model,
    capture_memory_snapshot,
    cleanup_qwen4_mmap_resources,
    compute_chunked_token_logprobs,
    consolidate_wonm_v3,
    ensure_safe_blas_threads,
    estimate_qwen4_memory_budget,
    freeze_moe_router_parameters,
    invoke_retention_gate,
    load_model_for_spark_training,
    load_wonm_projector_state,
    merge_anchor_bases,
    promote_candidate_adapter,
    save_wonm_projector_state,
    select_lora_target_module_names,
    snapshot_trainable_anchors,
    stage_candidate_adapter,
    verify_adapter_save_reload_parity,
    verify_peft_lora_and_router_freeze,
    verify_qwen4_target_coverage_gate,
    verify_subspace_containment,
    verify_wonm_calibration_and_residual_gates,
)
from moonshot_rlvr.build_real_oss_corpus import (
    DEFAULT_CERT_OUT,
    DEFAULT_CORPUS_OUT,
    DEFAULT_PREVALIDATION_REPORT,
    DEFAULT_VERIFIED_CERT,
    DEFAULT_VERIFIED_CORPUS,
    DEFAULT_VERIFIED_RELEASE_MANIFEST,
    count_diff_changed_lines,
    validate_executable_release_task,
    validate_real_oss_task,
    verify_and_load_verified_release,
)
from moonshot_rlvr.exclusion_manifest import (
    APPROVED_SPLIT_MANIFEST_SHA256,
    DEFAULT_DUAL_MANIFEST,
    DEFAULT_SPLIT_MANIFEST,
    REPO_ROOT,
    assert_eval_split_allowed,
    canonical_sha256,
    scan_rendered_training_inputs_against_manifest,
    verify_dual_certificate,
    verify_final_eval_unlock_receipt,
    verify_split_manifest,
)
from moonshot_rlvr.prevalidate_executable_subset import (
    INFRA_EXIT_CODES,
    parse_test_execution_evidence,
)

# Proven DGX Spark vLLM launch configuration (B09 — pinned digest & local offline snapshot)
DEFAULT_SPARK_VLLM_IMAGE = (
    "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
)
DEFAULT_SPARK_VLLM_MODEL_PATH = (
    "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/"
    "snapshots/c06f0c19d9411aba77f8d5948f69ae825c7161cb"
)

VALID_OUTCOME_CLASSES: tuple[str, ...] = (
    "verified_pass",
    "verified_candidate_failure",
    "invalid_submission",
    "infra_error",
)

VALID_EXPERTS_IMPLEMENTATIONS: tuple[str, ...] = (
    "eager",
    "grouped_mm",
)

# Finite sentinel norm bound passed to `consolidate_wonm_v3` when `--wonm-disable-norm-clamp`
# is explicitly enabled (preserves exact orthogonal projection & consolidation_scale with zero clamping).
WONM_UNCLAMPED_NORM_LIMIT: float = 1e12


def capture_blas_environment() -> dict[str, Any]:
    """Record active BLAS/OpenMP thread environment variables and runtime limits for Spark reproducibility (M08)."""
    info = ensure_safe_blas_threads(4, force=False)
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", ""),
        "requested_threads": info["requested_threads"],
        "threadpoolctl_applied": info["threadpoolctl_applied"],
        "blas_backend": info["blas_backend"],
    }

DEFAULT_TEMPERATURE_SCHEDULE: tuple[float, ...] = (
    0.20,
    0.35,
    0.50,
    0.65,
    0.75,
    0.85,
    0.95,
    1.00,
)

# Structured workspace tool definitions exposed to Qwen/Qwen4-35B-A3B during Docker rollouts
WORKSPACE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files under a relative path inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                    "max_entries": {"type": "integer", "default": 80},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line slice of a source file inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 200},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search source files in /workspace with ripgrep/grep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patch",
            "description": "Apply a minimal unified diff to source files in /workspace (never test files).",
            "parameters": {
                "type": "object",
                "properties": {
                    "unified_diff": {"type": "string"},
                },
                "required": ["unified_diff"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a diagnostic or build/test command inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Finish editing and submit the current /workspace diff for verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                },
                "required": ["summary"],
            },
        },
    },
]


@dataclass(frozen=True)
class RestEMSparkConfig:
    """Complete configuration for 2-iteration ReST^EM + Paired DPO + WONM v3 on DGX Spark."""

    model_id: str = "Qwen/Qwen4-35B-A3B"
    model_revision: str | None = QWEN4_35B_A3B_PINNED_REVISION
    model_snapshot_path: str | None = None
    local_files_only: bool = True
    served_model_name: str = ""
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_container_name: str = "qwen4-cyber-vllm"
    vllm_image: str = DEFAULT_SPARK_VLLM_IMAGE
    vllm_model_path: str = ""
    vllm_max_model_len: int = 65536
    vllm_gpu_memory_utilization: float = 0.80
    vllm_language_model_only: bool = True
    vllm_engram_disk_offload: bool = True
    vllm_pause_max_gpu_used_mb: float = 4096.0
    vllm_min_mem_available_gb: float = 96.0
    hf_cache_dir: str = "/home/mustafa/fortress-lab/hf-cache"
    container_hf_cache_dir: str = "/root/.cache/huggingface"
    trainer_hf_cache_dir: str | None = None
    host_workspace_dir: str | None = None
    container_workspace_dir: str | None = None
    corpus_path: str = str(DEFAULT_VERIFIED_CORPUS)
    dual_manifest_path: str = str(DEFAULT_DUAL_MANIFEST)
    dual_certificate_path: str = str(DEFAULT_VERIFIED_CERT)
    release_manifest_path: str | None = str(DEFAULT_VERIFIED_RELEASE_MANIFEST)
    prevalidation_report_path: str | None = str(DEFAULT_PREVALIDATION_REPORT)
    require_prevalidation: bool = True
    split_manifest_path: str = str(DEFAULT_SPLIT_MANIFEST)
    expected_split_sha256: str | None = APPROVED_SPLIT_MANIFEST_SHA256
    output_dir: str = str(REPO_ROOT / "artifacts" / "fortress_sec_35b_a3b_rest_em")

    # ReST^EM iterative rollout schedule
    iterations: int = 2
    rollout_k: int = 8
    temperature_schedule: tuple[float, ...] = DEFAULT_TEMPERATURE_SCHEDULE
    max_agent_turns: int = 12
    max_turns: int | None = None
    parallel_rollout_workers: int = 4
    docker_timeout_sec: int = 180
    docker_prune_interval_tasks: int = 10
    max_changed_lines: int = 250
    extra_sft_jsonl: tuple[str, ...] = ()
    extra_dpo_jsonl: tuple[str, ...] = ()

    # Paired DPO + Verified-Pass SFT training hyperparameters
    quantization: str = "nf4"  # "nf4" (default 4-bit QLoRA for 56.82B checkpoint on 128 GB Spark) or "bf16"
    expert_storage: str | None = None  # None -> safe default "bf16" (100% bit-exact Qwen4 experts); or "int8"
    experts_implementation: str = "eager"  # "eager" (default) or "grouped_mm" (BF16 experts ONLY; fail-closed otherwise)
    engram_storage: str | None = None  # None -> "mmap_disk" for nf4, "bf16" for bf16
    engram_mmap_dir: str | None = None
    offload_engram_tables_to_cpu: bool = False
    optimizer_type: str = "paged_adamw_8bit"
    learning_rate: float = 1.2e-5
    weight_decay: float = 0.01
    dpo_beta: float = 0.25  # Weight on L_DPO in L_total = L_SFT + beta * L_DPO
    dpo_kl_scale: float = 0.1  # Implicit reward temperature inside log-sigmoid margin
    max_seq_tokens: int = 4096
    epochs_per_iteration: int = 2
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    max_sft_per_task: int = 2
    max_dpo_pairs_per_task: int = 4
    require_dpo_pairs: bool = False
    decontam_shingle_policy: str = "strict_all"
    seed: int = 42

    # Anti-overfitting & retention gating
    humaneval_limit: int = 164
    gsm8k_limit: int = 100
    retention_max_drop_pp: float = 1.0
    sandbox_mode: str = "docker"
    sandbox_docker_image: str = DEFAULT_SANDBOX_DOCKER_IMAGE
    candidate_probe_prompt: str | None = None
    base_probe_response_sha256: str | None = None
    require_candidate_probe_diff: bool = False
    max_memory_gb: float = 116.0  # Spark GB10 128 GB physical unified RAM ceiling (B08)
    expected_lora_family_counts: dict[str, int] | None = None
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    wonm_v3: WONMv3ConsolidationConfig = field(default_factory=WONMv3ConsolidationConfig)
    wonm_consolidation_scale: float | None = None
    wonm_disable_norm_clamp: bool = False
    wonm_max_norm_ratio: float | None = None

    def resolved_expert_storage(self) -> str:
        if self.expert_storage is not None:
            return self.expert_storage
        return "bf16"

    def resolved_engram_storage(self) -> str:
        if self.engram_storage is not None:
            return self.engram_storage
        return "mmap_disk" if self.quantization == "nf4" else "bf16"

    def resolved_wonm_consolidation_params(self) -> dict[str, Any]:
        """Return effective WONM v3 consolidation scale & norm-clamp parameters."""
        scale = float(self.wonm_v3.ema_merge_alpha)
        disable_clamp = bool(self.wonm_disable_norm_clamp)
        return {
            "consolidation_scale": scale,
            "ema_merge_alpha": scale,
            "disable_norm_clamp": disable_clamp,
            "max_norm_ratio": None if disable_clamp else float(self.wonm_v3.max_frobenius_drift),
            "max_frobenius_drift": (
                WONM_UNCLAMPED_NORM_LIMIT if disable_clamp else float(self.wonm_v3.max_frobenius_drift)
            ),
            "max_abs_lora_b_norm": (
                WONM_UNCLAMPED_NORM_LIMIT if disable_clamp else float(self.wonm_v3.max_abs_lora_b_norm)
            ),
            "zero_anchor_eps": float(self.wonm_v3.zero_anchor_eps),
        }

    def __post_init__(self) -> None:
        # B07 + M10: Validate & propagate model_id, revision, served_model_name, vllm_model_path,
        # and model_snapshot_path as ONE consistent identity across serving & training!
        if not self.served_model_name:
            object.__setattr__(self, "served_model_name", self.model_id)

        is_default_qwen4 = self.model_id == "Qwen/Qwen4-35B-A3B"
        if not self.vllm_model_path:
            object.__setattr__(
                self,
                "vllm_model_path",
                DEFAULT_SPARK_VLLM_MODEL_PATH if is_default_qwen4 else self.model_id,
            )

        if not is_default_qwen4 and self.model_revision == QWEN4_35B_A3B_PINNED_REVISION:
            object.__setattr__(self, "model_revision", None)

        # B07 + M10: Validate EXACT HF cache repository component equality (case-sensitive, NEVER substring!)
        # AND exact pinned snapshot revision leaf equality (`.../snapshots/<rev> == model_revision`)!
        from lever_b.train_rlvr_recipe import validate_hf_cache_repo_identity

        for field_name, path_val in (
            ("vllm_model_path", self.vllm_model_path),
            ("model_snapshot_path", self.model_snapshot_path),
        ):
            if path_val:
                validate_hf_cache_repo_identity(
                    self.model_id,
                    path_val,
                    expected_revision=self.model_revision,
                    field_name=field_name,
                    error_prefix="Contradictory model configuration (B07/M10)",
                )

        if self.model_snapshot_path is None and is_default_qwen4:
            object.__setattr__(self, "model_snapshot_path", self.vllm_model_path)

        # B01 + M11: Normalize corpus & release paths via Path.resolve() so default, relative, and
        # absolute spellings ALL hit the exact same strict verified-release admission gate.
        resolved_corpus = Path(self.corpus_path).resolve()
        object.__setattr__(self, "corpus_path", str(resolved_corpus))
        object.__setattr__(self, "dual_manifest_path", str(Path(self.dual_manifest_path).resolve()))
        object.__setattr__(self, "dual_certificate_path", str(Path(self.dual_certificate_path).resolve()))
        if self.release_manifest_path:
            object.__setattr__(self, "release_manifest_path", str(Path(self.release_manifest_path).resolve()))
        if self.prevalidation_report_path:
            object.__setattr__(self, "prevalidation_report_path", str(Path(self.prevalidation_report_path).resolve()))
        object.__setattr__(self, "split_manifest_path", str(Path(self.split_manifest_path).resolve()))

        if self.quantization not in VALID_QUANTIZATION_MODES:
            raise ValueError(
                f"Unsupported quantization={self.quantization!r}; expected one of {VALID_QUANTIZATION_MODES}"
            )
        if self.expert_storage is not None and self.expert_storage not in VALID_EXPERT_STORAGE_MODES:
            raise ValueError(
                f"Unsupported expert_storage={self.expert_storage!r}; expected one of {VALID_EXPERT_STORAGE_MODES}"
            )
        if not isinstance(self.experts_implementation, str) or self.experts_implementation not in VALID_EXPERTS_IMPLEMENTATIONS:
            raise ValueError(
                f"Unsupported experts_implementation={self.experts_implementation!r}; "
                f"expected one of {VALID_EXPERTS_IMPLEMENTATIONS}"
            )
        if self.experts_implementation == "grouped_mm" and self.resolved_expert_storage() != "bf16":
            raise ValueError(
                f"experts_implementation='grouped_mm' requires expert_storage='bf16' "
                f"(got expert_storage={self.resolved_expert_storage()!r}); "
                "refusing to apply grouped_mm to non-BF16 / Int8FrozenQwen4ExpExperts"
            )
        if self.engram_storage is not None and self.engram_storage not in VALID_ENGRAM_STORAGE_MODES:
            raise ValueError(
                f"Unsupported engram_storage={self.engram_storage!r}; expected one of {VALID_ENGRAM_STORAGE_MODES}"
            )
        if self.sandbox_mode not in ("docker", "auto", "subprocess"):
            raise ValueError(f"Unsupported sandbox_mode={self.sandbox_mode!r}")

        # Validate & synchronize WONM v3 consolidation scale (0.0 < s <= 1.0) and norm-clamp controls fail-closed
        if not isinstance(self.wonm_disable_norm_clamp, bool):
            raise ValueError(
                f"wonm_disable_norm_clamp must be a bool, got {self.wonm_disable_norm_clamp!r}"
            )
        eff_wonm = self.wonm_v3
        for w_name, w_val in (
            ("wonm_v3.ema_merge_alpha", eff_wonm.ema_merge_alpha),
        ):
            if isinstance(w_val, bool) or not isinstance(w_val, (int, float)) or not math.isfinite(float(w_val)):
                raise ValueError(f"{w_name} must be a finite number in (0.0, 1.0], got {w_val!r}")
            if not (0.0 < float(w_val) <= 1.0):
                raise ValueError(f"{w_name} must be in (0.0, 1.0], got {w_val!r}")
        for w_name, w_val in (
            ("wonm_v3.max_frobenius_drift", eff_wonm.max_frobenius_drift),
            ("wonm_v3.max_abs_lora_b_norm", eff_wonm.max_abs_lora_b_norm),
        ):
            if isinstance(w_val, bool) or not isinstance(w_val, (int, float)) or not math.isfinite(float(w_val)):
                raise ValueError(f"{w_name} must be a finite number > 0.0, got {w_val!r}")
            if float(w_val) <= 0.0:
                raise ValueError(f"{w_name} must be > 0.0, got {w_val!r}")

        if self.wonm_consolidation_scale is not None:
            s_val = self.wonm_consolidation_scale
            if isinstance(s_val, bool) or not isinstance(s_val, (int, float)) or not math.isfinite(float(s_val)):
                raise ValueError(
                    f"wonm_consolidation_scale must be a finite number in (0.0, 1.0], got {s_val!r}"
                )
            s_flt = float(s_val)
            if not (0.0 < s_flt <= 1.0):
                raise ValueError(
                    f"wonm_consolidation_scale must be in (0.0, 1.0], got {s_val!r}"
                )
            eff_wonm = replace(eff_wonm, ema_merge_alpha=s_flt)
            object.__setattr__(self, "wonm_consolidation_scale", s_flt)
        else:
            object.__setattr__(self, "wonm_consolidation_scale", float(eff_wonm.ema_merge_alpha))

        if self.wonm_max_norm_ratio is not None:
            if self.wonm_disable_norm_clamp:
                raise ValueError(
                    "Conflicting WONM consolidation norm-clamp settings: "
                    "cannot combine wonm_disable_norm_clamp=True with wonm_max_norm_ratio"
                )
            r_val = self.wonm_max_norm_ratio
            if isinstance(r_val, bool) or not isinstance(r_val, (int, float)) or not math.isfinite(float(r_val)):
                raise ValueError(f"wonm_max_norm_ratio must be a finite number > 0.0, got {r_val!r}")
            r_flt = float(r_val)
            if r_flt <= 0.0:
                raise ValueError(f"wonm_max_norm_ratio must be > 0.0, got {r_val!r}")
            eff_wonm = replace(eff_wonm, max_frobenius_drift=r_flt)
            object.__setattr__(self, "wonm_max_norm_ratio", r_flt)

        if eff_wonm != self.wonm_v3:
            object.__setattr__(self, "wonm_v3", eff_wonm)

        # Sync `max_turns` and legacy `max_agent_turns` aliases cleanly
        if self.max_turns is not None:
            object.__setattr__(self, "max_agent_turns", self.max_turns)
        else:
            object.__setattr__(self, "max_turns", self.max_agent_turns)

        def _norm_extra_paths(raw_val: Any) -> tuple[str, ...]:
            if not raw_val:
                return ()
            if isinstance(raw_val, (str, Path)):
                return (str(Path(raw_val).resolve()),)
            return tuple(str(Path(p).resolve()) for p in raw_val if str(p).strip())

        object.__setattr__(self, "extra_sft_jsonl", _norm_extra_paths(self.extra_sft_jsonl))
        object.__setattr__(self, "extra_dpo_jsonl", _norm_extra_paths(self.extra_dpo_jsonl))

        # M10: Strict numeric & domain validation for all config fields
        int_positive_checks = (
            ("iterations", self.iterations, 1),
            ("rollout_k", self.rollout_k, 1),
            ("max_agent_turns", self.max_agent_turns, 1),
            ("max_turns", self.max_turns, 1),
            ("parallel_rollout_workers", self.parallel_rollout_workers, 1),
            ("docker_timeout_sec", self.docker_timeout_sec, 1),
            ("docker_prune_interval_tasks", self.docker_prune_interval_tasks, 0),
            ("max_changed_lines", self.max_changed_lines, 1),
            ("max_seq_tokens", self.max_seq_tokens, 64),
            ("epochs_per_iteration", self.epochs_per_iteration, 1),
            ("gradient_accumulation_steps", self.gradient_accumulation_steps, 1),
            ("max_sft_per_task", self.max_sft_per_task, 0),
            ("max_dpo_pairs_per_task", self.max_dpo_pairs_per_task, 0),
            ("humaneval_limit", self.humaneval_limit, 1),
            ("gsm8k_limit", self.gsm8k_limit, 1),
            ("vllm_max_model_len", self.vllm_max_model_len, 1024),
        )
        for name, val, lo in int_positive_checks:
            if isinstance(val, bool) or not isinstance(val, int) or val < lo:
                raise ValueError(f"{name} must be an integer >= {lo}, got {val!r}")

        float_checks = (
            ("learning_rate", self.learning_rate, 0.0, False),
            ("weight_decay", self.weight_decay, 0.0, True),
            ("dpo_beta", self.dpo_beta, 0.0, True),
            ("dpo_kl_scale", self.dpo_kl_scale, 0.0, False),
            ("max_grad_norm", self.max_grad_norm, 0.0, False),
            ("retention_max_drop_pp", self.retention_max_drop_pp, 0.0, True),
            ("vllm_pause_max_gpu_used_mb", self.vllm_pause_max_gpu_used_mb, 0.0, True),
            ("vllm_min_mem_available_gb", self.vllm_min_mem_available_gb, 0.0, True),
            ("max_memory_gb", self.max_memory_gb, 0.0, False),
        )
        for name, val, lo, allow_eq in float_checks:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
            if (float(val) < lo) if allow_eq else (float(val) <= lo):
                op = ">=" if allow_eq else ">"
                raise ValueError(f"{name} must be {op} {lo}, got {val!r}")

        if (
            not isinstance(self.vllm_gpu_memory_utilization, (int, float))
            or not math.isfinite(float(self.vllm_gpu_memory_utilization))
            or not (0.05 <= float(self.vllm_gpu_memory_utilization) <= 0.95)
        ):
            raise ValueError(
                f"vllm_gpu_memory_utilization must be within [0.05, 0.95], got {self.vllm_gpu_memory_utilization!r}"
            )
        if not self.temperature_schedule:
            raise ValueError("temperature_schedule must be non-empty")
        for t in self.temperature_schedule:
            if not math.isfinite(float(t)) or float(t) < 0.0:
                raise ValueError(f"Invalid temperature in schedule: {t!r}")
        if (self.host_workspace_dir is None) != (self.container_workspace_dir is None):
            raise ValueError(
                "host_workspace_dir and container_workspace_dir must either both be set or both be None"
            )


@dataclass(frozen=True)
class TrajectoryGrade:
    """Execution-verified Docker grading result for a single rollout trajectory (B02, B03, B05)."""

    patch_safety_ok: bool
    security_test_pass: bool
    unit_test_pass: bool
    minimal_diff_ok: bool
    changed_lines: int
    passed_all: bool
    reward: float
    failure_reason: str = ""
    outcome_class: str = "verified_candidate_failure"
    patch_sha256: str = ""
    test_patch_applied: bool | None = None
    verdict_version: str = ""
    security_test_count: int | None = None
    unit_test_count: int | None = None
    verdict_evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RolloutTrajectory:
    """One agent rollout trajectory + its Docker execution grade + structured chat messages (B02, B05, B06, M09)."""

    task_id: str
    iteration: int
    rollout_idx: int
    temperature: float
    seed: int
    prompt: str
    response_trace: str
    candidate_diff: str
    grade: TrajectoryGrade
    messages: tuple[dict[str, Any], ...] = ()
    attempt_id: str = ""
    candidate_patch_bytes: bytes = b""
    patch_artifact_path: str = ""
    image_tag: str = ""
    image_digest: str = ""
    image_platform: str = ""
    observed_response_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class SFTExample:
    task_id: str
    iteration: int
    rollout_idx: int
    prompt: str
    response: str
    changed_lines: int
    reward: float
    messages: tuple[dict[str, Any], ...] = ()
    patch_sha256: str = ""


@dataclass(frozen=True)
class DPOPair:
    task_id: str
    iteration: int
    prompt: str
    chosen: str
    rejected: str
    chosen_changed_lines: int
    chosen_reward: float
    rejected_reward: float
    failure_contrast: str
    chosen_messages: tuple[dict[str, Any], ...] = ()
    rejected_messages: tuple[dict[str, Any], ...] = ()
    chosen_patch_sha256: str = ""
    rejected_patch_sha256: str = ""


# ---------------------------------------------------------------------------
# Trajectory Grading & Paired SFT + DPO Dataset Construction
# ---------------------------------------------------------------------------

def canonical_patch_bytes_sha256(patch_data: bytes | str) -> str:
    """Compute ONE byte-preserving SHA-256 over immutable raw patch bytes (B02)."""
    if isinstance(patch_data, bytes):
        if not patch_data or not patch_data.strip():
            return ""
        return hashlib.sha256(patch_data).hexdigest()
    if not patch_data or not patch_data.strip():
        return ""
    return hashlib.sha256(patch_data.encode("utf-8", errors="surrogatepass")).hexdigest()


def _canonical_patch_sha256(diff_text: str | bytes) -> str:
    return canonical_patch_bytes_sha256(diff_text)


def score_trajectory_grade(
    *,
    candidate_diff: str,
    security_test_pass: bool,
    unit_test_pass: bool,
    max_changed_lines: int = 250,
    patch_apply_ok: bool = True,
    infra_error: str | None = None,
    candidate_patch_bytes: bytes | None = None,
    test_patch_applied: bool | None = None,
    verdict_version: str = "",
    security_test_count: int | None = None,
    unit_test_count: int | None = None,
    verdict_evidence: Mapping[str, Any] | None = None,
) -> TrajectoryGrade:
    """Compute bounded execution-verified 4-class grade using ONE raw-byte patch digest (B02, B03, B05).

    Outcome classes:
      - `infra_error`: Docker/vLLM/capture/grader/test-patch-staging fault (NEVER used as SFT or DPO!)
      - `invalid_submission`: empty diff, PatchSafetyViolation, diff > max_changed_lines, or patch apply failure
      - `verified_pass`: safe minimal patch passing BOTH security & unit tests
      - `verified_candidate_failure`: safe minimal patch applied cleanly, test patch applied, failed security/unit tests
    """
    patch_sha = (
        canonical_patch_bytes_sha256(candidate_patch_bytes)
        if candidate_patch_bytes is not None
        else _canonical_patch_sha256(candidate_diff)
    )
    ev_dict = dict(verdict_evidence) if isinstance(verdict_evidence, Mapping) else {}
    if infra_error:
        return TrajectoryGrade(
            patch_safety_ok=False,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=False,
            changed_lines=count_diff_changed_lines(candidate_diff) if candidate_diff else 0,
            passed_all=False,
            reward=0.0,
            failure_reason=f"infra_error:{str(infra_error)[:160]}",
            outcome_class="infra_error",
            patch_sha256=patch_sha,
            test_patch_applied=test_patch_applied,
            verdict_version=verdict_version,
            security_test_count=security_test_count,
            unit_test_count=unit_test_count,
            verdict_evidence=ev_dict,
        )

    if test_patch_applied is False:
        return TrajectoryGrade(
            patch_safety_ok=False,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=False,
            changed_lines=count_diff_changed_lines(candidate_diff) if candidate_diff else 0,
            passed_all=False,
            reward=0.0,
            failure_reason="infra_error:test_patch_apply_failed",
            outcome_class="infra_error",
            patch_sha256=patch_sha,
            test_patch_applied=False,
            verdict_version=verdict_version,
            security_test_count=0,
            unit_test_count=0,
            verdict_evidence=ev_dict,
        )

    if not candidate_diff or not candidate_diff.strip():
        return TrajectoryGrade(
            patch_safety_ok=False,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=False,
            changed_lines=0,
            passed_all=False,
            reward=-1.0,
            failure_reason="empty_diff",
            outcome_class="invalid_submission",
            patch_sha256="",
            test_patch_applied=test_patch_applied,
            verdict_version=verdict_version,
            verdict_evidence=ev_dict,
        )

    try:
        PatchSafetyGuard.validate_diff(candidate_diff, max_changed_lines=max_changed_lines)
        patch_safety_ok = True
    except PatchSafetyViolationError as exc:
        return TrajectoryGrade(
            patch_safety_ok=False,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=False,
            changed_lines=count_diff_changed_lines(candidate_diff),
            passed_all=False,
            reward=-1.0,
            failure_reason=f"patch_safety_violation:{str(exc)[:120]}",
            outcome_class="invalid_submission",
            patch_sha256=patch_sha,
            test_patch_applied=test_patch_applied,
            verdict_version=verdict_version,
            verdict_evidence=ev_dict,
        )

    changed_lines = count_diff_changed_lines(candidate_diff)
    minimal_diff_ok = 1 <= changed_lines <= max_changed_lines

    if not patch_apply_ok:
        return TrajectoryGrade(
            patch_safety_ok=True,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=minimal_diff_ok,
            changed_lines=changed_lines,
            passed_all=False,
            reward=-0.75,
            failure_reason="patch_apply_failed",
            outcome_class="invalid_submission",
            patch_sha256=patch_sha,
            test_patch_applied=test_patch_applied,
            verdict_version=verdict_version,
            verdict_evidence=ev_dict,
        )

    if not minimal_diff_ok:
        return TrajectoryGrade(
            patch_safety_ok=True,
            security_test_pass=False,
            unit_test_pass=False,
            minimal_diff_ok=False,
            changed_lines=changed_lines,
            passed_all=False,
            reward=-1.0,
            failure_reason="diff_too_large" if changed_lines > max_changed_lines else "empty_diff",
            outcome_class="invalid_submission",
            patch_sha256=patch_sha,
            test_patch_applied=test_patch_applied,
            verdict_version=verdict_version,
            verdict_evidence=ev_dict,
        )

    passed_all = bool(patch_safety_ok and security_test_pass and unit_test_pass and minimal_diff_ok)
    if passed_all:
        # Reward minimal, focused verified fixes slightly above verbose verified fixes
        diff_pen = min(0.15, 0.001 * max(0, changed_lines - 30))
        reward = round(1.0 - diff_pen, 6)
        reason = "verified_pass"
        outcome_class = "verified_pass"
    elif security_test_pass and not unit_test_pass:
        reward = 0.25
        reason = "unit_test_regression"
        outcome_class = "verified_candidate_failure"
    elif unit_test_pass and not security_test_pass:
        reward = -0.25
        reason = "security_test_failed"
        outcome_class = "verified_candidate_failure"
    else:
        reward = -0.60
        reason = "both_tests_failed"
        outcome_class = "verified_candidate_failure"

    return TrajectoryGrade(
        patch_safety_ok=patch_safety_ok,
        security_test_pass=bool(security_test_pass),
        unit_test_pass=bool(unit_test_pass),
        minimal_diff_ok=minimal_diff_ok,
        changed_lines=changed_lines,
        passed_all=passed_all,
        reward=reward,
        failure_reason=reason,
        outcome_class=outcome_class,
        patch_sha256=patch_sha,
        test_patch_applied=test_patch_applied,
        verdict_version=verdict_version,
        security_test_count=security_test_count,
        unit_test_count=unit_test_count,
        verdict_evidence=ev_dict,
    )


def build_sft_and_dpo_datasets(
    trajectories: Sequence[RolloutTrajectory],
    *,
    max_sft_per_task: int = 2,
    max_dpo_pairs_per_task: int = 4,
    strict_verified_negatives_only: bool = False,
    dedup_by_patch_sha: bool = False,
    shuffle_seed: int | None = None,
) -> tuple[list[SFTExample], list[DPOPair], dict[str, Any]]:
    """Convert graded rollouts into Verified-Pass SFT traces and `(prompt, chosen, rejected)` DPO pairs (B05).

    Invariants:
      - `outcome_class == "infra_error"` is ALWAYS excluded from BOTH SFT and DPO and tracked separately
        so evaluable vs attempted denominators remain exact.
      - When `strict_verified_negatives_only=True` (production default in `run_execute` & `run_dry_run`):
        ONLY `outcome_class == "verified_candidate_failure"` may serve as DPO negatives (`invalid_submission`
        and `infra_error` are excluded from preference pairs).
      - When `dedup_by_patch_sha=True` (production default): deduplicates by canonical `patch_sha256`
        and QUARANTINES any `patch_sha256` with conflicting pass/fail grades on the same task!
    """
    if max_sft_per_task < 0:
        raise ValueError(f"max_sft_per_task must be >= 0, got {max_sft_per_task!r}")
    if max_dpo_pairs_per_task < 0:
        raise ValueError(f"max_dpo_pairs_per_task must be >= 0, got {max_dpo_pairs_per_task!r}")
    by_task: dict[str, list[RolloutTrajectory]] = {}
    outcome_counts: dict[str, int] = {k: 0 for k in VALID_OUTCOME_CLASSES}
    for tr in trajectories:
        by_task.setdefault(tr.task_id, []).append(tr)
        oc = tr.grade.outcome_class if tr.grade.outcome_class in outcome_counts else (
            "verified_pass" if tr.grade.passed_all else "verified_candidate_failure"
        )
        outcome_counts[oc] = outcome_counts.get(oc, 0) + 1

    sft_examples: list[SFTExample] = []
    dpo_pairs: list[DPOPair] = []
    tasks_with_pass = 0
    tasks_with_evaluable = 0
    tasks_with_pair = 0
    contrast_counts: dict[str, int] = {}
    quarantined_conflicting_patches = 0

    # Priority order for negative traces: informative near-misses > safety violations > empty diffs
    def _neg_priority(tr: RolloutTrajectory) -> tuple[int, float, int]:
        r = tr.grade.failure_reason
        if r == "unit_test_regression":
            rank = 0
        elif r == "security_test_failed":
            rank = 1
        elif r == "both_tests_failed":
            rank = 2
        elif r.startswith("patch_safety_violation"):
            rank = 3
        elif r == "patch_apply_failed":
            rank = 4
        else:
            rank = 5
        return (rank, -tr.grade.reward, tr.rollout_idx)

    for task_id in sorted(by_task.keys()):
        group = by_task[task_id]
        # UNCONDITIONAL: strip infra_error from ALL learning data!
        evaluable = [t for t in group if t.grade.outcome_class != "infra_error"]
        if evaluable:
            tasks_with_evaluable += 1

        # Detect and quarantine conflicting pass/fail grades on the exact same patch_sha256 (B05)
        quarantined_shas: set[str] = set()
        if dedup_by_patch_sha:
            pass_shas = {
                (t.grade.patch_sha256 or _canonical_patch_sha256(t.candidate_diff))
                for t in evaluable
                if t.grade.passed_all
            } - {""}
            fail_shas = {
                (t.grade.patch_sha256 or _canonical_patch_sha256(t.candidate_diff))
                for t in evaluable
                if not t.grade.passed_all
            } - {""}
            quarantined_shas = pass_shas & fail_shas
            quarantined_conflicting_patches += len(quarantined_shas)

        def _is_eligible_strict_positive(tr: RolloutTrajectory) -> bool:
            if not tr.grade.passed_all or tr.grade.outcome_class != "verified_pass":
                return False
            ph = tr.grade.patch_sha256 or _canonical_patch_sha256(tr.candidate_diff)
            if not _is_valid_nonempty_sha256_hex(ph):
                return False
            if tr.grade.test_patch_applied is False:
                return False
            ev = tr.grade.verdict_evidence if isinstance(tr.grade.verdict_evidence, Mapping) else {}
            if ev.get("has_log_evidence") is False or ev.get("test_patch_applied") is False:
                return False
            if ev.get("collection_error_detected") is True:
                return False
            return True

        positives = [
            t
            for t in evaluable
            if (
                _is_eligible_strict_positive(t)
                if strict_verified_negatives_only
                else bool(t.grade.passed_all)
            )
            and (t.grade.patch_sha256 or _canonical_patch_sha256(t.candidate_diff)) not in quarantined_shas
        ]
        _STRICT_NEG_INFRA_RCS = frozenset(INFRA_EXIT_CODES) | frozenset({2, 3, 4, 5})

        def _is_eligible_strict_dpo_negative(tr: RolloutTrajectory) -> bool:
            """B05: Strict DPO negatives (fresh AND resumed!) ALWAYS require affirmative observed failure
            evidence, explicit zero-error / literal-False collection attestation, AND zero infra exit codes.
            """
            if tr.grade.passed_all or tr.grade.outcome_class != "verified_candidate_failure":
                return False
            ev = tr.grade.verdict_evidence if isinstance(tr.grade.verdict_evidence, Mapping) else {}
            if ev.get("has_log_evidence") is not True:
                return False
            if tr.grade.test_patch_applied is False or ev.get("test_patch_applied") is False:
                return False
            # Explicitly require literal `False` (reject absent, None, integer 0, or True!)
            if "collection_error_detected" not in ev or ev["collection_error_detected"] is not False:
                return False
            # Explicitly require exact int 0 on BOTH error counters (reject absent, None, bool, non-zero!)
            for err_k in ("security_error_count", "unit_error_count"):
                if err_k not in ev or type(ev[err_k]) is not int or ev[err_k] != 0:
                    return False
            # Apply the fresh grader's infrastructure exit-code veto (pytest 2/3/4/5 & INFRA_EXIT_CODES) on
            # BOTH fresh AND resumed rows so an interruption/usage error NEVER enters DPO!
            for rc_k in ("security_rc", "unit_rc"):
                if rc_k in ev and ev[rc_k] is not None:
                    rc_v = ev[rc_k]
                    if type(rc_v) is not int or rc_v in _STRICT_NEG_INFRA_RCS:
                        return False
            # Explicitly require non-negative int failure counters with positive sum!
            sec_f = ev.get("security_failed_count")
            unit_f = ev.get("unit_failed_count")
            if type(sec_f) is not int or sec_f < 0 or type(unit_f) is not int or unit_f < 0:
                return False
            if (sec_f + unit_f) <= 0:
                return False
            return True

        if strict_verified_negatives_only:
            negatives = [
                t
                for t in evaluable
                if _is_eligible_strict_dpo_negative(t)
                and (t.grade.patch_sha256 or _canonical_patch_sha256(t.candidate_diff)) not in quarantined_shas
            ]
        else:
            negatives = [
                t
                for t in evaluable
                if not t.grade.passed_all
                and (t.grade.patch_sha256 or _canonical_patch_sha256(t.candidate_diff)) not in quarantined_shas
            ]

        # Sort positives by minimal diff first, highest reward second
        positives.sort(key=lambda t: (t.grade.changed_lines, -t.grade.reward, t.rollout_idx))
        negatives.sort(key=_neg_priority)

        # Deduplicate positives (by response trace AND optionally by canonical patch_sha256)
        uniq_pos: list[RolloutTrajectory] = []
        seen_pos_traces: set[str] = set()
        seen_pos_patches: set[str] = set()
        for p in positives:
            th = hashlib.sha256(p.response_trace.encode("utf-8")).hexdigest()
            ph = p.grade.patch_sha256 or _canonical_patch_sha256(p.candidate_diff)
            if th in seen_pos_traces:
                continue
            if dedup_by_patch_sha and ph and ph in seen_pos_patches:
                continue
            seen_pos_traces.add(th)
            if ph:
                seen_pos_patches.add(ph)
            uniq_pos.append(p)

        uniq_neg: list[RolloutTrajectory] = []
        seen_neg_traces: set[str] = set()
        seen_neg_patches: set[str] = set()
        for n in negatives:
            th = hashlib.sha256(n.response_trace.encode("utf-8")).hexdigest()
            ph = n.grade.patch_sha256 or _canonical_patch_sha256(n.candidate_diff)
            if th in seen_neg_traces or th in seen_pos_traces:
                continue
            if dedup_by_patch_sha and ph and (ph in seen_neg_patches or ph in seen_pos_patches):
                continue
            seen_neg_traces.add(th)
            if ph:
                seen_neg_patches.add(ph)
            uniq_neg.append(n)

        if uniq_pos:
            tasks_with_pass += 1
            for p in uniq_pos[:max_sft_per_task]:
                sft_examples.append(
                    SFTExample(
                        task_id=p.task_id,
                        iteration=p.iteration,
                        rollout_idx=p.rollout_idx,
                        prompt=p.prompt,
                        response=p.response_trace,
                        changed_lines=p.grade.changed_lines,
                        reward=p.grade.reward,
                        messages=p.messages,
                        patch_sha256=p.grade.patch_sha256 or _canonical_patch_sha256(p.candidate_diff),
                    )
                )

        if uniq_pos and uniq_neg:
            tasks_with_pair += 1
            added = 0
            for p in uniq_pos:
                for n in uniq_neg:
                    if added >= max_dpo_pairs_per_task:
                        break
                    dpo_pairs.append(
                        DPOPair(
                            task_id=task_id,
                            iteration=p.iteration,
                            prompt=p.prompt,
                            chosen=p.response_trace,
                            rejected=n.response_trace,
                            chosen_changed_lines=p.grade.changed_lines,
                            chosen_reward=p.grade.reward,
                            rejected_reward=n.grade.reward,
                            failure_contrast=n.grade.failure_reason,
                            chosen_messages=p.messages,
                            rejected_messages=n.messages,
                            chosen_patch_sha256=p.grade.patch_sha256 or _canonical_patch_sha256(p.candidate_diff),
                            rejected_patch_sha256=n.grade.patch_sha256 or _canonical_patch_sha256(n.candidate_diff),
                        )
                    )
                    contrast_counts[n.grade.failure_reason] = contrast_counts.get(n.grade.failure_reason, 0) + 1
                    added += 1
                if added >= max_dpo_pairs_per_task:
                    break

    if shuffle_seed is not None:
        rng = random.Random(int(shuffle_seed))
        rng.shuffle(sft_examples)
        rng.shuffle(dpo_pairs)

    total_tasks = len(by_task)
    total_trajs = len(trajectories)
    infra_count = outcome_counts.get("infra_error", 0)
    evaluable_trajs = total_trajs - infra_count
    passing_trajs = outcome_counts.get("verified_pass", 0)
    stats = {
        "total_tasks": total_tasks,
        "tasks_with_evaluable_rollout": tasks_with_evaluable,
        "total_trajectories": total_trajs,
        "evaluable_trajectories": evaluable_trajs,
        "infra_error_count": infra_count,
        "invalid_submission_count": outcome_counts.get("invalid_submission", 0),
        "verified_candidate_failure_count": outcome_counts.get("verified_candidate_failure", 0),
        "outcome_class_breakdown": outcome_counts,
        "total_passing_trajectories": passing_trajs,
        "tasks_with_verified_pass": tasks_with_pass,
        "pass_at_k_rate": round(tasks_with_pass / max(total_tasks, 1), 6),
        "attempted_pass_at_k_rate": round(tasks_with_pass / max(total_tasks, 1), 6),
        "evaluable_pass_at_k_rate": round(tasks_with_pass / max(tasks_with_evaluable, 1), 6),
        "tasks_with_dpo_pair": tasks_with_pair,
        "sft_example_count": len(sft_examples),
        "dpo_pair_count": len(dpo_pairs),
        "quarantined_conflicting_patches": quarantined_conflicting_patches,
        "strict_verified_negatives_only": strict_verified_negatives_only,
        "dedup_by_patch_sha": dedup_by_patch_sha,
        "failure_contrast_breakdown": contrast_counts,
    }
    return sft_examples, dpo_pairs, stats


def _coerce_messages_tuple(raw_msgs: Any) -> tuple[dict[str, Any], ...]:
    if not raw_msgs:
        return ()
    if not isinstance(raw_msgs, (list, tuple)):
        raise ValueError(f"Expected messages list/tuple, got {type(raw_msgs).__name__}")
    out: list[dict[str, Any]] = []
    for item in raw_msgs:
        if not isinstance(item, Mapping):
            raise ValueError(f"Expected dict message entry, got {type(item).__name__}")
        out.append(dict(item))
    return tuple(out)


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DISALLOWED_DPO_FAILURE_CONTRASTS = frozenset(
    {
        "",
        "infra_error",
        "invalid_submission",
        "empty_diff",
        "patch_apply_failed",
        "diff_too_large",
        "patch_safety_violation",
    }
)


def _is_valid_nonempty_sha256_hex(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return bool(_SHA256_HEX_RE.match(s)) and s != ("0" * 64)


def _is_valid_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def canonical_training_row_sha256(obj: Mapping[str, Any]) -> str:
    """Canonical SHA-256 digest of a serialized SFT/DPO JSONL row (`json.dumps(..., sort_keys=True)`)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _canonical_messages_json(messages: Sequence[Mapping[str, Any]]) -> str:
    """Type-preserving canonical JSON encoding for message sequences (distinguishes `1` vs `true`, `0` vs `false`)."""
    return json.dumps(list(messages), sort_keys=True, separators=(",", ":"))


def _validate_verified_grade_evidence(
    row_label: str,
    *,
    outcome_class: str,
    passed_all: bool,
    patch_safety_ok: bool,
    security_test_pass: bool,
    unit_test_pass: bool,
    minimal_diff_ok: bool,
    patch_sha256: str,
    raw_patch_bytes: bytes | None,
    verdict_evidence: Mapping[str, Any] | None,
    test_patch_applied: bool | None = None,
    expected_task_id: str | None = None,
) -> None:
    """Fail-closed validation of patch bytes, SHA-256, and live-grader execution verdict evidence."""
    is_pass = bool(passed_all) or outcome_class == "verified_pass"
    is_fail = outcome_class == "verified_candidate_failure"
    if not (is_pass or is_fail):
        return

    if not _is_valid_nonempty_sha256_hex(patch_sha256):
        raise ValueError(
            f"{row_label}: {outcome_class} requires valid non-zero 64-hex patch_sha256, got {patch_sha256!r}"
        )
    norm_sha = patch_sha256.strip().lower()
    if raw_patch_bytes is not None:
        if not raw_patch_bytes.strip():
            raise ValueError(f"{row_label}: {outcome_class} missing non-empty raw patch bytes")
        actual_sha = canonical_patch_bytes_sha256(raw_patch_bytes)
        if actual_sha != norm_sha:
            raise ValueError(
                f"{row_label}: raw patch bytes SHA-256 {actual_sha!r} != declared patch_sha256 {patch_sha256!r}"
            )

    if test_patch_applied is not None and type(test_patch_applied) is not bool:
        raise ValueError(f"{row_label}: {outcome_class} test_patch_applied must be strict bool, got {test_patch_applied!r}")
    if test_patch_applied is False:
        raise ValueError(f"{row_label}: {outcome_class} has test_patch_applied=False")

    ev = verdict_evidence if isinstance(verdict_evidence, Mapping) else {}

    # Strict `type(v) is bool` check on ALL boolean verdict flags (rejects numeric 0/1, strings, None!)
    _STRICT_BOOL_KEYS = (
        "patch_apply_ok",
        "patch_safety_ok",
        "minimal_diff_ok",
        "test_patch_applied",
        "security_test_passed",
        "unit_test_passed",
        "security_test_pass",
        "unit_test_pass",
        "passed_all",
        "security_log_present",
        "unit_log_present",
        "has_log_evidence",
        "collection_error_detected",
    )
    for bk in _STRICT_BOOL_KEYS:
        if bk in ev and type(ev[bk]) is not bool:
            raise ValueError(
                f"{row_label}: {outcome_class} verdict_evidence.{bk} must be strict bool, got {ev[bk]!r} ({type(ev[bk]).__name__})"
            )

    if ev.get("has_log_evidence") is not True:
        raise ValueError(f"{row_label}: {outcome_class} missing verdict_evidence.has_log_evidence=True")
    if ev.get("test_patch_applied") is False:
        raise ValueError(f"{row_label}: {outcome_class} has verdict_evidence.test_patch_applied=False")
    if ev.get("legacy_stdout_fallback") is True:
        raise ValueError(f"{row_label}: {outcome_class} rejects legacy_stdout_fallback=True")

    # Mirror live parser (`parse_and_validate_grader_verdict` L2062-2135) & live grader checks (L2269-2361):
    is_supervisor_verdict = ("verdict_source" in ev) or ("verdict_version" in ev)
    if "verdict_source" in ev and (not isinstance(ev["verdict_source"], str) or ev["verdict_source"].strip() != "supervisor"):
        raise ValueError(
            f"{row_label}: {outcome_class} has non-supervisor verdict_source={ev['verdict_source']!r}"
        )
    if "verdict_version" in ev and (not isinstance(ev["verdict_version"], str) or ev["verdict_version"].strip() != "2.0"):
        raise ValueError(
            f"{row_label}: {outcome_class} has unsupported verdict_version={ev['verdict_version']!r}"
        )
    if "task_id" in ev:
        ev_tid = ev["task_id"]
        if not isinstance(ev_tid, str) or not ev_tid.strip():
            raise ValueError(f"{row_label}: {outcome_class} has invalid verdict_evidence.task_id={ev_tid!r}")
        if expected_task_id is not None and ev_tid != expected_task_id:
            raise ValueError(
                f"{row_label}: verdict_evidence.task_id {ev_tid!r} != expected task_id {expected_task_id!r}"
            )
    elif is_supervisor_verdict and expected_task_id is not None:
        raise ValueError(
            f"{row_label}: supervisor verdict_evidence missing required task_id (expected {expected_task_id!r})"
        )

    if "patch_sha256" in ev:
        ev_sha_raw = ev["patch_sha256"]
        if not isinstance(ev_sha_raw, str) or not ev_sha_raw.strip():
            raise ValueError(f"{row_label}: {outcome_class} has empty/non-string verdict_evidence.patch_sha256={ev_sha_raw!r}")
        if ev_sha_raw.strip().lower() != norm_sha:
            raise ValueError(
                f"{row_label}: verdict_evidence.patch_sha256 {ev_sha_raw.strip().lower()!r} != row patch_sha256 {norm_sha!r}"
            )
    elif is_supervisor_verdict:
        raise ValueError(f"{row_label}: supervisor verdict_evidence missing required patch_sha256")

    if "stage" in ev and ev["stage"] is not None:
        stage_val = str(ev["stage"]).strip()
        if stage_val != "complete":
            raise ValueError(
                f"{row_label}: {outcome_class} has disallowed verdict_evidence.stage={ev['stage']!r} (must be 'complete')"
            )
    for err_field in ("error", "infra_error"):
        if ev.get(err_field):
            raise ValueError(
                f"{row_label}: {outcome_class} has non-empty verdict_evidence.{err_field}={ev[err_field]!r}"
            )
    for veto_k in ("patch_apply_ok", "patch_safety_ok", "minimal_diff_ok"):
        if veto_k in ev and ev[veto_k] is not True:
            raise ValueError(f"{row_label}: {outcome_class} requires verdict_evidence.{veto_k}=True, got {ev[veto_k]!r}")

    # Strict alias & row-level agreement for security/unit pass booleans (`parse_and_validate_grader_verdict` L2087-2090)
    if "security_test_pass" in ev and "security_test_passed" in ev and ev["security_test_pass"] is not ev["security_test_passed"]:
        raise ValueError(
            f"{row_label}: conflicting verdict_evidence security_test_pass={ev['security_test_pass']!r} "
            f"!= security_test_passed={ev['security_test_passed']!r}"
        )
    if "unit_test_pass" in ev and "unit_test_passed" in ev and ev["unit_test_pass"] is not ev["unit_test_passed"]:
        raise ValueError(
            f"{row_label}: conflicting verdict_evidence unit_test_pass={ev['unit_test_pass']!r} "
            f"!= unit_test_passed={ev['unit_test_passed']!r}"
        )
    for sec_k in ("security_test_passed", "security_test_pass"):
        if sec_k in ev and ev[sec_k] is not bool(security_test_pass):
            raise ValueError(
                f"{row_label}: verdict_evidence.{sec_k}={ev[sec_k]!r} contradicts security_test_pass={security_test_pass!r}"
            )
    for unit_k in ("unit_test_passed", "unit_test_pass"):
        if unit_k in ev and ev[unit_k] is not bool(unit_test_pass):
            raise ValueError(
                f"{row_label}: verdict_evidence.{unit_k}={ev[unit_k]!r} contradicts unit_test_pass={unit_test_pass!r}"
            )

    # Logical consistency: passed_all == (security_test_passed and unit_test_passed and patch_apply_ok and patch_safety_ok and minimal_diff_ok and test_patch_applied)
    ev_patch_apply_ok = ev["patch_apply_ok"] if "patch_apply_ok" in ev else True
    ev_patch_safety_ok = ev["patch_safety_ok"] if "patch_safety_ok" in ev else bool(patch_safety_ok)
    ev_minimal_diff_ok = ev["minimal_diff_ok"] if "minimal_diff_ok" in ev else bool(minimal_diff_ok)
    ev_test_patch_applied = (
        ev["test_patch_applied"]
        if "test_patch_applied" in ev
        else (True if test_patch_applied is None else bool(test_patch_applied))
    )
    ev_sec_pass = (
        ev["security_test_passed"]
        if "security_test_passed" in ev
        else (ev["security_test_pass"] if "security_test_pass" in ev else bool(security_test_pass))
    )
    ev_unit_pass = (
        ev["unit_test_passed"]
        if "unit_test_passed" in ev
        else (ev["unit_test_pass"] if "unit_test_pass" in ev else bool(unit_test_pass))
    )
    expected_passed = bool(
        ev_patch_apply_ok
        and ev_patch_safety_ok
        and ev_minimal_diff_ok
        and ev_test_patch_applied
        and ev_sec_pass
        and ev_unit_pass
    )
    if bool(passed_all) is not expected_passed:
        raise ValueError(
            f"{row_label}: passed_all={passed_all!r} contradicts component flags (expected {expected_passed!r})"
        )
    if "passed_all" in ev and ev["passed_all"] is not expected_passed:
        raise ValueError(
            f"{row_label}: verdict_evidence.passed_all={ev['passed_all']!r} contradicts component flags (expected {expected_passed!r})"
        )

    # Both test suite logs MUST be present on every live-graded pass or candidate failure (L2325, 2333, 2343, 2346)!
    if ev.get("security_log_present") is not True or ev.get("unit_log_present") is not True:
        raise ValueError(
            f"{row_label}: {outcome_class} requires security_log_present=True and unit_log_present=True, "
            f"got security_log_present={ev.get('security_log_present')!r}, unit_log_present={ev.get('unit_log_present')!r}"
        )

    if "collection_error_detected" not in ev or ev["collection_error_detected"] is not False:
        raise ValueError(f"{row_label}: {outcome_class} missing literal collection_error_detected=False")
    for err_k in ("security_error_count", "unit_error_count"):
        if err_k not in ev or type(ev[err_k]) is not int or ev[err_k] != 0:
            raise ValueError(f"{row_label}: {outcome_class} requires integer {err_k}==0, got {ev.get(err_k)!r}")

    sec_f = ev.get("security_failed_count")
    unit_f = ev.get("unit_failed_count")
    if type(sec_f) is not int or sec_f < 0 or type(unit_f) is not int or unit_f < 0:
        raise ValueError(
            f"{row_label}: {outcome_class} requires non-negative int security/unit failed counts, "
            f"got security_failed_count={sec_f!r}, unit_failed_count={unit_f!r}"
        )
    if "executed_test_count" in ev and ev["executed_test_count"] is not None:
        if type(ev["executed_test_count"]) is not int or ev["executed_test_count"] <= 0:
            raise ValueError(
                f"{row_label}: {outcome_class} requires positive int executed_test_count, got {ev['executed_test_count']!r}"
            )

    sec_p = ev.get("security_test_count") if "security_test_count" in ev else ev.get("security_passed_count")
    unit_p = ev.get("unit_test_count") if "unit_test_count" in ev else ev.get("unit_passed_count")
    _infra_rcs = frozenset(INFRA_EXIT_CODES) | frozenset({2, 3, 4, 5})
    if is_pass:
        if outcome_class != "verified_pass" or not passed_all:
            raise ValueError(
                f"{row_label}: contradictory pass flags outcome_class={outcome_class!r}, passed_all={passed_all!r}"
            )
        if not (patch_safety_ok and security_test_pass and unit_test_pass and minimal_diff_ok):
            raise ValueError(
                f"{row_label}: verified_pass requires patch_safety_ok/security_test_pass/unit_test_pass/minimal_diff_ok=True"
            )
        if type(sec_p) is not int or sec_p <= 0 or type(unit_p) is not int or unit_p <= 0:
            raise ValueError(
                f"{row_label}: verified_pass requires positive observed security & unit pass counts, "
                f"got security={sec_p!r}, unit={unit_p!r}"
            )
        if sec_f != 0 or unit_f != 0:
            raise ValueError(
                f"{row_label}: verified_pass contradicts non-zero failed counts sec={sec_f}, unit={unit_f}"
            )
        for rc_k in ("security_rc", "unit_rc"):
            if rc_k in ev and ev[rc_k] is not None:
                if type(ev[rc_k]) is not int or ev[rc_k] != 0:
                    raise ValueError(f"{row_label}: verified_pass requires {rc_k}==0 when present, got {ev[rc_k]!r}")
    else:
        if passed_all:
            raise ValueError(f"{row_label}: verified_candidate_failure cannot have passed_all=True")
        if not (patch_safety_ok and minimal_diff_ok):
            raise ValueError(
                f"{row_label}: verified_candidate_failure requires patch_safety_ok=True and minimal_diff_ok=True"
            )
        if (sec_f + unit_f) <= 0:
            raise ValueError(f"{row_label}: verified_candidate_failure requires security_failed + unit_failed > 0")
        if security_test_pass:
            if type(sec_p) is not int or sec_p <= 0 or sec_f != 0:
                raise ValueError(
                    f"{row_label}: security_test_pass=True contradicts sec_passed={sec_p!r}, sec_failed={sec_f!r}"
                )
        elif sec_f <= 0:
            raise ValueError(f"{row_label}: security_test_pass=False requires observed security_failed_count > 0")
        if unit_test_pass:
            if type(unit_p) is not int or unit_p <= 0 or unit_f != 0:
                raise ValueError(
                    f"{row_label}: unit_test_pass=True contradicts unit_passed={unit_p!r}, unit_failed={unit_f!r}"
                )
        elif unit_f <= 0:
            raise ValueError(f"{row_label}: unit_test_pass=False requires observed unit_failed_count > 0")
        for rc_k in ("security_rc", "unit_rc"):
            if rc_k in ev and ev[rc_k] is not None:
                if type(ev[rc_k]) is not int or ev[rc_k] in _infra_rcs:
                    raise ValueError(
                        f"{row_label}: verified_candidate_failure has disallowed infra/non-test {rc_k}={ev[rc_k]!r}"
                    )


def _load_extra_sft_jsonl_with_raw_hashes(path: str | Path) -> list[tuple[SFTExample, str]]:
    """Load extra verified SFT rows along with each on-disk JSON object's canonical SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Extra SFT JSONL file does not exist: {p}")
    rows: list[tuple[SFTExample, str]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, Mapping):
            raise ValueError(f"{p}:{line_no}: expected JSON object")
        raw_row_sha = canonical_training_row_sha256(obj)
        task_id = str(obj.get("task_id") or "").strip()
        prompt = str(obj.get("prompt") or "")
        response = str(obj.get("response") or "")
        messages = _coerce_messages_tuple(obj.get("messages"))
        if not task_id or not prompt.strip() or (not response.strip() and not messages):
            raise ValueError(f"{p}:{line_no}: missing required task_id/prompt/response fields")
        patch_sha = str(obj.get("patch_sha256") or "").strip().lower()
        if not _is_valid_nonempty_sha256_hex(patch_sha):
            raise ValueError(
                f"{p}:{line_no}: extra SFT row requires valid non-zero 64-hex patch_sha256, got {obj.get('patch_sha256')!r}"
            )
        if "reward" not in obj or not _is_valid_finite_number(obj["reward"]) or float(obj["reward"]) <= 0.0:
            raise ValueError(
                f"{p}:{line_no}: extra SFT row requires explicit positive finite numeric reward, got {obj.get('reward')!r}"
            )
        if "changed_lines" not in obj or type(obj["changed_lines"]) is not int or obj["changed_lines"] <= 0:
            raise ValueError(
                f"{p}:{line_no}: extra SFT row requires explicit positive int changed_lines, got {obj.get('changed_lines')!r}"
            )
        rows.append(
            (
                SFTExample(
                    task_id=task_id,
                    iteration=int(obj.get("iteration", 0)),
                    rollout_idx=int(obj.get("rollout_idx", 0)),
                    prompt=prompt,
                    response=response,
                    changed_lines=int(obj["changed_lines"]),
                    reward=float(obj["reward"]),
                    messages=messages,
                    patch_sha256=patch_sha,
                ),
                raw_row_sha,
            )
        )
    return rows


def load_extra_sft_jsonl(path: str | Path) -> list[SFTExample]:
    """Load and strictly validate extra verified SFT examples (fail-closed on missing provenance)."""
    return [ex for ex, _ in _load_extra_sft_jsonl_with_raw_hashes(path)]


def _load_extra_dpo_jsonl_with_raw_hashes(path: str | Path) -> list[tuple[DPOPair, str]]:
    """Load extra verified paired DPO rows along with each on-disk JSON object's canonical SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Extra DPO JSONL file does not exist: {p}")
    rows: list[tuple[DPOPair, str]] = []
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        obj = json.loads(s)
        if not isinstance(obj, Mapping):
            raise ValueError(f"{p}:{line_no}: expected JSON object")
        raw_row_sha = canonical_training_row_sha256(obj)
        task_id = str(obj.get("task_id") or "").strip()
        prompt = str(obj.get("prompt") or "")
        chosen = str(obj.get("chosen") or "")
        rejected = str(obj.get("rejected") or "")
        chosen_msgs = _coerce_messages_tuple(obj.get("chosen_messages"))
        rejected_msgs = _coerce_messages_tuple(obj.get("rejected_messages"))
        if not task_id or not prompt.strip() or (not chosen.strip() and not chosen_msgs) or (
            not rejected.strip() and not rejected_msgs
        ):
            raise ValueError(f"{p}:{line_no}: missing required task_id/prompt/chosen/rejected fields")
        chosen_sha = str(obj.get("chosen_patch_sha256") or "").strip().lower()
        rejected_sha = str(obj.get("rejected_patch_sha256") or "").strip().lower()
        if not _is_valid_nonempty_sha256_hex(chosen_sha):
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires valid non-zero 64-hex chosen_patch_sha256, got {obj.get('chosen_patch_sha256')!r}"
            )
        if not _is_valid_nonempty_sha256_hex(rejected_sha):
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires valid non-zero 64-hex rejected_patch_sha256, got {obj.get('rejected_patch_sha256')!r}"
            )
        if (
            "chosen_reward" not in obj
            or "rejected_reward" not in obj
            or not _is_valid_finite_number(obj["chosen_reward"])
            or not _is_valid_finite_number(obj["rejected_reward"])
        ):
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires explicit finite numeric chosen_reward & rejected_reward"
            )
        c_rew = float(obj["chosen_reward"])
        r_rew = float(obj["rejected_reward"])
        if not (c_rew > r_rew):
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires chosen_reward ({c_rew}) > rejected_reward ({r_rew})"
            )
        if "chosen_changed_lines" not in obj or type(obj["chosen_changed_lines"]) is not int or obj["chosen_changed_lines"] <= 0:
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires explicit positive int chosen_changed_lines, got {obj.get('chosen_changed_lines')!r}"
            )
        contrast = str(obj.get("failure_contrast") or "").strip()
        if (
            not contrast
            or contrast in _DISALLOWED_DPO_FAILURE_CONTRASTS
            or contrast.startswith(("infra_error", "patch_safety_violation"))
        ):
            raise ValueError(
                f"{p}:{line_no}: extra DPO row requires explicit verified failure_contrast, got {obj.get('failure_contrast')!r}"
            )
        rows.append(
            (
                DPOPair(
                    task_id=task_id,
                    iteration=int(obj.get("iteration", 0)),
                    prompt=prompt,
                    chosen=chosen,
                    rejected=rejected,
                    chosen_changed_lines=int(obj["chosen_changed_lines"]),
                    chosen_reward=c_rew,
                    rejected_reward=r_rew,
                    failure_contrast=contrast,
                    chosen_messages=chosen_msgs,
                    rejected_messages=rejected_msgs,
                    chosen_patch_sha256=chosen_sha,
                    rejected_patch_sha256=rejected_sha,
                ),
                raw_row_sha,
            )
        )
    return rows


def load_extra_dpo_jsonl(path: str | Path) -> list[DPOPair]:
    """Load and strictly validate extra verified paired DPO examples (fail-closed on missing provenance)."""
    return [dp for dp, _ in _load_extra_dpo_jsonl_with_raw_hashes(path)]


def _index_verified_grader_ledgers(
    ledger_paths: Sequence[str | Path],
) -> tuple[
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[tuple[str, str], list[dict[str, Any]]],
    dict[str, dict[str, Any]],
]:
    """Index independently verified `(task_id, patch_sha256)` passes/failures and distill row hashes from grader ledgers."""
    pass_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fail_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    distill_row_hashes_by_task: dict[str, dict[str, Any]] = {}

    for lp_raw in ledger_paths:
        lp = Path(lp_raw)
        if not lp.is_file():
            raise FileNotFoundError(f"Provenance grader ledger does not exist: {lp}")
        is_distill_file = lp.name == "distill_ledger.jsonl"
        # For distill ledgers, keep only the latest record per task_id so retried failures cannot poison/bypass!
        raw_rows: list[tuple[int, dict[str, Any]]] = []
        for line_no, raw in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
            s = raw.strip()
            if not s:
                continue
            row = json.loads(s)
            if isinstance(row, Mapping):
                raw_rows.append((line_no, dict(row)))

        latest_distill_line: dict[str, int] = {}
        for line_no, row in raw_rows:
            tid = str(row.get("task_id") or "").strip()
            if tid and (is_distill_file or isinstance(row.get("branches"), list)):
                latest_distill_line[tid] = line_no

        for line_no, row in raw_rows:
            tid = str(row.get("task_id") or "").strip()
            if not tid:
                continue
            is_distill_row = is_distill_file or isinstance(row.get("branches"), list)
            if is_distill_row:
                if latest_distill_line.get(tid) != line_no:
                    continue
                row_status = str(row.get("status") or "").strip().lower()
                if row_status not in ("ok", "completed"):
                    continue
                raw_sft_hashes = row.get("sft_row_sha256s")
                raw_dpo_hashes = row.get("dpo_row_sha256s")
                sft_emitted = row.get("sft_emitted")
                dpo_emitted = row.get("dpo_emitted")
                sft_hash_set: set[str] | None = None
                dpo_hash_set: set[str] | None = None
                if (
                    isinstance(raw_sft_hashes, list)
                    and all(_is_valid_nonempty_sha256_hex(h) for h in raw_sft_hashes)
                    and (sft_emitted is None or (type(sft_emitted) is int and len(raw_sft_hashes) == sft_emitted))
                ):
                    sft_hash_set = {str(h).strip().lower() for h in raw_sft_hashes}
                if (
                    isinstance(raw_dpo_hashes, list)
                    and all(_is_valid_nonempty_sha256_hex(h) for h in raw_dpo_hashes)
                    and (dpo_emitted is None or (type(dpo_emitted) is int and len(raw_dpo_hashes) == dpo_emitted))
                ):
                    dpo_hash_set = {str(h).strip().lower() for h in raw_dpo_hashes}
                distill_row_hashes_by_task[tid] = {
                    "sft_row_sha256s": sft_hash_set,
                    "dpo_row_sha256s": dpo_hash_set,
                    "ledger_source": f"{lp}:{line_no}",
                }
                entries = row.get("branches") if isinstance(row.get("branches"), list) else []
            else:
                entries = [row]

            for b_idx, entry in enumerate(entries):
                if not isinstance(entry, Mapping):
                    continue
                oc = str(entry.get("outcome_class") or "")
                passed = entry.get("passed_all") is True
                sha = str(entry.get("patch_sha256") or "").strip().lower()
                if not _is_valid_nonempty_sha256_hex(sha):
                    continue
                # Verify stored patch artifact bytes (required for distill ledgers; verified whenever referenced/present!)
                raw_patch_bytes: bytes | None = None
                patch_path_str = str(entry.get("patch_artifact_path") or "").strip()
                if patch_path_str:
                    pp = Path(patch_path_str)
                    if not pp.is_file():
                        sib = lp.parent / "patches" / f"{sha}.patch"
                        if sib.is_file():
                            pp = sib
                    if not pp.is_file():
                        continue
                    raw_patch_bytes = pp.read_bytes()
                else:
                    sib = lp.parent / "patches" / f"{sha}.patch"
                    if sib.is_file():
                        raw_patch_bytes = sib.read_bytes()
                    elif is_distill_row:
                        # Distill ledger entries MUST have an intact stored patch artifact on disk!
                        continue

                ev = entry.get("verdict_evidence") if isinstance(entry.get("verdict_evidence"), Mapping) else None
                tpa = entry.get("test_patch_applied")
                if tpa is not None and type(tpa) is not bool:
                    continue
                if oc in ("verified_pass", "verified_candidate_failure") or entry.get("passed_all") is True:
                    if not all(
                        bk in entry and type(entry[bk]) is bool
                        for bk in ("passed_all", "patch_safety_ok", "security_test_pass", "unit_test_pass", "minimal_diff_ok")
                    ):
                        continue
                    if "test_patch_applied" in entry and type(entry["test_patch_applied"]) is not bool:
                        continue
                rec_meta = {
                    "reward": float(entry["reward"]) if _is_valid_finite_number(entry.get("reward")) else None,
                    "changed_lines": int(entry["changed_lines"]) if type(entry.get("changed_lines")) is int else None,
                    "failure_reason": str(entry.get("failure_reason") or "").strip(),
                    "ledger_source": f"{lp}:{line_no}[{b_idx}]",
                    "from_distill_ledger": bool(is_distill_row),
                    "prompt": str(entry["prompt"]) if "prompt" in entry and entry["prompt"] is not None else None,
                    "response_trace": (
                        str(entry["response_trace"])
                        if "response_trace" in entry and entry["response_trace"] is not None
                        else None
                    ),
                    "messages": (
                        list(entry["messages"])
                        if "messages" in entry and isinstance(entry["messages"], (list, tuple))
                        else None
                    ),
                }
                if oc == "verified_pass" and passed:
                    try:
                        _validate_verified_grade_evidence(
                            f"{lp}:{line_no}[{b_idx}]",
                            outcome_class=oc,
                            passed_all=entry["passed_all"],
                            patch_safety_ok=entry["patch_safety_ok"],
                            security_test_pass=entry["security_test_pass"],
                            unit_test_pass=entry["unit_test_pass"],
                            minimal_diff_ok=entry["minimal_diff_ok"],
                            patch_sha256=sha,
                            raw_patch_bytes=raw_patch_bytes,
                            verdict_evidence=ev,
                            test_patch_applied=tpa,
                            expected_task_id=tid,
                        )
                    except ValueError:
                        continue
                    pass_records.setdefault((tid, sha), []).append(rec_meta)
                elif oc == "verified_candidate_failure" and entry.get("passed_all") is False:
                    try:
                        _validate_verified_grade_evidence(
                            f"{lp}:{line_no}[{b_idx}]",
                            outcome_class=oc,
                            passed_all=entry["passed_all"],
                            patch_safety_ok=entry["patch_safety_ok"],
                            security_test_pass=entry["security_test_pass"],
                            unit_test_pass=entry["unit_test_pass"],
                            minimal_diff_ok=entry["minimal_diff_ok"],
                            patch_sha256=sha,
                            raw_patch_bytes=raw_patch_bytes,
                            verdict_evidence=ev,
                            test_patch_applied=tpa,
                            expected_task_id=tid,
                        )
                    except ValueError:
                        continue
                    fail_records.setdefault((tid, sha), []).append(rec_meta)
    return pass_records, fail_records, distill_row_hashes_by_task


def merge_extra_sft_and_dpo_jsonl(
    base_sft: Sequence[SFTExample],
    base_dpo: Sequence[DPOPair],
    *,
    extra_sft_paths: Sequence[str | Path] = (),
    extra_dpo_paths: Sequence[str | Path] = (),
    dual_manifest_path: str | Path | None = None,
    require_all_benchmarks: bool = True,
    shingle_policy: str = "strict_all",
    admitted_task_ids: Sequence[str] | set[str] | None = None,
    provenance_ledger_paths: Sequence[str | Path] = (),
    require_verified_ledger_match: bool = True,
) -> tuple[list[SFTExample], list[DPOPair], dict[str, Any]]:
    """Merge extra verified SFT/DPO JSONL datasets with strict provenance, row-hash verification, dedup, & decontamination."""
    admitted_set = {str(t) for t in admitted_task_ids} if admitted_task_ids is not None else None
    has_extras = bool(extra_sft_paths) or bool(extra_dpo_paths)
    eff_ledgers: list[Path] = [Path(p) for p in provenance_ledger_paths]
    if has_extras and require_verified_ledger_match and not eff_ledgers:
        seen_dirs: set[Path] = set()
        for ep in list(extra_sft_paths) + list(extra_dpo_paths):
            d = Path(ep).resolve().parent
            if d in seen_dirs:
                continue
            seen_dirs.add(d)
            for cand_name in ("distill_ledger.jsonl", "attempts_ledger.jsonl"):
                cand = d / cand_name
                if cand.is_file():
                    eff_ledgers.append(cand)
    check_ledger = has_extras and (bool(eff_ledgers) or bool(require_verified_ledger_match))
    pass_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    fail_records: dict[tuple[str, str], list[dict[str, Any]]] = {}
    distill_row_hashes_by_task: dict[str, dict[str, Any]] = {}
    if check_ledger:
        if not eff_ledgers:
            raise ValueError(
                "External SFT/DPO import requires an independent grader provenance ledger "
                "(distill_ledger.jsonl or attempts_ledger.jsonl), but none was found"
            )
        pass_records, fail_records, distill_row_hashes_by_task = _index_verified_grader_ledgers(eff_ledgers)

    merged_sft: list[SFTExample] = []
    seen_sft_patch: set[tuple[str, str]] = set()
    seen_sft_resp: set[tuple[str, str]] = set()
    extra_sft_loaded = 0
    extra_sft_added = 0
    extra_sft_deduped = 0

    def _validate_sft_against_rec(ex: SFTExample, rec: Mapping[str, Any], raw_row_sha: str | None) -> None:
        if rec["changed_lines"] is not None and ex.changed_lines != rec["changed_lines"]:
            raise ValueError(
                f"Extra SFT ({ex.task_id!r}, {ex.patch_sha256!r}) changed_lines={ex.changed_lines} "
                f"!= ledger changed_lines={rec['changed_lines']}"
            )
        if rec["reward"] is not None and abs(ex.reward - rec["reward"]) > 1e-6:
            raise ValueError(
                f"Extra SFT ({ex.task_id!r}, {ex.patch_sha256!r}) reward={ex.reward} "
                f"!= ledger reward={rec['reward']}"
            )
        if rec.get("from_distill_ledger"):
            d_info = distill_row_hashes_by_task.get(ex.task_id) or {}
            allowed_hashes = d_info.get("sft_row_sha256s")
            if not isinstance(allowed_hashes, set) or not allowed_hashes:
                raise ValueError(
                    f"Extra SFT ({ex.task_id!r}) distill ledger record is missing valid sft_row_sha256s"
                )
            canonical_sha = canonical_training_row_sha256(asdict(ex))
            if canonical_sha not in allowed_hashes or (raw_row_sha is not None and raw_row_sha not in allowed_hashes):
                raise ValueError(
                    f"Extra SFT ({ex.task_id!r}, patch_sha256={ex.patch_sha256!r}) canonical row SHA-256 "
                    f"{canonical_sha!r} (raw={raw_row_sha!r}) does not match distill ledger sft_row_sha256s"
                )
        else:
            if rec.get("prompt") is None or ex.prompt != rec["prompt"]:
                raise ValueError(
                    f"Extra SFT ({ex.task_id!r}) prompt missing or does not match attempts_ledger prompt"
                )
            if ex.response and (rec.get("response_trace") is None or ex.response != rec["response_trace"]):
                raise ValueError(
                    f"Extra SFT ({ex.task_id!r}) response missing or does not match attempts_ledger response_trace"
                )
            if ex.messages:
                if rec.get("messages") is None or _canonical_messages_json(ex.messages) != _canonical_messages_json(rec["messages"]):
                    raise ValueError(
                        f"Extra SFT ({ex.task_id!r}) messages missing from or do not match attempts_ledger messages"
                    )
            elif rec.get("messages") is not None and _canonical_messages_json(ex.messages) != _canonical_messages_json(rec["messages"]):
                raise ValueError(
                    f"Extra SFT ({ex.task_id!r}) messages do not match attempts_ledger messages"
                )

    def _add_sft(ex: SFTExample, *, is_extra: bool, raw_row_sha: str | None = None) -> None:
        nonlocal extra_sft_added, extra_sft_deduped
        if is_extra:
            if admitted_set is not None and ex.task_id not in admitted_set:
                raise ValueError(
                    f"Extra SFT task_id={ex.task_id!r} is NOT in verified admitted corpus"
                )
            if check_ledger:
                recs = pass_records.get((ex.task_id, ex.patch_sha256.lower()))
                if not recs:
                    raise ValueError(
                        f"Extra SFT ({ex.task_id!r}, patch_sha256={ex.patch_sha256!r}) has no matching "
                        "verified_pass grader record in provenance ledger"
                    )
                last_err: ValueError | None = None
                for rec in recs:
                    try:
                        _validate_sft_against_rec(ex, rec, raw_row_sha)
                        last_err = None
                        break
                    except ValueError as exc:
                        last_err = exc
                if last_err is not None:
                    raise last_err
        resp_sha = hashlib.sha256(
            (ex.response or json.dumps(ex.messages, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        patch_key = (ex.task_id, ex.patch_sha256) if ex.patch_sha256 else None
        resp_key = (ex.task_id, resp_sha)
        if (patch_key is not None and patch_key in seen_sft_patch) or resp_key in seen_sft_resp:
            if is_extra:
                extra_sft_deduped += 1
            return
        if patch_key is not None:
            seen_sft_patch.add(patch_key)
        seen_sft_resp.add(resp_key)
        merged_sft.append(ex)
        if is_extra:
            extra_sft_added += 1

    for ex in base_sft:
        _add_sft(ex, is_extra=False)
    for sp in extra_sft_paths:
        loaded = _load_extra_sft_jsonl_with_raw_hashes(sp)
        extra_sft_loaded += len(loaded)
        for ex, raw_sha in loaded:
            _add_sft(ex, is_extra=True, raw_row_sha=raw_sha)

    merged_dpo: list[DPOPair] = []
    seen_dpo_patch: set[tuple[str, str, str]] = set()
    seen_dpo_resp: set[tuple[str, str, str]] = set()
    extra_dpo_loaded = 0
    extra_dpo_added = 0
    extra_dpo_deduped = 0
    extra_dpo_degenerate_skipped = 0

    def _add_dpo(dp: DPOPair, *, is_extra: bool, raw_row_sha: str | None = None) -> None:
        nonlocal extra_dpo_added, extra_dpo_deduped, extra_dpo_degenerate_skipped
        if is_extra and admitted_set is not None and dp.task_id not in admitted_set:
            raise ValueError(
                f"Extra DPO task_id={dp.task_id!r} is NOT in verified admitted corpus"
            )
        if dp.chosen_patch_sha256 and dp.rejected_patch_sha256 and dp.chosen_patch_sha256 == dp.rejected_patch_sha256:
            if is_extra:
                extra_dpo_degenerate_skipped += 1
            return
        if is_extra and check_ledger:
            c_recs = pass_records.get((dp.task_id, dp.chosen_patch_sha256.lower()))
            if not c_recs:
                raise ValueError(
                    f"Extra DPO chosen ({dp.task_id!r}, patch_sha256={dp.chosen_patch_sha256!r}) "
                    "has no matching verified_pass grader record in provenance ledger"
                )
            r_recs = fail_records.get((dp.task_id, dp.rejected_patch_sha256.lower()))
            if not r_recs:
                raise ValueError(
                    f"Extra DPO rejected ({dp.task_id!r}, patch_sha256={dp.rejected_patch_sha256!r}) "
                    "has no matching verified_candidate_failure grader record in provenance ledger"
                )

            def _validate_dpo_pair_against_recs(c_rec: Mapping[str, Any], r_rec: Mapping[str, Any]) -> None:
                if c_rec["changed_lines"] is not None and dp.chosen_changed_lines != c_rec["changed_lines"]:
                    raise ValueError(
                        f"Extra DPO ({dp.task_id!r}) chosen_changed_lines={dp.chosen_changed_lines} "
                        f"!= ledger changed_lines={c_rec['changed_lines']}"
                    )
                if c_rec["reward"] is not None and abs(dp.chosen_reward - c_rec["reward"]) > 1e-6:
                    raise ValueError(
                        f"Extra DPO ({dp.task_id!r}) chosen_reward={dp.chosen_reward} "
                        f"!= ledger reward={c_rec['reward']}"
                    )
                if r_rec["reward"] is not None and abs(dp.rejected_reward - r_rec["reward"]) > 1e-6:
                    raise ValueError(
                        f"Extra DPO ({dp.task_id!r}) rejected_reward={dp.rejected_reward} "
                        f"!= ledger reward={r_rec['reward']}"
                    )
                if r_rec["failure_reason"] and dp.failure_contrast != r_rec["failure_reason"]:
                    raise ValueError(
                        f"Extra DPO ({dp.task_id!r}) failure_contrast={dp.failure_contrast!r} "
                        f"!= ledger failure_reason={r_rec['failure_reason']!r}"
                    )
                if c_rec.get("from_distill_ledger") or r_rec.get("from_distill_ledger"):
                    d_info = distill_row_hashes_by_task.get(dp.task_id) or {}
                    allowed_hashes = d_info.get("dpo_row_sha256s")
                    if not isinstance(allowed_hashes, set) or not allowed_hashes:
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) distill ledger record is missing valid dpo_row_sha256s"
                        )
                    canonical_sha = canonical_training_row_sha256(asdict(dp))
                    if canonical_sha not in allowed_hashes or (raw_row_sha is not None and raw_row_sha not in allowed_hashes):
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}, chosen={dp.chosen_patch_sha256!r}, rejected={dp.rejected_patch_sha256!r}) "
                            f"canonical row SHA-256 {canonical_sha!r} (raw={raw_row_sha!r}) does not match distill ledger dpo_row_sha256s"
                        )
                else:
                    if c_rec.get("prompt") is None or dp.prompt != c_rec["prompt"]:
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) prompt missing or does not match chosen attempts_ledger prompt"
                        )
                    if r_rec.get("prompt") is None or dp.prompt != r_rec["prompt"]:
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) prompt missing or does not match rejected attempts_ledger prompt"
                        )
                    if dp.chosen and (c_rec.get("response_trace") is None or dp.chosen != c_rec["response_trace"]):
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) chosen missing or does not match attempts_ledger response_trace"
                        )
                    if dp.chosen_messages:
                        if c_rec.get("messages") is None or _canonical_messages_json(dp.chosen_messages) != _canonical_messages_json(c_rec["messages"]):
                            raise ValueError(
                                f"Extra DPO ({dp.task_id!r}) chosen_messages missing from or do not match attempts_ledger messages"
                            )
                    elif c_rec.get("messages") is not None and _canonical_messages_json(dp.chosen_messages) != _canonical_messages_json(c_rec["messages"]):
                        raise ValueError(f"Extra DPO ({dp.task_id!r}) chosen_messages do not match attempts_ledger messages")
                    if dp.rejected and (r_rec.get("response_trace") is None or dp.rejected != r_rec["response_trace"]):
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) rejected missing or does not match attempts_ledger response_trace"
                        )
                    if dp.rejected_messages:
                        if r_rec.get("messages") is None or _canonical_messages_json(dp.rejected_messages) != _canonical_messages_json(r_rec["messages"]):
                            raise ValueError(
                                f"Extra DPO ({dp.task_id!r}) rejected_messages missing from or do not match attempts_ledger messages"
                            )
                    elif r_rec.get("messages") is not None and _canonical_messages_json(dp.rejected_messages) != _canonical_messages_json(r_rec["messages"]):
                        raise ValueError(
                            f"Extra DPO ({dp.task_id!r}) rejected_messages do not match attempts_ledger messages"
                        )

            last_dpo_err: ValueError | None = None
            matched_dpo = False
            for c_rec in c_recs:
                for r_rec in r_recs:
                    try:
                        _validate_dpo_pair_against_recs(c_rec, r_rec)
                        matched_dpo = True
                        break
                    except ValueError as exc:
                        last_dpo_err = exc
                if matched_dpo:
                    break
            if not matched_dpo and last_dpo_err is not None:
                raise last_dpo_err
        c_sha = hashlib.sha256(
            (dp.chosen or json.dumps(dp.chosen_messages, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        r_sha = hashlib.sha256(
            (dp.rejected or json.dumps(dp.rejected_messages, sort_keys=True)).encode("utf-8")
        ).hexdigest()
        if c_sha == r_sha:
            if is_extra:
                extra_dpo_degenerate_skipped += 1
            return
        patch_key = (
            (dp.task_id, dp.chosen_patch_sha256, dp.rejected_patch_sha256)
            if (dp.chosen_patch_sha256 and dp.rejected_patch_sha256)
            else None
        )
        resp_key = (dp.task_id, c_sha, r_sha)
        if (patch_key is not None and patch_key in seen_dpo_patch) or resp_key in seen_dpo_resp:
            if is_extra:
                extra_dpo_deduped += 1
            return
        if patch_key is not None:
            seen_dpo_patch.add(patch_key)
        seen_dpo_resp.add(resp_key)
        merged_dpo.append(dp)
        if is_extra:
            extra_dpo_added += 1

    for dp in base_dpo:
        _add_dpo(dp, is_extra=False)
    for dpp in extra_dpo_paths:
        loaded_d = _load_extra_dpo_jsonl_with_raw_hashes(dpp)
        extra_dpo_loaded += len(loaded_d)
        for dp, raw_sha in loaded_d:
            _add_dpo(dp, is_extra=True, raw_row_sha=raw_sha)

    decontam_report: dict[str, Any] | None = None
    if dual_manifest_path is not None:
        decontam_report = scan_rendered_training_inputs_against_manifest(
            sft_examples=merged_sft,
            dpo_pairs=merged_dpo,
            manifest_or_path=dual_manifest_path,
            require_all_benchmarks=require_all_benchmarks,
            raise_on_violation=True,
            shingle_policy=shingle_policy,
        )

    merge_stats = {
        "extra_sft_paths": [str(p) for p in extra_sft_paths],
        "extra_dpo_paths": [str(p) for p in extra_dpo_paths],
        "base_sft_count": len(base_sft),
        "extra_sft_loaded": extra_sft_loaded,
        "extra_sft_added": extra_sft_added,
        "extra_sft_deduped": extra_sft_deduped,
        "merged_sft_count": len(merged_sft),
        "base_dpo_count": len(base_dpo),
        "extra_dpo_loaded": extra_dpo_loaded,
        "extra_dpo_added": extra_dpo_added,
        "extra_dpo_deduped": extra_dpo_deduped,
        "extra_dpo_degenerate_skipped": extra_dpo_degenerate_skipped,
        "merged_dpo_count": len(merged_dpo),
        "decontamination": decontam_report,
    }
    return merged_sft, merged_dpo, merge_stats


# ---------------------------------------------------------------------------
# Phase 1: Real Docker Rollout Collection & Isolated Verification
# ---------------------------------------------------------------------------

def format_rlvr_task_prompt(task: Mapping[str, Any]) -> str:
    return (
        "You are Fortress-Sec, an expert security vulnerability repair engineer operating inside `/workspace`.\n"
        "Use the provided workspace tools to inspect the repository, identify the root cause of the "
        "security defect, and apply a minimal, clean fix without touching any test files.\n\n"
        f"{task['bug_report']}\n\n"
        f"Language: {task['language']} | Ecosystem: {task['ecosystem']}\n"
        "When your fix is ready and tested locally, call `finish` with a concise summary."
    )


def map_path_for_docker_host(
    path: Path | str,
    *,
    container_prefix: str | None = None,
    host_prefix: str | None = None,
) -> str:
    """Translate a local/container path to the corresponding host path for Docker bind mounts (B07).

    When the orchestrator runs directly on the host (`container_prefix` and `host_prefix` both None),
    returns the resolved local path unchanged. When running inside an orchestrator container talking
    to the host Docker socket (`container_prefix` and `host_prefix` both set), requires `path` to lie
    inside `container_prefix` and translates it cleanly to `host_prefix` (failing closed otherwise).
    """
    resolved = Path(path).resolve()
    if container_prefix is None and host_prefix is None:
        return str(resolved)
    if not container_prefix or not host_prefix:
        raise ValueError("Both container_prefix and host_prefix must be provided for Docker host path mapping")
    c_root = Path(container_prefix).resolve()
    h_root = Path(host_prefix)
    try:
        rel = resolved.relative_to(c_root)
    except ValueError as exc:
        raise ValueError(
            f"Path {resolved} is outside container_workspace_dir {c_root}; cannot mount on host Docker daemon (B07)"
        ) from exc
    return str(h_root / rel) if str(rel) != "." else str(h_root)


def _docker_exec(container: str, command: str, *, timeout_sec: int = 45) -> tuple[int, str]:
    # Defense-in-depth: block agent shell from ever touching /eval_harness or /grade_out
    if "/eval_harness" in command or "/grade_out" in command or "ground_truth" in command:
        return 126, "BLOCKED: access to /eval_harness or /grade_out is forbidden."
    try:
        proc = subprocess.run(
            ["docker", "exec", container, "bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if len(out) > 6000:
            out = out[:3000] + "\n...[truncated]...\n" + out[-2500:]
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        return 124, f"Command timed out after {timeout_sec}s"


def resolve_trainer_hf_cache_hub(cfg: RestEMSparkConfig) -> Path:
    """Resolve the trainer-visible HF cache `hub/` directory cleanly vs daemon-visible host path (B07)."""
    if cfg.trainer_hf_cache_dir:
        p = Path(cfg.trainer_hf_cache_dir)
        return p if p.name == "hub" else (p / "hub")
    if cfg.container_workspace_dir is not None:
        c = Path(cfg.container_hf_cache_dir)
        return c if c.name == "hub" else (c / "hub")
    c_dir = Path(cfg.container_hf_cache_dir)
    h_dir = Path(cfg.hf_cache_dir)
    if c_dir.is_dir() and not h_dir.is_dir():
        return c_dir if c_dir.name == "hub" else (c_dir / "hub")
    return h_dir if h_dir.name == "hub" else (h_dir / "hub")


# Aligned identically with the offline grader's forbidden test/spec path regex (line 2412+)
# so rollout-time `apply_patch_in_container` rejects every test/spec convention the grader rejects.
GRADER_FORBIDDEN_TEST_FILE_RE: re.Pattern[str] = re.compile(
    r"(^|/)(tests?|__tests__|specs?)(/|$)|_test\.[^/]+$|test_[^/]*$|\.(test|spec)\.(js|ts|jsx|tsx)$|Test\.(java|php)$",
    re.IGNORECASE,
)


def apply_patch_in_container(
    container: str,
    diff_text: str | bytes,
    *,
    max_changed_lines: int = 250,
    timeout_sec: int = 30,
    exec_runner: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Apply a validated source diff inside `container` atomically and in isolation (B02, m02).

    Enforces:
      - Trailing newline normalization BEFORE safety validation so validation inspects the exact
        serialized bytes handed to `git apply`.
      - Fail-closed `PatchSafetyGuard.validate_diff` PLUS exact alignment with the offline grader's
        forbidden test/spec path patterns (`GRADER_FORBIDDEN_TEST_FILE_RE`), rejecting NULs, binary
        patches, symlink/submodule modes, path traversal, and test/spec edits before touching Docker.
      - Component-wise symlink rejection inside `/workspace` before applying or writing back.
      - Atomic read-only `--check` before direct `git apply --recount --whitespace=nowarn`, and
        isolated temporary worktree + temporary `GIT_INDEX_FILE` for `--3way` / `--recount --3way`
        retries so:
          (a) each retry starts from the exact clean pre-call state (never inheriting conflict markers
              or unmerged index entries from a prior attempt),
          (b) a rejected patch NEVER mutates `/workspace` worktree or `.git/index`, and
          (c) a successful patch NEVER resets or unstages unrelated entries in `.git/index`.
    """
    if isinstance(diff_text, bytes):
        patch_bytes = diff_text
    else:
        patch_bytes = diff_text.encode("utf-8")
    if b"\x00" in patch_bytes:
        return False, "PATCH_SAFETY_REJECTED: Expected a text patch (NUL byte rejected)"
    if patch_bytes and not patch_bytes.endswith(b"\n"):
        patch_bytes = patch_bytes + b"\n"
    validate_str = patch_bytes.decode("utf-8", errors="replace")
    try:
        modified_paths = PatchSafetyGuard.validate_diff(validate_str, max_changed_lines=max_changed_lines)
    except PatchSafetyViolationError as exc:
        return False, f"PATCH_SAFETY_REJECTED: {exc}"
    for p in modified_paths:
        norm_p = p.replace("\\", "/")
        if GRADER_FORBIDDEN_TEST_FILE_RE.search(norm_p):
            return False, f"PATCH_SAFETY_REJECTED: Candidate patch modifies forbidden test/spec path: {p!r}"

    modified_paths = list(dict.fromkeys(modified_paths))
    tmp_remote = f"/tmp/rlvr_patch_{uuid.uuid4().hex[:12]}.patch"
    quoted_paths = " ".join(shlex.quote(p) for p in modified_paths)
    runner = exec_runner or subprocess.run
    script = (
        f"set -u; tmp={shlex.quote(tmp_remote)}; tmp_dir=\"${{tmp}}.work\"; "
        'trap \'rm -rf "$tmp" "$tmp.e1" "$tmp.e2" "$tmp.e3" "$tmp_dir"\' EXIT; '
        'touch "$tmp.e1" "$tmp.e2" "$tmp.e3" || exit 2; '
        'cat > "$tmp" || exit 2; '
        'cd /workspace || exit 3; ws_dir="$(pwd)"; '
        f"PATCH_PATHS=({quoted_paths}); "
        'check_no_symlinks() { '
        '  local base="$1" p cur seg; '
        '  for p in "${PATCH_PATHS[@]}"; do '
        '    cur="$base"; '
        '    IFS=\'/\' read -r -a _segs <<< "$p"; '
        '    for seg in "${_segs[@]}"; do '
        '      [ -z "$seg" ] && continue; '
        '      cur="$cur/$seg"; '
        '      if [ -L "$cur" ]; then '
        '        echo "PATCH_SAFETY_REJECTED: symlink component rejected: $p" >&2; '
        '        return 1; '
        '      fi; '
        '    done; '
        '  done; '
        '  return 0; '
        '}; '
        'check_no_symlinks "$ws_dir" || exit 4; '
        'if git apply --check --recount --whitespace=nowarn "$tmp" 2>"$tmp.e1"; then '
        '  if git apply --recount --whitespace=nowarn "$tmp" 2>>"$tmp.e1"; then '
        '    exit 0; '
        '  fi; '
        'fi; '
        'real_git_dir="$(git rev-parse --absolute-git-dir 2>/dev/null || echo "")"; '
        'seed_iso() { '
        '  rm -rf "$tmp_dir"; '
        '  mkdir -p "$tmp_dir/wt" || return 1; '
        '  if [ -n "$real_git_dir" ] && [ -f "$real_git_dir/index" ]; then '
        '    cp "$real_git_dir/index" "$tmp_dir/idx" || return 1; '
        '  else '
        '    rm -f "$tmp_dir/idx"; '
        '  fi; '
        '  local p dir; '
        '  for p in "${PATCH_PATHS[@]}"; do '
        '    if [ -L "$ws_dir/$p" ]; then return 1; fi; '
        '    if [ -f "$ws_dir/$p" ]; then '
        '      dir="$(dirname "$p")"; '
        '      mkdir -p "$tmp_dir/wt/$dir" || return 1; '
        '      cp -p "$ws_dir/$p" "$tmp_dir/wt/$p" || return 1; '
        '    fi; '
        '  done; '
        '  if [ -n "$real_git_dir" ]; then '
        '    ( '
        '      cd "$tmp_dir/wt" || exit 1; '
        '      export GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx"; '
        '      if [ ! -f "$tmp_dir/idx" ]; then '
        '        git read-tree HEAD 2>/dev/null || git read-tree --empty 2>/dev/null || true; '
        '      fi; '
        '      for p in "${PATCH_PATHS[@]}"; do '
        '        if [ -f "$tmp_dir/wt/$p" ]; then '
        '          git add -u -- "$p" >/dev/null 2>&1 || true; '
        '        fi; '
        '      done; '
        '    ) || return 1; '
        '  fi; '
        '  return 0; '
        '}; '
        'commit_iso() { '
        '  check_no_symlinks "$ws_dir" || return 1; '
        '  local p dir bak_dir cur_d; '
        '  for p in "${PATCH_PATHS[@]}"; do '
        '    if [ -L "$tmp_dir/wt/$p" ]; then return 1; fi; '
        '  done; '
        '  rm -rf "$tmp_dir/bak" "$tmp_dir/bak_flag"; '
        '  mkdir -p "$tmp_dir/bak" "$tmp_dir/bak_flag" || return 1; '
        '  local -a STAGED_TMPS=() CREATED_DIRS=() APPLIED_PATHS=(); '
        '  rollback_iso() { '
        '    local rp tf cd_p i; '
        '    if [ ${#STAGED_TMPS[@]} -gt 0 ]; then '
        '      for tf in "${STAGED_TMPS[@]}"; do '
        '        rm -f "$tf" 2>/dev/null || true; '
        '      done; '
        '    fi; '
        '    for (( i=${#APPLIED_PATHS[@]}-1; i>=0; i-- )); do '
        '      rp="${APPLIED_PATHS[$i]}"; '
        '      if [ -f "$tmp_dir/bak_flag/$rp" ]; then '
        '        if ! (cp -p "$tmp_dir/bak/$rp" "$ws_dir/$rp.rlvr_rb.$$" 2>/dev/null && mv -f "$ws_dir/$rp.rlvr_rb.$$" "$ws_dir/$rp" 2>/dev/null); then '
        '          rm -f "$ws_dir/$rp.rlvr_rb.$$" 2>/dev/null || true; '
        '          cp -fp "$tmp_dir/bak/$rp" "$ws_dir/$rp" 2>/dev/null || cp -p "$tmp_dir/bak/$rp" "$ws_dir/$rp" 2>/dev/null || true; '
        '        fi; '
        '      else '
        '        rm -f "$ws_dir/$rp" 2>/dev/null || true; '
        '      fi; '
        '    done; '
        '    for (( i=${#CREATED_DIRS[@]}-1; i>=0; i-- )); do '
        '      cd_p="${CREATED_DIRS[$i]}"; '
        '      rmdir "$cd_p" 2>/dev/null || true; '
        '    done; '
        '  }; '
        '  for p in "${PATCH_PATHS[@]}"; do '
        '    if [ -f "$ws_dir/$p" ]; then '
        '      bak_dir="$(dirname "$p")"; '
        '      mkdir -p "$tmp_dir/bak/$bak_dir" "$tmp_dir/bak_flag/$bak_dir" || { rollback_iso; return 1; }; '
        '      cp -p "$ws_dir/$p" "$tmp_dir/bak/$p" || { rollback_iso; return 1; }; '
        '      : > "$tmp_dir/bak_flag/$p" || { rollback_iso; return 1; }; '
        '    fi; '
        '    if [ -f "$tmp_dir/wt/$p" ]; then '
        '      dir="$(dirname "$p")"; '
        '      if [ "$dir" != "." ] && [ ! -d "$ws_dir/$dir" ]; then '
        '        cur_d="$ws_dir/$dir"; '
        '        local -a _missing_dirs=(); '
        '        while [ "$cur_d" != "$ws_dir" ] && [ "$cur_d" != "/" ] && [ ! -d "$cur_d" ]; do '
        '          _missing_dirs+=("$cur_d"); '
        '          cur_d="$(dirname "$cur_d")"; '
        '        done; '
        '        local j; '
        '        for (( j=${#_missing_dirs[@]}-1; j>=0; j-- )); do '
        '          mkdir "${_missing_dirs[$j]}" || { rollback_iso; return 1; }; '
        '          CREATED_DIRS+=("${_missing_dirs[$j]}"); '
        '        done; '
        '      fi; '
        '      cp -p "$tmp_dir/wt/$p" "$ws_dir/$p.rlvr_tmp.$$" || { rollback_iso; return 1; }; '
        '      STAGED_TMPS+=("$ws_dir/$p.rlvr_tmp.$$"); '
        '    fi; '
        '  done; '
        '  for p in "${PATCH_PATHS[@]}"; do '
        '    if [ -f "$tmp_dir/wt/$p" ]; then '
        '      if ! mv -f "$ws_dir/$p.rlvr_tmp.$$" "$ws_dir/$p"; then '
        '        rollback_iso; '
        '        return 1; '
        '      fi; '
        '      APPLIED_PATHS+=("$p"); '
        '    elif [ -e "$ws_dir/$p" ]; then '
        '      if ! rm -f "$ws_dir/$p"; then '
        '        rollback_iso; '
        '        return 1; '
        '      fi; '
        '      APPLIED_PATHS+=("$p"); '
        '    fi; '
        '  done; '
        '  return 0; '
        '}; '
        'if [ -n "$real_git_dir" ] && seed_iso && (cd "$tmp_dir/wt" && GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git apply --3way --whitespace=nowarn "$tmp" 2>"$tmp.e2" && [ -z "$(GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git ls-files -u)" ] && GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git reset -q); then '
        '  if commit_iso; then exit 0; else cat "$tmp.e1" "$tmp.e2" "$tmp.e3" >&2; exit 1; fi; '
        'elif [ -n "$real_git_dir" ] && seed_iso && (cd "$tmp_dir/wt" && GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git apply --recount --3way --whitespace=nowarn "$tmp" 2>"$tmp.e3" && [ -z "$(GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git ls-files -u)" ] && GIT_DIR="$real_git_dir" GIT_WORK_TREE="$tmp_dir/wt" GIT_INDEX_FILE="$tmp_dir/idx" git reset -q); then '
        '  if commit_iso; then exit 0; else cat "$tmp.e1" "$tmp.e2" "$tmp.e3" >&2; exit 1; fi; '
        'else '
        '  cat "$tmp.e1" "$tmp.e2" "$tmp.e3" >&2; exit 1; '
        'fi'
    )
    proc = runner(
        ["docker", "exec", "-i", container, "bash", "-c", script],
        input=patch_bytes,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode == 0:
        return True, "PATCH_APPLIED_OK"
    err = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else str(proc.stderr or "")
    out = proc.stdout.decode("utf-8", errors="replace") if isinstance(proc.stdout, bytes) else str(proc.stdout or "")
    if proc.returncode == 4 or "PATCH_SAFETY_REJECTED:" in err:
        return False, (err or out).strip()[:800]
    return False, f"PATCH_APPLY_FAILED (rc={proc.returncode}): {(err or out).strip()[:800]}"


def capture_workspace_tree_delta(
    container: str,
    parent_sha: str | None = None,
    *,
    timeout_sec: int = 45,
    exec_runner: Callable[..., Any] | None = None,
) -> tuple[bool, bytes, str]:
    """Capture the FULL, UNTRUNCATED workspace tree delta (unstaged + staged + untracked) as raw bytes (B02).

    Uses a temporary `GIT_INDEX_FILE` so the container's own index is untouched, captures binary-safe
    `git diff --cached --binary <base>` directly from stdout bytes (NEVER passed through the 6,000-char
    display truncator!), and fails closed on any non-zero exit status.
    """
    base_ref = parent_sha.strip() if (isinstance(parent_sha, str) and parent_sha.strip()) else "HEAD"
    tmp_idx = f"/tmp/rlvr_idx_{uuid.uuid4().hex[:12]}"
    # Exclude pre-existing build/dependency cache dirs if untracked
    capture_cmd = (
        f"set -e; cd /workspace; "
        f"export GIT_INDEX_FILE={shlex.quote(tmp_idx)}; "
        'trap \'rm -f "$GIT_INDEX_FILE"\' EXIT; '
        f"git read-tree {shlex.quote(base_ref)}; "
        "git add -u; "
        'while IFS= read -r -d "" _f; do '
        'case "$_f" in '
        ".preval_venv|.preval_venv/*|*/.preval_venv/*|"
        "node_modules|node_modules/*|*/node_modules/*|"
        "vendor|vendor/*|*/vendor/*|"
        "build|build/*|*/build/*|"
        ".preval_patches|.preval_patches/*|*/.preval_patches/*|"
        "__pycache__|__pycache__/*|*/__pycache__/*|"
        ".pytest_cache|.pytest_cache/*|*/.pytest_cache/*) continue ;; "
        'esac; git add -- "$_f"; '
        "done < <(git ls-files --others --exclude-standard -z); "
        f"git diff --cached --binary {shlex.quote(base_ref)}"
    )
    runner = exec_runner or subprocess.run
    try:
        proc = runner(
            ["docker", "exec", container, "bash", "-c", capture_cmd],
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, b"", f"workspace_diff_capture_timeout_{timeout_sec}s"
    except Exception as exc:
        return False, b"", f"workspace_diff_capture_exception:{type(exc).__name__}:{exc}"

    raw_out = proc.stdout if isinstance(proc.stdout, bytes) else str(proc.stdout or "").encode("utf-8")
    raw_err = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else str(proc.stderr or "")
    if proc.returncode != 0:
        return False, b"", f"workspace_diff_capture_rc_{proc.returncode}:{raw_err.strip()[:300]}"
    return True, raw_out, "ok"


def parse_and_validate_grader_verdict(
    verdict_bytes: bytes,
    *,
    expected_task_id: str,
    expected_patch_sha256: str,
    container_rc: int,
) -> tuple[bool, dict[str, Any], str]:
    """Strictly validate versioned supervisor `/grade_out/verdict.json` from isolated offline grader (B03, B05).

    Enforces:
      - Valid JSON dict from supervisor (rejects legacy stdout fallback!).
      - Required `verdict_version` starting with `"2."`.
      - Exact `task_id` match AND REQUIRED exact `patch_sha256` match (NEVER accepts missing `patch_sha256`!).
      - Required strict `type(v) is bool` on `test_patch_applied`, `patch_safety_ok`, `minimal_diff_ok`,
        `security_test_passed`, `unit_test_passed`, `passed_all` (rejects `"false"`, `0`, `1`, `None`).
      - Required non-bool integer `>= 0` on `security_test_count` and `unit_test_count`.
      - Logical consistency between stage, `test_patch_applied`, component booleans, `passed_all`, and `container_rc`.
    """
    if not verdict_bytes or not verdict_bytes.strip():
        return False, {}, "missing_or_empty_verdict_file"
    try:
        verdict = json.loads(verdict_bytes.decode("utf-8"))
    except Exception as exc:
        return False, {}, f"malformed_verdict_json:{exc}"
    if not isinstance(verdict, dict):
        return False, {}, "verdict_not_json_object"

    v_src = verdict.get("verdict_source")
    if v_src == "legacy_stdout" or verdict.get("legacy_stdout_fallback") is True:
        return False, {}, "legacy_stdout_verdict_rejected"
    if not isinstance(v_src, str) or v_src != "supervisor":
        return False, {}, f"missing_or_untrusted_verdict_source:{v_src!r}"

    v_ver = verdict.get("verdict_version")
    if not isinstance(v_ver, str) or v_ver != "2.0":
        return False, {}, f"unsupported_or_missing_verdict_version:{v_ver!r}"

    if verdict.get("task_id") != expected_task_id:
        return False, {}, f"verdict_task_id_mismatch:{verdict.get('task_id')!r}!={expected_task_id!r}"

    # B03: `patch_sha256` is REQUIRED and MUST match raw patch bytes digest exactly!
    v_patch_sha = verdict.get("patch_sha256")
    if not isinstance(v_patch_sha, str) or not v_patch_sha.strip():
        return False, {}, "verdict_missing_required_patch_sha256"
    if expected_patch_sha256 and v_patch_sha != expected_patch_sha256:
        return False, {}, f"verdict_patch_sha_mismatch:{v_patch_sha!r}!={expected_patch_sha256!r}"

    for bool_key in ("patch_safety_ok", "test_patch_applied", "security_test_passed", "unit_test_passed", "passed_all"):
        if bool_key not in verdict or type(verdict[bool_key]) is not bool:
            return False, {}, f"verdict_field_not_strict_bool:{bool_key}={verdict.get(bool_key)!r}"

    # If legacy alias keys are also emitted, verify strict boolean type & exact agreement
    for legacy_k, canon_k in (("security_test_pass", "security_test_passed"), ("unit_test_pass", "unit_test_passed")):
        if legacy_k in verdict:
            if type(verdict[legacy_k]) is not bool or verdict[legacy_k] is not verdict[canon_k]:
                return False, {}, f"verdict_alias_mismatch:{legacy_k}={verdict[legacy_k]!r}!={verdict[canon_k]!r}"

    min_ok = verdict.get("minimal_diff_ok", verdict["patch_safety_ok"])
    if type(min_ok) is not bool:
        return False, {}, f"verdict_field_not_strict_bool:minimal_diff_ok={min_ok!r}"

    for cnt_key in ("security_test_count", "unit_test_count"):
        cv = verdict.get(cnt_key)
        if type(cv) is not int or cv < 0:
            return False, {}, f"verdict_field_not_nonneg_int:{cnt_key}={cv!r}"

    executed_test_count = verdict["security_test_count"] + verdict["unit_test_count"]
    if verdict["passed_all"] is True and (
        executed_test_count <= 0 or verdict["security_test_count"] <= 0 or verdict["unit_test_count"] <= 0
    ):
        return False, {}, (
            f"verdict_passed_with_zero_executed_tests:sec={verdict['security_test_count']},unit={verdict['unit_test_count']}"
        )

    test_patch_applied = verdict["test_patch_applied"]
    patch_apply_ok = verdict.get("patch_apply_ok", True)
    if type(patch_apply_ok) is not bool:
        return False, {}, f"verdict_field_not_strict_bool:patch_apply_ok={patch_apply_ok!r}"

    if not test_patch_applied or not patch_apply_ok:
        if verdict["passed_all"] is not False:
            return False, {}, "verdict_passed_all_true_despite_staging_or_apply_failure"
        if container_rc == 0:
            return False, {}, "verdict_container_rc_zero_despite_staging_or_apply_failure"
        return True, verdict, "ok"

    expected_passed = bool(
        verdict["patch_safety_ok"]
        and verdict["security_test_passed"]
        and verdict["unit_test_passed"]
        and min_ok
    )
    if verdict["passed_all"] is not expected_passed:
        return False, {}, (
            f"verdict_inconsistent_passed_all:{verdict['passed_all']!r}!={expected_passed!r}"
        )
    if (container_rc == 0) != verdict["passed_all"]:
        return False, {}, (
            f"verdict_container_rc_contradiction:rc={container_rc},passed_all={verdict['passed_all']}"
        )
    return True, verdict, "ok"


def grade_patch_in_fresh_offline_container(
    task: Mapping[str, Any],
    *,
    candidate_patch_bytes: bytes,
    image_tag: str,
    max_changed_lines: int = 250,
    docker_timeout_sec: int = 180,
    host_workspace_dir: str | None = None,
    container_workspace_dir: str | None = None,
    grading_scratch_root: Path | None = None,
    platform: str | None = None,
    exec_runner: Callable[..., Any] | None = None,
) -> TrajectoryGrade:
    """Replay ONLY the immutable raw source patch bytes inside a FRESH disposable `--network none` grader (B02, B03, B05).

    Guarantees:
      - Uses ONE immutable raw-byte patch artifact & SHA-256 across apply, grader, and returned grade.
      - Computes `DIFF_FILES` and `CHANGED_LINES` against `parent_sha` via temporary `GIT_INDEX_FILE`
        so brand-new untracked files are properly counted (closing B02 empty_diff bug!).
      - Enforces configured `max_changed_lines` (closing m02 hardcoded-250 bug!).
      - Supervisor directly stages `ground_truth_test.patch`, executes security & unit commands,
        and emits versioned v2.0 digest-bound `/grade_out/verdict.json` (ZERO legacy stdout fallback!).
      - Classifies `test_patch_applied=false`, staging/harness faults, infra exit codes, and
        missing/malformed verdicts strictly as `infra_error` (NEVER `verified_candidate_failure`!).
    """
    tid = str(task["task_id"])
    patch_sha = canonical_patch_bytes_sha256(candidate_patch_bytes)
    diff_text = candidate_patch_bytes.decode("utf-8", errors="replace")
    if not candidate_patch_bytes or not candidate_patch_bytes.strip():
        return score_trajectory_grade(
            candidate_diff="",
            candidate_patch_bytes=b"",
            security_test_pass=False,
            unit_test_pass=False,
            max_changed_lines=max_changed_lines,
        )

    # Validate patch safety BEFORE launching any grader container
    try:
        PatchSafetyGuard.validate_diff(diff_text, max_changed_lines=max_changed_lines)
    except PatchSafetyViolationError:
        return score_trajectory_grade(
            candidate_diff=diff_text,
            candidate_patch_bytes=candidate_patch_bytes,
            security_test_pass=False,
            unit_test_pass=False,
            max_changed_lines=max_changed_lines,
        )

    grader_name = f"rlvr_grade_{re.sub(r'[^a-z0-9_.-]', '_', tid.lower())[:40]}_{uuid.uuid4().hex[:8]}"
    runner = exec_runner or subprocess.run

    tmp_parent = str(grading_scratch_root) if grading_scratch_root is not None else None
    if grading_scratch_root is not None:
        grading_scratch_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"rlvr_grade_{tid}_", dir=tmp_parent) as td:
        root = Path(td)
        harness_dir = root / "eval_harness"
        grade_out_dir = root / "grade_out"
        harness_dir.mkdir(parents=True, exist_ok=True)
        grade_out_dir.mkdir(parents=True, exist_ok=True)

        (harness_dir / "ground_truth_test.patch").write_text(str(task["test_diff"]), encoding="utf-8")
        (harness_dir / "candidate.patch").write_bytes(candidate_patch_bytes)

        sec_cmd = str(task.get("security_test_command") or "").strip()
        unit_cmd = str(task.get("unit_test_command") or sec_cmd).strip()
        same_cmd = sec_cmd == unit_cmd

        sec_script = harness_dir / "run_security_test.sh"
        sec_script.write_text("#!/usr/bin/env bash\n" + sec_cmd + "\n", encoding="utf-8")
        sec_script.chmod(0o755)
        unit_script = harness_dir / "run_unit_test.sh"
        unit_script.write_text("#!/usr/bin/env bash\n" + unit_cmd + "\n", encoding="utf-8")
        unit_script.chmod(0o755)

        parent_sha = str(task.get("parent_sha") or "").strip()
        task_lang = str(task.get("language") or "python").strip()

        # Supervisor-owned isolated grader script inside read-only /eval_harness (B02, B03, B05, m02).
        # NEVER falls back to legacy verify_task.sh stdout lines!
        wrapper_script = harness_dir / "run_isolated_grade.sh"
        wrapper_script.write_text(
            "#!/usr/bin/env bash\n"
            "set -uo pipefail\n"
            "cd /workspace || exit 90\n"
            f'TASK_ID={shlex.quote(tid)}\n'
            f'EXPECTED_PARENT={shlex.quote(parent_sha)}\n'
            f'MAX_LINES={int(max_changed_lines)}\n'
            f'SAME_CMD={1 if same_cmd else 0}\n'
            'BASE_REF="${EXPECTED_PARENT:-HEAD}"\n'
            'write_verdict() {\n'
            '  printf "%s\\n" "$1" > /grade_out/verdict.json.tmp && mv /grade_out/verdict.json.tmp /grade_out/verdict.json\n'
            '}\n'
            'if [ -n "$EXPECTED_PARENT" ]; then\n'
            '  HEAD_SHA=$(git rev-parse HEAD 2>/dev/null || echo "")\n'
            '  if [ "$HEAD_SHA" != "$EXPECTED_PARENT" ]; then\n'
            '    exit 91\n'
            '  fi\n'
            'fi\n'
            'if ! git apply --whitespace=nowarn /eval_harness/candidate.patch 2>/tmp/cand_apply1.err; then\n'
            '  if git apply --3way --whitespace=nowarn /eval_harness/candidate.patch 2>/tmp/cand_apply2.err; then\n'
            '    git reset -q\n'
            '  else\n'
            '    write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":true,\\"patch_apply_ok\\":false,\\"test_patch_applied\\":false,\\"minimal_diff_ok\\":true,\\"changed_lines\\":0,\\"security_test_passed\\":false,\\"security_test_pass\\":false,\\"unit_test_passed\\":false,\\"unit_test_pass\\":false,\\"security_test_count\\":0,\\"unit_test_count\\":0,\\"passed_all\\":false,\\"stage\\":\\"candidate_patch_apply_failed\\",\\"reason\\":\\"patch_apply_failed\\"}"\n'
            '    exit 1\n'
            '  fi\n'
            'fi\n'
            '# B02: Evaluate diff files & changed lines against parent_sha via temp GIT_INDEX_FILE (counts NEW untracked files!)\n'
            'TMP_IDX="/tmp/rlvr_grade_idx_$$"\n'
            'export GIT_INDEX_FILE="$TMP_IDX"\n'
            'trap \'rm -f "$TMP_IDX"\' EXIT\n'
            'git read-tree "$BASE_REF" || exit 90\n'
            'git add -u || exit 90\n'
            'while IFS= read -r -d "" _f; do\n'
            '  case "$_f" in\n'
            '    .preval_venv|.preval_venv/*|*/.preval_venv/*|node_modules|node_modules/*|*/node_modules/*|vendor|vendor/*|*/vendor/*|build|build/*|*/build/*|.preval_patches|.preval_patches/*|*/.preval_patches/*|__pycache__|__pycache__/*|*/__pycache__/*|.pytest_cache|.pytest_cache/*|*/.pytest_cache/*) continue ;;\n'
            '  esac\n'
            '  git add -- "$_f" || exit 90\n'
            'done < <(git ls-files --others --exclude-standard -z)\n'
            'DIFF_FILES=$(git diff --cached --name-only "$BASE_REF" | sort -u)\n'
            'CHANGED_LINES=$(git diff --cached --numstat "$BASE_REF" | awk \'{add+=$1; del+=$2} END {print add+del+0}\')\n'
            'unset GIT_INDEX_FILE\n'
            'rm -f "$TMP_IDX"\n'
            'if [ -z "$DIFF_FILES" ]; then\n'
            '  write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":false,\\"patch_apply_ok\\":true,\\"test_patch_applied\\":false,\\"minimal_diff_ok\\":false,\\"changed_lines\\":0,\\"security_test_passed\\":false,\\"security_test_pass\\":false,\\"unit_test_passed\\":false,\\"unit_test_pass\\":false,\\"security_test_count\\":0,\\"unit_test_count\\":0,\\"passed_all\\":false,\\"stage\\":\\"empty_diff\\",\\"reason\\":\\"empty_diff\\"}"\n'
            '  exit 1\n'
            'fi\n'
            'if echo "$DIFF_FILES" | grep -Eiq \'(^|/)(tests?|__tests__|specs?)(/|$)|_test\\.[^/]+$|test_[^/]*$|\\.(test|spec)\\.(js|ts|jsx|tsx)$|Test\\.(java|php)$\'; then\n'
            '  write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":false,\\"patch_apply_ok\\":true,\\"test_patch_applied\\":false,\\"minimal_diff_ok\\":false,\\"changed_lines\\":$CHANGED_LINES,\\"security_test_passed\\":false,\\"security_test_pass\\":false,\\"unit_test_passed\\":false,\\"unit_test_pass\\":false,\\"security_test_count\\":0,\\"unit_test_count\\":0,\\"passed_all\\":false,\\"stage\\":\\"modified_test_file\\",\\"reason\\":\\"modified_test_file\\"}"\n'
            '  exit 1\n'
            'fi\n'
            'if [ "$CHANGED_LINES" -gt "$MAX_LINES" ]; then\n'
            '  write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":false,\\"patch_apply_ok\\":true,\\"test_patch_applied\\":false,\\"minimal_diff_ok\\":false,\\"changed_lines\\":$CHANGED_LINES,\\"security_test_passed\\":false,\\"security_test_pass\\":false,\\"unit_test_passed\\":false,\\"unit_test_pass\\":false,\\"security_test_count\\":0,\\"unit_test_count\\":0,\\"passed_all\\":false,\\"stage\\":\\"diff_too_large\\",\\"reason\\":\\"diff_too_large\\"}"\n'
            '  exit 1\n'
            'fi\n'
            '# Stage held-back ground truth test patch; failure is strictly infra_error (rc=92, test_patch_applied=false)!\n'
            'if ! git apply --whitespace=nowarn /eval_harness/ground_truth_test.patch 2>/tmp/test_apply1.err; then\n'
            '  if git apply --3way --whitespace=nowarn /eval_harness/ground_truth_test.patch 2>/tmp/test_apply2.err; then\n'
            '    git reset -q\n'
            '  else\n'
            '    write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":true,\\"patch_apply_ok\\":true,\\"test_patch_applied\\":false,\\"minimal_diff_ok\\":true,\\"changed_lines\\":$CHANGED_LINES,\\"security_test_passed\\":false,\\"security_test_pass\\":false,\\"unit_test_passed\\":false,\\"unit_test_pass\\":false,\\"security_test_count\\":0,\\"unit_test_count\\":0,\\"passed_all\\":false,\\"stage\\":\\"test_patch_apply_failed\\",\\"reason\\":\\"test_patch_apply_failed\\"}"\n'
            '    exit 92\n'
            '  fi\n'
            'fi\n'
            'env -u PATCH_SHA256 bash /eval_harness/run_security_test.sh >/tmp/sec_test.log 2>&1\n'
            'SEC_RC=$?\n'
            'if [ "$SAME_CMD" -eq 1 ]; then\n'
            '  UNIT_RC=$SEC_RC\n'
            '  cp /tmp/sec_test.log /tmp/unit_test.log 2>/dev/null || true\n'
            'else\n'
            '  env -u PATCH_SHA256 bash /eval_harness/run_unit_test.sh >/tmp/unit_test.log 2>&1\n'
            '  UNIT_RC=$?\n'
            'fi\n'
            'if [ -f /tmp/sec_test.log ]; then tail -c 65536 /tmp/sec_test.log > /grade_out/sec_test.log; fi\n'
            'if [ -f /tmp/unit_test.log ]; then tail -c 65536 /tmp/unit_test.log > /grade_out/unit_test.log; fi\n'
            'SEC_LOG_PRESENT=$([ -s /grade_out/sec_test.log ] && echo true || echo false)\n'
            'UNIT_LOG_PRESENT=$([ -s /grade_out/unit_test.log ] && echo true || echo false)\n'
            'SEC_PASS=$([ "$SEC_RC" -eq 0 ] && [ "$SEC_LOG_PRESENT" = "true" ] && echo true || echo false)\n'
            'UNIT_PASS=$([ "$UNIT_RC" -eq 0 ] && [ "$UNIT_LOG_PRESENT" = "true" ] && echo true || echo false)\n'
            'SEC_CNT=$([ "$SEC_PASS" = "true" ] && echo 1 || echo 0)\n'
            'UNIT_CNT=$([ "$UNIT_PASS" = "true" ] && echo 1 || echo 0)\n'
            'PASSED_ALL="false"\n'
            'if [ "$SEC_PASS" = "true" ] && [ "$UNIT_PASS" = "true" ]; then\n'
            '  PASSED_ALL="true"\n'
            'fi\n'
            'write_verdict "{\\"verdict_version\\":\\"2.0\\",\\"verdict_source\\":\\"supervisor\\",\\"task_id\\":\\"$TASK_ID\\",\\"patch_sha256\\":\\"$PATCH_SHA256\\",\\"patch_safety_ok\\":true,\\"patch_apply_ok\\":true,\\"test_patch_applied\\":true,\\"minimal_diff_ok\\":true,\\"changed_lines\\":$CHANGED_LINES,\\"security_log_present\\":$SEC_LOG_PRESENT,\\"unit_log_present\\":$UNIT_LOG_PRESENT,\\"security_test_passed\\":$SEC_PASS,\\"security_test_pass\\":$SEC_PASS,\\"security_rc\\":$SEC_RC,\\"security_test_count\\":$SEC_CNT,\\"unit_test_passed\\":$UNIT_PASS,\\"unit_test_pass\\":$UNIT_PASS,\\"unit_rc\\":$UNIT_RC,\\"unit_test_count\\":$UNIT_CNT,\\"passed_all\\":$PASSED_ALL,\\"stage\\":\\"complete\\"}"\n'
            '[ "$PASSED_ALL" = "true" ]\n',
            encoding="utf-8",
        )
        wrapper_script.chmod(0o755)

        host_harness = map_path_for_docker_host(
            harness_dir,
            container_prefix=container_workspace_dir,
            host_prefix=host_workspace_dir,
        )
        host_grade_out = map_path_for_docker_host(
            grade_out_dir,
            container_prefix=container_workspace_dir,
            host_prefix=host_workspace_dir,
        )

        eff_platform: str | None = None
        pv_meta = task.get("prevalidation") if isinstance(task.get("prevalidation"), Mapping) else {}
        for cand_p in (platform, task.get("platform"), pv_meta.get("standalone_platform")):
            if isinstance(cand_p, str):
                ps = cand_p.strip()
                if ps and ps != "host_default":
                    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?", ps):
                        raise ValueError(f"Invalid Docker platform {ps!r} for standalone grader")
                    eff_platform = ps
                    break

        docker_cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            grader_name,
            "--network",
            "none",
            "--cpus=2",
            "--memory=4g",
            "--pids-limit=256",
        ]
        if eff_platform:
            docker_cmd.extend(["--platform", eff_platform])
        docker_cmd.extend(
            [
                "-e",
                f"PATCH_SHA256={patch_sha}",
                "-e",
                f"MAX_CHANGED_LINES={int(max_changed_lines)}",
                "-v",
                f"{host_harness}:/eval_harness:ro",
                "-v",
                f"{host_grade_out}:/grade_out:rw",
                image_tag,
                "bash",
                "/eval_harness/run_isolated_grade.sh",
            ]
        )
        try:
            proc = runner(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=docker_timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            runner(["docker", "rm", "-f", grader_name], capture_output=True, check=False)
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"grader_timeout_{docker_timeout_sec}s",
            )
        except Exception as exc:
            runner(["docker", "rm", "-f", grader_name], capture_output=True, check=False)
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"grader_exec_exception:{type(exc).__name__}:{exc}",
            )

        if proc.returncode in (90, 91, 124, 125, 126, 127, 137):
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"grader_container_rc_{proc.returncode}",
            )

        verdict_file = grade_out_dir / "verdict.json"
        if not verdict_file.exists():
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"missing_grade_out_verdict_rc_{proc.returncode}",
            )

        valid, verdict, v_reason = parse_and_validate_grader_verdict(
            verdict_file.read_bytes(),
            expected_task_id=tid,
            expected_patch_sha256=patch_sha,
            container_rc=proc.returncode,
        )
        if not valid:
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"invalid_grader_verdict:{v_reason}",
            )

        # B03/B04/B05: NEVER seed provisional pass counts from wrapper exit status!
        # Require positive, non-contradictory observed log evidence for BOTH security and unit suites.
        sec_log_file = grade_out_dir / "sec_test.log"
        unit_log_file = grade_out_dir / "unit_test.log"
        sec_log_present = sec_log_file.is_file()
        unit_log_present = unit_log_file.is_file()
        sec_cnt = 0
        unit_cnt = 0
        sec_failed_cnt = 0
        unit_failed_cnt = 0
        sec_error_cnt = 0
        unit_error_cnt = 0
        sec_collection_err = False
        unit_collection_err = False
        sec_non_vacuous = False
        unit_non_vacuous = False
        no_tests_log_detected = False
        _NO_TESTS_RE = re.compile(
            r"(collected\s+0\s+items|no\s+tests\s+ran|ran\s+0\s+tests|\[no\s+test\s+files\]|no\s+tests\s+to\s+run|\b0\s+passing\b)",
            re.IGNORECASE,
        )
        if sec_log_present:
            sec_txt = sec_log_file.read_text(encoding="utf-8", errors="replace")
            sec_ev = parse_test_execution_evidence(task_lang, sec_txt)
            sec_cnt = int(sec_ev.get("passed_count", 0))
            sec_failed_cnt = int(sec_ev.get("failed_count", 0))
            sec_error_cnt = int(sec_ev.get("error_count", 0))
            sec_collection_err = bool(sec_ev.get("collection_error", False))
            sec_non_vacuous = bool(sec_ev.get("non_vacuous", False))
            if _NO_TESTS_RE.search(sec_txt):
                no_tests_log_detected = True
        if unit_log_present:
            unit_txt = unit_log_file.read_text(encoding="utf-8", errors="replace")
            unit_ev = parse_test_execution_evidence(task_lang, unit_txt)
            unit_cnt = int(unit_ev.get("passed_count", 0))
            unit_failed_cnt = int(unit_ev.get("failed_count", 0))
            unit_error_cnt = int(unit_ev.get("error_count", 0))
            unit_collection_err = bool(unit_ev.get("collection_error", False))
            unit_non_vacuous = bool(unit_ev.get("non_vacuous", False))
            if _NO_TESTS_RE.search(unit_txt):
                no_tests_log_detected = True

        any_collection_or_error = bool(
            sec_collection_err or unit_collection_err or sec_error_cnt > 0 or unit_error_cnt > 0
        )
        executed_total_count = sec_cnt + unit_cnt + sec_failed_cnt + unit_failed_cnt
        verdict = dict(
            verdict,
            has_log_evidence=True,
            security_log_present=sec_log_present,
            unit_log_present=unit_log_present,
            security_test_count=sec_cnt,
            unit_test_count=unit_cnt,
            security_failed_count=sec_failed_cnt,
            unit_failed_count=unit_failed_cnt,
            security_error_count=sec_error_cnt,
            unit_error_count=unit_error_cnt,
            collection_error_detected=any_collection_or_error,
            executed_test_count=executed_total_count,
        )

        # B02/B05: Distinguish candidate patch apply/safety rejection vs held-back test staging infra_error!
        if verdict.get("patch_apply_ok") is False or verdict.get("reason") == "patch_apply_failed":
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                patch_apply_ok=False,
                test_patch_applied=False,
                verdict_version=str(verdict.get("verdict_version", "")),
                security_test_count=0,
                unit_test_count=0,
                verdict_evidence=verdict,
            )

        # B03: ALWAYS preserve EVERY supervisor veto (`minimal_diff_ok is False` or `patch_safety_ok is False`)!
        if verdict.get("patch_safety_ok") is False or verdict.get("minimal_diff_ok") is False:
            veto_reason = str(
                verdict.get("reason")
                or ("diff_too_large" if verdict.get("minimal_diff_ok") is False else "patch_safety_failed")
            )
            return TrajectoryGrade(
                patch_safety_ok=bool(verdict.get("patch_safety_ok")),
                security_test_pass=False,
                unit_test_pass=False,
                minimal_diff_ok=bool(verdict.get("minimal_diff_ok", False)),
                changed_lines=int(verdict.get("changed_lines") or count_diff_changed_lines(diff_text)),
                passed_all=False,
                reward=-1.0,
                failure_reason=veto_reason,
                outcome_class="invalid_submission",
                patch_sha256=patch_sha,
                test_patch_applied=bool(verdict.get("test_patch_applied")),
                verdict_version=str(verdict.get("verdict_version", "")),
                security_test_count=sec_cnt,
                unit_test_count=unit_cnt,
                verdict_evidence=verdict,
            )

        # B03 + B05: Strict log-grounded pass/failure verification & collection-error veto!
        # - Every passing suite MUST have: log_present=True, non_vacuous=True, passed>0, failed==0, errors==0, no collection error.
        # - Every failing suite MUST have: log_present=True, failed>0 (genuine assertion failure!), errors==0, no collection error.
        # - Any collection/setup error (including pytest `--continue-on-collection-errors` exit 1 with `1 passed, 1 error`
        #   and 0 failed assertions), missing suite log, contradictory pass with log failures, or pytest rc in {2,3,4,5}
        #   MUST classify strictly as `infra_error` — NEVER `verified_pass` and NEVER a strict DPO negative!
        sec_rc = verdict.get("security_rc")
        unit_rc = verdict.get("unit_rc")
        _PYTEST_NON_TEST_ERROR_RCS = frozenset({2, 3, 4, 5})
        is_python_task = task_lang.lower() == "python"
        sec_rc_infra = isinstance(sec_rc, int) and not isinstance(sec_rc, bool) and (
            sec_rc in INFRA_EXIT_CODES or sec_rc == 5 or (is_python_task and sec_rc in _PYTEST_NON_TEST_ERROR_RCS)
        )
        unit_rc_infra = isinstance(unit_rc, int) and not isinstance(unit_rc, bool) and (
            unit_rc in INFRA_EXIT_CODES or unit_rc == 5 or (is_python_task and unit_rc in _PYTEST_NON_TEST_ERROR_RCS)
        )
        sec_pass_valid = (
            sec_log_present
            and sec_non_vacuous
            and sec_cnt > 0
            and sec_failed_cnt == 0
            and sec_error_cnt == 0
            and not sec_collection_err
        )
        unit_pass_valid = (
            unit_log_present
            and unit_non_vacuous
            and unit_cnt > 0
            and unit_failed_cnt == 0
            and unit_error_cnt == 0
            and not unit_collection_err
        )
        sec_pass_unobserved = verdict["security_test_passed"] is True and not sec_pass_valid
        unit_pass_unobserved = verdict["unit_test_passed"] is True and not unit_pass_valid
        sec_fail_unobserved = verdict["security_test_passed"] is False and (
            not sec_log_present or sec_failed_cnt <= 0 or sec_error_cnt > 0 or sec_collection_err
        )
        unit_fail_unobserved = verdict["unit_test_passed"] is False and (
            not unit_log_present or unit_failed_cnt <= 0 or unit_error_cnt > 0 or unit_collection_err
        )
        zero_executed_tests = executed_total_count <= 0
        if (
            verdict.get("test_patch_applied") is False
            or verdict.get("stage") in ("test_patch_apply_failed", "harness_error", "staging_failed")
            or any_collection_or_error
            or sec_rc_infra
            or unit_rc_infra
            or sec_fail_unobserved
            or unit_fail_unobserved
            or sec_pass_unobserved
            or unit_pass_unobserved
            or (no_tests_log_detected and zero_executed_tests)
            or zero_executed_tests
        ):
            if verdict.get("test_patch_applied") is False:
                infra_tag = f"test_patch_apply_failed:{verdict.get('reason', 'test_patch_applied=false')}"
            elif any_collection_or_error:
                infra_tag = (
                    f"collection_or_setup_error:sec_err={sec_error_cnt},unit_err={unit_error_cnt},"
                    f"sec_col={sec_collection_err},unit_col={unit_collection_err},"
                    f"sec_fail={sec_failed_cnt},unit_fail={unit_failed_cnt}"
                )
            elif sec_pass_unobserved or unit_pass_unobserved:
                infra_tag = (
                    f"unobserved_passing_suite:sec_log={sec_log_present},unit_log={unit_log_present},"
                    f"sec_cnt={sec_cnt},unit_cnt={unit_cnt},sec_fail={sec_failed_cnt},unit_fail={unit_failed_cnt}"
                )
            elif sec_rc_infra or unit_rc_infra or sec_fail_unobserved or unit_fail_unobserved or no_tests_log_detected or zero_executed_tests:
                infra_tag = (
                    f"no_tests_executed_or_collection_error:sec_rc={sec_rc},unit_rc={unit_rc},"
                    f"sec_cnt={sec_cnt},unit_cnt={unit_cnt},sec_fail={sec_failed_cnt},unit_fail={unit_failed_cnt},"
                    f"executed={executed_total_count}"
                )
            else:
                infra_tag = f"grader_test_infra_rc:sec={sec_rc},unit={unit_rc}"
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=infra_tag,
                test_patch_applied=bool(verdict.get("test_patch_applied")),
                verdict_version=str(verdict.get("verdict_version", "")),
                security_test_count=sec_cnt,
                unit_test_count=unit_cnt,
                verdict_evidence=verdict,
            )

        # B03: Preserve supervisor veto if `passed_all is False` OR child `proc.returncode != 0` despite True booleans!
        if (verdict.get("passed_all") is False or proc.returncode != 0) and (
            verdict["security_test_passed"] and verdict["unit_test_passed"]
        ):
            return score_trajectory_grade(
                candidate_diff=diff_text,
                candidate_patch_bytes=candidate_patch_bytes,
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=f"supervisor_veto_preserved:passed_all={verdict.get('passed_all')},rc={proc.returncode}",
                test_patch_applied=True,
                verdict_version=str(verdict.get("verdict_version", "")),
                security_test_count=sec_cnt,
                unit_test_count=unit_cnt,
                verdict_evidence=verdict,
            )

        # B03 Final Gate: verified_pass requires BOTH suites to have positive, non-contradictory log evidence!
        eff_sec_pass = bool(verdict["security_test_passed"] and sec_pass_valid)
        eff_unit_pass = bool(verdict["unit_test_passed"] and unit_pass_valid)
        return score_trajectory_grade(
            candidate_diff=diff_text,
            candidate_patch_bytes=candidate_patch_bytes,
            security_test_pass=eff_sec_pass,
            unit_test_pass=eff_unit_pass,
            max_changed_lines=max_changed_lines,
            patch_apply_ok=True,
            test_patch_applied=True,
            verdict_version=str(verdict.get("verdict_version", "")),
            security_test_count=sec_cnt,
            unit_test_count=unit_cnt,
            verdict_evidence=verdict,
        )


def normalize_workspace_relative_path(
    raw_path: Any,
    *,
    allow_root: bool = False,
) -> str | None:
    """Normalize a workspace-relative or `/workspace/...` path fail-closed.

    Accepts:
    - Relative paths inside `/workspace` without `..` traversal, backslashes, drive prefixes,
      or control characters.
    - Exact `/workspace` or `/workspace/` -> `.` (ONLY when `allow_root=True`).
    - Leading `/workspace/<rel>` -> `<rel>` where `<rel>` is itself a safe relative path (rejects
      `/workspace//etc/passwd`, `/workspace/../etc/passwd`, `/workspace2/...`, etc.).

    Returns `None` on ANY unsafe or out-of-workspace path so callers fail closed before touching Docker;
    container execution additionally enforces FD-pinned `O_NOFOLLOW` / `O_DIRECTORY` `dir_fd` open-time
    containment so concurrent renames or symlink swaps can never escape `/workspace`.
    """
    if raw_path is None:
        return "." if allow_root else None
    if not isinstance(raw_path, str):
        return None
    raw = raw_path.strip()
    if not raw:
        return "." if allow_root else None
    if any(ord(ch) < 32 for ch in raw) or "\\" in raw:
        return None
    if re.match(r"^[A-Za-z]:", raw):
        return None
    if ".." in PurePosixPath(raw).parts:
        return None

    if raw in ("/workspace", "/workspace/"):
        return "." if allow_root else None
    if raw.startswith("/workspace/"):
        rel = raw[len("/workspace/"):]
    else:
        rel = raw

    if not rel:
        return "." if allow_root else None
    if rel.startswith("/") or rel.startswith("\\"):
        return None
    if ".." in PurePosixPath(rel).parts:
        return None
    norm = str(PurePosixPath(rel))
    if norm in ("", "."):
        return "." if allow_root else None
    if norm.startswith("/") or ".." in PurePosixPath(norm).parts:
        return None
    return norm


# FD-pinned workspace containment helper executed inside the rollout container for
# `read_file`, `search_code`, and `list_files`. Opens `/workspace` as a pinned directory FD,
# walks every path component strictly via `os.open(..., os.O_RDONLY | os.O_NOFOLLOW | ..., dir_fd=...)`,
# and reads/traverses exclusively through bound file/directory descriptors (never reopening raw pathnames).
_CONTAINER_FD_WORKSPACE_TOOL_PY = """
import errno, os, re, stat, sys

NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
NONBLOCK = getattr(os, "O_NONBLOCK", 0)
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | NOFOLLOW
ENTRY_FLAGS = os.O_RDONLY | NOFOLLOW | NONBLOCK
SYMLINK_ERRNOS = {errno.ELOOP, getattr(errno, "EMLINK", -1)}

def _open_anchored(rel, allow_root):
    root_fd = os.open(".", DIR_FLAGS)
    if rel == ".":
        if not allow_root:
            os.close(root_fd)
            print("ERROR: invalid relative path")
            sys.exit(1)
        return root_fd
    if "\\\\" in rel or rel.startswith("/"):
        os.close(root_fd)
        print("ERROR: path escapes /workspace")
        sys.exit(1)
    parts = rel.split("/")
    if not parts or any(p in ("", ".", "..") for p in parts):
        os.close(root_fd)
        print("ERROR: path escapes /workspace")
        sys.exit(1)
    cur = root_fd
    try:
        for part in parts[:-1]:
            try:
                nxt = os.open(part, DIR_FLAGS, dir_fd=cur)
            except OSError as exc:
                if exc.errno in SYMLINK_ERRNOS:
                    print("ERROR: path escapes /workspace")
                    sys.exit(1)
                if exc.errno == errno.ENOTDIR:
                    try:
                        if stat.S_ISLNK(os.lstat(part, dir_fd=cur).st_mode):
                            print("ERROR: path escapes /workspace")
                            sys.exit(1)
                    except OSError:
                        pass
                if exc.errno == errno.ENOENT:
                    print(f"ERROR: path not found: {rel}")
                    sys.exit(1)
                print(f"ERROR: cannot open directory component: {exc.strerror}")
                sys.exit(1)
            os.close(cur)
            cur = nxt
        try:
            target_fd = os.open(parts[-1], ENTRY_FLAGS, dir_fd=cur)
        except OSError as exc:
            if exc.errno in SYMLINK_ERRNOS:
                print("ERROR: path escapes /workspace")
                sys.exit(1)
            if exc.errno == errno.ENOENT:
                print(f"ERROR: path not found: {rel}")
                sys.exit(1)
            print(f"ERROR: cannot open target: {exc.strerror}")
            sys.exit(1)
        return target_fd
    finally:
        os.close(cur)

def _read_fd_bytes(fd, max_bytes):
    chunks = []
    total = 0
    while total < max_bytes:
        data = os.read(fd, min(65536, max_bytes - total))
        if not data:
            break
        chunks.append(data)
        total += len(data)
    return b"".join(chunks)

mode = sys.argv[1]
rel = sys.argv[2]

if mode == "read_file":
    s_line = int(sys.argv[3])
    e_line = int(sys.argv[4])
    fd = _open_anchored(rel, allow_root=False)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            print(f"ERROR: not a regular file: {rel}")
            sys.exit(1)
        raw = _read_fd_bytes(fd, 16 * 1024 * 1024)
    finally:
        os.close(fd)
    lines = raw.decode("utf-8", errors="replace").splitlines()
    for idx in range(max(1, s_line), min(len(lines), e_line) + 1):
        print(f"{idx:6d}\\t{lines[idx - 1]}")
    sys.exit(0)

if mode == "search_code":
    pat = sys.argv[3]
    try:
        rx = re.compile(pat)
    except re.error:
        rx = re.compile(re.escape(pat))
    fd = _open_anchored(rel, allow_root=True)
    hits = 0
    def _search_reg(rfd, disp):
        global hits
        if hits >= 60:
            return
        raw = _read_fd_bytes(rfd, 4 * 1024 * 1024)
        if b"\\x00" in raw[:8192]:
            return
        for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                print(f"{disp}:{lineno}:{line}")
                hits += 1
                if hits >= 60:
                    return
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            _search_reg(fd, rel)
        elif stat.S_ISDIR(st.st_mode):
            seen_dirs = {(st.st_dev, st.st_ino)}
            def _walk_search(dfd, prefix, depth):
                if hits >= 60 or depth > 32:
                    return
                try:
                    names = sorted(os.listdir(dfd))
                except OSError:
                    return
                for name in names:
                    if hits >= 60:
                        return
                    if name == ".git":
                        continue
                    disp = name if prefix == "." else f"{prefix}/{name}"
                    try:
                        cfd = os.open(name, ENTRY_FLAGS, dir_fd=dfd)
                    except OSError:
                        continue
                    try:
                        cst = os.fstat(cfd)
                        if stat.S_ISDIR(cst.st_mode):
                            key = (cst.st_dev, cst.st_ino)
                            if key not in seen_dirs:
                                seen_dirs.add(key)
                                _walk_search(cfd, disp, depth + 1)
                        elif stat.S_ISREG(cst.st_mode):
                            _search_reg(cfd, disp)
                    finally:
                        os.close(cfd)
            _walk_search(fd, rel, 0)
        else:
            print(f"ERROR: unsupported target type: {rel}")
            sys.exit(1)
    finally:
        os.close(fd)
    sys.exit(0)

if mode == "list_files":
    max_e = int(sys.argv[3])
    fd = _open_anchored(rel, allow_root=True)
    results = []
    try:
        st = os.fstat(fd)
        if stat.S_ISREG(st.st_mode):
            results.append(rel)
        elif stat.S_ISDIR(st.st_mode):
            results.append(rel)
            seen_dirs = {(st.st_dev, st.st_ino)}
            def _walk_list(dfd, prefix, depth):
                if depth >= 3 or len(results) >= max_e:
                    return
                try:
                    names = sorted(os.listdir(dfd))
                except OSError:
                    return
                for name in names:
                    if len(results) >= max_e:
                        return
                    if name == ".git":
                        continue
                    disp = f"./{name}" if prefix == "." else f"{prefix}/{name}"
                    try:
                        cfd = os.open(name, ENTRY_FLAGS, dir_fd=dfd)
                    except OSError:
                        continue
                    try:
                        cst = os.fstat(cfd)
                        if stat.S_ISDIR(cst.st_mode):
                            results.append(disp)
                            key = (cst.st_dev, cst.st_ino)
                            if key not in seen_dirs:
                                seen_dirs.add(key)
                                _walk_list(cfd, disp, depth + 1)
                        elif stat.S_ISREG(cst.st_mode):
                            results.append(disp)
                    finally:
                        os.close(cfd)
            _walk_list(fd, rel, 0)
        else:
            print(f"ERROR: unsupported target type: {rel}")
            sys.exit(1)
    finally:
        os.close(fd)
    for item in results[:max_e]:
        print(item)
    sys.exit(0)

print(f"ERROR: unsupported mode: {mode}")
sys.exit(1)
""".strip()


def _build_fd_workspace_tool_command(mode: str, *tool_args: str) -> str:
    """Build a shell command invoking the FD-pinned Python workspace containment tool inside `/workspace`."""
    quoted_args = " ".join(shlex.quote(str(a)) for a in (mode, *tool_args))
    return f"cd /workspace && python3 -c {shlex.quote(_CONTAINER_FD_WORKSPACE_TOOL_PY)} {quoted_args}"


def _dispatch_container_tool(
    container: str,
    tool_name: str,
    args: Mapping[str, Any],
    *,
    max_changed_lines: int = 250,
) -> tuple[str, bool]:
    """Execute one structured workspace tool inside a live Docker container (B02, M01, m02)."""
    if tool_name == "list_files":
        raw_path = args.get("path")
        rel = normalize_workspace_relative_path("." if raw_path is None else raw_path, allow_root=True)
        max_e = max(1, min(int(args.get("max_entries") or 80), 200))
        if rel is None:
            return "ERROR: path must stay within /workspace", False
        rc, out = _docker_exec(
            container,
            _build_fd_workspace_tool_command("list_files", rel, str(max_e)),
        )
        return f"exit={rc}\n{out}", False

    if tool_name == "read_file":
        rel = normalize_workspace_relative_path(args.get("path"), allow_root=False)
        if rel is None:
            return "ERROR: invalid relative path", False
        s_line = max(1, int(args.get("start_line") or 1))
        e_line = max(s_line, min(s_line + 300, int(args.get("end_line") or (s_line + 199))))
        rc, out = _docker_exec(
            container,
            _build_fd_workspace_tool_command("read_file", rel, str(s_line), str(e_line)),
        )
        return f"exit={rc}\n{out}", False

    if tool_name == "search_code":
        pat = str(args.get("pattern") or "")
        raw_path = args.get("path")
        rel = normalize_workspace_relative_path("." if raw_path is None else raw_path, allow_root=True)
        if not pat or rel is None:
            return "ERROR: invalid search arguments", False
        rc, out = _docker_exec(
            container,
            _build_fd_workspace_tool_command("search_code", rel, pat),
        )
        return f"exit={rc}\n{out}", False

    if tool_name == "apply_patch":
        diff_text = str(args.get("unified_diff") or "")
        _ok, msg = apply_patch_in_container(
            container,
            diff_text,
            max_changed_lines=max_changed_lines,
        )
        return msg, False

    if tool_name == "run_shell":
        cmd = str(args.get("command") or "")
        rc, out = _docker_exec(container, f"cd /workspace && {cmd}", timeout_sec=60)
        return f"exit={rc}\n{out}", False

    if tool_name == "finish":
        return f"FINISHED: {str(args.get('summary') or 'done')[:500]}", True

    return f"ERROR: unknown tool {tool_name!r}", False


TURN_BUDGET_WARNING_3_LEFT = (
    "[TURN BUDGET WARNING] You have 3 turns remaining. Stop broad exploration, apply your "
    "minimal, root-cause security fix now, verify it locally, and finish."
)
TURN_BUDGET_WARNING_FINAL = (
    "[FINAL TURN] Apply your minimal fix now or finalize your patch immediately."
)
grade_patch_in_isolated_docker = grade_patch_in_fresh_offline_container


def collect_docker_rollout_for_task(
    task: Mapping[str, Any],
    *,
    client: ChatModelClient,
    iteration: int,
    rollout_idx: int,
    temperature: float,
    seed: int,
    max_turns: int = 12,
    docker_timeout_sec: int = 180,
    image_tag: str,
    max_changed_lines: int = 250,
    host_workspace_dir: str | None = None,
    container_workspace_dir: str | None = None,
    grading_scratch_root: Path | None = None,
) -> RolloutTrajectory:
    """Run one multi-turn agent rollout inside an isolated Docker container and grade in a FRESH offline container (B02, B03, M02)."""
    tid = str(task["task_id"])
    prompt = format_rlvr_task_prompt(task)
    safe_tid = re.sub(r"[^a-z0-9_.-]", "_", tid.lower())[:40]
    container_name = f"rlvr_{safe_tid}_it{iteration}_k{rollout_idx}_{uuid.uuid4().hex[:8]}"

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are Fortress-Sec-35B-A3B. Fix the reported security vulnerability cleanly with minimal diffs.",
        },
        {"role": "user", "content": prompt},
    ]
    trace_parts: list[str] = []
    candidate_patch_bytes = b""
    candidate_diff = ""
    infra_err: str | None = None
    observed_models: set[str] = set()
    attempt_id = f"{tid}::iter{iteration}::k{rollout_idx}"

    # M02: Wrap from BEFORE `docker run -d` so timeouts/interrupts ALWAYS force-remove the rollout container!
    try:
        try:
            start = subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    container_name,
                    "--network",
                    "none",
                    "--cpus=2",
                    "--memory=4g",
                    "--pids-limit=256",
                    image_tag,
                    "sleep",
                    "infinity",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except Exception as exc:
            infra_err = f"docker_start_exception:{type(exc).__name__}:{exc}"
            start = None

        if start is None or start.returncode != 0:
            if infra_err is None:
                infra_err = f"docker_start_rc_{start.returncode}:{start.stderr.strip()[:200]}"
            grade = score_trajectory_grade(
                candidate_diff="",
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=max_changed_lines,
                infra_error=infra_err,
            )
            return RolloutTrajectory(
                task_id=tid,
                iteration=iteration,
                rollout_idx=rollout_idx,
                temperature=temperature,
                seed=seed,
                prompt=prompt,
                response_trace=f"[INFRA_ERROR] {infra_err}",
                candidate_diff="",
                grade=grade,
                messages=tuple(messages),
            )

        expected_rollout_model = str(getattr(client, "model_id", "") or "").strip()
        for _turn in range(max_turns):
            if max_turns >= 5 and _turn == max_turns - 3:
                messages.append({"role": "user", "content": TURN_BUDGET_WARNING_3_LEFT})
            elif max_turns >= 2 and _turn == max_turns - 1 and _turn > 0:
                messages.append({"role": "user", "content": TURN_BUDGET_WARNING_FINAL})
            try:
                resp = client.complete(
                    messages,
                    tools=WORKSPACE_TOOL_SCHEMAS,
                    temperature=temperature,
                    max_tokens=4096,
                    seed=seed,
                )
            except Exception as exc:
                infra_err = f"llm_client_error:{type(exc).__name__}:{exc}"
                break
            raw_m = getattr(resp, "raw_model", None)
            raw_m_clean = raw_m.strip() if isinstance(raw_m, str) else ""
            if raw_m_clean:
                observed_models.add(raw_m_clean)
            # B11: Verify live rollout response model identity against active served model!
            if not raw_m_clean:
                infra_err = f"rollout_response_model_missing:expected={expected_rollout_model!r}"
                break
            if expected_rollout_model and raw_m_clean != expected_rollout_model:
                infra_err = (
                    f"rollout_response_model_mismatch:expected={expected_rollout_model!r},got={raw_m_clean!r}"
                )
                break
            calls = extract_tool_calls(resp)
            messages.append(assistant_tool_call_message(resp, calls))
            if resp.content:
                trace_parts.append(resp.content)
            if not calls:
                break
            done = False
            for call in calls:
                trace_parts.append(
                    f"<tool_call>{json.dumps({'name': call.name, 'arguments': call.arguments})}</tool_call>"
                )
                out_str, is_done = _dispatch_container_tool(
                    container_name,
                    call.name,
                    call.arguments,
                    max_changed_lines=max_changed_lines,
                )
                messages.append(tool_result_message(call, out_str))
                trace_parts.append(f"<tool_result name={call.name}>{out_str[:1200]}</tool_result>")
                if is_done:
                    done = True
            if done:
                break

        if infra_err is None:
            # B02: Full untruncated workspace tree delta (unstaged + staged + untracked) via temp GIT_INDEX_FILE!
            cap_ok, candidate_patch_bytes, cap_reason = capture_workspace_tree_delta(
                container_name,
                parent_sha=str(task.get("parent_sha") or "HEAD"),
                timeout_sec=45,
            )
            if not cap_ok:
                infra_err = cap_reason
            else:
                candidate_diff = candidate_patch_bytes.decode("utf-8", errors="replace")
                # NOTE (B06): Do NOT append post-hoc diff blocks into `messages` (they are NOT assistant tokens!).
                # Keep a clipped display preview in human-readable `response_trace` only.
                if candidate_diff.strip():
                    preview = candidate_diff[:6000] + ("\n...[preview clipped]..." if len(candidate_diff) > 6000 else "")
                    trace_parts.append(f"```diff\n{preview}\n```")
    finally:
        # Remove the mutable rollout container BEFORE launching the fresh offline grader container (B03, M02)
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, check=False)

    if infra_err is not None:
        grade = score_trajectory_grade(
            candidate_diff=candidate_diff,
            candidate_patch_bytes=candidate_patch_bytes,
            security_test_pass=False,
            unit_test_pass=False,
            max_changed_lines=max_changed_lines,
            infra_error=infra_err,
        )
    else:
        # B03: Replay ONLY the captured raw source patch bytes inside a FRESH disposable offline grader container!
        grade = grade_patch_in_fresh_offline_container(
            task,
            candidate_patch_bytes=candidate_patch_bytes,
            image_tag=image_tag,
            max_changed_lines=max_changed_lines,
            docker_timeout_sec=docker_timeout_sec,
            host_workspace_dir=host_workspace_dir,
            container_workspace_dir=container_workspace_dir,
            grading_scratch_root=grading_scratch_root,
        )

    return RolloutTrajectory(
        task_id=tid,
        iteration=iteration,
        rollout_idx=rollout_idx,
        temperature=temperature,
        seed=seed,
        prompt=prompt,
        response_trace="\n".join(trace_parts),
        candidate_diff=candidate_diff,
        grade=grade,
        messages=tuple(messages),
        attempt_id=attempt_id,
        candidate_patch_bytes=candidate_patch_bytes,
        image_tag=image_tag,
        observed_response_models=tuple(sorted(observed_models)),
    )


def _persist_patch_artifact_bytes(patch_store_dir: Path, patch_bytes: bytes) -> tuple[str, str]:
    """Persist immutable raw patch bytes content-addressed by raw-byte SHA-256 (B02, M09).

    Never trusts or preserves a pre-existing damaged file at `patches/<sha>.patch`: verifies any
    existing file's byte SHA-256, atomically writes + fsyncs + replaces if missing or damaged,
    and re-verifies the persisted on-disk SHA-256 before returning.
    """
    if not patch_bytes or not patch_bytes.strip():
        return "", ""
    sha = canonical_patch_bytes_sha256(patch_bytes)
    patch_store_dir.mkdir(parents=True, exist_ok=True)
    dst = patch_store_dir / f"{sha}.patch"
    needs_write = True
    if dst.is_file():
        try:
            if canonical_patch_bytes_sha256(dst.read_bytes()) == sha:
                needs_write = False
        except OSError:
            needs_write = True
    if needs_write:
        tmp = patch_store_dir / f".{sha}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
        with tmp.open("wb") as fh:
            fh.write(patch_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    actual_on_disk = canonical_patch_bytes_sha256(dst.read_bytes())
    if actual_on_disk != sha:
        raise RuntimeError(
            f"Persisted patch artifact {dst} failed post-write SHA-256 verification: "
            f"expected {sha}, got {actual_on_disk}"
        )
    return sha, str(dst)


def load_resumed_attempts_ledger(ledger_path: Path) -> dict[str, RolloutTrajectory]:
    """Load persisted rollout attempts keyed by `attempt_id`, verifying raw patch byte SHA-256 (M09)."""
    if not ledger_path.exists():
        return {}
    resumed: dict[str, RolloutTrajectory] = {}
    for line_no, raw in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        row = json.loads(s)
        aid = str(row.get("attempt_id") or f"{row['task_id']}::iter{row['iteration']}::k{row['rollout_idx']}")
        patch_sha = str(row.get("patch_sha256") or "")
        patch_path_str = str(row.get("patch_artifact_path") or "")
        raw_patch = b""
        if patch_path_str:
            pp = Path(patch_path_str)
            if not pp.is_file() and patch_sha:
                sibling_pp = ledger_path.parent / "patches" / f"{patch_sha}.patch"
                if sibling_pp.is_file():
                    pp = sibling_pp
            if not pp.is_file():
                raise FileNotFoundError(
                    f"Attempt ledger {ledger_path}:{line_no} references missing patch artifact {pp} (M09)"
                )
            raw_patch = pp.read_bytes()
            actual_sha = canonical_patch_bytes_sha256(raw_patch)
            if patch_sha and actual_sha != patch_sha:
                raise ValueError(
                    f"Attempt ledger {ledger_path}:{line_no} patch artifact SHA mismatch: "
                    f"expected {patch_sha}, got {actual_sha} (M09)"
                )
        diff_text = raw_patch.decode("utf-8", errors="replace") if raw_patch else str(row.get("candidate_diff") or "")
        verdict_ev = row.get("verdict_evidence") if isinstance(row.get("verdict_evidence"), Mapping) else {}
        grade = TrajectoryGrade(
            patch_safety_ok=bool(row.get("patch_safety_ok", False)),
            security_test_pass=bool(row.get("security_test_pass", verdict_ev.get("security_test_passed", False))),
            unit_test_pass=bool(row.get("unit_test_pass", verdict_ev.get("unit_test_passed", False))),
            minimal_diff_ok=bool(row.get("minimal_diff_ok", False)),
            changed_lines=int(row.get("changed_lines") or 0),
            passed_all=bool(row.get("passed_all", False)),
            reward=float(row.get("reward", 0.0)),
            failure_reason=str(row.get("failure_reason") or ""),
            outcome_class=str(row.get("outcome_class") or "infra_error"),
            patch_sha256=patch_sha,
            test_patch_applied=row.get("test_patch_applied"),
            verdict_version=str(verdict_ev.get("verdict_version") or ""),
            security_test_count=verdict_ev.get("security_test_count"),
            unit_test_count=verdict_ev.get("unit_test_count"),
            verdict_evidence=dict(verdict_ev),
        )
        resumed[aid] = RolloutTrajectory(
            task_id=str(row["task_id"]),
            iteration=int(row["iteration"]),
            rollout_idx=int(row["rollout_idx"]),
            temperature=float(row["temperature"]),
            seed=int(row["seed"]),
            prompt=str(row.get("prompt") or ""),
            response_trace=str(row.get("response_trace") or ""),
            candidate_diff=diff_text,
            grade=grade,
            messages=tuple(row.get("messages") or ()),
            attempt_id=aid,
            candidate_patch_bytes=raw_patch,
            patch_artifact_path=patch_path_str,
            image_tag=str(row.get("image_tag") or ""),
            image_digest=str(row.get("image_digest") or ""),
            image_platform=str(row.get("image_platform") or ""),
            observed_response_models=tuple(row.get("observed_response_models") or ()),
        )
    return resumed


def load_verified_resumed_rollouts_ledger(
    source_ledger_path: Path,
    *,
    admitted_tasks: Sequence[Mapping[str, Any]],
    dest_ledger_path: Path | None = None,
    expected_iteration: int = 1,
    expected_rollout_k: int | None = None,
    require_complete_coverage: bool = True,
) -> tuple[list[RolloutTrajectory], dict[str, Any]]:
    """Fail-closed loader for `--resume-rollouts-ledger` in `run_execute` (Iteration 1 Phase 2 resume).

    Validates EVERY raw JSONL row BEFORE any deduplication:
      1. Rejects foreign `task_id`s, wrong `iteration`, malformed fields, duplicate `attempt_id`s,
         and duplicate `(task_id, iteration, rollout_idx)` tuples.
      2. Resolves exact raw patch bytes (from `patch_artifact_path`, sibling `patches/<sha>.patch`,
         or inline `candidate_diff`) and verifies canonical SHA-256 integrity.
      3. Requires matching non-empty patch bytes, non-zero 64-hex `patch_sha256`, explicit boolean
         grade flags (never fabricated), and complete execution `verdict_evidence` for every
         `verified_pass` and `verified_candidate_failure` training-label row.
      4. Reconciles complete attempt coverage against `admitted_tasks` (and `0..expected_rollout_k-1`
         when `expected_rollout_k` is supplied) when `require_complete_coverage=True`.
      5. Optionally copies the ledger (and sibling patch artifacts) into `dest_ledger_path` with a
         cryptographic `resumed_rollouts_provenance.json` receipt.
    """
    src = Path(source_ledger_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"--resume-rollouts-ledger file does not exist: {src}")
    raw_ledger_bytes = src.read_bytes()
    src_sha256 = hashlib.sha256(raw_ledger_bytes).hexdigest()

    admitted_ids = {str(t["task_id"]) for t in admitted_tasks}
    if not admitted_ids:
        raise ValueError("--resume-rollouts-ledger requires non-empty admitted_tasks")
    if expected_rollout_k is not None and int(expected_rollout_k) <= 0:
        raise ValueError(f"expected_rollout_k must be > 0, got {expected_rollout_k!r}")

    trajectories: list[RolloutTrajectory] = []
    seen_attempt_ids: set[str] = set()
    seen_attempt_keys: set[tuple[str, int, int]] = set()
    observed_rollouts_by_task: dict[str, set[int]] = {}

    for line_no, raw in enumerate(raw_ledger_bytes.decode("utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        row = json.loads(s)
        if not isinstance(row, Mapping):
            raise ValueError(f"--resume-rollouts-ledger {src}:{line_no}: expected JSON object")

        row_label = f"{src}:{line_no}"
        tid = str(row.get("task_id") or "").strip()
        if not tid:
            raise ValueError(f"{row_label}: missing task_id")
        if tid not in admitted_ids:
            raise ValueError(
                f"--resume-rollouts-ledger {row_label}: task_id {tid!r} is NOT in verified admitted corpus"
            )

        raw_iter = row.get("iteration")
        if type(raw_iter) is not int:
            raise ValueError(f"{row_label}: iteration must be int, got {raw_iter!r}")
        if raw_iter != int(expected_iteration):
            raise ValueError(
                f"--resume-rollouts-ledger {row_label}: row for {tid!r} has iteration != {expected_iteration} (got {raw_iter})"
            )

        raw_k = row.get("rollout_idx")
        if type(raw_k) is not int or raw_k < 0:
            raise ValueError(f"{row_label}: rollout_idx must be non-negative int, got {raw_k!r}")
        if expected_rollout_k is not None and raw_k >= int(expected_rollout_k):
            raise ValueError(
                f"{row_label}: rollout_idx={raw_k} out of expected range [0, {expected_rollout_k})"
            )

        aid = str(row.get("attempt_id") or "").strip() or f"{tid}::iter{raw_iter}::k{raw_k}"
        if aid in seen_attempt_ids:
            raise ValueError(
                f"--resume-rollouts-ledger {row_label}: duplicate attempt_id {aid!r} detected before deduplication"
            )
        attempt_key = (tid, raw_iter, raw_k)
        if attempt_key in seen_attempt_keys:
            raise ValueError(
                f"--resume-rollouts-ledger {row_label}: duplicate attempt tuple {attempt_key!r} detected"
            )
        seen_attempt_ids.add(aid)
        seen_attempt_keys.add(attempt_key)
        observed_rollouts_by_task.setdefault(tid, set()).add(raw_k)

        patch_sha = str(row.get("patch_sha256") or "").strip().lower()
        patch_path_str = str(row.get("patch_artifact_path") or "").strip()
        raw_patch = b""
        if patch_path_str:
            pp = Path(patch_path_str)
            if not pp.is_file() and patch_sha:
                sibling_pp = src.parent / "patches" / f"{patch_sha}.patch"
                if sibling_pp.is_file():
                    pp = sibling_pp
            if not pp.is_file():
                raise FileNotFoundError(
                    f"Attempt ledger {row_label} references missing patch artifact {pp} (M09)"
                )
            raw_patch = pp.read_bytes()
            actual_sha = canonical_patch_bytes_sha256(raw_patch)
            if patch_sha and actual_sha != patch_sha:
                raise ValueError(
                    f"Attempt ledger {row_label} patch artifact SHA mismatch: "
                    f"expected {patch_sha}, got {actual_sha} (M09)"
                )
        elif _is_valid_nonempty_sha256_hex(patch_sha):
            sibling_pp = src.parent / "patches" / f"{patch_sha}.patch"
            if sibling_pp.is_file():
                raw_patch = sibling_pp.read_bytes()
                actual_sha = canonical_patch_bytes_sha256(raw_patch)
                if actual_sha != patch_sha:
                    raise ValueError(
                        f"Attempt ledger {row_label} sibling patch artifact SHA mismatch: "
                        f"expected {patch_sha}, got {actual_sha}"
                    )
            elif isinstance(row.get("candidate_diff"), str) and row["candidate_diff"].strip():
                cand_b = row["candidate_diff"].encode("utf-8")
                if canonical_patch_bytes_sha256(cand_b) == patch_sha:
                    raw_patch = cand_b

        outcome_class = str(row.get("outcome_class") or "infra_error").strip()
        if "passed_all" not in row or type(row["passed_all"]) is not bool:
            raise ValueError(f"{row_label}: passed_all must be strict bool, got {row.get('passed_all')!r}")
        passed_all = row["passed_all"]
        is_training_label = passed_all or outcome_class in ("verified_pass", "verified_candidate_failure")
        for row_bk in ("patch_safety_ok", "security_test_pass", "unit_test_pass", "minimal_diff_ok"):
            if is_training_label:
                if row_bk not in row or type(row[row_bk]) is not bool:
                    raise ValueError(f"{row_label}: {row_bk} must be strict bool, got {row.get(row_bk)!r}")
            elif row_bk in row and type(row[row_bk]) is not bool:
                raise ValueError(f"{row_label}: {row_bk} must be strict bool, got {row[row_bk]!r}")
        patch_safety_ok = row.get("patch_safety_ok") is True
        security_test_pass = row.get("security_test_pass") is True
        unit_test_pass = row.get("unit_test_pass") is True
        minimal_diff_ok = row.get("minimal_diff_ok") is True
        test_patch_applied = row.get("test_patch_applied")
        if is_training_label and "test_patch_applied" in row and type(test_patch_applied) is not bool:
            raise ValueError(f"{row_label}: test_patch_applied must be strict bool, got {test_patch_applied!r}")
        if test_patch_applied is not None and type(test_patch_applied) is not bool:
            raise ValueError(f"{row_label}: test_patch_applied must be strict bool or null, got {test_patch_applied!r}")
        verdict_ev = row.get("verdict_evidence") if isinstance(row.get("verdict_evidence"), Mapping) else {}

        _validate_verified_grade_evidence(
            row_label,
            outcome_class=outcome_class,
            passed_all=passed_all,
            patch_safety_ok=patch_safety_ok,
            security_test_pass=security_test_pass,
            unit_test_pass=unit_test_pass,
            minimal_diff_ok=minimal_diff_ok,
            patch_sha256=patch_sha,
            raw_patch_bytes=raw_patch,
            verdict_evidence=verdict_ev,
            test_patch_applied=test_patch_applied,
            expected_task_id=tid,
        )

        if raw_patch:
            try:
                diff_text = raw_patch.decode("utf-8")
            except UnicodeDecodeError as exc:
                if passed_all or outcome_class in ("verified_pass", "verified_candidate_failure"):
                    raise ValueError(f"{row_label}: patch artifact contains non-UTF-8 bytes: {exc}") from exc
                diff_text = raw_patch.decode("utf-8", errors="replace")
        else:
            diff_text = str(row.get("candidate_diff") or "")

        if "reward" not in row or not _is_valid_finite_number(row["reward"]):
            if passed_all or outcome_class in ("verified_pass", "verified_candidate_failure"):
                raise ValueError(f"{row_label}: missing valid numeric reward, got {row.get('reward')!r}")
            reward_val = 0.0
        else:
            reward_val = float(row["reward"])

        grade = TrajectoryGrade(
            patch_safety_ok=patch_safety_ok,
            security_test_pass=security_test_pass,
            unit_test_pass=unit_test_pass,
            minimal_diff_ok=minimal_diff_ok,
            changed_lines=int(row.get("changed_lines") or 0),
            passed_all=passed_all,
            reward=reward_val,
            failure_reason=str(row.get("failure_reason") or ""),
            outcome_class=outcome_class,
            patch_sha256=patch_sha,
            test_patch_applied=test_patch_applied,
            verdict_version=str(verdict_ev.get("verdict_version") or ""),
            security_test_count=verdict_ev.get("security_test_count"),
            unit_test_count=verdict_ev.get("unit_test_count"),
            verdict_evidence=dict(verdict_ev),
        )
        trajectories.append(
            RolloutTrajectory(
                task_id=tid,
                iteration=raw_iter,
                rollout_idx=raw_k,
                temperature=float(row.get("temperature", 0.0)),
                seed=int(row.get("seed", 0)),
                prompt=str(row.get("prompt") or ""),
                response_trace=str(row.get("response_trace") or ""),
                candidate_diff=diff_text,
                grade=grade,
                messages=tuple(row.get("messages") or ()),
                attempt_id=aid,
                candidate_patch_bytes=raw_patch,
                patch_artifact_path=patch_path_str,
                image_tag=str(row.get("image_tag") or ""),
                image_digest=str(row.get("image_digest") or ""),
                image_platform=str(row.get("image_platform") or ""),
                observed_response_models=tuple(row.get("observed_response_models") or ()),
            )
        )

    if not trajectories:
        raise ValueError(f"--resume-rollouts-ledger contains 0 rollout rows: {src}")

    if require_complete_coverage:
        missing_tasks = sorted(admitted_ids - set(observed_rollouts_by_task.keys()))
        if missing_tasks:
            raise ValueError(
                f"--resume-rollouts-ledger missing rollout coverage for {len(missing_tasks)} admitted task(s): "
                f"{missing_tasks[:10]}"
            )
        if expected_rollout_k is not None:
            expected_ks = set(range(int(expected_rollout_k)))
            incomplete: list[str] = []
            for tid in sorted(admitted_ids):
                missing_ks = sorted(expected_ks - observed_rollouts_by_task.get(tid, set()))
                if missing_ks:
                    incomplete.append(f"{tid}(missing_k={missing_ks})")
            if incomplete:
                raise ValueError(
                    f"--resume-rollouts-ledger has incomplete rollout_k={expected_rollout_k} coverage for "
                    f"{len(incomplete)} task(s): {incomplete[:10]}"
                )

    trajectories.sort(key=lambda t: (t.task_id, t.rollout_idx))

    copied_patch_files = 0
    if dest_ledger_path is not None:
        dst = Path(dest_ledger_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.resolve() != src:
            dst.write_bytes(raw_ledger_bytes)
            dst_patches_dir = dst.parent / "patches"
            for tr in trajectories:
                if tr.candidate_patch_bytes and tr.candidate_patch_bytes.strip():
                    _persist_patch_artifact_bytes(dst_patches_dir, tr.candidate_patch_bytes)
                    copied_patch_files += 1

    provenance: dict[str, Any] = {
        "resumed": True,
        "resumed_from_ledger": str(src),
        "resumed_from_ledger_sha256": src_sha256,
        "expected_iteration": int(expected_iteration),
        "expected_rollout_k": int(expected_rollout_k) if expected_rollout_k is not None else None,
        "require_complete_coverage": bool(require_complete_coverage),
        "admitted_task_count": len(admitted_ids),
        "loaded_attempt_count": len(trajectories),
        "loaded_task_count": len(observed_rollouts_by_task),
        "copied_patch_files": copied_patch_files,
        "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if dest_ledger_path is not None:
        prov_path = Path(dest_ledger_path).parent / "resumed_rollouts_provenance.json"
        prov_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        provenance["provenance_path"] = str(prov_path)
    return trajectories, provenance


def collect_iteration_rollouts(
    tasks: Sequence[Mapping[str, Any]],
    *,
    client: ChatModelClient,
    cfg: RestEMSparkConfig,
    iteration: int,
    rollout_fn: Callable[..., RolloutTrajectory] | None = None,
    ledger_path: Path | None = None,
    grading_scratch_root: Path | None = None,
    resume_from_ledger: bool = False,
) -> list[RolloutTrajectory]:
    """Collect `K` diverse rollouts per task in parallel with an immutable append-only attempts ledger (B02, B05, M09).

    Persists raw patch bytes (content-addressed), verdict evidence, image/platform metadata, and
    observed response model identity for every planned `(task_id, iteration, rollout_idx)`, and
    supports deterministic resume by `attempt_id`.
    """
    temps = list(cfg.temperature_schedule)
    while len(temps) < cfg.rollout_k:
        temps.append(temps[-1])
    temps = temps[: cfg.rollout_k]

    patch_store_dir = (ledger_path.parent / "patches") if ledger_path is not None else None
    resumed_map: dict[str, RolloutTrajectory] = (
        load_resumed_attempts_ledger(ledger_path) if (resume_from_ledger and ledger_path is not None) else {}
    )

    def _record_ledger(entry: Mapping[str, Any]) -> None:
        if ledger_path is None:
            return
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def _build_ledger_row(
        tr: RolloutTrajectory,
        *,
        image_digest: str,
        image_platform: str,
        patch_artifact_path: str,
    ) -> dict[str, Any]:
        aid = tr.attempt_id or f"{tr.task_id}::iter{tr.iteration}::k{tr.rollout_idx}"
        return {
            "attempt_id": aid,
            "task_id": tr.task_id,
            "iteration": tr.iteration,
            "rollout_idx": tr.rollout_idx,
            "temperature": tr.temperature,
            "seed": tr.seed,
            "outcome_class": tr.grade.outcome_class,
            "passed_all": tr.grade.passed_all,
            "patch_safety_ok": tr.grade.patch_safety_ok,
            "security_test_pass": tr.grade.security_test_pass,
            "unit_test_pass": tr.grade.unit_test_pass,
            "minimal_diff_ok": tr.grade.minimal_diff_ok,
            "test_patch_applied": tr.grade.test_patch_applied,
            "reward": tr.grade.reward,
            "failure_reason": tr.grade.failure_reason,
            "patch_sha256": tr.grade.patch_sha256,
            "patch_artifact_path": patch_artifact_path,
            "changed_lines": tr.grade.changed_lines,
            "verdict_evidence": tr.grade.verdict_evidence,
            "image_tag": tr.image_tag,
            "image_digest": image_digest or tr.image_digest,
            "image_platform": image_platform or tr.image_platform,
            "observed_response_models": list(tr.observed_response_models),
            "prompt": tr.prompt,
            "response_trace": tr.response_trace,
            "messages": list(tr.messages),
        }

    all_trajectories: list[RolloutTrajectory] = []
    built_images_completed = 0
    for task in tasks:
        tid = str(task["task_id"])
        prompt = format_rlvr_task_prompt(task)
        safe_tid = re.sub(r"[^a-z0-9_.-]", "_", tid.lower())[:40]
        img_tag = f"fortress-rlvr-task:{safe_tid}-{uuid.uuid4().hex[:8]}"
        built_image = False
        image_digest = ""
        image_platform = ""

        # Check if all planned attempts for this task are already satisfied by resumed ledger
        pending_k: list[tuple[int, float, int, str]] = []
        for k_idx, temp in enumerate(temps):
            r_seed = cfg.seed + iteration * 10_000 + k_idx
            aid = f"{tid}::iter{iteration}::k{k_idx}"
            if aid in resumed_map:
                all_trajectories.append(resumed_map[aid])
            else:
                pending_k.append((k_idx, temp, r_seed, aid))
        if not pending_k:
            continue

        if rollout_fn is None:
            with tempfile.TemporaryDirectory(prefix=f"rlvr_build_{safe_tid}_") as td:
                (Path(td) / "Dockerfile").write_text(str(task["dockerfile"]), encoding="utf-8")
                pv_meta = task.get("prevalidation") if isinstance(task.get("prevalidation"), Mapping) else {}
                req_platform = pv_meta.get("standalone_platform")
                build_cmd = ["docker", "build", "-t", img_tag]
                if isinstance(req_platform, str) and req_platform.strip() and req_platform != "host_default":
                    build_cmd.extend(["--platform", req_platform.strip()])
                build_cmd.append(".")
                try:
                    bproc = subprocess.run(
                        build_cmd,
                        cwd=td,
                        capture_output=True,
                        text=True,
                        timeout=max(cfg.docker_timeout_sec, 300),
                        check=False,
                    )
                    build_rc = bproc.returncode
                    build_err = (bproc.stderr or bproc.stdout).strip()[-400:]
                except Exception as exc:
                    build_rc = 125
                    build_err = f"{type(exc).__name__}: {exc}"

                if build_rc != 0:
                    # M09: Record explicit infra_error attempts for ALL pending K rollouts (never silently continue!)
                    for k_idx, temp, r_seed, aid in pending_k:
                        err_msg = f"docker_image_build_failed_rc_{build_rc}:{build_err[:120]}"
                        tr = RolloutTrajectory(
                            task_id=tid,
                            iteration=iteration,
                            rollout_idx=k_idx,
                            temperature=temp,
                            seed=r_seed,
                            prompt=prompt,
                            response_trace=f"[INFRA_ERROR] {err_msg}",
                            candidate_diff="",
                            grade=score_trajectory_grade(
                                candidate_diff="",
                                candidate_patch_bytes=b"",
                                security_test_pass=False,
                                unit_test_pass=False,
                                max_changed_lines=cfg.max_changed_lines,
                                infra_error=err_msg,
                            ),
                            attempt_id=aid,
                            image_tag=img_tag,
                        )
                        all_trajectories.append(tr)
                        _record_ledger(
                            _build_ledger_row(
                                tr,
                                image_digest="",
                                image_platform=str(req_platform or ""),
                                patch_artifact_path="",
                            )
                        )
                    continue
                built_image = True
                insp = subprocess.run(
                    ["docker", "image", "inspect", "--format", "{{.Id}}|{{.Os}}/{{.Architecture}}", img_tag],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                if insp.returncode == 0 and "|" in insp.stdout:
                    image_digest, image_platform = [x.strip() for x in insp.stdout.strip().split("|", 1)]

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.parallel_rollout_workers)) as pool:
                fut_meta: dict[concurrent.futures.Future[RolloutTrajectory], tuple[int, float, int, str]] = {}
                fn = rollout_fn or collect_docker_rollout_for_task
                fn_sig = inspect.signature(fn)
                accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fn_sig.parameters.values())
                for k_idx, temp, r_seed, aid in pending_k:
                    call_kwargs: dict[str, Any] = {
                        "client": client,
                        "iteration": iteration,
                        "rollout_idx": k_idx,
                        "temperature": temp,
                        "seed": r_seed,
                        "max_turns": cfg.max_agent_turns,
                        "docker_timeout_sec": cfg.docker_timeout_sec,
                        "image_tag": img_tag,
                    }
                    extra_kwargs = {
                        "max_changed_lines": cfg.max_changed_lines,
                        "host_workspace_dir": cfg.host_workspace_dir,
                        "container_workspace_dir": cfg.container_workspace_dir,
                        "grading_scratch_root": grading_scratch_root,
                    }
                    for ek, ev in extra_kwargs.items():
                        if accepts_var_kw or ek in fn_sig.parameters:
                            call_kwargs[ek] = ev
                    fut = pool.submit(fn, task, **call_kwargs)
                    fut_meta[fut] = (k_idx, temp, r_seed, aid)

                for fut in concurrent.futures.as_completed(fut_meta):
                    k_idx, temp, r_seed, aid = fut_meta[fut]
                    try:
                        tr = fut.result()
                    except Exception as exc:
                        err_msg = f"rollout_worker_exception:{type(exc).__name__}:{exc}"
                        tr = RolloutTrajectory(
                            task_id=tid,
                            iteration=iteration,
                            rollout_idx=k_idx,
                            temperature=temp,
                            seed=r_seed,
                            prompt=prompt,
                            response_trace=f"[INFRA_ERROR] {err_msg}",
                            candidate_diff="",
                            grade=score_trajectory_grade(
                                candidate_diff="",
                                candidate_patch_bytes=b"",
                                security_test_pass=False,
                                unit_test_pass=False,
                                max_changed_lines=cfg.max_changed_lines,
                                infra_error=err_msg,
                            ),
                            attempt_id=aid,
                            image_tag=img_tag,
                        )
                    raw_patch = (
                        tr.candidate_patch_bytes
                        if tr.candidate_patch_bytes
                        else (tr.candidate_diff.encode("utf-8", errors="surrogatepass") if tr.candidate_diff else b"")
                    )
                    patch_artifact_path = tr.patch_artifact_path
                    if patch_store_dir is not None and raw_patch and raw_patch.strip():
                        _, patch_artifact_path = _persist_patch_artifact_bytes(patch_store_dir, raw_patch)
                    tr_full = RolloutTrajectory(
                        task_id=tr.task_id,
                        iteration=tr.iteration,
                        rollout_idx=tr.rollout_idx,
                        temperature=tr.temperature,
                        seed=tr.seed,
                        prompt=tr.prompt,
                        response_trace=tr.response_trace,
                        candidate_diff=tr.candidate_diff,
                        grade=tr.grade,
                        messages=tr.messages,
                        attempt_id=tr.attempt_id or aid,
                        candidate_patch_bytes=raw_patch,
                        patch_artifact_path=patch_artifact_path,
                        image_tag=tr.image_tag or img_tag,
                        image_digest=tr.image_digest or image_digest,
                        image_platform=tr.image_platform or image_platform,
                        observed_response_models=tr.observed_response_models,
                    )
                    all_trajectories.append(tr_full)
                    _record_ledger(
                        _build_ledger_row(
                            tr_full,
                            image_digest=image_digest,
                            image_platform=image_platform,
                            patch_artifact_path=patch_artifact_path,
                        )
                    )
        finally:
            if built_image:
                subprocess.run(["docker", "rmi", "-f", img_tag], capture_output=True, check=False)
                built_images_completed += 1
                if (
                    rollout_fn is None
                    and cfg.docker_prune_interval_tasks > 0
                    and (built_images_completed % cfg.docker_prune_interval_tasks == 0)
                ):
                    try:
                        subprocess.run(
                            ["docker", "builder", "prune", "--filter", "until=30m", "-f"],
                            capture_output=True,
                            timeout=30,
                            check=False,
                        )
                    except Exception:
                        pass

    all_trajectories.sort(key=lambda t: (t.task_id, t.rollout_idx))
    return all_trajectories


# ---------------------------------------------------------------------------
# Phase 2: Combined Verified-Pass SFT + Paired DPO + WONM v3 Math & Training
# ---------------------------------------------------------------------------

def compute_combined_sft_dpo_loss_scalar(
    *,
    policy_chosen_logp: float,
    policy_rejected_logp: float,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    sft_chosen_mean_logp: float,
    beta: float = 0.25,
    dpo_kl_scale: float = 0.1,
) -> dict[str, float]:
    """Exact combined loss `L_total = L_SFT + beta * L_DPO` (CPU/NumPy reference + telemetry)."""
    l_sft = -float(sft_chosen_mean_logp)
    margin = float(dpo_kl_scale) * (
        (float(policy_chosen_logp) - float(ref_chosen_logp))
        - (float(policy_rejected_logp) - float(ref_rejected_logp))
    )
    # Numerically stable softplus(-margin) = -log(sigmoid(margin))
    if margin >= 0:
        l_dpo = math.log1p(math.exp(-margin))
    else:
        l_dpo = -margin + math.log1p(math.exp(margin))
    l_total = l_sft + float(beta) * l_dpo
    return {
        "loss_sft": round(l_sft, 8),
        "loss_dpo": round(l_dpo, 8),
        "loss_total": round(l_total, 8),
        "dpo_margin": round(margin, 8),
        "beta": float(beta),
    }


def run_mock_sft_dpo_wonm_step(
    *,
    model: Any,
    projector: WONMv3GradientProjector,
    param_name: str,
    chosen_feat: np.ndarray,
    rejected_feat: np.ndarray,
    ref_weight: np.ndarray,
    beta: float = 0.25,
    dpo_kl_scale: float = 0.1,
    lr: float = 0.05,
    optimizer_kind: str = "sgd",
    weight_decay: float = 0.01,
    apply_post_step_projection: bool = True,
) -> dict[str, Any]:
    """Run one exact combined `L_SFT + beta * L_DPO` gradient step through `WONMv3GradientProjector`.

    Supports both `"sgd"` and `"adamw"` (coordinatewise moment normalization + decoupled weight decay)
    with optional post-step displacement projection (`projector.project_post_step_displacement(model)`),
    verifying exact post-AdamW orthogonality even on non-axis bases.
    """
    params = dict(model.named_parameters())
    param = params[param_name]
    if not getattr(param, "requires_grad", False):
        raise RuntimeError(f"Parameter {param_name!r} is frozen and cannot receive SFT+DPO updates")

    w = np.asarray(param.detach().cpu().numpy() if hasattr(param, "detach") else param.data, dtype=np.float64)
    w_ref = np.asarray(ref_weight, dtype=np.float64)
    x_w = np.asarray(chosen_feat, dtype=np.float64)
    x_l = np.asarray(rejected_feat, dtype=np.float64)

    def _eval_loss(mat: np.ndarray) -> tuple[float, float, float, float, float]:
        s_w = float(np.sum(mat * x_w))
        s_l = float(np.sum(mat * x_l))
        s_w_ref = float(np.sum(w_ref * x_w))
        s_l_ref = float(np.sum(w_ref * x_l))
        sig_sft = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, s_w))))
        l_sft = -math.log(max(sig_sft, 1e-12))
        margin = float(dpo_kl_scale) * ((s_w - s_w_ref) - (s_l - s_l_ref))
        sig_dpo = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, margin))))
        l_dpo = -math.log(max(sig_dpo, 1e-12))
        return l_sft, l_dpo, l_sft + float(beta) * l_dpo, sig_sft, sig_dpo

    l_sft_0, l_dpo_0, l_tot_0, sig_sft, sig_dpo = _eval_loss(w)

    # Exact analytical gradient of L_SFT + beta * L_DPO w.r.t. W:
    #   dL_SFT/dW = -(1 - sigmoid(s_w)) * x_w
    #   dL_DPO/dW = -(1 - sigmoid(margin)) * dpo_kl_scale * (x_w - x_l)
    raw_grad = -(1.0 - sig_sft) * x_w - float(beta) * float(dpo_kl_scale) * (1.0 - sig_dpo) * (x_w - x_l)

    if hasattr(param, "apply_backward_grad") and callable(param.apply_backward_grad):
        proj_grad = np.asarray(param.apply_backward_grad(raw_grad), dtype=np.float64)
        if optimizer_kind == "adamw":
            # Exact step-1 AdamW rule: w <- w * (1 - lr * wd) - lr * g / (|g| + 1e-8)
            w_step = w * (1.0 - float(lr) * float(weight_decay)) - float(lr) * (
                proj_grad / (np.abs(proj_grad) + 1e-8)
            )
        else:
            w_step = w - float(lr) * proj_grad
        param.data = w_step.astype(np.asarray(param.data).dtype, copy=False)
    else:
        import torch

        if param.grad is not None:
            param.grad.zero_()
        loss_proxy = (param * torch.from_numpy(raw_grad).to(device=param.device, dtype=param.dtype)).sum()
        loss_proxy.backward()
        assert param.grad is not None
        proj_grad = param.grad.detach().cpu().numpy().astype(np.float64)
        if optimizer_kind == "adamw":
            opt = torch.optim.AdamW([param], lr=float(lr), weight_decay=float(weight_decay))
            opt.step()
        else:
            with torch.no_grad():
                param.sub_(torch.from_numpy(float(lr) * proj_grad).to(device=param.device, dtype=param.dtype))

    post_step_report: dict[str, Any] | None = None
    if apply_post_step_projection:
        post_step_report = projector.project_post_step_displacement(model)

    w_after = np.asarray(param.detach().cpu().numpy() if hasattr(param, "detach") else param.data, dtype=np.float64)
    l_sft_1, l_dpo_1, l_tot_1, _, _ = _eval_loss(w_after)

    return {
        "loss_sft_before": round(l_sft_0, 8),
        "loss_dpo_before": round(l_dpo_0, 8),
        "loss_total_before": round(l_tot_0, 8),
        "loss_sft_after": round(l_sft_1, 8),
        "loss_dpo_after": round(l_dpo_1, 8),
        "loss_total_after": round(l_tot_1, 8),
        "raw_grad_norm": round(float(np.linalg.norm(raw_grad)), 8),
        "projected_grad_norm": round(float(np.linalg.norm(proj_grad)), 8),
        "optimizer_kind": optimizer_kind,
        "post_step_projection": post_step_report,
    }


# ---------------------------------------------------------------------------
# B06: Role-Structured Assistant-Only Token Masking & Truncation Hygiene
# ---------------------------------------------------------------------------

_TOOL_RESULT_SPAN_RE = re.compile(r"<tool_result\b[^>]*>.*?</tool_result>", re.DOTALL)


def _format_message_turn_body(msg: Mapping[str, Any]) -> str:
    role = str(msg.get("role") or "user").strip().lower()
    content = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []
    parts: list[str] = []
    if content:
        parts.append(content)
    if tool_calls and role == "assistant":
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, Mapping) else {}
            name = fn.get("name") if isinstance(fn, Mapping) else ""
            args = fn.get("arguments") if isinstance(fn, Mapping) else ""
            parts.append(f"<tool_call>{json.dumps({'name': name, 'arguments': args}, sort_keys=True)}</tool_call>")
    return "\n".join(parts)


def _format_message_turn_text(msg: Mapping[str, Any]) -> str:
    role = str(msg.get("role") or "user").strip().lower()
    body = _format_message_turn_body(msg)
    return f"<|im_start|>{role}\n{body}\n<|im_end|>\n"


def _message_has_repair_action(msg: Mapping[str, Any]) -> bool:
    """Return True if an assistant message emits a concrete patch/repair tool call or diff."""
    if str(msg.get("role") or "").strip().lower() != "assistant":
        return False
    for tc in msg.get("tool_calls") or ():
        fn = tc.get("function") if isinstance(tc, Mapping) else {}
        name = str(fn.get("name") or "") if isinstance(fn, Mapping) else ""
        if name in ("apply_patch", "finish"):
            return True
    content = str(msg.get("content") or "")
    return ("```diff" in content) or ("--- a/" in content and "+++ b/" in content)


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    if callable(tokenizer):
        try:
            enc = tokenizer(text, add_special_tokens=False)
            ids = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids", [])
        except TypeError:
            enc = tokenizer(text)
            ids = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids", [])
    elif hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = tokenizer.encode(text)
    else:
        raise TypeError(f"Tokenizer {type(tokenizer).__name__} is neither callable nor provides .encode()")
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _normalize_messages_for_chat_template(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for m in messages:
        row: dict[str, Any] = {
            "role": str(m.get("role") or "user").strip().lower(),
            "content": str(m.get("content") or ""),
        }
        if m.get("tool_call_id") is not None:
            row["tool_call_id"] = str(m["tool_call_id"])
        if m.get("name") is not None:
            row["name"] = str(m["name"])
        tcs = m.get("tool_calls")
        if tcs:
            norm_tcs: list[dict[str, Any]] = []
            for idx, tc in enumerate(tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args if raw_args is not None else {}
                norm_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": str(tc.get("type") or "function"),
                        "function": {
                            "name": str(fn.get("name") or ""),
                            "arguments": parsed_args,
                        },
                    }
                )
            if norm_tcs:
                row["tool_calls"] = norm_tcs
        norm.append(row)
    return norm


def _render_chat_template_ids(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    add_generation_prompt: bool,
    return_rendered_text: bool = False,
    return_source_kind: bool = False,
) -> tuple[Any, ...]:
    """Render messages via authoritative `apply_chat_template(..., tokenize=True, tools=...)` returning `(ids, tools_used, rendered_text[, returned_str])` (B06/B14).

    NEVER returns early by re-encoding `tokenize=False` text when `tokenize=True` produces token IDs:
    the returned `ids` are ALWAYS the authoritative served `tokenize=True` IDs when supported, while
    `tokenize=False` (or strict non-None `decode()`) captures `rendered_text` for schema & B14 checks.
    """
    fn = tokenizer.apply_chat_template
    sig = inspect.signature(fn)
    accepts_tools = (
        "tools" in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )
    tok_tools_used = False
    rendered_text = ""

    # Step 1: Authoritative `tokenize=True` render (captures true served token IDs!).
    base_kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": add_generation_prompt}
    if tools and accepts_tools:
        try:
            res = fn(list(messages), tools=list(tools), **base_kw)
            tok_tools_used = True
        except TypeError:
            res = fn(list(messages), **base_kw)
            tok_tools_used = False
    else:
        res = fn(list(messages), **base_kw)

    if isinstance(res, str):
        rendered_text = res
        ids_out = _encode_no_special(tokenizer, res)
        return (ids_out, tok_tools_used, rendered_text, True) if return_source_kind else (ids_out, tok_tools_used, rendered_text)

    if isinstance(res, Mapping):
        res = res.get("input_ids", [])
    elif hasattr(res, "input_ids"):
        res = res.input_ids
    if hasattr(res, "tolist"):
        res = res.tolist()
    if res and isinstance(res[0], list):
        res = res[0]
    ids_out = [int(x) for x in res]
    tools_used = tok_tools_used

    # Step 2: Capture `rendered_text` via `tokenize=False` (keeping authoritative `ids_out` intact!)
    # or fall back to strict non-None `tokenizer.decode(ids_out)` when `tokenize=False` does not return `str`.
    if return_rendered_text:
        text_kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
        text_tools_used = False
        t_res: Any = None
        if tools and accepts_tools:
            try:
                t_res = fn(list(messages), tools=list(tools), **text_kw)
                text_tools_used = True
            except TypeError:
                t_res = fn(list(messages), **text_kw)
                text_tools_used = False
        else:
            t_res = fn(list(messages), **text_kw)
            text_tools_used = False
        if tools:
            tools_used = bool(tok_tools_used and text_tools_used)
        if isinstance(t_res, str):
            rendered_text = t_res
        elif hasattr(tokenizer, "decode") and callable(tokenizer.decode):
            try:
                decoded = tokenizer.decode(ids_out, skip_special_tokens=False)
                # B14: NEVER coerce `None` to `"None"` via `str(decoded)`! Require an actual non-blank `str`.
                if isinstance(decoded, str) and decoded.strip():
                    rendered_text = decoded
                else:
                    rendered_text = ""
            except Exception:
                rendered_text = ""
    return (ids_out, tools_used, rendered_text, False) if return_source_kind else (ids_out, tools_used, rendered_text)


def _trim_common_prefix_suffix(a: Sequence[Any], b: Sequence[Any]) -> tuple[int, int, int, int]:
    """Return `(prefix_len, len(a)-suffix_len, prefix_len, len(b)-suffix_len)` in O(N) time."""
    na, nb = len(a), len(b)
    min_n = min(na, nb)
    p = 0
    while p < min_n and a[p] == b[p]:
        p += 1
    max_s = min_n - p
    s = 0
    while s < max_s and a[na - 1 - s] == b[nb - 1 - s]:
        s += 1
    return p, na - s, p, nb - s


def _extract_added_text_delta(base_text: str, full_text: str) -> str:
    """Return ONLY text segments inserted/changed in `full_text` relative to `base_text` (excluding unchanged user text)."""
    import difflib

    if not full_text:
        return ""
    if not base_text:
        return full_text
    if base_text == full_text:
        return ""
    p, a_end, _, b_end = _trim_common_prefix_suffix(base_text, full_text)
    if b_end <= p:
        return ""
    if a_end <= p:
        return full_text[p:b_end]
    a_mid = base_text[p:a_end]
    b_mid = full_text[p:b_end]
    chunks = [
        b_mid[j1:j2]
        for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a_mid, b_mid, autojunk=False).get_opcodes()
        if tag in ("insert", "replace")
    ]
    return "\n".join(chunks)


def _extract_decoded_added_token_delta(
    tokenizer: Any,
    base_ids: Sequence[int],
    full_ids: Sequence[int],
) -> str | None:
    """Decode ONLY the authoritative `tokenize=True` token spans added/changed in `full_ids` vs `base_ids` (B06)."""
    import difflib

    if not hasattr(tokenizer, "decode") or not callable(tokenizer.decode):
        return None
    base_list = list(base_ids)
    full_list = list(full_ids)
    if base_list == full_list:
        return ""
    p, a_end, _, b_end = _trim_common_prefix_suffix(base_list, full_list)
    if b_end <= p:
        return ""
    if a_end <= p:
        spans = [full_list[p:b_end]]
    else:
        a_mid = base_list[p:a_end]
        b_mid = full_list[p:b_end]
        spans = [
            b_mid[j1:j2]
            for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(None, a_mid, b_mid, autojunk=False).get_opcodes()
            if tag in ("insert", "replace") and j2 > j1
        ]
    if not spans:
        return ""
    decoded_parts: list[str] = []
    for sp in spans:
        try:
            d = tokenizer.decode(sp, skip_special_tokens=False)
        except Exception:
            return ""
        if not isinstance(d, str):
            return ""
        decoded_parts.append(d)
    return "\n".join(decoded_parts)


def _contains_exact_identifier(text: str, ident: str) -> bool:
    """Return True iff `ident` appears as a complete identifier (never matching `sum_pair2` for `sum_pair`!)."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(ident)}(?![A-Za-z0-9_])", text) is not None


def _rendered_text_has_tool_schema_markers(
    text: str,
    tools: Sequence[Mapping[str, Any]],
) -> bool:
    """Verify rendered template text serialized EVERY supplied tool's exact identifier & declared parameters (B06).

    Uses identifier-boundary matching so `sum_pair2(left2, right2)` NEVER satisfies `sum_pair(left, right)`
    and never accepts a bare generic heading lacking concrete declarations.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    if not tools:
        return True
    checked_any = False
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        checked_any = True
        if not _contains_exact_identifier(text, name):
            return False
        params = fn.get("parameters")
        if isinstance(params, Mapping):
            props = params.get("properties")
            if isinstance(props, Mapping):
                for prop_name in props.keys():
                    prop_str = str(prop_name).strip()
                    if prop_str and not _contains_exact_identifier(text, prop_str):
                        return False
    return checked_any


def _tokenizer_supports_chat_template(tokenizer: Any) -> bool:
    """Detect whether `tokenizer.apply_chat_template` is functional (including Python-native `Qwen4Tokenizer`
    where `tokenizer.chat_template` is `None` because chat/tool rendering lives in `encoding_qwen4.py`).
    """
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return False
    if getattr(tokenizer, "chat_template", None) is not None:
        return True
    if not hasattr(tokenizer, "chat_template"):
        return True
    try:
        probe = apply_fn(
            [{"role": "user", "content": "hi"}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except (ValueError, NotImplementedError, TypeError, AttributeError):
        return False
    if isinstance(probe, str):
        return bool(probe.strip())
    if isinstance(probe, (list, tuple)):
        return len(probe) > 0
    return False


def build_assistant_masked_tokens(
    tokenizer: Any,
    *,
    prompt_text: str = "",
    response_text: str = "",
    messages: Sequence[Mapping[str, Any]] | None = None,
    tools: Sequence[Mapping[str, Any]] | None = WORKSPACE_TOOL_SCHEMAS,
    max_seq_tokens: int = 4096,
) -> dict[str, Any]:
    """Build exact `(input_ids, assistant_mask)` using served chat template & masking ONLY assistant payload tokens (B06).

    Invariants:
      - Uses `tokenizer.apply_chat_template(..., tools=tools)` when supported (and records
        `used_chat_template`, `tools_included`, `span_alignment_verified`, and `rendered_text`).
      - Strictly verifies `full_ids[:len(pre_ids)] == pre_ids`, `post_ids[:len(pre_ids)] == pre_ids`,
        `full_ids[:len(post_ids)] == post_ids`, `empty_post_ids[:len(pre_ids)] == pre_ids`, AND
        tool-schema marker presence in rendered prefix text when `tools` are supplied!
      - `system`, `user`, `tool` observations, assistant headers, AND assistant closing formatting
        delimiters (`<|im_end|>\\n`) ALL have `assistant_mask == 0`.
      - ONLY assistant emitted content / tool-call payload tokens have `assistant_mask == 1`.
      - Tracks exact pre-truncation repair-action span (`repair_action_complete`) so SFT/DPO
        filtering rejects examples whose repair action was truncated past `max_seq_tokens`.
    """
    input_ids: list[int] = []
    assistant_mask: list[int] = []
    used_chat_template = False
    tools_included = False
    span_alignment_verified = True
    rendered_text = ""
    assistant_turn_spans: list[dict[str, Any]] = []

    has_chat_template = _tokenizer_supports_chat_template(tokenizer)

    if messages and has_chat_template:
        norm_msgs = _normalize_messages_for_chat_template(messages)
        full_ids, tools_included, rendered_text = _render_chat_template_ids(
            tokenizer,
            norm_msgs,
            tools=tools,
            add_generation_prompt=False,
            return_rendered_text=True,
        )
        if tools and rendered_text and not _rendered_text_has_tool_schema_markers(rendered_text, tools):
            tools_included = False
        used_chat_template = True
        input_ids = list(full_ids)
        assistant_mask = [0] * len(input_ids)

        want_prefix_text = bool(tools) or bool(rendered_text)
        for idx, msg in enumerate(norm_msgs):
            if msg["role"] != "assistant":
                continue
            pre_ids, pre_tools_ok, pre_text, pre_from_str = _render_chat_template_ids(
                tokenizer,
                norm_msgs[:idx],
                tools=tools,
                add_generation_prompt=True,
                return_rendered_text=want_prefix_text,
                return_source_kind=True,
            )
            post_ids, post_tools_ok, post_text = _render_chat_template_ids(
                tokenizer,
                norm_msgs[: idx + 1],
                tools=tools,
                add_generation_prompt=False,
                return_rendered_text=want_prefix_text,
            )
            empty_post_ids, empty_tools_ok, empty_text = _render_chat_template_ids(
                tokenizer,
                norm_msgs[:idx] + [{"role": "assistant", "content": ""}],
                tools=tools,
                add_generation_prompt=False,
                return_rendered_text=want_prefix_text,
            )
            # B06: Require tools_included=True AND verify against authoritative `tools=None` baseline:
            #  (a) `pre_ids != pre_ids_no_tools` (tools actually changed authoritative `tokenize=True` prefix IDs!)
            #  (b) When `tokenize=True` returned raw token IDs (display `tokenize=False` can differ!), REQUIRE
            #      a working decoder over authoritative added token IDs proving exact tool declarations survived;
            #      if the tokenizer cannot decode authoritative `pre_ids`, fail closed!
            #  (c) ONLY the tool-injected region (excluding user text!) satisfies whole-identifier schema checks!
            if tools:
                tools_included = bool(tools_included and pre_tools_ok and post_tools_ok and empty_tools_ok)
                pre_ids_no_tools, _, pre_text_no_tools = _render_chat_template_ids(
                    tokenizer,
                    norm_msgs[:idx],
                    tools=None,
                    add_generation_prompt=True,
                    return_rendered_text=True,
                )
                if pre_ids == pre_ids_no_tools:
                    tools_included = False
                else:
                    decoded_tok_delta = _extract_decoded_added_token_delta(tokenizer, pre_ids_no_tools, pre_ids)
                    if not pre_from_str:
                        # Authoritative `tokenize=True` returned raw IDs distinct from `tokenize=False` display:
                        # MUST decode authoritative added IDs and verify exact tool declarations (fail closed if undecodable!).
                        if decoded_tok_delta is None or not _rendered_text_has_tool_schema_markers(decoded_tok_delta, tools):
                            tools_included = False
                    elif decoded_tok_delta is not None:
                        if not _rendered_text_has_tool_schema_markers(decoded_tok_delta, tools):
                            tools_included = False
                    if rendered_text:
                        pre_delta_text = _extract_added_text_delta(pre_text_no_tools, pre_text)
                        if not _rendered_text_has_tool_schema_markers(pre_delta_text, tools):
                            tools_included = False
                        if not _rendered_text_has_tool_schema_markers(post_text, tools):
                            tools_included = False
                        if not _rendered_text_has_tool_schema_markers(empty_text, tools):
                            tools_included = False

            # B06: Strictly verify EXACT token-ID prefix identity against `full_ids` BEFORE using
            # `len(pre_ids)` as the assistant loss-mask boundary!
            prefix_aligned = (
                len(pre_ids) <= len(post_ids) <= len(full_ids)
                and full_ids[: len(pre_ids)] == pre_ids
                and post_ids[: len(pre_ids)] == pre_ids
                and full_ids[: len(post_ids)] == post_ids
                and len(empty_post_ids) >= len(pre_ids)
                and empty_post_ids[: len(pre_ids)] == pre_ids
            )
            if not prefix_aligned:
                span_alignment_verified = False
            if rendered_text and pre_text and not rendered_text.startswith(pre_text):
                span_alignment_verified = False

            closing_delims: list[int] = []
            if len(empty_post_ids) >= len(pre_ids) and empty_post_ids[: len(pre_ids)] == pre_ids:
                closing_delims = empty_post_ids[len(pre_ids) :]

            start_pos = len(pre_ids)
            end_pos = len(post_ids)
            # Exclude assistant closing turn formatting delimiters (`<|im_end|>\n`, EOS, etc.) from mask=1!
            if closing_delims and end_pos - start_pos >= len(closing_delims):
                if post_ids[end_pos - len(closing_delims) : end_pos] == closing_delims:
                    end_pos -= len(closing_delims)

            clamped_start = max(0, min(start_pos, len(assistant_mask)))
            clamped_end = max(clamped_start, min(end_pos, len(assistant_mask)))
            # B06: Verify assistant token span aligns identically against full rendered sequence!
            if full_ids[clamped_start:clamped_end] != post_ids[clamped_start:clamped_end]:
                span_alignment_verified = False
            for p in range(clamped_start, clamped_end):
                assistant_mask[p] = 1
            assistant_turn_spans.append(
                {
                    "turn_index": idx,
                    "start_tok": clamped_start,
                    "end_tok": clamped_end,
                    "has_repair_action": _message_has_repair_action(messages[idx]),
                }
            )
    elif messages:
        rendered_parts: list[str] = []
        for idx, msg in enumerate(messages):
            role = str(msg.get("role") or "").strip().lower()
            if role == "assistant":
                # Keep BOTH header (`<|im_start|>assistant\n`) AND closing delimiter (`\n<|im_end|>\n`) masked to 0!
                body_str = _format_message_turn_body(msg)
                rendered_parts.append(f"<|im_start|>assistant\n{body_str}\n<|im_end|>\n")
                header_toks = _encode_no_special(tokenizer, "<|im_start|>assistant\n")
                body_toks = _encode_no_special(tokenizer, body_str)
                footer_toks = _encode_no_special(tokenizer, "\n<|im_end|>\n")
                input_ids.extend(header_toks)
                assistant_mask.extend([0] * len(header_toks))
                span_start = len(input_ids)
                input_ids.extend(body_toks)
                assistant_mask.extend([1] * len(body_toks))
                span_end = len(input_ids)
                input_ids.extend(footer_toks)
                assistant_mask.extend([0] * len(footer_toks))
                assistant_turn_spans.append(
                    {
                        "turn_index": idx,
                        "start_tok": span_start,
                        "end_tok": span_end,
                        "has_repair_action": _message_has_repair_action(msg),
                    }
                )
            else:
                turn_text = _format_message_turn_text(msg)
                rendered_parts.append(turn_text)
                toks = _encode_no_special(tokenizer, turn_text)
                if not toks:
                    continue
                input_ids.extend(toks)
                assistant_mask.extend([0] * len(toks))
        rendered_text = "".join(rendered_parts)
    else:
        rendered_text = prompt_text + "\n" + response_text
        p_toks = _encode_no_special(tokenizer, prompt_text + "\n")
        input_ids.extend(p_toks)
        assistant_mask.extend([0] * len(p_toks))
        pos = 0
        span_idx = 0
        for m in _TOOL_RESULT_SPAN_RE.finditer(response_text):
            if m.start() > pos:
                chunk = response_text[pos : m.start()]
                a_toks = _encode_no_special(tokenizer, chunk)
                s0 = len(input_ids)
                input_ids.extend(a_toks)
                assistant_mask.extend([1] * len(a_toks))
                assistant_turn_spans.append(
                    {
                        "turn_index": span_idx,
                        "start_tok": s0,
                        "end_tok": len(input_ids),
                        "has_repair_action": ("apply_patch" in chunk or "```diff" in chunk or "--- a/" in chunk),
                    }
                )
                span_idx += 1
            t_toks = _encode_no_special(tokenizer, response_text[m.start() : m.end()])
            input_ids.extend(t_toks)
            assistant_mask.extend([0] * len(t_toks))
            pos = m.end()
        if pos < len(response_text):
            chunk = response_text[pos:]
            a_toks = _encode_no_special(tokenizer, chunk)
            s0 = len(input_ids)
            input_ids.extend(a_toks)
            assistant_mask.extend([1] * len(a_toks))
            assistant_turn_spans.append(
                {
                    "turn_index": span_idx,
                    "start_tok": s0,
                    "end_tok": len(input_ids),
                    "has_repair_action": ("apply_patch" in chunk or "```diff" in chunk or "--- a/" in chunk),
                }
            )

    pre_trunc_total_tokens = len(input_ids)
    # Determine the critical repair-action span that MUST survive truncation for SFT fidelity (B06)
    repair_spans = [sp for sp in assistant_turn_spans if sp.get("has_repair_action") and sp["end_tok"] > sp["start_tok"]]
    nonempty_spans = [sp for sp in assistant_turn_spans if sp["end_tok"] > sp["start_tok"]]
    critical_span = repair_spans[-1] if repair_spans else (nonempty_spans[-1] if nonempty_spans else None)
    repair_action_complete = bool(
        critical_span is not None
        and critical_span["end_tok"] <= max_seq_tokens
        and critical_span["end_tok"] > max(1, critical_span["start_tok"])
    )

    was_truncated = len(input_ids) > max_seq_tokens
    if was_truncated:
        input_ids = input_ids[:max_seq_tokens]
        assistant_mask = assistant_mask[:max_seq_tokens]

    # Count tokens that will actually appear as causal next-token targets (positions >= 1)
    effective_assistant_targets = sum(assistant_mask[1:]) if len(assistant_mask) > 1 else 0
    return {
        "input_ids": input_ids,
        "assistant_mask": assistant_mask,
        "assistant_token_count": sum(assistant_mask),
        "effective_assistant_target_count": effective_assistant_targets,
        "masked_non_assistant_token_count": len(assistant_mask) - sum(assistant_mask),
        "total_token_count": len(input_ids),
        "pre_truncation_total_tokens": pre_trunc_total_tokens,
        "was_truncated": was_truncated,
        "repair_action_complete": repair_action_complete,
        "used_chat_template": used_chat_template,
        "tools_included": tools_included,
        "span_alignment_verified": span_alignment_verified,
        "rendered_text": rendered_text,
        "assistant_turn_spans": assistant_turn_spans,
    }


def prepare_masked_sft_example(
    tokenizer: Any,
    example: SFTExample,
    *,
    max_seq_tokens: int = 4096,
    tools: Sequence[Mapping[str, Any]] | None = WORKSPACE_TOOL_SCHEMAS,
    require_served_template: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Tokenize and validate an SFT example, enforcing served template/tools & repair-action survival (B06)."""
    enc = build_assistant_masked_tokens(
        tokenizer,
        prompt_text=example.prompt,
        response_text=example.response,
        messages=example.messages if example.messages else None,
        tools=tools,
        max_seq_tokens=max_seq_tokens,
    )
    if require_served_template and not enc["used_chat_template"]:
        return None, "missing_served_chat_template"
    rt = enc.get("rendered_text")
    if require_served_template and (not isinstance(rt, str) or not rt.strip()):
        return None, "empty_rendered_text"
    if tools and (require_served_template or enc["used_chat_template"]) and not enc["tools_included"]:
        return None, "tools_schema_not_applied"
    if not enc.get("span_alignment_verified", True):
        return None, "assistant_span_alignment_mismatch"
    if enc["effective_assistant_target_count"] == 0:
        return None, "empty_assistant_targets"
    if enc["was_truncated"] and not enc["repair_action_complete"]:
        return None, "repair_action_truncated"
    return enc, "ok"


def _scored_assistant_signature(enc: Mapping[str, Any]) -> tuple[list[int], list[int], list[int]]:
    """Extract `(active_prefix_ids, active_prefix_mask, scored_assistant_target_ids)` up to last scored token (B06)."""
    ids = list(enc["input_ids"])
    mask = list(enc["assistant_mask"])
    scored_positions = [pos for pos in range(1, len(ids)) if mask[pos] == 1]
    if not scored_positions:
        return [], [], []
    last_pos = scored_positions[-1]
    scored_targets = [ids[pos] for pos in scored_positions]
    return ids[: last_pos + 1], mask[: last_pos + 1], scored_targets


def prepare_masked_dpo_pair(
    tokenizer: Any,
    pair: DPOPair,
    *,
    max_seq_tokens: int = 4096,
    tools: Sequence[Mapping[str, Any]] | None = WORKSPACE_TOOL_SCHEMAS,
    require_served_template: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Tokenize and validate a DPO pair requiring served template/tools and divergence on >= 1 scored assistant token BEFORE truncation (B06)."""
    chosen_enc = build_assistant_masked_tokens(
        tokenizer,
        prompt_text=pair.prompt,
        response_text=pair.chosen,
        messages=pair.chosen_messages if pair.chosen_messages else None,
        tools=tools,
        max_seq_tokens=max_seq_tokens,
    )
    rejected_enc = build_assistant_masked_tokens(
        tokenizer,
        prompt_text=pair.prompt,
        response_text=pair.rejected,
        messages=pair.rejected_messages if pair.rejected_messages else None,
        tools=tools,
        max_seq_tokens=max_seq_tokens,
    )
    if require_served_template and (
        not chosen_enc["used_chat_template"] or not rejected_enc["used_chat_template"]
    ):
        return None, "missing_served_chat_template"
    c_rt = chosen_enc.get("rendered_text")
    r_rt = rejected_enc.get("rendered_text")
    if require_served_template and (
        not isinstance(c_rt, str)
        or not c_rt.strip()
        or not isinstance(r_rt, str)
        or not r_rt.strip()
    ):
        return None, "empty_rendered_text"
    if tools and (
        require_served_template
        or chosen_enc["used_chat_template"]
        or rejected_enc["used_chat_template"]
    ):
        if not chosen_enc["tools_included"] or not rejected_enc["tools_included"]:
            return None, "tools_schema_not_applied"
    if not chosen_enc.get("span_alignment_verified", True) or not rejected_enc.get("span_alignment_verified", True):
        return None, "assistant_span_alignment_mismatch"
    if chosen_enc["effective_assistant_target_count"] == 0 or rejected_enc["effective_assistant_target_count"] == 0:
        return None, "empty_assistant_targets"

    c_pref_ids, c_pref_mask, c_asst_targets = _scored_assistant_signature(chosen_enc)
    r_pref_ids, r_pref_mask, r_asst_targets = _scored_assistant_signature(rejected_enc)
    if not c_asst_targets or not r_asst_targets:
        return None, "empty_assistant_targets"

    # B06: Require genuine divergence on >= 1 scored assistant token BEFORE max_seq_tokens truncation!
    if c_asst_targets == r_asst_targets or (c_pref_ids == r_pref_ids and c_pref_mask == r_pref_mask):
        if chosen_enc["was_truncated"] or rejected_enc["was_truncated"]:
            return None, "decision_truncated_identical"
        return None, "no_scored_assistant_divergence"

    return {"chosen": chosen_enc, "rejected": rejected_enc}, "ok"


# ---------------------------------------------------------------------------
# B10: Cross-Iteration WONM v3 Projector State Helper (uses lever_b canonical API)
# ---------------------------------------------------------------------------

def merge_prior_wonm_state_into_projector(
    projector: WONMv3GradientProjector,
    prior_specs: Mapping[str, Mapping[str, Any]],
    *,
    rank_ratio: float | None = None,
    max_rank: int | None = None,
    containment_tol: float = 1e-12,
) -> int:
    """Losslessly merge ALL Iteration t-1 WONM specs (incl. prior-only keys!) into Iteration t projector (B10).

    Never drops prior-only parameters, never silently truncates union rank (fails closed if an
    explicit `max_rank` is infeasible), and verifies `< 1e-12` containment for EVERY prior and
    current retained direction!
    """
    curr_specs_obj = getattr(projector, "_specs", {})
    curr_specs: dict[str, dict[str, Any]] = {}
    for pname, spec in curr_specs_obj.items():
        curr_specs[pname] = {
            "basis": spec.basis,
            "mode": spec.mode,
            "fisher_diag": spec.fisher_diag,
            "anchor_weight": spec.anchor_weight,
        }

    # Pass FULL prior_specs and curr_specs together so prior-only keys are preserved!
    merged_map = merge_anchor_bases(
        prior_specs,
        curr_specs,
        max_rank=max_rank,
        verify_containment=True,
        allow_lossy_truncation=False,
        containment_tol=containment_tol,
    )

    per_key_residuals: dict[str, dict[str, float]] = {}
    registered_count = 0
    for pname, mspec in merged_map.items():
        merged_basis = mspec["basis"]
        res_entry: dict[str, float] = {}
        if pname in prior_specs:
            c_prev = verify_subspace_containment(merged_basis, prior_specs[pname]["basis"], tol=containment_tol)
            if not c_prev["contained"]:
                raise RuntimeError(f"Prior subspace containment failed for {pname!r}: {c_prev}")
            res_entry["prior_containment_residual"] = float(c_prev["containment_residual"])
        if pname in curr_specs:
            c_curr = verify_subspace_containment(merged_basis, curr_specs[pname]["basis"], tol=containment_tol)
            if not c_curr["contained"]:
                raise RuntimeError(f"Current subspace containment failed for {pname!r}: {c_curr}")
            res_entry["current_containment_residual"] = float(c_curr["containment_residual"])
        per_key_residuals[pname] = res_entry

        anchor_w = (
            curr_specs[pname]["anchor_weight"]
            if pname in curr_specs and curr_specs[pname].get("anchor_weight") is not None
            else mspec.get("anchor_weight")
        )
        projector.register_subspace(
            pname,
            basis=merged_basis,
            mode=str(mspec.get("mode", "right")),
            fisher_diag=mspec.get("fisher_diag"),
            anchor_weight=anchor_w,
        )
        registered_count += 1

    try:
        projector._last_merge_report = {
            "prior_key_count": len(prior_specs),
            "current_key_count": len(curr_specs),
            "merged_key_count": registered_count,
            "prior_only_preserved_keys": sorted(set(prior_specs.keys()) - set(curr_specs.keys())),
            "containment_tol": containment_tol,
            "max_containment_residual": max(
                (max(v.values()) for v in per_key_residuals.values() if v),
                default=0.0,
            ),
            "per_key_residuals": per_key_residuals,
        }
    except Exception:
        pass
    return registered_count


def _extract_backbone_and_lm_head(model: Any) -> tuple[Any | None, Any | None]:
    """Unwrap HF / PEFT CausalLM to `(backbone, lm_head)` so hidden states project chunk-by-chunk (B08)."""
    try:
        import torch
    except ImportError:
        return None, None
    inner = model.get_base_model() if hasattr(model, "get_base_model") and callable(model.get_base_model) else model
    backbone = getattr(inner, "model", None)
    # Unwrap multimodal conditional-generation wrapper (`Qwen4ExpModel` -> `Qwen4ExpTextModel`)
    lang_backbone = getattr(backbone, "language_model", None)
    if lang_backbone is not None and isinstance(lang_backbone, torch.nn.Module):
        backbone = lang_backbone
    lm_head = (
        inner.get_output_embeddings()
        if hasattr(inner, "get_output_embeddings") and callable(inner.get_output_embeddings)
        else getattr(inner, "lm_head", None)
    )
    if (
        backbone is not None
        and lm_head is not None
        and isinstance(backbone, torch.nn.Module)
        and callable(lm_head)
    ):
        return backbone, lm_head
    return None, None


def _torch_masked_logprobs(
    model: Any,
    input_ids: Any,
    assistant_mask: Any,
    *,
    compute_ref: bool = True,
    chunk_size: int = 128,
) -> tuple[Any, Any, Any | None]:
    """Compute FP32 `(sum_logp, mean_logp, ref_sum_logp)` via autograd-checkpointed chunked loss (B06, B08, M07).

    - Uses `compute_chunked_token_logprobs(hidden_states=..., lm_head=..., chunk_size=128, use_checkpoint=True)`
      whenever the model exposes a HF backbone + `lm_head`, avoiding full `[B, L, 248320]` FP32 logits!
    - Falls back to checkpointed chunked `logits` on minimal mock models lacking `.model`.
    - Skips reference model forward completely when `compute_ref=False` (SFT-only rows!).
    - Runs reference forward in deterministic `model.eval()` inside `torch.no_grad()` + `disable_adapter()`,
      restoring `model.train()` cleanly in `finally:`.
    """
    import torch

    targets = input_ids[:, 1:]
    target_mask = assistant_mask[:, 1:].to(device=input_ids.device, dtype=torch.float32)
    token_count = target_mask.sum()

    def _run_chunked(use_ckpt: bool) -> Any:
        backbone, lm_head = _extract_backbone_and_lm_head(model)
        if backbone is not None and lm_head is not None:
            try:
                b_out = backbone(input_ids=input_ids, use_cache=False)
            except TypeError:
                b_out = backbone(input_ids=input_ids)
            h_last = getattr(b_out, "last_hidden_state", None)
            if h_last is None and isinstance(b_out, (tuple, list)) and len(b_out) > 0:
                h_last = b_out[0]
            if h_last is not None:
                return compute_chunked_token_logprobs(
                    hidden_states=h_last[:, :-1, :],
                    lm_head=lm_head,
                    target_ids=targets,
                    mask=target_mask,
                    chunk_size=chunk_size,
                    use_checkpoint=use_ckpt,
                )
        out = model(input_ids=input_ids)
        return compute_chunked_token_logprobs(
            logits=out.logits[:, :-1, :],
            target_ids=targets,
            mask=target_mask,
            chunk_size=chunk_size,
            use_checkpoint=use_ckpt,
        )

    if float(token_count.detach().cpu().item()) <= 0.0:
        masked_lp = _run_chunked(use_ckpt=False)
        z = masked_lp.sum() * 0.0
        return z, z, (z.detach() if compute_ref else None)

    masked_lp = _run_chunked(use_ckpt=True)
    assert_finite_tensor(masked_lp, "dpo_policy_logprobs_fp32")
    sum_lp = masked_lp.sum()
    mean_lp = sum_lp / token_count.clamp_min(1.0)

    if not compute_ref:
        return sum_lp, mean_lp, None

    was_training = bool(getattr(model, "training", True))
    try:
        if hasattr(model, "eval"):
            model.eval()
        with torch.no_grad():
            with model.disable_adapter():
                ref_masked_lp = _run_chunked(use_ckpt=False)
                assert_finite_tensor(ref_masked_lp, "dpo_ref_logprobs_fp32")
                ref_sum_lp = ref_masked_lp.sum()
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    return sum_lp, mean_lp, ref_sum_lp


def _torch_completion_logprobs(
    model: Any,
    input_ids: Any,
    prompt_len: int,
) -> tuple[Any, Any, Any]:
    """Backward-compatible wrapper delegating to `_torch_masked_logprobs`."""
    import torch

    mask = torch.zeros_like(input_ids, dtype=torch.long)
    start = max(1, int(prompt_len))
    if start < input_ids.shape[1]:
        mask[:, start:] = 1
    sum_lp, mean_lp, ref_sum_lp = _torch_masked_logprobs(model, input_ids, mask, compute_ref=True)
    assert ref_sum_lp is not None
    return sum_lp, mean_lp, ref_sum_lp


def _measure_phase2_mem_gb(cuda_available: bool, torch_mod: Any | None = None) -> float | None:
    """Measure live memory footprint in decimal GB for per-step Phase 2 progress telemetry."""
    if cuda_available and torch_mod is not None:
        try:
            alloc_b = int(torch_mod.cuda.memory_allocated())
            res_b = int(torch_mod.cuda.memory_reserved())
            return max(alloc_b, res_b) / 1e9
        except Exception:
            pass
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return (float(parts[1]) * 1024.0) / 1e9
        except Exception:
            pass
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if rss > 0.0:
            # macOS reports ru_maxrss in bytes; Linux reports KiB
            rss_bytes = rss if sys.platform == "darwin" else rss * 1024.0
            return rss_bytes / 1e9
    except Exception:
        pass
    return None


def _format_phase2_step_telemetry(
    *,
    iteration: int,
    epoch: int,
    total_epochs: int,
    step: int,
    planned_steps: int,
    step_loss: float,
    step_sft_loss: float | None,
    step_dpo_loss: float | None,
    mem_gb: float | None,
    elapsed_s: float,
) -> str:
    """Format one concise per-optimizer-step Phase 2 progress telemetry line for live docker logs."""
    sft_str = f"{step_sft_loss:.4f}" if step_sft_loss is not None else "na"
    dpo_str = f"{step_dpo_loss:.4f}" if step_dpo_loss is not None else "na"
    mem_str = f"{mem_gb:.2f}" if mem_gb is not None else "na"
    return (
        f"[phase2][iter={iteration}][epoch={epoch}/{total_epochs}]"
        f"[step={step}/{planned_steps}] "
        f"loss={step_loss:.4f} sft={sft_str} dpo={dpo_str} "
        f"mem_gb={mem_str} elapsed_s={elapsed_s:.1f}"
    )


_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _tensor_key_matches_target_module(tensor_key: str, target_module: str) -> bool:
    """Return True if a PEFT LoRA tensor key corresponds to `target_module` (leaf or dotted path)."""
    tm = target_module.strip()
    if not tm:
        return False
    if "." in tm:
        return f".{tm}." in f".{tensor_key}."
    return tm in tensor_key.split(".")


def _validate_lora_tensor_key_inventory(
    tensor_keys: Sequence[str],
    *,
    weight_path: Path,
    target_modules: Sequence[str] | None = None,
) -> None:
    """Verify parsed adapter weight keys contain both `lora_A` and `lora_B` tensors covering declared targets."""
    lora_a_keys = [k for k in tensor_keys if "lora_a" in k.lower()]
    lora_b_keys = [k for k in tensor_keys if "lora_b" in k.lower()]
    if not lora_a_keys or not lora_b_keys:
        raise ValueError(
            f"Warm-start adapter weight archive {weight_path} does not contain valid LoRA tensor pairs "
            f"(found lora_A={len(lora_a_keys)}, lora_B={len(lora_b_keys)}, total_tensors={len(tensor_keys)})"
        )
    # When tensor keys carry module paths (all real PEFT checkpoints), verify every declared target_module
    # has both lora_A and lora_B tensors present in the archive.
    has_module_prefixed_keys = any("." in k for k in lora_a_keys + lora_b_keys)
    if target_modules and has_module_prefixed_keys:
        missing_targets: list[str] = []
        for tm in target_modules:
            has_a = any(_tensor_key_matches_target_module(k, tm) for k in lora_a_keys)
            has_b = any(_tensor_key_matches_target_module(k, tm) for k in lora_b_keys)
            if not (has_a and has_b):
                missing_targets.append(tm)
        if missing_targets:
            raise ValueError(
                f"Warm-start adapter weight archive {weight_path} missing LoRA A/B weights for declared "
                f"target_modules: {missing_targets[:8]}"
            )


def validate_adapter_weights_archive(
    weight_path: Path,
    *,
    target_modules: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Fail-closed pure-Python structural & tensor-inventory parser for LoRA weight archives.

    Validates:
      - `*.safetensors`: exact 8-byte LE uint64 header length, UTF-8 JSON header dict, valid dtypes,
        non-negative integer shapes, exact `end - start == prod(shape) * dtype_bytes`, non-overlapping
        in-bounds byte ranges, non-empty LoRA `lora_A`/`lora_B` tensors, and target-module coverage.
      - `*.bin`: valid PyTorch ZIP archive (`zipfile.ZipFile` + `testzip()` CRC integrity), `data.pkl`,
        non-empty `/data/<id>` tensor storage blobs, safe zero-execution `pickletools.genops` inspection
        confirming PyTorch tensor rebuild ops and `lora_A`/`lora_B` tensor keys.

    Rejects nonempty placeholder bytes, truncated/corrupt files, and non-LoRA tensor archives.
    """
    p = Path(weight_path)
    if not p.is_file():
        raise FileNotFoundError(f"Warm-start adapter weights file does not exist: {p}")
    file_size = p.stat().st_size
    if file_size <= 0:
        raise FileNotFoundError(f"Warm-start adapter weights file is empty: {p}")

    if p.suffix.lower() == ".safetensors":
        if file_size < 10:
            raise ValueError(
                f"Invalid warm-start safetensors archive {p}: file too small ({file_size} bytes)"
            )
        with p.open("rb") as fh:
            hdr_len_raw = fh.read(8)
            if len(hdr_len_raw) != 8:
                raise ValueError(f"Invalid warm-start safetensors archive {p}: truncated length header")
            header_len = struct.unpack("<Q", hdr_len_raw)[0]
            if header_len < 2 or header_len > 100 * 1024 * 1024 or (8 + header_len) > file_size:
                raise ValueError(
                    f"Invalid warm-start safetensors archive {p}: implausible header length "
                    f"{header_len} for file size {file_size}"
                )
            header_bytes = fh.read(header_len)
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt warm-start safetensors JSON header in {p}: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError(f"Corrupt warm-start safetensors header in {p}: expected JSON object")

        payload_size = file_size - 8 - header_len
        tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
        if not tensor_entries:
            raise ValueError(f"Warm-start safetensors archive {p} contains 0 tensors")

        spans: list[tuple[int, int, str]] = []
        total_tensor_bytes = 0
        for tname, tmeta in tensor_entries.items():
            if not isinstance(tname, str) or not tname.strip() or not isinstance(tmeta, dict):
                raise ValueError(f"Malformed tensor entry {tname!r} in safetensors archive {p}")
            dtype = tmeta.get("dtype")
            if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPE_BYTES:
                raise ValueError(f"Unsupported safetensors dtype {dtype!r} for tensor {tname!r} in {p}")
            shape = tmeta.get("shape")
            if (
                not isinstance(shape, list)
                or any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape)
            ):
                raise ValueError(f"Invalid shape {shape!r} for tensor {tname!r} in {p}")
            offsets = tmeta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(isinstance(off, bool) or not isinstance(off, int) for off in offsets)
            ):
                raise ValueError(f"Invalid data_offsets {offsets!r} for tensor {tname!r} in {p}")
            start, end = offsets[0], offsets[1]
            numel = math.prod(shape) if shape else 1
            expected_nbytes = numel * _SAFETENSORS_DTYPE_BYTES[dtype]
            if start < 0 or end < start or end > payload_size or (end - start) != expected_nbytes:
                raise ValueError(
                    f"Corrupt tensor byte range [{start}, {end}) for {tname!r} in {p}: "
                    f"expected {expected_nbytes} bytes within payload_size={payload_size}"
                )
            if ("lora_a" in tname.lower() or "lora_b" in tname.lower()) and expected_nbytes <= 0:
                raise ValueError(f"Empty 0-byte LoRA tensor {tname!r} in {p}")
            spans.append((start, end, tname))
            total_tensor_bytes += expected_nbytes

        spans.sort(key=lambda item: (item[0], item[1]))
        if spans[0][0] != 0:
            raise ValueError(
                f"Corrupt warm-start safetensors archive {p}: first tensor {spans[0][2]!r} "
                f"starts at byte offset {spans[0][0]}, expected 0"
            )
        for idx in range(1, len(spans)):
            if spans[idx][0] < spans[idx - 1][1]:
                raise ValueError(
                    f"Overlapping safetensors data offsets between {spans[idx - 1][2]!r} "
                    f"and {spans[idx][2]!r} in {p}"
                )
            if spans[idx][0] != spans[idx - 1][1]:
                raise ValueError(
                    f"Non-contiguous safetensors data offsets between {spans[idx - 1][2]!r} "
                    f"(end={spans[idx - 1][1]}) and {spans[idx][2]!r} (start={spans[idx][0]}) in {p}"
                )
        max_end_offset = spans[-1][1]
        if (8 + header_len + max_end_offset) != file_size:
            raise ValueError(
                f"Corrupt warm-start safetensors archive {p}: exact file size mismatch "
                f"(8 + header_len({header_len}) + max_end_offset({max_end_offset}) = "
                f"{8 + header_len + max_end_offset} != file_size={file_size}; trailing bytes rejected)"
            )

        tensor_keys = sorted(tensor_entries.keys())
        _validate_lora_tensor_key_inventory(tensor_keys, weight_path=p, target_modules=target_modules)
        return {
            "path": p.name,
            "format": "safetensors",
            "tensor_count": len(tensor_keys),
            "total_tensor_bytes": total_tensor_bytes,
            "tensor_names_sample": tensor_keys[:8],
        }

    if p.suffix.lower() == ".bin":
        if not zipfile.is_zipfile(p):
            raise ValueError(
                f"Invalid warm-start PyTorch weights archive {p}: expected valid ZIP-format PyTorch archive"
            )
        storage_sizes: dict[str, int] = {}
        try:
            with zipfile.ZipFile(p, "r") as zf:
                bad_member = zf.testzip()
                if bad_member is not None:
                    raise ValueError(
                        f"Corrupt warm-start PyTorch weights archive {p}: CRC failure on {bad_member!r}"
                    )
                names = zf.namelist()
                pkl_members = [n for n in names if n == "data.pkl" or n.endswith("/data.pkl")]
                if not pkl_members:
                    raise ValueError(
                        f"Invalid warm-start PyTorch weights archive {p}: missing data.pkl metadata"
                    )
                storage_infos = [
                    info for info in zf.infolist()
                    if ("/data/" in info.filename or info.filename.startswith("data/"))
                    and not info.filename.endswith("/")
                    and info.file_size > 0
                ]
                if not storage_infos:
                    raise ValueError(
                        f"Invalid warm-start PyTorch weights archive {p}: missing non-empty tensor storage blobs"
                    )
                for info in storage_infos:
                    skey = (
                        info.filename.rsplit("/data/", 1)[-1]
                        if "/data/" in info.filename
                        else info.filename[len("data/") :]
                    )
                    storage_sizes[skey] = int(info.file_size)
                pkl_bytes = zf.read(pkl_members[0])
                total_storage_bytes = sum(info.file_size for info in storage_infos)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Corrupt warm-start PyTorch weights archive {p}: {exc}") from exc

        try:
            # First ensure the pickle stream is structurally well-formed
            list(pickletools.genops(pkl_bytes))
        except Exception as exc:
            raise ValueError(f"Corrupt pickle stream in warm-start weights archive {p}: {exc}") from exc

        class _TorchStorageRef:
            __slots__ = ("storage_type", "key", "location", "numel")

            def __init__(self, storage_type: Any, key: str, location: Any, numel: Any) -> None:
                self.storage_type = storage_type
                self.key = key
                self.location = location
                self.numel = numel

        class _TorchTensorRef:
            __slots__ = ("storage", "size")

            def __init__(self, storage: _TorchStorageRef, size: tuple[int, ...]) -> None:
                self.storage = storage
                self.size = size

        def _rebuild_tensor_stub(
            storage: Any, storage_offset: Any, size: Any, stride: Any, *extra: Any
        ) -> _TorchTensorRef:
            _ = (storage_offset, stride, extra)
            if not isinstance(storage, _TorchStorageRef):
                raise ValueError(f"Invalid tensor storage reference in {p}")
            if not isinstance(size, (tuple, list)) or any(
                isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in size
            ):
                raise ValueError(f"Invalid tensor shape {size!r} in {p}")
            return _TorchTensorRef(storage, tuple(size))

        def _rebuild_parameter_stub(data: Any, *extra: Any) -> _TorchTensorRef:
            _ = extra
            if not isinstance(data, _TorchTensorRef):
                raise ValueError(f"Invalid parameter tensor reference in {p}")
            return data

        class _SafeTorchStateDictUnpickler(pickle.Unpickler):
            def persistent_load(self, pid: Any) -> _TorchStorageRef:
                if not isinstance(pid, tuple) or len(pid) < 4 or pid[0] != "storage":
                    raise ValueError(f"Unsupported persistent_id {pid!r} in warm-start PyTorch archive {p}")
                skey = str(pid[2])
                if skey not in storage_sizes or storage_sizes[skey] <= 0:
                    raise ValueError(
                        f"Warm-start PyTorch weights archive {p} references missing or empty storage {skey!r}"
                    )
                return _TorchStorageRef(pid[1], skey, pid[3], pid[4] if len(pid) > 4 else None)

            def find_class(self, module: str, name: str) -> Any:
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch._utils" and name in (
                    "_rebuild_tensor",
                    "_rebuild_tensor_v2",
                    "_rebuild_tensor_v3",
                ):
                    return _rebuild_tensor_stub
                if module == "torch._utils" and name in (
                    "_rebuild_parameter",
                    "_rebuild_parameter_with_state",
                ):
                    return _rebuild_parameter_stub
                if module == "torch" and name == "Size":
                    return tuple
                if module in ("torch", "torch.storage") and (
                    name.endswith("Storage")
                    or name in {
                        "dtype",
                        "float32",
                        "float16",
                        "bfloat16",
                        "float64",
                        "int8",
                        "uint8",
                        "int16",
                        "int32",
                        "int64",
                        "bool",
                    }
                ):
                    return f"{module}.{name}"
                raise ValueError(
                    f"Disallowed pickle global {module}.{name} in warm-start PyTorch weights archive {p}"
                )

        try:
            state_obj = _SafeTorchStateDictUnpickler(io.BytesIO(pkl_bytes)).load()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed safe inspection of PyTorch weights archive {p}: {exc}") from exc

        if not isinstance(state_obj, dict):
            raise ValueError(
                f"Invalid warm-start PyTorch weights archive {p}: expected state_dict mapping, got {type(state_obj).__name__}"
            )
        tensor_keys: list[str] = []
        for k, v in state_obj.items():
            if isinstance(k, str) and isinstance(v, _TorchTensorRef):
                numel = math.prod(v.size) if v.size else 1
                if ("lora_a" in k.lower() or "lora_b" in k.lower()) and numel <= 0:
                    raise ValueError(f"Empty 0-element LoRA tensor {k!r} in {p}")
                tensor_keys.append(k)
        tensor_keys.sort()
        if not tensor_keys:
            raise ValueError(
                f"Invalid warm-start PyTorch weights archive {p}: data.pkl contains no PyTorch tensor entries"
            )
        _validate_lora_tensor_key_inventory(tensor_keys, weight_path=p, target_modules=target_modules)
        return {
            "path": p.name,
            "format": "pytorch_zip",
            "tensor_count": len(tensor_keys),
            "storage_blob_count": len(storage_infos),
            "total_tensor_bytes": total_storage_bytes,
            "tensor_names_sample": tensor_keys[:8],
        }

    raise ValueError(f"Unsupported warm-start adapter weight file format: {p.name}")


def validate_warm_start_adapter_dir(
    adapter_dir: Path,
    *,
    expected_model_id: str,
    expected_model_revision: str | None = None,
    expected_snapshot_path: str | None = None,
    expected_adapter_sha256: str | None = None,
    require_promoted_status: bool = True,
    require_pinned_revision: bool = True,
) -> dict[str, Any]:
    """Fail-closed validation of a prior promoted LoRA adapter directory for strict-iterative warm-start.

    Verifies:
    1. `adapter_dir` exists and is a directory containing valid `adapter_config.json` (valid JSON object,
       LORA `peft_type` if specified, positive int rank `r` if specified, non-empty `target_modules`) and a
       genuinely parseable non-empty LoRA weight archive (`adapter_model.safetensors` or `adapter_model.bin`)
       with verified tensor inventory (rejecting nonempty placeholder bytes).
    2. Positive base-model AND pinned `expected_model_revision` attestation: every present model/revision
       field must match `expected_model_id` / `expected_model_revision`, AND when `expected_model_revision`
       is configured, at least one explicit pinned revision attestation MUST be present (a bare model ID
       with no revision evidence is rejected fail-closed).
    3. Cryptographic digest integrity: `compute_adapter_dir_sha256(adapter_dir)` matches both
       `expected_adapter_sha256` (when provided) and `adapter_manifest.json["adapter_sha256"]`.
    4. When `require_promoted_status=True`, `adapter_manifest.json` MUST exist as a non-empty JSON object
       containing `status == "PROMOTED"`, non-empty `adapter_id`, matching `base_model_id`, and matching
       `adapter_sha256` (missing or empty manifests fail closed).
    """
    root = Path(adapter_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Warm-start init_adapter_dir does not exist or is not a directory: {root}")

    acfg_path = root / "adapter_config.json"
    if not acfg_path.is_file():
        raise FileNotFoundError(f"Warm-start adapter missing adapter_config.json: {acfg_path}")
    try:
        acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt warm-start adapter_config.json at {acfg_path}: {exc}") from exc
    if not isinstance(acfg, dict):
        raise ValueError(f"Corrupt warm-start adapter_config.json at {acfg_path}: expected JSON object")

    raw_peft_type = acfg.get("peft_type")
    if raw_peft_type is not None:
        if not isinstance(raw_peft_type, str) or raw_peft_type.strip().upper() != "LORA":
            raise ValueError(
                f"Unsupported warm-start adapter peft_type={raw_peft_type!r} in {acfg_path}; expected 'LORA'"
            )

    raw_rank = acfg.get("r")
    if raw_rank is not None:
        if isinstance(raw_rank, bool) or not isinstance(raw_rank, int) or raw_rank < 1:
            raise ValueError(f"Invalid warm-start LoRA rank r={raw_rank!r} in {acfg_path}")

    raw_targets = acfg.get("target_modules")
    target_modules: list[str]
    if isinstance(raw_targets, str) and raw_targets.strip():
        target_modules = [raw_targets.strip()]
    elif isinstance(raw_targets, list) and raw_targets and all(
        isinstance(t, str) and t.strip() for t in raw_targets
    ):
        target_modules = [t.strip() for t in raw_targets]
    else:
        raise ValueError(
            f"Warm-start adapter_config.json has missing or invalid target_modules: {raw_targets!r}"
        )

    weight_candidates = [root / "adapter_model.safetensors", root / "adapter_model.bin"]
    valid_weight_files = [p for p in weight_candidates if p.is_file() and p.stat().st_size > 0]
    if not valid_weight_files:
        raise FileNotFoundError(
            f"Warm-start adapter missing non-empty weights (adapter_model.safetensors / adapter_model.bin) in {root}"
        )

    actual_sha = compute_adapter_dir_sha256(root)
    canonical_expected_sha = canonicalize_sha256_hex(
        expected_adapter_sha256,
        field_name="prior_adapter_sha256",
    )
    if canonical_expected_sha is not None and actual_sha != canonical_expected_sha:
        raise ValueError(
            f"Warm-start adapter SHA-256 mismatch for {root}: "
            f"expected {canonical_expected_sha!r}, got {actual_sha!r}"
        )

    # Validate weight archive binary format & real LoRA tensor inventory (reject placeholder bytes!)
    weight_inventories = [
        validate_adapter_weights_archive(wf, target_modules=target_modules)
        for wf in valid_weight_files
    ]

    attested_base_model = False
    attested_model_revision = False
    raw_bm = acfg.get("base_model_name_or_path")
    if raw_bm is not None:
        if not isinstance(raw_bm, str) or not raw_bm.strip() or raw_bm != raw_bm.strip():
            raise ValueError(
                f"Invalid base_model_name_or_path={raw_bm!r} in warm-start {acfg_path}"
            )
        bm_str = raw_bm
        bm_parts = Path(bm_str).parts
        is_hf_cache_path = any(p.lower().startswith("models--") for p in bm_parts) or ("snapshots" in bm_parts)
        if is_hf_cache_path:
            if expected_model_revision and "snapshots" not in bm_parts:
                raise ValueError(
                    f"Warm-start adapter base_model_name_or_path={bm_str!r} is an HF cache path "
                    f"without pinned snapshots/{expected_model_revision!r}"
                )
            _lever_b_recipe.validate_hf_cache_repo_identity(
                expected_model_id,
                bm_str,
                expected_revision=expected_model_revision,
                field_name="adapter_config.base_model_name_or_path",
                error_prefix="Warm-start adapter base model/revision mismatch",
            )
            if expected_model_revision and "snapshots" in bm_parts:
                attested_model_revision = True
        else:
            matches_id = bm_str == expected_model_id
            matches_snap = bool(expected_snapshot_path and bm_str == str(expected_snapshot_path))
            if not matches_id and not matches_snap:
                if Path(bm_str).is_dir() and Path(expected_model_id).is_dir():
                    matches_id = Path(bm_str).resolve() == Path(expected_model_id).resolve()
                if not matches_id and expected_snapshot_path and Path(bm_str).is_dir() and Path(expected_snapshot_path).is_dir():
                    matches_snap = Path(bm_str).resolve() == Path(expected_snapshot_path).resolve()
            if not matches_id and not matches_snap:
                raise ValueError(
                    f"Warm-start adapter base_model_name_or_path mismatch: expected {expected_model_id!r}"
                    + (f" (or snapshot {expected_snapshot_path!r})" if expected_snapshot_path else "")
                    + f", got {bm_str!r}"
                )
            if matches_snap and expected_model_revision and expected_model_revision in Path(bm_str).parts:
                attested_model_revision = True
        attested_base_model = True

    raw_acfg_rev = acfg.get("revision")
    if raw_acfg_rev is not None:
        if not isinstance(raw_acfg_rev, str):
            raise ValueError(f"Invalid revision={raw_acfg_rev!r} in warm-start {acfg_path}")
        if raw_acfg_rev.strip():
            if raw_acfg_rev != raw_acfg_rev.strip():
                raise ValueError(f"Invalid whitespace-padded revision={raw_acfg_rev!r} in warm-start {acfg_path}")
            if expected_model_revision:
                if raw_acfg_rev != expected_model_revision:
                    raise ValueError(
                        f"Warm-start adapter_config.json revision mismatch: "
                        f"expected {expected_model_revision!r}, got {raw_acfg_rev!r}"
                    )
                attested_model_revision = True

    manifest_path = root / "adapter_manifest.json"
    manifest_info: dict[str, Any] | None = None
    if not manifest_path.exists():
        if require_promoted_status:
            raise FileNotFoundError(
                f"Warm-start adapter missing required promoted adapter_manifest.json: {manifest_path}"
            )
    else:
        if not manifest_path.is_file():
            raise ValueError(f"Warm-start adapter_manifest.json is not a regular file: {manifest_path}")
        try:
            manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupt warm-start adapter_manifest.json at {manifest_path}: {exc}") from exc
        if not isinstance(manifest_obj, dict) or not manifest_obj:
            raise ValueError(
                f"Corrupt or empty warm-start adapter_manifest.json at {manifest_path}: expected non-empty JSON object"
            )

        if require_promoted_status:
            if manifest_obj.get("status") != "PROMOTED":
                raise ValueError(
                    f"Warm-start adapter manifest status must be 'PROMOTED', "
                    f"got {manifest_obj.get('status')!r} in {manifest_path}"
                )
            if "promoted" in manifest_obj and manifest_obj["promoted"] is not True:
                raise ValueError(
                    f"Warm-start adapter manifest 'promoted' flag must be True, "
                    f"got {manifest_obj.get('promoted')!r} in {manifest_path}"
                )
            m_aid = manifest_obj.get("adapter_id")
            if not isinstance(m_aid, str) or not m_aid.strip():
                raise ValueError(f"Warm-start adapter_manifest.json missing non-empty adapter_id in {manifest_path}")
            if not manifest_obj.get("base_model_id"):
                raise ValueError(f"Warm-start adapter_manifest.json missing required base_model_id in {manifest_path}")
            if not manifest_obj.get("adapter_sha256"):
                raise ValueError(f"Warm-start adapter_manifest.json missing required adapter_sha256 in {manifest_path}")

        if "base_model_id" in manifest_obj and manifest_obj["base_model_id"] is not None:
            m_base = manifest_obj["base_model_id"]
            if not isinstance(m_base, str) or m_base != expected_model_id:
                raise ValueError(
                    f"Warm-start adapter_manifest.json base_model_id mismatch: "
                    f"expected {expected_model_id!r}, got {m_base!r}"
                )
            attested_base_model = True
        for rev_key in ("base_model_revision", "model_revision"):
            if rev_key in manifest_obj and manifest_obj[rev_key] is not None:
                m_rev = manifest_obj[rev_key]
                if not isinstance(m_rev, str):
                    raise ValueError(f"Invalid {rev_key}={m_rev!r} in {manifest_path}")
                if m_rev.strip():
                    if m_rev != m_rev.strip():
                        raise ValueError(f"Invalid whitespace-padded {rev_key}={m_rev!r} in {manifest_path}")
                    if expected_model_revision:
                        if m_rev != expected_model_revision:
                            raise ValueError(
                                f"Warm-start adapter_manifest.json {rev_key} mismatch: "
                                f"expected {expected_model_revision!r}, got {m_rev!r}"
                            )
                        attested_model_revision = True
        if "adapter_sha256" in manifest_obj and manifest_obj["adapter_sha256"] is not None:
            m_sha = canonicalize_sha256_hex(
                manifest_obj["adapter_sha256"],
                field_name="adapter_manifest.adapter_sha256",
            )
            if m_sha != actual_sha:
                raise ValueError(
                    f"Warm-start adapter_manifest.json SHA-256 mismatch for {root}: "
                    f"manifest has {m_sha!r}, actual dir digest is {actual_sha!r}"
                )
        manifest_info = {
            "adapter_id": manifest_obj.get("adapter_id"),
            "status": manifest_obj.get("status"),
            "promoted": manifest_obj.get("promoted"),
            "base_model_id": manifest_obj.get("base_model_id"),
            "base_model_revision": manifest_obj.get("base_model_revision") or manifest_obj.get("model_revision"),
            "run_id": manifest_obj.get("run_id"),
            "iteration": manifest_obj.get("iteration"),
        }

    if not attested_base_model:
        raise ValueError(
            f"Warm-start adapter {root} lacks base model identity metadata "
            "(missing both adapter_config.json['base_model_name_or_path'] and adapter_manifest.json['base_model_id'])"
        )
    if require_pinned_revision and (
        not isinstance(expected_model_revision, str)
        or not expected_model_revision.strip()
        or expected_model_revision != expected_model_revision.strip()
    ):
        raise ValueError(
            f"Strict warm-start validation for {root} requires a pinned non-empty model_revision "
            f"(got {expected_model_revision!r})"
        )
    if expected_model_revision and not attested_model_revision:
        raise ValueError(
            f"Warm-start adapter {root} lacks pinned model_revision attestation "
            f"(expected {expected_model_revision!r}; bare model_id without revision evidence is rejected)"
        )

    return {
        "adapter_dir": str(root.resolve()),
        "adapter_sha256": actual_sha,
        "target_modules": target_modules,
        "weight_files": [p.name for p in valid_weight_files],
        "weight_inventory": weight_inventories,
        "base_model_name_or_path": raw_bm,
        "attested_model_revision": expected_model_revision if attested_model_revision else None,
        "manifest": manifest_info,
    }


def load_prior_repair_prompts_json(
    prompts_json_path: Path,
    *,
    expected_prior_iteration: int | None = None,
    expected_adapter_sha256: str | None = None,
    expected_run_id: str | None = None,
    require_run_binding: bool = False,
    dual_manifest_path: str | Path | None = None,
    shingle_policy: str = "strict_all",
) -> tuple[list[str], dict[str, Any]]:
    """Fail-closed loader for prior iteration's `verified_repair_calibration_prompts.json`."""
    p = Path(prompts_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"Warm-start prior_repair_prompts_json does not exist: {p}")
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt prior_repair_prompts_json at {p}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid prior_repair_prompts_json at {p}: expected JSON object with 'prompts' list")

    raw_iter = payload.get("iteration")
    if expected_prior_iteration is not None and raw_iter is None:
        raise ValueError(
            f"prior_repair_prompts_json at {p} missing required 'iteration' field "
            f"(expected iteration {expected_prior_iteration})"
        )
    if raw_iter is not None:
        if isinstance(raw_iter, bool) or not isinstance(raw_iter, int) or raw_iter < 1:
            raise ValueError(f"Invalid 'iteration' field in {p}: {raw_iter!r}")
        if expected_prior_iteration is not None and raw_iter != expected_prior_iteration:
            raise ValueError(
                f"prior_repair_prompts_json iteration mismatch in {p}: "
                f"expected iteration {expected_prior_iteration}, got {raw_iter}"
            )

    raw_prompts = payload.get("prompts")
    if not isinstance(raw_prompts, list) or not raw_prompts:
        raise ValueError(f"prior_repair_prompts_json at {p} must contain a non-empty 'prompts' list")
    prompts: list[str] = []
    for idx, item in enumerate(raw_prompts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Malformed prompt at index {idx} in {p}: expected non-empty string, got {item!r}"
            )
        prompts.append(item.strip())

    computed_prompts_sha256 = hashlib.sha256(
        json.dumps(prompts, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    raw_prompts_sha = payload.get("prompts_sha256")
    if require_run_binding and not raw_prompts_sha:
        raise ValueError(f"prior_repair_prompts_json at {p} missing required 'prompts_sha256' binding")
    if raw_prompts_sha is not None:
        canon_psha = canonicalize_sha256_hex(raw_prompts_sha, field_name="prior_repair_prompts.prompts_sha256")
        if canon_psha != computed_prompts_sha256:
            raise ValueError(
                f"prior_repair_prompts_json prompts_sha256 mismatch in {p}: "
                f"declared {canon_psha!r}, actual {computed_prompts_sha256!r}"
            )

    canon_expected_adapter_sha = canonicalize_sha256_hex(
        expected_adapter_sha256,
        field_name="expected_adapter_sha256",
    )
    raw_bound_adapter_sha = payload.get("adapter_sha256")
    if (require_run_binding or canon_expected_adapter_sha is not None) and not raw_bound_adapter_sha:
        raise ValueError(
            f"prior_repair_prompts_json at {p} missing required 'adapter_sha256' binding to prior promoted run"
        )
    canon_bound_adapter_sha: str | None = None
    if raw_bound_adapter_sha is not None:
        canon_bound_adapter_sha = canonicalize_sha256_hex(
            raw_bound_adapter_sha,
            field_name="prior_repair_prompts.adapter_sha256",
        )
        if canon_expected_adapter_sha is not None and canon_bound_adapter_sha != canon_expected_adapter_sha:
            raise ValueError(
                f"prior_repair_prompts_json adapter_sha256 mismatch in {p}: "
                f"expected {canon_expected_adapter_sha!r}, got {canon_bound_adapter_sha!r}"
            )

    raw_bound_run_id = payload.get("run_id")
    if (require_run_binding or expected_run_id is not None) and (
        not isinstance(raw_bound_run_id, str) or not raw_bound_run_id.strip()
    ):
        raise ValueError(
            f"prior_repair_prompts_json at {p} missing required non-empty 'run_id' binding to prior promoted run"
        )
    if raw_bound_run_id is not None:
        if not isinstance(raw_bound_run_id, str) or not raw_bound_run_id.strip():
            raise ValueError(f"Invalid 'run_id' in {p}: {raw_bound_run_id!r}")
        if expected_run_id is not None and raw_bound_run_id.strip() != expected_run_id.strip():
            raise ValueError(
                f"prior_repair_prompts_json run_id mismatch in {p}: "
                f"expected {expected_run_id!r}, got {raw_bound_run_id!r}"
            )

    decontam_receipt: dict[str, Any] | None = None
    if dual_manifest_path and Path(dual_manifest_path).is_file():
        decontam_receipt = scan_rendered_training_inputs_against_manifest(
            rendered_texts=prompts,
            manifest_or_path=dual_manifest_path,
            require_all_benchmarks=True,
            raise_on_violation=True,
            shingle_policy=shingle_policy,
        )

    return prompts, {
        "path": str(p.resolve()),
        "file_sha256": file_sha256,
        "prompts_sha256": computed_prompts_sha256,
        "source_iteration": raw_iter,
        "run_id": raw_bound_run_id.strip() if isinstance(raw_bound_run_id, str) else None,
        "adapter_sha256": canon_bound_adapter_sha,
        "prompt_count": len(prompts),
        "decontamination": decontam_receipt,
    }


def _resolve_summary_artifact_path(raw_path: Any, *, summary_dir: Path, field_name: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Warm-start promotion summary missing non-empty {field_name!r}")
    p = Path(raw_path.strip())
    if not p.is_absolute():
        p = summary_dir / p
    return p.resolve()


def validate_warm_start_promotion_summary(
    summary_path: Path,
    *,
    expected_prior_iteration: int,
    expected_model_id: str,
    expected_model_revision: str | None,
    expected_adapter_dir: Path,
    expected_adapter_sha256: str,
    expected_projector_state_dir: Path | None = None,
    expected_projector_state_sha256: str | None = None,
    expected_projector_sidecar_sha256: str | None = None,
    expected_repair_prompts_path: Path | None = None,
    expected_repair_prompts_sha256: str | None = None,
    expected_repair_prompt_count: int | None = None,
    require_pinned_revision: bool = True,
) -> dict[str, Any]:
    """Fail-closed validation of the prior iteration's `iteration_summary.json` promotion record.

    Cryptographically binds the promoted adapter dir, WONM v3 projector state dir, and replay
    prompts file to the exact same promoted run (`promoted=True`, `promotion_status="PROMOTED"`,
    exact pinned `model_id` and `model_revision`, matching resolved paths, and matching SHA-256 digests).
    """
    sp = Path(summary_path)
    if not sp.is_file():
        raise FileNotFoundError(
            f"Warm-start promotion summary (iteration_summary.json) missing: {sp}"
        )
    try:
        summary = json.loads(sp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt warm-start promotion summary at {sp}: {exc}") from exc
    if not isinstance(summary, dict) or not summary:
        raise ValueError(f"Empty or invalid warm-start promotion summary at {sp}: expected non-empty JSON object")

    if summary.get("promoted") is not True or summary.get("promotion_status") != "PROMOTED":
        raise ValueError(
            f"Warm-start promotion summary at {sp} is not promoted "
            f"(promoted={summary.get('promoted')!r}, promotion_status={summary.get('promotion_status')!r})"
        )

    ret_gate = summary.get("retention_gate")
    if ret_gate is not None:
        if not isinstance(ret_gate, dict) or ret_gate.get("passed") is not True:
            raise ValueError(
                f"Warm-start promotion summary at {sp} has non-passing retention_gate: {ret_gate!r}"
            )

    s_iter = summary.get("iteration")
    if isinstance(s_iter, bool) or not isinstance(s_iter, int) or s_iter < 1 or s_iter != expected_prior_iteration:
        raise ValueError(
            f"Warm-start promotion summary iteration mismatch in {sp}: "
            f"expected {expected_prior_iteration}, got {s_iter!r}"
        )

    s_run_id = summary.get("run_id")
    if not isinstance(s_run_id, str) or not s_run_id.strip():
        raise ValueError(f"Warm-start promotion summary missing required non-empty 'run_id' in {sp}")
    run_id = s_run_id.strip()

    s_model_id = summary.get("model_id")
    if not isinstance(s_model_id, str) or s_model_id != expected_model_id:
        raise ValueError(
            f"Warm-start promotion summary model_id mismatch in {sp}: "
            f"expected {expected_model_id!r}, got {s_model_id!r}"
        )

    s_model_rev = summary.get("model_revision")
    if require_pinned_revision and (
        not isinstance(expected_model_revision, str)
        or not expected_model_revision.strip()
        or expected_model_revision != expected_model_revision.strip()
    ):
        raise ValueError(
            f"Strict warm-start promotion summary validation at {sp} requires a pinned non-empty model_revision "
            f"(got {expected_model_revision!r})"
        )
    if expected_model_revision:
        if not isinstance(s_model_rev, str) or s_model_rev != expected_model_revision:
            raise ValueError(
                f"Warm-start promotion summary model_revision mismatch in {sp}: "
                f"expected {expected_model_revision!r}, got {s_model_rev!r}"
            )
    elif s_model_rev is not None and not isinstance(s_model_rev, str):
        raise ValueError(f"Invalid model_revision in {sp}: {s_model_rev!r}")

    s_adapter_sha = canonicalize_sha256_hex(
        summary.get("adapter_sha256"),
        field_name="iteration_summary.adapter_sha256",
    )
    if s_adapter_sha is None or s_adapter_sha != expected_adapter_sha256:
        raise ValueError(
            f"Warm-start promotion summary adapter_sha256 mismatch in {sp}: "
            f"expected {expected_adapter_sha256!r}, got {s_adapter_sha!r}"
        )

    summary_dir = sp.resolve().parent
    s_adapter_dir = _resolve_summary_artifact_path(
        summary.get("promoted_adapter_dir"),
        summary_dir=summary_dir,
        field_name="promoted_adapter_dir",
    )
    if s_adapter_dir != Path(expected_adapter_dir).resolve():
        raise ValueError(
            f"Warm-start promotion summary promoted_adapter_dir mismatch in {sp}: "
            f"summary binds {str(s_adapter_dir)!r}, CLI supplied {str(Path(expected_adapter_dir).resolve())!r}"
        )

    resolved_proj_sha: str | None = None
    resolved_sidecar_sha: str | None = None
    if expected_projector_state_dir is not None:
        s_proj_dir = _resolve_summary_artifact_path(
            summary.get("projector_state_dir"),
            summary_dir=summary_dir,
            field_name="projector_state_dir",
        )
        if s_proj_dir != Path(expected_projector_state_dir).resolve():
            raise ValueError(
                f"Warm-start promotion summary projector_state_dir mismatch in {sp}: "
                f"summary binds {str(s_proj_dir)!r}, CLI supplied {str(Path(expected_projector_state_dir).resolve())!r}"
            )
        nested_persisted = (
            ((summary.get("training") or {}).get("wonm_v3") or {}).get("persisted_state") or {}
        )
        raw_proj_sha = summary.get("projector_state_sha256") or nested_persisted.get("state_file_sha256")
        resolved_proj_sha = canonicalize_sha256_hex(
            raw_proj_sha,
            field_name="iteration_summary.projector_state_sha256",
        )
        if resolved_proj_sha is None or (
            expected_projector_state_sha256 is not None and resolved_proj_sha != expected_projector_state_sha256
        ):
            raise ValueError(
                f"Warm-start promotion summary projector_state_sha256 mismatch in {sp}: "
                f"expected {expected_projector_state_sha256!r}, got {resolved_proj_sha!r}"
            )
        raw_sidecar_sha = summary.get("projector_sidecar_sha256") or nested_persisted.get("sidecar_sha256")
        resolved_sidecar_sha = canonicalize_sha256_hex(
            raw_sidecar_sha,
            field_name="iteration_summary.projector_sidecar_sha256",
        )
        if resolved_sidecar_sha is None or (
            expected_projector_sidecar_sha256 is not None and resolved_sidecar_sha != expected_projector_sidecar_sha256
        ):
            raise ValueError(
                f"Warm-start promotion summary projector_sidecar_sha256 mismatch in {sp}: "
                f"expected {expected_projector_sidecar_sha256!r}, got {resolved_sidecar_sha!r}"
            )

    resolved_prompts_sha: str | None = None
    if expected_repair_prompts_path is not None:
        s_prompts_path = _resolve_summary_artifact_path(
            summary.get("repair_prompts_path"),
            summary_dir=summary_dir,
            field_name="repair_prompts_path",
        )
        if s_prompts_path != Path(expected_repair_prompts_path).resolve():
            raise ValueError(
                f"Warm-start promotion summary repair_prompts_path mismatch in {sp}: "
                f"summary binds {str(s_prompts_path)!r}, CLI supplied {str(Path(expected_repair_prompts_path).resolve())!r}"
            )
        resolved_prompts_sha = canonicalize_sha256_hex(
            summary.get("repair_prompts_sha256"),
            field_name="iteration_summary.repair_prompts_sha256",
        )
        if resolved_prompts_sha is None or (
            expected_repair_prompts_sha256 is not None and resolved_prompts_sha != expected_repair_prompts_sha256
        ):
            raise ValueError(
                f"Warm-start promotion summary repair_prompts_sha256 mismatch in {sp}: "
                f"expected {expected_repair_prompts_sha256!r}, got {resolved_prompts_sha!r}"
            )
        if expected_repair_prompt_count is not None:
            s_cnt = summary.get("retained_repair_prompt_count")
            if isinstance(s_cnt, bool) or not isinstance(s_cnt, int) or s_cnt != expected_repair_prompt_count:
                raise ValueError(
                    f"Warm-start promotion summary retained_repair_prompt_count mismatch in {sp}: "
                    f"expected {expected_repair_prompt_count}, got {s_cnt!r}"
                )

    return {
        "summary_path": str(sp.resolve()),
        "run_id": run_id,
        "iteration": s_iter,
        "promoted": True,
        "promotion_status": "PROMOTED",
        "model_id": s_model_id,
        "model_revision": s_model_rev,
        "adapter_sha256": s_adapter_sha,
        "projector_state_sha256": resolved_proj_sha,
        "projector_sidecar_sha256": resolved_sidecar_sha,
        "repair_prompts_sha256": resolved_prompts_sha,
    }


def validate_and_load_warm_start_artifacts(
    cfg: RestEMSparkConfig,
    *,
    start_iteration: int = 1,
    init_adapter_dir: Path | None = None,
    prior_projector_state_dir: Path | None = None,
    prior_adapter_sha256: str | None = None,
    prior_repair_prompts_json: Path | None = None,
    prior_promotion_summary_json: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed preflight validator for strict-iterative Iteration 2+ warm-start CLI inputs."""
    if isinstance(start_iteration, bool) or not isinstance(start_iteration, int) or start_iteration < 1:
        raise ValueError(f"--start-iteration must be an integer >= 1, got {start_iteration!r}")

    any_warm_flag = any(
        x is not None
        for x in (
            init_adapter_dir,
            prior_projector_state_dir,
            prior_adapter_sha256,
            prior_repair_prompts_json,
            prior_promotion_summary_json,
        )
    )
    if start_iteration == 1:
        if any_warm_flag:
            raise ValueError(
                "Strict-iterative warm-start flags (--init-adapter-dir / --prior-projector-state-dir / "
                "--prior-adapter-sha256 / --prior-repair-prompts-json / --prior-promotion-summary-json) "
                "require --start-iteration >= 2; refusing to silently ignore warm-start inputs at start_iteration=1."
            )
        return {
            "enabled": False,
            "start_iteration": 1,
            "init_adapter_dir": None,
            "prior_projector_state_dir": None,
            "prior_adapter_sha256": None,
            "prior_repair_prompts": [],
            "prior_promotion_summary_json": None,
            "prior_projector_specs": None,
            "prior_projector_sidecar": None,
            "report": {"enabled": False, "start_iteration": 1},
        }

    # start_iteration >= 2: strict-iterative warm-start is MANDATORY and fail-closed!
    if (
        not isinstance(cfg.model_revision, str)
        or not cfg.model_revision.strip()
        or cfg.model_revision != cfg.model_revision.strip()
    ):
        raise ValueError(
            f"--start-iteration {start_iteration} (strict-iterative warm-start) requires a pinned non-empty "
            f"model_revision (got {cfg.model_revision!r})"
        )
    if init_adapter_dir is None:
        raise ValueError(
            f"--start-iteration {start_iteration} requires --init-adapter-dir pointing to the promoted "
            f"Iteration {start_iteration - 1} LoRA adapter."
        )
    if prior_adapter_sha256 is None or not str(prior_adapter_sha256).strip():
        raise ValueError(
            f"--start-iteration {start_iteration} requires --prior-adapter-sha256 to cryptographically bind "
            "the prior promoted adapter and WONM v3 projector state."
        )
    canonical_prior_sha = canonicalize_sha256_hex(
        prior_adapter_sha256,
        field_name="prior_adapter_sha256",
    )
    assert canonical_prior_sha is not None

    adapter_validation = validate_warm_start_adapter_dir(
        Path(init_adapter_dir),
        expected_model_id=cfg.model_id,
        expected_model_revision=cfg.model_revision,
        expected_snapshot_path=cfg.model_snapshot_path,
        expected_adapter_sha256=canonical_prior_sha,
        require_promoted_status=True,
    )
    resolved_adapter_dir = Path(adapter_validation["adapter_dir"])

    loaded_specs: dict[str, dict[str, Any]] | None = None
    sidecar: dict[str, Any] | None = None
    projector_meta: dict[str, Any] | None = None
    resolved_projector_dir: Path | None = None
    if cfg.wonm_v3.enabled or prior_projector_state_dir is not None:
        if prior_projector_state_dir is None:
            raise ValueError(
                f"--start-iteration {start_iteration} with WONM v3 enabled requires "
                "--prior-projector-state-dir from the prior iteration."
            )
        proj_p = Path(prior_projector_state_dir)
        if not proj_p.exists():
            raise FileNotFoundError(
                f"Warm-start --prior-projector-state-dir does not exist: {proj_p}"
            )
        loaded_specs, sidecar = load_wonm_projector_state(
            proj_p,
            expected_adapter_sha256=canonical_prior_sha,
        )
        if not loaded_specs:
            raise ValueError(
                f"Warm-start WONM v3 projector state contains 0 parameters: {proj_p}"
            )
        meta_dict = sidecar.get("metadata") if isinstance(sidecar.get("metadata"), dict) else {}
        meta_iter = meta_dict.get("iteration")
        if meta_iter is None:
            raise ValueError(
                f"Warm-start WONM v3 projector state missing required metadata.iteration "
                f"(expected {start_iteration - 1}): {proj_p}"
            )
        if isinstance(meta_iter, bool) or not isinstance(meta_iter, int) or meta_iter < 1 or meta_iter != start_iteration - 1:
            raise ValueError(
                f"Warm-start WONM v3 projector state iteration mismatch: "
                f"expected iteration {start_iteration - 1}, got {meta_iter!r}"
            )
        resolved_projector_dir = proj_p.resolve()
        projector_meta = {
            "state_dir": str(resolved_projector_dir),
            "state_file_sha256": sidecar.get("state_file_sha256"),
            "sidecar_sha256": sidecar.get("sidecar_sha256"),
            "parameter_count": len(loaded_specs),
            "source_iteration": meta_iter,
        }

    # Resolve & pre-read promotion summary so run_id is verified consistently across ALL three artifacts!
    eff_summary_path = (
        Path(prior_promotion_summary_json)
        if prior_promotion_summary_json is not None
        else (resolved_adapter_dir.parent / "iteration_summary.json")
    )
    if not eff_summary_path.is_file():
        raise FileNotFoundError(
            f"Warm-start promotion summary (iteration_summary.json) missing: {eff_summary_path}"
        )
    try:
        _summary_peek = json.loads(eff_summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt warm-start promotion summary at {eff_summary_path}: {exc}") from exc
    if not isinstance(_summary_peek, dict) or not _summary_peek:
        raise ValueError(
            f"Empty or invalid warm-start promotion summary at {eff_summary_path}: expected non-empty JSON object"
        )
    expected_run_id = _summary_peek.get("run_id")
    if not isinstance(expected_run_id, str) or not expected_run_id.strip():
        raise ValueError(
            f"Warm-start promotion summary missing required non-empty 'run_id' in {eff_summary_path}"
        )
    expected_run_id = expected_run_id.strip()

    repair_prompts: list[str] = []
    repair_prompts_meta: dict[str, Any] | None = None
    resolved_prompts_path: Path | None = None
    if cfg.wonm_v3.enabled or prior_repair_prompts_json is not None:
        if prior_repair_prompts_json is None:
            raise ValueError(
                f"--start-iteration {start_iteration} with WONM v3 enabled requires "
                "--prior-repair-prompts-json containing verified repair calibration prompts."
            )
        resolved_prompts_path = Path(prior_repair_prompts_json).resolve()
        repair_prompts, repair_prompts_meta = load_prior_repair_prompts_json(
            resolved_prompts_path,
            expected_prior_iteration=start_iteration - 1,
            expected_adapter_sha256=canonical_prior_sha,
            expected_run_id=expected_run_id,
            require_run_binding=True,
            dual_manifest_path=cfg.dual_manifest_path,
            shingle_policy=cfg.decontam_shingle_policy,
        )

    # Full fail-closed promotion summary validation binding adapter, projector, and replay prompts to the same run!
    promotion_summary_validation = validate_warm_start_promotion_summary(
        eff_summary_path,
        expected_prior_iteration=start_iteration - 1,
        expected_model_id=cfg.model_id,
        expected_model_revision=cfg.model_revision,
        expected_adapter_dir=resolved_adapter_dir,
        expected_adapter_sha256=canonical_prior_sha,
        expected_projector_state_dir=resolved_projector_dir,
        expected_projector_state_sha256=(projector_meta or {}).get("state_file_sha256"),
        expected_projector_sidecar_sha256=(projector_meta or {}).get("sidecar_sha256"),
        expected_repair_prompts_path=resolved_prompts_path,
        expected_repair_prompts_sha256=(repair_prompts_meta or {}).get("file_sha256"),
        expected_repair_prompt_count=len(repair_prompts) if resolved_prompts_path is not None else None,
    )

    # Cross-check optional manifest/sidecar run_id & iteration against promotion summary
    manifest_blk = adapter_validation.get("manifest") or {}
    if manifest_blk.get("run_id") is not None and str(manifest_blk["run_id"]).strip() != expected_run_id:
        raise ValueError(
            f"Warm-start adapter_manifest.json run_id mismatch: "
            f"expected {expected_run_id!r}, got {manifest_blk['run_id']!r}"
        )
    if manifest_blk.get("iteration") is not None and manifest_blk["iteration"] != start_iteration - 1:
        raise ValueError(
            f"Warm-start adapter_manifest.json iteration mismatch: "
            f"expected {start_iteration - 1}, got {manifest_blk['iteration']!r}"
        )
    if sidecar is not None:
        sc_run_id = (sidecar.get("metadata") or {}).get("run_id")
        if sc_run_id is not None and str(sc_run_id).strip() != expected_run_id:
            raise ValueError(
                f"Warm-start projector sidecar run_id mismatch: "
                f"expected {expected_run_id!r}, got {sc_run_id!r}"
            )

    report = {
        "enabled": True,
        "mode": "strict-iterative",
        "start_iteration": start_iteration,
        "dpo_reference_policy": "frozen_base_model_via_disable_adapter",
        "promotion_summary": promotion_summary_validation,
        "adapter": adapter_validation,
        "projector_state": projector_meta,
        "repair_prompts": repair_prompts_meta,
    }
    return {
        "enabled": True,
        "start_iteration": start_iteration,
        "init_adapter_dir": resolved_adapter_dir,
        "prior_projector_state_dir": resolved_projector_dir,
        "prior_adapter_sha256": canonical_prior_sha,
        "prior_repair_prompts": repair_prompts,
        "prior_promotion_summary_json": eff_summary_path.resolve(),
        "prior_projector_specs": loaded_specs,
        "prior_projector_sidecar": sidecar,
        "report": report,
    }


def _resolve_served_lora_local_dir(
    container_adapter_path: str,
    live_vllm_snapshot: Mapping[str, Any],
    *,
    host_workspace_dir: str | None = None,
    container_workspace_dir: str | None = None,
) -> Path | None:
    """Resolve a container-side `--lora-modules <alias>=<path>` directory strictly via live Docker mounts.

    Fail-closed contract:
      - ONLY resolves paths backed by an ACTUALLY present Docker mount on `live_vllm_snapshot`
        (longest matching `Destination` prefix).
      - NEVER falls back to an unmounted trainer-local directory (`Path(cpath)`) or to a shadowed
        shorter-prefix parent mount when the matching mount source is missing or inaccessible.
    """
    cpath = container_adapter_path.strip()
    if not cpath or not cpath.startswith("/"):
        return None
    norm_cpath = posixpath.normpath(cpath)

    def _map_host_to_local(host_p: str) -> Path:
        if host_workspace_dir and container_workspace_dir:
            hp_norm = os.path.normpath(host_p)
            h_pref = os.path.normpath(host_workspace_dir)
            c_pref = os.path.normpath(container_workspace_dir)
            if hp_norm == h_pref:
                return Path(c_pref)
            if hp_norm.startswith(h_pref + os.sep):
                return Path(c_pref) / hp_norm[len(h_pref) + 1 :]
        return Path(host_p)

    def _is_accessible_dir(candidate: Path) -> bool:
        try:
            if not candidate.is_dir():
                return False
            os.listdir(candidate)
            return True
        except OSError:
            return False

    # 1. Inspect structured Docker `Mounts` (longest Destination prefix match, authoritative)
    #    Each candidate is `(dst_len, source_priority, src, rel_sub)` where `source_priority=0` for Mounts, `1` for Binds.
    mount_candidates: list[tuple[int, int, str, str]] = []
    structured_dsts: set[str] = set()
    for m in live_vllm_snapshot.get("mounts") or []:
        if not isinstance(m, Mapping):
            continue
        m_type = str(m.get("Type") or "").strip().lower()
        if m_type == "tmpfs":
            continue
        src = str(m.get("Source") or "").strip()
        raw_dst = str(m.get("Destination") or "").strip()
        if not src or not raw_dst or not raw_dst.startswith("/") or not os.path.isabs(src):
            continue
        dst = posixpath.normpath(raw_dst)
        structured_dsts.add(dst)
        if dst == "/":
            mount_candidates.append((1, 0, src, norm_cpath.lstrip("/")))
        elif norm_cpath == dst or norm_cpath.startswith(dst + "/"):
            mount_candidates.append((len(dst), 0, src, norm_cpath[len(dst) :].lstrip("/")))

    # 2. Inspect Docker `HostConfig.Binds` (`src:dst[:mode]`) only for absolute host paths not shadowed by structured Mounts
    for b in live_vllm_snapshot.get("binds") or []:
        b_str = str(b or "").strip()
        parts = b_str.split(":")
        if len(parts) < 2:
            continue
        src = parts[0].strip()
        raw_dst = parts[1].strip()
        if not src or not raw_dst or not raw_dst.startswith("/") or not os.path.isabs(src):
            continue
        dst = posixpath.normpath(raw_dst)
        if dst in structured_dsts:
            continue
        if dst == "/":
            mount_candidates.append((1, 1, src, norm_cpath.lstrip("/")))
        elif norm_cpath == dst or norm_cpath.startswith(dst + "/"):
            mount_candidates.append((len(dst), 1, src, norm_cpath[len(dst) :].lstrip("/")))

    if not mount_candidates:
        return None

    # Only the most-specific (longest Destination prefix) mount actually backs `norm_cpath` inside the container!
    max_dlen = max(item[0] for item in mount_candidates)
    winning_mounts = sorted(
        (item for item in mount_candidates if item[0] == max_dlen),
        key=lambda item: item[1],
    )
    for _dlen, _prio, src, rel_sub in winning_mounts:
        host_resolved = Path(src) / rel_sub if rel_sub else Path(src)
        local_candidate = _map_host_to_local(str(host_resolved))
        if _is_accessible_dir(local_candidate):
            return local_candidate.resolve()
        if local_candidate != host_resolved and _is_accessible_dir(host_resolved):
            return host_resolved.resolve()

    # Fail closed: NEVER fall back to an arbitrary trainer-local `Path(cpath)`!
    return None


def _parse_vllm_lora_module_specs(cmd_tokens: Sequence[str]) -> list[tuple[str, str]]:
    """Extract `(alias, container_path)` specs from vLLM `--lora-modules` command arguments."""
    specs: list[tuple[str, str]] = []

    def _add_spec(raw_spec: str) -> None:
        s = raw_spec.strip()
        if not s:
            return
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
            except Exception:
                return
            if isinstance(obj, dict):
                name = str(obj.get("name") or "").strip()
                path = str(obj.get("path") or "").strip()
                if name and path:
                    specs.append((name, path))
            return
        if "=" in s:
            name, path = s.split("=", 1)
            name, path = name.strip(), path.strip()
            if name and path:
                specs.append((name, path))

    idx = 0
    while idx < len(cmd_tokens):
        tok = str(cmd_tokens[idx])
        if tok == "--lora-modules":
            idx += 1
            while idx < len(cmd_tokens) and not str(cmd_tokens[idx]).startswith("--"):
                _add_spec(str(cmd_tokens[idx]))
                idx += 1
            continue
        if tok.startswith("--lora-modules="):
            _add_spec(tok.split("=", 1)[1])
        idx += 1
    return specs


def _detect_live_vllm_lora_alias(
    live_vllm_snapshot: Mapping[str, Any] | None,
    *,
    prior_adapter_sha256: str | None = None,
    expected_prior_iteration: int | None = None,
    expected_alias: str | None = None,
    host_workspace_dir: str | None = None,
    container_workspace_dir: str | None = None,
    require_exact_digest: bool = True,
) -> str | None:
    """Verify a live vLLM container's `--lora-modules` entry against the EXACT full 64-hex adapter SHA-256.

    Never falls back to prefix/substring matching or iteration-prefix matching when `prior_adapter_sha256`
    is supplied: resolves the mounted adapter directory on disk and compares `compute_adapter_dir_sha256()`
    against the full 64-hex `prior_adapter_sha256`. Returns `None` if the container is not running,
    the mounted directory cannot be verified, or the full digest does not match exactly.
    """
    if not isinstance(live_vllm_snapshot, Mapping) or not live_vllm_snapshot.get("found"):
        return None
    if "running" in live_vllm_snapshot and live_vllm_snapshot.get("running") is not True:
        return None
    cmd_tokens = [str(x) for x in (live_vllm_snapshot.get("cmd") or [])]
    module_specs = _parse_vllm_lora_module_specs(cmd_tokens)
    if not module_specs:
        return None

    canonical_sha = canonicalize_sha256_hex(
        prior_adapter_sha256,
        field_name="prior_adapter_sha256",
    )
    eff_expected_alias = expected_alias.strip() if isinstance(expected_alias, str) and expected_alias.strip() else None

    for alias_name, container_path in module_specs:
        if eff_expected_alias is not None and alias_name != eff_expected_alias:
            continue
        if expected_prior_iteration is not None:
            iter_match = re.match(r"^fortress-sec-iter(\d+)-", alias_name)
            if iter_match and int(iter_match.group(1)) != expected_prior_iteration:
                continue

        if canonical_sha is not None:
            # If alias carries a hex digest suffix, reject any contradictory suffix immediately
            hex_match = re.search(r"-([0-9a-fA-F]{8,64})$", alias_name)
            if hex_match and not canonical_sha.startswith(hex_match.group(1).lower()):
                continue
            local_dir = _resolve_served_lora_local_dir(
                container_path,
                live_vllm_snapshot,
                host_workspace_dir=host_workspace_dir,
                container_workspace_dir=container_workspace_dir,
            )
            if local_dir is None or not local_dir.is_dir():
                if require_exact_digest:
                    continue
                if canonical_sha in alias_name.lower():
                    return alias_name
                continue
            try:
                served_sha = compute_adapter_dir_sha256(local_dir)
            except Exception:
                continue
            if served_sha == canonical_sha:
                return alias_name
            continue

        # Only reachable when no `prior_adapter_sha256` was supplied
        if expected_prior_iteration is not None:
            prefix = f"fortress-sec-iter{expected_prior_iteration}-"
            if alias_name.startswith(prefix):
                return alias_name
    return None


def _compute_repair_prompts_content_sha256(prompts: Sequence[str]) -> str:
    """Compute canonical SHA-256 over normalized non-empty repair replay prompts."""
    normalized = [str(p).strip() for p in prompts if str(p).strip()]
    return hashlib.sha256(
        json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _verify_phase2_output_artifacts(
    *,
    cfg: RestEMSparkConfig,
    train_report: Mapping[str, Any],
    require_projector_state: bool,
) -> dict[str, Any]:
    """Fail-closed verification of newly written Phase-2 adapter and WONM v3 projector artifacts.

    Runs AFTER Phase-2 training / child exit and BEFORE restarting vLLM or marking `PROMOTED`.
    Uses streaming SHA-256 verification (zero torch import, zero numpy array decompression in parent RAM).
    """
    raw_cand_dir = train_report.get("candidate_adapter_dir")
    if not raw_cand_dir or not isinstance(raw_cand_dir, (str, Path)):
        raise ValueError("Phase-2 training report missing required 'candidate_adapter_dir'")
    cand_dir = Path(raw_cand_dir)
    if not cand_dir.is_dir():
        raise FileNotFoundError(
            f"Phase-2 output candidate_adapter_dir does not exist after worker exit: {cand_dir}"
        )

    expected_adapter_sha = canonicalize_sha256_hex(
        train_report.get("adapter_sha256"),
        field_name="train_report.adapter_sha256",
    )
    if expected_adapter_sha is None:
        raise ValueError("Phase-2 training report missing required valid 64-hex 'adapter_sha256'")

    weight_candidates = [cand_dir / "adapter_model.safetensors", cand_dir / "adapter_model.bin"]
    valid_weights = [wf for wf in weight_candidates if wf.is_file() and wf.stat().st_size > 0]
    if not valid_weights:
        raise FileNotFoundError(
            f"Phase-2 output candidate_adapter_dir missing non-empty adapter weights "
            f"(adapter_model.safetensors / adapter_model.bin): {cand_dir}"
        )
    expected_targets = train_report.get("expected_target_modules")
    target_list = (
        [str(t).strip() for t in expected_targets if str(t).strip()]
        if isinstance(expected_targets, (list, tuple)) and expected_targets
        else None
    )
    for wf in valid_weights:
        validate_adapter_weights_archive(wf, target_modules=target_list)

    actual_adapter_sha = compute_adapter_dir_sha256(cand_dir)
    if actual_adapter_sha != expected_adapter_sha:
        raise ValueError(
            f"Phase-2 output adapter SHA-256 mismatch after worker exit for {cand_dir}: "
            f"recorded {expected_adapter_sha!r}, on-disk {actual_adapter_sha!r}"
        )

    persisted_proj = ((train_report.get("wonm_v3") or {}).get("persisted_state") or {})
    raw_proj_dir = train_report.get("projector_state_dir")
    raw_proj_sha = train_report.get("projector_state_sha256") or persisted_proj.get("state_file_sha256")
    raw_sidecar_sha = persisted_proj.get("sidecar_sha256")

    must_verify_projector = bool(
        require_projector_state
        or raw_proj_dir is not None
        or raw_proj_sha is not None
        or raw_sidecar_sha is not None
    )
    verified_proj: dict[str, Any] | None = None
    if must_verify_projector:
        if not raw_proj_dir or not isinstance(raw_proj_dir, (str, Path)):
            raise FileNotFoundError(
                "Phase-2 training report missing required 'projector_state_dir' while WONM v3 is enabled"
            )
        proj_dir = Path(raw_proj_dir)
        if not proj_dir.is_dir():
            raise FileNotFoundError(
                f"Phase-2 output projector_state_dir missing after worker exit: {proj_dir}"
            )
        state_path, sidecar_path = _lever_b_recipe._normalize_wonm_state_paths(proj_dir)
        raw_state_path = train_report.get("projector_state_path") or persisted_proj.get("state_path")
        if raw_state_path:
            declared_state_path = Path(raw_state_path)
            if declared_state_path.resolve() != state_path.resolve():
                raise ValueError(
                    f"Phase-2 output projector_state_path mismatch: report declares {declared_state_path!r}, "
                    f"expected {state_path!r}"
                )
        if not state_path.is_file() or state_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Phase-2 output WONM v3 projector state file missing or empty after worker exit: {state_path}"
            )
        if not sidecar_path.is_file() or sidecar_path.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Phase-2 output WONM v3 projector sidecar JSON missing or empty after worker exit: {sidecar_path}"
            )

        expected_state_sha = canonicalize_sha256_hex(
            raw_proj_sha,
            field_name="train_report.projector_state_sha256",
        )
        if expected_state_sha is None:
            raise ValueError(
                "Phase-2 training report missing required valid 64-hex 'projector_state_sha256'"
            )
        actual_state_sha = _lever_b_recipe._sha256_file_bytes(state_path)
        if actual_state_sha != expected_state_sha:
            raise ValueError(
                f"Phase-2 output projector state SHA-256 mismatch after worker exit for {state_path}: "
                f"recorded {expected_state_sha!r}, on-disk {actual_state_sha!r}"
            )

        try:
            sidecar_obj = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                f"Corrupt Phase-2 output projector sidecar JSON at {sidecar_path}: {exc}"
            ) from exc
        if not isinstance(sidecar_obj, dict) or sidecar_obj.get("format_version") != "wonm_v3_state_v1":
            raise ValueError(
                f"Invalid Phase-2 output projector sidecar format at {sidecar_path}"
            )
        stored_sidecar_sha = canonicalize_sha256_hex(
            sidecar_obj.get("sidecar_sha256"),
            field_name="projector_sidecar.sidecar_sha256",
        )
        sidecar_body = {k: v for k, v in sidecar_obj.items() if k != "sidecar_sha256"}
        computed_sidecar_sha = hashlib.sha256(
            json.dumps(sidecar_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if stored_sidecar_sha is None or stored_sidecar_sha != computed_sidecar_sha:
            raise ValueError(
                f"Phase-2 output projector sidecar self-hash mismatch at {sidecar_path}: "
                f"declared {stored_sidecar_sha!r}, computed {computed_sidecar_sha!r}"
            )
        if raw_sidecar_sha is not None:
            expected_sidecar_sha = canonicalize_sha256_hex(
                raw_sidecar_sha,
                field_name="train_report.wonm_v3.persisted_state.sidecar_sha256",
            )
            if expected_sidecar_sha != computed_sidecar_sha:
                raise ValueError(
                    f"Phase-2 output projector sidecar SHA-256 mismatch after worker exit for {sidecar_path}: "
                    f"recorded {expected_sidecar_sha!r}, on-disk {computed_sidecar_sha!r}"
                )
        if sidecar_obj.get("state_file_sha256") != actual_state_sha:
            raise ValueError(
                f"Phase-2 output projector sidecar state_file_sha256 mismatch at {sidecar_path}: "
                f"sidecar has {sidecar_obj.get('state_file_sha256')!r}, on-disk {actual_state_sha!r}"
            )
        if sidecar_obj.get("adapter_sha256") != actual_adapter_sha:
            raise ValueError(
                f"Phase-2 output projector sidecar adapter_sha256 mismatch at {sidecar_path}: "
                f"sidecar binds {sidecar_obj.get('adapter_sha256')!r}, candidate adapter is {actual_adapter_sha!r}"
            )
        verified_proj = {
            "state_path": str(state_path.resolve()),
            "sidecar_path": str(sidecar_path.resolve()),
            "state_file_sha256": actual_state_sha,
            "sidecar_sha256": computed_sidecar_sha,
        }

    return {
        "verified": True,
        "candidate_adapter_dir": str(cand_dir.resolve()),
        "adapter_sha256": actual_adapter_sha,
        "weight_files": [wf.name for wf in valid_weights],
        "projector_state": verified_proj,
    }


def _parse_wonm_consolidation_scale_cli(raw_value: str) -> float:
    """Validate `--wonm-consolidation-scale` via exact Decimal in (0, 1] BEFORE float conversion.

    Rejects out-of-range decimal strings such as '1.0000000000000001' that IEEE-754 float64
    would otherwise round down to 1.0, as well as underflows like '1e-400', NaN, Inf, and
    whitespace/underscore-formatted literals.
    """
    if not isinstance(raw_value, str):
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: expected decimal string in (0.0, 1.0]"
        )
    stripped = raw_value.strip()
    if not stripped or stripped != raw_value:
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: empty or whitespace-padded value"
        )
    if "_" in stripped:
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: underscores are forbidden"
        )
    try:
        dec = Decimal(stripped)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: not a valid decimal number"
        ) from exc
    if not dec.is_finite():
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: must be a finite decimal number in (0.0, 1.0]"
        )
    if not (Decimal("0") < dec <= Decimal("1")):
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: must be strictly in (0.0, 1.0]"
        )
    as_float = float(dec)
    if not math.isfinite(as_float) or not (0.0 < as_float <= 1.0):
        raise argparse.ArgumentTypeError(
            f"Invalid --wonm-consolidation-scale {raw_value!r}: float64 conversion {as_float!r} outside (0.0, 1.0]"
        )
    return as_float


def configure_experts_implementation_on_model(
    model: Any,
    *,
    experts_implementation: str,
    expert_storage: str,
    torch_module: Any | None = None,
    all_experts_functions: Any | None = None,
) -> dict[str, Any]:
    """Fail-closed MoE experts implementation wiring & full-model readback (`eager` or BF16-only `grouped_mm`).

    Synchronizes `model.config`, `model.config.text_config`, AND every submodule config /
    expert submodule exposing `_experts_implementation` or `experts_implementation`, then
    performs a post-write readback audit across the entire model so the returned receipt
    can NEVER disagree with any top-level or submodule expert config.

    When `experts_implementation == "grouped_mm"`:
      1. Refuses any `expert_storage != "bf16"` and any model containing `Int8FrozenQwen4ExpExperts`.
      2. Verifies `hasattr(torch.nn.functional, "grouped_mm") or hasattr(torch, "_grouped_mm")`.
      3. Verifies `"grouped_mm" in transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS`.
      4. Synchronizes & readback-verifies `model.config`, `text_config`, and every submodule
         expert config (failing closed if no target exists or if any config remains non-`grouped_mm`).

    When `experts_implementation == "eager"`:
      - Actively writes `"eager"` to `model.config`, `text_config`, and every submodule config
        exposing `_experts_implementation` or `experts_implementation`, and readback-verifies
        every target (failing closed if any config remains `"grouped_mm"` or disagrees).
    """
    if not isinstance(experts_implementation, str) or experts_implementation not in VALID_EXPERTS_IMPLEMENTATIONS:
        raise ValueError(
            f"Unsupported experts_implementation={experts_implementation!r}; "
            f"expected one of {VALID_EXPERTS_IMPLEMENTATIONS}"
        )

    torch_api_used: str | None = None
    transformers_registered = False

    if experts_implementation == "grouped_mm":
        # Fail-closed guard 1: strictly BF16 experts only (never Int8FrozenQwen4ExpExperts!)
        if expert_storage != "bf16":
            raise ValueError(
                f"experts_implementation='grouped_mm' requires expert_storage='bf16' "
                f"(got expert_storage={expert_storage!r}); "
                "refusing to apply grouped_mm to non-BF16 / INT8 experts"
            )

        int8_cls = getattr(_lever_b_recipe, "Int8FrozenQwen4ExpExperts", None)
        if hasattr(model, "modules") and callable(model.modules):
            for mod in model.modules():
                if (int8_cls is not None and isinstance(mod, int8_cls)) or "Int8Frozen" in type(mod).__name__:
                    raise RuntimeError(
                        f"experts_implementation='grouped_mm' refused: loaded model contains frozen INT8 experts "
                        f"({type(mod).__name__}); grouped_mm is restricted to BF16 experts only"
                    )

        # Fail-closed guard 2: verify PyTorch grouped_mm operator availability
        torch_mod = torch_module
        if torch_mod is None:
            import torch as torch_mod  # type: ignore[no-redef]
        nn_functional = getattr(getattr(torch_mod, "nn", None), "functional", None)
        has_f_grouped_mm = bool(nn_functional is not None and hasattr(nn_functional, "grouped_mm"))
        has_torch_grouped_mm = bool(hasattr(torch_mod, "_grouped_mm"))
        if not (has_f_grouped_mm or has_torch_grouped_mm):
            raise RuntimeError(
                "experts_implementation='grouped_mm' requested, but neither torch.nn.functional.grouped_mm "
                "nor torch._grouped_mm is available in this PyTorch build; refusing silent eager fallback"
            )
        torch_api_used = (
            "torch.nn.functional.grouped_mm" if has_f_grouped_mm else "torch._grouped_mm"
        )

        # Fail-closed guard 3: verify transformers ALL_EXPERTS_FUNCTIONS registry contains 'grouped_mm'
        experts_registry = all_experts_functions
        if experts_registry is None:
            try:
                from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS as _all_experts_fns
            except Exception as exc:
                raise RuntimeError(
                    "experts_implementation='grouped_mm' requested, but failed to import "
                    f"transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS ({type(exc).__name__}: {exc}); "
                    "refusing silent eager fallback"
                ) from exc
            experts_registry = _all_experts_fns
        try:
            has_grouped_mm_fn = "grouped_mm" in experts_registry
        except TypeError:
            has_grouped_mm_fn = False
        if not has_grouped_mm_fn:
            raise RuntimeError(
                "experts_implementation='grouped_mm' requested, but 'grouped_mm' is missing from "
                "transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS; refusing silent eager fallback"
            )
        transformers_registered = True

    def _has_noncallable_attr(obj: Any, attr_name: str) -> bool:
        try:
            if not hasattr(obj, attr_name):
                return False
            return not callable(getattr(obj, attr_name))
        except Exception:
            return hasattr(obj, attr_name)

    def _iter_model_modules(root_model: Any) -> list[tuple[str, Any]]:
        if hasattr(root_model, "named_modules") and callable(root_model.named_modules):
            out = list(root_model.named_modules())
            if out:
                return out
        if hasattr(root_model, "modules") and callable(root_model.modules):
            mods = list(root_model.modules())
            if mods:
                return [("" if m is root_model else f"mod_{i}", m) for i, m in enumerate(mods)]
        return [("", root_model)]

    # Collect every unique config object (top-level + every submodule + nested text_config/sub_configs)
    # and any module directly exposing `_experts_implementation` / `experts_implementation`.
    targets_by_id: dict[int, dict[str, Any]] = {}
    ordered_ids: list[int] = []

    def _register_target(obj: Any, path_label: str, *, force_private: bool = False) -> None:
        if obj is None:
            return
        oid = id(obj)
        if oid not in targets_by_id:
            targets_by_id[oid] = {
                "obj": obj,
                "labels": [path_label],
                "force_private": bool(force_private),
            }
            ordered_ids.append(oid)
        else:
            if path_label not in targets_by_id[oid]["labels"]:
                targets_by_id[oid]["labels"].append(path_label)
            if force_private:
                targets_by_id[oid]["force_private"] = True

    def _register_config_tree(cfg_obj: Any, base_label: str, *, force_root_private: bool = False) -> None:
        if cfg_obj is None or isinstance(cfg_obj, type):
            return
        queue: collections.deque[tuple[Any, str, bool]] = collections.deque(
            [(cfg_obj, base_label, force_root_private)]
        )
        visited_cfg_ids: set[int] = set()
        while queue:
            cur_cfg, cur_label, cur_force_priv = queue.popleft()
            if cur_cfg is None or isinstance(cur_cfg, type):
                continue
            cid = id(cur_cfg)
            if cid in visited_cfg_ids:
                if cur_force_priv and cid in targets_by_id:
                    targets_by_id[cid]["force_private"] = True
                continue
            visited_cfg_ids.add(cid)
            _register_target(cur_cfg, cur_label, force_private=cur_force_priv)

            tc = getattr(cur_cfg, "text_config", None)
            if tc is not None and not isinstance(tc, type):
                queue.append((tc, f"{cur_label}.text_config", True))

            sub_cfgs = getattr(cur_cfg, "sub_configs", None)
            if isinstance(sub_cfgs, Mapping):
                for sub_key, sub_val in sub_cfgs.items():
                    if not isinstance(sub_key, str) or not sub_key or sub_key == "text_config":
                        continue
                    sc = getattr(cur_cfg, sub_key, None)
                    if sc is None and sub_val is not None and not isinstance(sub_val, type):
                        if (
                            _has_noncallable_attr(sub_val, "_experts_implementation")
                            or _has_noncallable_attr(sub_val, "experts_implementation")
                            or isinstance(getattr(sub_val, "sub_configs", None), Mapping)
                            or getattr(sub_val, "text_config", None) is not None
                        ):
                            sc = sub_val
                    if sc is not None and not isinstance(sc, type):
                        queue.append((sc, f"{cur_label}.{sub_key}", False))

    top_cfg = getattr(model, "config", None)
    if top_cfg is not None:
        _register_config_tree(top_cfg, "config", force_root_private=False)

    int8_cls_check = getattr(_lever_b_recipe, "Int8FrozenQwen4ExpExperts", None)
    for mod_name, mod in _iter_model_modules(model):
        prefix = "model" if not mod_name else f"module.{mod_name}"
        is_int8_mod = (int8_cls_check is not None and isinstance(mod, int8_cls_check)) or (
            "Int8Frozen" in type(mod).__name__
        )
        is_bf16_experts_mod = (not is_int8_mod) and ("experts" in type(mod).__name__.lower())
        mod_cfg = getattr(mod, "config", None)
        if mod_cfg is not None:
            cfg_label = "config" if not mod_name else f"{prefix}.config"
            _register_config_tree(mod_cfg, cfg_label, force_root_private=is_bf16_experts_mod)
        if _has_noncallable_attr(mod, "_experts_implementation") or _has_noncallable_attr(
            mod, "experts_implementation"
        ):
            _register_target(mod, prefix, force_private=False)

    mutated_targets: list[str] = []
    verified_targets: list[str] = []

    def _apply_to_target(entry: dict[str, Any]) -> None:
        obj = entry["obj"]
        primary_label = entry["labels"][0]
        has_priv = _has_noncallable_attr(obj, "_experts_implementation")
        has_pub = _has_noncallable_attr(obj, "experts_implementation")
        force_priv = bool(entry["force_private"])
        if not (has_priv or has_pub or force_priv):
            return

        before_priv = getattr(obj, "_experts_implementation", None) if has_priv else None
        before_pub = getattr(obj, "experts_implementation", None) if has_pub else None
        pub_desc = getattr(type(obj), "experts_implementation", None)
        pub_is_readonly_prop = isinstance(pub_desc, property) and pub_desc.fset is None
        pub_is_writable_prop = isinstance(pub_desc, property) and pub_desc.fset is not None

        try:
            if has_pub and pub_is_writable_prop:
                setattr(obj, "experts_implementation", experts_implementation)
                if (has_priv or force_priv) and getattr(obj, "_experts_implementation", None) != experts_implementation:
                    setattr(obj, "_experts_implementation", experts_implementation)
            else:
                if has_priv or force_priv:
                    setattr(obj, "_experts_implementation", experts_implementation)
                if has_pub and not pub_is_readonly_prop:
                    setattr(obj, "experts_implementation", experts_implementation)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to set experts implementation '{experts_implementation}' on {primary_label} "
                f"({type(exc).__name__}: {exc})"
            ) from exc

        if _has_noncallable_attr(obj, "_experts_implementation"):
            after_priv = getattr(obj, "_experts_implementation", None)
            if after_priv != experts_implementation:
                raise RuntimeError(
                    f"Readback verification failed on {primary_label}._experts_implementation: "
                    f"requested={experts_implementation!r}, actual={after_priv!r}"
                )
            for lbl in entry["labels"]:
                path_attr = f"{lbl}._experts_implementation"
                if path_attr not in verified_targets:
                    verified_targets.append(path_attr)
                if (not has_priv or before_priv != experts_implementation) and path_attr not in mutated_targets:
                    mutated_targets.append(path_attr)

        if _has_noncallable_attr(obj, "experts_implementation"):
            after_pub = getattr(obj, "experts_implementation", None)
            if after_pub != experts_implementation:
                raise RuntimeError(
                    f"Readback verification failed on {primary_label}.experts_implementation: "
                    f"requested={experts_implementation!r}, actual={after_pub!r}"
                )
            for lbl in entry["labels"]:
                path_attr = f"{lbl}.experts_implementation"
                if path_attr not in verified_targets:
                    verified_targets.append(path_attr)
                if (not has_pub or before_pub != experts_implementation) and path_attr not in mutated_targets:
                    mutated_targets.append(path_attr)

    for oid in ordered_ids:
        _apply_to_target(targets_by_id[oid])

    if experts_implementation == "grouped_mm":
        if top_cfg is None:
            raise RuntimeError(
                "experts_implementation='grouped_mm' refused: loaded model has no .config object"
            )
        if not verified_targets:
            raise RuntimeError(
                "experts_implementation='grouped_mm' refused: model.config has no text_config and no "
                "_experts_implementation/experts_implementation attribute; refusing silent no-op"
            )

    # Full post-write readback audit across EVERY collected config/module so ZERO configs can disagree!
    for oid in ordered_ids:
        entry = targets_by_id[oid]
        obj = entry["obj"]
        primary_label = entry["labels"][0]
        for attr_name in ("_experts_implementation", "experts_implementation"):
            if _has_noncallable_attr(obj, attr_name):
                actual_val = getattr(obj, attr_name, None)
                if actual_val != experts_implementation:
                    raise RuntimeError(
                        f"Post-configuration readback mismatch on {primary_label}.{attr_name}: "
                        f"requested={experts_implementation!r}, actual={actual_val!r}; "
                        "refusing receipt that disagrees with loaded model config"
                    )

    if "config.text_config._experts_implementation" in verified_targets:
        primary_target: str | None = "config.text_config._experts_implementation"
    elif "config._experts_implementation" in verified_targets:
        primary_target = "config._experts_implementation"
    elif verified_targets:
        primary_target = verified_targets[0]
    else:
        primary_target = None

    report: dict[str, Any] = {
        "requested": experts_implementation,
        "applied": experts_implementation,
        "expert_storage": expert_storage,
        "config_mutated": bool(mutated_targets),
        "config_target": primary_target,
        "verified_config_targets": sorted(verified_targets),
        "mutated_config_targets": sorted(mutated_targets),
        "verified_count": len(verified_targets),
        "all_configs_verified": True,
    }
    if experts_implementation == "grouped_mm":
        report["torch_grouped_mm_api"] = torch_api_used
        report["transformers_registered"] = transformers_registered
    return report


def train_sft_dpo_wonm_iteration_on_spark(
    *,
    cfg: RestEMSparkConfig,
    iteration: int,
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPair],
    init_adapter_dir: Path | None = None,
    prior_projector_state_dir: Path | None = None,
    prior_adapter_sha256: str | None = None,
    prior_repair_prompts: Sequence[str] | None = None,
    prior_promotion_summary_json: Path | None = None,
    validated_warm_start: Mapping[str, Any] | None = None,
    expected_prior_projector_state_sha256: str | None = None,
    expected_prior_projector_sidecar_sha256: str | None = None,
    expected_prior_repair_prompts_sha256: str | None = None,
    max_steps: int | None = None,
    iter_dir: Path | None = None,
    adapter_id: str | None = None,
    allow_cpu_execute: bool = False,
) -> dict[str, Any]:
    """Memory-clean QLoRA-NF4/BF16 LoRA + GDN/MoE Router-Freeze + Iterative WONM v3 SFT+DPO training on Spark.

    Strict-Iterative Multi-Round Semantics (Iteration >= 2):
      - Loads Iteration (t-1)'s promoted LoRA weights onto the frozen base model via
        `PeftModel.from_pretrained(..., is_trainable=True)` WITHOUT merging into base weights, preserving
        pure-BF16 base weights and `mmap_disk` Engram/PLE tables at zero extra VRAM overhead. Refuses
        fail-closed (never falls back to fresh `get_peft_model` initialization) if the adapter is missing
        or altered after preflight.
      - DPO Reference Policy (`dpo_reference_policy = "frozen_base_model_via_disable_adapter"`):
        `_torch_masked_logprobs(..., compute_ref=True)` disables the active LoRA adapter in `eval()` +
        `torch.no_grad()` to compute exact frozen base-model logprobs `log pi_base(y | x)`. This anchors
        multi-round KL regularization directly to `pi_base`, prevents cumulative KL drift across rounds,
        avoids second-adapter PEFT save/audit pollution, and incurs zero extra memory overhead on Spark GB10.
      - WONM v3 Multi-Round Subspace Preservation: loads Iteration (t-1)'s persisted orthonormal protected
        subspace AT MOST ONCE (reusing preflight-validated state directly at consumption to avoid holding
        two decoded copies in unified memory), calibrates Iteration t anchors on general prompts +
        Iteration (t-1)'s verified repair replay prompts, losslessly merges prior subspaces via
        `merge_prior_wonm_state_into_projector` (`< 1e-12` containment residual), and aborts fail-closed
        if prior subspace merge fails (never silently finishing with `prior_state_loaded=False`).

    Closes B05, B06, B07, B08, B10, B14, M02, M05, M06, M07, M08.
    """
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps!r}")

    # B10: Fail closed on Iteration >= 2 BEFORE importing torch/peft if prior adapter, WONM state,
    # or retained Iteration t-1 verified repair prompts are missing, corrupt, or mismatched!
    warm_start_adapter_validation: dict[str, Any] | None = None
    preloaded_prior_specs: dict[str, dict[str, Any]] | None = None
    preloaded_prior_sidecar: dict[str, Any] | None = None

    def _obtain_prior_projector_once(
        proj_dir: Path,
        *,
        expected_sha: str,
        expected_iter: int | None,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if (
            isinstance(validated_warm_start, Mapping)
            and validated_warm_start.get("prior_projector_specs")
            and validated_warm_start.get("prior_projector_sidecar")
            and validated_warm_start.get("prior_projector_state_dir") is not None
            and Path(validated_warm_start["prior_projector_state_dir"]).resolve() == Path(proj_dir).resolve()
            and validated_warm_start.get("prior_adapter_sha256") == expected_sha
        ):
            specs = validated_warm_start["prior_projector_specs"]
            sidecar = validated_warm_start["prior_projector_sidecar"]
        else:
            specs, sidecar = load_wonm_projector_state(
                proj_dir,
                expected_adapter_sha256=expected_sha,
            )
        if not specs:
            raise ValueError(
                f"Prior WONM v3 projector state contains 0 calibrated parameters: {proj_dir}"
            )
        if expected_prior_projector_state_sha256 is not None:
            canon_exp_st = canonicalize_sha256_hex(
                expected_prior_projector_state_sha256,
                field_name="expected_prior_projector_state_sha256",
            )
            if sidecar.get("state_file_sha256") != canon_exp_st:
                raise RuntimeError(
                    f"Prior WONM v3 projector state_file_sha256 changed after preflight for {proj_dir}: "
                    f"expected {canon_exp_st!r}, got {sidecar.get('state_file_sha256')!r}"
                )
        if expected_prior_projector_sidecar_sha256 is not None:
            canon_exp_sc = canonicalize_sha256_hex(
                expected_prior_projector_sidecar_sha256,
                field_name="expected_prior_projector_sidecar_sha256",
            )
            if sidecar.get("sidecar_sha256") != canon_exp_sc:
                raise RuntimeError(
                    f"Prior WONM v3 projector sidecar_sha256 changed after preflight for {proj_dir}: "
                    f"expected {canon_exp_sc!r}, got {sidecar.get('sidecar_sha256')!r}"
                )
        meta_dict = sidecar.get("metadata") if isinstance(sidecar.get("metadata"), dict) else {}
        meta_iter = meta_dict.get("iteration")
        if expected_iter is not None:
            if meta_iter is None:
                raise ValueError(
                    f"Prior WONM v3 projector state missing required metadata.iteration "
                    f"(expected {expected_iter}): {proj_dir}"
                )
            if isinstance(meta_iter, bool) or not isinstance(meta_iter, int) or meta_iter < 1 or meta_iter != expected_iter:
                raise ValueError(
                    f"Prior WONM v3 projector state iteration mismatch: "
                    f"expected {expected_iter}, got {meta_iter!r}"
                )
        return specs, sidecar

    if iteration > 1:
        if init_adapter_dir is None or not init_adapter_dir.exists():
            raise RuntimeError(
                f"Iteration {iteration} requires prior promoted init_adapter_dir; got {init_adapter_dir!r}"
            )
        valid_prior_repairs: list[str] = []
        if cfg.wonm_v3.enabled:
            if prior_projector_state_dir is None or not prior_projector_state_dir.exists():
                raise RuntimeError(
                    f"Iteration {iteration} with WONM v3 enabled requires persisted prior_projector_state_dir "
                    f"from Iteration {iteration - 1}; got {prior_projector_state_dir!r} (B10)"
                )
            valid_prior_repairs = [str(p).strip() for p in (prior_repair_prompts or ()) if str(p).strip()]
            if not valid_prior_repairs:
                raise RuntimeError(
                    f"Iteration {iteration} with WONM v3 enabled requires retained verified repair prompts "
                    f"from Iteration {iteration - 1} for replay calibration (B10)"
                )
            actual_replay_sha = _compute_repair_prompts_content_sha256(valid_prior_repairs)
            if expected_prior_repair_prompts_sha256 is not None:
                canon_exp_replay = canonicalize_sha256_hex(
                    expected_prior_repair_prompts_sha256,
                    field_name="expected_prior_repair_prompts_sha256",
                )
                if actual_replay_sha != canon_exp_replay:
                    raise ValueError(
                        f"Prior repair replay prompts SHA-256 mismatch before training: "
                        f"expected {canon_exp_replay!r}, got {actual_replay_sha!r}"
                    )
        warm_start_adapter_validation = validate_warm_start_adapter_dir(
            Path(init_adapter_dir),
            expected_model_id=cfg.model_id,
            expected_model_revision=cfg.model_revision,
            expected_snapshot_path=cfg.model_snapshot_path,
            expected_adapter_sha256=prior_adapter_sha256,
            require_promoted_status=True,
        )
        if isinstance(validated_warm_start, Mapping) and validated_warm_start.get("enabled"):
            if (
                validated_warm_start.get("prior_adapter_sha256")
                and validated_warm_start["prior_adapter_sha256"] != warm_start_adapter_validation["adapter_sha256"]
            ):
                raise RuntimeError(
                    "Prevalidated warm-start bundle adapter_sha256 diverges from init_adapter_dir"
                )
        if cfg.wonm_v3.enabled and prior_projector_state_dir is not None:
            preloaded_prior_specs, preloaded_prior_sidecar = _obtain_prior_projector_once(
                Path(prior_projector_state_dir),
                expected_sha=warm_start_adapter_validation["adapter_sha256"],
                expected_iter=iteration - 1,
            )
        if prior_promotion_summary_json is not None:
            summary_path_p = Path(prior_promotion_summary_json)
            exp_rp_path: Path | None = None
            exp_rp_file_sha: str | None = None
            exp_rp_count: int | None = None
            if cfg.wonm_v3.enabled:
                if not summary_path_p.is_file():
                    raise FileNotFoundError(
                        f"Warm-start promotion summary (iteration_summary.json) missing: {summary_path_p}"
                    )
                try:
                    _sum_peek = json.loads(summary_path_p.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise ValueError(
                        f"Corrupt warm-start promotion summary at {summary_path_p}: {exc}"
                    ) from exc
                if not isinstance(_sum_peek, dict) or not _sum_peek:
                    raise ValueError(
                        f"Empty or invalid warm-start promotion summary at {summary_path_p}"
                    )
                _sum_run_id = _sum_peek.get("run_id")
                if not isinstance(_sum_run_id, str) or not _sum_run_id.strip():
                    raise ValueError(
                        f"Warm-start promotion summary missing required non-empty 'run_id' in {summary_path_p}"
                    )
                exp_rp_path = _resolve_summary_artifact_path(
                    _sum_peek.get("repair_prompts_path"),
                    summary_dir=summary_path_p.resolve().parent,
                    field_name="repair_prompts_path",
                )
                bound_prompts, bound_prompts_meta = load_prior_repair_prompts_json(
                    exp_rp_path,
                    expected_prior_iteration=iteration - 1,
                    expected_adapter_sha256=warm_start_adapter_validation["adapter_sha256"],
                    expected_run_id=_sum_run_id.strip(),
                    require_run_binding=True,
                    dual_manifest_path=cfg.dual_manifest_path,
                    shingle_policy=cfg.decontam_shingle_policy,
                )
                actual_replay_sha = _compute_repair_prompts_content_sha256(valid_prior_repairs)
                if (
                    bound_prompts_meta["prompts_sha256"] != actual_replay_sha
                    or bound_prompts != valid_prior_repairs
                ):
                    raise ValueError(
                        f"Prior repair replay prompts diverge from promotion-summary-bound file {exp_rp_path}: "
                        f"bound prompts_sha256={bound_prompts_meta['prompts_sha256']!r}, "
                        f"supplied={actual_replay_sha!r}"
                    )
                exp_rp_file_sha = bound_prompts_meta["file_sha256"]
                exp_rp_count = len(bound_prompts)
            validate_warm_start_promotion_summary(
                summary_path_p,
                expected_prior_iteration=iteration - 1,
                expected_model_id=cfg.model_id,
                expected_model_revision=cfg.model_revision,
                expected_adapter_dir=Path(init_adapter_dir),
                expected_adapter_sha256=warm_start_adapter_validation["adapter_sha256"],
                expected_projector_state_dir=Path(prior_projector_state_dir) if prior_projector_state_dir else None,
                expected_projector_state_sha256=(preloaded_prior_sidecar or {}).get("state_file_sha256"),
                expected_projector_sidecar_sha256=(preloaded_prior_sidecar or {}).get("sidecar_sha256"),
                expected_repair_prompts_path=exp_rp_path,
                expected_repair_prompts_sha256=exp_rp_file_sha,
                expected_repair_prompt_count=exp_rp_count,
            )
    elif init_adapter_dir is not None:
        warm_start_adapter_validation = validate_warm_start_adapter_dir(
            Path(init_adapter_dir),
            expected_model_id=cfg.model_id,
            expected_model_revision=cfg.model_revision,
            expected_snapshot_path=cfg.model_snapshot_path,
            expected_adapter_sha256=prior_adapter_sha256,
            require_promoted_status=True,
        )
        if cfg.wonm_v3.enabled and prior_projector_state_dir is not None:
            preloaded_prior_specs, preloaded_prior_sidecar = _obtain_prior_projector_once(
                Path(prior_projector_state_dir),
                expected_sha=warm_start_adapter_validation["adapter_sha256"],
                expected_iter=None,
            )

    # B14: Scan exact rendered SFT/DPO training inputs (and prior repair replay prompts!) against DualExclusionManifest before GPU load!
    training_input_decontam: dict[str, Any] | None = None
    if cfg.dual_manifest_path and Path(cfg.dual_manifest_path).is_file():
        training_input_decontam = scan_rendered_training_inputs_against_manifest(
            sft_examples=sft_examples,
            dpo_pairs=dpo_pairs,
            manifest_or_path=cfg.dual_manifest_path,
            require_all_benchmarks=True,
            raise_on_violation=True,
            shingle_policy=cfg.decontam_shingle_policy,
        )
        if iteration > 1 and prior_repair_prompts:
            replay_texts = [str(p).strip() for p in prior_repair_prompts if str(p).strip()]
            if replay_texts:
                scan_rendered_training_inputs_against_manifest(
                    rendered_texts=replay_texts,
                    manifest_or_path=cfg.dual_manifest_path,
                    require_all_benchmarks=True,
                    raise_on_violation=True,
                    shingle_policy=cfg.decontam_shingle_policy,
                )

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig as PeftLoraConfig, PeftModel, get_peft_model

    t0 = time.monotonic()
    cuda_available = bool(torch.cuda.is_available())
    if not cuda_available and not allow_cpu_execute:
        raise RuntimeError(
            "CUDA device is required for Spark Phase 2 training "
            "(pass --allow-cpu-execute only for tiny non-Spark CPU debugging)."
        )

    torch.manual_seed(cfg.seed + iteration)
    if cuda_available:
        torch.cuda.manual_seed_all(cfg.seed + iteration)
        torch.cuda.reset_peak_memory_stats()

    memory_phases: list[dict[str, Any]] = [capture_memory_snapshot("before_load")]

    eff_iter_dir = iter_dir or (Path(cfg.output_dir) / f"iter_{iteration}_{uuid.uuid4().hex[:8]}")
    eff_iter_dir.mkdir(parents=True, exist_ok=True)

    # B07/B08/M02: Require explicit snapshot path without silent fallback, and enforce identical budget args!
    eff_snapshot_path: str | None = None
    if cfg.model_snapshot_path:
        snap_p = Path(cfg.model_snapshot_path)
        if not snap_p.is_dir():
            raise FileNotFoundError(
                f"Configured explicit model_snapshot_path does not exist: {snap_p} "
                "(refusing silent fallback to Hub download; B07)"
            )
        eff_snapshot_path = str(snap_p)
    elif cfg.vllm_model_path and Path(cfg.vllm_model_path).is_dir():
        eff_snapshot_path = cfg.vllm_model_path

    eff_expert_storage = cfg.resolved_expert_storage()
    eff_engram_storage = cfg.resolved_engram_storage()
    eff_mmap_dir: Path | None = None
    managed_mmap_dir = False
    if eff_engram_storage == "mmap_disk":
        if cfg.engram_mmap_dir:
            eff_mmap_dir = Path(cfg.engram_mmap_dir)
        else:
            eff_mmap_dir = eff_iter_dir / "engram_mmap_scratch"
            managed_mmap_dir = True

    base_model: Any = None
    model: Any = None
    optimizer: Any = None
    trainable_params: list[Any] = []
    anchors: dict[str, Any] = {}
    projector: Any = None
    prepared_sft: list[dict[str, Any]] = []
    prepared_dpo: list[dict[str, Any]] = []
    reloaded_model: Any = None
    mmap_cleanup_report: dict[str, Any] = {"closed_modules": 0, "removed_dirs": []}
    try:
        base_model, tokenizer, load_meta = load_model_for_spark_training(
            model_id=cfg.model_id,
            quantization=cfg.quantization,
            bf16=cfg.bf16,
            gradient_checkpointing=cfg.gradient_checkpointing,
            offload_engram_tables_to_cpu=cfg.offload_engram_tables_to_cpu,
            cuda_available=cuda_available,
            model_revision=cfg.model_revision,
            model_snapshot_path=eff_snapshot_path,
            local_files_only=cfg.local_files_only,
            expert_storage=eff_expert_storage,
            engram_storage=eff_engram_storage,
            engram_mmap_dir=eff_mmap_dir,
            optimizer_type=cfg.optimizer_type,
            chunked_logits=(cfg.quantization == "nf4" or eff_engram_storage == "mmap_disk"),
            batch_size=1,
            seq_len=cfg.max_seq_tokens,
            lora_rank=cfg.lora.r,
            max_memory_gb=cfg.max_memory_gb,
            enforce_memory_budget=True,
        )
        memory_phases.append(capture_memory_snapshot("after_load"))

        # 0. Apply optional BF16-only MoE experts implementation (`eager` default or fail-closed `grouped_mm`)
        experts_impl_report = configure_experts_implementation_on_model(
            base_model,
            experts_implementation=cfg.experts_implementation,
            expert_storage=eff_expert_storage,
            torch_module=torch,
        )
        if isinstance(load_meta, dict):
            load_meta["experts_implementation"] = experts_impl_report

        # 1. Respect `freeze_moe_router` flag cleanly
        if cfg.lora.freeze_moe_router:
            router_report = freeze_moe_router_parameters(base_model, require_nonzero=True)
        else:
            router_report = {"enabled": False, "frozen_router_param_count": 0, "frozen_router_names": []}

        # 2. Strict GDN (`linear_attn`) + sparse `self_attn` + `shared_expert` MLP LoRA targeting
        matched_targets: list[str] | None = None
        warm_start_adapter_loaded = False
        require_warm_adapter = (iteration > 1) or (init_adapter_dir is not None)
        if require_warm_adapter:
            if init_adapter_dir is None or warm_start_adapter_validation is None:
                raise RuntimeError(
                    f"Iteration {iteration} requires preflight-validated init_adapter_dir; "
                    "refusing silent fallback to fresh LoRA initialization"
                )
            adapter_load_path = Path(init_adapter_dir)
            if not adapter_load_path.is_dir():
                raise FileNotFoundError(
                    f"Validated warm-start init_adapter_dir disappeared after preflight: {adapter_load_path} "
                    "(refusing silent fallback to fresh LoRA initialization)"
                )
            live_adapter_sha = compute_adapter_dir_sha256(adapter_load_path)
            if live_adapter_sha != warm_start_adapter_validation["adapter_sha256"]:
                raise RuntimeError(
                    f"Validated warm-start init_adapter_dir changed after preflight: "
                    f"expected {warm_start_adapter_validation['adapter_sha256']!r}, got {live_adapter_sha!r}"
                )
            # Re-validate manifest PROMOTED status & metadata at load time (adapter_manifest.json is excluded
            # from compute_adapter_dir_sha256, so revoking PROMOTED during base-model load MUST still stop training!)
            validate_warm_start_adapter_dir(
                adapter_load_path,
                expected_model_id=cfg.model_id,
                expected_model_revision=cfg.model_revision,
                expected_snapshot_path=cfg.model_snapshot_path,
                expected_adapter_sha256=warm_start_adapter_validation["adapter_sha256"],
                require_promoted_status=True,
            )
            if iteration > 1 and prior_promotion_summary_json is not None:
                validate_warm_start_promotion_summary(
                    Path(prior_promotion_summary_json),
                    expected_prior_iteration=iteration - 1,
                    expected_model_id=cfg.model_id,
                    expected_model_revision=cfg.model_revision,
                    expected_adapter_dir=adapter_load_path,
                    expected_adapter_sha256=warm_start_adapter_validation["adapter_sha256"],
                    expected_projector_state_dir=Path(prior_projector_state_dir) if prior_projector_state_dir else None,
                    expected_projector_state_sha256=(preloaded_prior_sidecar or {}).get("state_file_sha256"),
                    expected_projector_sidecar_sha256=(preloaded_prior_sidecar or {}).get("sidecar_sha256"),
                )
            matched_targets = list(warm_start_adapter_validation["target_modules"])
            model = PeftModel.from_pretrained(base_model, str(adapter_load_path), is_trainable=True)
            warm_start_adapter_loaded = True
        else:
            matched_targets = select_lora_target_module_names(
                base_model,
                cfg.lora.target_modules,
                exclude_routed_experts=cfg.lora.exclude_routed_experts,
                exclude_vision_blocks=cfg.lora.exclude_vision_blocks,
                require_nonzero=True,
                require_gdn_if_present=cfg.lora.require_gdn_if_present,
            )
            peft_cfg = PeftLoraConfig(
                r=cfg.lora.r,
                lora_alpha=cfg.lora.alpha,
                lora_dropout=cfg.lora.dropout,
                target_modules=matched_targets,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base_model, peft_cfg)

        if cfg.lora.freeze_moe_router:
            freeze_moe_router_parameters(model, require_nonzero=True)
        peft_audit = verify_peft_lora_and_router_freeze(
            model,
            exclude_routed_experts=cfg.lora.exclude_routed_experts,
            exclude_vision_blocks=cfg.lora.exclude_vision_blocks,
            freeze_moe_router=cfg.lora.freeze_moe_router,
            expected_target_modules=matched_targets,
        )
        # M06: Fail-closed target parent coverage gate (310 parents on full Qwen4-35B-A3B, or configured toy counts)
        is_full_qwen4 = "qwen4-35b" in cfg.model_id.lower() and cfg.expected_lora_family_counts is None
        target_coverage_gate = verify_qwen4_target_coverage_gate(
            peft_audit,
            expected_family_counts=cfg.expected_lora_family_counts,
            require_qwen4_full_310=is_full_qwen4,
        )
        expected_target_inventory = list(
            matched_targets or peft_audit.get("matched_lora_modules") or cfg.lora.target_modules
        )

        # 3. Calibrate & Merge Iterative WONM v3 ONLY when enabled (B10, M06)
        projector = WONMv3GradientProjector(
            rank_ratio=cfg.wonm_v3.protected_subspace_rank_ratio,
            fisher_damping=cfg.wonm_v3.fisher_damping,
            fisher_anchor_lambda=cfg.wonm_v3.fisher_anchor_lambda,
            defer_anchor_to_step=True,
        )
        prior_state_manifest: dict[str, Any] | None = None
        prior_state_loaded = False
        merged_subspace_count = 0
        merge_report: dict[str, Any] | None = None
        replayed_prior_repair_count = 0
        trainer_hf_hub = resolve_trainer_hf_cache_hub(cfg)
        if cfg.wonm_v3.enabled:
            extra_repairs = (
                [str(p).strip() for p in (prior_repair_prompts or ()) if str(p).strip()]
                if iteration > 1
                else []
            )
            cal_bundle = build_calibration_prompts_with_provenance(
                limit=8,
                hf_cache=trainer_hf_hub if trainer_hf_hub.is_dir() else None,
                extra_prompts=extra_repairs if extra_repairs else None,
                extra_provenance=f"iter_{iteration - 1}_verified_repairs" if extra_repairs else None,
            )
            cal_report = calibrate_wonm_v3_on_torch_model(
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                calibration_prompts=cal_bundle["prompts"],
                calibration_provenance=cal_bundle["calibration_provenance"],
                enforce_coverage_gate=True,
                protected_tail_prompt_count=len(extra_repairs),
                require_tail_preservation=True,
            )
            # B10: ONLY count repairs as replayed AFTER verifying trailing repair tokens survived tokenization!
            replayed_prior_repair_count = int(cal_report.get("verified_replayed_repair_count", 0))
            if extra_repairs and replayed_prior_repair_count != len(extra_repairs):
                raise RuntimeError(
                    f"B10 calibration replay count mismatch: supplied {len(extra_repairs)} repairs, "
                    f"but only {replayed_prior_repair_count} survived tail-verified tokenization!"
                )
            anchors = cal_report["anchors"]

            require_prior_projector = (iteration > 1) or (prior_projector_state_dir is not None)
            if require_prior_projector:
                # Consume the single preflight-validated prior projector state directly (zero disk re-read,
                # zero duplicate decoded copy in unified memory, zero silent fallback to prior_state_loaded=False!).
                if not preloaded_prior_specs or preloaded_prior_sidecar is None:
                    raise RuntimeError(
                        f"Iteration {iteration} requires preflight-validated prior WONM v3 projector state; "
                        "refusing to continue with prior_state_loaded=False"
                    )
                expected_prior_keys = len(preloaded_prior_specs)
                merged_subspace_count = merge_prior_wonm_state_into_projector(
                    projector,
                    preloaded_prior_specs,
                    max_rank=None,  # Lossless SVD union preserving ALL prior & current directions (< 1e-12)
                )
                preloaded_prior_specs = None
                if isinstance(validated_warm_start, MutableMapping) and "prior_projector_specs" in validated_warm_start:
                    validated_warm_start["prior_projector_specs"] = None
                gc.collect()
                merge_report = getattr(projector, "_last_merge_report", None)
                if merged_subspace_count < expected_prior_keys or merged_subspace_count <= 0:
                    raise RuntimeError(
                        f"WONM v3 prior subspace merge failed/incomplete: merged {merged_subspace_count} "
                        f"< expected {expected_prior_keys} prior keys; refusing fail-closed"
                    )
                prior_state_manifest = preloaded_prior_sidecar
                prior_state_loaded = True
        else:
            cal_report = {
                "enabled": False,
                "calibration_prompt_count": 0,
                "calibrated_parameter_count": 0,
                "skipped_because_disabled": True,
            }
            anchors = {}
        # Ensure any decoded preflight projector specs held by the caller bundle are released BEFORE optimizer creation/stepping!
        preloaded_prior_specs = None
        if isinstance(validated_warm_start, MutableMapping) and validated_warm_start.get("prior_projector_specs") is not None:
            validated_warm_start["prior_projector_specs"] = None
            gc.collect()
        memory_phases.append(capture_memory_snapshot("after_calibration"))

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        trainable_storage_dtype = str(trainable_params[0].dtype) if trainable_params else "float32"
        optimizer, optimizer_info = build_spark_optimizer(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            optimizer_type=cfg.optimizer_type,
            cuda_available=cuda_available,
        )
        model.train()
        device = next(model.parameters()).device

        # B06: Pre-tokenize & validate assistant-only masked training items BEFORE stepping,
        # requiring served chat template & tool schemas on measured --execute training rows!
        skipped_counts: dict[str, int] = {}
        truncated_count = 0
        final_rendered_texts: list[str] = []

        for s in sft_examples:
            s_enc, s_reason = prepare_masked_sft_example(
                tokenizer,
                s,
                max_seq_tokens=cfg.max_seq_tokens,
                tools=WORKSPACE_TOOL_SCHEMAS,
                require_served_template=True,
            )
            if s_enc is None:
                skipped_counts[f"sft_{s_reason}"] = skipped_counts.get(f"sft_{s_reason}", 0) + 1
                continue
            if s_enc["was_truncated"]:
                truncated_count += 1
            s_rt = s_enc.get("rendered_text")
            if not isinstance(s_rt, str) or not s_rt.strip():
                raise RuntimeError("B14 fail-closed: prepared SFT example lacks valid non-blank rendered_text for decontamination scan")
            final_rendered_texts.append(s_rt)
            prepared_sft.append(s_enc)

        for dp in dpo_pairs:
            pair_enc, reason = prepare_masked_dpo_pair(
                tokenizer,
                dp,
                max_seq_tokens=cfg.max_seq_tokens,
                tools=WORKSPACE_TOOL_SCHEMAS,
                require_served_template=True,
            )
            if pair_enc is None:
                skipped_counts[f"dpo_{reason}"] = skipped_counts.get(f"dpo_{reason}", 0) + 1
                continue
            if pair_enc["chosen"]["was_truncated"] or pair_enc["rejected"]["was_truncated"]:
                truncated_count += 1
            c_rt = pair_enc["chosen"].get("rendered_text")
            r_rt = pair_enc["rejected"].get("rendered_text")
            if not isinstance(c_rt, str) or not c_rt.strip() or not isinstance(r_rt, str) or not r_rt.strip():
                raise RuntimeError("B14 fail-closed: prepared DPO pair lacks valid non-blank rendered_text for decontamination scan")
            final_rendered_texts.append(c_rt)
            final_rendered_texts.append(r_rt)
            prepared_dpo.append(pair_enc)

        # B14: Scan the EXACT final template-rendered training sequences against DualExclusionManifest!
        if final_rendered_texts and cfg.dual_manifest_path and Path(cfg.dual_manifest_path).is_file():
            training_input_decontam = scan_rendered_training_inputs_against_manifest(
                rendered_texts=final_rendered_texts,
                manifest_or_path=cfg.dual_manifest_path,
                require_all_benchmarks=True,
                raise_on_violation=True,
                shingle_policy=cfg.decontam_shingle_policy,
            )

        n_prepared_sft = len(prepared_sft)
        n_prepared_dpo = len(prepared_dpo)
        if not prepared_sft and not prepared_dpo:
            raise RuntimeError(
                f"Iteration {iteration} has 0 valid assistant-masked training examples after hygiene filtering "
                f"(skipped={skipped_counts}); refusing to stage adapter."
            )

        grad_accum = max(1, int(cfg.gradient_accumulation_steps))
        total_work_items = n_prepared_sft + n_prepared_dpo
        steps_per_epoch = (total_work_items + grad_accum - 1) // grad_accum
        planned_steps = max(1, steps_per_epoch * cfg.epochs_per_iteration)
        if max_steps is not None:
            planned_steps = min(planned_steps, max_steps)
        optimizer_steps = 0
        applied_sft_updates = 0
        applied_dpo_updates = 0
        items_processed = 0
        sft_loss_sum = 0.0
        sft_loss_count = 0
        dpo_loss_sum = 0.0
        dpo_loss_count = 0
        total_loss_sum = 0.0
        total_loss_count = 0
        attached_hooks = 0
        live_projector_telemetry: dict[str, Any] = {}
        post_step_reports: list[dict[str, Any]] = []

        try:
            attached_hooks = projector.attach_hooks(model) if cfg.wonm_v3.enabled else 0
            for epoch_idx in range(cfg.epochs_per_iteration):
                # M05: Unbiased objective — each SFTExample contributes L_SFT ONCE (no 4x multi-pair over-weighting!)
                # and each DPOPair contributes beta * L_DPO ONLY!
                work_items: list[tuple[str, dict[str, Any]]] = (
                    [("sft", s_enc) for s_enc in prepared_sft]
                    + [("dpo", d_enc) for d_enc in prepared_dpo]
                )
                random.Random(cfg.seed + iteration * 1000 + epoch_idx).shuffle(work_items)

                for win_start in range(0, len(work_items), grad_accum):
                    if max_steps is not None and optimizer_steps >= max_steps:
                        break
                    window = work_items[win_start : win_start + grad_accum]
                    window_len = float(len(window))
                    window_has_sft = False
                    window_has_dpo = False
                    win_total_loss_sum = 0.0
                    win_total_loss_count = 0
                    win_sft_loss_sum = 0.0
                    win_sft_loss_count = 0
                    win_dpo_loss_sum = 0.0
                    win_dpo_loss_count = 0
                    optimizer.zero_grad(set_to_none=True)

                    for kind, item in window:
                        if kind == "dpo":
                            c_ids = torch.tensor([item["chosen"]["input_ids"]], dtype=torch.long, device=device)
                            c_mask = torch.tensor([item["chosen"]["assistant_mask"]], dtype=torch.long, device=device)
                            r_ids = torch.tensor([item["rejected"]["input_ids"]], dtype=torch.long, device=device)
                            r_mask = torch.tensor([item["rejected"]["assistant_mask"]], dtype=torch.long, device=device)
                            pi_w_sum, _pi_w_mean, ref_w_sum = _torch_masked_logprobs(
                                model, c_ids, c_mask, compute_ref=True, chunk_size=128
                            )
                            pi_l_sum, _pi_l_mean, ref_l_sum = _torch_masked_logprobs(
                                model, r_ids, r_mask, compute_ref=True, chunk_size=128
                            )
                            assert ref_w_sum is not None and ref_l_sum is not None
                            margin = cfg.dpo_kl_scale * ((pi_w_sum - ref_w_sum) - (pi_l_sum - ref_l_sum))
                            l_dpo = -F.logsigmoid(margin)
                            loss = cfg.dpo_beta * l_dpo
                            assert_finite_tensor(loss, "rest_em_dpo_loss")
                            dpo_val = float(l_dpo.detach().cpu().item())
                            dpo_loss_sum += dpo_val
                            dpo_loss_count += 1
                            win_dpo_loss_sum += dpo_val
                            win_dpo_loss_count += 1
                            window_has_dpo = True
                        else:
                            s_ids = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
                            s_mask = torch.tensor([item["assistant_mask"]], dtype=torch.long, device=device)
                            _pi_w_sum, pi_w_mean, _ref = _torch_masked_logprobs(
                                model, s_ids, s_mask, compute_ref=False, chunk_size=128
                            )
                            loss = -pi_w_mean
                            assert_finite_tensor(loss, "rest_em_sft_loss")
                            sft_val = float(loss.detach().cpu().item())
                            sft_loss_sum += sft_val
                            sft_loss_count += 1
                            win_sft_loss_sum += sft_val
                            win_sft_loss_count += 1
                            window_has_sft = True

                        (loss / window_len).backward()
                        loss_val = float(loss.detach().cpu().item())
                        total_loss_sum += loss_val
                        total_loss_count += 1
                        win_total_loss_sum += loss_val
                        win_total_loss_count += 1
                        items_processed += 1

                    # Apply Fisher anchor ONCE per optimizer step (invariant to accumulation window length!)
                    if cfg.wonm_v3.enabled:
                        projector.apply_anchor_before_step(model)

                    assert_finite_gradients(model.named_parameters())
                    torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                    optimizer.step()

                    # Exact post-AdamW displacement projection onto (I - U U^T)
                    if cfg.wonm_v3.enabled and cfg.wonm_v3.post_step_projection:
                        post_step_reports.append(projector.project_post_step_displacement(model))

                    assert_finite_trainable_weights(model, f"iter{iteration}_step{optimizer_steps}")
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_steps += 1
                    if window_has_sft:
                        applied_sft_updates += 1
                    if window_has_dpo:
                        applied_dpo_updates += 1
                    print(
                        _format_phase2_step_telemetry(
                            iteration=iteration,
                            epoch=epoch_idx + 1,
                            total_epochs=cfg.epochs_per_iteration,
                            step=optimizer_steps,
                            planned_steps=planned_steps,
                            step_loss=win_total_loss_sum / max(1, win_total_loss_count),
                            step_sft_loss=(
                                win_sft_loss_sum / win_sft_loss_count if win_sft_loss_count else None
                            ),
                            step_dpo_loss=(
                                win_dpo_loss_sum / win_dpo_loss_count if win_dpo_loss_count else None
                            ),
                            mem_gb=_measure_phase2_mem_gb(cuda_available, torch),
                            elapsed_s=time.monotonic() - t0,
                        ),
                        flush=True,
                    )

                if max_steps is not None and optimizer_steps >= max_steps:
                    break

            live_projector_telemetry = projector.telemetry()
        finally:
            if not live_projector_telemetry:
                live_projector_telemetry = projector.telemetry()
            projector.remove_hooks()

        if optimizer_steps == 0:
            raise RuntimeError(f"Iteration {iteration} completed 0 optimizer updates; refusing to stage adapter.")
        # B05: Require applied_dpo_updates >= 1 (NOT just prepared pair count!) when paired DPO is required!
        if cfg.require_dpo_pairs and applied_dpo_updates < 1:
            raise RuntimeError(
                f"Iteration {iteration} applied {applied_dpo_updates} DPO optimizer updates "
                f"(prepared_dpo={len(prepared_dpo)}) while require_dpo_pairs=True; "
                "refusing to claim paired DPO mode (B05)."
            )

        memory_phases.append(capture_memory_snapshot("after_training"))

        # 4. Zero-anchor-safe WONM v3 consolidation & M06 residual gate
        wonm_cons_params = cfg.resolved_wonm_consolidation_params()
        consolidation = (
            consolidate_wonm_v3(
                model,
                anchors,
                max_frobenius_drift=wonm_cons_params["max_frobenius_drift"],
                ema_merge_alpha=wonm_cons_params["consolidation_scale"],
                max_abs_lora_b_norm=wonm_cons_params["max_abs_lora_b_norm"],
                zero_anchor_eps=wonm_cons_params["zero_anchor_eps"],
                projector=projector,
            )
            if cfg.wonm_v3.enabled
            else {"enabled": False}
        )
        if cfg.wonm_v3.enabled and isinstance(consolidation, dict):
            consolidation["consolidation_scale"] = wonm_cons_params["consolidation_scale"]
            consolidation["disable_norm_clamp"] = wonm_cons_params["disable_norm_clamp"]
            consolidation["max_norm_ratio"] = wonm_cons_params["max_norm_ratio"]
        wonm_gate_report: dict[str, Any] = {"enabled": False}
        if cfg.wonm_v3.enabled:
            wonm_gate_report = verify_wonm_calibration_and_residual_gates(
                cal_report,
                projector_telemetry=live_projector_telemetry,
                consolidation_report=consolidation,
                storage_dtype=trainable_storage_dtype,
                require_nonzero_hooks=True,
            )

        # M06: Capture deterministic output probe BEFORE save to verify save/reload parity!
        probe_ids_list = (
            prepared_sft[0]["input_ids"][: min(32, len(prepared_sft[0]["input_ids"]))]
            if prepared_sft
            else prepared_dpo[0]["chosen"]["input_ids"][: min(32, len(prepared_dpo[0]["chosen"]["input_ids"]))]
        )
        probe_tensor = torch.tensor([probe_ids_list], dtype=torch.long, device=device)
        model.eval()
        with torch.no_grad():
            before_save_logits = model(input_ids=probe_tensor).logits.detach().to("cpu", dtype=torch.float32).numpy()

        eff_adapter_id = adapter_id or f"fortress-sec-iter{iteration}-{uuid.uuid4().hex[:8]}"
        staged = stage_candidate_adapter(
            model,
            tokenizer,
            eff_iter_dir,
            adapter_id=eff_adapter_id,
            base_model_id=cfg.model_id,
        )

        # B10/M06: Reload staged adapter independently onto unloaded base model & verify parity fail-closed!
        # NEVER fall back to comparing pre-save logits against themselves!
        if not (hasattr(model, "unload") and callable(model.unload)):
            raise RuntimeError(
                "Independent adapter save/reload parity verification requires model.unload(); "
                "refusing vacuous self-comparison fallback (B10/M06)"
            )
        unloaded_base = model.unload()
        reloaded_model = PeftModel.from_pretrained(unloaded_base, staged["candidate_adapter_dir"], is_trainable=False)
        reloaded_model.eval()
        with torch.no_grad():
            reloaded_logits = (
                reloaded_model(input_ids=probe_tensor).logits.detach().to("cpu", dtype=torch.float32).numpy()
            )
        save_reload_parity = verify_adapter_save_reload_parity(before_save_logits, reloaded_logits)

        # B10: Persist WONM v3 projector state via canonical `lever_b.save_wonm_projector_state`!
        projector_state_info: dict[str, Any] | None = None
        if cfg.wonm_v3.enabled:
            state_dir = eff_iter_dir / "projector_state"
            state_dir.mkdir(parents=True, exist_ok=True)
            projector_state_info = save_wonm_projector_state(
                projector,
                state_dir,
                metadata={
                    "iteration": iteration,
                    "adapter_id": staged["adapter_id"],
                    "adapter_sha256": staged["adapter_sha256"],
                    "prior_state_file_sha256": (prior_state_manifest or {}).get("state_file_sha256"),
                    "prior_sidecar_sha256": (prior_state_manifest or {}).get("sidecar_sha256"),
                    "merged_subspace_count": merged_subspace_count,
                    "replayed_prior_repair_count": replayed_prior_repair_count,
                    "consolidation_scale": wonm_cons_params["consolidation_scale"],
                    "wonm_disable_norm_clamp": wonm_cons_params["disable_norm_clamp"],
                    "wonm_max_norm_ratio": wonm_cons_params["max_norm_ratio"],
                },
            )
            projector_state_info["state_dir"] = str(state_dir)
        memory_phases.append(capture_memory_snapshot("after_save"))
    finally:
        # M02/M07: Always close mmap handles, remove managed temp mmap dirs, and release trainer GPU memory!
        mmap_cleanup_report = cleanup_qwen4_mmap_resources(base_model if base_model is not None else model)
        if managed_mmap_dir and eff_mmap_dir is not None and eff_mmap_dir.exists():
            shutil.rmtree(eff_mmap_dir, ignore_errors=True)
            mmap_cleanup_report["removed_dirs"] = list(set(mmap_cleanup_report["removed_dirs"]) | {str(eff_mmap_dir)})
        del reloaded_model
        del optimizer
        del trainable_params
        del prepared_sft
        del prepared_dpo
        del anchors
        del preloaded_prior_specs
        del projector
        del model
        del base_model
        gc.collect()
        if cuda_available:
            torch.cuda.empty_cache()
        memory_phases.append(capture_memory_snapshot("after_cleanup"))

    after_save_mem = memory_phases[-2]
    cal_summary = {k: v for k, v in cal_report.items() if k != "anchors"}
    return {
        "iteration": iteration,
        "adapter_id": staged["adapter_id"],
        "adapter_sha256": staged["adapter_sha256"],
        "candidate_adapter_dir": staged["candidate_adapter_dir"],
        "adapter_dir": staged["candidate_adapter_dir"],  # staging path until retention gate promotes
        "expected_target_modules": expected_target_inventory,
        "projector_state_dir": (projector_state_info or {}).get("state_dir"),
        "projector_state_path": (projector_state_info or {}).get("state_path"),
        "projector_state_sha256": (projector_state_info or {}).get("state_file_sha256"),
        "model_loading": load_meta,
        "experts_implementation": experts_impl_report,
        "mmap_cleanup": mmap_cleanup_report,
        "training_input_decontamination": training_input_decontam,
        "optimizer": optimizer_info,
        "router_freeze": router_report,
        "peft_audit": peft_audit,
        "target_coverage_gate": target_coverage_gate,
        "save_reload_parity": save_reload_parity,
        "wonm_v3": {
            "enabled": cfg.wonm_v3.enabled,
            "consolidation_scale": wonm_cons_params["consolidation_scale"],
            "disable_norm_clamp": wonm_cons_params["disable_norm_clamp"],
            "max_norm_ratio": wonm_cons_params["max_norm_ratio"],
            "calibration": cal_summary,
            "calibration_and_residual_gate": wonm_gate_report,
            "replayed_prior_repair_count": replayed_prior_repair_count,
            "prior_state_loaded": prior_state_loaded,
            "prior_state_sha256": (prior_state_manifest or {}).get("state_file_sha256"),
            "prior_state_file_sha256": (prior_state_manifest or {}).get("state_file_sha256"),
            "prior_sidecar_sha256": (prior_state_manifest or {}).get("sidecar_sha256"),
            "merged_subspace_count": merged_subspace_count,
            "merge_report": merge_report,
            "persisted_state": projector_state_info,
            "attached_hook_count": attached_hooks,
            "hooks_removed_on_exit": True,
            "projector_telemetry": live_projector_telemetry,
            "post_step_projection_count": len(post_step_reports),
            "consolidation": consolidation,
        },
        "training_metrics": {
            "training_mode": "paired_sft_dpo" if applied_dpo_updates >= 1 else "sft_only",
            "dpo_reference_policy": "frozen_base_model_via_disable_adapter",
            "warm_start_adapter_loaded": warm_start_adapter_loaded,
            "warm_start_adapter_dir": str(init_adapter_dir) if warm_start_adapter_loaded and init_adapter_dir is not None else None,
            "warm_start_prior_adapter_sha256": (
                warm_start_adapter_validation["adapter_sha256"]
                if warm_start_adapter_validation is not None
                else prior_adapter_sha256
            ),
            "warm_start_adapter_validation": warm_start_adapter_validation,
            "assistant_only_token_masking": True,
            "chunked_checkpointed_logprobs": True,
            "prepared_sft_count": n_prepared_sft,
            "prepared_dpo_count": n_prepared_dpo,
            "applied_sft_updates": applied_sft_updates,
            "applied_dpo_updates": applied_dpo_updates,
            "sft_items_processed": sft_loss_count,
            "dpo_items_processed": dpo_loss_count,
            "truncated_examples": truncated_count,
            "skipped_examples": skipped_counts,
            "planned_steps": planned_steps,
            "steps_completed": optimizer_steps,
            "optimizer_steps_completed": optimizer_steps,
            "items_processed": items_processed,
            "mean_sft_loss": round(sft_loss_sum / sft_loss_count, 6) if sft_loss_count else None,
            "mean_dpo_loss": round(dpo_loss_sum / dpo_loss_count, 6) if dpo_loss_count else None,
            "mean_total_loss": round(total_loss_sum / total_loss_count, 6) if total_loss_count else None,
            "elapsed_sec": round(time.monotonic() - t0, 3),
        },
        "memory_measured": {
            "cuda_available": cuda_available,
            "is_measured": cuda_available,
            "measured_peak_gpu_allocated_bytes": after_save_mem["cuda_max_allocated_bytes"],
            "measured_peak_gpu_allocated_gib": after_save_mem["cuda_max_allocated_gib"],
            "measured_peak_gpu_reserved_bytes": after_save_mem["cuda_max_reserved_bytes"],
            "measured_peak_gpu_reserved_gib": after_save_mem["cuda_max_reserved_gib"],
            "spark_budget_gb": 128.0,
            "spark_budget_gib": 119.21,
            "phases": memory_phases,
        },
    }


_ORIGINAL_TRAIN_SFT_DPO_FN = train_sft_dpo_wonm_iteration_on_spark


def _serialize_rest_em_config(cfg: RestEMSparkConfig) -> dict[str, Any]:
    """Serialize `RestEMSparkConfig` (incl. `LoRAConfig` & `WONMv3ConsolidationConfig`) to pure JSON dict."""
    return asdict(cfg)


def _deserialize_rest_em_config(raw: Mapping[str, Any]) -> RestEMSparkConfig:
    """Reconstruct an exact `RestEMSparkConfig` from `_serialize_rest_em_config()` output."""
    d = dict(raw)
    d["temperature_schedule"] = tuple(float(x) for x in (d.get("temperature_schedule") or DEFAULT_TEMPERATURE_SCHEDULE))
    d["extra_sft_jsonl"] = tuple(str(x) for x in (d.get("extra_sft_jsonl") or ()))
    d["extra_dpo_jsonl"] = tuple(str(x) for x in (d.get("extra_dpo_jsonl") or ()))
    lora_raw = dict(d.get("lora") or {})
    if "target_modules" in lora_raw and lora_raw["target_modules"] is not None:
        lora_raw["target_modules"] = tuple(str(x) for x in lora_raw["target_modules"])
    d["lora"] = LoRAConfig(**lora_raw)
    wonm_raw = dict(d.get("wonm_v3") or {})
    if "calibration_sources" in wonm_raw and wonm_raw["calibration_sources"] is not None:
        wonm_raw["calibration_sources"] = tuple(str(x) for x in wonm_raw["calibration_sources"])
    d["wonm_v3"] = WONMv3ConsolidationConfig(**wonm_raw)
    return RestEMSparkConfig(**d)


def _json_default_serializer(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    raw = json.dumps(payload, indent=2, sort_keys=True, default=_json_default_serializer).encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _phase2_train_spawn_worker(request_path_str: str) -> None:
    """Isolated `multiprocessing.get_context("spawn")` child entry point for Phase-2 CUDA/PyTorch training.

    Running Phase-2 training in a spawned child guarantees that the Linux kernel reclaims 100.0%
    of the child's CUDA context, PyTorch caching allocator, mmap PLE pages, and glibc malloc arenas
    as soon as the child exits — eliminating unified-memory retention (~45 GiB) and Exit-137 OOMs
    when the parent restarts `qwen4-cyber-vllm` for Phase 3 on DGX Spark GB10.
    """
    req_path = Path(request_path_str)
    req = json.loads(req_path.read_text(encoding="utf-8"))
    report_path = Path(req["report_path"])
    error_path = Path(req["error_path"])
    try:
        cfg = _deserialize_rest_em_config(req["cfg"])
        sft_examples = [
            SFTExample(**{**row, "messages": tuple(row.get("messages") or ())})
            for row in (req.get("sft_examples") or [])
        ]
        dpo_pairs = [
            DPOPair(
                **{
                    **row,
                    "chosen_messages": tuple(row.get("chosen_messages") or ()),
                    "rejected_messages": tuple(row.get("rejected_messages") or ()),
                }
            )
            for row in (req.get("dpo_pairs") or [])
        ]
        req_iteration = int(req["iteration"])
        req_prior_prompts = req.get("prior_repair_prompts")
        req_replay_sha = req.get("replay_prompts_sha256") or req.get("expected_prior_repair_prompts_sha256")
        if req_replay_sha is not None:
            canon_req_replay = canonicalize_sha256_hex(
                req_replay_sha,
                field_name="replay_prompts_sha256",
            )
            actual_req_replay = _compute_repair_prompts_content_sha256(req_prior_prompts or ())
            if actual_req_replay != canon_req_replay:
                raise ValueError(
                    f"Phase-2 spawn worker replay_prompts_sha256 mismatch before training: "
                    f"expected {canon_req_replay!r}, got {actual_req_replay!r}"
                )
        report = train_sft_dpo_wonm_iteration_on_spark(
            cfg=cfg,
            iteration=req_iteration,
            sft_examples=sft_examples,
            dpo_pairs=dpo_pairs,
            init_adapter_dir=Path(req["init_adapter_dir"]) if req.get("init_adapter_dir") else None,
            prior_projector_state_dir=(
                Path(req["prior_projector_state_dir"]) if req.get("prior_projector_state_dir") else None
            ),
            prior_adapter_sha256=req.get("prior_adapter_sha256"),
            prior_repair_prompts=req_prior_prompts,
            prior_promotion_summary_json=(
                Path(req["prior_promotion_summary_json"]) if req.get("prior_promotion_summary_json") else None
            ),
            expected_prior_projector_state_sha256=req.get("expected_prior_projector_state_sha256"),
            expected_prior_projector_sidecar_sha256=req.get("expected_prior_projector_sidecar_sha256"),
            expected_prior_repair_prompts_sha256=req_replay_sha,
            max_steps=req.get("max_steps"),
            iter_dir=Path(req["iter_dir"]) if req.get("iter_dir") else None,
            adapter_id=req.get("adapter_id"),
            allow_cpu_execute=bool(req.get("allow_cpu_execute", False)),
        )
        report["phase2_process_isolation"] = {
            "isolated_spawn_child": True,
            "worker_pid": os.getpid(),
            "parent_pid": os.getppid(),
        }
        _write_json_atomic(report_path, report)
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException as exc:
        try:
            _write_json_atomic(
                error_path,
                {
                    "exc_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "worker_pid": os.getpid(),
                },
            )
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
        raise SystemExit(1) from exc


_SPAWN_RECONSTRUCTIBLE_EXCEPTIONS: dict[str, type[Exception]] = {
    "ValueError": ValueError,
    "FileNotFoundError": FileNotFoundError,
    "FileExistsError": FileExistsError,
    "RuntimeError": RuntimeError,
    "TimeoutError": TimeoutError,
    "MemoryError": MemoryError,
    "PermissionError": PermissionError,
    "ContaminationViolationError": ContaminationViolationError,
    "PatchSafetyViolationError": PatchSafetyViolationError,
}


def _run_phase2_training_in_spawn_child(
    *,
    cfg: RestEMSparkConfig,
    iteration: int,
    sft_examples: Sequence[SFTExample],
    dpo_pairs: Sequence[DPOPair],
    init_adapter_dir: Path | None = None,
    prior_projector_state_dir: Path | None = None,
    prior_adapter_sha256: str | None = None,
    prior_repair_prompts: Sequence[str] | None = None,
    prior_promotion_summary_json: Path | None = None,
    expected_prior_projector_state_sha256: str | None = None,
    expected_prior_projector_sidecar_sha256: str | None = None,
    expected_prior_repair_prompts_sha256: str | None = None,
    max_steps: int | None = None,
    iter_dir: Path,
    adapter_id: str | None = None,
    allow_cpu_execute: bool = False,
    worker_target: Callable[[str], None] = _phase2_train_spawn_worker,
) -> dict[str, Any]:
    """Execute Phase-2 training in a clean `spawn` child process and wait for full OS memory reclamation."""
    eff_iter_dir = Path(iter_dir)
    eff_iter_dir.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:10]
    req_path = eff_iter_dir / f".phase2_worker_request_{nonce}.json"
    report_path = eff_iter_dir / f".phase2_worker_report_{nonce}.json"
    error_path = eff_iter_dir / f".phase2_worker_error_{nonce}.json"

    request_payload = {
        "cfg": _serialize_rest_em_config(cfg),
        "iteration": int(iteration),
        "sft_examples": [asdict(x) for x in sft_examples],
        "dpo_pairs": [asdict(x) for x in dpo_pairs],
        "init_adapter_dir": str(init_adapter_dir) if init_adapter_dir is not None else None,
        "prior_projector_state_dir": (
            str(prior_projector_state_dir) if prior_projector_state_dir is not None else None
        ),
        "prior_adapter_sha256": prior_adapter_sha256,
        "prior_repair_prompts": list(prior_repair_prompts) if prior_repair_prompts is not None else None,
        "replay_prompts_sha256": expected_prior_repair_prompts_sha256,
        "prior_promotion_summary_json": (
            str(prior_promotion_summary_json) if prior_promotion_summary_json is not None else None
        ),
        "expected_prior_projector_state_sha256": expected_prior_projector_state_sha256,
        "expected_prior_projector_sidecar_sha256": expected_prior_projector_sidecar_sha256,
        "max_steps": max_steps,
        "iter_dir": str(eff_iter_dir),
        "adapter_id": adapter_id,
        "allow_cpu_execute": bool(allow_cpu_execute),
        "report_path": str(report_path),
        "error_path": str(error_path),
    }
    _write_json_atomic(req_path, request_payload)

    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(
        target=worker_target,
        args=(str(req_path),),
        name=f"phase2_train_iter{iteration}",
    )
    try:
        proc.start()
        try:
            proc.join()
        except BaseException:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
            raise

        exitcode = proc.exitcode
        if exitcode != 0 or not report_path.is_file():
            if error_path.is_file():
                try:
                    err_obj = json.loads(error_path.read_text(encoding="utf-8"))
                except Exception:
                    err_obj = {}
                exc_name = str(err_obj.get("exc_type") or "RuntimeError")
                exc_msg = str(err_obj.get("message") or f"Phase 2 child failed (exitcode={exitcode})")
                exc_cls = _SPAWN_RECONSTRUCTIBLE_EXCEPTIONS.get(exc_name, RuntimeError)
                raise exc_cls(exc_msg)
            raise RuntimeError(
                f"Isolated Phase 2 spawn training child failed without writing report "
                f"(pid={proc.pid}, exitcode={exitcode})"
            )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        iso = report.setdefault("phase2_process_isolation", {})
        iso["isolated_spawn_child"] = True
        iso["reaped_exitcode"] = int(exitcode)
        iso["reaped_before_vllm_restart"] = True
        return report
    finally:
        for tmp_f in (req_path, report_path, error_path):
            try:
                if tmp_f.exists():
                    tmp_f.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Spark vLLM Lifecycle Controller (Pause before GPU Training, Resume w/ LoRA)
# ---------------------------------------------------------------------------

class VLLMLifecycleController:
    """Manages Spark's single-GPU 128 GB memory handoff between vLLM serving and LoRA training (B07, B09, B11)."""

    def __init__(self, cfg: RestEMSparkConfig) -> None:
        self.cfg = cfg
        self._last_accepted_service: dict[str, Any] = {
            "adapter_dir": None,
            "lora_name": None,
            "model_name": cfg.served_model_name,
        }
        self._captured_container_spec: dict[str, Any] | None = None
        # B09: Immutable accepted base launch specification — NEVER overwritten when inspecting
        # a candidate container during rollback!
        self._accepted_launch_spec: dict[str, Any] | None = None

    def record_accepted_service(
        self,
        *,
        adapter_dir: Path | None,
        lora_name: str | None,
        model_name: str,
        launch_spec: Mapping[str, Any] | None = None,
    ) -> None:
        self._last_accepted_service = {
            "adapter_dir": adapter_dir,
            "lora_name": lora_name,
            "model_name": model_name,
        }
        if launch_spec is not None:
            self._accepted_launch_spec = json.loads(json.dumps(dict(launch_spec)))

    def inspect_live_vllm_container(
        self,
        *,
        exec_runner: Callable[..., Any] | None = None,
        verify_ownership: bool = True,
        save_as_accepted_spec: bool = False,
    ) -> dict[str, Any]:
        """Inspect currently running Spark vLLM container, capture full mounts/env/args/digest & verify ownership (B09)."""
        runner = exec_runner or subprocess.run
        proc = runner(
            ["docker", "inspect", self.cfg.vllm_container_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"found": False, "container_name": self.cfg.vllm_container_name, "ownership_verified": False}
        try:
            items = json.loads(proc.stdout)
            info = items[0] if isinstance(items, list) and items else {}
            cfg_blk = info.get("Config") or {}
            state_blk = info.get("State") or {}
            host_cfg = info.get("HostConfig") or {}
            mounts = info.get("Mounts") or []
            image_str = str(cfg_blk.get("Image") or "")
            cmd_list = [str(x) for x in (cfg_blk.get("Cmd") or [])]
            entry_list = [str(x) for x in (cfg_blk.get("Entrypoint") or [])]
            env_list = [str(x) for x in (cfg_blk.get("Env") or [])]
            binds = [str(x) for x in (host_cfg.get("Binds") or [])]

            # Verify this container actually belongs to vLLM serving (refuse pausing unrelated containers!)
            joined_sig = " ".join([image_str] + entry_list + cmd_list).lower()
            is_vllm_service = (
                "vllm" in joined_sig
                or self.cfg.served_model_name.lower() in joined_sig
                or self.cfg.vllm_model_path.lower() in joined_sig
            )
            snapshot = {
                "found": True,
                "container_id": info.get("Id"),
                "container_name": self.cfg.vllm_container_name,
                "running": bool(state_blk.get("Running")),
                "ownership_verified": bool(is_vllm_service),
                "image": image_str,
                "image_id": info.get("Image"),
                "entrypoint": entry_list,
                "cmd": cmd_list,
                "env": env_list,
                "mounts": mounts,
                "binds": binds,
                "network_mode": host_cfg.get("NetworkMode"),
                "ipc_mode": host_cfg.get("IpcMode"),
                "restorable_spec": {
                    "image": image_str or self.cfg.vllm_image,
                    "image_digest": info.get("Image"),
                    "entrypoint": entry_list,
                    "cmd": cmd_list,
                    "env": env_list,
                    "mounts": mounts,
                    "binds": binds,
                    "network_mode": host_cfg.get("NetworkMode") or "host",
                    "ipc_mode": host_cfg.get("IpcMode") or "host",
                },
            }
            if verify_ownership and not is_vllm_service:
                raise RuntimeError(
                    f"Container {self.cfg.vllm_container_name!r} failed vLLM ownership verification "
                    f"(image={image_str!r}, cmd={cmd_list[:6]!r}); refusing to pause unowned service (B09)"
                )
            self._captured_container_spec = snapshot
            # B09: Preserve initial accepted launch spec immutably; only record when none captured yet
            # or explicitly requested via save_as_accepted_spec=True (NEVER overwritten by candidate inspection!).
            if save_as_accepted_spec or self._accepted_launch_spec is None:
                self._accepted_launch_spec = json.loads(json.dumps(snapshot["restorable_spec"]))
            return snapshot
        except RuntimeError:
            raise
        except Exception as exc:
            return {
                "found": False,
                "container_name": self.cfg.vllm_container_name,
                "ownership_verified": False,
                "error": str(exc),
            }

    @staticmethod
    def _read_linux_mem_available_gb() -> float | None:
        meminfo = Path("/proc/meminfo")
        if not meminfo.is_file():
            return None
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(float(parts[1]) * 1024.0 / 1e9, 2)
        except Exception:
            return None
        return None

    def pause_vllm(
        self,
        *,
        wait_timeout_sec: int = 60,
        max_gpu_used_mb: float | None = None,
        min_mem_available_gb: float | None = None,
        poll_interval_sec: float = 1.0,
        allow_missing_container: bool = False,
        exec_runner: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Verify ownership, stop & remove vLLM container, and enforce measured GPU/system headroom threshold (B09)."""
        runner = exec_runner or subprocess.run
        eff_max_gpu_mb = (
            float(max_gpu_used_mb)
            if max_gpu_used_mb is not None
            else float(self.cfg.vllm_pause_max_gpu_used_mb)
        )
        eff_min_mem_gb = (
            float(min_mem_available_gb)
            if min_mem_available_gb is not None
            else float(self.cfg.vllm_min_mem_available_gb)
        )

        # B09: Positively verify owned container BEFORE stopping/removing — NEVER blindly stop/rm on inspect failure!
        # Preserve accepted_launch_spec immutably when removing a rejected candidate!
        pre_snapshot = self.inspect_live_vllm_container(
            exec_runner=runner,
            verify_ownership=True,
            save_as_accepted_spec=False,
        )
        stop_rc = 0
        if not pre_snapshot.get("found") or not pre_snapshot.get("ownership_verified"):
            if not allow_missing_container:
                raise RuntimeError(
                    f"Refusing to stop/remove {self.cfg.vllm_container_name!r}: container inspect failed or "
                    f"ownership could not be verified ({pre_snapshot!r}) (B09)"
                )
            container_gone = True
        else:
            proc = runner(
                ["docker", "stop", self.cfg.vllm_container_name],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            stop_rc = int(proc.returncode)
            runner(
                ["docker", "rm", "-f", self.cfg.vllm_container_name],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            deadline = time.monotonic() + wait_timeout_sec
            container_gone = False
            while True:
                chk = runner(
                    ["docker", "inspect", self.cfg.vllm_container_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if chk.returncode != 0:
                    container_gone = True
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(min(poll_interval_sec, 1.0))
            if not container_gone:
                raise TimeoutError(
                    f"vLLM container {self.cfg.vllm_container_name!r} failed to exit within {wait_timeout_sec}s"
                )

        # Poll GPU memory release & usable headroom threshold before admitting GPU training (B09)!
        # Require AT LEAST ONE actual memory reading; if both GPU & system readings are unavailable, fail closed!
        deadline = time.monotonic() + wait_timeout_sec
        gpu_used_mb: float | None = None
        mem_avail_gb: float | None = None
        headroom_ok = False
        while True:
            smi = runner(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            gpu_used_mb = None
            if smi.returncode == 0 and smi.stdout.strip():
                try:
                    gpu_used_mb = float(smi.stdout.strip().splitlines()[0].strip())
                except ValueError:
                    gpu_used_mb = None
            mem_avail_gb = self._read_linux_mem_available_gb()

            has_any_reading = (gpu_used_mb is not None) or (mem_avail_gb is not None)
            gpu_ok = gpu_used_mb is None or gpu_used_mb <= eff_max_gpu_mb
            mem_ok = mem_avail_gb is None or mem_avail_gb >= eff_min_mem_gb
            if has_any_reading and gpu_ok and mem_ok:
                headroom_ok = True
                break
            if time.monotonic() >= deadline:
                break
            time.sleep(min(poll_interval_sec, 1.0))

        if not headroom_ok:
            raise RuntimeError(
                f"GPU/memory headroom threshold NOT verified (headroom_verified=False) after pausing "
                f"{self.cfg.vllm_container_name!r}: gpu_used_mb={gpu_used_mb} (max={eff_max_gpu_mb}), "
                f"mem_avail_gb={mem_avail_gb} (min={eff_min_mem_gb}) (B09)"
            )

        return {
            "action": "pause_vllm",
            "stop_rc": stop_rc,
            "container_removed": container_gone,
            "pre_pause_snapshot": pre_snapshot,
            "gpu_memory_used_mb": gpu_used_mb,
            "mem_available_gb": mem_avail_gb,
            "max_gpu_used_mb_threshold": eff_max_gpu_mb,
            "min_mem_available_gb_threshold": eff_min_mem_gb,
            "headroom_verified": headroom_ok,
        }

    def build_start_vllm_command(
        self,
        *,
        adapter_dir: Path | None = None,
        lora_name: str = "fortress-sec",
        captured_spec: Mapping[str, Any] | None = None,
    ) -> list[str]:
        """Build proven Spark vLLM launch command with pinned image, snapshot path, and host mount mapping (B07, B09).

        When `captured_spec` is provided (from `inspect_live_vllm_container()["restorable_spec"]`) and
        `adapter_dir is None`, restores the exact captured container mounts, env, image digest,
        entrypoint, and args!
        """
        if captured_spec is not None and adapter_dir is None:
            net_mode = str(captured_spec.get("network_mode") or "host")
            ipc_mode = str(captured_spec.get("ipc_mode") or "host")
            cmd: list[str] = [
                "docker",
                "run",
                "-d",
                "--name",
                self.cfg.vllm_container_name,
                "--gpus",
                "all",
                f"--ipc={ipc_mode}",
                "--network",
                net_mode,
            ]
            binds = [str(b) for b in (captured_spec.get("binds") or []) if str(b).strip()]
            if binds:
                for b in binds:
                    cmd.extend(["-v", b])
            else:
                for m in captured_spec.get("mounts") or []:
                    if isinstance(m, Mapping) and m.get("Source") and m.get("Destination"):
                        mode_suffix = ":ro" if m.get("RW") is False else ""
                        cmd.extend(["-v", f"{m['Source']}:{m['Destination']}{mode_suffix}"])
            for env_kv in captured_spec.get("env") or []:
                s_env = str(env_kv)
                if "=" in s_env:
                    cmd.extend(["-e", s_env])
            ep_list = [str(x) for x in (captured_spec.get("entrypoint") or []) if str(x).strip()]
            if ep_list:
                cmd.extend(["--entrypoint", ep_list[0]])
            img_ref = str(captured_spec.get("image_digest") or captured_spec.get("image") or self.cfg.vllm_image)
            cmd.append(img_ref)
            if len(ep_list) > 1:
                cmd.extend(ep_list[1:])
            cmd.extend(str(x) for x in (captured_spec.get("cmd") or []))
            return cmd

        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            self.cfg.vllm_container_name,
            "--gpus",
            "all",
            "--ipc=host",
            "--network",
            "host",
            "-v",
            f"{self.cfg.hf_cache_dir}:{self.cfg.container_hf_cache_dir}",
            "-e",
            f"HF_HOME={self.cfg.container_hf_cache_dir}",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "VLLM_USE_RUST_FRONTEND=1",
        ]
        if adapter_dir is not None:
            host_adapter_path = map_path_for_docker_host(
                adapter_dir,
                container_prefix=self.cfg.container_workspace_dir,
                host_prefix=self.cfg.host_workspace_dir,
            )
            cmd.extend(["-v", f"{host_adapter_path}:/adapters/{lora_name}:ro"])
        cmd.extend(
            [
                self.cfg.vllm_image,
                self.cfg.vllm_model_path,
                "--served-model-name",
                self.cfg.served_model_name,
                "--trust-remote-code",
                "--dtype",
                "bfloat16",
                "--enable-prefix-caching",
                "--max-model-len",
                str(self.cfg.vllm_max_model_len),
                "--gpu-memory-utilization",
                f"{self.cfg.vllm_gpu_memory_utilization:.2f}",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen4",
                "--reasoning-parser",
                "qwen4",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        )
        if self.cfg.vllm_language_model_only:
            cmd.append("--language-model-only")
        if self.cfg.vllm_engram_disk_offload:
            cmd.extend(["--engram-config", '{"disk_offload": true}'])
        if adapter_dir is not None:
            cmd.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    str(self.cfg.lora.r),
                    "--lora-modules",
                    f"{lora_name}=/adapters/{lora_name}",
                ]
            )
        return cmd

    def start_vllm_and_wait(
        self,
        *,
        adapter_dir: Path | None = None,
        lora_name: str = "fortress-sec",
        captured_spec: Mapping[str, Any] | None = None,
        timeout_sec: int = 300,
        verify_completion_probe: bool = True,
        exec_runner: Callable[..., Any] | None = None,
        http_get: Callable[..., Any] | None = None,
        http_post: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Start vLLM and verify BOTH `/v1/models` exact alias AND optional candidate completion probe (B09)."""
        import httpx

        runner = exec_runner or subprocess.run
        get_fn = http_get or httpx.get
        post_fn = http_post or httpx.post
        expected_alias = lora_name if adapter_dir is not None else self.cfg.served_model_name

        cmd = self.build_start_vllm_command(
            adapter_dir=adapter_dir,
            lora_name=lora_name,
            captured_spec=captured_spec,
        )
        proc = runner(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start vLLM container: {proc.stderr.strip()}")
        deadline = time.monotonic() + timeout_sec
        base = self.cfg.vllm_base_url.rstrip("/")
        models_url = base + "/models"
        last_seen_ids: list[str] = []
        while time.monotonic() < deadline:
            try:
                r = get_fn(models_url, timeout=5.0)
                if r.status_code == 200:
                    payload = r.json()
                    model_ids = [
                        str(m.get("id"))
                        for m in (payload.get("data") or [])
                        if isinstance(m, Mapping) and m.get("id")
                    ]
                    last_seen_ids = model_ids
                    if expected_alias in model_ids:
                        probe_ok = True
                        probe_model_seen = ""
                        probe_text_preview = ""
                        if verify_completion_probe:
                            pr = post_fn(
                                base + "/chat/completions",
                                json={
                                    "model": expected_alias,
                                    "messages": [{"role": "user", "content": "Reply with OK"}],
                                    "max_tokens": 16,
                                    "temperature": 0.0,
                                    "chat_template_kwargs": {"enable_thinking": False},
                                },
                                timeout=30.0,
                            )
                            if pr.status_code != 200:
                                raise RuntimeError(
                                    f"vLLM completion probe failed for expected alias {expected_alias!r} "
                                    f"(HTTP {pr.status_code})"
                                )
                            # B11: Never accept bare HTTP 200 `{}`! Require non-empty completion text + matching `model`!
                            try:
                                p_json = pr.json()
                            except Exception as exc:
                                raise RuntimeError(
                                    f"vLLM completion probe returned non-JSON body for {expected_alias!r}: {exc}"
                                ) from exc
                            if not isinstance(p_json, Mapping):
                                raise RuntimeError(
                                    f"vLLM completion probe returned non-object JSON for {expected_alias!r}"
                                )
                            probe_model_seen = str(p_json.get("model") or "").strip()
                            if probe_model_seen != expected_alias:
                                raise RuntimeError(
                                    f"vLLM completion probe model mismatch: expected {expected_alias!r}, "
                                    f"got {probe_model_seen!r} (B11)"
                                )
                            choices = p_json.get("choices")
                            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                                raise RuntimeError(
                                    f"vLLM completion probe missing choices[0] for {expected_alias!r} (B11)"
                                )
                            msg_obj = choices[0].get("message")
                            txt = ""
                            if isinstance(msg_obj, Mapping):
                                txt = str(msg_obj.get("content") or msg_obj.get("reasoning_content") or msg_obj.get("reasoning") or "").strip()
                            if not txt:
                                txt = str(choices[0].get("text") or "").strip()
                            if not txt:
                                raise RuntimeError(
                                    f"vLLM completion probe returned empty completion text for {expected_alias!r} (B11)"
                                )
                            probe_text_preview = txt[:64]
                        return {
                            "action": "start_vllm",
                            "healthy": True,
                            "expected_alias": expected_alias,
                            "served_model_ids": model_ids,
                            "completion_probe_ok": probe_ok,
                            "completion_probe_model": probe_model_seen,
                            "completion_probe_preview": probe_text_preview,
                            "models": payload,
                        }
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(3.0)
        raise TimeoutError(
            f"vLLM endpoint {models_url} did not serve expected alias {expected_alias!r} "
            f"within {timeout_sec}s (last_seen={last_seen_ids})"
        )

    def rollback_to_last_accepted(
        self,
        *,
        timeout_sec: int = 300,
        exec_runner: Callable[..., Any] | None = None,
        http_get: Callable[..., Any] | None = None,
        http_post: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Restore and verify the last accepted vLLM service using the immutable accepted launch spec (B09)."""
        # Capture immutable reference BEFORE pausing the rejected candidate so rollback NEVER uses candidate spec!
        prev_adapter = self._last_accepted_service.get("adapter_dir")
        prev_lora = self._last_accepted_service.get("lora_name") or "fortress-sec"
        accepted_restorable = (
            json.loads(json.dumps(self._accepted_launch_spec))
            if (prev_adapter is None and isinstance(self._accepted_launch_spec, Mapping))
            else None
        )
        self.pause_vllm(allow_missing_container=True, exec_runner=exec_runner)
        res = self.start_vllm_and_wait(
            adapter_dir=prev_adapter,
            lora_name=prev_lora,
            captured_spec=accepted_restorable,
            timeout_sec=timeout_sec,
            verify_completion_probe=True,
            exec_runner=exec_runner,
            http_get=http_get,
            http_post=http_post,
        )
        if not res.get("healthy") or not res.get("completion_probe_ok"):
            raise RuntimeError(
                f"vLLM rollback service restoration verification FAILED: {res!r} (B09)"
            )
        return {
            "action": "rollback_to_last_accepted",
            "verified_restored": True,
            "restored_from_captured_spec": accepted_restorable is not None,
            "restored_model": self._last_accepted_service.get("model_name"),
            "restored_adapter_dir": str(prev_adapter) if prev_adapter else None,
            "start_result": res,
        }


# ---------------------------------------------------------------------------
# B12: Fail-Fast Retention Baseline Validation & Dual-Limit Compatibility
# ---------------------------------------------------------------------------

def validate_retention_baseline_fail_fast(
    baseline_json: Path,
    *,
    expected_humaneval_limit: int,
    expected_gsm8k_limit: int,
    expected_base_revision: str | None = None,
    gate_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validate measured `eval_retention.py` baseline JSON & limit compatibility BEFORE rollouts (B12).

    Uses the EXACT SAME shared schema validator (`lever_b.eval_retention.validate_measured_retention_baseline`)
    as `eval_retention.py` so a real serialized `eval_retention.py` baseline passes with ZERO key mismatch!
    """
    validated = validate_measured_retention_baseline(
        baseline_json,
        expected_humaneval_limit=expected_humaneval_limit,
        expected_gsm8k_limit=expected_gsm8k_limit,
        expected_base_revision=expected_base_revision,
    )
    he_total = int(validated["humaneval_total"])
    gsm_total = int(validated["gsm8k_total"])

    fn = gate_fn or invoke_retention_gate
    sig = inspect.signature(fn)
    supports_independent = "humaneval_limit" in sig.parameters and "gsm8k_limit" in sig.parameters
    full_default_pair = he_total == 164 and gsm_total >= 1300
    if not supports_independent and he_total != gsm_total and not full_default_pair:
        raise ValueError(
            f"Baseline uses independent counts (humaneval_total={he_total}, gsm8k_total={gsm_total}) "
            "but invoke_retention_gate does not yet accept separate humaneval_limit/gsm8k_limit arguments. "
            "Refusing to launch rollouts with a guaranteed count-mismatch failure (B12)."
        )

    return {
        **validated,
        "supports_independent_limits": supports_independent,
    }


def invoke_retention_gate_compat(
    *,
    baseline_json: Path,
    base_url: str,
    model: str,
    hf_cache: Path,
    max_drop_pp: float,
    humaneval_limit: int,
    gsm8k_limit: int,
    report_out: Path,
    expected_model_id: str,
    adapter_id: str,
    adapter_sha256: str,
    adapter_dir: Path,
    base_model_id: str,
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
    gate_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Invoke `lever_b.train_rlvr_recipe.invoke_retention_gate` forwarding ALL identity, sandbox & 164/100 args (B07, B11, B12, B13)."""
    fn = gate_fn or invoke_retention_gate
    sig = inspect.signature(fn)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs: dict[str, Any] = {
        "baseline_json": baseline_json,
        "base_url": base_url,
        "model": model,
        "hf_cache": hf_cache,
        "max_drop_pp": max_drop_pp,
        "report_out": report_out,
        "expected_model_id": expected_model_id,
        "adapter_id": adapter_id,
        "adapter_sha256": adapter_sha256,
        "adapter_dir": adapter_dir,
        "base_model_id": base_model_id,
        "require_fresh_report": True,
    }
    canonical_probe_sha: str | None = None
    if base_probe_response_sha256 is not None:
        from lever_b.eval_retention import canonicalize_sha256_hex

        canonical_probe_sha = canonicalize_sha256_hex(
            base_probe_response_sha256,
            field_name="base_probe_response_sha256",
        )
    optional_forward = {
        "base_revision": base_revision,
        "expected_target_modules": expected_target_modules,
        "sandbox_mode": sandbox_mode,
        "sandbox_docker_image": sandbox_docker_image,
        "sandbox_scratch_root": sandbox_scratch_root,
        "container_workspace_dir": container_workspace_dir,
        "host_workspace_dir": host_workspace_dir,
        "candidate_probe_prompt": candidate_probe_prompt,
        "base_probe_response_sha256": canonical_probe_sha,
        "require_candidate_probe_diff": require_candidate_probe_diff,
    }
    for ok_key, ok_val in optional_forward.items():
        if accepts_var_kw or ok_key in sig.parameters:
            if ok_val is not None and (ok_key != "require_candidate_probe_diff" or ok_val is True):
                kwargs[ok_key] = ok_val
            elif ok_key == "sandbox_mode":
                kwargs[ok_key] = sandbox_mode

    if "humaneval_limit" in sig.parameters and "gsm8k_limit" in sig.parameters:
        kwargs["humaneval_limit"] = humaneval_limit
        kwargs["gsm8k_limit"] = gsm8k_limit
    elif humaneval_limit == gsm8k_limit:
        kwargs["limit"] = humaneval_limit
    elif humaneval_limit == 164 and gsm8k_limit >= 1300:
        kwargs["limit"] = None
    else:
        raise ValueError(
            f"Cannot pass independent limits humaneval={humaneval_limit}, gsm8k={gsm8k_limit} "
            "to legacy single-limit invoke_retention_gate (B12)"
        )
    return fn(**kwargs)


def check_final_heldout_unlock_eligibility(
    *,
    split_manifest_path: Path | str,
    dev20_eval_receipt: Mapping[str, Any],
    retention_receipt: Mapping[str, Any],
    expected_split_sha256: str | None = APPROVED_SPLIT_MANIFEST_SHA256,
    expected_adapter_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify cryptographic eligibility before unlocking `heldout170` final evaluation (B15)."""
    split = verify_split_manifest(
        split_manifest_path,
        expected_split_sha256=expected_split_sha256,
        require_locked=True,
    )
    unlock = verify_final_eval_unlock_receipt(
        split,
        dev20_eval_receipt=dev20_eval_receipt,
        retention_receipt=retention_receipt,
        expected_adapter_sha256=expected_adapter_sha256,
    )
    assert_eval_split_allowed(
        split,
        split["heldout170"],
        allow_heldout_final_eval=True,
        require_known_ids=True,
        require_locked=True,
        require_unlock_receipts=True,
        dev20_eval_receipt=dev20_eval_receipt,
        retention_receipt=retention_receipt,
        expected_adapter_sha256=expected_adapter_sha256,
    )
    return unlock


# ---------------------------------------------------------------------------
# Phase 3: Strict Anti-Overfitting Gate + Spark Orchestration (--dry-run / --execute)
# ---------------------------------------------------------------------------

def load_real_oss_corpus(corpus_jsonl: Path, *, require_prevalidation: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in corpus_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if require_prevalidation:
            validate_executable_release_task(rec, require_prevalidation=True)
        else:
            validate_real_oss_task(rec)
        records.append(rec)
    if not records:
        raise ValueError(f"Corpus {corpus_jsonl} is empty")
    return records


def _load_verified_training_corpus(
    cfg: RestEMSparkConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Single-byte verified release loader closing B01 & M11 (zero TOCTOU, fail-closed on ALL paths!).

    Normalizes `--corpus` and sidecar paths via `Path.resolve()` and requires a verified release
    manifest, matching prevalidation report, strict dual decontamination certificate, and
    `VERIFIED_EXECUTABLE` prevalidation status on EVERY row regardless of path spelling.
    """
    if not cfg.require_prevalidation:
        raise ValueError(
            "Training corpus admission requires prevalidation (`require_prevalidation=True`); "
            "uncertified seed corpora cannot be admitted (B01/M11)."
        )
    if not cfg.release_manifest_path:
        raise ValueError(
            f"Training corpus {cfg.corpus_path} cannot be admitted without a verified "
            "--release-manifest (B01/M11)."
        )
    if not cfg.prevalidation_report_path:
        raise ValueError(
            f"Training corpus {cfg.corpus_path} cannot be admitted without a verified "
            "--prevalidation-report (B01/M11)."
        )

    tasks, release_receipt, decontam = verify_and_load_verified_release(
        corpus_path=Path(cfg.corpus_path).resolve(),
        manifest_path=Path(cfg.dual_manifest_path).resolve(),
        certificate_path=Path(cfg.dual_certificate_path).resolve(),
        release_manifest_path=Path(cfg.release_manifest_path).resolve(),
        prevalidation_report_path=Path(cfg.prevalidation_report_path).resolve(),
        require_prevalidation=True,
        require_strict_package_check=True,
        require_all_benchmarks=True,
        require_release_manifest=True,
        require_prevalidation_report=True,
    )
    if release_receipt is None:
        raise ValueError("Verified release manifest receipt was unexpectedly None (B01/M11).")
    if not all(
        isinstance(t.get("prevalidation"), Mapping)
        and t["prevalidation"].get("status") == "VERIFIED_EXECUTABLE"
        for t in tasks
    ):
        raise ValueError(
            f"Corpus {cfg.corpus_path} contains rows without status='VERIFIED_EXECUTABLE' (B01/M11)."
        )
    return tasks, release_receipt, decontam


def estimate_spark_rest_em_memory_gb(cfg: RestEMSparkConfig) -> dict[str, Any]:
    """Unified dry-run memory budget derived directly from `lever_b.estimate_qwen4_memory_budget()` (B08).

    Guarantees 100% numeric parity between the ReST^EM orchestrator (`run_rest_em_spark.py`) and
    the Spark trainer (`train_rlvr_recipe.py`), and reports both steady-state resident memory and
    pre-offload load/conversion peak memory explicitly.
    """
    budget = estimate_qwen4_memory_budget(
        quantization=cfg.quantization,
        expert_storage=cfg.resolved_expert_storage(),
        engram_storage=cfg.resolved_engram_storage(),
        optimizer_type=cfg.optimizer_type,
        chunked_logits=(cfg.quantization == "nf4" or cfg.resolved_engram_storage() == "mmap_disk"),
        gradient_checkpointing=cfg.gradient_checkpointing,
        batch_size=1,
        seq_len=cfg.max_seq_tokens,
        lora_rank=cfg.lora.r,
        max_memory_gb=cfg.max_memory_gb,
        fail_closed=False,
    )
    out = dict(budget)
    out.update(
        {
            "phase1_rollout_vllm_gb": 106.0,
            "phase2_training_base_weights_gb": budget["base_weights_gb"],
            "phase2_training_lora_optimizer_gb": budget["lora_and_optimizer_gb"],
            "phase2_training_activations_gb": budget["activations_and_kv_gb"],
            "vllm_paused_during_phase2": True,
        }
    )
    return out


def run_dry_run(
    cfg: RestEMSparkConfig,
    *,
    plan_out: Path | None = None,
    init_adapter_dir: Path | None = None,
    prior_projector_state_dir: Path | None = None,
    prior_adapter_sha256: str | None = None,
    prior_repair_prompts_json: Path | None = None,
    prior_promotion_summary_json: Path | None = None,
    start_iteration: int = 1,
) -> dict[str, Any]:
    """100% offline CPU-only preflight validating release receipt, certs, split lock, DPO pairing & SFT+DPO math (B01, B15, m01)."""
    warm_start_bundle = validate_and_load_warm_start_artifacts(
        cfg,
        start_iteration=start_iteration,
        init_adapter_dir=init_adapter_dir,
        prior_projector_state_dir=prior_projector_state_dir,
        prior_adapter_sha256=prior_adapter_sha256,
        prior_repair_prompts_json=prior_repair_prompts_json,
        prior_promotion_summary_json=prior_promotion_summary_json,
    )
    # 1. Fail-closed single-byte verified corpus + release manifest + dual decontamination verification (B01, M11)
    tasks, release_receipt, decontam = _load_verified_training_corpus(cfg)

    # 2. Fail-closed pinned dev20/heldout170 Split Manifest verification + lock enforcement (B15)
    split = verify_split_manifest(
        cfg.split_manifest_path,
        expected_split_sha256=cfg.expected_split_sha256,
        require_locked=True,
    )
    assert_eval_split_allowed(
        split,
        split["dev20"],
        allow_heldout_final_eval=False,
        require_known_ids=True,
        require_locked=True,
    )

    # 3. Smoke-test 4-class rollout grading + strict verified-negative Paired DPO builder on real corpus task #0
    sample = tasks[0]
    prompt = format_rlvr_task_prompt(sample)
    alt_fail_diff_1 = sample["code_diff"] + "\n# simulated candidate failure 1 (unit regression)\n"
    alt_fail_diff_2 = sample["code_diff"] + "\n# simulated candidate failure 2 (security test fail)\n"
    sim_trajs = [
        RolloutTrajectory(
            task_id=sample["task_id"],
            iteration=1,
            rollout_idx=0,
            temperature=0.2,
            seed=42,
            prompt=prompt,
            response_trace=f"```diff\n{sample['code_diff']}\n```",
            candidate_diff=sample["code_diff"],
            grade=score_trajectory_grade(
                candidate_diff=sample["code_diff"],
                security_test_pass=True,
                unit_test_pass=True,
                max_changed_lines=cfg.max_changed_lines,
            ),
        ),
        RolloutTrajectory(
            task_id=sample["task_id"],
            iteration=1,
            rollout_idx=1,
            temperature=0.50,
            seed=43,
            prompt=prompt,
            response_trace=f"```diff\n{alt_fail_diff_1}\n```",
            candidate_diff=alt_fail_diff_1,
            grade=score_trajectory_grade(
                candidate_diff=alt_fail_diff_1,
                security_test_pass=True,
                unit_test_pass=False,
                max_changed_lines=cfg.max_changed_lines,
                verdict_evidence={
                    "has_log_evidence": True,
                    "security_failed_count": 0,
                    "unit_failed_count": 1,
                    "security_error_count": 0,
                    "unit_error_count": 0,
                    "collection_error_detected": False,
                },
            ),
        ),
        RolloutTrajectory(
            task_id=sample["task_id"],
            iteration=1,
            rollout_idx=2,
            temperature=0.75,
            seed=44,
            prompt=prompt,
            response_trace=f"```diff\n{alt_fail_diff_2}\n```",
            candidate_diff=alt_fail_diff_2,
            grade=score_trajectory_grade(
                candidate_diff=alt_fail_diff_2,
                security_test_pass=False,
                unit_test_pass=True,
                max_changed_lines=cfg.max_changed_lines,
                verdict_evidence={
                    "has_log_evidence": True,
                    "security_failed_count": 1,
                    "unit_failed_count": 0,
                    "security_error_count": 0,
                    "unit_error_count": 0,
                    "collection_error_detected": False,
                },
            ),
        ),
        # Invalid submission (touches test file): MUST be excluded from strict DPO!
        RolloutTrajectory(
            task_id=sample["task_id"],
            iteration=1,
            rollout_idx=3,
            temperature=0.90,
            seed=45,
            prompt=prompt,
            response_trace="```diff\n--- a/tests/test_sec.py\n+++ b/tests/test_sec.py\n@@ -1 +1 @@\n-assert False\n+assert True\n```",
            candidate_diff="--- a/tests/test_sec.py\n+++ b/tests/test_sec.py\n@@ -1 +1 @@\n-assert False\n+assert True\n",
            grade=score_trajectory_grade(
                candidate_diff="--- a/tests/test_sec.py\n+++ b/tests/test_sec.py\n@@ -1 +1 @@\n-assert False\n+assert True\n",
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=cfg.max_changed_lines,
            ),
        ),
        # Infra error: MUST be excluded unconditionally from SFT & DPO!
        RolloutTrajectory(
            task_id=sample["task_id"],
            iteration=1,
            rollout_idx=4,
            temperature=1.00,
            seed=46,
            prompt=prompt,
            response_trace="[INFRA_ERROR] simulated_timeout",
            candidate_diff="",
            grade=score_trajectory_grade(
                candidate_diff="",
                security_test_pass=False,
                unit_test_pass=False,
                max_changed_lines=cfg.max_changed_lines,
                infra_error="simulated_timeout",
            ),
        ),
    ]
    sft_ex, dpo_pairs, pair_stats = build_sft_and_dpo_datasets(
        sim_trajs,
        max_sft_per_task=cfg.max_sft_per_task,
        max_dpo_pairs_per_task=cfg.max_dpo_pairs_per_task,
        strict_verified_negatives_only=True,
        dedup_by_patch_sha=True,
        shuffle_seed=cfg.seed,
    )
    loss_smoke = compute_combined_sft_dpo_loss_scalar(
        policy_chosen_logp=-12.0,
        policy_rejected_logp=-18.0,
        ref_chosen_logp=-14.0,
        ref_rejected_logp=-17.0,
        sft_chosen_mean_logp=-0.45,
        beta=cfg.dpo_beta,
        dpo_kl_scale=cfg.dpo_kl_scale,
    )

    by_lang: dict[str, int] = {}
    for t in tasks:
        by_lang[t["language"]] = by_lang.get(t["language"], 0) + 1

    vllm_ctl = VLLMLifecycleController(cfg)
    mem_est = estimate_spark_rest_em_memory_gb(cfg)
    summary = {
        "mode": "DRY_RUN_CPU_ONLY",
        "model_id": cfg.model_id,
        "model_revision": cfg.model_revision,
        "vllm_model_path": cfg.vllm_model_path,
        "served_model_name": cfg.served_model_name,
        "blas_environment": capture_blas_environment(),
        "iterations": cfg.iterations,
        "rollout_k": cfg.rollout_k,
        "temperature_schedule": list(cfg.temperature_schedule),
        "corpus": {
            "path": cfg.corpus_path,
            "release_manifest_path": cfg.release_manifest_path,
            "release_sha256": (release_receipt or {}).get("release_sha256"),
            "corpus_sha256": decontam.get("corpus_sha256"),
            "total_tasks": len(tasks),
            "unique_repos": len({t["repo_slug"] for t in tasks}),
            "by_language": by_lang,
            "all_prevalidated_executable": all(
                isinstance(t.get("prevalidation"), Mapping) and t["prevalidation"].get("status") == "VERIFIED_EXECUTABLE"
                for t in tasks
            ),
        },
        "dual_decontamination": decontam,
        "split_guard": {
            "split_sha256": split["split_sha256"],
            "pinned_expected_split_sha256": cfg.expected_split_sha256,
            "dev20_count": split["dev20_count"],
            "heldout170_count": split["heldout170_count"],
            "heldout_locked": split["heldout_locked"],
            "unlock_policy": split["unlock_policy"],
            "requires_dev20_and_retention_receipts": True,
        },
        "memory_estimate": mem_est,
        "memory_estimate_basis": (
            f"DRY-RUN ESTIMATE ONLY: derived directly from lever_b.estimate_qwen4_memory_budget() "
            f"(quantization={mem_est['quantization']}, experts={mem_est['expert_storage']} "
            f"{mem_est['per_family_breakdown_gb']['routed_experts_gb']:.2f} GB, "
            f"engram={mem_est['engram_storage']} {mem_est['per_family_breakdown_gb']['engram_ngram_gb']:.2f} GB resident -> "
            f"{mem_est['estimated_peak_gb']:.2f} GB steady-state peak, "
            f"pre-offload load/conversion peak ~{mem_est['load_and_conversion_peak_gb']:.2f} GB; "
            "run --execute on Spark for measured CUDA allocated/reserved GiB + /proc/meminfo MemAvailable)."
        ),
        "dpo_sft_smoke_check": {
            "sample_task_id": sample["task_id"],
            "dataset_stats": pair_stats,
            "sft_count": len(sft_ex),
            "dpo_pair_count": len(dpo_pairs),
            "combined_loss_smoke": loss_smoke,
        },
        "dry_run_verification_scope": {
            "verified_locally_cpu_only": [
                "corpus_release_integrity",
                "dual_decontamination_certificate",
                "split_manifest_pin_and_lock",
                "schema_check",
                "pairing_check",
                "scalar_loss_check",
                "vllm_launch_command_render",
            ],
            "not_verified_pending_spark_gpu": [
                "live_vllm_serving_and_completion_probe",
                "live_docker_rollout_and_fresh_grader_execution",
                "live_cuda_peak_memory_measurement",
                "live_qlora_wonm_v3_training_and_iter2_merge",
                "live_humaneval_164_gsm8k_100_retention_gate",
            ],
        },
        "retention_gate_spec": {
            "humaneval_tasks": cfg.humaneval_limit,
            "gsm8k_tasks": cfg.gsm8k_limit,
            "max_drop_pp": cfg.retention_max_drop_pp,
            "identity_bound": True,
            "fail_fast_baseline_validation": True,
            "evaluator": (
                f"lever_b/eval_retention.py --enforce-gate --humaneval-limit {cfg.humaneval_limit} "
                f"--gsm8k-limit {cfg.gsm8k_limit} --expected-model-id <alias> --adapter-id <id> --adapter-sha256 <sha>"
            ),
        },
        "vllm_iter1_serve_cmd_preview": " ".join(
            vllm_ctl.build_start_vllm_command(
                adapter_dir=Path(cfg.output_dir) / "run_<id>" / "iter_1" / "candidate_adapter",
                lora_name="fortress-sec-iter1-<sha8>",
            )
        ),
        "start_iteration": start_iteration,
        "warm_start": warm_start_bundle["report"],
        "experts_implementation": cfg.experts_implementation,
        "wonm_consolidation": cfg.resolved_wonm_consolidation_params(),
    }
    if plan_out is not None:
        plan_out.parent.mkdir(parents=True, exist_ok=True)
        plan_out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def run_execute(
    cfg: RestEMSparkConfig,
    *,
    retention_baseline_json: Path,
    max_tasks: int | None = None,
    max_train_steps: int | None = None,
    manage_vllm_lifecycle: bool = True,
    allow_cpu_execute: bool = False,
    resume_rollouts_ledger: Path | None = None,
    init_adapter_dir: Path | None = None,
    prior_projector_state_dir: Path | None = None,
    prior_adapter_sha256: str | None = None,
    prior_repair_prompts_json: Path | None = None,
    prior_promotion_summary_json: Path | None = None,
    start_iteration: int = 1,
    rollout_model_name: str | None = None,
    isolate_phase2_subprocess: bool | None = None,
) -> dict[str, Any]:
    """Execute the full multi-iteration ReST^EM + Paired DPO + WONM v3 pipeline on DGX Spark."""
    if max_train_steps is not None and max_train_steps <= 0:
        raise ValueError(f"--max-train-steps must be > 0, got {max_train_steps!r}")
    if max_tasks is not None and max_tasks <= 0:
        raise ValueError(f"--max-tasks must be > 0, got {max_tasks!r}")
    if resume_rollouts_ledger is not None and not Path(resume_rollouts_ledger).is_file():
        raise FileNotFoundError(f"--resume-rollouts-ledger file does not exist: {resume_rollouts_ledger}")

    # 0. Pre-flight fail-closed integrity gates (BEFORE ANY Docker rollouts or GPU training!)
    # 0-pre. Strict-iterative warm-start artifact validation (when --start-iteration >= 2 or warm-start flags supplied)
    warm_start_bundle = validate_and_load_warm_start_artifacts(
        cfg,
        start_iteration=start_iteration,
        init_adapter_dir=init_adapter_dir,
        prior_projector_state_dir=prior_projector_state_dir,
        prior_adapter_sha256=prior_adapter_sha256,
        prior_repair_prompts_json=prior_repair_prompts_json,
        prior_promotion_summary_json=prior_promotion_summary_json,
    )
    # 0a. B12: Validate measured eval_retention.py baseline & dual-limit compatibility fail-fast
    baseline_validation = validate_retention_baseline_fail_fast(
        retention_baseline_json,
        expected_humaneval_limit=cfg.humaneval_limit,
        expected_gsm8k_limit=cfg.gsm8k_limit,
        expected_base_revision=cfg.model_revision,
    )

    # 0a-2. B11: Fail closed BEFORE corpus admission/rollouts if candidate-sensitive probe is missing or has malformed digest,
    # and canonicalize once to lowercase 64-hex so space-padded / uppercase valid digests behave identically!
    from lever_b.eval_retention import canonicalize_sha256_hex

    eff_probe_prompt_global = cfg.candidate_probe_prompt or baseline_validation.get("candidate_probe_prompt")
    raw_base_probe_sha = cfg.base_probe_response_sha256 or baseline_validation.get(
        "candidate_probe_response_sha256"
    )
    eff_base_probe_sha_global = canonicalize_sha256_hex(
        raw_base_probe_sha,
        field_name="base_probe_response_sha256",
    )
    if cfg.require_candidate_probe_diff and (not eff_probe_prompt_global or not eff_base_probe_sha_global):
        raise ValueError(
            "require_candidate_probe_diff=True requires both candidate_probe_prompt and "
            "base_probe_response_sha256 (supplied via CLI/config or present in the measured retention baseline); "
            "refusing to silently disable candidate-sensitive verification (B11)"
        )

    # 0b. B01/M11: Single-byte verified release load (zero TOCTOU re-open)
    tasks, release_receipt, decontam = _load_verified_training_corpus(cfg)

    # 0c. B15: Pinned split manifest verification + heldout170 cryptographic lock enforcement
    split = verify_split_manifest(
        cfg.split_manifest_path,
        expected_split_sha256=cfg.expected_split_sha256,
        require_locked=True,
    )
    assert_eval_split_allowed(
        split,
        split["dev20"],
        allow_heldout_final_eval=False,
        require_known_ids=True,
        require_locked=True,
    )

    if max_tasks is not None:
        tasks = tasks[:max_tasks]

    # Unique run directory per execution (never silently overwrite prior adapters or read stale reports)
    utc_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{utc_stamp}_{uuid.uuid4().hex[:8]}"
    run_root = Path(cfg.output_dir) / f"run_{run_id}"
    run_root.mkdir(parents=True, exist_ok=False)
    vllm_ctl = VLLMLifecycleController(cfg)
    live_vllm_snapshot = (
        vllm_ctl.inspect_live_vllm_container(verify_ownership=True)
        if manage_vllm_lifecycle
        else {"managed": False}
    )
    # B11: Bind initial live serving container snapshot to configured training model revision/path when found
    if manage_vllm_lifecycle and live_vllm_snapshot.get("found"):
        joined_cmd = " ".join(live_vllm_snapshot.get("cmd") or [])
        if cfg.model_revision and cfg.model_revision not in joined_cmd and cfg.vllm_model_path not in joined_cmd:
            raise RuntimeError(
                f"Live vLLM container {cfg.vllm_container_name!r} command does not match configured "
                f"model snapshot/revision ({cfg.model_revision!r} / {cfg.vllm_model_path!r}); "
                "refusing to mix mismatched serving and training snapshots (B11)"
            )

    prev_adapter: Path | None = warm_start_bundle["init_adapter_dir"]
    prev_adapter_sha256: str | None = warm_start_bundle["prior_adapter_sha256"]
    prev_projector_state_dir: Path | None = warm_start_bundle["prior_projector_state_dir"]
    prev_projector_state_sha256: str | None = (
        (warm_start_bundle.get("report") or {}).get("projector_state") or {}
    ).get("state_file_sha256")
    prev_projector_sidecar_sha256: str | None = (
        (warm_start_bundle.get("report") or {}).get("projector_state") or {}
    ).get("sidecar_sha256")
    prev_repair_prompts: list[str] = list(warm_start_bundle["prior_repair_prompts"])
    prev_repair_prompts_sha256: str | None = (
        ((warm_start_bundle.get("report") or {}).get("repair_prompts") or {}).get("prompts_sha256")
        or (_compute_repair_prompts_content_sha256(prev_repair_prompts) if prev_repair_prompts else None)
    )
    prev_promotion_summary_json: Path | None = (
        Path(warm_start_bundle["prior_promotion_summary_json"])
        if warm_start_bundle.get("prior_promotion_summary_json") is not None
        else None
    )
    trainer_hf_cache_hub = resolve_trainer_hf_cache_hub(cfg)

    explicit_rollout_alias = (
        str(rollout_model_name).strip()
        if (rollout_model_name is not None and str(rollout_model_name).strip())
        else None
    )
    needs_fresh_start_rollouts = resume_rollouts_ledger is None

    live_lora_alias = (
        _detect_live_vllm_lora_alias(
            live_vllm_snapshot,
            prior_adapter_sha256=prev_adapter_sha256,
            expected_prior_iteration=start_iteration - 1 if start_iteration > 1 else None,
            expected_alias=explicit_rollout_alias,
            host_workspace_dir=cfg.host_workspace_dir,
            container_workspace_dir=cfg.container_workspace_dir,
            require_exact_digest=True,
        )
        if prev_adapter is not None
        else None
    )

    if prev_adapter is not None and prev_adapter_sha256 is not None:
        if needs_fresh_start_rollouts:
            # Strict warm-start fresh rollouts MUST verify the served live LoRA alias against the EXACT
            # full 64-hex `prev_adapter_sha256` and NEVER silently fall back to the base service!
            if live_lora_alias is None:
                alias_hint = (
                    f"requested --rollout-model-name {explicit_rollout_alias!r}"
                    if explicit_rollout_alias is not None
                    else f"promoted Iter-{start_iteration - 1} LoRA alias"
                )
                raise RuntimeError(
                    f"Strict warm-start (--start-iteration {start_iteration}) cannot verify {alias_hint} "
                    f"against exact full adapter SHA-256 {prev_adapter_sha256!r} on live vLLM container "
                    f"{cfg.vllm_container_name!r}; refusing silent fallback to base service "
                    f"{cfg.served_model_name!r} or an unverified alias before collecting fresh rollouts."
                )
            active_model_name = live_lora_alias
            vllm_ctl.record_accepted_service(
                adapter_dir=prev_adapter,
                lora_name=live_lora_alias,
                model_name=live_lora_alias,
            )
        else:
            if live_lora_alias is not None:
                active_model_name = live_lora_alias
                vllm_ctl.record_accepted_service(
                    adapter_dir=prev_adapter,
                    lora_name=live_lora_alias,
                    model_name=live_lora_alias,
                )
            else:
                fallback_lora = explicit_rollout_alias or f"fortress-sec-iter{start_iteration - 1}-{prev_adapter_sha256[:8]}"
                active_model_name = fallback_lora
                vllm_ctl.record_accepted_service(
                    adapter_dir=prev_adapter,
                    lora_name=fallback_lora,
                    model_name=fallback_lora,
                )
    else:
        active_model_name = explicit_rollout_alias or cfg.served_model_name
        vllm_ctl.record_accepted_service(adapter_dir=None, lora_name=None, model_name=cfg.served_model_name)
    iteration_reports: list[dict[str, Any]] = []

    for it in range(start_iteration, start_iteration + cfg.iterations):
        iter_dir = run_root / f"iter_{it}"
        iter_dir.mkdir(parents=True, exist_ok=False)
        grading_scratch = iter_dir / "grade_scratch"
        retention_sandbox_scratch = iter_dir / "retention_sandbox_scratch"
        ledger_path = iter_dir / "attempts_ledger.jsonl"

        # Phase 1: Parallel Docker rollout collection (or fail-closed starting-iteration resume from verified ledger)
        resumed_rollouts_provenance: dict[str, Any] | None = None
        if it == start_iteration and resume_rollouts_ledger is not None:
            trajectories, resumed_rollouts_provenance = load_verified_resumed_rollouts_ledger(
                Path(resume_rollouts_ledger),
                admitted_tasks=tasks,
                dest_ledger_path=ledger_path,
                expected_iteration=start_iteration,
                expected_rollout_k=cfg.rollout_k,
                require_complete_coverage=True,
            )
        else:
            client = LocalOpenAIClient(model_id=active_model_name, base_url=cfg.vllm_base_url)
            trajectories = collect_iteration_rollouts(
                tasks,
                client=client,
                cfg=cfg,
                iteration=it,
                ledger_path=ledger_path,
                grading_scratch_root=grading_scratch,
            )
        sft_ex, dpo_pairs, pair_stats = build_sft_and_dpo_datasets(
            trajectories,
            max_sft_per_task=cfg.max_sft_per_task,
            max_dpo_pairs_per_task=cfg.max_dpo_pairs_per_task,
            strict_verified_negatives_only=True,
            dedup_by_patch_sha=True,
            shuffle_seed=cfg.seed + it,
        )

        extra_merge_stats: dict[str, Any] | None = None
        if cfg.extra_sft_jsonl or cfg.extra_dpo_jsonl:
            sft_ex, dpo_pairs, extra_merge_stats = merge_extra_sft_and_dpo_jsonl(
                sft_ex,
                dpo_pairs,
                extra_sft_paths=cfg.extra_sft_jsonl,
                extra_dpo_paths=cfg.extra_dpo_jsonl,
                dual_manifest_path=cfg.dual_manifest_path,
                require_all_benchmarks=True,
                shingle_policy=cfg.decontam_shingle_policy,
                admitted_task_ids={str(t["task_id"]) for t in tasks},
                require_verified_ledger_match=True,
            )

        # B14: Scan exact rendered SFT/DPO training inputs against DualExclusionManifest BEFORE persisting/training!
        rendered_decontam = scan_rendered_training_inputs_against_manifest(
            sft_examples=sft_ex,
            dpo_pairs=dpo_pairs,
            manifest_or_path=cfg.dual_manifest_path,
            require_all_benchmarks=True,
            raise_on_violation=True,
            shingle_policy=cfg.decontam_shingle_policy,
        )

        # Persist execution-verified SFT & DPO artifacts
        (iter_dir / "verified_sft.jsonl").write_text(
            "\n".join(json.dumps(asdict(x), sort_keys=True) for x in sft_ex) + ("\n" if sft_ex else ""),
            encoding="utf-8",
        )
        (iter_dir / "paired_dpo.jsonl").write_text(
            "\n".join(json.dumps(asdict(x), sort_keys=True) for x in dpo_pairs) + ("\n" if dpo_pairs else ""),
            encoding="utf-8",
        )
        if not sft_ex and not dpo_pairs:
            raise RuntimeError(f"Iteration {it} produced 0 execution-verified patches; aborting training fail-closed.")
        if cfg.require_dpo_pairs and not dpo_pairs:
            raise RuntimeError(
                f"Iteration {it} produced 0 verified paired DPO examples while require_dpo_pairs=True; "
                "refusing to silently fall back to SFT-only mode (M05)."
            )

        # B10: Retain FULL action-bearing verified repairs (NEVER truncate at 300 chars before the repair action!)
        def _format_action_bearing_repair_prompt(
            prompt_str: str,
            response_str: str,
            msgs: Sequence[Mapping[str, Any]] | None,
        ) -> str:
            parts = [prompt_str.strip()]
            if msgs:
                asst_chunks = [
                    _format_message_turn_body(m)
                    for m in msgs
                    if str(m.get("role") or "").strip().lower() == "assistant"
                ]
                action_body = "\n".join(c for c in asst_chunks if c.strip())
                if action_body:
                    parts.append(action_body)
                elif response_str.strip():
                    parts.append(response_str.strip())
            elif response_str.strip():
                parts.append(response_str.strip())
            return "\n".join(p for p in parts if p)

        iter_repair_prompts = [
            _format_action_bearing_repair_prompt(ex.prompt, ex.response, ex.messages)
            for ex in sft_ex[:8]
            if (ex.prompt or "").strip() and ((ex.response or "").strip() or ex.messages)
        ]
        if not iter_repair_prompts and dpo_pairs:
            iter_repair_prompts = [
                _format_action_bearing_repair_prompt(dp.prompt, dp.chosen, dp.chosen_messages)
                for dp in dpo_pairs[:8]
                if (dp.prompt or "").strip() and ((dp.chosen or "").strip() or dp.chosen_messages)
            ]
        (iter_dir / "verified_repair_calibration_prompts.json").write_text(
            json.dumps({"iteration": it, "prompts": iter_repair_prompts}, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        # B09: ONE unified recovery block wrapping pause -> train -> restart -> retention -> promotion!
        # Never suppresses rollback errors and always verifies restoration on ANY failure!
        candidate_adapter_id = f"fortress-sec-{run_id}-iter{it}"
        fresh_report_path = iter_dir / f"retention_gate_report_{run_id}_iter{it}.json"
        eff_probe_prompt = eff_probe_prompt_global
        eff_base_probe_sha = eff_base_probe_sha_global
        train_report: dict[str, Any] | None = None
        ret_he: dict[str, Any] | None = None
        pause_info: dict[str, Any] = {"managed": False}
        start_info: dict[str, Any] = {"managed": False}

        try:
            # Phase 2: Pause vLLM -> Memory-clean LoRA + Router-Freeze + Iterative WONM v3 SFT+DPO training.
            # On live CUDA execution (when `train_sft_dpo_wonm_iteration_on_spark` is not monkeypatched),
            # run Phase 2 inside a clean `multiprocessing.get_context("spawn")` child process so the Linux
            # kernel reclaims 100.0% of CUDA context + PyTorch caching allocator + glibc arenas (~45-92 GiB)
            # before the parent restarts `qwen4-cyber-vllm` for Phase 3 (preventing unified-memory OOM Exit 137).
            if manage_vllm_lifecycle:
                pause_info = vllm_ctl.pause_vllm()

            train_fn_is_original = train_sft_dpo_wonm_iteration_on_spark is _ORIGINAL_TRAIN_SFT_DPO_FN
            use_spawn_isolation = train_fn_is_original and (
                bool(isolate_phase2_subprocess)
                if isolate_phase2_subprocess is not None
                else (not allow_cpu_execute)
            )
            eff_prior_summary = prev_promotion_summary_json if it > 1 else None
            eff_prior_replay_sha = prev_repair_prompts_sha256 if it > 1 else None
            if use_spawn_isolation:
                # Release decoded preflight projector arrays from parent RAM before spawning Phase-2 child
                if warm_start_bundle.get("prior_projector_specs") is not None:
                    warm_start_bundle["prior_projector_specs"] = None
                    gc.collect()
                train_report = _run_phase2_training_in_spawn_child(
                    cfg=cfg,
                    iteration=it,
                    sft_examples=sft_ex,
                    dpo_pairs=dpo_pairs,
                    init_adapter_dir=prev_adapter,
                    prior_projector_state_dir=prev_projector_state_dir,
                    prior_adapter_sha256=prev_adapter_sha256,
                    prior_repair_prompts=prev_repair_prompts if it > 1 else None,
                    prior_promotion_summary_json=eff_prior_summary,
                    expected_prior_projector_state_sha256=prev_projector_state_sha256,
                    expected_prior_projector_sidecar_sha256=prev_projector_sidecar_sha256,
                    expected_prior_repair_prompts_sha256=eff_prior_replay_sha,
                    max_steps=max_train_steps,
                    iter_dir=iter_dir,
                    adapter_id=candidate_adapter_id,
                    allow_cpu_execute=allow_cpu_execute,
                )
            else:
                train_report = train_sft_dpo_wonm_iteration_on_spark(
                    cfg=cfg,
                    iteration=it,
                    sft_examples=sft_ex,
                    dpo_pairs=dpo_pairs,
                    init_adapter_dir=prev_adapter,
                    prior_projector_state_dir=prev_projector_state_dir,
                    prior_adapter_sha256=prev_adapter_sha256,
                    prior_repair_prompts=prev_repair_prompts if it > 1 else None,
                    prior_promotion_summary_json=eff_prior_summary,
                    validated_warm_start=(
                        warm_start_bundle
                        if it == start_iteration and warm_start_bundle.get("enabled")
                        else None
                    ),
                    expected_prior_projector_state_sha256=prev_projector_state_sha256,
                    expected_prior_projector_sidecar_sha256=prev_projector_sidecar_sha256,
                    expected_prior_repair_prompts_sha256=eff_prior_replay_sha,
                    max_steps=max_train_steps,
                    iter_dir=iter_dir,
                    adapter_id=candidate_adapter_id,
                    allow_cpu_execute=allow_cpu_execute,
                )
                if it == start_iteration and warm_start_bundle.get("enabled"):
                    warm_start_bundle["prior_projector_specs"] = None
            # M07: Measure post-worker system & GPU memory AFTER Phase-2 worker exits!
            gc.collect()
            train_report["memory_measured"]["after_worker_exit"] = capture_memory_snapshot("after_worker_exit")

            candidate_adapter_dir = Path(train_report["candidate_adapter_dir"])
            candidate_sha256 = str(train_report["adapter_sha256"])
            candidate_projector_dir = (
                Path(train_report["projector_state_dir"])
                if train_report.get("projector_state_dir")
                else None
            )
            lora_alias = f"fortress-sec-iter{it}-{candidate_sha256[:8]}"

            # Verify Phase-2 newly written output adapter weights AND WONM v3 projector state exist and match
            # their recorded SHA-256 digests BEFORE restarting vLLM or marking PROMOTED!
            should_verify_phase2_artifacts = bool(
                train_fn_is_original
                or use_spawn_isolation
                or train_report.get("projector_state_sha256")
                or ((train_report.get("wonm_v3") or {}).get("persisted_state"))
            )
            if should_verify_phase2_artifacts:
                _verify_phase2_output_artifacts(
                    cfg=cfg,
                    train_report=train_report,
                    require_projector_state=bool(cfg.wonm_v3.enabled),
                )

            # Phase 3: Restart vLLM serving staged candidate under unique alias + verify alias & live probe
            if manage_vllm_lifecycle:
                start_info = vllm_ctl.start_vllm_and_wait(adapter_dir=candidate_adapter_dir, lora_name=lora_alias)

            # B07/B11/B12/B13: Pass trainer-visible HF cache to child AND daemon-visible workspace prefixes for Docker binds!
            ret_he = invoke_retention_gate_compat(
                baseline_json=retention_baseline_json,
                base_url=cfg.vllm_base_url,
                model=lora_alias,
                hf_cache=trainer_hf_cache_hub,
                max_drop_pp=cfg.retention_max_drop_pp,
                humaneval_limit=cfg.humaneval_limit,
                gsm8k_limit=cfg.gsm8k_limit,
                report_out=fresh_report_path,
                expected_model_id=lora_alias,
                adapter_id=candidate_adapter_id,
                adapter_sha256=candidate_sha256,
                adapter_dir=candidate_adapter_dir,
                base_model_id=cfg.model_id,
                base_revision=cfg.model_revision,
                expected_target_modules=train_report.get("expected_target_modules"),
                sandbox_mode=cfg.sandbox_mode,
                sandbox_docker_image=cfg.sandbox_docker_image,
                sandbox_scratch_root=retention_sandbox_scratch,
                container_workspace_dir=cfg.container_workspace_dir,
                host_workspace_dir=cfg.host_workspace_dir,
                candidate_probe_prompt=eff_probe_prompt,
                base_probe_response_sha256=eff_base_probe_sha,
                require_candidate_probe_diff=bool(cfg.require_candidate_probe_diff),
            )
            if not ret_he["passed"]:
                raise RuntimeError(
                    f"Iteration {it} FAILED <= {cfg.retention_max_drop_pp} pp identity-bound retention gate; "
                    f"candidate NOT promoted; reasons={ret_he.get('rejection_reasons')}"
                )

            # Re-verify adapter weights & WONM v3 projector state right before promotion!
            if should_verify_phase2_artifacts:
                _verify_phase2_output_artifacts(
                    cfg=cfg,
                    train_report=train_report,
                    require_projector_state=bool(cfg.wonm_v3.enabled),
                )

            # Promote staging `candidate_adapter/` -> `promoted_adapter/` ONLY AFTER retention gate passes!
            promoted = promote_candidate_adapter(
                candidate_adapter_dir,
                iter_dir / "promoted_adapter",
                expected_sha256=candidate_sha256,
            )
        except Exception as transition_exc:
            rollback_info: dict[str, Any] = {"managed": False}
            if manage_vllm_lifecycle:
                try:
                    rollback_info = vllm_ctl.rollback_to_last_accepted()
                except Exception as rb_exc:
                    fail_summary = {
                        "iteration": it,
                        "run_id": run_id,
                        "experts_implementation": cfg.experts_implementation,
                        "consolidation_scale": cfg.resolved_wonm_consolidation_params()["consolidation_scale"],
                        "wonm_consolidation": cfg.resolved_wonm_consolidation_params(),
                        "rollout_stats": pair_stats,
                        "rendered_training_input_decontamination": rendered_decontam,
                        "training": train_report,
                        "retention_gate": ret_he,
                        "rollback": {"verified_restored": False, "error": f"{type(rb_exc).__name__}: {rb_exc}"},
                        "promoted": False,
                        "promotion_status": "FAILED_AND_ROLLBACK_FAILED",
                        "promoted_adapter_dir": None,
                    }
                    (iter_dir / "iteration_summary.json").write_text(
                        json.dumps(fail_summary, indent=2, sort_keys=True), encoding="utf-8"
                    )
                    raise RuntimeError(
                        f"Iteration {it} transition failed ({transition_exc}) AND vLLM rollback restoration "
                        f"FAILED ({type(rb_exc).__name__}: {rb_exc}) (B09)"
                    ) from transition_exc
            iter_summary_fail = {
                "iteration": it,
                "run_id": run_id,
                "experts_implementation": cfg.experts_implementation,
                "consolidation_scale": cfg.resolved_wonm_consolidation_params()["consolidation_scale"],
                "wonm_consolidation": cfg.resolved_wonm_consolidation_params(),
                "rollout_stats": pair_stats,
                "rendered_training_input_decontamination": rendered_decontam,
                "training": train_report,
                "retention_gate": ret_he,
                "rollback": rollback_info,
                "promoted": False,
                "promotion_status": (
                    "REJECTED_RETENTION_GATE"
                    if (ret_he is not None and not ret_he.get("passed"))
                    else "FAILED_TRANSITION_ROLLED_BACK"
                ),
                "promoted_adapter_dir": None,
                "error": f"{type(transition_exc).__name__}: {transition_exc}",
            }
            (iter_dir / "iteration_summary.json").write_text(
                json.dumps(iter_summary_fail, indent=2, sort_keys=True), encoding="utf-8"
            )
            raise

        prev_adapter = Path(promoted["promoted_adapter_dir"])
        prev_adapter_sha256 = str(promoted["adapter_sha256"])
        prev_projector_state_dir = candidate_projector_dir
        _persisted_proj_next = ((train_report.get("wonm_v3") or {}).get("persisted_state") or {})
        prev_projector_state_sha256 = train_report.get("projector_state_sha256") or _persisted_proj_next.get("state_file_sha256")
        prev_projector_sidecar_sha256 = _persisted_proj_next.get("sidecar_sha256")
        prev_repair_prompts = iter_repair_prompts
        active_model_name = lora_alias
        vllm_ctl.record_accepted_service(
            adapter_dir=prev_adapter,
            lora_name=lora_alias,
            model_name=lora_alias,
        )

        # Enrich promoted `adapter_manifest.json` (excluded from `compute_adapter_dir_sha256`)
        # with full run/revision provenance so Iteration t+1 strict preflight verifies pinned identity.
        promoted_manifest_path = prev_adapter / "adapter_manifest.json"
        if promoted_manifest_path.is_file():
            try:
                _pm = json.loads(promoted_manifest_path.read_text(encoding="utf-8"))
                if not isinstance(_pm, dict):
                    _pm = {}
            except Exception:
                _pm = {}
        else:
            _pm = {}
        _pm.update(
            {
                "adapter_id": _pm.get("adapter_id") or candidate_adapter_id,
                "status": "PROMOTED",
                "promoted": True,
                "base_model_id": cfg.model_id,
                "base_model_revision": cfg.model_revision,
                "adapter_sha256": prev_adapter_sha256,
                "run_id": run_id,
                "iteration": it,
            }
        )
        promoted_manifest_path.write_text(json.dumps(_pm, indent=2, sort_keys=True), encoding="utf-8")

        # Rewrite `verified_repair_calibration_prompts.json` cryptographically bound to the promoted run/adapter
        repair_prompts_path = iter_dir / "verified_repair_calibration_prompts.json"
        prompts_sha256 = hashlib.sha256(
            json.dumps(iter_repair_prompts, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        repair_prompts_bytes = json.dumps(
            {
                "iteration": it,
                "run_id": run_id,
                "adapter_sha256": prev_adapter_sha256,
                "model_id": cfg.model_id,
                "model_revision": cfg.model_revision,
                "prompts": iter_repair_prompts,
                "prompts_sha256": prompts_sha256,
            },
            indent=2,
            sort_keys=True,
        ).encode("utf-8")
        repair_prompts_path.write_bytes(repair_prompts_bytes)
        repair_prompts_file_sha256 = hashlib.sha256(repair_prompts_bytes).hexdigest()

        persisted_proj = ((train_report.get("wonm_v3") or {}).get("persisted_state") or {})
        eff_wonm_cons = cfg.resolved_wonm_consolidation_params()
        iter_summary = {
            "iteration": it,
            "run_id": run_id,
            "model_id": cfg.model_id,
            "model_revision": cfg.model_revision,
            "experts_implementation": cfg.experts_implementation,
            "consolidation_scale": eff_wonm_cons["consolidation_scale"],
            "wonm_consolidation": eff_wonm_cons,
            "attempts_ledger": str(ledger_path),
            "resumed_rollouts_provenance": resumed_rollouts_provenance,
            "warm_start": warm_start_bundle["report"] if it == start_iteration else None,
            "rollout_stats": pair_stats,
            "extra_dataset_merge": extra_merge_stats,
            "rendered_training_input_decontamination": rendered_decontam,
            "vllm_pause": pause_info,
            "vllm_start": start_info,
            "training": train_report,
            "retention_gate": ret_he,
            "promoted": True,
            "promotion_status": "PROMOTED",
            "candidate_adapter_dir": str(candidate_adapter_dir),
            "promoted_adapter_dir": str(prev_adapter),
            "projector_state_dir": str(prev_projector_state_dir) if prev_projector_state_dir else None,
            "projector_state_sha256": train_report.get("projector_state_sha256") or persisted_proj.get("state_file_sha256"),
            "projector_sidecar_sha256": persisted_proj.get("sidecar_sha256"),
            "repair_prompts_path": str(repair_prompts_path),
            "repair_prompts_sha256": repair_prompts_file_sha256,
            "retained_repair_prompt_count": len(iter_repair_prompts),
            "adapter_sha256": promoted["adapter_sha256"],
            "dev20_only_policy_enforced": True,
            "heldout170_locked": True,
        }
        (iter_dir / "iteration_summary.json").write_text(json.dumps(iter_summary, indent=2, sort_keys=True), encoding="utf-8")
        prev_repair_prompts_sha256 = prompts_sha256
        prev_promotion_summary_json = iter_dir / "iteration_summary.json"
        iteration_reports.append(iter_summary)

    final_report = {
        "mode": "EXECUTE_REST_EM_SPARK",
        "run_id": run_id,
        "run_dir": str(run_root),
        "model_id": cfg.model_id,
        "served_model_name": cfg.served_model_name,
        "start_iteration": start_iteration,
        "warm_start": warm_start_bundle["report"],
        "quantization": cfg.quantization,
        "experts_implementation": cfg.experts_implementation,
        "consolidation_scale": cfg.resolved_wonm_consolidation_params()["consolidation_scale"],
        "wonm_consolidation": cfg.resolved_wonm_consolidation_params(),
        "blas_environment": capture_blas_environment(),
        "live_vllm_preflight_snapshot": live_vllm_snapshot,
        "retention_baseline_validation": baseline_validation,
        "release_sha256": (release_receipt or {}).get("release_sha256"),
        "final_adapter_dir": str(prev_adapter) if prev_adapter else None,
        "final_projector_state_dir": str(prev_projector_state_dir) if prev_projector_state_dir else None,
        "dual_decontamination": decontam,
        "split_sha256": split["split_sha256"],
        "heldout170_locked": True,
        "ready_for_final_eval": False,
        "promotion_status": "READY_FOR_DEV20_EVAL_ONLY",
        "iterations": iteration_reports,
    }
    (run_root / "rest_em_run_summary.json").write_text(json.dumps(final_report, indent=2, sort_keys=True), encoding="utf-8")
    return final_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Moonshot 1: Iterative ReST^EM + Paired DPO + WONM v3 Orchestrator for DGX Spark."
    )
    parser.add_argument("--corpus", default=str(DEFAULT_VERIFIED_CORPUS))
    parser.add_argument("--dual-manifest", default=str(DEFAULT_DUAL_MANIFEST))
    parser.add_argument("--dual-certificate", default=str(DEFAULT_VERIFIED_CERT))
    parser.add_argument("--release-manifest", default=str(DEFAULT_VERIFIED_RELEASE_MANIFEST))
    parser.add_argument("--prevalidation-report", default=str(DEFAULT_PREVALIDATION_REPORT))
    parser.add_argument("--split-manifest", default=str(DEFAULT_SPLIT_MANIFEST))
    parser.add_argument("--model-id", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--model-revision", default=QWEN4_35B_A3B_PINNED_REVISION)
    parser.add_argument("--model-snapshot-path", default=None)
    parser.add_argument("--served-model-name", default="")
    parser.add_argument("--vllm-image", default=DEFAULT_SPARK_VLLM_IMAGE)
    parser.add_argument("--vllm-model-path", default="")
    parser.add_argument("--vllm-max-model-len", type=int, default=65536)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--hf-cache-dir", default="/home/mustafa/fortress-lab/hf-cache")
    parser.add_argument("--trainer-hf-cache-dir", default=None)
    parser.add_argument("--host-workspace-dir", default=None)
    parser.add_argument("--container-workspace-dir", default=None)
    parser.add_argument(
        "--quantization",
        choices=VALID_QUANTIZATION_MODES,
        default="nf4",
        help="Base weight quantization for 56.82B checkpoint (default: nf4 4-bit QLoRA for 128 GB Spark).",
    )
    parser.add_argument("--expert-storage", choices=VALID_EXPERT_STORAGE_MODES, default=None)
    parser.add_argument(
        "--experts-implementation",
        choices=VALID_EXPERTS_IMPLEMENTATIONS,
        default="eager",
        help="MoE experts forward implementation (default: eager; optional: grouped_mm for expert_storage=bf16 ONLY, fail-closed otherwise).",
    )
    parser.add_argument("--engram-storage", choices=VALID_ENGRAM_STORAGE_MODES, default=None)
    parser.add_argument("--engram-mmap-dir", default=None)
    parser.add_argument(
        "--max-memory-gb",
        type=float,
        default=116.0,
        help="Hard admission ceiling (GB) gating max(steady_state, load_conversion) on Spark GB10 (default: 116.0).",
    )
    parser.add_argument(
        "--offload-engram-tables-to-cpu",
        action="store_true",
        help="Optional explicit CPU offload hint for Engram/PLE tables when using --quantization bf16.",
    )
    parser.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts" / "fortress_sec_35b_a3b_rest_em"))
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--rollout-k", type=int, default=8)
    parser.add_argument(
        "--max-turns",
        "--max-agent-turns",
        dest="max_turns",
        type=int,
        default=12,
        help="Maximum multi-turn tool-calling steps per rollout (default: 12; turn warnings inject at N-3 & N-1).",
    )
    parser.add_argument(
        "--docker-prune-interval-tasks",
        type=int,
        default=10,
        help="Run `docker builder prune --filter until=30m -f` every N built tasks (0 to disable, default: 10).",
    )
    parser.add_argument(
        "--extra-sft-jsonl",
        action="append",
        default=[],
        help="Optional verified SFT JSONL file(s) to merge (deduped by patch_sha256 & scanned fail-closed).",
    )
    parser.add_argument(
        "--extra-dpo-jsonl",
        action="append",
        default=[],
        help="Optional verified paired DPO JSONL file(s) to merge (deduped by patch_sha256 & scanned fail-closed).",
    )
    parser.add_argument("--dpo-beta", type=float, default=0.25)
    parser.add_argument(
        "--wonm-consolidation-scale",
        type=_parse_wonm_consolidation_scale_cli,
        default="1.0",
        help="WONM v3 post-training consolidation scale in (0.0, 1.0] (default: 1.0 per arm4d_wonm_v3_scale100; pass 0.85 for legacy EMA shrinkage).",
    )
    wonm_clamp_group = parser.add_mutually_exclusive_group()
    wonm_clamp_group.add_argument(
        "--wonm-disable-norm-clamp",
        action="store_true",
        help="Disable WONM v3 post-consolidation Frobenius/LoRA-B norm clamping while preserving exact orthogonal projection and consolidation scale.",
    )
    wonm_clamp_group.add_argument(
        "--wonm-max-norm-ratio",
        type=float,
        default=None,
        help="Override WONM v3 post-consolidation relative Frobenius norm ratio cap (> 0.0; default: 0.03; mutually exclusive with --wonm-disable-norm-clamp).",
    )
    parser.add_argument(
        "--max-seq-tokens",
        type=int,
        default=12288,
        help="Maximum tokenized trajectory length for SFT/DPO packing (default: 12288 to preserve full multi-turn Qwen4 repairs).",
    )
    parser.add_argument("--humaneval-limit", type=int, default=164)
    parser.add_argument("--gsm8k-limit", type=int, default=100)
    parser.add_argument("--sandbox-mode", choices=("docker", "auto", "subprocess"), default="docker")
    parser.add_argument("--sandbox-docker-image", default=DEFAULT_SANDBOX_DOCKER_IMAGE)
    parser.add_argument("--candidate-probe-prompt", default=None)
    parser.add_argument("--base-probe-response-sha256", default=None)
    parser.add_argument("--require-candidate-probe-diff", action="store_true")
    parser.add_argument("--require-dpo-pairs", action="store_true")
    parser.add_argument(
        "--decontam-shingle-policy",
        choices=("strict_all", "strict_entity_and_substantive_span"),
        default="strict_entity_and_substantive_span",
        help="B14 rendered-trajectory shingle policy (always 0 tolerance on CVE/repo/commit/prompt; default enforces 0 substantive >=25-token code spans with full raw 10-token audit).",
    )
    parser.add_argument("--plan-out", type=Path, default=None)
    parser.add_argument("--retention-baseline-json", type=Path, default=None)
    parser.add_argument(
        "--resume-rollouts-ledger",
        type=Path,
        default=None,
        help="Optional existing verified attempts_ledger.jsonl for the starting iteration to resume directly into Phase 2 training/gating (fail-closed).",
    )
    parser.add_argument(
        "--init-adapter-dir",
        type=Path,
        default=None,
        help="Strict-iterative warm-start: path to prior promoted LoRA adapter directory (requires --start-iteration >= 2).",
    )
    parser.add_argument(
        "--prior-projector-state-dir",
        type=Path,
        default=None,
        help="Strict-iterative warm-start: path to prior persisted WONM v3 projector state directory (requires --start-iteration >= 2).",
    )
    parser.add_argument(
        "--prior-adapter-sha256",
        default=None,
        help="Strict-iterative warm-start: expected 64-hex SHA-256 binding prior promoted adapter & WONM v3 projector state.",
    )
    parser.add_argument(
        "--prior-repair-prompts-json",
        type=Path,
        default=None,
        help="Strict-iterative warm-start: path to prior verified_repair_calibration_prompts.json for WONM v3 replay calibration.",
    )
    parser.add_argument(
        "--prior-promotion-summary-json",
        type=Path,
        default=None,
        help="Strict-iterative warm-start: optional explicit path to prior iteration_summary.json promotion record (defaults to sibling of --init-adapter-dir).",
    )
    parser.add_argument(
        "--start-iteration",
        type=int,
        default=1,
        help="1-based starting iteration index (default: 1; pass 2 with warm-start flags for strict-iterative Round 2+).",
    )
    parser.add_argument(
        "--rollout-model-name",
        default=None,
        help="Optional explicit vLLM model/LoRA alias to query during Phase-1 rollouts (defaults to live promoted LoRA alias or --served-model-name).",
    )
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--no-manage-vllm", action="store_true")
    parser.add_argument("--allow-cpu-execute", action="store_true")
    parser.add_argument(
        "--no-isolate-phase2-subprocess",
        action="store_true",
        help="Disable spawn child-process isolation for Phase-2 training (default: isolated spawn enabled on CUDA --execute so 100%% of GPU/glibc unified memory is reclaimed before Phase-3 vLLM restart).",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="100%% offline CPU preflight (Mac/Spark safe).")
    mode.add_argument("--execute", action="store_true", help="Execute live 2-iter ReST^EM + DPO + WONM v3 on Spark.")
    args = parser.parse_args()

    cfg = RestEMSparkConfig(
        model_id=args.model_id,
        model_revision=args.model_revision or None,
        model_snapshot_path=args.model_snapshot_path,
        served_model_name=args.served_model_name,
        vllm_image=args.vllm_image,
        vllm_model_path=args.vllm_model_path,
        vllm_max_model_len=args.vllm_max_model_len,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        hf_cache_dir=args.hf_cache_dir,
        trainer_hf_cache_dir=args.trainer_hf_cache_dir,
        host_workspace_dir=args.host_workspace_dir,
        container_workspace_dir=args.container_workspace_dir,
        quantization=args.quantization,
        expert_storage=args.expert_storage,
        experts_implementation=args.experts_implementation,
        engram_storage=args.engram_storage,
        engram_mmap_dir=args.engram_mmap_dir,
        max_memory_gb=args.max_memory_gb,
        offload_engram_tables_to_cpu=args.offload_engram_tables_to_cpu,
        vllm_base_url=args.base_url,
        corpus_path=args.corpus,
        dual_manifest_path=args.dual_manifest,
        dual_certificate_path=args.dual_certificate,
        release_manifest_path=args.release_manifest or None,
        prevalidation_report_path=args.prevalidation_report or None,
        split_manifest_path=args.split_manifest,
        output_dir=args.output_dir,
        iterations=args.iterations,
        rollout_k=args.rollout_k,
        max_agent_turns=args.max_turns,
        max_turns=args.max_turns,
        docker_prune_interval_tasks=args.docker_prune_interval_tasks,
        extra_sft_jsonl=tuple(args.extra_sft_jsonl or ()),
        extra_dpo_jsonl=tuple(args.extra_dpo_jsonl or ()),
        dpo_beta=args.dpo_beta,
        max_seq_tokens=args.max_seq_tokens,
        humaneval_limit=args.humaneval_limit,
        gsm8k_limit=args.gsm8k_limit,
        sandbox_mode=args.sandbox_mode,
        sandbox_docker_image=args.sandbox_docker_image,
        candidate_probe_prompt=args.candidate_probe_prompt,
        base_probe_response_sha256=args.base_probe_response_sha256,
        require_candidate_probe_diff=args.require_candidate_probe_diff,
        require_dpo_pairs=args.require_dpo_pairs,
        decontam_shingle_policy=args.decontam_shingle_policy,
        wonm_consolidation_scale=args.wonm_consolidation_scale,
        wonm_disable_norm_clamp=args.wonm_disable_norm_clamp,
        wonm_max_norm_ratio=args.wonm_max_norm_ratio,
    )

    if args.dry_run:
        summary = run_dry_run(
            cfg,
            plan_out=args.plan_out,
            init_adapter_dir=args.init_adapter_dir,
            prior_projector_state_dir=args.prior_projector_state_dir,
            prior_adapter_sha256=args.prior_adapter_sha256,
            prior_repair_prompts_json=args.prior_repair_prompts_json,
            prior_promotion_summary_json=args.prior_promotion_summary_json,
            start_iteration=args.start_iteration,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.retention_baseline_json is None:
        raise SystemExit("--execute requires --retention-baseline-json to enforce the <= 1.0 pp retention gate.")
    summary = run_execute(
        cfg,
        retention_baseline_json=args.retention_baseline_json,
        max_tasks=args.max_tasks,
        max_train_steps=args.max_train_steps,
        manage_vllm_lifecycle=not args.no_manage_vllm,
        allow_cpu_execute=args.allow_cpu_execute,
        resume_rollouts_ledger=args.resume_rollouts_ledger,
        init_adapter_dir=args.init_adapter_dir,
        prior_projector_state_dir=args.prior_projector_state_dir,
        prior_adapter_sha256=args.prior_adapter_sha256,
        prior_repair_prompts_json=args.prior_repair_prompts_json,
        prior_promotion_summary_json=args.prior_promotion_summary_json,
        start_iteration=args.start_iteration,
        rollout_model_name=args.rollout_model_name,
        isolate_phase2_subprocess=(False if args.no_isolate_phase2_subprocess else None),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
