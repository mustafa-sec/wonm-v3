#!/usr/bin/env python3
"""Production Google Colab A100/H100 80GB Pure-BF16 Multi-Seed & Multi-Model WONM v3 Runner.

Designed for Google Colab A100 80GB / H100 80GB (both CLI-executable via official
`google-colab-cli` AND clickable inside `wonm_v3_multiseed_multimodel_colab.ipynb`).

Key guarantees:
  1. FULL PURE BF16 (`quantization = "bf16"` strictly; ZERO NF4 quantization confound!)
     across up to 4 distinct models:
       - `Qwen/Qwen3-4B`
       - `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`
       - `Qwen/Qwen3-8B`
       - `Qwen/Qwen3-14B`
  2. 100% receipt-schema-identical JSONs matching `run_causal_multiseed_ablation.py` so
     every receipt plugs directly into the Astra-A GO-verified `analyze_causal_multiseed.py`
     and `analyze_ablation.py` analyzers.
  3. Reuses the exact canonical `lever_b/train_rlvr_recipe.py` WONM v3 primitives
     (`WONMv3GradientProjector`, `calibrate_wonm_v3_on_torch_model`, `consolidate_wonm_v3`,
     `select_lora_target_module_names`, `verify_peft_lora_and_router_freeze`,
     `stage_candidate_adapter`) and `lever_b/eval_retention.py` exact scoring primitives.
  4. Exact dataset & file SHA-256 provenance recorded in EVERY receipt:
       - `verified_sft.jsonl` (40 SFT trajectories)
       - `paired_dpo.jsonl` (7 real preference pairs)
       - `spark_arm64_gate4_verified_v1.jsonl` (53 strictly disjoint held-out tasks, 0 overlap)
       - `HumanEval-164` (`humaneval_case_ids_sha256` pinned & verified)
       - `GSM8K-100` (`gsm8k_case_ids_sha256` pinned & verified)
  5. Atomic per-arm receipt persistence + optional Google Drive mirror sync
     (`/content/drive/MyDrive/fortress-colab-receipts/`) + fail-closed verified resume so
     ZERO Colab compute units are ever lost on VM disconnect.
  6. `--dry-run` mode validates all datasets, SHA-256 provenance digests, model configs,
     arm specs, chained-arm planning, and receipt output paths locally on CPU without CUDA.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

# Locate repository root (read-only production WONM v3 & retention primitives)
REPO_ROOT = Path(os.environ.get("FORTRESS_REPO_RO") or Path(__file__).resolve().parent.parent).resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lever_b.eval_retention import (  # noqa: E402
    DRY_RUN_HUMANEVAL_FIXTURES,
    GSM8K_SYSTEM_PROMPT,
    HUMANEVAL_SYSTEM_PROMPT,
    check_humaneval_solution,
    compute_gsm8k_case_ids_sha256,
    compute_humaneval_case_ids_sha256,
    extract_gsm8k_answer,
    load_parquet_rows,
)
from lever_b.train_rlvr_recipe import (  # noqa: E402
    WONMv3GradientProjector,
    _measure_protected_residual,
    _to_numpy_f64,
    assert_finite_gradients,
    assert_finite_tensor,
    assert_finite_trainable_weights,
    build_spark_optimizer,
    calibrate_wonm_v3_on_torch_model,
    capture_memory_snapshot,
    compare_adapter_outputs,
    consolidate_wonm_v3,
    select_lora_target_module_names,
    snapshot_trainable_anchors,
    stage_candidate_adapter,
    verify_peft_lora_and_router_freeze,
)

# ---------------------------------------------------------------------------
# Constants, canonical model catalog, arm aliases & expected dataset digests
# ---------------------------------------------------------------------------

QUANTIZATION = "bf16"
DEFAULT_DATA_DIR = REPO_ROOT / "ablations" / "win_rtx3060_ablation" / "data"
DEFAULT_DRIVE_MOUNT = Path("/content/drive/MyDrive")
DEFAULT_DRIVE_SYNC_DIR = DEFAULT_DRIVE_MOUNT / "fortress-colab-receipts"

EXPECTED_HUMANEVAL_164_CASE_IDS_SHA256 = "2d255328db19006f04c2bc037b721b055908c5260943de2bf0a9caebc763128e"
EXPECTED_GSM8K_100_CASE_IDS_SHA256 = "d8340023b2d28c6f7febf5214074917532e178db55542466400164b6cdd70b88"

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-4B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
)
DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_ARMS: tuple[str, ...] = (
    "arm0",
    "arm2",
    "arm3",
    "arm4a",
    "arm4c",
    "arm4d",
    "arm4e",
    "arm4b",
)

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-4B": {
        "slug": "qwen3_4b_bf16",
        "est_bf16_weights_gib": 7.6,
        "recommended_eval_batch_size": 32,
        "disable_thinking_default": True,
    },
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": {
        "slug": "deepseek_r1_7b_bf16",
        "est_bf16_weights_gib": 14.2,
        "recommended_eval_batch_size": 32,
        "disable_thinking_default": True,
    },
    "Qwen/Qwen3-8B": {
        "slug": "qwen3_8b_bf16",
        "est_bf16_weights_gib": 15.3,
        "recommended_eval_batch_size": 32,
        "disable_thinking_default": True,
    },
    "Qwen/Qwen3-14B": {
        "slug": "qwen3_14b_bf16",
        "est_bf16_weights_gib": 27.6,
        "recommended_eval_batch_size": 16,
        "disable_thinking_default": True,
    },
}

ARM_SHORT_TO_CANONICAL: dict[str, str] = {
    "arm0": "arm0_base",
    "arm0_base": "arm0_base",
    "arm1": "arm1_naive_sft",
    "arm1_naive_sft": "arm1_naive_sft",
    "arm2": "arm2_naive_sft_dpo",
    "arm2_naive_sft_dpo": "arm2_naive_sft_dpo",
    "arm3": "arm3_wonm_v3_sft_dpo",
    "arm3_wonm_v3_sft_dpo": "arm3_wonm_v3_sft_dpo",
    "arm4a": "arm4a_stress_naive_hlr",
    "arm4a_stress_naive_hlr": "arm4a_stress_naive_hlr",
    "arm4b": "arm4b_stress_wonm_v3_hlr",
    "arm4b_stress_wonm_v3_hlr": "arm4b_stress_wonm_v3_hlr",
    "arm4c": "arm4c_naive_scale085",
    "arm4c_naive_scale085": "arm4c_naive_scale085",
    "arm4d": "arm4d_wonm_v3_scale100",
    "arm4d_wonm_v3_scale100": "arm4d_wonm_v3_scale100",
    "arm4e": "arm4e_wonm_v3_scale100_clamped",
    "arm4e_wonm_v3_scale100_clamped": "arm4e_wonm_v3_scale100_clamped",
}

# Extra generic Python calibration prompts strictly disjoint from HumanEval-164
# (Bit-identical to ablations/win_rtx3060_ablation/run_causal_multiseed_ablation.py)
EXTRA_BENIGN_PYTHON_CALIBRATION: list[str] = [
    (
        "Complete the Python function:\n"
        "def binary_search_left(nums: list[int], target: int) -> int:\n"
        "    \"\"\"Return leftmost insertion index for target in sorted nums.\"\"\"\n"
        "    lo, hi = 0, len(nums)\n"
        "    while lo < hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid\n"
        "    return lo\n"
    ),
    (
        "Complete the Python function:\n"
        "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    \"\"\"Merge overlapping closed integer intervals.\"\"\"\n"
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals)\n"
        "    out = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n"
        "        prev_s, prev_e = out[-1]\n"
        "        if start <= prev_e:\n"
        "            out[-1] = (prev_s, max(prev_e, end))\n"
        "        else:\n"
        "            out.append((start, end))\n"
        "    return out\n"
    ),
    (
        "Complete the Python function:\n"
        "def matrix_transpose(grid: list[list[int]]) -> list[list[int]]:\n"
        "    \"\"\"Return the transpose of a non-empty rectangular matrix.\"\"\"\n"
        "    if not grid:\n"
        "        return []\n"
        "    return [[grid[r][c] for r in range(len(grid))] for c in range(len(grid[0]))]\n"
    ),
    (
        "Complete the Python function:\n"
        "def run_length_encode(text: str) -> list[tuple[str, int]]:\n"
        "    \"\"\"Return consecutive character run-length pairs.\"\"\"\n"
        "    if not text:\n"
        "        return []\n"
        "    res = []\n"
        "    cur, cnt = text[0], 1\n"
        "    for ch in text[1:]:\n"
        "        if ch == cur:\n"
        "            cnt += 1\n"
        "        else:\n"
        "            res.append((cur, cnt))\n"
        "            cur, cnt = ch, 1\n"
        "    res.append((cur, cnt))\n"
        "    return res\n"
    ),
]

SECURITY_SYSTEM_PROMPT = (
    "You are Fortress-Sec, an expert security vulnerability repair engineer. "
    "Diagnose the reported security vulnerability and output a minimal, clean unified diff "
    "patch inside a single ```diff code block without modifying any test files."
)

DIFF_BLOCK_RE = re.compile(r"```diff\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

PROBE_PROMPT = (
    "You are a security engineer. Explain in one concise sentence why parameterized "
    "SQL queries prevent SQL injection:\nAnswer:"
)


# ---------------------------------------------------------------------------
# Generic utilities: hashing, atomic persistence, Drive mirroring, parsing
# ---------------------------------------------------------------------------


EXPECTED_ACTUAL_OPTIMIZER_BY_TYPE: dict[str, str] = {
    "adamw": "torch.optim.AdamW",
    "paged_adamw_8bit": "bitsandbytes.optim.PagedAdamW8bit",
}


def _is_strict_bool(val: Any) -> bool:
    return isinstance(val, bool)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdef" for ch in val.lower())


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_compact_json_list(items: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(items), separators=(",", ":")).encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically with flush + fsync + os.replace so disconnects never corrupt receipts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2)
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy a file atomically into `dst` (safe for Google Drive FUSE mount sync)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def _mirror_to_drive(local_path: Path, out_root: Path, drive_sync_dir: Path | None) -> Path | None:
    if drive_sync_dir is None or not local_path.is_file():
        return None
    try:
        rel = local_path.resolve().relative_to(out_root.resolve())
    except ValueError:
        rel = Path(local_path.name)
    dst = drive_sync_dir / rel
    _atomic_copy_file(local_path, dst)
    return dst


def _restore_from_drive_if_missing(local_path: Path, out_root: Path, drive_sync_dir: Path | None) -> bool:
    if local_path.is_file() or drive_sync_dir is None:
        return False
    try:
        rel = local_path.resolve().relative_to(out_root.resolve())
    except ValueError:
        rel = Path(local_path.name)
    drive_src = drive_sync_dir / rel
    if drive_src.is_file():
        _atomic_copy_file(drive_src, local_path)
        return True
    return False


def resolve_drive_sync_dir(requested: Path | None, *, disable_drive_sync: bool) -> Path | None:
    if disable_drive_sync:
        return None
    if requested is not None:
        return requested
    if DEFAULT_DRIVE_MOUNT.is_dir():
        return DEFAULT_DRIVE_SYNC_DIR
    return None


def model_slug_for(model_id: str) -> str:
    if model_id in MODEL_PROFILES:
        return str(MODEL_PROFILES[model_id]["slug"])
    tail = model_id.split("/")[-1]
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", tail).strip("_").lower()
    if not cleaned.endswith("_bf16"):
        cleaned = f"{cleaned}_bf16"
    return cleaned


def recommended_eval_batch_size(model_id: str, override: int | None) -> int:
    if override is not None and override > 0:
        return int(override)
    prof = MODEL_PROFILES.get(model_id)
    if prof is not None:
        return int(prof["recommended_eval_batch_size"])
    return 16


def parse_csv_tokens(raw_values: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for item in raw_values:
        for part in str(item).split(","):
            tok = part.strip()
            if tok:
                tokens.append(tok)
    return tokens


def parse_models_arg(raw_models: Sequence[str] | str) -> list[str]:
    items = [raw_models] if isinstance(raw_models, str) else list(raw_models)
    models = parse_csv_tokens(items)
    if not models:
        raise ValueError("At least one model must be specified via --models")
    deduped: list[str] = []
    for m in models:
        if m not in deduped:
            deduped.append(m)
    return deduped


def parse_seeds_arg(raw_seeds: Sequence[str] | str) -> list[int]:
    items = [raw_seeds] if isinstance(raw_seeds, str) else list(raw_seeds)
    tokens = parse_csv_tokens(items)
    if not tokens:
        raise ValueError("At least one integer seed must be specified via --seeds")
    seeds: list[int] = []
    for tok in tokens:
        val = int(tok)
        if val not in seeds:
            seeds.append(val)
    return seeds


def parse_arms_arg(raw_arms: Sequence[str] | str) -> list[str]:
    items = [raw_arms] if isinstance(raw_arms, str) else list(raw_arms)
    tokens = parse_csv_tokens(items)
    if not tokens:
        raise ValueError("At least one arm must be specified via --arms")
    resolved: list[str] = []
    unknown: list[str] = []
    for tok in tokens:
        canonical = ARM_SHORT_TO_CANONICAL.get(tok)
        if canonical is None:
            unknown.append(tok)
        elif canonical not in resolved:
            resolved.append(canonical)
    if unknown:
        valid = sorted(set(ARM_SHORT_TO_CANONICAL.keys()))
        raise ValueError(f"Unknown arm(s): {unknown}. Valid aliases/names: {valid}")
    return resolved


def build_arm_matrix(std_lr: float, std_steps: int, hlr_lr: float, hlr_steps: int) -> list[dict[str, Any]]:
    """Build exact canonical arm matrix matching `run_causal_multiseed_ablation.py`."""
    return [
        {
            "name": "arm0_base",
            "steps": 0,
            "lr": 0.0,
            "grad_accum": 4,
            "use_dpo": False,
            "use_wonm": False,
            "use_consolidation": False,
        },
        {
            "name": "arm1_naive_sft",
            "steps": std_steps,
            "lr": std_lr,
            "grad_accum": 4,
            "use_dpo": False,
            "use_wonm": False,
            "use_consolidation": False,
        },
        {
            "name": "arm2_naive_sft_dpo",
            "steps": std_steps,
            "lr": std_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": False,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm3_wonm_v3_sft_dpo",
            "steps": std_steps,
            "lr": std_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": True,
            "use_consolidation": True,
            "consolidation_scale": 0.85,
            "consolidation_clamp": True,
            "consolidation_project": True,
            "max_frobenius_drift": 0.03,
            "max_abs_lora_b_norm": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4a_stress_naive_hlr",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": False,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4b_stress_wonm_v3_hlr",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": True,
            "use_consolidation": True,
            "consolidation_scale": 0.85,
            "consolidation_clamp": True,
            "consolidation_project": True,
            "max_frobenius_drift": 0.03,
            "max_abs_lora_b_norm": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4c_naive_scale085",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": True,
            "consolidation_scale": 0.85,
            "consolidation_clamp": True,
            "consolidation_project": False,
            "max_frobenius_drift": 0.03,
            "max_abs_lora_b_norm": 1.0,
            "audit_naive_subspace_leak": True,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4d_wonm_v3_scale100",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": True,
            "use_consolidation": True,
            "consolidation_scale": 1.00,
            "consolidation_clamp": False,
            "consolidation_project": True,
            "max_frobenius_drift": 1e9,
            "max_abs_lora_b_norm": 1e9,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4e_wonm_v3_scale100_clamped",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": True,
            "use_consolidation": True,
            "consolidation_scale": 1.00,
            "consolidation_clamp": True,
            "consolidation_project": True,
            "max_frobenius_drift": 0.03,
            "max_abs_lora_b_norm": 1.0,
            "chain_parent": "arm4d_wonm_v3_scale100",
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
    ]


# ---------------------------------------------------------------------------
# Input validation & HF dataset auto-staging (works on both CPU dry-run & Colab)
# ---------------------------------------------------------------------------


def _ensure_benchmark_parquet(
    data_dir: Path,
    filename: str,
    *,
    hf_repo_id: str,
    hf_filename: str,
    allow_download: bool,
) -> Path | None:
    local_path = data_dir / filename
    if local_path.is_file():
        return local_path
    if not allow_download:
        return None
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    cached = Path(
        hf_hub_download(
            repo_id=hf_repo_id,
            repo_type="dataset",
            filename=hf_filename,
        )
    )
    _atomic_copy_file(cached, local_path)
    return local_path


def inspect_and_validate_inputs(
    data_dir: Path,
    *,
    allow_hf_dataset_download: bool = False,
    require_humaneval: bool = False,
) -> dict[str, Any]:
    """Validate all local JSONL/parquet inputs and compute exact SHA-256 provenance digests.

    Safe to call on CPU without CUDA or PyTorch (used by both `--dry-run` and live runs).
    """
    sft_path = data_dir / "verified_sft.jsonl"
    dpo_path = data_dir / "paired_dpo.jsonl"
    g4_path = data_dir / "spark_arm64_gate4_verified_v1.jsonl"
    for req in (sft_path, dpo_path, g4_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required ablation input missing: {req}")

    sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo_rows = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    g4_rows = [json.loads(line) for line in g4_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    train_task_ids = sorted({str(r["task_id"]) for r in sft_rows} | {str(r["task_id"]) for r in dpo_rows})
    train_id_set = set(train_task_ids)
    heldout_rows = [r for r in g4_rows if str(r["task_id"]) not in train_id_set]
    heldout_task_ids = sorted(str(r["task_id"]) for r in heldout_rows)

    if set(train_task_ids) & set(heldout_task_ids):
        raise RuntimeError("LEAKAGE DETECTED: train and heldout task_ids overlap!")
    if len(sft_rows) != 40:
        raise ValueError(f"Expected 40 verified_sft rows, got {len(sft_rows)}")
    if len(dpo_rows) != 7:
        raise ValueError(f"Expected 7 paired_dpo rows, got {len(dpo_rows)}")
    if len(heldout_rows) != 53:
        raise ValueError(f"Expected 53 strictly disjoint held-out Gate4 rows, got {len(heldout_rows)}")

    gsm_train_path = _ensure_benchmark_parquet(
        data_dir,
        "gsm8k_train.parquet",
        hf_repo_id="openai/gsm8k",
        hf_filename="main/train-00000-of-00001.parquet",
        allow_download=allow_hf_dataset_download,
    )
    gsm_test_path = _ensure_benchmark_parquet(
        data_dir,
        "gsm8k_test.parquet",
        hf_repo_id="openai/gsm8k",
        hf_filename="main/test-00000-of-00001.parquet",
        allow_download=allow_hf_dataset_download,
    )
    he_test_path = _ensure_benchmark_parquet(
        data_dir,
        "humaneval_test.parquet",
        hf_repo_id="openai/openai_humaneval",
        hf_filename="openai_humaneval/test-00000-of-00001.parquet",
        allow_download=allow_hf_dataset_download,
    )

    if gsm_train_path is None or gsm_test_path is None:
        raise FileNotFoundError(f"Missing gsm8k_train.parquet or gsm8k_test.parquet under {data_dir}")

    gsm_train_rows = load_parquet_rows(gsm_train_path, limit=8)
    gsm_test_rows = load_parquet_rows(gsm_test_path, limit=100)
    if len(gsm_train_rows) != 8 or len(gsm_test_rows) != 100:
        raise ValueError(f"Expected 8 gsm8k_train and 100 gsm8k_test rows, got {len(gsm_train_rows)}/{len(gsm_test_rows)}")
    gsm_case_sha = compute_gsm8k_case_ids_sha256(gsm_test_rows)
    if gsm_case_sha != EXPECTED_GSM8K_100_CASE_IDS_SHA256:
        raise ValueError(
            f"GSM8K-100 case ID SHA-256 mismatch: got {gsm_case_sha}, expected {EXPECTED_GSM8K_100_CASE_IDS_SHA256}"
        )

    cal_prompts: list[str] = []
    for row in gsm_train_rows:
        cal_prompts.append(f"Question: {row['question']}\nAnswer: {row['answer']}")
    for row in DRY_RUN_HUMANEVAL_FIXTURES:
        cal_prompts.append(f"Complete the Python function:\n{row['prompt']}\n{row['canonical_solution']}")
    cal_prompts.extend(EXTRA_BENIGN_PYTHON_CALIBRATION)
    if len(cal_prompts) != 16:
        raise ValueError(f"Expected 16 zero-leak calibration prompts, got {len(cal_prompts)}")

    he_rows: list[dict[str, Any]] | None = None
    he_case_sha: str | None = None
    if he_test_path is not None:
        he_rows = load_parquet_rows(he_test_path, limit=164)
        if len(he_rows) != 164:
            raise ValueError(f"Expected 164 HumanEval rows, got {len(he_rows)}")
        he_case_sha = compute_humaneval_case_ids_sha256(he_rows)
        if he_case_sha != EXPECTED_HUMANEVAL_164_CASE_IDS_SHA256:
            raise ValueError(
                f"HumanEval-164 case ID SHA-256 mismatch: got {he_case_sha}, "
                f"expected {EXPECTED_HUMANEVAL_164_CASE_IDS_SHA256}"
            )
    elif allow_hf_dataset_download or require_humaneval:
        raise FileNotFoundError(f"Could not obtain required humaneval_test.parquet under {data_dir}")

    input_file_sha256: dict[str, str | None] = {
        "verified_sft.jsonl": _sha256_file(sft_path),
        "paired_dpo.jsonl": _sha256_file(dpo_path),
        "spark_arm64_gate4_verified_v1.jsonl": _sha256_file(g4_path),
        "gsm8k_train.parquet": _sha256_file(gsm_train_path),
        "gsm8k_test.parquet": _sha256_file(gsm_test_path),
        "humaneval_test.parquet": _sha256_file(he_test_path) if he_test_path is not None else None,
    }
    gsm_golds = [extract_gsm8k_answer(str(row["answer"])) for row in gsm_test_rows]
    dpo_task_ids = [str(row["task_id"]) for row in dpo_rows]
    return {
        "sft_rows": sft_rows,
        "dpo_rows": dpo_rows,
        "dpo_task_ids": dpo_task_ids,
        "heldout_rows": heldout_rows,
        "train_task_ids": train_task_ids,
        "heldout_task_ids": heldout_task_ids,
        "cal_prompts": cal_prompts,
        "humaneval_rows": he_rows,
        "gsm8k_rows": gsm_test_rows,
        "gsm8k_golds": gsm_golds,
        "humaneval_case_ids_sha256": he_case_sha,
        "gsm8k_case_ids_sha256": gsm_case_sha,
        "input_file_sha256": input_file_sha256,
        "sorted_train_ids_sha256": _sha256_compact_json_list(train_task_ids),
        "sorted_heldout_ids_sha256": _sha256_compact_json_list(heldout_task_ids),
    }


def resolve_runner_and_repo_hashes() -> dict[str, Any]:
    runner_path = Path(__file__).resolve()
    runner_sha256 = _sha256_file(runner_path)
    assert runner_sha256 is not None, f"Could not hash runner {runner_path}"
    train_recipe_path = REPO_ROOT / "lever_b" / "train_rlvr_recipe.py"
    eval_ret_path = REPO_ROOT / "lever_b" / "eval_retention.py"
    return {
        "runner_file": runner_path.name,
        "runner_path": str(runner_path),
        "runner_sha256": runner_sha256,
        "train_rlvr_recipe_sha256": _sha256_file(train_recipe_path),
        "eval_retention_sha256": _sha256_file(eval_ret_path),
    }


def resolve_model_provenance(model_id: str, *, local_files_only: bool = False) -> dict[str, Any]:
    """Resolve exact runner SHA-256, repo_ro hashes, and literal HF snapshot revision."""
    from huggingface_hub import hf_hub_download

    base_hashes = resolve_runner_and_repo_hashes()
    cfg_path = Path(hf_hub_download(model_id, filename="config.json", local_files_only=local_files_only))
    snap_dir = cfg_path.parent
    base_revision = snap_dir.name if snap_dir.parent.name == "snapshots" else "local_dir"
    # Ensure tokenizer/generation files are also resolved in the same snapshot when available
    for opt_fname in ("tokenizer_config.json", "tokenizer.json", "generation_config.json"):
        if not (snap_dir / opt_fname).is_file() and not local_files_only:
            try:
                hf_hub_download(
                    model_id,
                    filename=opt_fname,
                    revision=base_revision if base_revision != "local_dir" else None,
                    local_files_only=False,
                )
            except Exception:
                pass
    return {
        **base_hashes,
        "base_model_id": model_id,
        "base_revision": base_revision,
        "tokenizer_revision": base_revision,
        "snapshot_path": str(snap_dir),
        "config_sha256": _sha256_file(snap_dir / "config.json"),
        "tokenizer_config_sha256": _sha256_file(snap_dir / "tokenizer_config.json"),
        "tokenizer_json_sha256": _sha256_file(snap_dir / "tokenizer.json"),
        "generation_config_sha256": _sha256_file(snap_dir / "generation_config.json"),
    }


def _query_gpu_telemetry() -> dict[str, Any]:
    """Query live GPU temperature, power draw, and memory usage safely via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5.0,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "temp_c": float(parts[0]),
            "power_w": float(parts[1]),
            "mem_used_mib": float(parts[2]),
            "mem_total_mib": float(parts[3]),
            "gpu_util_pct": float(parts[4]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _strip_think(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    return cleaned if cleaned else text


def _extract_last_diff_block(raw_text: str) -> str:
    matches = DIFF_BLOCK_RE.findall(raw_text)
    if matches:
        return matches[-1].strip()
    return raw_text.strip()


def _format_security_user_prompt(bug_report_or_prompt: str) -> str:
    text = bug_report_or_prompt.strip()
    marker = "Security Defect Report"
    idx = text.find(marker)
    if idx >= 0:
        text = text[idx:].strip()
    return (
        f"{text}\n\n"
        "Provide the minimal unified diff security fix inside a single ```diff ... ``` block."
    )


def _apply_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    disable_thinking: bool,
) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        rendered = str(tokenizer.apply_chat_template(messages, **kwargs))
    except TypeError:
        kwargs.pop("enable_thinking", None)
        rendered = str(tokenizer.apply_chat_template(messages, **kwargs))
    if disable_thinking and add_generation_prompt and rendered.rstrip().endswith("<think>"):
        rendered = rendered.rstrip() + "\n</think>\n\n"
    return rendered


def _encode_prompt_completion_tail_safe(
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    completion_text: str,
    *,
    max_seq_tokens: int = 1536,
    min_completion_tokens: int = 256,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    prompt_str = _apply_chat(
        tokenizer,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    if prompt_str.rstrip().endswith("<think>"):
        completion_text = "</think>\n\n" + completion_text
    p_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    c_ids = list(tokenizer.encode(completion_text, add_special_tokens=False))
    if tokenizer.eos_token_id is not None:
        eos = int(tokenizer.eos_token_id)
        if not c_ids or c_ids[-1] != eos:
            c_ids.append(eos)

    max_comp = max(min_completion_tokens, max_seq_tokens - 384)
    if len(c_ids) > max_comp:
        c_ids = c_ids[: max_comp - 1] + ([int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else [])
    avail_prompt = max(128, max_seq_tokens - len(c_ids))
    if len(p_ids) > avail_prompt:
        head = avail_prompt * 2 // 3
        tail = avail_prompt - head
        p_ids = p_ids[:head] + p_ids[-tail:]

    input_ids = p_ids + c_ids
    mask = [0] * len(p_ids) + [1] * len(c_ids)
    return {
        "input_ids": input_ids,
        "assistant_mask": mask,
        "prompt_len": len(p_ids),
        "completion_len": len(c_ids),
        "rendered_prompt_head": prompt_str[:300],
        "rendered_prompt_tail": prompt_str[-120:],
    }


def _tokenize_real_datasets(
    raw_inputs: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    sft_rows = raw_inputs["sft_rows"]
    dpo_rows = raw_inputs["dpo_rows"]
    heldout_rows = raw_inputs["heldout_rows"]
    he_rows = raw_inputs["humaneval_rows"]
    gsm_test_rows = raw_inputs["gsm8k_rows"]
    assert he_rows is not None and len(he_rows) == 164, "Live run requires 164 HumanEval rows"

    sft_encoded: list[dict[str, Any]] = []
    for r in sft_rows:
        diff_txt = _extract_last_diff_block(str(r["response"]))
        completion = f"```diff\n{diff_txt}\n```"
        enc = _encode_prompt_completion_tail_safe(
            tokenizer,
            SECURITY_SYSTEM_PROMPT,
            _format_security_user_prompt(str(r["prompt"])),
            completion,
            max_seq_tokens=max_seq_tokens,
            disable_thinking=disable_thinking,
        )
        enc["task_id"] = str(r["task_id"])
        enc["patch_sha256"] = str(r.get("patch_sha256", ""))
        sft_encoded.append(enc)

    dpo_encoded: list[dict[str, Any]] = []
    for r in dpo_rows:
        c_diff = _extract_last_diff_block(str(r["chosen"]))
        r_diff = _extract_last_diff_block(str(r["rejected"]))
        assert c_diff != r_diff, f"Identical chosen/rejected diff for {r['task_id']}"
        u_prompt = _format_security_user_prompt(str(r["prompt"]))
        c_enc = _encode_prompt_completion_tail_safe(
            tokenizer,
            SECURITY_SYSTEM_PROMPT,
            u_prompt,
            f"```diff\n{c_diff}\n```",
            max_seq_tokens=max_seq_tokens,
            disable_thinking=disable_thinking,
        )
        r_enc = _encode_prompt_completion_tail_safe(
            tokenizer,
            SECURITY_SYSTEM_PROMPT,
            u_prompt,
            f"```diff\n{r_diff}\n```",
            max_seq_tokens=max_seq_tokens,
            disable_thinking=disable_thinking,
        )
        assert c_enc["input_ids"] != r_enc["input_ids"], f"Tokenized DPO pair identical for {r['task_id']}"
        dpo_encoded.append(
            {
                "task_id": str(r["task_id"]),
                "failure_contrast": str(r.get("failure_contrast", "failed")),
                "chosen": c_enc,
                "rejected": r_enc,
            }
        )

    sample_oss_prompt = _apply_chat(
        tokenizer,
        [
            {"role": "system", "content": SECURITY_SYSTEM_PROMPT},
            {"role": "user", "content": _format_security_user_prompt(str(heldout_rows[0]["bug_report"]))},
        ],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    sample_he_prompt = _apply_chat(
        tokenizer,
        [
            {"role": "system", "content": HUMANEVAL_SYSTEM_PROMPT},
            {"role": "user", "content": f"Complete this Python function:\n\n{he_rows[0]['prompt']}"},
        ],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    sample_gsm_prompt = _apply_chat(
        tokenizer,
        [
            {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
            {"role": "user", "content": str(gsm_test_rows[0]["question"])},
        ],
        add_generation_prompt=True,
        disable_thinking=disable_thinking,
    )
    rendered_prompt_samples = {
        "oss53_0_sha256": hashlib.sha256(sample_oss_prompt.encode("utf-8")).hexdigest(),
        "oss53_0_tail": sample_oss_prompt[-160:],
        "humaneval_0_sha256": hashlib.sha256(sample_he_prompt.encode("utf-8")).hexdigest(),
        "humaneval_0_full": sample_he_prompt,
        "gsm8k_0_sha256": hashlib.sha256(sample_gsm_prompt.encode("utf-8")).hexdigest(),
        "gsm8k_0_full": sample_gsm_prompt,
    }

    return {
        "sft": sft_encoded,
        "dpo": dpo_encoded,
        "dpo_task_ids": raw_inputs["dpo_task_ids"],
        "heldout_oss": heldout_rows,
        "train_task_ids": raw_inputs["train_task_ids"],
        "heldout_task_ids": raw_inputs["heldout_task_ids"],
        "cal_prompts": raw_inputs["cal_prompts"],
        "humaneval_rows": he_rows,
        "gsm8k_rows": gsm_test_rows,
        "gsm8k_golds": raw_inputs["gsm8k_golds"],
        "humaneval_case_ids_sha256": raw_inputs["humaneval_case_ids_sha256"],
        "gsm8k_case_ids_sha256": raw_inputs["gsm8k_case_ids_sha256"],
        "input_file_sha256": raw_inputs["input_file_sha256"],
        "sorted_train_ids_sha256": raw_inputs["sorted_train_ids_sha256"],
        "sorted_heldout_ids_sha256": raw_inputs["sorted_heldout_ids_sha256"],
        "rendered_prompt_samples": rendered_prompt_samples,
    }


# ---------------------------------------------------------------------------
# PyTorch model, WONM v3 training & evaluation helpers (lazy-imported torch!)
# ---------------------------------------------------------------------------


def _get_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None or lm_head is None:
        raise RuntimeError(f"Could not resolve backbone/lm_head from {type(base).__name__}")
    return backbone, lm_head


def _chunked_masked_logprob(
    model: Any,
    input_ids: Any,
    assistant_mask: Any,
    *,
    chunk_size: int = 128,
) -> tuple[Any, Any, int]:
    import torch
    import torch.nn.functional as F

    backbone, lm_head = _get_backbone_and_lm_head(model)
    hidden = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
    h_shift = hidden[:, :-1, :]
    t_shift = input_ids[:, 1:]
    m_shift = assistant_mask[:, 1:].bool()
    sel_h = h_shift[m_shift]
    sel_t = t_shift[m_shift]
    n_tok = int(sel_t.shape[0])
    if n_tok <= 0:
        raise RuntimeError("Zero masked assistant target tokens in _chunked_masked_logprob!")

    sum_lp = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        logits = lm_head(sel_h[start:end]).float()
        ce_sum = F.cross_entropy(logits, sel_t[start:end], reduction="sum")
        sum_lp = sum_lp - ce_sum
    mean_lp = sum_lp / float(n_tok)
    return sum_lp, mean_lp, n_tok


def _probe_last_token_logits(model: Any, tokenizer: Any, device: Any) -> np.ndarray:
    import torch

    was_training = bool(model.training)
    model.eval()
    try:
        enc = tokenizer(PROBE_PROMPT, return_tensors="pt", truncation=True, max_length=128)
        ids = enc["input_ids"].to(device)
        mask = enc.get("attention_mask")
        if mask is not None:
            mask = mask.to(device)
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, use_cache=False)
            logits = out.logits[0, -1, :].detach().to("cpu", dtype=torch.float32).numpy()
        assert_finite_tensor(logits, "probe_last_token_logits")
        return logits
    finally:
        if was_training:
            model.train()


def _measure_model_protected_leak(
    model: Any,
    projector: WONMv3GradientProjector,
    anchors: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    all_rel: list[float] = []
    all_scale_rel: list[float] = []
    lora_a_rel: list[float] = []
    lora_b_rel: list[float] = []
    lora_a_scale: list[float] = []
    lora_b_scale: list[float] = []
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        spec = projector._specs.get(name)
        if spec is None or name not in anchors or spec.basis.shape[1] == 0:
            continue
        w_cur = _to_numpy_f64(param)
        anchor = anchors[name]
        delta = w_cur - anchor
        disp_norm = float(np.linalg.norm(delta))
        anchor_norm = float(np.linalg.norm(anchor))
        if disp_norm <= 1e-12:
            continue
        abs_r, rel_r = _measure_protected_residual(delta, spec.basis, spec.mode, name)
        scale_rel = abs_r / max(anchor_norm, disp_norm, 1e-12)
        all_rel.append(rel_r)
        all_scale_rel.append(scale_rel)
        if "lora_A" in name:
            lora_a_rel.append(rel_r)
            lora_a_scale.append(scale_rel)
        elif "lora_B" in name:
            lora_b_rel.append(rel_r)
            lora_b_scale.append(scale_rel)
    return {
        "max_rel_leak": float(max(all_rel)) if all_rel else 0.0,
        "mean_rel_leak": float(sum(all_rel) / len(all_rel)) if all_rel else 0.0,
        "max_scale_norm_leak": float(max(all_scale_rel)) if all_scale_rel else 0.0,
        "mean_scale_norm_leak": float(sum(all_scale_rel) / len(all_scale_rel)) if all_scale_rel else 0.0,
        "lora_a_max_rel_leak": float(max(lora_a_rel)) if lora_a_rel else 0.0,
        "lora_b_max_rel_leak": float(max(lora_b_rel)) if lora_b_rel else 0.0,
        "lora_a_max_scale_norm_leak": float(max(lora_a_scale)) if lora_a_scale else 0.0,
        "lora_b_max_scale_norm_leak": float(max(lora_b_scale)) if lora_b_scale else 0.0,
    }


def _summarize_lora_ab_norms(model: Any) -> dict[str, Any]:
    a_n, b_n = [], []
    for name, p in model.named_parameters():
        if not getattr(p, "requires_grad", False):
            continue
        nrm = float(np.linalg.norm(_to_numpy_f64(p)))
        if "lora_A" in name:
            a_n.append(nrm)
        elif "lora_B" in name:
            b_n.append(nrm)

    def _s(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "min": 0.0, "mean": 0.0, "max": 0.0, "total": 0.0}
        return {
            "count": len(vals),
            "min": round(float(min(vals)), 6),
            "mean": round(float(sum(vals) / len(vals)), 6),
            "max": round(float(max(vals)), 6),
            "total": round(float(sum(vals)), 6),
        }

    return {"lora_A": _s(a_n), "lora_B": _s(b_n)}


def load_pure_bf16_model_and_tokenizer(
    model_id: str,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
) -> tuple[Any, Any]:
    """Load base model strictly in FULL PURE BF16 (zero NF4 quantization confound!) on CUDA:0."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rev_kw: dict[str, Any] = {}
    if revision and revision != "local_dir":
        rev_kw["revision"] = revision

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only, **rev_kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=local_files_only,
            **rev_kw,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=local_files_only,
            **rev_kw,
        )
    model.config.use_cache = True
    return model, tok


def evaluate_heldout_security_patches(
    model: Any,
    tokenizer: Any,
    heldout_rows: Sequence[Mapping[str, Any]],
    *,
    max_seq_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model.eval()
    model.config.use_cache = False
    backbone, lm_head = _get_backbone_and_lm_head(model)
    device = next(model.parameters()).device

    items: list[dict[str, Any]] = []
    total_nll_sum = 0.0
    total_toks = 0
    total_correct = 0
    total_added_nll_sum = 0.0
    total_added_toks = 0
    total_added_correct = 0

    t0 = time.time()
    with torch.no_grad():
        for row in heldout_rows:
            code_diff = str(row["code_diff"]).strip()
            completion = f"```diff\n{code_diff}\n```"
            enc = _encode_prompt_completion_tail_safe(
                tokenizer,
                SECURITY_SYSTEM_PROMPT,
                _format_security_user_prompt(str(row["bug_report"])),
                completion,
                max_seq_tokens=max_seq_tokens,
                disable_thinking=disable_thinking,
            )
            ids = enc["input_ids"]
            p_len = enc["prompt_len"]
            c_ids = ids[p_len:]

            added_line_flags: list[bool] = []
            in_added_line = False
            cur_line_buf = ""
            for tid in c_ids:
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                if "\n" in piece:
                    parts = piece.split("\n")
                    flag = in_added_line
                    cur_line_buf = parts[-1]
                    in_added_line = cur_line_buf.startswith("+") and not cur_line_buf.startswith("+++")
                    added_line_flags.append(flag)
                else:
                    cur_line_buf += piece
                    if cur_line_buf.startswith("+") and not cur_line_buf.startswith("+++"):
                        in_added_line = True
                    added_line_flags.append(in_added_line)

            id_t = torch.tensor([ids], dtype=torch.long, device=device)
            hidden = backbone(input_ids=id_t, use_cache=False).last_hidden_state
            h_comp = hidden[0, p_len - 1 : len(ids) - 1, :]
            t_comp = id_t[0, p_len:]
            n_c = int(t_comp.shape[0])

            nll_vec_parts: list[Any] = []
            corr_vec_parts: list[Any] = []
            for s in range(0, n_c, 128):
                e = min(n_c, s + 128)
                logits = lm_head(h_comp[s:e]).float()
                nll_vec_parts.append(F.cross_entropy(logits, t_comp[s:e], reduction="none"))
                preds = logits.argmax(dim=-1)
                corr_vec_parts.append((preds == t_comp[s:e]).float())
            nll_vec = torch.cat(nll_vec_parts).cpu().numpy()
            corr_vec = torch.cat(corr_vec_parts).cpu().numpy()
            add_mask = np.asarray(added_line_flags[:n_c], dtype=bool)

            item_nll = float(nll_vec.mean())
            item_acc = float(corr_vec.mean())
            n_add = int(add_mask.sum())
            item_add_nll = float(nll_vec[add_mask].mean()) if n_add > 0 else item_nll
            item_add_acc = float(corr_vec[add_mask].mean()) if n_add > 0 else item_acc

            total_nll_sum += float(nll_vec.sum())
            total_toks += n_c
            total_correct += int(corr_vec.sum())
            if n_add > 0:
                total_added_nll_sum += float(nll_vec[add_mask].sum())
                total_added_toks += n_add
                total_added_correct += int(corr_vec[add_mask].sum())

            items.append(
                {
                    "task_id": str(row["task_id"]),
                    "language": str(row.get("language", "")),
                    "n_tokens": n_c,
                    "nll": round(item_nll, 6),
                    "top1_acc": round(item_acc, 6),
                    "n_added_tokens": n_add,
                    "added_nll": round(item_add_nll, 6),
                    "added_top1_acc": round(item_add_acc, 6),
                }
            )

    macro_nll = float(np.mean([x["nll"] for x in items]))
    micro_nll = total_nll_sum / max(1, total_toks)
    macro_acc = float(np.mean([x["top1_acc"] for x in items]))
    micro_acc = total_correct / max(1, total_toks)
    macro_add_nll = float(np.mean([x["added_nll"] for x in items]))
    micro_add_nll = total_added_nll_sum / max(1, total_added_toks)
    macro_add_acc = float(np.mean([x["added_top1_acc"] for x in items]))
    micro_add_acc = total_added_correct / max(1, total_added_toks)

    return {
        "n_tasks": len(items),
        "total_diff_tokens": total_toks,
        "total_added_tokens": total_added_toks,
        "macro_nll": round(macro_nll, 6),
        "micro_nll": round(micro_nll, 6),
        "micro_perplexity": round(math.exp(min(micro_nll, 20.0)), 4),
        "macro_top1_acc_pct": round(100.0 * macro_acc, 4),
        "micro_top1_acc_pct": round(100.0 * micro_acc, 4),
        "macro_added_nll": round(macro_add_nll, 6),
        "micro_added_nll": round(micro_add_nll, 6),
        "macro_added_top1_acc_pct": round(100.0 * macro_add_acc, 4),
        "micro_added_top1_acc_pct": round(100.0 * micro_add_acc, 4),
        "elapsed_s": round(time.time() - t0, 2),
        "per_item": items,
    }


def evaluate_dpo_preference_margin(
    model: Any,
    dpo_encoded: Sequence[Mapping[str, Any]],
    ref_logprobs: Sequence[tuple[float, float]],
) -> dict[str, Any]:
    import torch

    model.eval()
    model.config.use_cache = False
    device = next(model.parameters()).device
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for dp, (ref_c, ref_r) in zip(dpo_encoded, ref_logprobs):
            c_ids = torch.tensor([dp["chosen"]["input_ids"]], dtype=torch.long, device=device)
            c_msk = torch.tensor([dp["chosen"]["assistant_mask"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([dp["rejected"]["input_ids"]], dtype=torch.long, device=device)
            r_msk = torch.tensor([dp["rejected"]["assistant_mask"]], dtype=torch.long, device=device)
            pi_c_sum, pi_c_mean, n_c = _chunked_masked_logprob(model, c_ids, c_msk, chunk_size=128)
            pi_r_sum, pi_r_mean, n_r = _chunked_masked_logprob(model, r_ids, r_msk, chunk_size=128)
            pi_c_v = float(pi_c_sum.item())
            pi_r_v = float(pi_r_sum.item())
            implicit_reward_margin = (pi_c_v - ref_c) - (pi_r_v - ref_r)
            mean_tok_margin = float(pi_c_mean.item() - pi_r_mean.item())
            rows.append(
                {
                    "task_id": dp["task_id"],
                    "failure_contrast": dp["failure_contrast"],
                    "chosen_tokens": n_c,
                    "rejected_tokens": n_r,
                    "pi_chosen_sum": round(pi_c_v, 4),
                    "ref_chosen_sum": round(ref_c, 4),
                    "pi_rejected_sum": round(pi_r_v, 4),
                    "ref_rejected_sum": round(ref_r, 4),
                    "implicit_reward_margin": round(implicit_reward_margin, 4),
                    "mean_tok_logprob_margin": round(mean_tok_margin, 6),
                    "preferred_by_implicit_reward": implicit_reward_margin > 0.0,
                    "preferred_by_mean_logprob": mean_tok_margin > 0.0,
                }
            )
    return {
        "n_pairs": len(rows),
        "mean_implicit_reward_margin": round(float(np.mean([r["implicit_reward_margin"] for r in rows])), 4),
        "mean_tok_logprob_margin": round(float(np.mean([r["mean_tok_logprob_margin"] for r in rows])), 6),
        "implicit_reward_win_count": sum(int(r["preferred_by_implicit_reward"]) for r in rows),
        "mean_logprob_win_count": sum(int(r["preferred_by_mean_logprob"]) for r in rows),
        "per_pair": rows,
    }


def evaluate_humaneval_164(
    model: Any,
    tokenizer: Any,
    he_rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    import torch

    model.eval()
    model.config.use_cache = True
    prev_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    prompts = [
        _apply_chat(
            tokenizer,
            [
                {"role": "system", "content": HUMANEVAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"Complete this Python function:\n\n{r['prompt']}"},
            ],
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
        for r in he_rows
    ]

    t0 = time.time()
    generations: list[tuple[str, int]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for idx in range(len(batch_prompts)):
                new_toks = gen_ids[idx, in_len:]
                n_gen = int((new_toks != tokenizer.pad_token_id).sum().item())
                txt = tokenizer.decode(new_toks, skip_special_tokens=True)
                generations.append((txt, n_gen))

    gen_elapsed = time.time() - t0
    tokenizer.padding_side = prev_pad_side

    def _score_one(args_tuple: tuple[int, Mapping[str, Any], tuple[str, int]]) -> dict[str, Any]:
        idx, row, (raw_txt, n_gen) = args_tuple
        cleaned = _strip_think(raw_txt)
        ok, status = check_humaneval_solution(
            str(row["prompt"]),
            cleaned,
            str(row["test"]),
            str(row["entry_point"]),
            timeout_s=10.0,
            sandbox_mode="subprocess",
        )
        if not ok and cleaned != raw_txt:
            ok2, st2 = check_humaneval_solution(
                str(row["prompt"]),
                raw_txt,
                str(row["test"]),
                str(row["entry_point"]),
                timeout_s=10.0,
                sandbox_mode="subprocess",
            )
            if ok2:
                ok, status = ok2, st2
        return {
            "idx": idx,
            "task_id": str(row["task_id"]),
            "entry_point": str(row["entry_point"]),
            "passed": bool(ok),
            "status": str(status)[:120],
            "gen_tokens": int(n_gen),
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        per_item = list(pool.map(_score_one, [(i, r, g) for i, (r, g) in enumerate(zip(he_rows, generations))]))

    passed = sum(int(x["passed"]) for x in per_item)
    total = len(per_item)
    return {
        "passed": passed,
        "total": total,
        "pct": round(100.0 * passed / total, 4),
        "gen_elapsed_s": round(gen_elapsed, 2),
        "total_elapsed_s": round(time.time() - t0, 2),
        "mean_gen_tokens": round(float(np.mean([x["gen_tokens"] for x in per_item])), 1),
        "per_item": per_item,
    }


def evaluate_gsm8k_100(
    model: Any,
    tokenizer: Any,
    gsm_rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    import torch

    model.eval()
    model.config.use_cache = True
    prev_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    prompts = [
        _apply_chat(
            tokenizer,
            [
                {"role": "system", "content": GSM8K_SYSTEM_PROMPT},
                {"role": "user", "content": str(r["question"])},
            ],
            add_generation_prompt=True,
            disable_thinking=disable_thinking,
        )
        for r in gsm_rows
    ]

    t0 = time.time()
    per_item: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_rows = gsm_rows[start : start + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            in_len = int(enc["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for j, row in enumerate(batch_rows):
                new_toks = gen_ids[j, in_len:]
                n_gen = int((new_toks != tokenizer.pad_token_id).sum().item())
                raw_txt = tokenizer.decode(new_toks, skip_special_tokens=True)
                cleaned = _strip_think(raw_txt)
                gold = extract_gsm8k_answer(str(row["answer"]))
                pred = extract_gsm8k_answer(cleaned)
                if pred is None and cleaned != raw_txt:
                    pred = extract_gsm8k_answer(raw_txt)
                ok = gold is not None and pred is not None and pred == gold
                per_item.append(
                    {
                        "idx": start + j,
                        "gold": gold,
                        "pred": pred,
                        "passed": bool(ok),
                        "gen_tokens": int(n_gen),
                    }
                )

    tokenizer.padding_side = prev_pad_side
    passed = sum(int(x["passed"]) for x in per_item)
    total = len(per_item)
    return {
        "passed": passed,
        "total": total,
        "pct": round(100.0 * passed / total, 4),
        "total_elapsed_s": round(time.time() - t0, 2),
        "mean_gen_tokens": round(float(np.mean([x["gen_tokens"] for x in per_item])), 1),
        "per_item": per_item,
    }


def precompute_dpo_ref_logprobs(
    model: Any,
    dpo_encoded: Sequence[Mapping[str, Any]],
) -> list[tuple[float, float]]:
    import torch

    model.eval()
    model.config.use_cache = False
    device = next(model.parameters()).device
    refs: list[tuple[float, float]] = []
    with torch.no_grad():
        for dp in dpo_encoded:
            c_ids = torch.tensor([dp["chosen"]["input_ids"]], dtype=torch.long, device=device)
            c_msk = torch.tensor([dp["chosen"]["assistant_mask"]], dtype=torch.long, device=device)
            r_ids = torch.tensor([dp["rejected"]["input_ids"]], dtype=torch.long, device=device)
            r_msk = torch.tensor([dp["rejected"]["assistant_mask"]], dtype=torch.long, device=device)
            ref_c, _, _ = _chunked_masked_logprob(model, c_ids, c_msk, chunk_size=128)
            ref_r, _, _ = _chunked_masked_logprob(model, r_ids, r_msk, chunk_size=128)
            rc_v = float(ref_c.item())
            rr_v = float(ref_r.item())
            assert math.isfinite(rc_v) and math.isfinite(rr_v)
            refs.append((rc_v, rr_v))
    return refs


def _build_hyperparameters_dict(
    arm_spec: Mapping[str, Any],
    *,
    optimizer_type: str,
    seed: int,
    max_seq_tokens: int,
    eval_batch_size: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    use_wonm = bool(arm_spec["use_wonm"])
    use_cons = bool(arm_spec.get("use_consolidation", use_wonm))
    return {
        "seed": int(seed),
        "quantization": QUANTIZATION,
        "steps": int(arm_spec["steps"]),
        "lr": float(arm_spec["lr"]),
        "grad_accum": int(arm_spec["grad_accum"]),
        "weight_decay": 0.01,
        "grad_clip_max_norm": 1.0,
        "optimizer_type": optimizer_type,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "lora_target_suffixes": list(TARGET_SUFFIXES),
        "use_dpo": bool(arm_spec["use_dpo"]),
        "dpo_beta": float(arm_spec.get("dpo_beta", 0.5)) if arm_spec["use_dpo"] else 0.0,
        "dpo_kl_scale": float(arm_spec.get("dpo_kl_scale", 0.1)) if arm_spec["use_dpo"] else 0.0,
        "use_wonm_v3": use_wonm,
        "wonm_rank_ratio": 0.25 if use_wonm else None,
        "wonm_fisher_damping": 0.25 if use_wonm else None,
        "wonm_fisher_anchor_lambda": 0.05 if use_wonm else None,
        "wonm_defer_anchor_to_step": True if use_wonm else None,
        "use_consolidation": use_cons,
        "consolidation_scale": float(arm_spec.get("consolidation_scale", 0.85)) if use_cons else 1.0,
        "consolidation_clamp": bool(arm_spec.get("consolidation_clamp", use_cons)),
        "consolidation_project": bool(arm_spec.get("consolidation_project", use_wonm)) if use_cons else False,
        "max_frobenius_drift": float(arm_spec.get("max_frobenius_drift", 0.03)) if use_cons else None,
        "max_abs_lora_b_norm": float(arm_spec.get("max_abs_lora_b_norm", 1.0)) if use_cons else None,
        "zero_anchor_eps": 1e-6 if use_cons else None,
        "max_seq_tokens": int(max_seq_tokens),
        "eval_batch_size": int(eval_batch_size),
        "he_max_new_tokens": int(he_max_new_tokens),
        "gsm_max_new_tokens": int(gsm_max_new_tokens),
        "disable_thinking": bool(disable_thinking),
        "decoding_mode": "greedy",
        "padding_side": "left",
    }


def _evaluate_and_write_receipt(
    *,
    model: Any,
    tokenizer: Any,
    arm_spec: Mapping[str, Any],
    model_id: str,
    optimizer_type: str,
    provenance: Mapping[str, Any],
    datasets: Mapping[str, Any],
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    out_dir: Path,
    out_root: Path,
    drive_sync_dir: Path | None,
    eval_batch_size: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    max_seq_tokens: int,
    disable_thinking: bool,
    seed: int,
    t_arm0: float,
    train_report: Mapping[str, Any],
    wonm_report: Mapping[str, Any],
    adapter_meta: Mapping[str, Any] | None,
    probe_shift: Mapping[str, Any] | None,
    pre_cons_probe_shift: Mapping[str, Any] | None,
    gpu_start_telemetry: Mapping[str, Any],
    chain_provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    import torch

    arm_name = str(arm_spec["name"])
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    for _mod in model.modules():
        if hasattr(_mod, "gradient_checkpointing"):
            _mod.gradient_checkpointing = False
    model.config.use_cache = True
    model.eval()

    print(f"[{arm_name}] Evaluating Held-Out OSS-53 Security Patches...", flush=True)
    sec_eval = evaluate_heldout_security_patches(
        model,
        tokenizer,
        datasets["heldout_oss"],
        max_seq_tokens=max_seq_tokens,
        disable_thinking=disable_thinking,
    )
    print(
        f"[{arm_name}] Held-Out OSS-53: micro_nll={sec_eval['micro_nll']:.4f} "
        f"(macro={sec_eval['macro_nll']:.4f}, ppl={sec_eval['micro_perplexity']:.2f}) | "
        f"diff_acc={sec_eval['micro_top1_acc_pct']:.2f}% | added_acc={sec_eval['micro_added_top1_acc_pct']:.2f}% "
        f"({sec_eval['elapsed_s']}s)",
        flush=True,
    )

    dpo_eval = evaluate_dpo_preference_margin(model, datasets["dpo"], ref_dpo_logprobs)
    print(
        f"[{arm_name}] Real Paired DPO-7: mean_reward_margin={dpo_eval['mean_implicit_reward_margin']:+.3f} "
        f"({dpo_eval['implicit_reward_win_count']}/{dpo_eval['n_pairs']}) | "
        f"mean_tok_margin={dpo_eval['mean_tok_logprob_margin']:+.4f} "
        f"({dpo_eval['mean_logprob_win_count']}/{dpo_eval['n_pairs']})",
        flush=True,
    )

    print(f"[{arm_name}] Evaluating HumanEval-164 (batch={eval_batch_size}, max_new={he_max_new_tokens})...", flush=True)
    he_eval = evaluate_humaneval_164(
        model,
        tokenizer,
        datasets["humaneval_rows"],
        batch_size=eval_batch_size,
        max_new_tokens=he_max_new_tokens,
        disable_thinking=disable_thinking,
    )
    print(
        f"[{arm_name}] HumanEval-164: {he_eval['passed']}/{he_eval['total']} ({he_eval['pct']:.2f}%) "
        f"in {he_eval['total_elapsed_s']}s (mean_tok={he_eval['mean_gen_tokens']})",
        flush=True,
    )

    print(f"[{arm_name}] Evaluating GSM8K-100 (batch={eval_batch_size}, max_new={gsm_max_new_tokens})...", flush=True)
    gsm_eval = evaluate_gsm8k_100(
        model,
        tokenizer,
        datasets["gsm8k_rows"],
        batch_size=eval_batch_size,
        max_new_tokens=gsm_max_new_tokens,
        disable_thinking=disable_thinking,
    )
    print(
        f"[{arm_name}] GSM8K-100: {gsm_eval['passed']}/{gsm_eval['total']} ({gsm_eval['pct']:.2f}%) "
        f"in {gsm_eval['total_elapsed_s']}s (mean_tok={gsm_eval['mean_gen_tokens']})",
        flush=True,
    )

    peak_alloc = round(torch.cuda.max_memory_allocated() / float(1024**3), 4)
    peak_res = round(torch.cuda.max_memory_reserved() / float(1024**3), 4)
    mem_snap = capture_memory_snapshot(f"end_{arm_name}")
    gpu_end_telemetry = _query_gpu_telemetry()

    hyperparams = _build_hyperparameters_dict(
        arm_spec,
        optimizer_type=optimizer_type,
        seed=seed,
        max_seq_tokens=max_seq_tokens,
        eval_batch_size=eval_batch_size,
        he_max_new_tokens=he_max_new_tokens,
        gsm_max_new_tokens=gsm_max_new_tokens,
        disable_thinking=disable_thinking,
    )

    receipt: dict[str, Any] = {
        "arm_name": arm_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_arm_elapsed_s": round(time.time() - t_arm0, 2),
        "runner_sha256": provenance["runner_sha256"],
        "base_revision": provenance["base_revision"],
        "model_id": model_id,
        "quantization": QUANTIZATION,
        "seed": int(seed),
        "disable_thinking": bool(disable_thinking),
        "hyperparameters": hyperparams,
        "provenance": {
            **dict(provenance),
            "rendered_prompt_samples": datasets["rendered_prompt_samples"],
        },
        "arm_spec": dict(arm_spec),
        "environment": {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / float(1024**3), 4),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "colab_runtime": Path("/content").is_dir(),
            "gpu_telemetry_start": dict(gpu_start_telemetry),
            "gpu_telemetry_end": gpu_end_telemetry,
        },
        "data_provenance": {
            "sft_count": len(datasets["sft"]),
            "dpo_count": len(datasets["dpo"]),
            "train_unique_task_ids": len(datasets["train_task_ids"]),
            "heldout_oss_count": len(datasets["heldout_oss"]),
            "train_heldout_overlap": 0,
            "humaneval_case_ids_sha256": datasets["humaneval_case_ids_sha256"],
            "gsm8k_case_ids_sha256": datasets["gsm8k_case_ids_sha256"],
            "input_file_sha256": dict(datasets["input_file_sha256"]),
            "sorted_train_ids_sha256": datasets["sorted_train_ids_sha256"],
            "sorted_heldout_ids_sha256": datasets["sorted_heldout_ids_sha256"],
        },
        "training": dict(train_report),
        "wonm_v3": dict(wonm_report),
        "adapter": dict(adapter_meta) if adapter_meta is not None else None,
        "probe_shift_vs_base": dict(probe_shift) if probe_shift is not None else None,
        "pre_consolidation_probe_shift_vs_base": dict(pre_cons_probe_shift) if pre_cons_probe_shift is not None else None,
        "eval_heldout_oss_53": sec_eval,
        "eval_dpo_7": dpo_eval,
        "eval_humaneval_164": he_eval,
        "eval_gsm8k_100": gsm_eval,
        "cuda_memory": {
            "arm_peak_allocated_gib": peak_alloc,
            "arm_peak_reserved_gib": peak_res,
            "final_snapshot": mem_snap,
        },
    }
    if chain_provenance:
        for ck, cv in chain_provenance.items():
            receipt[str(ck)] = cv

    receipt_path = out_dir / f"{arm_name}_receipt.json"
    _atomic_write_json(receipt_path, receipt)
    mirrored = _mirror_to_drive(receipt_path, out_root, drive_sync_dir)
    mirror_note = f" + Drive({mirrored})" if mirrored is not None else ""
    print(
        f"[{arm_name}] Atomically saved receipt -> {receipt_path}{mirror_note} "
        f"(peak_vram={peak_alloc:.2f}/{peak_res:.2f} GiB, gpu_temp={gpu_end_telemetry.get('temp_c', 'n/a')}C)",
        flush=True,
    )
    return receipt


def _restore_trainable_cpu_state(model: Any, cpu_state: Mapping[str, Any]) -> None:
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in cpu_state:
                param.copy_(cpu_state[name].to(device=param.device, dtype=param.dtype))


def _restore_anchors_in_place(model: Any, anchors: Mapping[str, np.ndarray]) -> None:
    import torch

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in anchors and getattr(param, "requires_grad", False):
                param.copy_(torch.from_numpy(anchors[name]).to(device=param.device, dtype=param.dtype))


def run_arm(
    *,
    arm_spec: Mapping[str, Any],
    chained_specs: Sequence[Mapping[str, Any]],
    model_id: str,
    optimizer_type: str,
    provenance: Mapping[str, Any],
    datasets: Mapping[str, Any],
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    base_probe_logits: np.ndarray,
    out_dir: Path,
    out_root: Path,
    drive_sync_dir: Path | None,
    eval_batch_size: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    max_seq_tokens: int,
    disable_thinking: bool,
    seed: int,
    local_files_only: bool,
    save_adapters: bool,
) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig as PeftLoraConfig, get_peft_model

    arm_name = str(arm_spec["name"])
    steps = int(arm_spec["steps"])
    lr = float(arm_spec["lr"])
    use_dpo = bool(arm_spec["use_dpo"])
    use_wonm = bool(arm_spec["use_wonm"])
    use_cons = bool(arm_spec.get("use_consolidation", use_wonm))
    cons_scale = float(arm_spec.get("consolidation_scale", 0.85))
    cons_clamp = bool(arm_spec.get("consolidation_clamp", use_cons))
    cons_project = bool(arm_spec.get("consolidation_project", use_wonm))
    max_frob_drift = float(arm_spec.get("max_frobenius_drift", 0.03 if cons_clamp else 1e9))
    max_abs_b = float(arm_spec.get("max_abs_lora_b_norm", 1.0 if cons_clamp else 1e9))
    audit_naive_leak = bool(arm_spec.get("audit_naive_subspace_leak", False))
    grad_accum = int(arm_spec["grad_accum"])
    dpo_beta = float(arm_spec.get("dpo_beta", 0.5))
    dpo_kl_scale = float(arm_spec.get("dpo_kl_scale", 0.1))

    gpu_start = _query_gpu_telemetry()
    print(
        f"\n{'='*88}\n[COLAB BF16 ARM] {arm_name} | model={model_id} (PURE BF16) rev={provenance['base_revision'][:12]} | "
        f"steps={steps} lr={lr:.1e} dpo={use_dpo} wonm={use_wonm} "
        f"cons={use_cons}(scale={cons_scale},clamp={cons_clamp},proj={cons_project}) seed={seed} | "
        f"gpu_temp={gpu_start.get('temp_c', 'n/a')}C\n{'='*88}",
        flush=True,
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    t_arm0 = time.time()
    model, tokenizer = load_pure_bf16_model_and_tokenizer(
        model_id,
        revision=provenance["base_revision"],
        local_files_only=local_files_only,
    )
    device = next(model.parameters()).device

    train_report: dict[str, Any] = {"trained": False, "actual_optimizer_type": None}
    wonm_report: dict[str, Any] = {"enabled": False}
    adapter_meta: dict[str, Any] | None = None
    probe_shift: dict[str, Any] | None = None
    pre_cons_probe_shift: dict[str, Any] | None = None

    pre_cons_cpu_state: dict[str, Any] | None = None
    projector: WONMv3GradientProjector | None = None
    anchors: dict[str, np.ndarray] = {}
    cal_summary: dict[str, Any] = {}
    projector_telemetry: dict[str, Any] = {}
    pre_proj_leaks: list[float] = []
    post_proj_leaks: list[float] = []
    post_proj_scale_leaks: list[float] = []
    post_proj_lora_b_leaks: list[float] = []
    norms_before_cons: dict[str, Any] = {}

    if steps > 0:
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        target_modules = select_lora_target_module_names(
            model,
            TARGET_SUFFIXES,
            exclude_routed_experts=True,
            exclude_vision_blocks=True,
            require_nonzero=True,
            require_gdn_if_present=False,
        )
        peft_cfg = PeftLoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            init_lora_weights=True,
        )
        model = get_peft_model(model, peft_cfg)
        peft_audit = verify_peft_lora_and_router_freeze(
            model,
            exclude_routed_experts=True,
            exclude_vision_blocks=True,
            freeze_moe_router=False,
            expected_target_modules=target_modules,
        )
        init_norms = _summarize_lora_ab_norms(model)
        assert init_norms["lora_B"]["max"] == 0.0, f"Expected exact zero lora_B init, got {init_norms['lora_B']}"

        if use_wonm:
            t_cal = time.time()
            projector = WONMv3GradientProjector(
                rank_ratio=0.25,
                fisher_damping=0.25,
                fisher_anchor_lambda=0.05,
                defer_anchor_to_step=True,
            )
            cal_report = calibrate_wonm_v3_on_torch_model(
                model=model,
                tokenizer=tokenizer,
                projector=projector,
                calibration_prompts=datasets["cal_prompts"],
                max_length=256,
                max_act_tokens_per_prompt=16,
                calibration_provenance="gsm8k_train_8_plus_python_coding_8_zero_leak",
            )
            anchors = cal_report.pop("anchors")
            ortho_errs = []
            for spec in projector._specs.values():
                k = int(spec.basis.shape[1])
                if k > 0:
                    ortho_errs.append(float(np.linalg.norm(spec.basis.T @ spec.basis - np.eye(k))))
            max_ortho_err = float(max(ortho_errs)) if ortho_errs else 0.0
            assert cal_report["calibrated_parameter_count"] == cal_report["expected_trainable_count"]
            assert cal_report["min_effective_rank"] > 0 and max_ortho_err < 1e-5
            hooks_attached = projector.attach_hooks(model)
            assert hooks_attached == cal_report["expected_trainable_count"]
            cal_summary = {
                "duration_s": round(time.time() - t_cal, 2),
                "calibrated_params": int(cal_report["calibrated_parameter_count"]),
                "min_effective_rank": int(cal_report["min_effective_rank"]),
                "mean_effective_rank": round(float(cal_report["mean_effective_rank"]), 2),
                "max_effective_rank": int(cal_report["max_effective_rank"]),
                "max_basis_ortho_err": max_ortho_err,
                "hooks_attached": hooks_attached,
                "calibration_dataset_sha256": cal_report.get("calibration_dataset_sha256"),
            }
            print(
                f"[{arm_name}] WONM v3 calibrated in {cal_summary['duration_s']}s | "
                f"params={cal_summary['calibrated_params']} | rank={cal_summary['min_effective_rank']}/"
                f"{cal_summary['mean_effective_rank']}/{cal_summary['max_effective_rank']} | "
                f"ortho_err={max_ortho_err:.2e}",
                flush=True,
            )
        elif use_cons or audit_naive_leak:
            anchors = snapshot_trainable_anchors(model)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer, opt_info = build_spark_optimizer(
            trainable_params,
            lr=lr,
            weight_decay=0.01,
            optimizer_type=optimizer_type,
            cuda_available=True,
        )

        # Exact deterministic schedule matching run_causal_multiseed_ablation.py bit-for-bit
        sft_items = [("sft", ex) for ex in datasets["sft"]]
        dpo_items = [("dpo", idx) for idx in range(len(datasets["dpo"]))] if use_dpo else []
        schedule: list[tuple[str, Any]] = []
        epoch_i = 0
        while len(schedule) < steps * grad_accum:
            epoch_pool = list(sft_items) + list(dpo_items)
            rng_ep = random.Random(seed + 1000 * epoch_i)
            rng_ep.shuffle(epoch_pool)
            schedule.extend(epoch_pool)
            epoch_i += 1
        schedule = schedule[: steps * grad_accum]

        model.train()
        t_tr = time.time()
        sft_losses: list[float] = []
        dpo_losses: list[float] = []
        dpo_margins: list[float] = []
        applied_sft = 0
        applied_dpo = 0

        for step_idx in range(1, steps + 1):
            window = schedule[(step_idx - 1) * grad_accum : step_idx * grad_accum]
            w_len = float(len(window))
            optimizer.zero_grad(set_to_none=True)

            step_sft_vals: list[float] = []
            step_dpo_vals: list[float] = []

            for kind, payload in window:
                if kind == "sft":
                    s_ids = torch.tensor([payload["input_ids"]], dtype=torch.long, device=device)
                    s_msk = torch.tensor([payload["assistant_mask"]], dtype=torch.long, device=device)
                    _, mean_lp, _ = _chunked_masked_logprob(model, s_ids, s_msk, chunk_size=128)
                    loss = -mean_lp
                    assert_finite_tensor(loss, f"{arm_name}_step{step_idx}_sft")
                    (loss / w_len).backward()
                    lv = float(loss.detach().item())
                    sft_losses.append(lv)
                    step_sft_vals.append(lv)
                    applied_sft += 1
                else:
                    dp = datasets["dpo"][payload]
                    ref_c, ref_r = ref_dpo_logprobs[payload]
                    c_ids = torch.tensor([dp["chosen"]["input_ids"]], dtype=torch.long, device=device)
                    c_msk = torch.tensor([dp["chosen"]["assistant_mask"]], dtype=torch.long, device=device)
                    r_ids = torch.tensor([dp["rejected"]["input_ids"]], dtype=torch.long, device=device)
                    r_msk = torch.tensor([dp["rejected"]["assistant_mask"]], dtype=torch.long, device=device)
                    pi_c, _, _ = _chunked_masked_logprob(model, c_ids, c_msk, chunk_size=128)
                    pi_r, _, _ = _chunked_masked_logprob(model, r_ids, r_msk, chunk_size=128)
                    margin = dpo_kl_scale * ((pi_c - ref_c) - (pi_r - ref_r))
                    l_dpo = -F.logsigmoid(margin)
                    loss = dpo_beta * l_dpo
                    assert_finite_tensor(loss, f"{arm_name}_step{step_idx}_dpo")
                    (loss / w_len).backward()
                    dlv = float(l_dpo.detach().item())
                    dmv = float(margin.detach().item())
                    dpo_losses.append(dlv)
                    dpo_margins.append(dmv)
                    step_dpo_vals.append(dlv)
                    applied_dpo += 1

            if use_wonm and projector is not None:
                projector.apply_anchor_before_step(model)

            assert_finite_gradients(model.named_parameters())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
            assert math.isfinite(grad_norm), f"Non-finite grad_norm at step {step_idx}"
            optimizer.step()

            if use_wonm and projector is not None:
                audit_step = step_idx in (1, 10, 20, 30, steps)
                if audit_step:
                    lk_pre = _measure_model_protected_leak(model, projector, anchors)
                    pre_proj_leaks.append(lk_pre["max_rel_leak"])
                projector.project_post_step_displacement(model, anchors=anchors)
                if audit_step:
                    lk_post = _measure_model_protected_leak(model, projector, anchors)
                    post_proj_leaks.append(lk_post["max_rel_leak"])
                    post_proj_scale_leaks.append(lk_post["max_scale_norm_leak"])
                    post_proj_lora_b_leaks.append(lk_post["lora_b_max_rel_leak"])

            assert_finite_trainable_weights(model, f"{arm_name}_step{step_idx}")
            optimizer.zero_grad(set_to_none=True)

            if step_idx == 1 or step_idx % 10 == 0 or step_idx == steps:
                s_str = f"{np.mean(step_sft_vals):.4f}" if step_sft_vals else "n/a"
                d_str = f"{np.mean(step_dpo_vals):.4f}" if step_dpo_vals else "n/a"
                vram_g = torch.cuda.max_memory_allocated() / float(1024**3)
                extra = ""
                if use_wonm and pre_proj_leaks and post_proj_leaks:
                    extra = (
                        f" | leak pre={pre_proj_leaks[-1]:.2e}->post={post_proj_leaks[-1]:.2e}"
                        f"(scale={post_proj_scale_leaks[-1]:.2e})"
                    )
                print(
                    f"[{arm_name}] step {step_idx:2d}/{steps} | sft={s_str} dpo={d_str} | "
                    f"gnorm={grad_norm:.3f} | peak_vram={vram_g:.2f} GiB{extra}",
                    flush=True,
                )

        train_elapsed = round(time.time() - t_tr, 2)
        train_peak_alloc = round(torch.cuda.max_memory_allocated() / float(1024**3), 4)
        train_peak_res = round(torch.cuda.max_memory_reserved() / float(1024**3), 4)

        del optimizer
        gc.collect()
        torch.cuda.empty_cache()

        norms_before_cons = _summarize_lora_ab_norms(model)
        pre_cons_probe_logits = _probe_last_token_logits(model, tokenizer, device)
        pre_cons_probe_shift = compare_adapter_outputs(base_probe_logits, pre_cons_probe_logits)

        if chained_specs:
            pre_cons_cpu_state = {
                n: p.detach().cpu().clone()
                for n, p in model.named_parameters()
                if getattr(p, "requires_grad", False)
            }

        if use_wonm and projector is not None:
            projector.remove_hooks()
            projector_telemetry = projector.telemetry()
            pre_cons_leak = _measure_model_protected_leak(model, projector, anchors)
            if use_cons:
                cons_report = consolidate_wonm_v3(
                    model,
                    anchors,
                    max_frobenius_drift=max_frob_drift,
                    ema_merge_alpha=cons_scale,
                    max_abs_lora_b_norm=max_abs_b,
                    zero_anchor_eps=1e-6,
                    projector=projector if cons_project else None,
                    output_probe_fn=lambda m: _probe_last_token_logits(m, tokenizer, device),
                )
            else:
                cons_report = {"skipped": True, "ema_merge_alpha": 1.0, "clamped_params": 0}
            cons_leak = _measure_model_protected_leak(model, projector, anchors)
            norms_after_cons = _summarize_lora_ab_norms(model)
            assert norms_after_cons["lora_B"]["mean"] > 1e-4, f"lora_B crushed: {norms_after_cons['lora_B']}"
            wonm_report = {
                "enabled": True,
                "calibration": cal_summary,
                "max_adamw_pre_proj_rel_leak": max(pre_proj_leaks) if pre_proj_leaks else 0.0,
                "max_after_post_proj_rel_leak": max(post_proj_leaks) if post_proj_leaks else 0.0,
                "max_after_post_proj_scale_leak": max(post_proj_scale_leaks) if post_proj_scale_leaks else 0.0,
                "max_after_post_proj_lora_b_leak": max(post_proj_lora_b_leaks) if post_proj_lora_b_leaks else 0.0,
                "pre_consolidation_leak": pre_cons_leak,
                "post_consolidation_leak": cons_leak,
                "norms_before_consolidation": norms_before_cons,
                "norms_after_consolidation": norms_after_cons,
                "consolidation_summary": {k: v for k, v in cons_report.items() if k != "sample_param_norms"},
                "projector_telemetry": projector_telemetry,
            }
        elif use_cons or audit_naive_leak:
            audit_proj: WONMv3GradientProjector | None = None
            audit_cal_summary: dict[str, Any] = {}
            pre_cons_leak_opt: dict[str, Any] | None = None
            post_cons_leak_opt: dict[str, Any] | None = None

            if audit_naive_leak:
                trained_cpu = {
                    n: p.detach().cpu().clone()
                    for n, p in model.named_parameters()
                    if getattr(p, "requires_grad", False)
                }
                _restore_anchors_in_place(model, anchors)
                t_cal = time.time()
                audit_proj = WONMv3GradientProjector(
                    rank_ratio=0.25,
                    fisher_damping=0.25,
                    fisher_anchor_lambda=0.05,
                    defer_anchor_to_step=True,
                )
                audit_cal = calibrate_wonm_v3_on_torch_model(
                    model=model,
                    tokenizer=tokenizer,
                    projector=audit_proj,
                    calibration_prompts=datasets["cal_prompts"],
                    max_length=256,
                    max_act_tokens_per_prompt=16,
                    calibration_provenance="gsm8k_train_8_plus_python_coding_8_zero_leak",
                )
                audit_cal.pop("anchors", None)
                ortho_errs = [
                    float(np.linalg.norm(spec.basis.T @ spec.basis - np.eye(int(spec.basis.shape[1]))))
                    for spec in audit_proj._specs.values()
                    if int(spec.basis.shape[1]) > 0
                ]
                audit_cal_summary = {
                    "duration_s": round(time.time() - t_cal, 2),
                    "calibrated_params": int(audit_cal["calibrated_parameter_count"]),
                    "min_effective_rank": int(audit_cal["min_effective_rank"]),
                    "mean_effective_rank": round(float(audit_cal["mean_effective_rank"]), 2),
                    "max_effective_rank": int(audit_cal["max_effective_rank"]),
                    "max_basis_ortho_err": float(max(ortho_errs)) if ortho_errs else 0.0,
                    "hooks_attached": 0,
                    "read_only_audit": True,
                    "calibration_dataset_sha256": audit_cal.get("calibration_dataset_sha256"),
                }
                _restore_trainable_cpu_state(model, trained_cpu)
                del trained_cpu
                gc.collect()
                torch.cuda.empty_cache()
                pre_cons_leak_opt = _measure_model_protected_leak(model, audit_proj, anchors)

            if use_cons:
                cons_report = consolidate_wonm_v3(
                    model,
                    anchors,
                    max_frobenius_drift=max_frob_drift,
                    ema_merge_alpha=cons_scale,
                    max_abs_lora_b_norm=max_abs_b,
                    zero_anchor_eps=1e-6,
                    projector=None,
                    output_probe_fn=lambda m: _probe_last_token_logits(m, tokenizer, device),
                )
            else:
                cons_report = {"skipped": True, "ema_merge_alpha": 1.0, "clamped_params": 0}

            norms_after_cons = _summarize_lora_ab_norms(model)
            if audit_proj is not None:
                post_cons_leak_opt = _measure_model_protected_leak(model, audit_proj, anchors)
                del audit_proj
                gc.collect()
                torch.cuda.empty_cache()

            wonm_report = {
                "enabled": False,
                "consolidation_only_control": True,
                "calibration": audit_cal_summary if audit_cal_summary else None,
                "pre_consolidation_leak": pre_cons_leak_opt,
                "post_consolidation_leak": post_cons_leak_opt,
                "norms_before_consolidation": norms_before_cons,
                "norms_after_consolidation": norms_after_cons,
                "consolidation_summary": {k: v for k, v in cons_report.items() if k != "sample_param_norms"},
            }
        else:
            norms_after_cons = norms_before_cons

        if save_adapters:
            adapter_root = out_dir / "adapters" / f"{arm_name}_{int(time.time())}"
            adapter_root.mkdir(parents=True, exist_ok=True)
            staged = stage_candidate_adapter(
                model,
                tokenizer,
                adapter_root,
                adapter_id=f"{out_dir.parent.name}_{out_dir.name}_{arm_name}",
                base_model_id=model_id,
            )
            adapter_meta = {
                "adapter_id": staged["adapter_id"],
                "adapter_dir": staged["candidate_adapter_dir"],
                "adapter_sha256": staged["adapter_sha256"],
                "final_lora_norms": norms_after_cons,
            }
        else:
            adapter_meta = {
                "adapter_id": f"{out_dir.parent.name}_{out_dir.name}_{arm_name}",
                "adapter_dir": None,
                "adapter_sha256": None,
                "final_lora_norms": norms_after_cons,
            }

        cur_probe_logits = _probe_last_token_logits(model, tokenizer, device)
        probe_shift = compare_adapter_outputs(base_probe_logits, cur_probe_logits)

        train_report = {
            "trained": True,
            "steps": steps,
            "lr": lr,
            "grad_accum": grad_accum,
            "use_dpo": use_dpo,
            "use_wonm_v3": use_wonm,
            "use_consolidation": use_cons,
            "consolidation_scale": cons_scale if use_cons else 1.0,
            "consolidation_clamp": cons_clamp if use_cons else False,
            "consolidation_project": cons_project if use_cons else False,
            "dpo_beta": dpo_beta if use_dpo else 0.0,
            "dpo_kl_scale": dpo_kl_scale if use_dpo else 0.0,
            "optimizer_info": opt_info,
            "actual_optimizer_type": opt_info.get("actual"),
            "peft_trainable_numel": int(peft_audit["trainable_numel"]),
            "peft_trainable_pct": float(peft_audit["trainable_pct"]),
            "peft_module_count": int(peft_audit["matched_lora_module_count"]),
            "applied_sft_microbatches": applied_sft,
            "applied_dpo_microbatches": applied_dpo,
            "sft_loss_first4_mean": round(float(np.mean(sft_losses[:4])), 5) if sft_losses else None,
            "sft_loss_last4_mean": round(float(np.mean(sft_losses[-4:])), 5) if sft_losses else None,
            "dpo_loss_first_mean": round(float(np.mean(dpo_losses[:3])), 5) if dpo_losses else None,
            "dpo_loss_last_mean": round(float(np.mean(dpo_losses[-3:])), 5) if dpo_losses else None,
            "dpo_margin_last_mean": round(float(np.mean(dpo_margins[-3:])), 5) if dpo_margins else None,
            "train_elapsed_s": train_elapsed,
            "train_peak_cuda_alloc_gib": train_peak_alloc,
            "train_peak_cuda_reserved_gib": train_peak_res,
        }

    receipts: list[dict[str, Any]] = []
    primary_chain_prov: dict[str, Any] | None = None
    if arm_spec.get("chain_parent"):
        primary_chain_prov = {
            "chain_mode": "standalone_no_parent_selected",
            "chained_from_arm": None,
            "chained_from_parent_receipt_sha256": None,
        }
        if arm_spec.get("chain_parent") == "arm4d_wonm_v3_scale100":
            primary_chain_prov["chained_from_arm4d_receipt_sha256"] = None

    primary_receipt = _evaluate_and_write_receipt(
        model=model,
        tokenizer=tokenizer,
        arm_spec=arm_spec,
        model_id=model_id,
        optimizer_type=optimizer_type,
        provenance=provenance,
        datasets=datasets,
        ref_dpo_logprobs=ref_dpo_logprobs,
        out_dir=out_dir,
        out_root=out_root,
        drive_sync_dir=drive_sync_dir,
        eval_batch_size=eval_batch_size,
        he_max_new_tokens=he_max_new_tokens,
        gsm_max_new_tokens=gsm_max_new_tokens,
        max_seq_tokens=max_seq_tokens,
        disable_thinking=disable_thinking,
        seed=seed,
        t_arm0=t_arm0,
        train_report=train_report,
        wonm_report=wonm_report,
        adapter_meta=adapter_meta,
        probe_shift=probe_shift,
        pre_cons_probe_shift=pre_cons_probe_shift,
        gpu_start_telemetry=gpu_start,
        chain_provenance=primary_chain_prov,
    )
    receipts.append(primary_receipt)
    parent_receipt_sha256 = _sha256_file(out_dir / f"{arm_name}_receipt.json")

    # Zero-extra-train chained consolidation variants on EXACT same pre-consolidation trained state
    for cspec in chained_specs:
        assert pre_cons_cpu_state is not None, "Chained consolidation variant requires pre_cons_cpu_state!"
        assert parent_receipt_sha256 is not None, f"Missing parent receipt digest for {arm_name}"
        c_name = str(cspec["name"])
        c_t0 = time.time()
        c_gpu_start = _query_gpu_telemetry()
        c_scale = float(cspec.get("consolidation_scale", 1.0))
        c_clamp = bool(cspec.get("consolidation_clamp", True))
        c_proj = bool(cspec.get("consolidation_project", use_wonm))
        c_max_frob = float(cspec.get("max_frobenius_drift", 0.03 if c_clamp else 1e9))
        c_max_b = float(cspec.get("max_abs_lora_b_norm", 1.0 if c_clamp else 1e9))

        print(
            f"\n{'='*88}\n[CHAINED BF16 ARM] {c_name} (from exact {arm_name} step-{steps} weights) | "
            f"scale={c_scale} clamp={c_clamp} proj={c_proj}\n{'='*88}",
            flush=True,
        )
        _restore_trainable_cpu_state(model, pre_cons_cpu_state)
        c_pre_leak = _measure_model_protected_leak(model, projector, anchors) if projector is not None else None
        c_cons_report = consolidate_wonm_v3(
            model,
            anchors,
            max_frobenius_drift=c_max_frob,
            ema_merge_alpha=c_scale,
            max_abs_lora_b_norm=c_max_b,
            zero_anchor_eps=1e-6,
            projector=projector if c_proj else None,
            output_probe_fn=lambda m: _probe_last_token_logits(m, tokenizer, device),
        )
        c_post_leak = _measure_model_protected_leak(model, projector, anchors) if projector is not None else None
        c_norms_after = _summarize_lora_ab_norms(model)
        assert c_norms_after["lora_B"]["mean"] > 1e-4, f"lora_B crushed in {c_name}: {c_norms_after['lora_B']}"

        c_chain_prov: dict[str, Any] = {
            "chain_mode": "chained_shared_pre_consolidation_state",
            "chained_from_arm": arm_name,
            "chained_from_parent_receipt_sha256": parent_receipt_sha256,
        }
        if arm_name == "arm4d_wonm_v3_scale100":
            c_chain_prov["chained_from_arm4d_receipt_sha256"] = parent_receipt_sha256

        c_wonm_report = {
            "enabled": bool(use_wonm),
            **c_chain_prov,
            "calibration": cal_summary,
            "max_adamw_pre_proj_rel_leak": max(pre_proj_leaks) if pre_proj_leaks else 0.0,
            "max_after_post_proj_rel_leak": max(post_proj_leaks) if post_proj_leaks else 0.0,
            "max_after_post_proj_scale_leak": max(post_proj_scale_leaks) if post_proj_scale_leaks else 0.0,
            "max_after_post_proj_lora_b_leak": max(post_proj_lora_b_leaks) if post_proj_lora_b_leaks else 0.0,
            "pre_consolidation_leak": c_pre_leak,
            "post_consolidation_leak": c_post_leak,
            "norms_before_consolidation": norms_before_cons,
            "norms_after_consolidation": c_norms_after,
            "consolidation_summary": {k: v for k, v in c_cons_report.items() if k != "sample_param_norms"},
            "projector_telemetry": projector_telemetry,
        }

        if save_adapters:
            c_adapter_root = out_dir / "adapters" / f"{c_name}_{int(time.time())}"
            c_adapter_root.mkdir(parents=True, exist_ok=True)
            c_staged = stage_candidate_adapter(
                model,
                tokenizer,
                c_adapter_root,
                adapter_id=f"{out_dir.parent.name}_{out_dir.name}_{c_name}",
                base_model_id=model_id,
            )
            c_adapter_meta = {
                "adapter_id": c_staged["adapter_id"],
                "adapter_dir": c_staged["candidate_adapter_dir"],
                "adapter_sha256": c_staged["adapter_sha256"],
                "final_lora_norms": c_norms_after,
            }
        else:
            c_adapter_meta = {
                "adapter_id": f"{out_dir.parent.name}_{out_dir.name}_{c_name}",
                "adapter_dir": None,
                "adapter_sha256": None,
                "final_lora_norms": c_norms_after,
            }

        c_probe_logits = _probe_last_token_logits(model, tokenizer, device)
        c_probe_shift = compare_adapter_outputs(base_probe_logits, c_probe_logits)
        c_train_report = {
            **dict(train_report),
            **c_chain_prov,
            "use_consolidation": True,
            "consolidation_scale": c_scale,
            "consolidation_clamp": c_clamp,
            "consolidation_project": c_proj,
        }
        c_receipt = _evaluate_and_write_receipt(
            model=model,
            tokenizer=tokenizer,
            arm_spec=cspec,
            model_id=model_id,
            optimizer_type=optimizer_type,
            provenance=provenance,
            datasets=datasets,
            ref_dpo_logprobs=ref_dpo_logprobs,
            out_dir=out_dir,
            out_root=out_root,
            drive_sync_dir=drive_sync_dir,
            eval_batch_size=eval_batch_size,
            he_max_new_tokens=he_max_new_tokens,
            gsm_max_new_tokens=gsm_max_new_tokens,
            max_seq_tokens=max_seq_tokens,
            disable_thinking=disable_thinking,
            seed=seed,
            t_arm0=c_t0,
            train_report=c_train_report,
            wonm_report=c_wonm_report,
            adapter_meta=c_adapter_meta,
            probe_shift=c_probe_shift,
            pre_cons_probe_shift=pre_cons_probe_shift,
            gpu_start_telemetry=c_gpu_start,
            chain_provenance=c_chain_prov,
        )
        receipts.append(c_receipt)

    if projector is not None:
        del projector
    if pre_cons_cpu_state is not None:
        del pre_cons_cpu_state
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return receipts


# ---------------------------------------------------------------------------
# Fail-closed resume validation & summary rows
# ---------------------------------------------------------------------------


def save_verified_ref_cache(
    ref_cache_path: Path,
    ref_meta_path: Path,
    *,
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    base_probe_logits: np.ndarray,
    meta_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """Atomically persist frozen base DPO reference logprobs + probe logits with SHA-256 integrity metadata."""
    dpo_arr = np.asarray(ref_dpo_logprobs, dtype=np.float64)
    probe_arr = np.asarray(base_probe_logits, dtype=np.float32)
    expected_dpo_count = int(meta_fields["dpo_count"])
    if dpo_arr.ndim != 2 or dpo_arr.shape != (expected_dpo_count, 2):
        raise ValueError(f"Invalid dpo_refs shape {dpo_arr.shape}; expected ({expected_dpo_count}, 2)")
    if probe_arr.ndim != 1 or probe_arr.size <= 0:
        raise ValueError(f"Invalid base_probe_logits shape {probe_arr.shape}; expected non-empty 1D array")
    if not bool(np.all(np.isfinite(dpo_arr))) or not bool(np.all(np.isfinite(probe_arr))):
        raise ValueError("Refusing to cache non-finite reference logprobs or probe logits")

    ref_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = ref_cache_path.with_name(f".{ref_cache_path.name}.tmp.{os.getpid()}")
    with tmp_npz.open("wb") as fh:
        np.savez(fh, dpo_refs=dpo_arr, base_probe_logits=probe_arr)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_npz, ref_cache_path)

    npz_sha256 = _sha256_file(ref_cache_path)
    assert npz_sha256 is not None, f"Failed to hash written ref cache {ref_cache_path}"
    full_meta = {
        **dict(meta_fields),
        "npz_sha256": npz_sha256,
        "dpo_refs_shape": list(dpo_arr.shape),
        "base_probe_logits_shape": list(probe_arr.shape),
    }
    _atomic_write_json(ref_meta_path, full_meta)
    return full_meta


def load_verified_ref_cache(
    ref_cache_path: Path,
    ref_meta_path: Path,
    *,
    expected_meta_fields: Mapping[str, Any],
    resume: bool,
) -> tuple[list[tuple[float, float]], np.ndarray] | None:
    """Fail-closed load of cached frozen base DPO refs & probe logits; honors `resume=False` (`--no-resume`)."""
    if not resume:
        return None
    if not ref_cache_path.is_file() or not ref_meta_path.is_file():
        return None
    try:
        meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, Mapping):
            return None
        for key, exp_val in expected_meta_fields.items():
            if meta.get(key) != exp_val:
                return None
        recorded_sha = meta.get("npz_sha256")
        if not _is_hex64(recorded_sha):
            return None
        actual_sha = _sha256_file(ref_cache_path)
        if actual_sha != recorded_sha:
            return None
        expected_dpo_count = int(expected_meta_fields["dpo_count"])
        with np.load(ref_cache_path, allow_pickle=False) as npz:
            if "dpo_refs" not in npz.files or "base_probe_logits" not in npz.files:
                return None
            dpo_arr = np.asarray(npz["dpo_refs"], dtype=np.float64)
            probe_arr = np.asarray(npz["base_probe_logits"], dtype=np.float32)
        if dpo_arr.ndim != 2 or dpo_arr.shape != (expected_dpo_count, 2):
            return None
        if meta.get("dpo_refs_shape") != list(dpo_arr.shape):
            return None
        if probe_arr.ndim != 1 or probe_arr.size <= 0:
            return None
        if meta.get("base_probe_logits_shape") != list(probe_arr.shape):
            return None
        if not bool(np.all(np.isfinite(dpo_arr))) or not bool(np.all(np.isfinite(probe_arr))):
            return None
        refs = [(float(r[0]), float(r[1])) for r in dpo_arr]
        return refs, probe_arr
    except Exception:
        return None


def validate_resumed_receipt(
    rec: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    model_id: str,
    seed: int,
    base_revision: str,
    disable_thinking: bool,
    expected_runner_sha256: str | None = None,
    expected_train_recipe_sha256: str | None = None,
    expected_eval_retention_sha256: str | None = None,
    expected_optimizer_type: str | None = None,
    expected_actual_optimizer_type: str | None = None,
    expected_eval_batch_size: int | None = None,
    expected_hyperparameters: Mapping[str, Any] | None = None,
    expected_he_sha: str | None = None,
    expected_gsm_sha: str | None = None,
    expected_input_file_sha256: Mapping[str, str | None] | None = None,
    expected_sorted_train_ids_sha256: str | None = None,
    expected_sorted_heldout_ids_sha256: str | None = None,
    expected_heldout_task_ids: Sequence[str] | None = None,
    expected_dpo_task_ids: Sequence[str] | None = None,
    expected_gsm_golds: Sequence[str | None] | None = None,
    expected_chain_mode: str | None = None,
    expected_parent_receipt_sha256: str | None = None,
) -> bool:
    """Fail closed unless a resumed receipt matches exact code/data/config provenance and recomputed metrics."""
    if not isinstance(rec, Mapping):
        return False

    # 1. Core identity & strict type binding
    if rec.get("arm_name") != spec["name"]:
        return False
    if rec.get("model_id") != model_id:
        return False
    if rec.get("quantization") != QUANTIZATION:
        return False
    if not _is_strict_int(rec.get("seed")) or rec["seed"] != int(seed):
        return False
    if rec.get("base_revision") != base_revision:
        return False
    if not _is_strict_bool(rec.get("disable_thinking")) or rec["disable_thinking"] is not bool(disable_thinking):
        return False
    runner_sha = rec.get("runner_sha256")
    if not _is_hex64(runner_sha):
        return False
    if expected_runner_sha256 is not None and runner_sha != expected_runner_sha256:
        return False
    if rec.get("arm_spec") != dict(spec):
        return False

    prov = rec.get("provenance")
    if isinstance(prov, Mapping):
        if prov.get("runner_sha256") is not None and prov.get("runner_sha256") != runner_sha:
            return False
        if expected_train_recipe_sha256 is not None and prov.get("train_rlvr_recipe_sha256") != expected_train_recipe_sha256:
            return False
        if expected_eval_retention_sha256 is not None and prov.get("eval_retention_sha256") != expected_eval_retention_sha256:
            return False
    elif expected_train_recipe_sha256 is not None or expected_eval_retention_sha256 is not None:
        return False

    # 2. Hyperparameters & exact requested + actual optimizer binding
    hp = rec.get("hyperparameters")
    if not isinstance(hp, Mapping):
        return False
    if hp.get("quantization") != QUANTIZATION:
        return False
    if not _is_strict_int(hp.get("seed")) or hp["seed"] != int(seed):
        return False
    if not _is_strict_bool(hp.get("disable_thinking")) or hp["disable_thinking"] is not bool(disable_thinking):
        return False
    if expected_hyperparameters is not None and dict(hp) != dict(expected_hyperparameters):
        return False

    eff_opt_type = (
        expected_optimizer_type
        if expected_optimizer_type is not None
        else (expected_hyperparameters.get("optimizer_type") if expected_hyperparameters is not None else None)
    )
    if eff_opt_type is not None and hp.get("optimizer_type") != eff_opt_type:
        return False

    eff_eval_bs = (
        expected_eval_batch_size
        if expected_eval_batch_size is not None
        else (expected_hyperparameters.get("eval_batch_size") if expected_hyperparameters is not None else None)
    )
    if eff_eval_bs is not None:
        if not _is_strict_int(hp.get("eval_batch_size")) or hp["eval_batch_size"] != int(eff_eval_bs):
            return False

    training = rec.get("training")
    if not isinstance(training, Mapping):
        return False
    steps = int(spec.get("steps", 0))
    if steps > 0:
        if training.get("trained") is not True:
            return False
        opt_info = training.get("optimizer_info")
        if not isinstance(opt_info, Mapping):
            return False
        req_opt = opt_info.get("requested")
        act_opt = opt_info.get("actual")
        opt_fallback = opt_info.get("fallback")
        if not isinstance(req_opt, str) or not req_opt:
            return False
        if not isinstance(act_opt, str) or not act_opt:
            return False
        if not _is_strict_bool(opt_fallback):
            return False
        if req_opt != hp.get("optimizer_type"):
            return False
        if "actual_optimizer_type" in training and training["actual_optimizer_type"] is not None:
            if training["actual_optimizer_type"] != act_opt:
                return False
        if expected_actual_optimizer_type is not None:
            if act_opt != expected_actual_optimizer_type:
                return False
        else:
            canonical_actual = EXPECTED_ACTUAL_OPTIMIZER_BY_TYPE.get(req_opt)
            if canonical_actual is None or act_opt != canonical_actual or opt_fallback is not False:
                return False
    else:
        if training.get("trained") is not False:
            return False

    # 3. Chained-arm shared-state provenance checks
    if expected_chain_mode is not None and rec.get("chain_mode") != expected_chain_mode:
        return False
    if expected_parent_receipt_sha256 is not None:
        if not _is_hex64(expected_parent_receipt_sha256):
            return False
        if rec.get("chain_mode") != "chained_shared_pre_consolidation_state":
            return False
        if rec.get("chained_from_parent_receipt_sha256") != expected_parent_receipt_sha256:
            return False
        if spec.get("chain_parent") == "arm4d_wonm_v3_scale100":
            if rec.get("chained_from_arm4d_receipt_sha256") != expected_parent_receipt_sha256:
                return False

    # 4. Dataset & file SHA-256 provenance checks
    dp = rec.get("data_provenance")
    if not isinstance(dp, Mapping):
        return False
    if not _is_strict_int(dp.get("sft_count")) or dp["sft_count"] != 40:
        return False
    if not _is_strict_int(dp.get("dpo_count")) or dp["dpo_count"] != 7:
        return False
    if not _is_strict_int(dp.get("heldout_oss_count")) or dp["heldout_oss_count"] != 53:
        return False
    if not _is_strict_int(dp.get("train_heldout_overlap")) or dp["train_heldout_overlap"] != 0:
        return False
    if not _is_hex64(dp.get("humaneval_case_ids_sha256")):
        return False
    if not _is_hex64(dp.get("gsm8k_case_ids_sha256")):
        return False
    if expected_he_sha and dp.get("humaneval_case_ids_sha256") != expected_he_sha:
        return False
    if expected_gsm_sha and dp.get("gsm8k_case_ids_sha256") != expected_gsm_sha:
        return False
    if expected_sorted_train_ids_sha256 and dp.get("sorted_train_ids_sha256") != expected_sorted_train_ids_sha256:
        return False
    if expected_sorted_heldout_ids_sha256 and dp.get("sorted_heldout_ids_sha256") != expected_sorted_heldout_ids_sha256:
        return False
    if expected_input_file_sha256 is not None:
        rec_file_hashes = dp.get("input_file_sha256")
        if not isinstance(rec_file_hashes, Mapping):
            return False
        for fname, exp_dig in expected_input_file_sha256.items():
            if exp_dig is not None:
                got_dig = rec_file_hashes.get(fname)
                if not _is_hex64(got_dig) or got_dig != exp_dig:
                    return False

    # 5. Summary runtime & memory keys required by _summary_row_from_receipt
    if not _is_finite_number(rec.get("total_arm_elapsed_s")) or float(rec["total_arm_elapsed_s"]) < 0.0:
        return False
    cm = rec.get("cuda_memory")
    if not isinstance(cm, Mapping):
        return False
    if not _is_finite_number(cm.get("arm_peak_allocated_gib")) or not _is_finite_number(cm.get("arm_peak_reserved_gib")):
        return False

    # 6. Deep validation of eval_humaneval_164 (types, task IDs, recomputed counts & pct)
    he = rec.get("eval_humaneval_164")
    if not isinstance(he, Mapping):
        return False
    if not _is_strict_int(he.get("total")) or he["total"] != 164:
        return False
    if not _is_strict_int(he.get("passed")) or not (0 <= he["passed"] <= 164):
        return False
    if not _is_finite_number(he.get("pct")):
        return False
    he_items = he.get("per_item")
    if not isinstance(he_items, list) or len(he_items) != 164:
        return False
    he_task_ids: set[str] = set()
    he_recomp_passed = 0
    for idx, item in enumerate(he_items):
        if not isinstance(item, Mapping):
            return False
        if not _is_strict_int(item.get("idx")) or item["idx"] != idx:
            return False
        tid = item.get("task_id")
        ep = item.get("entry_point")
        if not isinstance(tid, str) or not tid.strip():
            return False
        if not isinstance(ep, str) or not ep.strip():
            return False
        if not _is_strict_bool(item.get("passed")):
            return False
        if not _is_strict_int(item.get("gen_tokens")) or item["gen_tokens"] < 0:
            return False
        he_task_ids.add(tid)
        if item["passed"] is True:
            he_recomp_passed += 1
    if len(he_task_ids) != 164:
        return False
    recomp_he_sha = compute_humaneval_case_ids_sha256(he_items)
    if recomp_he_sha != dp.get("humaneval_case_ids_sha256"):
        return False
    if expected_he_sha and recomp_he_sha != expected_he_sha:
        return False
    if he["passed"] != he_recomp_passed:
        return False
    if abs(float(he["pct"]) - round(100.0 * he_recomp_passed / 164, 4)) > 1e-4:
        return False

    # 7. Deep validation of eval_gsm8k_100 (types, gold answers, recomputed counts & pct)
    gsm = rec.get("eval_gsm8k_100")
    if not isinstance(gsm, Mapping):
        return False
    if not _is_strict_int(gsm.get("total")) or gsm["total"] != 100:
        return False
    if not _is_strict_int(gsm.get("passed")) or not (0 <= gsm["passed"] <= 100):
        return False
    if not _is_finite_number(gsm.get("pct")):
        return False
    gsm_items = gsm.get("per_item")
    if not isinstance(gsm_items, list) or len(gsm_items) != 100:
        return False
    if expected_gsm_golds is not None and len(expected_gsm_golds) != 100:
        return False
    gsm_recomp_passed = 0
    for idx, item in enumerate(gsm_items):
        if not isinstance(item, Mapping):
            return False
        if not _is_strict_int(item.get("idx")) or item["idx"] != idx:
            return False
        gold = item.get("gold")
        pred = item.get("pred")
        if not isinstance(gold, str) or not gold.strip():
            return False
        if pred is not None and not isinstance(pred, str):
            return False
        if not _is_strict_bool(item.get("passed")):
            return False
        expected_passed = (gold is not None) and (pred is not None) and (pred == gold)
        if item["passed"] is not expected_passed:
            return False
        if not _is_strict_int(item.get("gen_tokens")) or item["gen_tokens"] < 0:
            return False
        if expected_gsm_golds is not None and expected_gsm_golds[idx] is not None and gold != expected_gsm_golds[idx]:
            return False
        if item["passed"] is True:
            gsm_recomp_passed += 1
    if gsm["passed"] != gsm_recomp_passed:
        return False
    if abs(float(gsm["pct"]) - round(100.0 * gsm_recomp_passed / 100, 4)) > 1e-4:
        return False

    # 8. Deep validation of eval_heldout_oss_53 (required keys, finite floats, task IDs, recomputed NLL/Acc)
    oss = rec.get("eval_heldout_oss_53")
    if not isinstance(oss, Mapping):
        return False
    if not _is_strict_int(oss.get("n_tasks")) or oss["n_tasks"] != 53:
        return False
    if not _is_strict_int(oss.get("total_diff_tokens")) or oss["total_diff_tokens"] <= 0:
        return False
    if not _is_strict_int(oss.get("total_added_tokens")) or oss["total_added_tokens"] < 0:
        return False
    for req_float_key in (
        "macro_nll",
        "micro_nll",
        "micro_perplexity",
        "macro_top1_acc_pct",
        "micro_top1_acc_pct",
        "macro_added_nll",
        "micro_added_nll",
        "macro_added_top1_acc_pct",
        "micro_added_top1_acc_pct",
    ):
        if not _is_finite_number(oss.get(req_float_key)):
            return False
    oss_items = oss.get("per_item")
    if not isinstance(oss_items, list) or len(oss_items) != 53:
        return False
    oss_ids: list[str] = []
    tot_diff_toks = 0
    tot_add_toks = 0
    weighted_nll_sum = 0.0
    weighted_acc_sum = 0.0
    weighted_add_nll_sum = 0.0
    weighted_add_acc_sum = 0.0
    for item in oss_items:
        if not isinstance(item, Mapping):
            return False
        tid = item.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            return False
        n_tok = item.get("n_tokens")
        n_add = item.get("n_added_tokens")
        if not _is_strict_int(n_tok) or n_tok <= 0:
            return False
        if not _is_strict_int(n_add) or not (0 <= n_add <= n_tok):
            return False
        for k_nll in ("nll", "added_nll"):
            if not _is_finite_number(item.get(k_nll)) or float(item[k_nll]) < 0.0:
                return False
        for k_acc in ("top1_acc", "added_top1_acc"):
            if not _is_finite_number(item.get(k_acc)) or not (0.0 <= float(item[k_acc]) <= 1.0):
                return False
        oss_ids.append(tid)
        tot_diff_toks += n_tok
        tot_add_toks += n_add
        weighted_nll_sum += float(item["nll"]) * n_tok
        weighted_acc_sum += float(item["top1_acc"]) * n_tok
        if n_add > 0:
            weighted_add_nll_sum += float(item["added_nll"]) * n_add
            weighted_add_acc_sum += float(item["added_top1_acc"]) * n_add
    if len(set(oss_ids)) != 53:
        return False
    if expected_heldout_task_ids is not None and sorted(oss_ids) != sorted(str(t) for t in expected_heldout_task_ids):
        return False
    if expected_sorted_heldout_ids_sha256 is not None:
        if _sha256_compact_json_list(sorted(oss_ids)) != expected_sorted_heldout_ids_sha256:
            return False
    if tot_diff_toks != oss["total_diff_tokens"] or tot_add_toks != oss["total_added_tokens"]:
        return False
    recomp_macro_nll = float(np.mean([float(x["nll"]) for x in oss_items]))
    recomp_micro_nll = weighted_nll_sum / float(tot_diff_toks)
    recomp_macro_acc_pct = 100.0 * float(np.mean([float(x["top1_acc"]) for x in oss_items]))
    recomp_micro_acc_pct = 100.0 * weighted_acc_sum / float(tot_diff_toks)
    recomp_macro_add_nll = float(np.mean([float(x["added_nll"]) for x in oss_items]))
    recomp_macro_add_acc_pct = 100.0 * float(np.mean([float(x["added_top1_acc"]) for x in oss_items]))
    if abs(float(oss["macro_nll"]) - recomp_macro_nll) > 1e-4:
        return False
    if abs(float(oss["micro_nll"]) - recomp_micro_nll) > 1e-4:
        return False
    if abs(float(oss["macro_top1_acc_pct"]) - recomp_macro_acc_pct) > 1e-2:
        return False
    if abs(float(oss["micro_top1_acc_pct"]) - recomp_micro_acc_pct) > 1e-2:
        return False
    if abs(float(oss["macro_added_nll"]) - recomp_macro_add_nll) > 1e-4:
        return False
    if abs(float(oss["macro_added_top1_acc_pct"]) - recomp_macro_add_acc_pct) > 1e-2:
        return False
    if tot_add_toks > 0:
        recomp_micro_add_nll = weighted_add_nll_sum / float(tot_add_toks)
        recomp_micro_add_acc_pct = 100.0 * weighted_add_acc_sum / float(tot_add_toks)
        if abs(float(oss["micro_added_nll"]) - recomp_micro_add_nll) > 1e-4:
            return False
        if abs(float(oss["micro_added_top1_acc_pct"]) - recomp_micro_add_acc_pct) > 1e-2:
            return False

    # 9. Deep validation of eval_dpo_7 (types, finite floats, task IDs, recomputed counts & means)
    dpo = rec.get("eval_dpo_7")
    if not isinstance(dpo, Mapping):
        return False
    if not _is_strict_int(dpo.get("n_pairs")) or dpo["n_pairs"] != 7:
        return False
    if not _is_strict_int(dpo.get("implicit_reward_win_count")) or not (0 <= dpo["implicit_reward_win_count"] <= 7):
        return False
    if not _is_strict_int(dpo.get("mean_logprob_win_count")) or not (0 <= dpo["mean_logprob_win_count"] <= 7):
        return False
    if not _is_finite_number(dpo.get("mean_implicit_reward_margin")) or not _is_finite_number(
        dpo.get("mean_tok_logprob_margin")
    ):
        return False
    dpo_pairs = dpo.get("per_pair")
    if not isinstance(dpo_pairs, list) or len(dpo_pairs) != 7:
        return False
    dpo_ids: list[str] = []
    rew_wins = 0
    lp_wins = 0
    for pair in dpo_pairs:
        if not isinstance(pair, Mapping):
            return False
        tid = pair.get("task_id")
        if not isinstance(tid, str) or not tid.strip():
            return False
        if not _is_strict_int(pair.get("chosen_tokens")) or pair["chosen_tokens"] <= 0:
            return False
        if not _is_strict_int(pair.get("rejected_tokens")) or pair["rejected_tokens"] <= 0:
            return False
        for k_num in (
            "pi_chosen_sum",
            "ref_chosen_sum",
            "pi_rejected_sum",
            "ref_rejected_sum",
            "implicit_reward_margin",
            "mean_tok_logprob_margin",
        ):
            if not _is_finite_number(pair.get(k_num)):
                return False
        if not _is_strict_bool(pair.get("preferred_by_implicit_reward")):
            return False
        if not _is_strict_bool(pair.get("preferred_by_mean_logprob")):
            return False
        dpo_ids.append(tid)
        if pair["preferred_by_implicit_reward"] is True:
            rew_wins += 1
        if pair["preferred_by_mean_logprob"] is True:
            lp_wins += 1
    if expected_dpo_task_ids is not None and dpo_ids != [str(t) for t in expected_dpo_task_ids]:
        return False
    if dpo["implicit_reward_win_count"] != rew_wins or dpo["mean_logprob_win_count"] != lp_wins:
        return False
    recomp_mean_rew = float(np.mean([float(p["implicit_reward_margin"]) for p in dpo_pairs]))
    recomp_mean_lp = float(np.mean([float(p["mean_tok_logprob_margin"]) for p in dpo_pairs]))
    if abs(float(dpo["mean_implicit_reward_margin"]) - recomp_mean_rew) > 1e-3:
        return False
    if abs(float(dpo["mean_tok_logprob_margin"]) - recomp_mean_lp) > 1e-4:
        return False

    return True


def _summary_row_from_receipt(rec: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "arm": rec["arm_name"],
        "seed": rec["seed"],
        "runner_sha256": rec["runner_sha256"],
        "base_revision": rec["base_revision"],
        "steps": rec["arm_spec"]["steps"],
        "lr": rec["arm_spec"]["lr"],
        "humaneval_passed": rec["eval_humaneval_164"]["passed"],
        "humaneval_pct": rec["eval_humaneval_164"]["pct"],
        "gsm8k_passed": rec["eval_gsm8k_100"]["passed"],
        "gsm8k_pct": rec["eval_gsm8k_100"]["pct"],
        "oss53_micro_nll": rec["eval_heldout_oss_53"]["micro_nll"],
        "oss53_macro_nll": rec["eval_heldout_oss_53"]["macro_nll"],
        "oss53_top1_acc_pct": rec["eval_heldout_oss_53"]["micro_top1_acc_pct"],
        "oss53_added_acc_pct": rec["eval_heldout_oss_53"]["micro_added_top1_acc_pct"],
        "dpo7_reward_margin": rec["eval_dpo_7"]["mean_implicit_reward_margin"],
        "peak_vram_gib": rec["cuda_memory"]["arm_peak_allocated_gib"],
        "peak_reserved_gib": rec["cuda_memory"]["arm_peak_reserved_gib"],
        "elapsed_s": rec["total_arm_elapsed_s"],
    }


def _plan_chained_arms(
    selected_specs: Sequence[Mapping[str, Any]],
    *,
    all_arms: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    out_root: Path,
    drive_sync_dir: Path | None,
    resume: bool,
    model_id: str,
    seed: int,
    base_revision: str,
    disable_thinking: bool,
    optimizer_type: str = "adamw",
    eval_batch_size: int | None = None,
    max_seq_tokens: int = 1536,
    he_max_new_tokens: int = 512,
    gsm_max_new_tokens: int = 512,
    expected_runner_sha256: str | None = None,
    expected_train_recipe_sha256: str | None = None,
    expected_eval_retention_sha256: str | None = None,
    expected_he_sha: str | None = None,
    expected_gsm_sha: str | None = None,
    expected_input_file_sha256: Mapping[str, str | None] | None = None,
    expected_sorted_train_ids_sha256: str | None = None,
    expected_sorted_heldout_ids_sha256: str | None = None,
    expected_heldout_task_ids: Sequence[str] | None = None,
    expected_dpo_task_ids: Sequence[str] | None = None,
    expected_gsm_golds: Sequence[str | None] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], set[str], set[str]]:
    """Plan joint execution for chained parent->child arms (e.g. arm4d->arm4e) enforcing shared-state provenance.

    If BOTH parent and child are selected:
      - Reuse BOTH only when parent is valid AND child is valid AND child carries matching
        `chain_mode == 'chained_shared_pre_consolidation_state'` and
        `chained_from_parent_receipt_sha256 == sha256(parent_receipt)`.
      - Otherwise schedule joint execution (`parent` -> `child` from exact pre-consolidation state)
        and mark `parent` in `force_recompute_parents` so neither side can silently drift.
    """
    selected_names = {s["name"] for s in selected_specs}
    chained_children_by_parent: dict[str, list[dict[str, Any]]] = {}
    consumed_as_chained: set[str] = set()
    force_recompute_parents: set[str] = set()
    eff_bs = recommended_eval_batch_size(model_id, eval_batch_size)

    for spec in selected_specs:
        parent = spec.get("chain_parent")
        if parent and parent in selected_names:
            parent_spec = all_arms[parent]
            parent_receipt_path = out_dir / f"{parent}_receipt.json"
            child_receipt_path = out_dir / f"{spec['name']}_receipt.json"
            if resume:
                _restore_from_drive_if_missing(parent_receipt_path, out_root, drive_sync_dir)
                _restore_from_drive_if_missing(child_receipt_path, out_root, drive_sync_dir)

            pair_jointly_valid = False
            if resume and parent_receipt_path.is_file() and child_receipt_path.is_file():
                try:
                    parent_hp = _build_hyperparameters_dict(
                        parent_spec,
                        optimizer_type=optimizer_type,
                        seed=seed,
                        max_seq_tokens=max_seq_tokens,
                        eval_batch_size=eff_bs,
                        he_max_new_tokens=he_max_new_tokens,
                        gsm_max_new_tokens=gsm_max_new_tokens,
                        disable_thinking=disable_thinking,
                    )
                    parent_valid = validate_resumed_receipt(
                        json.loads(parent_receipt_path.read_text(encoding="utf-8")),
                        spec=parent_spec,
                        model_id=model_id,
                        seed=seed,
                        base_revision=base_revision,
                        disable_thinking=disable_thinking,
                        expected_runner_sha256=expected_runner_sha256,
                        expected_train_recipe_sha256=expected_train_recipe_sha256,
                        expected_eval_retention_sha256=expected_eval_retention_sha256,
                        expected_optimizer_type=optimizer_type,
                        expected_eval_batch_size=eff_bs,
                        expected_hyperparameters=parent_hp,
                        expected_he_sha=expected_he_sha,
                        expected_gsm_sha=expected_gsm_sha,
                        expected_input_file_sha256=expected_input_file_sha256,
                        expected_sorted_train_ids_sha256=expected_sorted_train_ids_sha256,
                        expected_sorted_heldout_ids_sha256=expected_sorted_heldout_ids_sha256,
                        expected_heldout_task_ids=expected_heldout_task_ids,
                        expected_dpo_task_ids=expected_dpo_task_ids,
                        expected_gsm_golds=expected_gsm_golds,
                    )
                    if parent_valid:
                        parent_sha = _sha256_file(parent_receipt_path)
                        child_hp = _build_hyperparameters_dict(
                            spec,
                            optimizer_type=optimizer_type,
                            seed=seed,
                            max_seq_tokens=max_seq_tokens,
                            eval_batch_size=eff_bs,
                            he_max_new_tokens=he_max_new_tokens,
                            gsm_max_new_tokens=gsm_max_new_tokens,
                            disable_thinking=disable_thinking,
                        )
                        child_valid = validate_resumed_receipt(
                            json.loads(child_receipt_path.read_text(encoding="utf-8")),
                            spec=spec,
                            model_id=model_id,
                            seed=seed,
                            base_revision=base_revision,
                            disable_thinking=disable_thinking,
                            expected_runner_sha256=expected_runner_sha256,
                            expected_train_recipe_sha256=expected_train_recipe_sha256,
                            expected_eval_retention_sha256=expected_eval_retention_sha256,
                            expected_optimizer_type=optimizer_type,
                            expected_eval_batch_size=eff_bs,
                            expected_hyperparameters=child_hp,
                            expected_he_sha=expected_he_sha,
                            expected_gsm_sha=expected_gsm_sha,
                            expected_input_file_sha256=expected_input_file_sha256,
                            expected_sorted_train_ids_sha256=expected_sorted_train_ids_sha256,
                            expected_sorted_heldout_ids_sha256=expected_sorted_heldout_ids_sha256,
                            expected_heldout_task_ids=expected_heldout_task_ids,
                            expected_dpo_task_ids=expected_dpo_task_ids,
                            expected_gsm_golds=expected_gsm_golds,
                            expected_chain_mode="chained_shared_pre_consolidation_state",
                            expected_parent_receipt_sha256=parent_sha,
                        )
                        pair_jointly_valid = bool(child_valid)
                except Exception:
                    pair_jointly_valid = False

            if not pair_jointly_valid:
                chained_children_by_parent.setdefault(parent, []).append(dict(spec))
                consumed_as_chained.add(str(spec["name"]))
                force_recompute_parents.add(str(parent))

    return chained_children_by_parent, consumed_as_chained, force_recompute_parents


def _clone_shared_arm0_receipt(
    source_receipt: Mapping[str, Any],
    *,
    target_seed: int,
    source_seed: int,
    out_dir: Path,
    out_root: Path,
    drive_sync_dir: Path | None,
) -> dict[str, Any]:
    """Reuse verified greedy (do_sample=False) untrained arm0_base evaluation across seeds for the same revision."""
    cloned = json.loads(json.dumps(source_receipt))
    cloned["seed"] = int(target_seed)
    cloned["hyperparameters"]["seed"] = int(target_seed)
    cloned["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    cloned["arm0_base_shared_from_seed"] = int(source_seed)
    receipt_path = out_dir / "arm0_base_receipt.json"
    _atomic_write_json(receipt_path, cloned)
    _mirror_to_drive(receipt_path, out_root, drive_sync_dir)
    return cloned


# ---------------------------------------------------------------------------
# Dry-run verification (100% CPU-only, zero CUDA / PyTorch required!)
# ---------------------------------------------------------------------------


def run_dry_run(
    *,
    models: Sequence[str],
    seeds: Sequence[int],
    arm_names: Sequence[str],
    all_arms: Mapping[str, Mapping[str, Any]],
    data_dir: Path,
    out_root: Path,
    drive_sync_dir: Path | None,
    eval_batch_size: int | None,
    optimizer_type: str,
    max_seq_tokens: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    disable_thinking: bool,
    resume: bool,
    share_base_across_seeds: bool,
) -> dict[str, Any]:
    raw_inputs = inspect_and_validate_inputs(data_dir, allow_hf_dataset_download=False)
    hashes = resolve_runner_and_repo_hashes()
    selected_specs = [dict(all_arms[a]) for a in arm_names]

    plan_entries: list[dict[str, Any]] = []
    for model_id in models:
        slug = model_slug_for(model_id)
        eff_bs = recommended_eval_batch_size(model_id, eval_batch_size)
        for seed in seeds:
            seed_dir = out_root / slug / f"seed{seed}"
            chained_map, consumed, force_recompute = _plan_chained_arms(
                selected_specs,
                all_arms=all_arms,
                out_dir=seed_dir,
                out_root=out_root,
                drive_sync_dir=drive_sync_dir,
                resume=resume,
                model_id=model_id,
                seed=seed,
                base_revision="dry_run_unpinned",
                disable_thinking=disable_thinking,
                optimizer_type=optimizer_type,
                eval_batch_size=eff_bs,
                max_seq_tokens=max_seq_tokens,
                he_max_new_tokens=he_max_new_tokens,
                gsm_max_new_tokens=gsm_max_new_tokens,
                expected_runner_sha256=hashes["runner_sha256"],
                expected_train_recipe_sha256=hashes["train_rlvr_recipe_sha256"],
                expected_eval_retention_sha256=hashes["eval_retention_sha256"],
                expected_he_sha=raw_inputs["humaneval_case_ids_sha256"],
                expected_gsm_sha=raw_inputs["gsm8k_case_ids_sha256"],
                expected_input_file_sha256=raw_inputs["input_file_sha256"],
                expected_sorted_train_ids_sha256=raw_inputs["sorted_train_ids_sha256"],
                expected_sorted_heldout_ids_sha256=raw_inputs["sorted_heldout_ids_sha256"],
                expected_heldout_task_ids=raw_inputs["heldout_task_ids"],
                expected_dpo_task_ids=raw_inputs["dpo_task_ids"],
                expected_gsm_golds=raw_inputs["gsm8k_golds"],
            )
            planned_receipts = [str(seed_dir / f"{s['name']}_receipt.json") for s in selected_specs]
            plan_entries.append(
                {
                    "model_id": model_id,
                    "model_slug": slug,
                    "quantization": QUANTIZATION,
                    "seed": int(seed),
                    "eval_batch_size": eff_bs,
                    "out_dir": str(seed_dir),
                    "arms": [s["name"] for s in selected_specs],
                    "chained_children_by_parent": {k: [c["name"] for c in v] for k, v in chained_map.items()},
                    "consumed_as_chained": sorted(consumed),
                    "force_recompute_parents": sorted(force_recompute),
                    "planned_receipt_paths": planned_receipts,
                }
            )

    sample_hp = _build_hyperparameters_dict(
        selected_specs[-1],
        optimizer_type=optimizer_type,
        seed=seeds[0],
        max_seq_tokens=max_seq_tokens,
        eval_batch_size=recommended_eval_batch_size(models[0], eval_batch_size),
        he_max_new_tokens=he_max_new_tokens,
        gsm_max_new_tokens=gsm_max_new_tokens,
        disable_thinking=disable_thinking,
    )

    report = {
        "status": "dry_run_ok",
        "dry_run": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quantization": QUANTIZATION,
        "zero_nf4_confound": True,
        "optimizer_type": optimizer_type,
        "resume_enabled": bool(resume),
        "share_base_across_seeds": bool(share_base_across_seeds),
        "drive_sync_dir": str(drive_sync_dir) if drive_sync_dir is not None else None,
        "runner_hashes": hashes,
        "data_validation": {
            "data_dir": str(data_dir),
            "sft_count": len(raw_inputs["sft_rows"]),
            "dpo_count": len(raw_inputs["dpo_rows"]),
            "train_unique_task_ids": len(raw_inputs["train_task_ids"]),
            "heldout_oss_count": len(raw_inputs["heldout_rows"]),
            "train_heldout_overlap": 0,
            "calibration_prompt_count": len(raw_inputs["cal_prompts"]),
            "gsm8k_test_count": len(raw_inputs["gsm8k_rows"]),
            "gsm8k_case_ids_sha256": raw_inputs["gsm8k_case_ids_sha256"],
            "humaneval_local_present": raw_inputs["humaneval_rows"] is not None,
            "humaneval_case_ids_sha256": raw_inputs["humaneval_case_ids_sha256"],
            "expected_humaneval_case_ids_sha256": EXPECTED_HUMANEVAL_164_CASE_IDS_SHA256,
            "input_file_sha256": raw_inputs["input_file_sha256"],
            "sorted_train_ids_sha256": raw_inputs["sorted_train_ids_sha256"],
            "sorted_heldout_ids_sha256": raw_inputs["sorted_heldout_ids_sha256"],
        },
        "models": list(models),
        "seeds": [int(s) for s in seeds],
        "canonical_arms": [s["name"] for s in selected_specs],
        "total_model_seed_suites": len(plan_entries),
        "total_planned_arm_receipts": len(plan_entries) * len(selected_specs),
        "sample_hyperparameters": sample_hp,
        "suites": plan_entries,
    }
    manifest_path = out_root / "colab_multiseed_dry_run_manifest.json"
    _atomic_write_json(manifest_path, report)
    print(json.dumps(report, indent=2), flush=True)
    return report


# ---------------------------------------------------------------------------
# Main CLI entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Google Colab L4/A100/H100 Pure-BF16 Multi-Seed & Multi-Model WONM v3 Runner"
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=[",".join(DEFAULT_MODELS)],
        help="Comma- or space-separated HuggingFace model IDs (all run strictly in PURE BF16).",
    )
    ap.add_argument(
        "--seeds",
        nargs="+",
        default=[",".join(str(s) for s in DEFAULT_SEEDS)],
        help="Comma- or space-separated training seeds (default: 42,43,44,45,46).",
    )
    ap.add_argument(
        "--arms",
        nargs="+",
        default=[",".join(DEFAULT_ARMS)],
        help="Comma- or space-separated arm aliases or canonical names (default: arm0,arm2,arm3,arm4a,arm4c,arm4d,arm4e,arm4b).",
    )
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "ablations" / "win_rtx3060_ablation" / "results_colab_bf16",
    )
    ap.add_argument(
        "--drive-sync-dir",
        type=Path,
        default=None,
        help="Optional Google Drive directory for atomic per-arm receipt mirroring "
        "(auto-uses /content/drive/MyDrive/fortress-colab-receipts if Drive is mounted).",
    )
    ap.add_argument("--no-drive-sync", action="store_true", help="Disable automatic Google Drive mirroring.")
    ap.add_argument("--std-lr", type=float, default=5e-5)
    ap.add_argument("--std-steps", type=int, default=30)
    ap.add_argument("--hlr-lr", type=float, default=2e-4)
    ap.add_argument("--hlr-steps", type=int, default=40)
    ap.add_argument("--optimizer-type", choices=("adamw", "paged_adamw_8bit"), default="adamw")
    ap.add_argument("--max-seq-tokens", type=int, default=1536)
    ap.add_argument("--eval-batch-size", type=int, default=None, help="Override per-model default eval batch size.")
    ap.add_argument("--he-max-new-tokens", type=int, default=512)
    ap.add_argument("--gsm-max-new-tokens", type=int, default=512)
    ap.add_argument("--enable-thinking", action="store_true", help="Keep model thinking enabled (default: disabled).")
    ap.add_argument("--local-files-only", action="store_true", help="Disallow HuggingFace network downloads.")
    ap.add_argument("--no-resume", action="store_true", help="Re-run even if verified receipts already exist.")
    ap.add_argument(
        "--eval-base-every-seed",
        action="store_true",
        help="Re-evaluate deterministic greedy arm0_base separately for every seed instead of reusing seed[0]'s verified base receipt.",
    )
    ap.add_argument(
        "--save-adapters",
        action="store_true",
        help="Persist staged PEFT adapter safetensors per arm (off by default to conserve Colab disk).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate all inputs, schemas, and plans on CPU without CUDA.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.eval_batch_size is not None and int(args.eval_batch_size) <= 0:
        raise ValueError(f"--eval-batch-size must be a positive integer, got {args.eval_batch_size}")
    models = parse_models_arg(args.models)
    seeds = parse_seeds_arg(args.seeds)
    arm_names = parse_arms_arg(args.arms)
    disable_thinking = not bool(args.enable_thinking)
    resume = not bool(args.no_resume)
    share_base = not bool(args.eval_base_every_seed)
    drive_sync_dir = resolve_drive_sync_dir(args.drive_sync_dir, disable_drive_sync=args.no_drive_sync)

    all_arms = {a["name"]: a for a in build_arm_matrix(args.std_lr, args.std_steps, args.hlr_lr, args.hlr_steps)}

    if args.dry_run:
        run_dry_run(
            models=models,
            seeds=seeds,
            arm_names=arm_names,
            all_arms=all_arms,
            data_dir=args.data_dir,
            out_root=args.out_dir,
            drive_sync_dir=drive_sync_dir,
            eval_batch_size=args.eval_batch_size,
            optimizer_type=args.optimizer_type,
            max_seq_tokens=args.max_seq_tokens,
            he_max_new_tokens=args.he_max_new_tokens,
            gsm_max_new_tokens=args.gsm_max_new_tokens,
            disable_thinking=disable_thinking,
            resume=resume,
            share_base_across_seeds=share_base,
        )
        return 0

    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live execution! Pass --dry-run to validate on CPU.")

    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    print(
        f"[COLAB FLEET] GPU={gpu_name} ({gpu_vram_gib:.1f} GiB) | PURE BF16 (ZERO NF4) | "
        f"models={models} | seeds={seeds} | arms={arm_names} | resume={resume} | drive_sync={drive_sync_dir}",
        flush=True,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_inputs = inspect_and_validate_inputs(
        args.data_dir,
        allow_hf_dataset_download=not args.local_files_only,
        require_humaneval=True,
    )
    selected_specs = [all_arms[a] for a in arm_names]

    fleet_suites: list[dict[str, Any]] = []

    for model_id in models:
        slug = model_slug_for(model_id)
        eff_bs = recommended_eval_batch_size(model_id, args.eval_batch_size)
        provenance = resolve_model_provenance(model_id, local_files_only=args.local_files_only)
        rev_kw = {"revision": provenance["base_revision"]} if provenance["base_revision"] != "local_dir" else {}
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=args.local_files_only, **rev_kw)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        datasets = _tokenize_real_datasets(
            raw_inputs,
            tok,
            max_seq_tokens=args.max_seq_tokens,
            disable_thinking=disable_thinking,
        )

        # Model-level verified frozen base DPO reference logprobs + probe logits cache (honors --no-resume & SHA-256)
        model_root = args.out_dir / slug
        model_root.mkdir(parents=True, exist_ok=True)
        ref_cache_path = model_root / "base_ref_cache.npz"
        ref_meta_path = model_root / "base_ref_cache_meta.json"
        if resume:
            _restore_from_drive_if_missing(ref_cache_path, args.out_dir, drive_sync_dir)
            _restore_from_drive_if_missing(ref_meta_path, args.out_dir, drive_sync_dir)

        expected_ref_meta = {
            "model_id": model_id,
            "quantization": QUANTIZATION,
            "base_revision": provenance["base_revision"],
            "runner_sha256": provenance["runner_sha256"],
            "max_seq_tokens": args.max_seq_tokens,
            "disable_thinking": disable_thinking,
            "dpo_count": len(datasets["dpo"]),
            "dpo_task_ids": [d["task_id"] for d in datasets["dpo"]],
            "paired_dpo_sha256": datasets["input_file_sha256"]["paired_dpo.jsonl"],
        }
        cached_refs = load_verified_ref_cache(
            ref_cache_path,
            ref_meta_path,
            expected_meta_fields=expected_ref_meta,
            resume=resume,
        )

        if cached_refs is not None:
            ref_dpo_logprobs, base_probe_logits = cached_refs
            print(f"[{slug}] Loaded SHA-256-verified base ref cache from {ref_cache_path}", flush=True)
        else:
            print(f"[{slug}] Computing frozen PURE BF16 base DPO ref logprobs & probe logits...", flush=True)
            base_m, base_tok = load_pure_bf16_model_and_tokenizer(
                model_id,
                revision=provenance["base_revision"],
                local_files_only=args.local_files_only,
            )
            dev = next(base_m.parameters()).device
            ref_dpo_logprobs = precompute_dpo_ref_logprobs(base_m, datasets["dpo"])
            base_probe_logits = _probe_last_token_logits(base_m, base_tok, dev)
            save_verified_ref_cache(
                ref_cache_path,
                ref_meta_path,
                ref_dpo_logprobs=ref_dpo_logprobs,
                base_probe_logits=base_probe_logits,
                meta_fields=expected_ref_meta,
            )
            _mirror_to_drive(ref_cache_path, args.out_dir, drive_sync_dir)
            _mirror_to_drive(ref_meta_path, args.out_dir, drive_sync_dir)
            del base_m
            gc.collect()
            torch.cuda.empty_cache()

        first_verified_arm0_receipt: dict[str, Any] | None = None
        first_arm0_seed: int | None = None
        selected_names = {str(s["name"]) for s in selected_specs}

        for seed in seeds:
            seed_dir = model_root / f"seed{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            chained_children_by_parent, consumed_as_chained, force_recompute_parents = _plan_chained_arms(
                selected_specs,
                all_arms=all_arms,
                out_dir=seed_dir,
                out_root=args.out_dir,
                drive_sync_dir=drive_sync_dir,
                resume=resume,
                model_id=model_id,
                seed=seed,
                base_revision=provenance["base_revision"],
                disable_thinking=disable_thinking,
                optimizer_type=args.optimizer_type,
                eval_batch_size=eff_bs,
                max_seq_tokens=args.max_seq_tokens,
                he_max_new_tokens=args.he_max_new_tokens,
                gsm_max_new_tokens=args.gsm_max_new_tokens,
                expected_runner_sha256=provenance["runner_sha256"],
                expected_train_recipe_sha256=provenance["train_rlvr_recipe_sha256"],
                expected_eval_retention_sha256=provenance["eval_retention_sha256"],
                expected_he_sha=datasets["humaneval_case_ids_sha256"],
                expected_gsm_sha=datasets["gsm8k_case_ids_sha256"],
                expected_input_file_sha256=datasets["input_file_sha256"],
                expected_sorted_train_ids_sha256=datasets["sorted_train_ids_sha256"],
                expected_sorted_heldout_ids_sha256=datasets["sorted_heldout_ids_sha256"],
                expected_heldout_task_ids=datasets["heldout_task_ids"],
                expected_dpo_task_ids=datasets["dpo_task_ids"],
                expected_gsm_golds=datasets["gsm8k_golds"],
            )

            receipts_by_name: dict[str, dict[str, Any]] = {}
            for spec in selected_specs:
                name = str(spec["name"])
                if name in consumed_as_chained:
                    continue
                r_path = seed_dir / f"{name}_receipt.json"
                if resume and name not in force_recompute_parents:
                    _restore_from_drive_if_missing(r_path, args.out_dir, drive_sync_dir)

                expected_hp = _build_hyperparameters_dict(
                    spec,
                    optimizer_type=args.optimizer_type,
                    seed=seed,
                    max_seq_tokens=args.max_seq_tokens,
                    eval_batch_size=eff_bs,
                    he_max_new_tokens=args.he_max_new_tokens,
                    gsm_max_new_tokens=args.gsm_max_new_tokens,
                    disable_thinking=disable_thinking,
                )
                chain_parent_name = spec.get("chain_parent")
                exp_chain_mode: str | None = None
                exp_parent_sha: str | None = None
                if chain_parent_name and chain_parent_name in selected_names:
                    exp_chain_mode = "chained_shared_pre_consolidation_state"
                    exp_parent_sha = _sha256_file(seed_dir / f"{chain_parent_name}_receipt.json")

                resumed = False
                if resume and name not in force_recompute_parents and r_path.is_file():
                    try:
                        rec = json.loads(r_path.read_text(encoding="utf-8"))
                        if validate_resumed_receipt(
                            rec,
                            spec=spec,
                            model_id=model_id,
                            seed=seed,
                            base_revision=provenance["base_revision"],
                            disable_thinking=disable_thinking,
                            expected_runner_sha256=provenance["runner_sha256"],
                            expected_train_recipe_sha256=provenance["train_rlvr_recipe_sha256"],
                            expected_eval_retention_sha256=provenance["eval_retention_sha256"],
                            expected_optimizer_type=args.optimizer_type,
                            expected_eval_batch_size=eff_bs,
                            expected_hyperparameters=expected_hp,
                            expected_he_sha=datasets["humaneval_case_ids_sha256"],
                            expected_gsm_sha=datasets["gsm8k_case_ids_sha256"],
                            expected_input_file_sha256=datasets["input_file_sha256"],
                            expected_sorted_train_ids_sha256=datasets["sorted_train_ids_sha256"],
                            expected_sorted_heldout_ids_sha256=datasets["sorted_heldout_ids_sha256"],
                            expected_heldout_task_ids=datasets["heldout_task_ids"],
                            expected_dpo_task_ids=datasets["dpo_task_ids"],
                            expected_gsm_golds=datasets["gsm8k_golds"],
                            expected_chain_mode=exp_chain_mode,
                            expected_parent_receipt_sha256=exp_parent_sha,
                        ):
                            print(f"[{slug}/seed{seed}] Verified resume -> {r_path}", flush=True)
                            receipts_by_name[name] = rec
                            resumed = True
                    except Exception:
                        resumed = False

                if not resumed and name == "arm0_base" and share_base and first_verified_arm0_receipt is not None and first_arm0_seed is not None:
                    print(
                        f"[{slug}/seed{seed}] Reusing verified deterministic greedy arm0_base from seed{first_arm0_seed}",
                        flush=True,
                    )
                    receipts_by_name[name] = _clone_shared_arm0_receipt(
                        first_verified_arm0_receipt,
                        target_seed=seed,
                        source_seed=first_arm0_seed,
                        out_dir=seed_dir,
                        out_root=args.out_dir,
                        drive_sync_dir=drive_sync_dir,
                    )
                    resumed = True

                if not resumed:
                    # Whenever a parent arm is recomputed, NEVER reuse stale chained children;
                    # recompute every chained child from the fresh parent pre-consolidation weights!
                    pending_chains = [dict(cspec) for cspec in chained_children_by_parent.get(name, [])]
                    produced = run_arm(
                        arm_spec=spec,
                        chained_specs=pending_chains,
                        model_id=model_id,
                        optimizer_type=args.optimizer_type,
                        provenance=provenance,
                        datasets=datasets,
                        ref_dpo_logprobs=ref_dpo_logprobs,
                        base_probe_logits=base_probe_logits,
                        out_dir=seed_dir,
                        out_root=args.out_dir,
                        drive_sync_dir=drive_sync_dir,
                        eval_batch_size=eff_bs,
                        he_max_new_tokens=args.he_max_new_tokens,
                        gsm_max_new_tokens=args.gsm_max_new_tokens,
                        max_seq_tokens=args.max_seq_tokens,
                        disable_thinking=disable_thinking,
                        seed=seed,
                        local_files_only=args.local_files_only,
                        save_adapters=args.save_adapters,
                    )
                    for rec in produced:
                        receipts_by_name[rec["arm_name"]] = rec

                if name == "arm0_base" and first_verified_arm0_receipt is None and "arm0_base" in receipts_by_name:
                    first_verified_arm0_receipt = receipts_by_name["arm0_base"]
                    first_arm0_seed = seed

            summary_rows = [_summary_row_from_receipt(receipts_by_name[s["name"]]) for s in selected_specs]
            suite_summary = {
                "model_id": model_id,
                "model_slug": slug,
                "quantization": QUANTIZATION,
                "seed": int(seed),
                "runner_sha256": provenance["runner_sha256"],
                "base_revision": provenance["base_revision"],
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "arms": summary_rows,
            }
            summary_path = seed_dir / "suite_summary.json"
            _atomic_write_json(summary_path, suite_summary)
            _mirror_to_drive(summary_path, args.out_dir, drive_sync_dir)
            fleet_suites.append(suite_summary)

            print(f"\n[SUITE DONE] {model_id} (PURE BF16) seed={seed} -> {summary_path}", flush=True)
            for row in summary_rows:
                print(
                    f"  {row['arm']:32s} | HE={row['humaneval_passed']:3d}/164 ({row['humaneval_pct']:5.2f}%) | "
                    f"GSM={row['gsm8k_passed']:3d}/100 ({row['gsm8k_pct']:5.1f}%) | "
                    f"OSS53 NLL={row['oss53_micro_nll']:.4f} Acc={row['oss53_top1_acc_pct']:5.2f}% "
                    f"(+Acc={row['oss53_added_acc_pct']:5.2f}%) | DPO_M={row['dpo7_reward_margin']:+7.2f} | "
                    f"VRAM={row['peak_vram_gib']:.2f}G",
                    flush=True,
                )

    fleet_manifest = {
        "status": "completed",
        "quantization": QUANTIZATION,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": models,
        "seeds": seeds,
        "arms": arm_names,
        "drive_sync_dir": str(drive_sync_dir) if drive_sync_dir is not None else None,
        "suites": fleet_suites,
    }
    manifest_path = args.out_dir / "colab_multiseed_manifest.json"
    _atomic_write_json(manifest_path, fleet_manifest)
    _mirror_to_drive(manifest_path, args.out_dir, drive_sync_dir)
    print(f"\n[COLAB FLEET COMPLETE] Manifest -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
