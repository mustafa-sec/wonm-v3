#!/usr/bin/env python3
"""Causal Component Disentanglement & Multi-Seed RLVR + WONM v3 Ablation Runner (RTX 3060 12 GB).

Extends the canonical RTX 3060 ablation protocol (`run_win_ablation.py`, preserved untouched)
with:
  1. Full causal component disentanglement in the high-LR stress regime (`lr=2e-4`, 40 steps):
       - `arm4c_naive_scale085`: Identical to `arm4a_stress_naive_hlr` EXCEPT applying the
         `0.85` consolidation scaling + Frobenius/norm clamp ONLY (NO WONM v3 orthogonal
         projection, NO Fisher damping/anchor), plus post-hoc read-only protected-subspace
         leak audit of both pre-consolidation (`arm4a`) and post-consolidation (`arm4c`)
         weights on the identical 16-prompt protected subspace `U`.
       - `arm4d_wonm_v3_scale100`: Identical to `arm4b_stress_wonm_v3_hlr` EXCEPT
         `consolidation_scale = 1.00` and ZERO Frobenius/norm clamping (pure WONM v3
         orthogonal projection + Fisher damping/anchor, ZERO `0.85` shrinkage, ZERO clamp).
       - `arm4e_wonm_v3_scale100_clamped`: Identical trained WONM v3 checkpoint with
         `consolidation_scale = 1.00` + Frobenius/norm clamp ONLY (ZERO `0.85` shrinkage),
         cleanly isolating clamping from `0.85` EMA scaling with zero extra training cost.
  2. Multi-seed replication (`--seed 43`, `--seed 44`, etc.) for matched standard and
     high-LR stress pairs across architectures.
  3. 3rd-architecture evaluation (`Qwen/Qwen3-8B` NF4) from pre-cached NVMe checkpoints.
  4. Hardened audit provenance embedded in EVERY receipt:
       - Top-level & nested `runner_sha256`, `base_revision`, `seed`, and full
         `hyperparameters` (training, LoRA, optimizer, WONM v3, consolidation, decoding).
       - `repo_ro` primitive hashes (`train_rlvr_recipe.py`, `eval_retention.py`).
       - Exact rendered chat-template prompt samples for OSS-53, DPO-7, HumanEval-164, GSM8K-100.
       - Fail-closed metadata validation for `base_ref_cache.npz` and `--resume` receipts.
       - Live GPU thermal/power/VRAM telemetry per arm.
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
import socket
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from peft import LoraConfig as PeftLoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Add read-only repo root for canonical production WONM v3 & retention primitives (NEVER edited!)
DEFAULT_REPO_ROOT = Path(os.environ.get("FORTRESS_REPO_RO", "/root/fortress-lab/repo_ro"))
if str(DEFAULT_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO_ROOT))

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

# Extra generic Python calibration prompts strictly disjoint from HumanEval-164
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


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_local_provenance(model_id: str) -> dict[str, Any]:
    """Resolve exact runner SHA-256, repo_ro hashes, and literal HF snapshot revision."""
    runner_path = Path(__file__).resolve()
    runner_sha256 = _sha256_file(runner_path)
    assert runner_sha256 is not None, f"Could not hash runner {runner_path}"

    cfg_path = Path(hf_hub_download(model_id, filename="config.json", local_files_only=True))
    snap_dir = cfg_path.parent
    base_revision = snap_dir.name if snap_dir.parent.name == "snapshots" else "local_dir"

    train_recipe_path = DEFAULT_REPO_ROOT / "lever_b" / "train_rlvr_recipe.py"
    eval_ret_path = DEFAULT_REPO_ROOT / "lever_b" / "eval_retention.py"

    return {
        "runner_file": runner_path.name,
        "runner_path": str(runner_path),
        "runner_sha256": runner_sha256,
        "base_model_id": model_id,
        "base_revision": base_revision,
        "tokenizer_revision": base_revision,
        "snapshot_path": str(snap_dir),
        "config_sha256": _sha256_file(snap_dir / "config.json"),
        "tokenizer_config_sha256": _sha256_file(snap_dir / "tokenizer_config.json"),
        "tokenizer_json_sha256": _sha256_file(snap_dir / "tokenizer.json"),
        "generation_config_sha256": _sha256_file(snap_dir / "generation_config.json"),
        "train_rlvr_recipe_sha256": _sha256_file(train_recipe_path),
        "eval_retention_sha256": _sha256_file(eval_ret_path),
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
    """Strip completed `<think>...</think>` blocks for clean code/answer extraction."""
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    return cleaned if cleaned else text


def _extract_last_diff_block(raw_text: str) -> str:
    """Extract the final verified unified diff block from an execution-verified trajectory."""
    matches = DIFF_BLOCK_RE.findall(raw_text)
    if matches:
        return matches[-1].strip()
    return raw_text.strip()


def _format_security_user_prompt(bug_report_or_prompt: str) -> str:
    """Normalize security defect report prompt identically across train & held-out eval."""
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
    """Render chat messages cleanly across Qwen3 and DeepSeek-R1-Distill tokenizers."""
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
    """Tokenize `(prompt, completion)` with exact assistant-only mask and tail-safe prompt budget."""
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

    # Preserve completion (especially the security patch diff!) first; trim prompt middle if needed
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


def _load_real_datasets(
    data_dir: Path,
    tokenizer: Any,
    *,
    max_seq_tokens: int,
    disable_thinking: bool,
) -> dict[str, Any]:
    """Load Spark Iter-1 verified_sft, paired_dpo, strictly disjoint held-out Gate4-53, and calibration."""
    sft_rows = [json.loads(line) for line in (data_dir / "verified_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo_rows = [json.loads(line) for line in (data_dir / "paired_dpo.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    g4_rows = [json.loads(line) for line in (data_dir / "spark_arm64_gate4_verified_v1.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    train_task_ids = {str(r["task_id"]) for r in sft_rows} | {str(r["task_id"]) for r in dpo_rows}
    heldout_rows = [r for r in g4_rows if str(r["task_id"]) not in train_task_ids]
    heldout_task_ids = {str(r["task_id"]) for r in heldout_rows}
    assert len(train_task_ids & heldout_task_ids) == 0, "LEAKAGE: train and heldout task_ids overlap!"
    assert len(sft_rows) == 40, f"Expected 40 verified_sft rows, got {len(sft_rows)}"
    assert len(dpo_rows) == 7, f"Expected 7 paired_dpo rows, got {len(dpo_rows)}"
    assert len(heldout_rows) >= 50, f"Expected >=50 heldout Gate4 rows, got {len(heldout_rows)}"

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

    gsm_train_rows = load_parquet_rows(data_dir / "gsm8k_train.parquet", limit=8)
    cal_prompts: list[str] = []
    for row in gsm_train_rows:
        cal_prompts.append(f"Question: {row['question']}\nAnswer: {row['answer']}")
    for row in DRY_RUN_HUMANEVAL_FIXTURES:
        cal_prompts.append(f"Complete the Python function:\n{row['prompt']}\n{row['canonical_solution']}")
    cal_prompts.extend(EXTRA_BENIGN_PYTHON_CALIBRATION)
    assert len(cal_prompts) == 16

    he_rows = load_parquet_rows(data_dir / "humaneval_test.parquet", limit=164)
    gsm_test_rows = load_parquet_rows(data_dir / "gsm8k_test.parquet", limit=100)
    assert len(he_rows) == 164 and len(gsm_test_rows) == 100

    # Record exact rendered sample prompts for full audit provenance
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
        "heldout_oss": heldout_rows,
        "train_task_ids": sorted(train_task_ids),
        "heldout_task_ids": sorted(heldout_task_ids),
        "cal_prompts": cal_prompts,
        "humaneval_rows": he_rows,
        "gsm8k_rows": gsm_test_rows,
        "humaneval_case_ids_sha256": compute_humaneval_case_ids_sha256(he_rows),
        "gsm8k_case_ids_sha256": compute_gsm8k_case_ids_sha256(gsm_test_rows),
        "rendered_prompt_samples": rendered_prompt_samples,
    }


def _get_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    """Resolve inner transformer backbone and lm_head cleanly for both raw & PeftModel."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None) or getattr(base, "transformer", None)
    lm_head = getattr(base, "lm_head", None)
    if backbone is None or lm_head is None:
        raise RuntimeError(f"Could not resolve backbone/lm_head from {type(base).__name__}")
    return backbone, lm_head


def _chunked_masked_logprob(
    model: Any,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    *,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Exact FP32 sum & mean log-prob over masked assistant tokens with O(chunk*V) VRAM."""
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


def _probe_last_token_logits(model: Any, tokenizer: Any, device: torch.device) -> np.ndarray:
    """Deterministic FP32 last-token logits probe for adapter shift / save-reload check."""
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
    """Measure exact FP64 protected-subspace leak across all registered LoRA params."""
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
    """Compute exact FP64 Frobenius norm stats separately for lora_A and lora_B."""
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


def load_base_model_and_tokenizer(
    model_id: str,
    *,
    quantization: str,
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    """Load base model in pure BF16 or 4-bit NF4 with SDPA on CUDA:0."""
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if quantization == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=local_files_only,
        )
    elif quantization == "nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            attn_implementation="sdpa",
            device_map={"": 0},
            local_files_only=local_files_only,
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization!r}")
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
    """Evaluate real held-out OSS-53 security-patch NLL, perplexity, exact-diff & added-line top-1 acc."""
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

            nll_vec_parts: list[torch.Tensor] = []
            corr_vec_parts: list[torch.Tensor] = []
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
    """Evaluate exact preference margin on all 7 real Spark Iter-1 paired_dpo contrast pairs."""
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
    """Run full deterministic greedy HumanEval-164 with isolated subprocess sandbox scoring."""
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
    """Run full deterministic greedy GSM8K-100 with exact `extract_gsm8k_answer` scoring."""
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
    """Compute exact frozen base-model reference sum log-probs for all DPO pairs once."""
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
    quantization: str,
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
        "quantization": quantization,
        "steps": int(arm_spec["steps"]),
        "lr": float(arm_spec["lr"]),
        "grad_accum": int(arm_spec["grad_accum"]),
        "weight_decay": 0.01,
        "grad_clip_max_norm": 1.0,
        "optimizer_type": "paged_adamw_8bit",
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
    device: torch.device,
    arm_spec: Mapping[str, Any],
    model_id: str,
    quantization: str,
    provenance: Mapping[str, Any],
    datasets: Mapping[str, Any],
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    base_probe_logits: np.ndarray,
    out_dir: Path,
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
) -> dict[str, Any]:
    """Run the full 4-benchmark evaluation suite on `model` and write a hardened JSON receipt."""
    arm_name = str(arm_spec["name"])

    # Ensure inference mode (no grad ckpt, kv-cache on for generation)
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
        quantization=quantization,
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
        "quantization": quantization,
        "seed": seed,
        "disable_thinking": disable_thinking,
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

    receipt_path = out_dir / f"{arm_name}_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        f"[{arm_name}] Saved receipt -> {receipt_path} "
        f"(peak_vram={peak_alloc:.2f} GiB, gpu_temp={gpu_end_telemetry.get('temp_c', 'n/a')}C)",
        flush=True,
    )
    return receipt


def _restore_trainable_cpu_state(model: Any, cpu_state: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in cpu_state:
                param.copy_(cpu_state[name].to(device=param.device, dtype=param.dtype))


def _restore_anchors_in_place(model: Any, anchors: Mapping[str, np.ndarray]) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in anchors and getattr(param, "requires_grad", False):
                param.copy_(torch.from_numpy(anchors[name]).to(device=param.device, dtype=param.dtype))


def run_arm(
    *,
    arm_spec: Mapping[str, Any],
    chained_specs: Sequence[Mapping[str, Any]],
    model_id: str,
    quantization: str,
    provenance: Mapping[str, Any],
    datasets: Mapping[str, Any],
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    base_probe_logits: np.ndarray,
    out_dir: Path,
    eval_batch_size: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    max_seq_tokens: int,
    disable_thinking: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Execute one controlled ablation arm (plus optional zero-extra-train chained consolidation variants)."""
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
        f"\n{'='*86}\n[ARM] {arm_name} | model={model_id} ({quantization}) rev={provenance['base_revision'][:12]} | "
        f"steps={steps} lr={lr:.1e} dpo={use_dpo} wonm={use_wonm} cons={use_cons}(scale={cons_scale},clamp={cons_clamp},proj={cons_project}) "
        f"seed={seed} | gpu_temp={gpu_start.get('temp_c', 'n/a')}C\n{'='*86}",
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
    model, tokenizer = load_base_model_and_tokenizer(model_id, quantization=quantization, local_files_only=True)
    device = next(model.parameters()).device

    train_report: dict[str, Any] = {"trained": False}
    wonm_report: dict[str, Any] = {"enabled": False}
    adapter_meta: dict[str, Any] | None = None
    probe_shift: dict[str, Any] | None = None
    pre_cons_probe_shift: dict[str, Any] | None = None

    # Retained across chained post-training consolidation variants (if any)
    pre_cons_cpu_state: dict[str, torch.Tensor] | None = None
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
            # Pure read-only step-0 anchor snapshot (ZERO RNG consumption, bit-identical to naive arm!)
            anchors = snapshot_trainable_anchors(model)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer, opt_info = build_spark_optimizer(
            trainable_params,
            lr=lr,
            weight_decay=0.01,
            optimizer_type="paged_adamw_8bit",
            cuda_available=True,
        )

        # Exact deterministic schedule matching run_win_ablation.py bit-for-bit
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
                    extra = f" | leak pre={pre_proj_leaks[-1]:.2e}->post={post_proj_leaks[-1]:.2e}(scale={post_proj_scale_leaks[-1]:.2e})"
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
                "consolidation_summary": {
                    k: v for k, v in cons_report.items() if k != "sample_param_norms"
                },
                "projector_telemetry": projector_telemetry,
            }
            print(
                f"[{arm_name}] WONM v3 post-cons (scale={cons_scale}, clamp={cons_clamp}) | "
                f"lora_B total {norms_before_cons['lora_B']['total']:.3f} -> {norms_after_cons['lora_B']['total']:.3f} | "
                f"clamped={cons_report.get('clamped_params', 0)} | "
                f"raw_leak={cons_leak['max_rel_leak']:.2e} scale_leak={cons_leak['max_scale_norm_leak']:.2e} "
                f"lora_B_leak={cons_leak['lora_b_max_rel_leak']:.2e}",
                flush=True,
            )
        elif use_cons or audit_naive_leak:
            # Causal control arm (e.g., arm4c_naive_scale085): NO WONM projection, NO Fisher anchor!
            audit_proj: WONMv3GradientProjector | None = None
            audit_cal_summary: dict[str, Any] = {}
            pre_cons_leak: dict[str, Any] | None = None
            post_cons_leak: dict[str, Any] | None = None

            if audit_naive_leak:
                print(
                    f"[{arm_name}] Running read-only post-hoc protected-subspace leak audit on step-0 anchors...",
                    flush=True,
                )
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
                pre_cons_leak = _measure_model_protected_leak(model, audit_proj, anchors)
                print(
                    f"[{arm_name}] Pre-consolidation (naive arm4a-equivalent) subspace leak: "
                    f"max_raw={pre_cons_leak['max_rel_leak']:.4f} mean_raw={pre_cons_leak['mean_rel_leak']:.4f} "
                    f"max_scale={pre_cons_leak['max_scale_norm_leak']:.4f} lora_B_raw={pre_cons_leak['lora_b_max_rel_leak']:.4f}",
                    flush=True,
                )

            if use_cons:
                cons_report = consolidate_wonm_v3(
                    model,
                    anchors,
                    max_frobenius_drift=max_frob_drift,
                    ema_merge_alpha=cons_scale,
                    max_abs_lora_b_norm=max_abs_b,
                    zero_anchor_eps=1e-6,
                    projector=None,  # STRICTLY NO ORTHOGONAL PROJECTION!
                    output_probe_fn=lambda m: _probe_last_token_logits(m, tokenizer, device),
                )
            else:
                cons_report = {"skipped": True, "ema_merge_alpha": 1.0, "clamped_params": 0}

            norms_after_cons = _summarize_lora_ab_norms(model)
            if audit_proj is not None:
                post_cons_leak = _measure_model_protected_leak(model, audit_proj, anchors)
                print(
                    f"[{arm_name}] Post-consolidation (scale={cons_scale}, clamp={cons_clamp}, NO proj) subspace leak: "
                    f"max_raw={post_cons_leak['max_rel_leak']:.4f} mean_raw={post_cons_leak['mean_rel_leak']:.4f} "
                    f"max_scale={post_cons_leak['max_scale_norm_leak']:.4f} lora_B_raw={post_cons_leak['lora_b_max_rel_leak']:.4f}",
                    flush=True,
                )
                del audit_proj
                gc.collect()
                torch.cuda.empty_cache()

            wonm_report = {
                "enabled": False,
                "consolidation_only_control": True,
                "calibration": audit_cal_summary if audit_cal_summary else None,
                "pre_consolidation_leak": pre_cons_leak,
                "post_consolidation_leak": post_cons_leak,
                "norms_before_consolidation": norms_before_cons,
                "norms_after_consolidation": norms_after_cons,
                "consolidation_summary": {
                    k: v for k, v in cons_report.items() if k != "sample_param_norms"
                },
            }
            print(
                f"[{arm_name}] Naive+Consolidation ONLY (scale={cons_scale}, clamp={cons_clamp}, NO proj) | "
                f"lora_B total {norms_before_cons['lora_B']['total']:.3f} -> {norms_after_cons['lora_B']['total']:.3f} | "
                f"clamped={cons_report.get('clamped_params', 0)}",
                flush=True,
            )
        else:
            norms_after_cons = norms_before_cons

        # Save PEFT adapter receipt
        adapter_root = out_dir / "adapters" / arm_name
        adapter_root.mkdir(parents=True, exist_ok=True)
        staged = stage_candidate_adapter(
            model,
            tokenizer,
            adapter_root,
            adapter_id=f"{out_dir.name}_{arm_name}",
            base_model_id=model_id,
        )
        adapter_meta = {
            "adapter_id": staged["adapter_id"],
            "adapter_dir": staged["candidate_adapter_dir"],
            "adapter_sha256": staged["adapter_sha256"],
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
    primary_receipt = _evaluate_and_write_receipt(
        model=model,
        tokenizer=tokenizer,
        device=device,
        arm_spec=arm_spec,
        model_id=model_id,
        quantization=quantization,
        provenance=provenance,
        datasets=datasets,
        ref_dpo_logprobs=ref_dpo_logprobs,
        base_probe_logits=base_probe_logits,
        out_dir=out_dir,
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
    )
    receipts.append(primary_receipt)

    # Zero-extra-train chained consolidation variants on the EXACT same pre-consolidation trained state
    for cspec in chained_specs:
        assert pre_cons_cpu_state is not None, "Chained consolidation variant requires pre_cons_cpu_state!"
        c_name = str(cspec["name"])
        c_t0 = time.time()
        c_gpu_start = _query_gpu_telemetry()
        c_scale = float(cspec.get("consolidation_scale", 1.0))
        c_clamp = bool(cspec.get("consolidation_clamp", True))
        c_proj = bool(cspec.get("consolidation_project", use_wonm))
        c_max_frob = float(cspec.get("max_frobenius_drift", 0.03 if c_clamp else 1e9))
        c_max_b = float(cspec.get("max_abs_lora_b_norm", 1.0 if c_clamp else 1e9))

        print(
            f"\n{'='*86}\n[CHAINED ARM] {c_name} (from exact {arm_name} step-{steps} weights) | "
            f"scale={c_scale} clamp={c_clamp} proj={c_proj} | gpu_temp={c_gpu_start.get('temp_c', 'n/a')}C\n{'='*86}",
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

        c_wonm_report = {
            "enabled": bool(use_wonm),
            "chained_from_arm": arm_name,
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
        print(
            f"[{c_name}] Consolidated | lora_B total {norms_before_cons['lora_B']['total']:.3f} -> "
            f"{c_norms_after['lora_B']['total']:.3f} | clamped={c_cons_report.get('clamped_params', 0)} | "
            f"raw_leak={c_post_leak['max_rel_leak']:.2e} scale_leak={c_post_leak['max_scale_norm_leak']:.2e}",
            flush=True,
        )

        c_adapter_root = out_dir / "adapters" / c_name
        c_adapter_root.mkdir(parents=True, exist_ok=True)
        c_staged = stage_candidate_adapter(
            model,
            tokenizer,
            c_adapter_root,
            adapter_id=f"{out_dir.name}_{c_name}",
            base_model_id=model_id,
        )
        c_adapter_meta = {
            "adapter_id": c_staged["adapter_id"],
            "adapter_dir": c_staged["candidate_adapter_dir"],
            "adapter_sha256": c_staged["adapter_sha256"],
            "final_lora_norms": c_norms_after,
        }
        c_probe_logits = _probe_last_token_logits(model, tokenizer, device)
        c_probe_shift = compare_adapter_outputs(base_probe_logits, c_probe_logits)

        c_train_report = {
            **dict(train_report),
            "chained_from_arm": arm_name,
            "use_consolidation": True,
            "consolidation_scale": c_scale,
            "consolidation_clamp": c_clamp,
            "consolidation_project": c_proj,
        }
        c_receipt = _evaluate_and_write_receipt(
            model=model,
            tokenizer=tokenizer,
            device=device,
            arm_spec=cspec,
            model_id=model_id,
            quantization=quantization,
            provenance=provenance,
            datasets=datasets,
            ref_dpo_logprobs=ref_dpo_logprobs,
            base_probe_logits=base_probe_logits,
            out_dir=out_dir,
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


def build_arm_matrix(std_lr: float, std_steps: int, hlr_lr: float, hlr_steps: int) -> list[dict[str, Any]]:
    """Build complete standard + high-LR stress + causal component disentanglement arm matrix."""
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


def _validate_resumed_receipt(
    rec: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    model_id: str,
    quantization: str,
    seed: int,
    base_revision: str,
    disable_thinking: bool,
) -> bool:
    """Fail closed unless a resumed receipt matches exact model/revision/seed/spec config."""
    return (
        rec.get("arm_name") == spec["name"]
        and rec.get("model_id") == model_id
        and rec.get("quantization") == quantization
        and rec.get("seed") == seed
        and rec.get("base_revision") == base_revision
        and bool(rec.get("disable_thinking")) == bool(disable_thinking)
        and isinstance(rec.get("runner_sha256"), str)
        and len(rec.get("runner_sha256", "")) == 64
        and rec.get("arm_spec") == dict(spec)
    )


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
        "elapsed_s": rec["total_arm_elapsed_s"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Causal Disentanglement & Multi-Seed RLVR + WONM v3 Ablation Runner")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quantization", choices=("bf16", "nf4"), required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("/root/fortress-lab/win_rtx3060_ablation/data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--std-lr", type=float, default=5e-5)
    ap.add_argument("--std-steps", type=int, default=30)
    ap.add_argument("--hlr-lr", type=float, default=2e-4)
    ap.add_argument("--hlr-steps", type=int, default=40)
    ap.add_argument("--max-seq-tokens", type=int, default=1536)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--he-max-new-tokens", type=int, default=512)
    ap.add_argument("--gsm-max-new-tokens", type=int, default=512)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="Skip arms with verified matching receipt JSON")
    ap.add_argument("--arms", nargs="+", required=True, help="Ordered list of arm names to execute")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = resolve_local_provenance(args.model_id)
    print(
        f"[SUITE] Model={args.model_id} ({args.quantization}) | rev={provenance['base_revision']} | "
        f"runner_sha256={provenance['runner_sha256'][:16]}... | seed={args.seed} | "
        f"GPU={torch.cuda.get_device_name(0)} | out={args.out_dir} | disable_thinking={args.disable_thinking}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    datasets = _load_real_datasets(
        args.data_dir,
        tok,
        max_seq_tokens=args.max_seq_tokens,
        disable_thinking=args.disable_thinking,
    )
    print(
        f"[SUITE] Datasets ready: SFT={len(datasets['sft'])}, DPO={len(datasets['dpo'])}, "
        f"HeldOut-OSS={len(datasets['heldout_oss'])} (0 overlap), HE={len(datasets['humaneval_rows'])}, "
        f"GSM8K={len(datasets['gsm8k_rows'])}, Cal={len(datasets['cal_prompts'])}",
        flush=True,
    )

    # Verified base reference DPO logprobs & probe logits cache (fail-closed metadata check!)
    ref_cache_path = args.out_dir / "base_ref_cache.npz"
    ref_meta_path = args.out_dir / "base_ref_cache_meta.json"
    expected_ref_meta = {
        "model_id": args.model_id,
        "quantization": args.quantization,
        "base_revision": provenance["base_revision"],
        "max_seq_tokens": args.max_seq_tokens,
        "disable_thinking": args.disable_thinking,
        "dpo_count": len(datasets["dpo"]),
        "dpo_task_ids": [d["task_id"] for d in datasets["dpo"]],
    }
    cache_valid = False
    if ref_cache_path.is_file() and ref_meta_path.is_file():
        try:
            saved_meta = json.loads(ref_meta_path.read_text(encoding="utf-8"))
            cache_valid = saved_meta == expected_ref_meta
        except Exception:
            cache_valid = False

    if cache_valid:
        npz = np.load(ref_cache_path)
        ref_dpo_logprobs = [(float(r[0]), float(r[1])) for r in npz["dpo_refs"]]
        base_probe_logits = npz["base_probe_logits"]
        print(f"[SUITE] Loaded verified base ref cache from {ref_cache_path}", flush=True)
    else:
        print("[SUITE] Computing frozen base DPO ref logprobs & probe logits...", flush=True)
        base_m, base_tok = load_base_model_and_tokenizer(args.model_id, quantization=args.quantization, local_files_only=True)
        dev = next(base_m.parameters()).device
        ref_dpo_logprobs = precompute_dpo_ref_logprobs(base_m, datasets["dpo"])
        base_probe_logits = _probe_last_token_logits(base_m, base_tok, dev)
        np.savez(
            ref_cache_path,
            dpo_refs=np.asarray(ref_dpo_logprobs, dtype=np.float64),
            base_probe_logits=base_probe_logits,
        )
        ref_meta_path.write_text(json.dumps(expected_ref_meta, indent=2), encoding="utf-8")
        del base_m
        gc.collect()
        torch.cuda.empty_cache()

    all_arms = {a["name"]: a for a in build_arm_matrix(args.std_lr, args.std_steps, args.hlr_lr, args.hlr_steps)}
    unknown = [name for name in args.arms if name not in all_arms]
    if unknown:
        raise ValueError(f"Unknown arm name(s): {unknown}. Valid: {sorted(all_arms)}")
    selected_specs = [all_arms[name] for name in args.arms]
    selected_names = {s["name"] for s in selected_specs}

    # Plan zero-extra-train chaining (e.g., arm4e chained onto arm4d when both requested & arm4d needs execution)
    chained_children_by_parent: dict[str, list[dict[str, Any]]] = {}
    consumed_as_chained: set[str] = set()
    for spec in selected_specs:
        parent = spec.get("chain_parent")
        if parent and parent in selected_names:
            parent_receipt_path = args.out_dir / f"{parent}_receipt.json"
            parent_already_done = False
            if args.resume and parent_receipt_path.is_file():
                try:
                    parent_already_done = _validate_resumed_receipt(
                        json.loads(parent_receipt_path.read_text(encoding="utf-8")),
                        spec=all_arms[parent],
                        model_id=args.model_id,
                        quantization=args.quantization,
                        seed=args.seed,
                        base_revision=provenance["base_revision"],
                        disable_thinking=args.disable_thinking,
                    )
                except Exception:
                    parent_already_done = False
            if not parent_already_done:
                chained_children_by_parent.setdefault(parent, []).append(spec)
                consumed_as_chained.add(spec["name"])

    receipts_by_name: dict[str, dict[str, Any]] = {}
    for spec in selected_specs:
        name = spec["name"]
        if name in consumed_as_chained:
            continue
        r_path = args.out_dir / f"{name}_receipt.json"
        resumed = False
        if args.resume and r_path.is_file():
            rec = json.loads(r_path.read_text(encoding="utf-8"))
            if _validate_resumed_receipt(
                rec,
                spec=spec,
                model_id=args.model_id,
                quantization=args.quantization,
                seed=args.seed,
                base_revision=provenance["base_revision"],
                disable_thinking=args.disable_thinking,
            ):
                print(f"[SUITE] Verified resume: loading existing {r_path}", flush=True)
                receipts_by_name[name] = rec
                resumed = True
            else:
                print(f"[SUITE] Resume validation mismatch for {r_path}; re-running cleanly.", flush=True)
        if not resumed:
            pending_chains: list[dict[str, Any]] = []
            for cspec in chained_children_by_parent.get(name, []):
                cr_path = args.out_dir / f"{cspec['name']}_receipt.json"
                if args.resume and cr_path.is_file():
                    crec = json.loads(cr_path.read_text(encoding="utf-8"))
                    if _validate_resumed_receipt(
                        crec,
                        spec=cspec,
                        model_id=args.model_id,
                        quantization=args.quantization,
                        seed=args.seed,
                        base_revision=provenance["base_revision"],
                        disable_thinking=args.disable_thinking,
                    ):
                        print(f"[SUITE] Verified resume for chained arm: {cr_path}", flush=True)
                        receipts_by_name[cspec["name"]] = crec
                        continue
                pending_chains.append(cspec)

            produced = run_arm(
                arm_spec=spec,
                chained_specs=pending_chains,
                model_id=args.model_id,
                quantization=args.quantization,
                provenance=provenance,
                datasets=datasets,
                ref_dpo_logprobs=ref_dpo_logprobs,
                base_probe_logits=base_probe_logits,
                out_dir=args.out_dir,
                eval_batch_size=args.eval_batch_size,
                he_max_new_tokens=args.he_max_new_tokens,
                gsm_max_new_tokens=args.gsm_max_new_tokens,
                max_seq_tokens=args.max_seq_tokens,
                disable_thinking=args.disable_thinking,
                seed=args.seed,
            )
            for rec in produced:
                receipts_by_name[rec["arm_name"]] = rec

    summary_rows = [_summary_row_from_receipt(receipts_by_name[s["name"]]) for s in selected_specs]
    summary_path = args.out_dir / "suite_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "quantization": args.quantization,
                "seed": args.seed,
                "runner_sha256": provenance["runner_sha256"],
                "base_revision": provenance["base_revision"],
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "arms": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[SUITE DONE] {args.model_id} ({args.quantization}) seed={args.seed} -> {summary_path}", flush=True)
    for row in summary_rows:
        print(
            f"  {row['arm']:32s} | HE={row['humaneval_passed']:3d}/164 ({row['humaneval_pct']:5.2f}%) | "
            f"GSM={row['gsm8k_passed']:3d}/100 ({row['gsm8k_pct']:5.1f}%) | "
            f"OSS53 NLL={row['oss53_micro_nll']:.4f} Acc={row['oss53_top1_acc_pct']:5.2f}% (+Acc={row['oss53_added_acc_pct']:5.2f}%) | "
            f"DPO_M={row['dpo7_reward_margin']:+7.2f} | VRAM={row['peak_vram_gib']:.2f}G",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
