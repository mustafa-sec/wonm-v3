#!/usr/bin/env python3
"""3-Round Sequential Continual-Learning Experiment (R1: Go -> R2: C/C++ -> R3: Python/JS).

Directly validates Lean 4 Theorem 1.3 (`multiRound_simultaneous_subspace_preservation`)
against sequential baselines under 3 disjoint domain-shift rounds (30 steps/round = 90
cumulative optimizer steps at lr=2e-4, grad_accum=4, identical seed & LoRA architecture):

  - Round 1 (`R1_go`):    21 Go verified SFT trajectories + 7 Go DPO preference pairs
  - Round 2 (`R2_ccpp`):  11 C/C++ verified SFT trajectories
  - Round 3 (`R3_pyjs`):   8 Python/JS verified SFT trajectories

Arms:
  1. `seq_wonm_v3`      Incremental WONM v3: exact nested orthonormal bases
                        Q^(1)=Q_cal, Q^(2)=orth([Q_cal, Q_1]), Q^(3)=orth([Q_cal, Q_1, Q_2])
                        + cumulative diagonal Fisher (damping=0.25, lambda=0.05), scale=1.0,
                        unclamped, exact post-AdamW displacement projection.
  2. `seq_ewc_strong`   Sequential Online EWC 10x (cumulative Fisher, damping=0.25, lambda=0.50,
                        ZERO orthogonal projection) — tests single-round EWC challenger across rounds.
  3. `seq_naive`        Sequential Naive AdamW (ZERO protection).
  4. `seq_ortho_only`   Sequential Pure Orthogonal Projection (exact nested Q^(t) WITHOUT Fisher
                        damping or anchor) — unbundles subspace geometry from spectral control.
  5. `seq_ewc_matched`  Sequential Online EWC matched (cumulative Fisher, damping=0.25, lambda=0.05,
                        ZERO orthogonal projection).

After EVERY round (R1, R2, R3), measures:
  - HumanEval-164 pass@1 (full trajectory R0 -> R1 -> R2 -> R3)
  - GSM8K-100 pass@1 (at R3 cumulative, or all rounds if --gsm-every-round)
  - Held-out OSS-53 micro/macro NLL & top-1 accuracy, sliced by language:
    `OSS-Go-24` (R1 held-out retention), `OSS-PyJS-24` (R3 held-out), `OSS-Other-5`
  - Paired DPO-7 mean token logprob margin & win count (R1 skill retention across R2 & R3!)
  - Exact FP64 simultaneous subspace leak:
    * Q_cal cumulative leak ||(W_t - W_0) Q_cal|| / ||W_t - W_0||
    * Q_1 backward drift   ||(W_t - W_1) Q_1||   / ||W_t - W_1||  (at R2, R3)
    * Q_2 backward drift   ||(W_3 - W_2) Q_2||   / ||W_3 - W_2||  (at R3)

Imports locked evaluators and loaders from `run_causal_multiseed_ablation.py` without
modifying any frozen runner.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig as PeftLoraConfig, get_peft_model
from transformers import AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import run_causal_multiseed_ablation as rcma  # noqa: E402
from lever_b.train_rlvr_recipe import (  # noqa: E402
    WONMv3GradientProjector,
    assert_finite_gradients,
    assert_finite_tensor,
    assert_finite_trainable_weights,
    build_spark_optimizer,
    calibrate_wonm_v3_on_torch_model,
    consolidate_wonm_v3,
    select_lora_target_module_names,
    snapshot_trainable_anchors,
    verify_peft_lora_and_router_freeze,
)


def _lang_from_task_id(task_id: str) -> str:
    tid = str(task_id)
    if "oss_go_" in tid:
        return "go"
    if "oss_c_cpp_" in tid:
        return "c_cpp"
    if "oss_python_" in tid:
        return "python"
    if "oss_javascript_" in tid:
        return "javascript"
    if "oss_php_" in tid:
        return "php"
    return "other"


def merge_orthonormal_bases(
    q_prev: np.ndarray,
    q_new: np.ndarray,
    *,
    max_total_cols: int,
    sv_tol: float = 1e-7,
) -> tuple[np.ndarray, float, float, float]:
    """Build exact nested orthonormal basis Q_merged = orth([Q_prev, Q_new]) with span(Q_prev) ⊆ span(Q_merged).

    Returns (q_merged, ortho_err, prev_inclusion_err, new_inclusion_err).
    Uses two-pass modified Gram-Schmidt + thin SVD so ||Q^T Q - I||_F < 1e-12 and
    ||(I - Q Q^T) Q_prev||_F < 1e-12 strictly satisfy Lean 4 Theorem 1.3 (`SubspaceIncluded`).
    """
    q_prev_f = np.asarray(q_prev, dtype=np.float64)
    q_new_f = np.asarray(q_new, dtype=np.float64)
    if q_prev_f.ndim != 2 or q_new_f.ndim != 2 or q_prev_f.shape[0] != q_new_f.shape[0]:
        raise ValueError(f"Basis shape mismatch: prev={q_prev_f.shape}, new={q_new_f.shape}")

    d, k_prev = q_prev_f.shape
    budget = max(0, min(int(max_total_cols), d) - k_prev)
    if budget == 0 or q_new_f.shape[1] == 0:
        q_merged = q_prev_f.copy()
    else:
        # Two-pass orthogonalization of q_new against q_prev
        rem = q_new_f - q_prev_f @ (q_prev_f.T @ q_new_f)
        rem = rem - q_prev_f @ (q_prev_f.T @ rem)
        u, s, _ = np.linalg.svd(rem, full_matrices=False)
        keep = int(np.sum(s > sv_tol))
        n_add = min(keep, budget)
        if n_add > 0:
            q_add = u[:, :n_add]
            # Re-orthogonalize q_add against q_prev and re-orthonormalize via QR
            q_add = q_add - q_prev_f @ (q_prev_f.T @ q_add)
            q_add, _ = np.linalg.qr(q_add, mode="reduced")
            q_add = q_add - q_prev_f @ (q_prev_f.T @ q_add)
            q_add, _ = np.linalg.qr(q_add, mode="reduced")
            q_merged = np.hstack([q_prev_f, q_add])
        else:
            q_merged = q_prev_f.copy()

    k_m = q_merged.shape[1]
    ortho_err = float(np.linalg.norm(q_merged.T @ q_merged - np.eye(k_m))) if k_m > 0 else 0.0
    prev_inc = float(np.linalg.norm(q_prev_f - q_merged @ (q_merged.T @ q_prev_f))) if k_prev > 0 else 0.0
    new_inc = float(np.linalg.norm(q_new_f - q_merged @ (q_merged.T @ q_new_f))) if q_new_f.shape[1] > 0 else 0.0
    return q_merged, ortho_err, prev_inc, new_inc


def _build_round_splits(data_dir: Path, datasets: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Partition the 40 SFT trajectories into 3 strictly disjoint language rounds + replay calibration prompts."""
    raw_sft_rows = [
        json.loads(line)
        for line in (data_dir / "verified_sft.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in raw_sft_rows:
        raw_by_key[(str(row["task_id"]), str(row.get("patch_sha256", "")))] = row

    r1_sft, r2_sft, r3_sft = [], [], []
    for ex in datasets["sft"]:
        lg = _lang_from_task_id(ex["task_id"])
        if lg == "go":
            r1_sft.append(ex)
        elif lg == "c_cpp":
            r2_sft.append(ex)
        else:
            r3_sft.append(ex)

    assert len(r1_sft) == 21, f"Expected 21 Go SFT rows, got {len(r1_sft)}"
    assert len(r2_sft) == 11, f"Expected 11 C/C++ SFT rows, got {len(r2_sft)}"
    assert len(r3_sft) == 8, f"Expected 8 Python/JS SFT rows, got {len(r3_sft)}"
    assert all(_lang_from_task_id(d["task_id"]) == "go" for d in datasets["dpo"]), "Expected all DPO pairs in Go!"

    def _make_replay_prompts(sft_subset: Sequence[Mapping[str, Any]], max_prompts: int = 8) -> list[str]:
        prompts: list[str] = []
        seen_tids: set[str] = set()
        for ex in sft_subset:
            tid = str(ex["task_id"])
            if tid in seen_tids:
                continue
            seen_tids.add(tid)
            raw = raw_by_key.get((tid, str(ex.get("patch_sha256", ""))))
            if raw is None:
                continue
            diff_txt = rcma._extract_last_diff_block(str(raw["response"]))
            u_prompt = rcma._format_security_user_prompt(str(raw["prompt"]))
            prompts.append(f"{u_prompt}\n\nVerified Patch:\n```diff\n{diff_txt}\n```")
            if len(prompts) >= max_prompts:
                break
        assert len(prompts) >= 4, f"Too few replay calibration prompts: {len(prompts)}"
        return prompts

    return [
        {
            "round_idx": 1,
            "name": "R1_go",
            "domain": "Go security repair (21 SFT + 7 DPO)",
            "sft": r1_sft,
            "dpo_indices": list(range(len(datasets["dpo"]))),
            "replay_cal_prompts": _make_replay_prompts(r1_sft, max_prompts=8),
        },
        {
            "round_idx": 2,
            "name": "R2_ccpp",
            "domain": "C/C++ systems security repair (11 SFT)",
            "sft": r2_sft,
            "dpo_indices": [],
            "replay_cal_prompts": _make_replay_prompts(r2_sft, max_prompts=7),
        },
        {
            "round_idx": 3,
            "name": "R3_pyjs",
            "domain": "Python & JavaScript security repair (8 SFT)",
            "sft": r3_sft,
            "dpo_indices": [],
            "replay_cal_prompts": _make_replay_prompts(r3_sft, max_prompts=5),
        },
    ]


def _slice_oss53_by_domain(oss_eval: Mapping[str, Any]) -> dict[str, Any]:
    """Slice OSS-53 held-out NLL & top-1 acc by domain group (Go-24, PyJS-24, Other-5)."""
    groups = {
        "oss_go_24": {"go"},
        "oss_pyjs_24": {"python", "javascript"},
        "oss_other_5": {"c_cpp", "php"},
    }
    out: dict[str, Any] = {}
    items = oss_eval.get("per_item", [])
    for gname, langs in groups.items():
        sub = [x for x in items if str(x.get("language", "")) in langs]
        if not sub:
            continue
        toks = sum(int(x["n_tokens"]) for x in sub)
        micro_nll = sum(float(x["nll"]) * int(x["n_tokens"]) for x in sub) / max(1, toks)
        micro_acc = 100.0 * sum(float(x["top1_acc"]) * int(x["n_tokens"]) for x in sub) / max(1, toks)
        macro_nll = float(np.mean([float(x["nll"]) for x in sub]))
        out[gname] = {
            "n_tasks": len(sub),
            "total_tokens": toks,
            "micro_nll": round(micro_nll, 6),
            "macro_nll": round(macro_nll, 6),
            "micro_top1_acc_pct": round(micro_acc, 4),
        }
    return out


def _measure_leak_against_basis_map(
    model: Any,
    basis_map: Mapping[str, tuple[np.ndarray, str]],
    anchors: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Measure exact FP64 protected-subspace leak of (W_cur - anchor) onto an arbitrary basis map."""
    all_rel: list[float] = []
    all_scale: list[float] = []
    a_rel: list[float] = []
    b_rel: list[float] = []
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        if name not in basis_map or name not in anchors:
            continue
        basis, mode = basis_map[name]
        if basis.shape[1] == 0:
            continue
        w_cur = param.detach().to("cpu", dtype=torch.float64).numpy()
        anchor = anchors[name]
        delta = w_cur - anchor
        disp_norm = float(np.linalg.norm(delta))
        anchor_norm = float(np.linalg.norm(anchor))
        if disp_norm <= 1e-12:
            continue
        abs_r, rel_r = rcma._measure_protected_residual(delta, basis, mode, name)
        scale_r = abs_r / max(anchor_norm, disp_norm, 1e-12)
        all_rel.append(rel_r)
        all_scale.append(scale_r)
        if "lora_A" in name:
            a_rel.append(rel_r)
        elif "lora_B" in name:
            b_rel.append(rel_r)
    return {
        "max_rel_leak": float(max(all_rel)) if all_rel else 0.0,
        "mean_rel_leak": float(sum(all_rel) / len(all_rel)) if all_rel else 0.0,
        "max_scale_norm_leak": float(max(all_scale)) if all_scale else 0.0,
        "lora_a_max_rel_leak": float(max(a_rel)) if a_rel else 0.0,
        "lora_b_max_rel_leak": float(max(b_rel)) if b_rel else 0.0,
    }


def _extract_basis_and_fisher(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    rank_ratio: float,
    provenance_tag: str,
) -> tuple[dict[str, tuple[np.ndarray, str]], dict[str, np.ndarray], dict[str, Any]]:
    """Run read-only WONM calibration (preserving RNG & weights) to extract orthonormal basis + unit-mean Fisher."""
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    th_rng = torch.get_rng_state()
    cu_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    t0 = time.time()
    model.config.use_cache = False
    tmp_proj = WONMv3GradientProjector(
        rank_ratio=rank_ratio,
        fisher_damping=0.25,
        fisher_anchor_lambda=0.05,
        defer_anchor_to_step=True,
    )
    cal_report = calibrate_wonm_v3_on_torch_model(
        model=model,
        tokenizer=tokenizer,
        projector=tmp_proj,
        calibration_prompts=prompts,
        max_length=256,
        max_act_tokens_per_prompt=16,
        calibration_provenance=provenance_tag,
    )
    cal_report.pop("anchors", None)

    basis_map: dict[str, tuple[np.ndarray, str]] = {}
    fisher_norm_map: dict[str, np.ndarray] = {}
    for pname, spec in tmp_proj._specs.items():
        basis_map[pname] = (spec.basis.copy(), spec.mode)
        if spec.f_norm is not None:
            fisher_norm_map[pname] = spec.f_norm.copy()
        else:
            fisher_norm_map[pname] = np.ones_like(spec.anchor_weight, dtype=np.float64)

    random.setstate(py_rng)
    np.random.set_state(np_rng)
    torch.set_rng_state(th_rng)
    if cu_rng is not None:
        torch.cuda.set_rng_state_all(cu_rng)

    meta = {
        "duration_s": round(time.time() - t0, 2),
        "calibrated_params": int(cal_report["calibrated_parameter_count"]),
        "min_effective_rank": int(cal_report["min_effective_rank"]),
        "mean_effective_rank": round(float(cal_report["mean_effective_rank"]), 2),
        "max_effective_rank": int(cal_report["max_effective_rank"]),
        "rank_ratio": rank_ratio,
        "provenance": provenance_tag,
    }
    return basis_map, fisher_norm_map, meta


def build_sequential_arm_matrix(steps_per_round: int, lr: float) -> list[dict[str, Any]]:
    return [
        {
            "name": "seq_wonm_v3",
            "method_family": "sequential_wonm_v3_nested_ortho_fisher",
            "steps_per_round": steps_per_round,
            "lr": lr,
            "grad_accum": 4,
            "use_wonm": True,
            "ewc_only": False,
            "fisher_damping": 0.25,
            "fisher_anchor_lambda": 0.05,
            "cal_rank_ratio": 0.25,
            "round_rank_ratio": 0.125,
            "max_total_rank_ratio": 0.50,
            "consolidation_scale": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "seq_ewc_strong",
            "method_family": "sequential_online_ewc_10x",
            "steps_per_round": steps_per_round,
            "lr": lr,
            "grad_accum": 4,
            "use_wonm": False,
            "ewc_only": True,
            "fisher_damping": 0.25,
            "fisher_anchor_lambda": 0.50,
            "cal_rank_ratio": 0.25,
            "round_rank_ratio": 0.125,
            "max_total_rank_ratio": 0.50,
            "consolidation_scale": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "seq_naive",
            "method_family": "sequential_naive_adamw",
            "steps_per_round": steps_per_round,
            "lr": lr,
            "grad_accum": 4,
            "use_wonm": False,
            "ewc_only": False,
            "fisher_damping": 0.0,
            "fisher_anchor_lambda": 0.0,
            "cal_rank_ratio": 0.25,
            "round_rank_ratio": 0.125,
            "max_total_rank_ratio": 0.50,
            "consolidation_scale": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "seq_ortho_only",
            "method_family": "sequential_pure_nested_ortho_no_fisher",
            "steps_per_round": steps_per_round,
            "lr": lr,
            "grad_accum": 4,
            "use_wonm": True,
            "ewc_only": False,
            "fisher_damping": 0.0,
            "fisher_anchor_lambda": 0.0,
            "cal_rank_ratio": 0.25,
            "round_rank_ratio": 0.125,
            "max_total_rank_ratio": 0.50,
            "consolidation_scale": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "seq_ewc_matched",
            "method_family": "sequential_online_ewc_matched",
            "steps_per_round": steps_per_round,
            "lr": lr,
            "grad_accum": 4,
            "use_wonm": False,
            "ewc_only": True,
            "fisher_damping": 0.25,
            "fisher_anchor_lambda": 0.05,
            "cal_rank_ratio": 0.25,
            "round_rank_ratio": 0.125,
            "max_total_rank_ratio": 0.50,
            "consolidation_scale": 1.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
    ]


def run_sequential_arm(
    *,
    arm_spec: Mapping[str, Any],
    model_id: str,
    quantization: str,
    provenance: Mapping[str, Any],
    datasets: Mapping[str, Any],
    round_splits: Sequence[Mapping[str, Any]],
    ref_dpo_logprobs: Sequence[tuple[float, float]],
    base_probe_logits: np.ndarray,
    out_dir: Path,
    eval_batch_size: int,
    he_max_new_tokens: int,
    gsm_max_new_tokens: int,
    max_seq_tokens: int,
    disable_thinking: bool,
    seed: int,
    gsm_every_round: bool,
) -> dict[str, Any]:
    arm_name = str(arm_spec["name"])
    steps_per_round = int(arm_spec["steps_per_round"])
    lr = float(arm_spec["lr"])
    grad_accum = int(arm_spec["grad_accum"])
    use_wonm = bool(arm_spec["use_wonm"])
    ewc_only = bool(arm_spec["ewc_only"])
    f_damp = float(arm_spec["fisher_damping"])
    f_lam = float(arm_spec["fisher_anchor_lambda"])
    cal_rr = float(arm_spec["cal_rank_ratio"])
    rnd_rr = float(arm_spec["round_rank_ratio"])
    max_rr = float(arm_spec["max_total_rank_ratio"])
    dpo_beta = float(arm_spec["dpo_beta"])
    dpo_kl_scale = float(arm_spec["dpo_kl_scale"])

    gpu_start = rcma._query_gpu_telemetry()
    print(
        f"\n{'='*90}\n[SEQ3 ARM] {arm_name} ({arm_spec['method_family']}) | model={model_id} ({quantization}) "
        f"| 3 rounds x {steps_per_round} steps = {3*steps_per_round} steps | lr={lr:.1e} "
        f"| wonm={use_wonm} ewc={ewc_only} damp={f_damp} lam={f_lam} seed={seed} "
        f"| gpu_temp={gpu_start.get('temp_c', 'n/a')}C\n{'='*90}",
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
    model, tokenizer = rcma.load_base_model_and_tokenizer(model_id, quantization=quantization, local_files_only=True)
    device = next(model.parameters()).device

    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = select_lora_target_module_names(
        model,
        rcma.TARGET_SUFFIXES,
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
    init_norms = rcma._summarize_lora_ab_norms(model)
    assert init_norms["lora_B"]["max"] == 0.0

    # Round 0 snapshot (W_0) & Base calibration subspace Q_cal + Fisher F_cal
    w0_anchors = snapshot_trainable_anchors(model)
    q_cal_map, f_cal_map, cal_meta = _extract_basis_and_fisher(
        model,
        tokenizer,
        datasets["cal_prompts"],
        rank_ratio=cal_rr,
        provenance_tag="R0_gsm8k_train_8_plus_python_coding_8_zero_leak",
    )
    print(
        f"[{arm_name}] R0 base calibration Q_cal extracted in {cal_meta['duration_s']}s | "
        f"params={cal_meta['calibrated_params']} mean_rank={cal_meta['mean_effective_rank']}",
        flush=True,
    )

    # Incremental state across rounds
    merged_basis_map: dict[str, tuple[np.ndarray, str]] = {
        k: (v[0].copy(), v[1]) for k, v in q_cal_map.items()
    }
    cum_fisher_map: dict[str, np.ndarray] = {k: v.copy() for k, v in f_cal_map.items()}
    prior_round_bases: dict[int, dict[str, tuple[np.ndarray, str]]] = {}
    round_anchors: dict[int, dict[str, np.ndarray]] = {0: w0_anchors}
    round_reports: list[dict[str, Any]] = []

    for rspec in round_splits:
        r_idx = int(rspec["round_idx"])
        r_name = str(rspec["name"])
        t_r0 = time.time()
        print(f"\n--- [{arm_name}] Starting {r_name}: {rspec['domain']} ---", flush=True)

        # Snapshot round start anchor W_{r-1}
        cur_anchors = snapshot_trainable_anchors(model)
        if r_idx - 1 not in round_anchors:
            round_anchors[r_idx - 1] = cur_anchors

        projector: WONMv3GradientProjector | None = None
        ewc_fisher_tensors: dict[str, torch.Tensor] = {}
        ewc_anchor_tensors: dict[str, torch.Tensor] = {}
        ewc_hook_handles: list[Any] = []
        ewc_hook_calls = 0
        ewc_anchor_steps = 0

        if use_wonm:
            projector = WONMv3GradientProjector(
                rank_ratio=max_rr,
                fisher_damping=f_damp,
                fisher_anchor_lambda=f_lam,
                defer_anchor_to_step=True,
            )
            for pname, anchor_w in cur_anchors.items():
                basis, mode = merged_basis_map[pname]
                projector.register_subspace(
                    pname,
                    basis=basis,
                    mode=mode,
                    fisher_diag=cum_fisher_map[pname],
                    anchor_weight=anchor_w,
                )
            hooks_attached = projector.attach_hooks(model)
            assert hooks_attached == len(cur_anchors)
        elif ewc_only:
            for pname, param in model.named_parameters():
                if not getattr(param, "requires_grad", False) or pname not in cum_fisher_map:
                    continue
                f_arr = cum_fisher_map[pname]
                f_norm = f_arr / (float(np.mean(f_arr)) + 1e-8)
                f_t = torch.from_numpy(np.ascontiguousarray(f_norm)).to(device=param.device, dtype=torch.float32)
                ewc_fisher_tensors[pname] = f_t
                ewc_anchor_tensors[pname] = torch.from_numpy(np.ascontiguousarray(cur_anchors[pname])).to(
                    device=param.device, dtype=torch.float32
                )
                if f_damp > 0.0:
                    def _make_damp_hook(ft: torch.Tensor, damp: float):
                        def _hook(grad: torch.Tensor) -> torch.Tensor:
                            nonlocal ewc_hook_calls
                            ewc_hook_calls += 1
                            return (grad.float() / (1.0 + damp * ft)).to(dtype=grad.dtype)
                        return _hook
                    ewc_hook_handles.append(param.register_hook(_make_damp_hook(f_t, f_damp)))

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer, opt_info = build_spark_optimizer(
            trainable_params,
            lr=lr,
            weight_decay=0.01,
            optimizer_type="paged_adamw_8bit",
            cuda_available=True,
        )

        # Deterministic per-round schedule
        sft_items = [("sft", ex) for ex in rspec["sft"]]
        dpo_items = [("dpo", idx) for idx in rspec["dpo_indices"]]
        schedule: list[tuple[str, Any]] = []
        ep_i = 0
        while len(schedule) < steps_per_round * grad_accum:
            pool = list(sft_items) + list(dpo_items)
            rng_ep = random.Random(seed + 10000 * r_idx + 1000 * ep_i)
            rng_ep.shuffle(pool)
            schedule.extend(pool)
            ep_i += 1
        schedule = schedule[: steps_per_round * grad_accum]

        model.train()
        model.config.use_cache = False
        t_tr = time.time()
        sft_losses: list[float] = []
        dpo_losses: list[float] = []

        for step_idx in range(1, steps_per_round + 1):
            window = schedule[(step_idx - 1) * grad_accum : step_idx * grad_accum]
            w_len = float(len(window))
            optimizer.zero_grad(set_to_none=True)
            step_sft_v: list[float] = []
            step_dpo_v: list[float] = []

            for kind, payload in window:
                if kind == "sft":
                    s_ids = torch.tensor([payload["input_ids"]], dtype=torch.long, device=device)
                    s_msk = torch.tensor([payload["assistant_mask"]], dtype=torch.long, device=device)
                    _, mean_lp, _ = rcma._chunked_masked_logprob(model, s_ids, s_msk, chunk_size=128)
                    loss = -mean_lp
                    assert_finite_tensor(loss, f"{arm_name}_{r_name}_step{step_idx}_sft")
                    (loss / w_len).backward()
                    lv = float(loss.detach().item())
                    sft_losses.append(lv)
                    step_sft_v.append(lv)
                else:
                    dp = datasets["dpo"][payload]
                    ref_c, ref_r = ref_dpo_logprobs[payload]
                    c_ids = torch.tensor([dp["chosen"]["input_ids"]], dtype=torch.long, device=device)
                    c_msk = torch.tensor([dp["chosen"]["assistant_mask"]], dtype=torch.long, device=device)
                    r_ids = torch.tensor([dp["rejected"]["input_ids"]], dtype=torch.long, device=device)
                    r_msk = torch.tensor([dp["rejected"]["assistant_mask"]], dtype=torch.long, device=device)
                    pi_c, _, _ = rcma._chunked_masked_logprob(model, c_ids, c_msk, chunk_size=128)
                    pi_r, _, _ = rcma._chunked_masked_logprob(model, r_ids, r_msk, chunk_size=128)
                    margin = dpo_kl_scale * ((pi_c - ref_c) - (pi_r - ref_r))
                    l_dpo = -F.logsigmoid(margin)
                    loss = dpo_beta * l_dpo
                    assert_finite_tensor(loss, f"{arm_name}_{r_name}_step{step_idx}_dpo")
                    (loss / w_len).backward()
                    dlv = float(l_dpo.detach().item())
                    dpo_losses.append(dlv)
                    step_dpo_v.append(dlv)

            if use_wonm and projector is not None:
                projector.apply_anchor_before_step(model)
            elif ewc_only and f_lam > 0.0:
                with torch.no_grad():
                    for pname, param in model.named_parameters():
                        if param.grad is not None and pname in ewc_fisher_tensors:
                            delta = param.detach().float() - ewc_anchor_tensors[pname]
                            param.grad.add_((f_lam * ewc_fisher_tensors[pname] * delta).to(dtype=param.grad.dtype))
                ewc_anchor_steps += 1

            assert_finite_gradients(model.named_parameters())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
            assert math.isfinite(grad_norm)
            optimizer.step()

            if use_wonm and projector is not None:
                projector.project_post_step_displacement(model, anchors=cur_anchors)

            assert_finite_trainable_weights(model, f"{arm_name}_{r_name}_step{step_idx}")
            optimizer.zero_grad(set_to_none=True)

            if step_idx == 1 or step_idx % 10 == 0 or step_idx == steps_per_round:
                s_str = f"{np.mean(step_sft_v):.4f}" if step_sft_v else "n/a"
                d_str = f"{np.mean(step_dpo_v):.4f}" if step_dpo_v else "n/a"
                vram_g = torch.cuda.max_memory_allocated() / float(1024**3)
                print(
                    f"[{arm_name}][{r_name}] step {step_idx:2d}/{steps_per_round} | "
                    f"sft={s_str} dpo={d_str} | gnorm={grad_norm:.3f} | peak_vram={vram_g:.2f} GiB",
                    flush=True,
                )

        train_elapsed = round(time.time() - t_tr, 2)
        for h in ewc_hook_handles:
            h.remove()
        ewc_hook_handles.clear()
        ewc_fisher_tensors.clear()
        ewc_anchor_tensors.clear()
        if projector is not None:
            projector.remove_hooks()
            consolidate_wonm_v3(
                model,
                cur_anchors,
                max_frobenius_drift=1e9,
                ema_merge_alpha=1.0,
                max_abs_lora_b_norm=1e9,
                zero_anchor_eps=1e-6,
                projector=projector,
                output_probe_fn=None,
            )
            del projector
        del optimizer
        gc.collect()
        torch.cuda.empty_cache()

        # Snapshot post-round weights W_r
        w_r_anchors = snapshot_trainable_anchors(model)
        round_anchors[r_idx] = w_r_anchors
        norms_r = rcma._summarize_lora_ab_norms(model)

        # Simultaneous subspace preservation audit (Lean 4 Theorem 1.3!)
        leak_q_cal = _measure_leak_against_basis_map(model, q_cal_map, round_anchors[0])
        leak_prior: dict[str, Any] = {}
        for prev_r, prev_basis in prior_round_bases.items():
            leak_prior[f"Q_R{prev_r}_from_W{prev_r}"] = _measure_leak_against_basis_map(
                model, prev_basis, round_anchors[prev_r]
            )

        # Evaluate OSS-53 (with domain slices), DPO-7, probe shift, HumanEval-164, and GSM8K-100 (at R3 or all rounds)
        probe_logits = rcma._probe_last_token_logits(model, tokenizer, device)
        probe_shift = rcma.compare_adapter_outputs(base_probe_logits, probe_logits)
        oss53 = rcma.evaluate_heldout_security_patches(
            model, tokenizer, datasets["heldout_oss"], max_seq_tokens=max_seq_tokens, disable_thinking=disable_thinking
        )
        oss_slices = _slice_oss53_by_domain(oss53)
        dpo7 = rcma.evaluate_dpo_preference_margin(model, datasets["dpo"], ref_dpo_logprobs)
        he164 = rcma.evaluate_humaneval_164(
            model,
            tokenizer,
            datasets["humaneval_rows"],
            batch_size=eval_batch_size,
            max_new_tokens=he_max_new_tokens,
            disable_thinking=disable_thinking,
        )
        gsm100 = None
        if gsm_every_round or r_idx == len(round_splits):
            gsm100 = rcma.evaluate_gsm8k_100(
                model,
                tokenizer,
                datasets["gsm8k_rows"],
                batch_size=eval_batch_size,
                max_new_tokens=gsm_max_new_tokens,
                disable_thinking=disable_thinking,
            )

        # Extract Round-r protected subspace Q_r + Fisher F_r and merge into Q^(r+1) for future rounds!
        merge_audit: dict[str, Any] = {}
        if r_idx < len(round_splits):
            q_r_map, f_r_map, r_cal_meta = _extract_basis_and_fisher(
                model,
                tokenizer,
                rspec["replay_cal_prompts"],
                rank_ratio=rnd_rr,
                provenance_tag=f"{r_name}_replay_zero_heldout_leak",
            )
            prior_round_bases[r_idx] = q_r_map
            max_ortho_err = 0.0
            max_prev_inc = 0.0
            max_new_inc = 0.0
            merged_ranks: list[int] = []
            for pname in list(merged_basis_map.keys()):
                q_prev, mode = merged_basis_map[pname]
                q_new, _ = q_r_map[pname]
                d_dim = q_prev.shape[0]
                max_cols = max(q_prev.shape[1], int(math.floor(max_rr * d_dim)))
                q_m, o_err, p_inc, n_inc = merge_orthonormal_bases(q_prev, q_new, max_total_cols=max_cols)
                merged_basis_map[pname] = (q_m, mode)
                cum_fisher_map[pname] = cum_fisher_map[pname] + f_r_map[pname]
                max_ortho_err = max(max_ortho_err, o_err)
                max_prev_inc = max(max_prev_inc, p_inc)
                max_new_inc = max(max_new_inc, n_inc)
                merged_ranks.append(int(q_m.shape[1]))
            assert max_ortho_err < 1e-5, f"Merged basis orthogonality error too high: {max_ortho_err}"
            assert max_prev_inc < 1e-5, f"SubspaceIncluded(Q_prev, Q_merged) violated: {max_prev_inc}"
            merge_audit = {
                "round_cal": r_cal_meta,
                "max_merged_ortho_err": max_ortho_err,
                "max_prev_inclusion_err": max_prev_inc,
                "max_new_inclusion_err": max_new_inc,
                "merged_min_rank": min(merged_ranks),
                "merged_mean_rank": round(float(np.mean(merged_ranks)), 2),
                "merged_max_rank": max(merged_ranks),
            }
            print(
                f"[{arm_name}][{r_name}] Merged Q^{r_idx+1} | ortho_err={max_ortho_err:.2e} "
                f"prev_inc={max_prev_inc:.2e} new_inc={max_new_inc:.2e} "
                f"ranks=[{min(merged_ranks)}..{max(merged_ranks)}]",
                flush=True,
            )

        # Strip heavy per-item code completions from per-round summary (keep per-item pass booleans for McNemar!)
        he_compact = {k: v for k, v in he164.items() if k != "per_item"}
        he_compact["passed_task_ids"] = [t["task_id"] for t in he164.get("per_item", []) if t.get("passed")]
        gsm_compact = None
        if gsm100 is not None:
            gsm_compact = {k: v for k, v in gsm100.items() if k != "per_item"}
            gsm_compact["passed_indices"] = [int(t["idx"]) for t in gsm100.get("per_item", []) if t.get("passed")]
        oss_compact = {k: v for k, v in oss53.items() if k != "per_item"}

        r_rep = {
            "round_idx": r_idx,
            "round_name": r_name,
            "domain": rspec["domain"],
            "cumulative_steps": r_idx * steps_per_round,
            "train_elapsed_s": train_elapsed,
            "round_total_elapsed_s": round(time.time() - t_r0, 2),
            "sft_loss_first4": round(float(np.mean(sft_losses[:4])), 5) if sft_losses else None,
            "sft_loss_last4": round(float(np.mean(sft_losses[-4:])), 5) if sft_losses else None,
            "dpo_loss_mean": round(float(np.mean(dpo_losses)), 5) if dpo_losses else None,
            "lora_ab_norms": norms_r,
            "leak_Q_cal_from_W0": leak_q_cal,
            "leak_prior_rounds": leak_prior,
            "merge_audit": merge_audit,
            "probe_shift_vs_base": probe_shift,
            "eval_heldout_oss_53": oss_compact,
            "eval_oss_domain_slices": oss_slices,
            "eval_dpo_7": {k: v for k, v in dpo7.items() if k != "per_pair"},
            "eval_humaneval_164": he_compact,
            "eval_gsm8k_100": gsm_compact,
        }
        round_reports.append(r_rep)

        gsm_str = f"GSM={gsm100['passed']}/100 ({gsm100['pct']:.1f}%)" if gsm100 is not None else "GSM=deferred"
        prior_leak_str = " ".join(f"{k}={v['max_rel_leak']:.2e}" for k, v in leak_prior.items())
        print(
            f"[DONE {arm_name}][{r_name}] HE={he164['passed']}/164 ({he164['pct']:.2f}%) | {gsm_str} | "
            f"OSS53={oss53['micro_nll']:.4f} (Go24={oss_slices['oss_go_24']['micro_nll']:.4f}, "
            f"PyJS24={oss_slices['oss_pyjs_24']['micro_nll']:.4f}) | "
            f"DPO={dpo7['mean_tok_logprob_margin']:+.4f} ({dpo7['mean_logprob_win_count']}/7) | "
            f"||B||={norms_r['lora_B']['total']:.2f} | Q_cal_leak={leak_q_cal['max_rel_leak']:.2e} {prior_leak_str}",
            flush=True,
        )

        # Save incremental checkpoint receipt after EVERY round (crash-safe & live-readable!)
        partial = {
            "suite": "sequential_3round_continual_learning",
            "arm_name": arm_name,
            "completed_rounds": r_idx,
            "total_rounds": len(round_splits),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": model_id,
            "quantization": quantization,
            "seed": seed,
            "base_revision": provenance["base_revision"],
            "runner_sha256": provenance["runner_sha256"],
            "arm_spec": dict(arm_spec),
            "peft_audit": peft_audit,
            "r0_cal_meta": cal_meta,
            "rounds": round_reports,
        }
        (out_dir / f"{arm_name}_partial.json").write_text(json.dumps(partial, indent=2), encoding="utf-8")

    total_elapsed = round(time.time() - t_arm0, 2)
    final_receipt = {
        "suite": "sequential_3round_continual_learning",
        "arm_name": arm_name,
        "completed_rounds": len(round_splits),
        "total_rounds": len(round_splits),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_arm_elapsed_s": total_elapsed,
        "model_id": model_id,
        "quantization": quantization,
        "seed": seed,
        "disable_thinking": disable_thinking,
        "base_revision": provenance["base_revision"],
        "runner_sha256": provenance["runner_sha256"],
        "provenance": dict(provenance),
        "arm_spec": dict(arm_spec),
        "peft_audit": peft_audit,
        "r0_cal_meta": cal_meta,
        "rounds": round_reports,
        "gpu_start": gpu_start,
        "gpu_end": rcma._query_gpu_telemetry(),
        "cuda_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / float(1024**3), 4),
    }
    rec_path = out_dir / f"{arm_name}_receipt.json"
    rec_path.write_text(json.dumps(final_receipt, indent=2), encoding="utf-8")
    partial_path = out_dir / f"{arm_name}_partial.json"
    if partial_path.exists():
        partial_path.unlink()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return final_receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="3-Round Sequential Continual-Learning Experiment (Lean 4 Theorem 1.3)")
    ap.add_argument("--model-id", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B")
    ap.add_argument("--quantization", choices=("bf16", "nf4"), default="nf4")
    ap.add_argument("--data-dir", type=Path, default=Path("/root/fortress-lab/win_rtx3060_ablation/data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-cache-dir", type=Path, default=None)
    ap.add_argument("--steps-per-round", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-tokens", type=int, default=1536)
    ap.add_argument("--eval-batch-size", type=int, default=12)
    ap.add_argument("--he-max-new-tokens", type=int, default=512)
    ap.add_argument("--gsm-max-new-tokens", type=int, default=512)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--gsm-every-round", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["seq_wonm_v3", "seq_ewc_strong", "seq_naive", "seq_ortho_only"],
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prov = rcma.resolve_local_provenance(args.model_id)
    this_path = Path(__file__).resolve()
    prov["runner_file"] = this_path.name
    prov["runner_path"] = str(this_path)
    prov["runner_sha256"] = rcma._sha256_file(this_path)
    prov["base_runner_sha256"] = rcma._sha256_file(Path(rcma.__file__).resolve())

    print(
        f"[SEQ3 SUITE] Model={args.model_id} ({args.quantization}) | rev={prov['base_revision']} | "
        f"3 rounds x {args.steps_per_round} steps | lr={args.lr:.1e} | seed={args.seed} | out={args.out_dir}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    datasets = rcma._load_real_datasets(
        args.data_dir,
        tok,
        max_seq_tokens=args.max_seq_tokens,
        disable_thinking=args.disable_thinking,
    )
    round_splits = _build_round_splits(args.data_dir, datasets)

    # Reuse verified base reference cache
    cache_dir = args.ref_cache_dir if args.ref_cache_dir is not None else args.out_dir
    ref_cache_path = cache_dir / "base_ref_cache.npz"
    ref_meta_path = cache_dir / "base_ref_cache_meta.json"
    expected_ref_meta = {
        "model_id": args.model_id,
        "quantization": args.quantization,
        "base_revision": prov["base_revision"],
        "max_seq_tokens": args.max_seq_tokens,
        "disable_thinking": args.disable_thinking,
        "dpo_count": len(datasets["dpo"]),
        "dpo_task_ids": [d["task_id"] for d in datasets["dpo"]],
    }
    if ref_cache_path.is_file() and ref_meta_path.is_file() and json.loads(ref_meta_path.read_text()) == expected_ref_meta:
        npz = np.load(ref_cache_path)
        ref_dpo_logprobs = [(float(r[0]), float(r[1])) for r in npz["dpo_refs"]]
        base_probe_logits = npz["base_probe_logits"]
        print(f"[SEQ3 SUITE] Reused verified base ref cache from {ref_cache_path}", flush=True)
    else:
        print("[SEQ3 SUITE] Computing frozen base DPO ref logprobs & probe logits...", flush=True)
        base_m, base_tok = rcma.load_base_model_and_tokenizer(args.model_id, quantization=args.quantization, local_files_only=True)
        dev = next(base_m.parameters()).device
        ref_dpo_logprobs = rcma.precompute_dpo_ref_logprobs(base_m, datasets["dpo"])
        base_probe_logits = rcma._probe_last_token_logits(base_m, base_tok, dev)
        np.savez(
            args.out_dir / "base_ref_cache.npz",
            dpo_refs=np.asarray(ref_dpo_logprobs, dtype=np.float64),
            base_probe_logits=base_probe_logits,
        )
        (args.out_dir / "base_ref_cache_meta.json").write_text(json.dumps(expected_ref_meta, indent=2), encoding="utf-8")
        del base_m
        gc.collect()
        torch.cuda.empty_cache()

    all_arms = {a["name"]: a for a in build_sequential_arm_matrix(args.steps_per_round, args.lr)}
    unknown = [n for n in args.arms if n not in all_arms]
    if unknown:
        raise ValueError(f"Unknown sequential arms: {unknown}; valid={sorted(all_arms)}")

    receipts: list[dict[str, Any]] = []
    for arm_name in args.arms:
        spec = all_arms[arm_name]
        rpath = args.out_dir / f"{arm_name}_receipt.json"
        if args.resume and rpath.is_file():
            existing = json.loads(rpath.read_text(encoding="utf-8"))
            if (
                existing.get("completed_rounds") == 3
                and existing.get("model_id") == args.model_id
                and existing.get("quantization") == args.quantization
                and existing.get("seed") == args.seed
                and existing.get("arm_spec", {}).get("steps_per_round") == args.steps_per_round
            ):
                print(f"[RESUME] Verified complete 3-round receipt for {arm_name} -> skipping", flush=True)
                receipts.append(existing)
                continue
        rec = run_sequential_arm(
            arm_spec=spec,
            model_id=args.model_id,
            quantization=args.quantization,
            provenance=prov,
            datasets=datasets,
            round_splits=round_splits,
            ref_dpo_logprobs=ref_dpo_logprobs,
            base_probe_logits=base_probe_logits,
            out_dir=args.out_dir,
            eval_batch_size=args.eval_batch_size,
            he_max_new_tokens=args.he_max_new_tokens,
            gsm_max_new_tokens=args.gsm_max_new_tokens,
            max_seq_tokens=args.max_seq_tokens,
            disable_thinking=args.disable_thinking,
            seed=args.seed,
            gsm_every_round=args.gsm_every_round,
        )
        receipts.append(rec)

    summary_rows: list[dict[str, Any]] = []
    for rec in receipts:
        r1, r2, r3 = rec["rounds"][0], rec["rounds"][1], rec["rounds"][2]
        summary_rows.append(
            {
                "arm": rec["arm_name"],
                "method_family": rec["arm_spec"]["method_family"],
                "r1_he": r1["eval_humaneval_164"]["passed"],
                "r2_he": r2["eval_humaneval_164"]["passed"],
                "r3_he": r3["eval_humaneval_164"]["passed"],
                "r3_he_pct": r3["eval_humaneval_164"]["pct"],
                "r3_gsm": r3["eval_gsm8k_100"]["passed"] if r3["eval_gsm8k_100"] else None,
                "r1_oss_go24": r1["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"],
                "r3_oss_go24": r3["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"],
                "r3_oss_pyjs24": r3["eval_oss_domain_slices"]["oss_pyjs_24"]["micro_nll"],
                "r3_oss53_micro": r3["eval_heldout_oss_53"]["micro_nll"],
                "r1_dpo_tok": r1["eval_dpo_7"]["mean_tok_logprob_margin"],
                "r3_dpo_tok": r3["eval_dpo_7"]["mean_tok_logprob_margin"],
                "r3_dpo_wins": r3["eval_dpo_7"]["mean_logprob_win_count"],
                "r3_lora_b_total": r3["lora_ab_norms"]["lora_B"]["total"],
                "r3_leak_Q_cal": r3["leak_Q_cal_from_W0"]["max_rel_leak"],
                "r3_leak_Q_R1": r3["leak_prior_rounds"]["Q_R1_from_W1"]["max_rel_leak"],
                "r3_leak_Q_R2": r3["leak_prior_rounds"]["Q_R2_from_W2"]["max_rel_leak"],
            }
        )

    summary = {
        "suite": "sequential_3round_continual_learning",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "quantization": args.quantization,
        "seed": args.seed,
        "steps_per_round": args.steps_per_round,
        "lr": args.lr,
        "base_revision": prov["base_revision"],
        "runner_sha256": prov["runner_sha256"],
        "arms": summary_rows,
    }
    sum_path = args.out_dir / "suite_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SEQ3 SUITE DONE] -> {sum_path}", flush=True)
    for row in summary_rows:
        print(
            f"  {row['arm']:18s} | HE R1->R2->R3: {row['r1_he']:3d}->{row['r2_he']:3d}->{row['r3_he']:3d}/164 ({row['r3_he_pct']:5.2f}%) "
            f"| GSM R3: {row['r3_gsm']}/100 | DPO R1->R3: {row['r1_dpo_tok']:+.3f}->{row['r3_dpo_tok']:+.3f} ({row['r3_dpo_wins']}/7) "
            f"| Go24 R1->R3: {row['r1_oss_go24']:.4f}->{row['r3_oss_go24']:.4f} | "
            f"Leaks Q_cal={row['r3_leak_Q_cal']:.2e} Q_R1={row['r3_leak_Q_R1']:.2e} Q_R2={row['r3_leak_Q_R2']:.2e}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
