#!/usr/bin/env python3
"""Priority 6: Component Unbundling & Continual-Learning Baselines Runner.

Directly compares WONM v3 (`arm4d_wonm_v3_scale100`) against exact unbundled
components and standard continual-learning / RLHF baselines under identical
seed, data schedule, LoRA architecture, optimizer, and 4-benchmark evaluation
(Held-Out OSS-53, DPO-7, HumanEval-164, GSM8K-100 + post-hoc subspace leak):

  1. `arm4g_ortho_proj_only`:
       Pure orthogonal null-space projection ONLY (`rank_ratio=0.25`,
       `fisher_damping=0.0`, `fisher_anchor_lambda=0.0`, `scale=1.0`, unclamped).
       Unbundles WONM orthogonal projection from diagonal Fisher.
  2. `arm4f_ewc_fisher_matched`:
       Diagonal-Fisher EWC ONLY matching WONM v3's exact Fisher hyperparameters
       (`fisher_damping=0.25`, `fisher_anchor_lambda=0.05`, ZERO projection).
  3. `arm4h_kl_reg_only`:
       Standard RLHF token-level forward KL penalty to the frozen base model
       (`kl_coef=0.10` via PEFT `disable_adapter()`, ZERO projection, ZERO Fisher).
  4. `arm4i_ewc_fisher_strong`:
       10x stronger diagonal-Fisher EWC (`fisher_damping=0.25`,
       `fisher_anchor_lambda=0.50`, ZERO projection).

Imports all dataset loaders, evaluators, and base-model utilities directly from
`run_causal_multiseed_ablation.py` without mutating that locked runner.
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
from torch.utils.checkpoint import checkpoint as torch_checkpoint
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


def _chunked_masked_sft_and_kl(
    model: Any,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    *,
    kl_coef: float,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, float, float, int]:
    """Compute exact FP32 SFT CE + token-level forward KL(p_ref || p_theta) using O(chunk*V) VRAM.

    Uses PEFT `disable_adapter()` to compute exact frozen base-model hidden states
    with zero extra base-model GPU memory, and checkpoints each `lm_head` vocab chunk
    so peak VRAM stays flat regardless of sequence length.
    """
    backbone, lm_head = rcma._get_backbone_and_lm_head(model)
    t_shift = input_ids[:, 1:]
    m_shift = assistant_mask[:, 1:].bool()
    sel_t = t_shift[m_shift]
    n_tok = int(sel_t.shape[0])
    if n_tok <= 0:
        raise RuntimeError("Zero masked assistant target tokens in _chunked_masked_sft_and_kl!")

    # Exact frozen base hidden states (0 extra model copy VRAM)
    was_training = bool(model.training)
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        ref_hidden_full = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
        sel_ref_h = ref_hidden_full[:, :-1, :][m_shift].detach()
    if was_training:
        model.train()

    cur_hidden_full = backbone(input_ids=input_ids, use_cache=False).last_hidden_state
    sel_cur_h = cur_hidden_full[:, :-1, :][m_shift]

    def _chunk_fn(cur_h: torch.Tensor, ref_h: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            ref_logits = lm_head(ref_h).float()
            ref_logp = F.log_softmax(ref_logits, dim=-1)
            ref_p = ref_logp.exp()
        cur_logits = lm_head(cur_h).float()
        cur_logp = F.log_softmax(cur_logits, dim=-1)
        ce_sum = F.nll_loss(cur_logp, targets, reduction="sum")
        kl_sum = (ref_p * (ref_logp - cur_logp)).sum()
        return ce_sum, kl_sum

    total_ce = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    total_kl = torch.zeros((), device=input_ids.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        ce_c, kl_c = torch_checkpoint(
            _chunk_fn,
            sel_cur_h[start:end],
            sel_ref_h[start:end],
            sel_t[start:end],
            use_reentrant=False,
        )
        total_ce = total_ce + ce_c
        total_kl = total_kl + kl_c

    mean_ce = total_ce / float(n_tok)
    mean_kl = total_kl / float(n_tok)
    total_loss = mean_ce + float(kl_coef) * mean_kl
    return total_loss, float(mean_ce.detach().item()), float(mean_kl.detach().item()), n_tok


def build_priority6_arm_matrix(hlr_lr: float, hlr_steps: int) -> list[dict[str, Any]]:
    """Build Priority 6 component-unbundling & standard baseline arm matrix."""
    return [
        {
            "name": "arm4g_ortho_proj_only",
            "method_family": "wonm_ortho_projection_only",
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
            "wonm_rank_ratio": 0.25,
            "wonm_fisher_damping": 0.0,
            "wonm_fisher_anchor_lambda": 0.0,
            "ewc_fisher_only": False,
            "kl_reg_coef": 0.0,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4f_ewc_fisher_matched",
            "method_family": "ewc_diagonal_fisher_only",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": False,
            "ewc_fisher_only": True,
            "ewc_fisher_damping": 0.25,
            "ewc_fisher_anchor_lambda": 0.05,
            "kl_reg_coef": 0.0,
            "audit_naive_subspace_leak": True,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4h_kl_reg_only",
            "method_family": "rlhf_forward_kl_penalty_only",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": False,
            "ewc_fisher_only": False,
            "kl_reg_coef": 0.10,
            "audit_naive_subspace_leak": True,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
        {
            "name": "arm4i_ewc_fisher_strong",
            "method_family": "ewc_diagonal_fisher_strong_10x",
            "steps": hlr_steps,
            "lr": hlr_lr,
            "grad_accum": 4,
            "use_dpo": True,
            "use_wonm": False,
            "use_consolidation": False,
            "ewc_fisher_only": True,
            "ewc_fisher_damping": 0.25,
            "ewc_fisher_anchor_lambda": 0.50,
            "kl_reg_coef": 0.0,
            "audit_naive_subspace_leak": True,
            "dpo_beta": 0.5,
            "dpo_kl_scale": 0.1,
        },
    ]


def _resolve_priority6_provenance(model_id: str) -> dict[str, Any]:
    prov = rcma.resolve_local_provenance(model_id)
    this_path = Path(__file__).resolve()
    prov["runner_file"] = this_path.name
    prov["runner_path"] = str(this_path)
    prov["runner_sha256"] = rcma._sha256_file(this_path)
    prov["base_runner_sha256"] = rcma._sha256_file(Path(rcma.__file__).resolve())
    return prov


def run_priority6_arm(
    *,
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
) -> dict[str, Any]:
    arm_name = str(arm_spec["name"])
    steps = int(arm_spec["steps"])
    lr = float(arm_spec["lr"])
    grad_accum = int(arm_spec["grad_accum"])
    use_dpo = bool(arm_spec["use_dpo"])
    use_wonm = bool(arm_spec["use_wonm"])
    ewc_only = bool(arm_spec.get("ewc_fisher_only", False))
    kl_coef = float(arm_spec.get("kl_reg_coef", 0.0))
    dpo_beta = float(arm_spec.get("dpo_beta", 0.5))
    dpo_kl_scale = float(arm_spec.get("dpo_kl_scale", 0.1))

    gpu_start = rcma._query_gpu_telemetry()
    print(
        f"\n{'='*86}\n[P6 ARM] {arm_name} ({arm_spec['method_family']}) | model={model_id} ({quantization}) "
        f"rev={provenance['base_revision'][:12]} | steps={steps} lr={lr:.1e} wonm={use_wonm} "
        f"ewc_only={ewc_only} kl_coef={kl_coef} seed={seed} | gpu_temp={gpu_start.get('temp_c', 'n/a')}C\n{'='*86}",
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

    projector: WONMv3GradientProjector | None = None
    anchors: dict[str, np.ndarray] = {}
    ewc_fisher_tensors: dict[str, torch.Tensor] = {}
    ewc_anchor_tensors: dict[str, torch.Tensor] = {}
    ewc_hook_handles: list[Any] = []
    ewc_hook_calls = 0
    ewc_anchor_steps = 0
    cal_summary: dict[str, Any] = {}
    pre_proj_leaks: list[float] = []
    post_proj_leaks: list[float] = []
    post_proj_scale_leaks: list[float] = []
    post_proj_lora_b_leaks: list[float] = []

    if use_wonm:
        t_cal = time.time()
        f_damp = float(arm_spec.get("wonm_fisher_damping", 0.0))
        f_lam = float(arm_spec.get("wonm_fisher_anchor_lambda", 0.0))
        r_ratio = float(arm_spec.get("wonm_rank_ratio", 0.25))
        projector = WONMv3GradientProjector(
            rank_ratio=r_ratio,
            fisher_damping=f_damp,
            fisher_anchor_lambda=f_lam,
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
        ortho_errs = [
            float(np.linalg.norm(spec.basis.T @ spec.basis - np.eye(int(spec.basis.shape[1]))))
            for spec in projector._specs.values()
            if int(spec.basis.shape[1]) > 0
        ]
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
            "fisher_damping": f_damp,
            "fisher_anchor_lambda": f_lam,
            "calibration_dataset_sha256": cal_report.get("calibration_dataset_sha256"),
        }
        print(
            f"[{arm_name}] Pure Ortho Projector calibrated in {cal_summary['duration_s']}s | "
            f"params={cal_summary['calibrated_params']} | fisher_damping={f_damp} anchor_lambda={f_lam} | "
            f"ortho_err={max_ortho_err:.2e}",
            flush=True,
        )
    elif ewc_only:
        t_cal = time.time()
        f_damp = float(arm_spec["ewc_fisher_damping"])
        f_lam = float(arm_spec["ewc_fisher_anchor_lambda"])
        # Calibrate exact same empirical diagonal Fisher F_norm on exact same 16 prompts
        cal_proj = WONMv3GradientProjector(
            rank_ratio=0.25,
            fisher_damping=f_damp,
            fisher_anchor_lambda=f_lam,
            defer_anchor_to_step=True,
        )
        cal_report = calibrate_wonm_v3_on_torch_model(
            model=model,
            tokenizer=tokenizer,
            projector=cal_proj,
            calibration_prompts=datasets["cal_prompts"],
            max_length=256,
            max_act_tokens_per_prompt=16,
            calibration_provenance="gsm8k_train_8_plus_python_coding_8_zero_leak",
        )
        anchors = cal_report.pop("anchors")
        # Extract ONLY normalized diagonal Fisher & step-0 anchors (ZERO orthogonal projection hooks!)
        for pname, param in model.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            spec = cal_proj._specs.get(pname)
            if spec is not None and spec.f_norm is not None:
                f_t = torch.from_numpy(np.ascontiguousarray(spec.f_norm)).to(device=param.device, dtype=torch.float32)
                ewc_fisher_tensors[pname] = f_t
                ewc_anchor_tensors[pname] = torch.from_numpy(np.ascontiguousarray(anchors[pname])).to(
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
        # Keep cal_proj ONLY for read-only post-hoc leak audit after training (never used during training!)
        projector = cal_proj
        cal_summary = {
            "duration_s": round(time.time() - t_cal, 2),
            "calibrated_params": len(ewc_fisher_tensors),
            "fisher_damping": f_damp,
            "fisher_anchor_lambda": f_lam,
            "orthogonal_projection_enabled": False,
            "calibration_dataset_sha256": cal_report.get("calibration_dataset_sha256"),
        }
        print(
            f"[{arm_name}] EWC Diagonal-Fisher calibrated in {cal_summary['duration_s']}s | "
            f"params={len(ewc_fisher_tensors)} | damping={f_damp} lambda={f_lam} | projection=DISABLED",
            flush=True,
        )
    else:
        # KL-regularization-only arm: snapshot step-0 anchors cleanly (0 RNG consumption)
        anchors = snapshot_trainable_anchors(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer, opt_info = build_spark_optimizer(
        trainable_params,
        lr=lr,
        weight_decay=0.01,
        optimizer_type="paged_adamw_8bit",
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
    kl_losses: list[float] = []
    dpo_losses: list[float] = []
    dpo_margins: list[float] = []
    applied_sft = 0
    applied_dpo = 0

    for step_idx in range(1, steps + 1):
        window = schedule[(step_idx - 1) * grad_accum : step_idx * grad_accum]
        w_len = float(len(window))
        optimizer.zero_grad(set_to_none=True)

        step_sft_vals: list[float] = []
        step_kl_vals: list[float] = []
        step_dpo_vals: list[float] = []

        for kind, payload in window:
            if kind == "sft":
                s_ids = torch.tensor([payload["input_ids"]], dtype=torch.long, device=device)
                s_msk = torch.tensor([payload["assistant_mask"]], dtype=torch.long, device=device)
                if kl_coef > 0.0:
                    loss, ce_v, kl_v, _ = _chunked_masked_sft_and_kl(
                        model, s_ids, s_msk, kl_coef=kl_coef, chunk_size=32
                    )
                    assert_finite_tensor(loss, f"{arm_name}_step{step_idx}_sft_kl")
                    (loss / w_len).backward()
                    sft_losses.append(ce_v)
                    kl_losses.append(kl_v)
                    step_sft_vals.append(ce_v)
                    step_kl_vals.append(kl_v)
                else:
                    _, mean_lp, _ = rcma._chunked_masked_logprob(model, s_ids, s_msk, chunk_size=128)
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
                pi_c, _, _ = rcma._chunked_masked_logprob(model, c_ids, c_msk, chunk_size=128)
                pi_r, _, _ = rcma._chunked_masked_logprob(model, r_ids, r_msk, chunk_size=128)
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
        elif ewc_only:
            f_lam = float(arm_spec["ewc_fisher_anchor_lambda"])
            if f_lam > 0.0:
                with torch.no_grad():
                    for pname, param in model.named_parameters():
                        if param.grad is not None and pname in ewc_fisher_tensors:
                            delta = param.detach().float() - ewc_anchor_tensors[pname]
                            param.grad.add_((f_lam * ewc_fisher_tensors[pname] * delta).to(dtype=param.grad.dtype))
                ewc_anchor_steps += 1

        assert_finite_gradients(model.named_parameters())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        assert math.isfinite(grad_norm), f"Non-finite grad_norm at step {step_idx}"
        optimizer.step()

        if use_wonm and projector is not None:
            audit_step = step_idx in (1, 10, 20, 30, steps)
            if audit_step:
                lk_pre = rcma._measure_model_protected_leak(model, projector, anchors)
                pre_proj_leaks.append(lk_pre["max_rel_leak"])
            projector.project_post_step_displacement(model, anchors=anchors)
            if audit_step:
                lk_post = rcma._measure_model_protected_leak(model, projector, anchors)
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
                extra = f" | leak pre={pre_proj_leaks[-1]:.2e}->post={post_proj_leaks[-1]:.2e}"
            elif step_kl_vals:
                extra = f" | kl={np.mean(step_kl_vals):.4f}"
            print(
                f"[{arm_name}] step {step_idx:2d}/{steps} | sft={s_str} dpo={d_str} | "
                f"gnorm={grad_norm:.3f} | peak_vram={vram_g:.2f} GiB{extra}",
                flush=True,
            )

    train_elapsed = round(time.time() - t_tr, 2)
    train_peak_alloc = round(torch.cuda.max_memory_allocated() / float(1024**3), 4)
    train_peak_res = round(torch.cuda.max_memory_reserved() / float(1024**3), 4)

    for h in ewc_hook_handles:
        h.remove()
    ewc_hook_handles.clear()
    ewc_fisher_tensors.clear()
    ewc_anchor_tensors.clear()
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    norms_before_cons = rcma._summarize_lora_ab_norms(model)
    pre_cons_probe_logits = rcma._probe_last_token_logits(model, tokenizer, device)
    pre_cons_probe_shift = rcma.compare_adapter_outputs(base_probe_logits, pre_cons_probe_logits)

    wonm_report: dict[str, Any]
    if use_wonm and projector is not None:
        projector.remove_hooks()
        projector_telemetry = projector.telemetry()
        pre_cons_leak = rcma._measure_model_protected_leak(model, projector, anchors)
        cons_report = consolidate_wonm_v3(
            model,
            anchors,
            max_frobenius_drift=float(arm_spec["max_frobenius_drift"]),
            ema_merge_alpha=float(arm_spec["consolidation_scale"]),
            max_abs_lora_b_norm=float(arm_spec["max_abs_lora_b_norm"]),
            zero_anchor_eps=1e-6,
            projector=projector,
            output_probe_fn=lambda m: rcma._probe_last_token_logits(m, tokenizer, device),
        )
        cons_leak = rcma._measure_model_protected_leak(model, projector, anchors)
        norms_after_cons = rcma._summarize_lora_ab_norms(model)
        wonm_report = {
            "enabled": True,
            "method_family": arm_spec["method_family"],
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
        print(
            f"[{arm_name}] Post-cons (pure ortho, no Fisher, scale=1.0, clamp=False) | "
            f"lora_B total {norms_before_cons['lora_B']['total']:.3f} -> {norms_after_cons['lora_B']['total']:.3f} | "
            f"raw_leak={cons_leak['max_rel_leak']:.2e}",
            flush=True,
        )
    else:
        # Read-only post-hoc protected-subspace leak audit on step-0 anchors
        if projector is None:
            print(f"[{arm_name}] Running read-only post-hoc protected-subspace leak audit...", flush=True)
            trained_cpu = {
                n: p.detach().cpu().clone()
                for n, p in model.named_parameters()
                if getattr(p, "requires_grad", False)
            }
            rcma._restore_anchors_in_place(model, anchors)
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
            cal_report.pop("anchors", None)
            rcma._restore_trainable_cpu_state(model, trained_cpu)
            del trained_cpu
            cal_summary = {
                "duration_s": round(time.time() - t_cal, 2),
                "calibrated_params": int(cal_report["calibrated_parameter_count"]),
                "read_only_posthoc_audit": True,
                "calibration_dataset_sha256": cal_report.get("calibration_dataset_sha256"),
            }
        final_leak = rcma._measure_model_protected_leak(model, projector, anchors)
        wonm_report = {
            "enabled": False,
            "method_family": arm_spec["method_family"],
            "calibration": cal_summary,
            "ewc_hook_calls": ewc_hook_calls if ewc_only else 0,
            "ewc_anchor_steps": ewc_anchor_steps if ewc_only else 0,
            "kl_reg_coef": kl_coef,
            "mean_sft_kl": round(float(np.mean(kl_losses)), 6) if kl_losses else None,
            "pre_consolidation_leak": final_leak,
            "post_consolidation_leak": final_leak,
            "norms_before_consolidation": norms_before_cons,
            "norms_after_consolidation": norms_before_cons,
        }
        print(
            f"[{arm_name}] Post-hoc leak audit | lora_B total={norms_before_cons['lora_B']['total']:.3f} | "
            f"raw_leak={final_leak['max_rel_leak']:.4f} scale_leak={final_leak['max_scale_norm_leak']:.4f}",
            flush=True,
        )

    probe_logits = rcma._probe_last_token_logits(model, tokenizer, device)
    probe_shift = rcma.compare_adapter_outputs(base_probe_logits, probe_logits)
    train_report = {
        "trained": True,
        "steps": steps,
        "lr": lr,
        "grad_accum": grad_accum,
        "applied_sft_microbatches": applied_sft,
        "applied_dpo_microbatches": applied_dpo,
        "train_elapsed_s": train_elapsed,
        "train_peak_allocated_gib": train_peak_alloc,
        "train_peak_reserved_gib": train_peak_res,
        "optimizer": opt_info,
        "peft_audit": peft_audit,
        "sft_loss_first4_mean": round(float(np.mean(sft_losses[:4])), 5) if sft_losses else None,
        "sft_loss_last4_mean": round(float(np.mean(sft_losses[-4:])), 5) if sft_losses else None,
        "kl_loss_mean": round(float(np.mean(kl_losses)), 5) if kl_losses else None,
        "kl_loss_last4_mean": round(float(np.mean(kl_losses[-4:])), 5) if kl_losses else None,
        "dpo_loss_mean": round(float(np.mean(dpo_losses)), 5) if dpo_losses else None,
        "dpo_margin_mean": round(float(np.mean(dpo_margins)), 5) if dpo_margins else None,
    }

    receipt = rcma._evaluate_and_write_receipt(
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
        adapter_meta=None,
        probe_shift=probe_shift,
        pre_cons_probe_shift=pre_cons_probe_shift,
        gpu_start_telemetry=gpu_start,
    )
    # Record exact Priority-6 component hyperparameters cleanly (never inheriting default WONM Fisher values)
    hp = receipt["hyperparameters"]
    hp["method_family"] = arm_spec["method_family"]
    hp["wonm_rank_ratio"] = float(arm_spec.get("wonm_rank_ratio", 0.25)) if use_wonm else None
    hp["wonm_fisher_damping"] = float(arm_spec.get("wonm_fisher_damping", 0.0)) if use_wonm else None
    hp["wonm_fisher_anchor_lambda"] = float(arm_spec.get("wonm_fisher_anchor_lambda", 0.0)) if use_wonm else None
    hp["ewc_fisher_only"] = bool(ewc_only)
    hp["ewc_fisher_damping"] = float(arm_spec["ewc_fisher_damping"]) if ewc_only else None
    hp["ewc_fisher_anchor_lambda"] = float(arm_spec["ewc_fisher_anchor_lambda"]) if ewc_only else None
    hp["kl_reg_coef"] = float(kl_coef)
    receipt_path = out_dir / f"{arm_name}_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    if projector is not None:
        del projector
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Priority 6 Component Unbundling & Continual-Learning Baselines Runner")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--quantization", choices=("bf16", "nf4"), required=True)
    ap.add_argument("--data-dir", type=Path, default=Path("/root/fortress-lab/win_rtx3060_ablation/data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-cache-dir", type=Path, default=None, help="Optional dir with existing base_ref_cache.npz")
    ap.add_argument("--hlr-lr", type=float, default=2e-4)
    ap.add_argument("--hlr-steps", type=int, default=40)
    ap.add_argument("--max-seq-tokens", type=int, default=1536)
    ap.add_argument("--eval-batch-size", type=int, default=12)
    ap.add_argument("--he-max-new-tokens", type=int, default=512)
    ap.add_argument("--gsm-max-new-tokens", type=int, default=512)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=[
            "arm4g_ortho_proj_only",
            "arm4f_ewc_fisher_matched",
            "arm4h_kl_reg_only",
            "arm4i_ewc_fisher_strong",
        ],
    )
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required!")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = _resolve_priority6_provenance(args.model_id)
    print(
        f"[P6 SUITE] Model={args.model_id} ({args.quantization}) | rev={provenance['base_revision']} | "
        f"runner_sha256={provenance['runner_sha256'][:16]}... | seed={args.seed} | out={args.out_dir}",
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

    # Reuse verified base reference cache from Priority 5 if supplied
    cache_dir = args.ref_cache_dir if args.ref_cache_dir is not None else args.out_dir
    ref_cache_path = cache_dir / "base_ref_cache.npz"
    ref_meta_path = cache_dir / "base_ref_cache_meta.json"
    expected_ref_meta = {
        "model_id": args.model_id,
        "quantization": args.quantization,
        "base_revision": provenance["base_revision"],
        "max_seq_tokens": args.max_seq_tokens,
        "disable_thinking": args.disable_thinking,
        "dpo_count": len(datasets["dpo"]),
        "dpo_task_ids": [d["task_id"] for d in datasets["dpo"]],
    }
    if ref_cache_path.is_file() and ref_meta_path.is_file() and json.loads(ref_meta_path.read_text()) == expected_ref_meta:
        npz = np.load(ref_cache_path)
        ref_dpo_logprobs = [(float(r[0]), float(r[1])) for r in npz["dpo_refs"]]
        base_probe_logits = npz["base_probe_logits"]
        print(f"[P6 SUITE] Reused verified base ref cache from {ref_cache_path}", flush=True)
    else:
        print("[P6 SUITE] Computing frozen base DPO ref logprobs & probe logits...", flush=True)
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

    all_arms = {a["name"]: a for a in build_priority6_arm_matrix(args.hlr_lr, args.hlr_steps)}
    unknown = [n for n in args.arms if n not in all_arms]
    if unknown:
        raise ValueError(f"Unknown Priority 6 arms: {unknown}; valid={sorted(all_arms)}")

    receipts: list[dict[str, Any]] = []
    for arm_name in args.arms:
        spec = all_arms[arm_name]
        rpath = args.out_dir / f"{arm_name}_receipt.json"
        if args.resume and rpath.is_file():
            existing = json.loads(rpath.read_text(encoding="utf-8"))
            if rcma._validate_resumed_receipt(
                existing,
                spec=spec,
                model_id=args.model_id,
                quantization=args.quantization,
                seed=args.seed,
                base_revision=provenance["base_revision"],
                disable_thinking=args.disable_thinking,
            ):
                print(f"[RESUME] Verified existing receipt for {arm_name} -> skipping", flush=True)
                receipts.append(existing)
                continue
        rec = run_priority6_arm(
            arm_spec=spec,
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
        receipts.append(rec)

    summary = {
        "suite": "priority6_component_and_cl_baselines",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "quantization": args.quantization,
        "seed": args.seed,
        "runner_sha256": provenance["runner_sha256"],
        "base_revision": provenance["base_revision"],
        "arms": [rcma._summary_row_from_receipt(r) for r in receipts],
    }
    sum_path = args.out_dir / "suite_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[P6 SUITE DONE] -> {sum_path}", flush=True)
    for row in summary["arms"]:
        print(
            f"  {row['arm']:30s} | HE={row['humaneval_passed']:3d}/164 ({row['humaneval_pct']:5.2f}%) | "
            f"GSM={row['gsm8k_passed']:2d}/100 ({row['gsm8k_pct']:5.1f}%) | "
            f"OSS53 NLL={row['oss53_micro_nll']:.4f} Acc={row['oss53_top1_acc_pct']:.2f}% | "
            f"VRAM={row['peak_vram_gib']:.2f}G",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
