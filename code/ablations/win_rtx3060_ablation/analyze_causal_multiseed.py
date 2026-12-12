#!/usr/bin/env python3
"""Exact statistical analysis and scientific report generator for Seed-42 Factorial
Component Analysis, Multi-Seed Replication (seeds 42/43/44), and Third-Architecture
(Qwen3-8B NF4) experiments.

Strictly imports exact DP Wilcoxon signed-rank and exact McNemar tests from
`analyze_ablation.py` (zero synthetic or hardcoded benchmark outcomes).
All factorial cell values, simple effects, main effects, and interactions are
computed directly in exact rational arithmetic from per-item records before
final rounding.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from analyze_ablation import (  # noqa: E402
    _align_per_item_by_key,
    _fmt_p_mcnemar,
    _fmt_p_wilcoxon,
    analyze_dataset_split,
    analyze_suite,
    exact_mcnemar,
    exact_wilcoxon_signed_rank,
    paired_continuous_stats,
)


def _load_receipt(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_compact_json_list(items: Sequence[str]) -> str:
    payload = json.dumps(list(items), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mean_sd(vals: Sequence[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0}
    mean = sum(vals) / float(n)
    sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / float(n - 1)) if n >= 2 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "sd": round(sd, 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def _recover_int_hit(rate: float, denom: int, *, label: str) -> int:
    hits = round(float(rate) * int(denom))
    if denom > 0 and abs((hits / float(denom)) - float(rate)) > 1e-4:
        raise ValueError(
            f"Could not unambiguously recover integer hits for {label}: rate={rate}, denom={denom}, hits={hits}"
        )
    return int(hits)


def _extract_aligned_arm(
    rec: Mapping[str, Any],
    base: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, Any]:
    base_he = base["eval_humaneval_164"]["per_item"]
    base_gsm = base["eval_gsm8k_100"]["per_item"]
    base_oss = base["eval_heldout_oss_53"]["per_item"]
    base_dpo = base["eval_dpo_7"].get("per_pair", [])

    he_items = _align_per_item_by_key(
        base_he,
        rec["eval_humaneval_164"]["per_item"],
        key_fn=lambda x: str(x["task_id"]),
        label=f"{label}.humaneval_164",
    )
    gsm_items = _align_per_item_by_key(
        base_gsm,
        rec["eval_gsm8k_100"]["per_item"],
        key_fn=lambda x: (int(x["idx"]), str(x["gold"])),
        label=f"{label}.gsm8k_100",
    )
    oss_items = _align_per_item_by_key(
        base_oss,
        rec["eval_heldout_oss_53"]["per_item"],
        key_fn=lambda x: (str(x["task_id"]), int(x["n_tokens"]), int(x["n_added_tokens"])),
        label=f"{label}.oss_53",
    )
    dpo_pairs: list[Mapping[str, Any]] = []
    if base_dpo and rec["eval_dpo_7"].get("per_pair"):
        dpo_pairs = _align_per_item_by_key(
            base_dpo,
            rec["eval_dpo_7"]["per_pair"],
            key_fn=lambda x: (
                str(x["task_id"]),
                int(x["chosen_tokens"]),
                int(x["rejected_tokens"]),
                float(x["ref_chosen_sum"]),
                float(x["ref_rejected_sum"]),
            ),
            label=f"{label}.dpo_7",
        )

    oss_n_tokens = [int(x["n_tokens"]) for x in oss_items]
    oss_n_added = [int(x["n_added_tokens"]) for x in oss_items]
    oss_diff_hits = [
        _recover_int_hit(float(x["top1_acc"]), int(x["n_tokens"]), label=f"{label}.{x['task_id']}.diff")
        for x in oss_items
    ]
    oss_added_hits = [
        _recover_int_hit(float(x["added_top1_acc"]), int(x["n_added_tokens"]), label=f"{label}.{x['task_id']}.added")
        for x in oss_items
    ]

    return {
        "receipt": rec,
        "he": [bool(x["passed"]) for x in he_items],
        "gsm": [bool(x["passed"]) for x in gsm_items],
        "oss_items": oss_items,
        "oss_nll": [float(x["nll"]) for x in oss_items],
        "oss_nll_exact": [Fraction(str(x["nll"])) for x in oss_items],
        "oss_added_nll_exact": [
            Fraction(str(x["added_nll"])) if x.get("added_nll") is not None else Fraction(0) for x in oss_items
        ],
        "oss_acc": [float(x["top1_acc"]) for x in oss_items],
        "oss_add_acc": [float(x["added_top1_acc"]) for x in oss_items],
        "oss_diff_hits": oss_diff_hits,
        "oss_added_hits": oss_added_hits,
        "oss_n_tokens": oss_n_tokens,
        "oss_n_added": oss_n_added,
        "oss_by_id": {str(x["task_id"]): x for x in oss_items},
        "dpo_pairs": dpo_pairs,
    }


def _compute_exact_item_metrics(
    aligned: Mapping[str, Any],
    *,
    unseen_ids: Sequence[str] = (),
) -> dict[str, Fraction]:
    """Compute full-precision exact rational arm metrics strictly from per-item records."""
    r = aligned["receipt"]
    n_oss = len(aligned["oss_nll_exact"])
    toks = aligned["oss_n_tokens"]
    add_toks = aligned["oss_n_added"]
    total_toks = sum(toks)
    total_add_toks = sum(add_toks)
    diff_hits = aligned["oss_diff_hits"]
    add_hits = aligned["oss_added_hits"]

    macro_nll = sum(aligned["oss_nll_exact"], Fraction(0)) / Fraction(n_oss)
    micro_nll = (
        sum((v * t for v, t in zip(aligned["oss_nll_exact"], toks)), Fraction(0)) / Fraction(total_toks)
    )
    macro_added_nll = sum(aligned["oss_added_nll_exact"], Fraction(0)) / Fraction(n_oss)
    micro_added_nll = (
        sum((v * t for v, t in zip(aligned["oss_added_nll_exact"], add_toks)), Fraction(0))
        / Fraction(total_add_toks)
    )

    micro_diff_pct = Fraction(100 * sum(diff_hits), total_toks)
    macro_diff_pct = (
        Fraction(100, n_oss) * sum((Fraction(h, t) for h, t in zip(diff_hits, toks)), Fraction(0))
    )
    micro_add_pct = Fraction(100 * sum(add_hits), total_add_toks)
    macro_add_pct = (
        Fraction(100, n_oss) * sum((Fraction(h, t) for h, t in zip(add_hits, add_toks)), Fraction(0))
    )

    he_pct = Fraction(100 * sum(int(x) for x in aligned["he"]), len(aligned["he"]))
    gsm_pct = Fraction(100 * sum(int(x) for x in aligned["gsm"]), len(aligned["gsm"]))

    dpo_pairs = aligned["dpo_pairs"]
    if dpo_pairs:
        n_pairs = len(dpo_pairs)
        dpo_imp = sum((Fraction(str(p["implicit_reward_margin"])) for p in dpo_pairs), Fraction(0)) / Fraction(n_pairs)
        dpo_tok = sum((Fraction(str(p["mean_tok_logprob_margin"])) for p in dpo_pairs), Fraction(0)) / Fraction(n_pairs)
        dpo_imp_wins = Fraction(sum(1 for p in dpo_pairs if bool(p["preferred_by_implicit_reward"])))
        dpo_raw_wins = Fraction(sum(1 for p in dpo_pairs if bool(p["preferred_by_mean_logprob"])))
    else:
        dpo_imp = Fraction(str(r["eval_dpo_7"]["mean_implicit_reward_margin"]))
        dpo_tok = Fraction(str(r["eval_dpo_7"]["mean_tok_logprob_margin"]))
        dpo_imp_wins = Fraction(int(r["eval_dpo_7"]["implicit_reward_win_count"]))
        dpo_raw_wins = Fraction(int(r["eval_dpo_7"].get("mean_logprob_win_count", 0)))

    out: dict[str, Fraction] = {
        "oss53_macro_nll": macro_nll,
        "oss53_micro_nll": micro_nll,
        "oss53_macro_added_nll": macro_added_nll,
        "oss53_micro_added_nll": micro_added_nll,
        "oss53_micro_top1_acc_pct": micro_diff_pct,
        "oss53_macro_top1_acc_pct": macro_diff_pct,
        "oss53_micro_added_acc_pct": micro_add_pct,
        "oss53_macro_added_acc_pct": macro_add_pct,
        "humaneval_pct": he_pct,
        "gsm8k_pct": gsm_pct,
        "dpo7_reward_margin": dpo_imp,
        "dpo7_tok_margin": dpo_tok,
        "dpo7_implicit_wins": dpo_imp_wins,
        "dpo7_raw_wins": dpo_raw_wins,
    }
    if unseen_ids:
        unseen_nll = sum(
            (Fraction(str(aligned["oss_by_id"][tid]["nll"])) for tid in unseen_ids), Fraction(0)
        ) / Fraction(len(unseen_ids))
        out["unseen_repo_macro_nll"] = unseen_nll
    return out


def _safe_ratio(num: float | None, denom: float | None) -> float | None:
    if num is None or denom is None or float(denom) <= 0.0:
        return None
    return float(num) / float(denom)


def _summarize_arm_metrics(
    aligned: Mapping[str, Any],
    base_aligned: Mapping[str, Any],
    *,
    arm_label: str,
    unseen_ids: Sequence[str] = (),
) -> dict[str, Any]:
    r = aligned["receipt"]
    tr = r.get("training") or {}
    hp = r.get("hyperparameters") or {}
    wonm = r.get("wonm_v3") or {}
    cal = wonm.get("calibration") or {}
    proj = wonm.get("projector_telemetry") or {}
    cons = wonm.get("consolidation_summary") or {}
    post_leak = wonm.get("post_consolidation_leak") or {}
    pre_leak = wonm.get("pre_consolidation_leak") or {}
    adapter_norms = (r.get("adapter") or {}).get("final_lora_norms") or {}
    cuda_mem = r.get("cuda_memory") or {}

    exact = _compute_exact_item_metrics(aligned, unseen_ids=unseen_ids)
    exact_base = _compute_exact_item_metrics(base_aligned, unseen_ids=unseen_ids)

    he_vs_base = exact_mcnemar(base_aligned["he"], aligned["he"])
    gsm_vs_base = exact_mcnemar(base_aligned["gsm"], aligned["gsm"])
    comb_vs_base = exact_mcnemar(base_aligned["he"] + base_aligned["gsm"], aligned["he"] + aligned["gsm"])
    oss_nll_vs_base = paired_continuous_stats(base_aligned["oss_nll"], aligned["oss_nll"])
    oss_acc_vs_base = paired_continuous_stats(
        base_aligned["oss_acc"], aligned["oss_acc"], denominators=aligned["oss_n_tokens"]
    )

    b_pre = ((wonm.get("norms_before_consolidation") or {}).get("lora_B") or {}).get("total")
    b_post = ((wonm.get("norms_after_consolidation") or {}).get("lora_B") or {}).get("total")
    b_final = (adapter_norms.get("lora_B") or {}).get("total")
    a_final = (adapter_norms.get("lora_A") or {}).get("total")
    a_count = (adapter_norms.get("lora_A") or {}).get("count")
    b_count = (adapter_norms.get("lora_B") or {}).get("count")
    lora_ab_tensors = (int(a_count) + int(b_count)) if (a_count is not None and b_count is not None) else None
    b_ret_pct = round(100.0 * float(b_post) / float(b_pre), 2) if (b_pre and b_post) else None

    steps = int(r["arm_spec"]["steps"])
    has_pre_leak = pre_leak.get("max_rel_leak") is not None
    has_post_leak = post_leak.get("max_rel_leak") is not None
    if steps == 0:
        leak_status = "untrained_base"
    elif has_pre_leak and has_post_leak:
        leak_status = "measured_pre_and_post"
    elif has_post_leak:
        leak_status = "partial_legacy_runner_no_immediate_pre_cons"
    elif r.get("runner_sha256"):
        leak_status = "unmeasured_new_runner_no_audit"
    else:
        leak_status = "unmeasured_legacy_runner"

    adamw_pre_raw = wonm.get("max_adamw_pre_proj_rel_leak")
    post_step_raw = wonm.get("max_after_post_proj_rel_leak")
    pre_raw = pre_leak.get("max_rel_leak")
    post_raw = post_leak.get("max_rel_leak")

    peak_alloc = cuda_mem.get("arm_peak_allocated_gib")
    peak_res = cuda_mem.get("arm_peak_reserved_gib")
    micro_nll_float = float(exact["oss53_micro_nll"])
    micro_ppl_exact = math.exp(micro_nll_float)
    use_wonm = bool(r["arm_spec"].get("use_wonm", False))
    hooks_attached = int(cal.get("hooks_attached", 0)) if use_wonm else 0

    summary: dict[str, Any] = {
        "arm": arm_label,
        "receipt_tier": "new" if r.get("runner_sha256") else "legacy",
        "seed": r.get("seed"),
        "runner_sha256": r.get("runner_sha256"),
        "base_revision": r.get("base_revision"),
        "chained_from_arm": wonm.get("chained_from_arm"),
        "steps": steps,
        "lr": r["arm_spec"]["lr"],
        "grad_accum": r["arm_spec"].get("grad_accum", tr.get("grad_accum")),
        "use_wonm_v3": use_wonm,
        "use_consolidation": bool(r["arm_spec"].get("use_consolidation", use_wonm)),
        "consolidation_scale": cons.get("ema_merge_alpha", r["arm_spec"].get("consolidation_scale", 1.0)),
        "consolidation_clamp": r["arm_spec"].get("consolidation_clamp", bool(cons.get("clamped_params", 0) > 0)),
        "clamped_params": cons.get("clamped_params", 0),
        "clamped_zero_anchor_params": cons.get("clamped_zero_anchor_params", 0),
        "clamped_nonzero_anchor_params": cons.get("clamped_nonzero_anchor_params", 0),
        "checked_params": cons.get("checked_params"),
        "peft_trainable_numel": tr.get("peft_trainable_numel"),
        "peft_trainable_pct": tr.get("peft_trainable_pct"),
        "peft_module_count": tr.get("peft_module_count"),
        "lora_ab_tensors": lora_ab_tensors,
        "lora_r": hp.get("lora_r"),
        "lora_alpha": hp.get("lora_alpha"),
        "lora_dropout": hp.get("lora_dropout"),
        "optimizer_actual": (tr.get("optimizer_info") or {}).get("actual"),
        "optimizer_fallback": (tr.get("optimizer_info") or {}).get("fallback"),
        "applied_sft_microbatches": tr.get("applied_sft_microbatches"),
        "applied_dpo_microbatches": tr.get("applied_dpo_microbatches"),
        "wonm_hooks_attached": hooks_attached,
        "wonm_hook_call_count": proj.get("hook_call_count", 0) if use_wonm else 0,
        "wonm_anchor_step_call_count": proj.get("anchor_step_call_count", 0) if use_wonm else 0,
        "wonm_post_step_projection_count": proj.get("post_step_projection_count", 0) if use_wonm else 0,
        "sft_loss_first4_mean": tr.get("sft_loss_first4_mean"),
        "sft_loss_last4_mean": tr.get("sft_loss_last4_mean"),
        "dpo_loss_first_mean": tr.get("dpo_loss_first_mean"),
        "dpo_loss_last_mean": tr.get("dpo_loss_last_mean"),
        "humaneval_passed": sum(int(x) for x in aligned["he"]),
        "humaneval_total": len(aligned["he"]),
        "humaneval_pct": round(float(exact["humaneval_pct"]), 6),
        "humaneval_delta_pp": round(float(exact["humaneval_pct"] - exact_base["humaneval_pct"]), 6),
        "humaneval_mcnemar_vs_base": he_vs_base,
        "gsm8k_passed": sum(int(x) for x in aligned["gsm"]),
        "gsm8k_total": len(aligned["gsm"]),
        "gsm8k_pct": round(float(exact["gsm8k_pct"]), 6),
        "gsm8k_delta_pp": round(float(exact["gsm8k_pct"] - exact_base["gsm8k_pct"]), 6),
        "gsm8k_mcnemar_vs_base": gsm_vs_base,
        "combined_264_passed": sum(int(x) for x in aligned["he"]) + sum(int(x) for x in aligned["gsm"]),
        "combined_264_delta_pp": comb_vs_base["delta_pp"],
        "observed_retention_gate_le_1pp": (he_vs_base["delta_pp"] >= -1.0) and (gsm_vs_base["delta_pp"] >= -1.0),
        "oss53_diff_hits": sum(aligned["oss_diff_hits"]),
        "oss53_total_diff_tokens": sum(aligned["oss_n_tokens"]),
        "oss53_added_hits": sum(aligned["oss_added_hits"]),
        "oss53_total_added_tokens": sum(aligned["oss_n_added"]),
        "oss53_micro_nll": round(micro_nll_float, 6),
        "oss53_micro_nll_receipt_raw": r["eval_heldout_oss_53"]["micro_nll"],
        "oss53_macro_nll": round(float(exact["oss53_macro_nll"]), 6),
        "oss53_micro_added_nll": round(float(exact["oss53_micro_added_nll"]), 6),
        "oss53_macro_added_nll": round(float(exact["oss53_macro_added_nll"]), 6),
        "oss53_perplexity": round(micro_ppl_exact, 4),
        "oss53_micro_top1_acc_pct": round(float(exact["oss53_micro_top1_acc_pct"]), 6),
        "oss53_macro_top1_acc_pct": round(float(exact["oss53_macro_top1_acc_pct"]), 6),
        "oss53_micro_added_acc_pct": round(float(exact["oss53_micro_added_acc_pct"]), 6),
        "oss53_macro_added_acc_pct": round(float(exact["oss53_macro_added_acc_pct"]), 6),
        "oss53_nll_vs_base": oss_nll_vs_base,
        "oss53_acc_vs_base": oss_acc_vs_base,
        "dpo7_reward_margin": round(float(exact["dpo7_reward_margin"]), 6),
        "dpo7_win_count": int(exact["dpo7_implicit_wins"]),
        "dpo7_tok_margin": round(float(exact["dpo7_tok_margin"]), 6),
        "dpo7_tok_win_count": int(exact["dpo7_raw_wins"]),
        "lora_a_norm_total": a_final,
        "lora_b_norm_total": b_final,
        "lora_b_norm_before_cons": b_pre,
        "lora_b_norm_after_cons": b_post,
        "lora_b_retained_pct": b_ret_pct,
        "probe_relative_delta": (r.get("probe_shift_vs_base") or {}).get("output_relative_delta"),
        "pre_cons_probe_relative_delta": (r.get("pre_consolidation_probe_shift_vs_base") or {}).get(
            "output_relative_delta"
        ),
        "leak_measurement_status": leak_status,
        "adamw_pre_proj_max_raw_leak": adamw_pre_raw,
        "post_step_max_raw_leak": post_step_raw,
        "post_step_max_scale_leak": wonm.get("max_after_post_proj_scale_leak"),
        "raw_leak_pre_cons": pre_raw,
        "raw_leak_mean_pre_cons": pre_leak.get("mean_rel_leak"),
        "scale_leak_pre_cons": pre_leak.get("max_scale_norm_leak"),
        "lora_b_raw_leak_pre_cons": pre_leak.get("lora_b_max_rel_leak"),
        "raw_leak_post_cons": post_raw,
        "raw_leak_mean_post_cons": post_leak.get("mean_rel_leak"),
        "scale_leak_post_cons": post_leak.get("max_scale_norm_leak"),
        "lora_b_raw_leak_post_cons": post_leak.get("lora_b_max_rel_leak"),
        "same_arm_immediate_pre_to_post_raw_ratio": _safe_ratio(pre_raw, post_raw),
        "same_arm_adamw_pre_to_post_step_raw_ratio": _safe_ratio(adamw_pre_raw, post_step_raw),
        "same_arm_adamw_pre_to_final_raw_ratio": _safe_ratio(adamw_pre_raw, post_raw),
        "peak_allocated_cuda_gib": peak_alloc,
        "peak_reserved_cuda_gib": peak_res,
        "exceeds_12gib_reserved": (float(peak_res) > 12.0) if peak_res is not None else None,
        "gpu_temp_end_c": ((r.get("environment") or {}).get("gpu_telemetry_end") or {}).get("temp_c"),
        "total_elapsed_s": r["total_arm_elapsed_s"],
    }
    if "unseen_repo_macro_nll" in exact:
        summary["unseen_repo_macro_nll"] = round(float(exact["unseen_repo_macro_nll"]), 6)
    return summary


def _compare_pair(
    ca: Mapping[str, Any],
    cb: Mapping[str, Any],
    *,
    a_name: str,
    b_name: str,
    unseen_ids: Sequence[str],
    contrast_type: str = "observed_seed42_package",
    contrast_note: str = "",
) -> dict[str, Any]:
    ex_a = _compute_exact_item_metrics(ca, unseen_ids=unseen_ids)
    ex_b = _compute_exact_item_metrics(cb, unseen_ids=unseen_ids)
    out: dict[str, Any] = {
        "a": a_name,
        "b": b_name,
        "contrast_type": contrast_type,
        "contrast_note": contrast_note,
        "humaneval_164_mcnemar": exact_mcnemar(ca["he"], cb["he"]),
        "gsm8k_100_mcnemar": exact_mcnemar(ca["gsm"], cb["gsm"]),
        "combined_264_mcnemar": exact_mcnemar(ca["he"] + ca["gsm"], cb["he"] + cb["gsm"]),
        "oss53_nll_paired": paired_continuous_stats(ca["oss_nll"], cb["oss_nll"]),
        "oss53_acc_paired": paired_continuous_stats(ca["oss_acc"], cb["oss_acc"], denominators=ca["oss_n_tokens"]),
        "oss53_added_acc_paired": paired_continuous_stats(
            ca["oss_add_acc"], cb["oss_add_acc"], denominators=ca["oss_n_added"]
        ),
        "oss53_micro_diff_acc_delta_pp": round(
            float(ex_b["oss53_micro_top1_acc_pct"] - ex_a["oss53_micro_top1_acc_pct"]), 6
        ),
        "oss53_macro_diff_acc_delta_pp": round(
            float(ex_b["oss53_macro_top1_acc_pct"] - ex_a["oss53_macro_top1_acc_pct"]), 6
        ),
    }
    if unseen_ids:
        u_a = [float(ca["oss_by_id"][tid]["nll"]) for tid in unseen_ids]
        u_b = [float(cb["oss_by_id"][tid]["nll"]) for tid in unseen_ids]
        out["unseen_repo_nll_paired"] = paired_continuous_stats(u_a, u_b)
    return out


def _factorial_item_wilcoxon(
    aligned_a: Mapping[str, Any],
    aligned_c: Mapping[str, Any],
    aligned_d: Mapping[str, Any],
    aligned_b: Mapping[str, Any],
    *,
    unseen_ids: Sequence[str],
    repo_by_tid: Mapping[str, str],
) -> dict[str, Any]:
    """Exact two-sided sign-flip Wilcoxon tests on the three 2x2 factorial contrasts."""
    def _run_three(va: Sequence[Fraction], vc: Sequence[Fraction], vd: Sequence[Fraction], vb: Sequence[Fraction]) -> dict[str, Any]:
        zeros = [Fraction(0)] * len(va)
        mw = [(d - a + b - c) / Fraction(2) for a, c, d, b in zip(va, vc, vd, vb)]
        mc = [(c - a + b - d) / Fraction(2) for a, c, d, b in zip(va, vc, vd, vb)]
        inter = [(b - c) - (d - a) for a, c, d, b in zip(va, vc, vd, vb)]
        return {
            "main_effect_wonm_pkg": exact_wilcoxon_signed_rank(zeros, mw),
            "main_effect_cons_pkg": exact_wilcoxon_signed_rank(zeros, mc),
            "interaction_wonm_x_cons": exact_wilcoxon_signed_rank(zeros, inter),
        }

    out: dict[str, Any] = {}
    out["oss53_macro_nll"] = _run_three(
        aligned_a["oss_nll_exact"],
        aligned_c["oss_nll_exact"],
        aligned_d["oss_nll_exact"],
        aligned_b["oss_nll_exact"],
    )
    diff_fracs = {
        k: [Fraction(h, t) for h, t in zip(al["oss_diff_hits"], al["oss_n_tokens"])]
        for k, al in (("a", aligned_a), ("c", aligned_c), ("d", aligned_d), ("b", aligned_b))
    }
    out["oss53_macro_diff_acc"] = _run_three(diff_fracs["a"], diff_fracs["c"], diff_fracs["d"], diff_fracs["b"])
    add_fracs = {
        k: [Fraction(h, t) for h, t in zip(al["oss_added_hits"], al["oss_n_added"])]
        for k, al in (("a", aligned_a), ("c", aligned_c), ("d", aligned_d), ("b", aligned_b))
    }
    out["oss53_macro_added_acc"] = _run_three(add_fracs["a"], add_fracs["c"], add_fracs["d"], add_fracs["b"])

    if unseen_ids:
        out["unseen_repo_49_macro_nll"] = _run_three(
            [Fraction(str(aligned_a["oss_by_id"][tid]["nll"])) for tid in unseen_ids],
            [Fraction(str(aligned_c["oss_by_id"][tid]["nll"])) for tid in unseen_ids],
            [Fraction(str(aligned_d["oss_by_id"][tid]["nll"])) for tid in unseen_ids],
            [Fraction(str(aligned_b["oss_by_id"][tid]["nll"])) for tid in unseen_ids],
        )

    if repo_by_tid:
        all_tids = [str(x["task_id"]) for x in aligned_a["oss_items"]]
        for label, tids in (("repo_clustered_nll_all", all_tids), ("repo_clustered_nll_unseen", list(unseen_ids))):
            if not tids:
                continue
            by_repo: dict[str, list[str]] = defaultdict(list)
            for tid in tids:
                by_repo[repo_by_tid.get(tid, tid)].append(tid)
            repos = sorted(by_repo)
            ra, rc, rd, rb = [], [], [], []
            for repo in repos:
                ts = by_repo[repo]
                n_r = Fraction(len(ts))
                ra.append(sum((Fraction(str(aligned_a["oss_by_id"][t]["nll"])) for t in ts), Fraction(0)) / n_r)
                rc.append(sum((Fraction(str(aligned_c["oss_by_id"][t]["nll"])) for t in ts), Fraction(0)) / n_r)
                rd.append(sum((Fraction(str(aligned_d["oss_by_id"][t]["nll"])) for t in ts), Fraction(0)) / n_r)
                rb.append(sum((Fraction(str(aligned_b["oss_by_id"][t]["nll"])) for t in ts), Fraction(0)) / n_r)
            res = _run_three(ra, rc, rd, rb)
            res["n_repositories"] = len(repos)
            out[label] = res
    return out


def _compute_control_wins_summary(
    summaries: Mapping[str, Mapping[str, Any]],
    exact_by_arm: Mapping[str, Mapping[str, Fraction]],
    *,
    has_arm4e: bool,
) -> dict[str, Any]:
    """Dynamically summarize every metric where a control arm (4a or 4c) beats projected arms (4d, 4e, 4b)."""
    projected = ["arm4d_wonm_v3_scale100", "arm4b_stress_wonm_v3_hlr"]
    if has_arm4e:
        projected.insert(1, "arm4e_wonm_v3_scale100_clamped")
    controls = ["arm4a_stress_naive_hlr", "arm4c_naive_scale085"]

    metrics_spec: list[tuple[str, str, bool]] = [
        ("oss53_macro_nll", "OSS-53 Macro NLL", True),
        ("oss53_micro_nll", "OSS-53 Micro NLL", True),
        ("unseen_repo_macro_nll", "Unseen-Repo 49 Macro NLL", True),
        ("oss53_micro_added_nll", "OSS-53 Added-Line Micro NLL", True),
        ("oss53_macro_added_nll", "OSS-53 Added-Line Macro NLL", True),
        ("oss53_micro_top1_acc_pct", "OSS-53 Token-Weighted Micro Diff Top-1 Acc", False),
        ("oss53_macro_top1_acc_pct", "OSS-53 Task-Weighted Macro Diff Top-1 Acc", False),
        ("oss53_micro_added_acc_pct", "OSS-53 Token-Weighted Micro Added Top-1 Acc", False),
        ("oss53_macro_added_acc_pct", "OSS-53 Task-Weighted Macro Added Top-1 Acc", False),
        ("humaneval_pct", "HumanEval-164 Pass Rate", False),
        ("gsm8k_pct", "GSM8K-100 Pass Rate", False),
        ("dpo7_reward_margin", "DPO-7 Implicit Reward Margin (in-sample)", False),
        ("dpo7_tok_margin", "DPO-7 Raw Token Log-Prob Margin (in-sample)", False),
        ("dpo7_raw_wins", "DPO-7 Raw Preference Wins /7 (in-sample)", False),
    ]

    wins_by_control: dict[str, list[dict[str, Any]]] = {c: [] for c in controls}
    for key, label, lower_better in metrics_spec:
        if any(key not in exact_by_arm[a] for a in controls + projected):
            continue
        for ctrl in controls:
            vc = exact_by_arm[ctrl][key]
            beaten: list[str] = []
            tied: list[str] = []
            for p_arm in projected:
                vp = exact_by_arm[p_arm][key]
                if (vc < vp) if lower_better else (vc > vp):
                    beaten.append(p_arm)
                elif vc == vp:
                    tied.append(p_arm)
            if beaten:
                wins_by_control[ctrl].append(
                    {
                        "metric": key,
                        "label": label,
                        "control_value": round(float(vc), 6),
                        "beats_projected_arms": beaten,
                        "ties_projected_arms": tied,
                        "beats_all_projected": len(beaten) == len(projected),
                    }
                )

    c4_vs_base_he = summaries["arm4c_naive_scale085"]["humaneval_mcnemar_vs_base"]
    return {
        "projected_arms": projected,
        "wins_by_control": wins_by_control,
        "arm4c_vs_base_humaneval_discordance": {
            "a_only_base_only": c4_vs_base_he["a_only"],
            "b_only_4c_only": c4_vs_base_he["b_only"],
            "delta_passed": c4_vs_base_he["delta_passed"],
        },
    }


def _build_dataset_provenance_audit(
    data_dir: Path,
    *,
    sample_receipt: Mapping[str, Any],
    wonm_receipt: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not data_dir.is_dir():
        return None
    oss_task_ids = [str(x["task_id"]) for x in sample_receipt["eval_heldout_oss_53"]["per_item"]]
    split = analyze_dataset_split(data_dir, heldout_task_ids=oss_task_ids)
    if split is None:
        return None

    sft_path = data_dir / "verified_sft.jsonl"
    dpo_path = data_dir / "paired_dpo.jsonl"
    manifest_path = data_dir / "spark_arm64_gate4_verified_v1.jsonl"

    sft_rows = [json.loads(ln) for ln in sft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dpo_rows = [json.loads(ln) for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    manifest_rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_ids = sorted({str(r["task_id"]) for r in sft_rows} | {str(r["task_id"]) for r in dpo_rows})
    heldout_ids = sorted(str(r["task_id"]) for r in manifest_rows if str(r["task_id"]) not in set(train_ids))
    unseen_ids = sorted(split["strictly_unseen_repo_task_ids"])

    local_file_sha256: dict[str, str] = {}
    for fname in (
        "verified_sft.jsonl",
        "paired_dpo.jsonl",
        "spark_arm64_gate4_verified_v1.jsonl",
        "gsm8k_test.parquet",
        "gsm8k_train.parquet",
    ):
        fpath = data_dir / fname
        if fpath.is_file():
            local_file_sha256[f"data/{fname}"] = _sha256_file(fpath)

    dp = sample_receipt.get("data_provenance") or {}
    cal_sha = (((wonm_receipt or {}).get("wonm_v3") or {}).get("calibration") or {}).get("calibration_dataset_sha256")
    return {
        "split": {
            "manifest_total_tasks": split["manifest_total_tasks"],
            "sft_trajectories": split["sft_trajectories"],
            "dpo_pairs": split["dpo_pairs"],
            "dpo_unique_task_ids": split["dpo_unique_task_ids"],
            "dpo_subset_of_sft_tasks": split["dpo_subset_of_sft_tasks"],
            "train_unique_task_ids": len(train_ids),
            "heldout_oss_tasks": len(heldout_ids),
            "train_heldout_task_id_overlap": split["train_heldout_task_id_overlap"],
            "heldout_unique_repos": split["heldout_unique_repos"],
            "strictly_unseen_repo_task_count": split["strictly_unseen_repo_task_count"],
            "strictly_unseen_repo_count": split["strictly_unseen_repo_count"],
            "overlapping_repos": split["overlapping_repos"],
            "total_diff_tokens": sample_receipt["eval_heldout_oss_53"]["total_diff_tokens"],
            "total_added_tokens": sample_receipt["eval_heldout_oss_53"]["total_added_tokens"],
        },
        "receipt_recorded_digests": {
            "humaneval_case_ids_sha256": dp.get("humaneval_case_ids_sha256"),
            "gsm8k_case_ids_sha256": dp.get("gsm8k_case_ids_sha256"),
            "calibration_dataset_sha256": cal_sha,
        },
        "local_posthoc_file_sha256": local_file_sha256,
        "local_posthoc_split_sha256": {
            "sorted_train_ids_sha256": _sha256_compact_json_list(train_ids),
            "sorted_heldout_ids_sha256": _sha256_compact_json_list(heldout_ids),
            "sorted_unseen_repo_task_ids_sha256": _sha256_compact_json_list(unseen_ids),
        },
        "attestation_scope": (
            "Receipts record counts and ordered case-ID digests for HumanEval-164, GSM8K-100, and the 16-prompt "
            "calibration set, but omit runtime full-file hashes for verified_sft.jsonl, paired_dpo.jsonl, "
            "spark_arm64_gate4_verified_v1.jsonl, and the runtime OSS split. Post-hoc local file and split SHA-256 "
            "digests verify the local copies currently on disk and cannot retrospectively attest the exact bytes read "
            "by an earlier runner. HumanEval source parquet and generated completions are not stored in data/."
        ),
    }


def analyze_causal_model(
    *,
    model_slug: str,
    orig_suite_dir: Path,
    causal_dir: Path,
    data_dir: Path,
) -> dict[str, Any]:
    """Analyze the 4-arm (or 5-arm with arm4e) seed-42 factorial experiment for one model."""
    base = _load_receipt(orig_suite_dir / "arm0_base_receipt.json")
    arm4a = _load_receipt(orig_suite_dir / "arm4a_stress_naive_hlr_receipt.json")
    arm4b = _load_receipt(orig_suite_dir / "arm4b_stress_wonm_v3_hlr_receipt.json")
    arm4c = _load_receipt(causal_dir / "arm4c_naive_scale085_receipt.json")
    arm4d = _load_receipt(causal_dir / "arm4d_wonm_v3_scale100_receipt.json")
    arm4e_path = causal_dir / "arm4e_wonm_v3_scale100_clamped_receipt.json"
    arm4e = _load_receipt(arm4e_path) if arm4e_path.is_file() else None

    oss_task_ids = [str(x["task_id"]) for x in base["eval_heldout_oss_53"]["per_item"]]
    split = analyze_dataset_split(data_dir, heldout_task_ids=oss_task_ids) if data_dir.is_dir() else None
    unseen_ids = sorted(split["strictly_unseen_repo_task_ids"]) if split else []

    repo_by_tid: dict[str, str] = {}
    manifest_path = data_dir / "spark_arm64_gate4_verified_v1.jsonl"
    if manifest_path.is_file():
        for ln in manifest_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                repo_by_tid[str(row["task_id"])] = str(row.get("repo_slug") or "")

    raw_map: dict[str, dict[str, Any]] = {
        "arm0_base": base,
        "arm4a_stress_naive_hlr": arm4a,
        "arm4c_naive_scale085": arm4c,
        "arm4d_wonm_v3_scale100": arm4d,
        "arm4b_stress_wonm_v3_hlr": arm4b,
    }
    arm_order = [
        "arm0_base",
        "arm4a_stress_naive_hlr",
        "arm4c_naive_scale085",
        "arm4d_wonm_v3_scale100",
    ]
    if arm4e is not None:
        raw_map["arm4e_wonm_v3_scale100_clamped"] = arm4e
        arm_order.append("arm4e_wonm_v3_scale100_clamped")
    arm_order.append("arm4b_stress_wonm_v3_hlr")

    base_aligned = _extract_aligned_arm(base, base, label=f"{model_slug}.arm0_base")
    aligned: dict[str, dict[str, Any]] = {"arm0_base": base_aligned}
    summaries: dict[str, dict[str, Any]] = {}
    exact_by_arm: dict[str, dict[str, Fraction]] = {}
    for name in arm_order:
        if name != "arm0_base":
            aligned[name] = _extract_aligned_arm(raw_map[name], base, label=f"{model_slug}.{name}")
        exact_by_arm[name] = _compute_exact_item_metrics(aligned[name], unseen_ids=unseen_ids)
        summaries[name] = _summarize_arm_metrics(
            aligned[name], base_aligned, arm_label=name, unseen_ids=unseen_ids
        )

    # STRICTLY NO cross-arm leak substitution onto arm4a!
    # arm4a retains leak_measurement_status == "unmeasured_legacy_runner" and None leak fields.

    s4a = summaries["arm4a_stress_naive_hlr"]
    s4c = summaries["arm4c_naive_scale085"]
    s4d = summaries["arm4d_wonm_v3_scale100"]
    s4b = summaries["arm4b_stress_wonm_v3_hlr"]
    s4e = summaries.get("arm4e_wonm_v3_scale100_clamped")

    # Observed pre-consolidation trajectory comparison (legacy vs new runner + shared-state arm4e)
    trajectory_comparison: dict[str, Any] = {
        "naive_4c_precons_vs_4a_final": {
            "arm4a_final_lora_b_total": s4a["lora_b_norm_total"],
            "arm4c_pre_cons_lora_b_total": s4c["lora_b_norm_before_cons"],
            "abs_diff": round(
                abs(float(s4a["lora_b_norm_total"] or 0.0) - float(s4c["lora_b_norm_before_cons"] or 0.0)), 6
            ),
            "arm4a_sft_last4": s4a["sft_loss_last4_mean"],
            "arm4c_sft_last4": s4c["sft_loss_last4_mean"],
            "shared_trained_state": False,
        },
        "wonm_4d_precons_vs_4b_precons": {
            "arm4b_pre_cons_lora_b_total": s4b["lora_b_norm_before_cons"],
            "arm4d_pre_cons_lora_b_total": s4d["lora_b_norm_before_cons"],
            "abs_diff": round(
                abs(float(s4b["lora_b_norm_before_cons"] or 0.0) - float(s4d["lora_b_norm_before_cons"] or 0.0)), 6
            ),
            "arm4b_sft_last4": s4b["sft_loss_last4_mean"],
            "arm4d_sft_last4": s4d["sft_loss_last4_mean"],
            "shared_trained_state": False,
        },
    }
    if s4e is not None:
        trajectory_comparison["wonm_4e_vs_4d_shared_parent"] = {
            "chained_from_arm": s4e["chained_from_arm"],
            "arm4d_pre_cons_lora_b_total": s4d["lora_b_norm_before_cons"],
            "arm4e_pre_cons_lora_b_total": s4e["lora_b_norm_before_cons"],
            "abs_diff": round(
                abs(float(s4d["lora_b_norm_before_cons"] or 0.0) - float(s4e["lora_b_norm_before_cons"] or 0.0)), 6
            ),
            "shared_trained_state": True,
            "is_independent_training_replicate": False,
        }

    is_all_new_runner = s4a["receipt_tier"] == "new" and s4b["receipt_tier"] == "new"
    cross_or_same_ctype = (
        "observed_seed42_same_runner_package" if is_all_new_runner else "observed_seed42_cross_runner_package"
    )
    pair_4b_4a_ctype = (
        "observed_seed42_same_runner_package" if is_all_new_runner else "observed_seed42_legacy_package"
    )
    runner_label_ab = "new-runner" if is_all_new_runner else "legacy"
    cross_prefix = "Same-runner" if is_all_new_runner else "Cross-runner"
    traj_mix = "separate same-runner training trajectories" if is_all_new_runner else "legacy vs new trajectory"
    wonm_traj_mix = (
        "separate same-runner WONM training trajectories" if is_all_new_runner else "legacy vs new WONM trajectory"
    )

    # Exact pairwise contrasts with explicit scope tags
    pair_specs: list[tuple[str, str, str, str, str]] = [
        (
            "4c_vs_4a_cons085_clamp_vs_naive_pkg",
            "arm4a_stress_naive_hlr",
            "arm4c_naive_scale085",
            cross_or_same_ctype,
            f"{cross_prefix} seed-42 package contrast bundling 0.85 EMA scale, norm clamping, and {traj_mix}",
        ),
        (
            "4d_vs_4a_wonm_pkg_scale100_unclamped_vs_naive",
            "arm4a_stress_naive_hlr",
            "arm4d_wonm_v3_scale100",
            cross_or_same_ctype,
            f"{cross_prefix} seed-42 package contrast comparing WONM v3 (proj+Fisher, scale=1.00, unclamped) vs {runner_label_ab} naive",
        ),
        (
            "4b_vs_4c_wonm_pkg_vs_naive_given_cons085_clamp",
            "arm4c_naive_scale085",
            "arm4b_stress_wonm_v3_hlr",
            cross_or_same_ctype,
            f"{cross_prefix} seed-42 package contrast with 0.85 EMA and norm clamping active on both arms",
        ),
        (
            "4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp",
            "arm4c_naive_scale085",
            "arm4d_wonm_v3_scale100",
            "observed_seed42_same_runner_package",
            "Same-runner seed-42 package contrast switching WONM v3, EMA scale (1.00 vs 0.85), and clamping (OFF vs ON)",
        ),
        (
            "4b_vs_4d_cons085_clamp_vs_unclamped_given_wonm",
            "arm4d_wonm_v3_scale100",
            "arm4b_stress_wonm_v3_hlr",
            cross_or_same_ctype,
            f"{cross_prefix} seed-42 package contrast bundling 0.85 EMA, clamping, and {wonm_traj_mix}",
        ),
        (
            "4b_vs_4a_full_wonm_cons_pkg_vs_naive",
            "arm4a_stress_naive_hlr",
            "arm4b_stress_wonm_v3_hlr",
            pair_4b_4a_ctype,
            f"{'Same-runner' if is_all_new_runner else 'Legacy-runner'} seed-42 full treatment package (WONM v3 + 0.85 EMA + clamping) vs naive",
        ),
    ]
    if arm4e is not None:
        pair_specs.extend(
            [
                (
                    "4e_vs_4d_shared_state_clamp_only_at_scale100",
                    "arm4d_wonm_v3_scale100",
                    "arm4e_wonm_v3_scale100_clamped",
                    "exact_shared_trajectory",
                    "Exact shared-trajectory post-training contrast restoring identical arm4d pre-consolidation weights and isolating norm clamping at scale=1.00",
                ),
                (
                    "4b_vs_4e_legacy_scale085_vs_new_scale100_clamped",
                    "arm4e_wonm_v3_scale100_clamped",
                    "arm4b_stress_wonm_v3_hlr",
                    cross_or_same_ctype,
                    f"{cross_prefix} seed-42 package contrast mixing EMA scale (0.85 vs 1.00) with {'separate same-runner training trajectories' if is_all_new_runner else 'legacy vs new training trajectory'}",
                ),
                (
                    "4e_vs_4a_wonm_clamped_scale100_vs_naive",
                    "arm4a_stress_naive_hlr",
                    "arm4e_wonm_v3_scale100_clamped",
                    cross_or_same_ctype,
                    f"{cross_prefix} seed-42 package contrast comparing WONM v3 + clamp at scale=1.00 vs {runner_label_ab} naive",
                ),
                (
                    "4e_vs_4c_wonm_clamped_scale100_vs_naive_cons085_clamp",
                    "arm4c_naive_scale085",
                    "arm4e_wonm_v3_scale100_clamped",
                    "observed_seed42_same_runner_package",
                    "Same-runner seed-42 package contrast switching both WONM v3 and EMA scale (1.00 vs 0.85) with clamping ON",
                ),
            ]
        )

    comparisons = {
        label: _compare_pair(
            aligned[a],
            aligned[b],
            a_name=a,
            b_name=b,
            unseen_ids=unseen_ids,
            contrast_type=ctype,
            contrast_note=cnote,
        )
        for label, a, b, ctype, cnote in pair_specs
    }

    # Exact 2x2 factorial decomposition directly from unrounded Fraction per-item values
    # Factor W = WONM v3 package (grad proj + Fisher damping/anchor + post-step/final proj)
    # Factor C = 0.85 EMA scaling + Frobenius/norm clamping package
    def _factorial_2x2(key: str) -> tuple[dict[str, float], dict[str, float]]:
        va = exact_by_arm["arm4a_stress_naive_hlr"][key]
        vc = exact_by_arm["arm4c_naive_scale085"][key]
        vd = exact_by_arm["arm4d_wonm_v3_scale100"][key]
        vb = exact_by_arm["arm4b_stress_wonm_v3_hlr"][key]
        total_delta = vb - va
        wonm_unclamped = vd - va
        cons_on_naive = vc - va
        wonm_given_cons = vb - vc
        cons_given_wonm = vb - vd
        main_wonm = (wonm_unclamped + wonm_given_cons) / Fraction(2)
        main_cons = (cons_on_naive + cons_given_wonm) / Fraction(2)
        interaction = wonm_given_cons - wonm_unclamped  # == (b - c) - (d - a) == b - c - d + a
        raw_map_f: dict[str, Fraction] = {
            "arm4a": va,
            "arm4c": vc,
            "arm4d": vd,
            "arm4b": vb,
            "total_4b_minus_4a": total_delta,
            "wonm_pkg_unclamped_4d_minus_4a": wonm_unclamped,
            "cons_pkg_on_naive_4c_minus_4a": cons_on_naive,
            "wonm_pkg_given_cons_4b_minus_4c": wonm_given_cons,
            "cons_pkg_given_wonm_4b_minus_4d": cons_given_wonm,
            "main_effect_wonm_pkg": main_wonm,
            "main_effect_cons_pkg": main_cons,
            "interaction_wonm_x_cons": interaction,
        }
        if arm4e is not None:
            ve = exact_by_arm["arm4e_wonm_v3_scale100_clamped"][key]
            raw_map_f["arm4e"] = ve
            raw_map_f["shared_state_clamp_only_4e_minus_4d"] = ve - vd
            raw_map_f["legacy_scale085_vs_new_clamped_4b_minus_4e"] = vb - ve
        rounded_d = {k: round(float(v), 6) for k, v in raw_map_f.items()}
        exact_d = {k: float(v) for k, v in raw_map_f.items()}
        return rounded_d, exact_d

    factorial_keys = [
        "oss53_macro_nll",
        "oss53_micro_nll",
        "oss53_micro_added_nll",
        "oss53_macro_added_nll",
        "oss53_micro_top1_acc_pct",
        "oss53_macro_top1_acc_pct",
        "oss53_micro_added_acc_pct",
        "oss53_macro_added_acc_pct",
        "humaneval_pct",
        "gsm8k_pct",
        "dpo7_reward_margin",
        "dpo7_tok_margin",
        "dpo7_implicit_wins",
        "dpo7_raw_wins",
    ]
    if unseen_ids:
        factorial_keys.append("unseen_repo_macro_nll")
    factorial: dict[str, dict[str, float]] = {}
    factorial_exact: dict[str, dict[str, float]] = {}
    for k in factorial_keys:
        factorial[k], factorial_exact[k] = _factorial_2x2(k)

    # Exact item-level and repository-clustered factorial Wilcoxon tests
    factorial_exact_tests = _factorial_item_wilcoxon(
        aligned["arm4a_stress_naive_hlr"],
        aligned["arm4c_naive_scale085"],
        aligned["arm4d_wonm_v3_scale100"],
        aligned["arm4b_stress_wonm_v3_hlr"],
        unseen_ids=unseen_ids,
        repo_by_tid=repo_by_tid,
    )

    # Model-level architecture, LoRA, and hyperparameter metadata (strictly from receipts)
    hp_d = arm4d.get("hyperparameters") or {}
    hp_c = arm4c.get("hyperparameters") or {}
    hp_e = (arm4e or {}).get("hyperparameters") or {}
    prov_d = arm4d.get("provenance") or {}
    cons_b = ((arm4b.get("wonm_v3") or {}).get("consolidation_summary") or {})
    trained_summaries = [summaries[n] for n in arm_order if n != "arm0_base"]
    lora_numels = {s["peft_trainable_numel"] for s in trained_summaries if s["peft_trainable_numel"] is not None}
    lora_mods = {s["peft_module_count"] for s in trained_summaries if s["peft_module_count"] is not None}
    assert len(lora_numels) <= 1 and len(lora_mods) <= 1, (
        f"Inconsistent LoRA counts within {model_slug}: numels={lora_numels}, mods={lora_mods}"
    )

    new_recs = [arm4c, arm4d] + ([arm4e] if arm4e is not None else [])
    new_revs = {r.get("base_revision") for r in new_recs}
    new_shas = {r.get("runner_sha256") for r in new_recs}
    assert len(new_revs) == 1 and len(new_shas) == 1, (
        f"Inconsistent new-runner provenance within {model_slug}: revs={new_revs}, shas={new_shas}"
    )

    model_config = {
        "trainable_lora_params": s4d["peft_trainable_numel"],
        "trainable_lora_pct": s4d["peft_trainable_pct"],
        "adapted_modules": s4d["peft_module_count"],
        "lora_ab_tensors": s4d["lora_ab_tensors"],
        "lora_r": hp_d.get("lora_r", hp_c.get("lora_r")),
        "lora_alpha": hp_d.get("lora_alpha", hp_c.get("lora_alpha")),
        "lora_dropout": hp_d.get("lora_dropout", hp_c.get("lora_dropout")),
        "lora_target_suffixes": hp_d.get("lora_target_suffixes", hp_c.get("lora_target_suffixes")),
        "steps": s4d["steps"],
        "lr": s4d["lr"],
        "grad_accum": s4d["grad_accum"],
        "applied_sft_microbatches": s4d["applied_sft_microbatches"],
        "applied_dpo_microbatches": s4d["applied_dpo_microbatches"],
        "optimizer_actual": s4d["optimizer_actual"],
        "optimizer_fallback": s4d["optimizer_fallback"],
        "weight_decay": hp_d.get("weight_decay"),
        "grad_clip_max_norm": hp_d.get("grad_clip_max_norm"),
        "dpo_beta": hp_d.get("dpo_beta"),
        "dpo_kl_scale": hp_d.get("dpo_kl_scale"),
        "wonm_rank_ratio": hp_d.get("wonm_rank_ratio"),
        "wonm_fisher_damping": hp_d.get("wonm_fisher_damping"),
        "wonm_fisher_anchor_lambda": hp_d.get("wonm_fisher_anchor_lambda"),
        "wonm_hook_call_count": s4d["wonm_hook_call_count"],
        "wonm_post_step_projection_count": s4d["wonm_post_step_projection_count"],
        "max_frobenius_drift": hp_c.get("max_frobenius_drift", hp_e.get("max_frobenius_drift", cons_b.get("max_frobenius_drift"))),
        "max_abs_lora_b_norm": hp_c.get("max_abs_lora_b_norm", hp_e.get("max_abs_lora_b_norm", cons_b.get("max_abs_lora_b_norm"))),
        "max_seq_tokens": hp_d.get("max_seq_tokens"),
        "eval_batch_size": hp_d.get("eval_batch_size"),
        "he_max_new_tokens": hp_d.get("he_max_new_tokens"),
        "gsm_max_new_tokens": hp_d.get("gsm_max_new_tokens"),
        "decoding_mode": hp_d.get("decoding_mode"),
        "padding_side": hp_d.get("padding_side"),
        "disable_thinking": hp_d.get("disable_thinking"),
    }

    legacy_arms_list = [n for n in arm_order if summaries[n]["receipt_tier"] == "legacy"]
    provenance_scope = {
        "new_runner_base_revision": next(iter(new_revs)),
        "new_runner_sha256": next(iter(new_shas)),
        "new_runner_arms": [
            n for n in arm_order if summaries[n]["receipt_tier"] == "new"
        ],
        "legacy_runner_arms": legacy_arms_list,
        "legacy_missing_runner_sha256": bool(legacy_arms_list)
        and all(summaries[n]["runner_sha256"] is None for n in legacy_arms_list),
        "legacy_missing_base_revision": bool(legacy_arms_list)
        and all(summaries[n]["base_revision"] is None for n in legacy_arms_list),
        "train_rlvr_recipe_sha256": prov_d.get("train_rlvr_recipe_sha256"),
        "eval_retention_sha256": prov_d.get("eval_retention_sha256"),
        "calibration_dataset_sha256": ((arm4d.get("wonm_v3") or {}).get("calibration") or {}).get(
            "calibration_dataset_sha256"
        ),
    }

    control_wins = _compute_control_wins_summary(summaries, exact_by_arm, has_arm4e=(arm4e is not None))

    return {
        "model_slug": model_slug,
        "model_id": base["model_id"],
        "quantization": base["quantization"],
        "seed": 42,
        "new_runner_base_revision": provenance_scope["new_runner_base_revision"],
        "new_runner_sha256": provenance_scope["new_runner_sha256"],
        "model_config": model_config,
        "provenance_scope": provenance_scope,
        "arm_order": arm_order,
        "arms": [summaries[name] for name in arm_order],
        "pre_consolidation_trajectory_comparison": trajectory_comparison,
        "comparisons": comparisons,
        "factorial_2x2": factorial,
        "factorial_2x2_exact": factorial_exact,
        "factorial_exact_tests": factorial_exact_tests,
        "control_wins_summary": control_wins,
    }


def analyze_multiseed_pair(
    *,
    label: str,
    model_id: str,
    quantization: str,
    arm_a_name: str,
    arm_b_name: str,
    base_receipt_path: Path,
    seed_dirs: Mapping[int, Path | tuple[Path, Path]],
    data_dir: Path,
) -> dict[str, Any]:
    """Analyze matched arm pair (A vs B) across independent training seeds (42, 43, 44)."""
    base = _load_receipt(base_receipt_path)
    base_aligned = _extract_aligned_arm(base, base, label=f"{label}.base")
    base_exact = _compute_exact_item_metrics(base_aligned)
    oss_task_ids = [str(x["task_id"]) for x in base["eval_heldout_oss_53"]["per_item"]]
    split = analyze_dataset_split(data_dir, heldout_task_ids=oss_task_ids) if data_dir.is_dir() else None
    unseen_ids = sorted(split["strictly_unseen_repo_task_ids"]) if split else []

    per_seed: list[dict[str, Any]] = []
    aligned_by_seed: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
    exact_by_seed: dict[int, tuple[dict[str, Fraction], dict[str, Fraction]]] = {}

    for seed in sorted(seed_dirs):
        s_entry = seed_dirs[seed]
        dir_a, dir_b = s_entry if isinstance(s_entry, tuple) else (s_entry, s_entry)
        rec_a = _load_receipt(dir_a / f"{arm_a_name}_receipt.json")
        rec_b = _load_receipt(dir_b / f"{arm_b_name}_receipt.json")
        assert int(rec_a["seed"]) == seed and int(rec_b["seed"]) == seed, (
            f"Seed mismatch in {s_entry}: expected {seed}, got a={rec_a['seed']}, b={rec_b['seed']}"
        )
        ca = _extract_aligned_arm(rec_a, base, label=f"{label}.s{seed}.{arm_a_name}")
        cb = _extract_aligned_arm(rec_b, base, label=f"{label}.s{seed}.{arm_b_name}")
        aligned_by_seed[seed] = (ca, cb)
        ea = _compute_exact_item_metrics(ca, unseen_ids=unseen_ids)
        eb = _compute_exact_item_metrics(cb, unseen_ids=unseen_ids)
        exact_by_seed[seed] = (ea, eb)

        sa = _summarize_arm_metrics(ca, base_aligned, arm_label=arm_a_name, unseen_ids=unseen_ids)
        sb = _summarize_arm_metrics(cb, base_aligned, arm_label=arm_b_name, unseen_ids=unseen_ids)
        cmp = _compare_pair(
            ca,
            cb,
            a_name=arm_a_name,
            b_name=arm_b_name,
            unseen_ids=unseen_ids,
            contrast_type="matched_seed_pair",
            contrast_note=f"Matched seed={seed} comparison",
        )
        per_seed.append(
            {
                "seed": seed,
                "dir": str(dir_a) if dir_a == dir_b else f"{dir_a} and {dir_b}",
                "arm_a": sa,
                "arm_b": sb,
                "comparison": cmp,
            }
        )

    seeds_sorted = sorted(seed_dirs)
    n_seeds = len(seeds_sorted)

    # Across-seed item-averaged exact tests (164 HE items, 100 GSM items, 53 OSS tasks)
    he_item_rate_a = [
        Fraction(sum(int(aligned_by_seed[s][0]["he"][i]) for s in seeds_sorted), n_seeds)
        for i in range(len(base_aligned["he"]))
    ]
    he_item_rate_b = [
        Fraction(sum(int(aligned_by_seed[s][1]["he"][i]) for s in seeds_sorted), n_seeds)
        for i in range(len(base_aligned["he"]))
    ]
    he_item_avg_wilcoxon = exact_wilcoxon_signed_rank(he_item_rate_a, he_item_rate_b)

    gsm_item_rate_a = [
        Fraction(sum(int(aligned_by_seed[s][0]["gsm"][i]) for s in seeds_sorted), n_seeds)
        for i in range(len(base_aligned["gsm"]))
    ]
    gsm_item_rate_b = [
        Fraction(sum(int(aligned_by_seed[s][1]["gsm"][i]) for s in seeds_sorted), n_seeds)
        for i in range(len(base_aligned["gsm"]))
    ]
    gsm_item_avg_wilcoxon = exact_wilcoxon_signed_rank(gsm_item_rate_a, gsm_item_rate_b)

    # Pooled paired trial McNemar (explicitly labeled as pooled across seeds alongside item-independent test)
    pooled_he_a = [v for s in seeds_sorted for v in aligned_by_seed[s][0]["he"]]
    pooled_he_b = [v for s in seeds_sorted for v in aligned_by_seed[s][1]["he"]]
    pooled_gsm_a = [v for s in seeds_sorted for v in aligned_by_seed[s][0]["gsm"]]
    pooled_gsm_b = [v for s in seeds_sorted for v in aligned_by_seed[s][1]["gsm"]]
    pooled_he_mcnemar = exact_mcnemar(pooled_he_a, pooled_he_b)
    pooled_gsm_mcnemar = exact_mcnemar(pooled_gsm_a, pooled_gsm_b)

    # Task-level multi-seed mean NLL and Task-Weighted Macro Diff Top-1 Acc
    n_oss = len(base_aligned["oss_nll"])
    mean_nll_a = [
        float(sum((aligned_by_seed[s][0]["oss_nll_exact"][i] for s in seeds_sorted), Fraction(0)) / Fraction(n_seeds))
        for i in range(n_oss)
    ]
    mean_nll_b = [
        float(sum((aligned_by_seed[s][1]["oss_nll_exact"][i] for s in seeds_sorted), Fraction(0)) / Fraction(n_seeds))
        for i in range(n_oss)
    ]
    oss53_avg_nll = paired_continuous_stats(mean_nll_a, mean_nll_b)

    mean_acc_a = [
        float(
            sum(
                (Fraction(aligned_by_seed[s][0]["oss_diff_hits"][i], aligned_by_seed[s][0]["oss_n_tokens"][i]) for s in seeds_sorted),
                Fraction(0),
            )
            / Fraction(n_seeds)
        )
        for i in range(n_oss)
    ]
    mean_acc_b = [
        float(
            sum(
                (Fraction(aligned_by_seed[s][1]["oss_diff_hits"][i], aligned_by_seed[s][1]["oss_n_tokens"][i]) for s in seeds_sorted),
                Fraction(0),
            )
            / Fraction(n_seeds)
        )
        for i in range(n_oss)
    ]
    oss53_avg_acc = paired_continuous_stats(mean_acc_a, mean_acc_b)

    unseen_avg_nll = None
    if unseen_ids:
        u_a = [
            float(
                sum((Fraction(str(aligned_by_seed[s][0]["oss_by_id"][tid]["nll"])) for s in seeds_sorted), Fraction(0))
                / Fraction(n_seeds)
            )
            for tid in unseen_ids
        ]
        u_b = [
            float(
                sum((Fraction(str(aligned_by_seed[s][1]["oss_by_id"][tid]["nll"])) for s in seeds_sorted), Fraction(0))
                / Fraction(n_seeds)
            )
            for tid in unseen_ids
        ]
        unseen_avg_nll = paired_continuous_stats(u_a, u_b)

    # All across-seed means and SDs computed from unrounded per-seed exact Fraction values
    agg = {
        "n_seeds": n_seeds,
        "seeds": seeds_sorted,
        "base_humaneval_pct": round(float(base_exact["humaneval_pct"]), 6),
        "base_gsm8k_pct": round(float(base_exact["gsm8k_pct"]), 6),
        "base_oss53_micro_nll": round(float(base_exact["oss53_micro_nll"]), 6),
        "base_oss53_macro_nll": round(float(base_exact["oss53_macro_nll"]), 6),
        "arm_a_humaneval_pct": _mean_sd([float(exact_by_seed[s][0]["humaneval_pct"]) for s in seeds_sorted]),
        "arm_b_humaneval_pct": _mean_sd([float(exact_by_seed[s][1]["humaneval_pct"]) for s in seeds_sorted]),
        "delta_humaneval_pp": _mean_sd(
            [float(exact_by_seed[s][1]["humaneval_pct"] - exact_by_seed[s][0]["humaneval_pct"]) for s in seeds_sorted]
        ),
        "arm_a_gsm8k_pct": _mean_sd([float(exact_by_seed[s][0]["gsm8k_pct"]) for s in seeds_sorted]),
        "arm_b_gsm8k_pct": _mean_sd([float(exact_by_seed[s][1]["gsm8k_pct"]) for s in seeds_sorted]),
        "delta_gsm8k_pp": _mean_sd(
            [float(exact_by_seed[s][1]["gsm8k_pct"] - exact_by_seed[s][0]["gsm8k_pct"]) for s in seeds_sorted]
        ),
        "arm_a_oss53_micro_nll": _mean_sd([float(exact_by_seed[s][0]["oss53_micro_nll"]) for s in seeds_sorted]),
        "arm_b_oss53_micro_nll": _mean_sd([float(exact_by_seed[s][1]["oss53_micro_nll"]) for s in seeds_sorted]),
        "delta_oss53_micro_nll": _mean_sd(
            [float(exact_by_seed[s][1]["oss53_micro_nll"] - exact_by_seed[s][0]["oss53_micro_nll"]) for s in seeds_sorted]
        ),
        "arm_a_oss53_macro_nll": _mean_sd([float(exact_by_seed[s][0]["oss53_macro_nll"]) for s in seeds_sorted]),
        "arm_b_oss53_macro_nll": _mean_sd([float(exact_by_seed[s][1]["oss53_macro_nll"]) for s in seeds_sorted]),
        "delta_oss53_macro_nll": _mean_sd(
            [float(exact_by_seed[s][1]["oss53_macro_nll"] - exact_by_seed[s][0]["oss53_macro_nll"]) for s in seeds_sorted]
        ),
        "arm_a_oss53_micro_top1_acc_pct": _mean_sd(
            [float(exact_by_seed[s][0]["oss53_micro_top1_acc_pct"]) for s in seeds_sorted]
        ),
        "arm_b_oss53_micro_top1_acc_pct": _mean_sd(
            [float(exact_by_seed[s][1]["oss53_micro_top1_acc_pct"]) for s in seeds_sorted]
        ),
        "delta_oss53_micro_top1_acc_pp": _mean_sd(
            [
                float(exact_by_seed[s][1]["oss53_micro_top1_acc_pct"] - exact_by_seed[s][0]["oss53_micro_top1_acc_pct"])
                for s in seeds_sorted
            ]
        ),
        "arm_a_oss53_macro_top1_acc_pct": _mean_sd(
            [float(exact_by_seed[s][0]["oss53_macro_top1_acc_pct"]) for s in seeds_sorted]
        ),
        "arm_b_oss53_macro_top1_acc_pct": _mean_sd(
            [float(exact_by_seed[s][1]["oss53_macro_top1_acc_pct"]) for s in seeds_sorted]
        ),
        "delta_oss53_macro_top1_acc_pp": _mean_sd(
            [
                float(exact_by_seed[s][1]["oss53_macro_top1_acc_pct"] - exact_by_seed[s][0]["oss53_macro_top1_acc_pct"])
                for s in seeds_sorted
            ]
        ),
        "he_item_avg_exact_wilcoxon": he_item_avg_wilcoxon,
        "gsm_item_avg_exact_wilcoxon": gsm_item_avg_wilcoxon,
        "pooled_he_mcnemar": pooled_he_mcnemar,
        "pooled_gsm_mcnemar": pooled_gsm_mcnemar,
        "oss53_3seed_avg_nll_paired": oss53_avg_nll,
        "oss53_3seed_avg_acc_paired": oss53_avg_acc,
        "unseen_repo_3seed_avg_nll_paired": unseen_avg_nll,
    }

    return {
        "label": label,
        "model_id": model_id,
        "quantization": quantization,
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "per_seed": per_seed,
        "aggregate": agg,
    }


def _fmt_sci(val: float | None) -> str:
    if val is None:
        return "n/a"
    if abs(val) >= 0.01:
        return f"`{val:.4f}`"
    return f"`{val:.3e}`"


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val >= 1000.0:
        return f"`{val:,.1f}x`"
    if val >= 10.0:
        return f"`{val:.2f}x`"
    return f"`{val:.4f}x`"


def _fmt_exact_wilcoxon_raw(w_res: Mapping[str, Any]) -> str:
    p = float(w_res["exact_p"])
    m = int(w_res["n_nonzero"])
    w = float(w_res["w_stat"])
    if w == 0.0 and m > 0 and p < 1e-4:
        return f"`W=0`, exact `p = 2/2^{m} = {p:.6e}`"
    if p < 1e-4:
        return f"`W={w:.1f}`, exact `p = {p:.6e}`"
    return f"`W={w:.1f}`, exact `p = {p:.5f}`"


def _contrast_scope_badge(ctype: str) -> str:
    mapping = {
        "exact_shared_trajectory": "Exact shared trajectory",
        "observed_seed42_same_runner_package": "New-runner seed-42 package",
        "observed_seed42_legacy_package": "Legacy-runner seed-42 package",
        "observed_seed42_cross_runner_package": "Cross-runner seed-42 package",
    }
    return mapping.get(ctype, ctype)


def _short_arm(arm: str, *, is_all_new: bool = False) -> str:
    tag = "new-runner" if is_all_new else "legacy"
    return {
        "arm0_base": "0 (base)",
        "arm4a_stress_naive_hlr": f"4a ({tag} naive)",
        "arm4c_naive_scale085": "4c (naive 0.85+clamp)",
        "arm4d_wonm_v3_scale100": "4d (WONM scale 1.00)",
        "arm4e_wonm_v3_scale100_clamped": "4e (WONM scale 1.00 clamped)",
        "arm4b_stress_wonm_v3_hlr": f"4b ({tag} WONM 0.85+clamp)",
    }.get(arm, arm)


def _fmt_mem_pair(alloc: float | None, reserved: float | None) -> str:
    a_s = f"{alloc:.2f}" if alloc is not None else "n/a"
    r_s = f"{reserved:.2f}" if reserved is not None else "n/a"
    return f"`{a_s}` / `{r_s}` GiB"


def render_causal_and_multiseed_report(bundle: Mapping[str, Any]) -> str:
    """Render CAUSAL_AND_MULTISEED_REPORT.md strictly from computed statistics.

    Enforces zero em-dashes, zero semicolons, and zero unescaped pipe characters
    inside Markdown table headers or cells.
    """
    mem_sum = bundle.get("memory_summary") or {}
    max_alloc = mem_sum.get("max_peak_allocated_cuda_gib")
    max_res = mem_sum.get("max_peak_reserved_cuda_gib")
    n_res_over_12 = mem_sum.get("receipts_exceeding_12gib_reserved", 0)
    n_total_prov = mem_sum.get("total_audited_receipts", len(bundle.get("provenance_audit", [])))

    if max_alloc is not None and max_res is not None:
        hw_line = (
            f"**Hardware and CUDA Memory Qualification:** `freedom-win` NVIDIA GeForce RTX 3060 12 GB "
            f"(12,288 MiB device capacity, WSL2 CUDA). Across all `{n_total_prov}` audited receipts, "
            f"peak allocated CUDA memory remains below `12 GiB` (maximum `{max_alloc:.4f} GiB`). "
            f"However, peak reserved CUDA memory exceeds `12 GiB` on `{n_res_over_12}` of `{n_total_prov}` receipts "
            f"(maximum `{max_res:.4f} GiB`). PyTorch allocator counters do not establish peak physical GPU VRAM residency."
        )
    else:
        hw_line = (
            "**Hardware and CUDA Memory Qualification:** `freedom-win` NVIDIA GeForce RTX 3060 12 GB "
            "(12,288 MiB device capacity, WSL2 CUDA). Peak allocated and peak reserved CUDA memory are reported separately."
        )

    has_p2 = bool(bundle.get("multiseed_replication"))
    has_p3 = bool(bundle.get("third_architecture"))
    causal_models = bundle.get("causal_disentanglement") or []
    if causal_models:
        model_desc_list = [
            f"`{c['model_id']}` in `{str(c['quantization']).upper()}`"
            for c in causal_models
        ]
        if len(model_desc_list) == 1:
            models_joined = model_desc_list[0]
        elif len(model_desc_list) == 2:
            models_joined = f"{model_desc_list[0]} and {model_desc_list[1]}"
        else:
            models_joined = ", ".join(model_desc_list[:-1]) + f", and {model_desc_list[-1]}"
        scope_parts: list[str] = [
            f"Priority 1 analyzes a single training seed (`seed = 42`) across {len(causal_models)} model configurations "
            f"({models_joined}), where model family, parameter count, and quantization change across configurations.",
        ]
    else:
        scope_parts = [
            "Priority 1 seed-42 factorial configurations are pending in this snapshot.",
        ]
    if not has_p2:
        scope_parts.append(
            "Priority 2 multi-seed replication (`seeds = 42, 43, 44`) is pending in this snapshot, "
            "so no across-seed variance or standard deviation is available yet."
        )
    if not has_p3:
        scope_parts.append(
            "Priority 3 third-architecture validation (`Qwen/Qwen3-8B NF4`) is pending in this snapshot."
        )

    lines: list[str] = [
        "# Seed-42 Factorial Component Analysis and Multi-Seed Replication Report (`freedom-win` RTX 3060 12 GB)",
        "",
        f"**Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`  ",
        f"{hw_line}  ",
        f"**Inference Scope:** {' '.join(scope_parts)}  ",
        (
            "**Statistical Methods and Limitations:** Every Wilcoxon `p`-value is an exact two-sided sign-flip "
            "integer subset-sum DP probability (`analyze_ablation.py`, never asymptotic), and every binary retention "
            "comparison uses an exact two-sided McNemar binomial test. Held-out OSS-53 metrics are teacher-forced "
            "patch token NLL and next-token accuracy over `53` tasks spanning `48` repositories (`49` tasks across `44` "
            "strictly unseen repositories, `4` tasks from `4` training-overlapping repositories, `27,118` diff tokens, "
            "`9,478` added tokens) with no generated-patch execution pass rate. Task-level sign-flip tests are "
            "conditional on fixed `seed = 42` checkpoints, assume independent task signs, and are exploratory and "
            "unadjusted across arms and metrics. Retention `p > 0.05` does not establish equivalence or population "
            "non-inferiority. `DPO-7` evaluates the `7` training preference pairs (`3` unique training task IDs) "
            "as an in-sample margin-stability diagnostic rather than a held-out preference benchmark."
        ),
        "",
    ]

    # Executive Summary
    lines.append("## Executive Summary: Seed-42 Factorial Contrasts, Interactions, and Scope")
    lines.append("")
    lines.append(
        "This report separates the one **exact shared-trajectory post-training contrast** "
        "(`arm4e - arm4d`, restoring identical saved pre-consolidation `arm4d` weights to isolate enabling norm "
        "clamping at `scale = 1.00` with `WONM v3` active) from **observed `seed = 42` package contrasts** across "
        "legacy (`run_win_ablation.py`: `arm4a`, `arm4b`) and new (`run_causal_multiseed_ablation.py`: `arm4c`, "
        "`arm4d`, `arm4e`) runs that exhibit small pre-consolidation trajectory differences. Factor `W` (`WONM v3` "
        "package) bundles gradient projection, Fisher damping and anchoring, post-step displacement projection, "
        "and final reprojection (no arm isolates projection from Fisher). Factor `C` bundles `0.85` EMA shrinkage "
        "with Frobenius and `lora_B` norm clamping."
    )
    lines.append("")

    for cm in bundle.get("causal_disentanglement", []):
        fact_exec = cm.get("factorial_2x2_exact") or cm["factorial_2x2"]
        f_nll = fact_exec["oss53_macro_nll"]
        f_micro_acc = fact_exec["oss53_micro_top1_acc_pct"]
        f_macro_acc = fact_exec["oss53_macro_top1_acc_pct"]
        f_he = fact_exec["humaneval_pct"]
        c_4d_4a = cm["comparisons"]["4d_vs_4a_wonm_pkg_scale100_unclamped_vs_naive"]
        c_4b_4c = cm["comparisons"]["4b_vs_4c_wonm_pkg_vs_naive_given_cons085_clamp"]
        c_4c_4a = cm["comparisons"]["4c_vs_4a_cons085_clamp_vs_naive_pkg"]
        c_4d_4c = cm["comparisons"]["4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp"]
        c_4e_4d = cm["comparisons"].get("4e_vs_4d_shared_state_clamp_only_at_scale100")
        by_arm = {a["arm"]: a for a in cm["arms"]}
        a0 = by_arm["arm0_base"]
        a4c = by_arm["arm4c_naive_scale085"]
        a4d = by_arm["arm4d_wonm_v3_scale100"]
        a4b = by_arm["arm4b_stress_wonm_v3_hlr"]
        a4e = by_arm.get("arm4e_wonm_v3_scale100_clamped")

        e_clause = ""
        if c_4e_4d is not None and a4e is not None:
            e_clause = (
                f" Exact shared-trajectory clamp isolation (`4e - 4d` from identical pre-consolidation weights at `scale = 1.00`): "
                f"OSS-53 Macro NLL `{f_nll['shared_state_clamp_only_4e_minus_4d']:+.4f}` "
                f"(`{c_4e_4d['oss53_nll_paired']['n_b_lt_a']}/53` lower, {_fmt_p_wilcoxon(c_4e_4d['oss53_nll_paired'])}), "
                f"HumanEval `{a4d['humaneval_passed']} -> {a4e['humaneval_passed']}/164` (`{f_he['shared_state_clamp_only_4e_minus_4d']:+.2f} pp`), "
                f"GSM8K `{a4d['gsm8k_passed']} -> {a4e['gsm8k_passed']}/100`."
            )

        best_nll_arm = min(cm["arms"], key=lambda x: x["oss53_macro_nll"])
        cm_all_new = not bool((cm.get("provenance_scope") or {}).get("legacy_runner_arms"))
        ab_adj = "new-runner" if cm_all_new else "legacy"
        lines.append(
            f"- **Seed-42 Factorial Package Analysis for `{cm['model_id']}` (`{cm['quantization'].upper()}`, `lr = 2e-4`, `40` steps, `seed = 42`):** "
            f"A strong `2x2` factorial interaction governs held-out OSS-53 Macro NLL (interaction **`{f_nll['interaction_wonm_x_cons']:+.4f}`**, "
            f"main `W` `{f_nll['main_effect_wonm_pkg']:+.4f}`, main `C` `{f_nll['main_effect_cons_pkg']:+.4f}`). "
            f"At `scale = 1.00` unclamped (`C = 0`), `arm4d` beats {ab_adj} naive `arm4a` on **`{c_4d_4a['oss53_nll_paired']['n_b_lt_a']}/53`** tasks "
            f"(OSS-53 Macro NLL **`{f_nll['wonm_pkg_unclamped_4d_minus_4a']:+.4f}`**, {_fmt_p_wilcoxon(c_4d_4a['oss53_nll_paired'])}, "
            f"Token-Weighted Micro Diff Top-1 Acc **`{f_micro_acc['wonm_pkg_unclamped_4d_minus_4a']:+.2f} pp`**, "
            f"Task-Weighted Macro Diff Top-1 Acc **`{f_macro_acc['wonm_pkg_unclamped_4d_minus_4a']:+.2f} pp`**, "
            f"HumanEval **`{f_he['wonm_pkg_unclamped_4d_minus_4a']:+.2f} pp`**). "
            f"With `0.85` EMA + clamping enabled (`C = 1`), {'naive `arm4c` beats ' + ab_adj + ' `arm4b`' if f_nll['wonm_pkg_given_cons_4b_minus_4c'] > 0 else ab_adj + ' `arm4b` beats naive `arm4c`'} on OSS-53 Macro NLL "
            f"(`4b - 4c` = **`{f_nll['wonm_pkg_given_cons_4b_minus_4c']:+.4f}`**, `{c_4b_4c['oss53_nll_paired']['n_b_lt_a']}/53` lower for `4b`, "
            f"{_fmt_p_wilcoxon(c_4b_4c['oss53_nll_paired'])}). "
            f"Adding `0.85` EMA + clamping to naive (`4c - 4a`) moves Macro NLL by `{f_nll['cons_pkg_on_naive_4c_minus_4a']:+.4f}` "
            f"(`{c_4c_4a['oss53_nll_paired']['n_b_lt_a']}/53` lower) and HumanEval by `{f_he['cons_pkg_on_naive_4c_minus_4a']:+.2f} pp`. "
            f"Head-to-head `4d` vs `4c` (switching both `WONM v3`, scale `1.00` vs `0.85`, and clamping): Macro NLL Δ **`{c_4d_4c['oss53_nll_paired']['mean_delta_b_minus_a']:+.4f}`** "
            f"(`{c_4d_4c['oss53_nll_paired']['n_b_lt_a']}/53` lower for `4d`, {_fmt_p_wilcoxon(c_4d_4c['oss53_nll_paired'])}), "
            f"HumanEval `{a4c['humaneval_passed']}/164 -> {a4d['humaneval_passed']}/164` (`{c_4d_4c['humaneval_164_mcnemar']['delta_pp']:+.2f} pp`, "
            f"exact McNemar `p = {_fmt_p_mcnemar(c_4d_4c['humaneval_164_mcnemar']['exact_mcnemar_p'])}`). "
            f"Lowest observed Macro NLL across all `6` arms is `{best_nll_arm['arm']}` (`{best_nll_arm['oss53_macro_nll']:.4f}`). "
            f"On retention vs untrained Base (`{a0['humaneval_passed']}/164` HumanEval, `{a0['gsm8k_passed']}/100` GSM8K), "
            f"`arm4c` achieves `{a4c['humaneval_passed']}/164` (`{a4c['humaneval_delta_pp']:+.2f} pp`) and `{a4c['gsm8k_passed']}/100` (`{a4c['gsm8k_delta_pp']:+.2f} pp`), "
            f"while `arm4b` achieves `{a4b['humaneval_passed']}/164` (`{a4b['humaneval_delta_pp']:+.2f} pp`, `4b` vs `4c` exact McNemar "
            f"`p = {_fmt_p_mcnemar(c_4b_4c['humaneval_164_mcnemar']['exact_mcnemar_p'])}`) and `{a4b['gsm8k_passed']}/100`."
            f"{e_clause}"
        )

    for ms in bundle.get("multiseed_replication", []):
        agg = ms["aggregate"]
        he_d = agg["delta_humaneval_pp"]
        nll_d = agg["delta_oss53_macro_nll"]
        per_he = ", ".join(
            f"s{p['seed']}: `{p['comparison']['humaneval_164_mcnemar']['delta_pp']:+.2f} pp` "
            f"(`p = {_fmt_p_mcnemar(p['comparison']['humaneval_164_mcnemar']['exact_mcnemar_p'])}`)"
            for p in ms["per_seed"]
        )
        per_nll = ", ".join(
            f"s{p['seed']}: `{p['comparison']['oss53_nll_paired']['n_b_lt_a']}/53` lower "
            f"(Δ `{p['comparison']['oss53_nll_paired']['mean_delta_b_minus_a']:+.4f}`)"
            for p in ms["per_seed"]
        )
        lines.append(
            f"- **Multi-Seed Replication (`seeds = {agg['seeds']}`) for `{ms['model_id']}` (`{ms['quantization'].upper()}`, `{ms['arm_b']}` vs `{ms['arm_a']}`):** "
            f"HumanEval Δ mean **`{he_d['mean']:+.2f} ± {he_d['sd']:.2f} pp`** ({per_he}, item-averaged exact Wilcoxon "
            f"`p = {agg['he_item_avg_exact_wilcoxon']['exact_p']:.4g}`, pooled `{agg['pooled_he_mcnemar']['n']}`-trial exact McNemar "
            f"`p = {_fmt_p_mcnemar(agg['pooled_he_mcnemar']['exact_mcnemar_p'])}`). "
            f"OSS-53 Macro NLL Δ mean **`{nll_d['mean']:+.4f} ± {nll_d['sd']:.4f}`** ({per_nll}, multi-seed task-mean "
            f"{_fmt_p_wilcoxon(agg['oss53_3seed_avg_nll_paired'])})."
        )

    if has_p3:
        t3 = bundle["third_architecture"]
        h4 = t3["head_to_head"].get("arm4b_vs_arm4a_hlr_stress")
        if h4:
            a4a = next(a for a in t3["arms"] if a["arm"] == "arm4a_stress_naive_hlr")
            a4b = next(a for a in t3["arms"] if a["arm"] == "arm4b_stress_wonm_v3_hlr")
            res_map = t3.get("peak_reserved_cuda_gib_by_arm") or {}
            res_4b = res_map.get("arm4b_stress_wonm_v3_hlr")
            mem_txt = (
                f"Peak allocated / reserved CUDA memory `{a4b['peak_vram_gib']:.2f} / {res_4b:.2f} GiB`"
                if res_4b is not None
                else f"Peak allocated CUDA memory `{a4b['peak_vram_gib']:.2f} GiB`"
            )
            lines.append(
                f"- **Third Architecture (`{t3['model_id']}`, `{t3['quantization'].upper()}`, `seed = {t3['seed']}`):** "
                f"`arm4b` vs `arm4a` OSS-53 Macro NLL `{h4['oss53_nll_paired']['mean_a']:.4f} -> {h4['oss53_nll_paired']['mean_b']:.4f}` "
                f"(Δ `{h4['oss53_nll_paired']['mean_delta_b_minus_a']:+.4f}`, `{h4['oss53_nll_paired']['n_b_lt_a']}/53` lower, "
                f"{_fmt_p_wilcoxon(h4['oss53_nll_paired'])}), Token-Weighted Micro Diff Top-1 Acc "
                f"`{a4a['oss53_micro_top1_acc_pct']:.2f}% -> {a4b['oss53_micro_top1_acc_pct']:.2f}%`, "
                f"Task-Weighted Macro Diff Top-1 Acc Δ `{100.0 * h4['oss53_acc_paired']['mean_delta_b_minus_a']:+.2f} pp`, "
                f"HumanEval `{a4a['humaneval_passed']}/164 -> {a4b['humaneval_passed']}/164` "
                f"(`{h4['humaneval_164_mcnemar']['delta_pp']:+.2f} pp`, exact McNemar "
                f"`p = {_fmt_p_mcnemar(h4['humaneval_164_mcnemar']['exact_mcnemar_p'])}`), "
                f"GSM8K `{a4a['gsm8k_passed']}/100 -> {a4b['gsm8k_passed']}/100`, {mem_txt}."
            )
    lines.append("")

    # Section 1: Priority 1
    lines.append("## 1. Priority 1: Seed-42 Factorial Component Analysis (`lr = 2e-4`, 40 steps, `seed = 42`)")
    lines.append("")
    lines.append("### 1.0 Per-Model LoRA Architecture, Common Hyperparameters, and Treatment Bundling")
    lines.append("")
    lines.append(
        "| Model Configuration | Quant | Trainable LoRA Params | PEFT Receipt % | Adapted Modules | LoRA A + B Tensors | Rank / Alpha / Dropout | Steps / LR / Grad Accum | SFT / DPO Microbatches |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---|---|")
    for cm in bundle.get("causal_disentanglement", []):
        mc = cm["model_config"]
        params_s = f"`{mc['trainable_lora_params']:,}`" if mc.get("trainable_lora_params") is not None else "n/a"
        pct_s = f"`{mc['trainable_lora_pct']:.6f}%`" if mc.get("trainable_lora_pct") is not None else "n/a"
        mods_s = f"`{mc['adapted_modules']}`" if mc.get("adapted_modules") is not None else "n/a"
        tens_s = f"`{mc['lora_ab_tensors']}`" if mc.get("lora_ab_tensors") is not None else "n/a"
        rad_s = f"`{mc.get('lora_r')}` / `{mc.get('lora_alpha')}` / `{mc.get('lora_dropout')}`"
        slg_s = f"`{mc.get('steps')}` / `{mc.get('lr')}` / `{mc.get('grad_accum')}`"
        mb_s = f"`{mc.get('applied_sft_microbatches')}` / `{mc.get('applied_dpo_microbatches')}`"
        lines.append(
            f"| `{cm['model_id']}` | `{cm['quantization'].upper()}` | {params_s} | {pct_s} | {mods_s} | {tens_s} | {rad_s} | {slg_s} | {mb_s} |"
        )
    lines.append("")
    if bundle.get("causal_disentanglement"):
        mc0 = bundle["causal_disentanglement"][0]["model_config"]
        suffixes = ", ".join(f"`{s}`" for s in (mc0.get("lora_target_suffixes") or []))
        hook_notes = ", ".join(
            f"`{c['model_config']['wonm_hook_call_count']:,}` hook calls on `{c['model_id']}`"
            for c in bundle["causal_disentanglement"]
            if c["model_config"].get("wonm_hook_call_count") is not None
        )
        lines.append(
            f"All trained arms within each model agree identically on trainable parameter count and adapted modules "
            f"(target suffixes: {suffixes}). Note that PEFT percentage on NF4 depends on quantized base-parameter accounting. "
            f"Common settings across all trained arms: optimizer `{mc0.get('optimizer_actual')}` (`fallback = False`), "
            f"weight decay `{mc0.get('weight_decay')}`, gradient clip `{mc0.get('grad_clip_max_norm')}`, "
            f"`dpo_beta = {mc0.get('dpo_beta')}`, `dpo_kl_scale = {mc0.get('dpo_kl_scale')}`, "
            f"`max_seq_tokens = {mc0.get('max_seq_tokens')}`, greedy decoding, left padding, `disable_thinking = {mc0.get('disable_thinking')}`, "
            f"and `{mc0.get('he_max_new_tokens')}` max new tokens for HumanEval and GSM8K. "
            f"When `WONM v3` is active (`arm4d`, `arm4e`, `arm4b`), it bundles gradient projection hooks "
            f"({hook_notes}), Fisher damping (`{mc0.get('wonm_fisher_damping')}`), "
            f"Fisher anchoring (`lambda = {mc0.get('wonm_fisher_anchor_lambda')}`, `rank_ratio = {mc0.get('wonm_rank_ratio')}`), "
            f"`{mc0.get('wonm_post_step_projection_count')}` post-step projections, and final consolidation reprojection. "
            f"When clamping is active (`arm4c`, `arm4e`, `arm4b`), bounds are `max_frobenius_drift = {mc0.get('max_frobenius_drift')}` "
            f"and `max_abs_lora_b_norm = {mc0.get('max_abs_lora_b_norm')}`. "
            f"Across Qwen3-4B (`BF16`) vs DeepSeek-7B (`NF4`), model family, parameter count, and quantization vary simultaneously."
        )
        lines.append("")

    for idx_cm, cm in enumerate(bundle.get("causal_disentanglement", []), start=1):
        lines.append(f"### 1.{idx_cm} `{cm['model_id']}` (`{cm['quantization'].upper()}`)")
        lines.append("")
        tc = cm["pre_consolidation_trajectory_comparison"]
        n_cmp = tc["naive_4c_precons_vs_4a_final"]
        w_cmp = tc["wonm_4d_precons_vs_4b_precons"]
        e_cmp = tc.get("wonm_4e_vs_4d_shared_parent")
        e_note = (
            f" By contrast, `arm4e` restores `arm4d`'s saved pre-consolidation weights (`chained_from_arm = {e_cmp['chained_from_arm']}`, "
            f"pre-cons `lora_B` norm Δ `{e_cmp['abs_diff']:.6f}`, shared trained state = `True`, not an independent training replicate), "
            f"so `4e - 4d` strictly isolates enabling norm clamping at `scale = 1.00`."
            if e_cmp
            else ""
        )
        cm_all_new = not bool((cm.get("provenance_scope") or {}).get("legacy_runner_arms"))
        if cm_all_new:
            lines.append(
                f"**Observed Pre-Consolidation Trajectory Comparison (`seed = 42`, all arms executed on new runner):** "
                f"Separate same-runner `arm4a` final `lora_B` norm `{n_cmp['arm4a_final_lora_b_total']:.6f}` vs `arm4c` pre-consolidation "
                f"`{n_cmp['arm4c_pre_cons_lora_b_total']:.6f}` (abs diff `{n_cmp['abs_diff']:.6f}`, SFT last-4 "
                f"`{n_cmp['arm4a_sft_last4']:.5f}` vs `{n_cmp['arm4c_sft_last4']:.5f}`, shared trained state = `False`). "
                f"Separate same-runner `arm4b` pre-consolidation `lora_B` norm `{w_cmp['arm4b_pre_cons_lora_b_total']:.6f}` vs `arm4d` pre-consolidation "
                f"`{w_cmp['arm4d_pre_cons_lora_b_total']:.6f}` (abs diff `{w_cmp['abs_diff']:.6f}`, SFT last-4 "
                f"`{w_cmp['arm4b_sft_last4']:.5f}` vs `{w_cmp['arm4d_sft_last4']:.5f}`, shared trained state = `False`). "
                f"All six arms share identical `runner_sha256` and `base_revision`, while contrasts across independently trained arms (`4c - 4a`, `4d - 4a`, "
                f"`4b - 4c`, `4b - 4d`, `4b - 4e`, `4e - 4a`) remain observed `seed = 42` package contrasts rather than single-trajectory post-hoc ablations.{e_note}"
            )
        else:
            lines.append(
                f"**Observed Pre-Consolidation Trajectory Comparison (`seed = 42`, legacy vs new runner):** "
                f"Legacy `arm4a` final `lora_B` norm `{n_cmp['arm4a_final_lora_b_total']:.6f}` vs new `arm4c` pre-consolidation "
                f"`{n_cmp['arm4c_pre_cons_lora_b_total']:.6f}` (abs diff `{n_cmp['abs_diff']:.6f}`, SFT last-4 "
                f"`{n_cmp['arm4a_sft_last4']:.5f}` vs `{n_cmp['arm4c_sft_last4']:.5f}`, shared trained state = `False`). "
                f"Legacy `arm4b` pre-consolidation `lora_B` norm `{w_cmp['arm4b_pre_cons_lora_b_total']:.6f}` vs new `arm4d` pre-consolidation "
                f"`{w_cmp['arm4d_pre_cons_lora_b_total']:.6f}` (abs diff `{w_cmp['abs_diff']:.6f}`, SFT last-4 "
                f"`{w_cmp['arm4b_sft_last4']:.5f}` vs `{w_cmp['arm4d_sft_last4']:.5f}`, shared trained state = `False`). "
                f"Because legacy and new runs have distinct pre-consolidation trajectories, cross-runner contrasts (`4c - 4a`, `4d - 4a`, "
                f"`4b - 4c`, `4b - 4d`, `4b - 4e`, `4e - 4a`) are observed `seed = 42` package contrasts rather than single-trajectory post-hoc ablations.{e_note}"
            )
        lines.append("")

        # Main Per-Arm Table (ZERO unescaped pipes in headers, ZERO cross-arm leak substitution!)
        lines.append(
            "| Arm (Tier) | WONM Pkg | Clamp | Scale | Clamped / Checked | OSS-53 Micro / Macro NLL (PPL) | "
            "Token-Weighted Micro Diff / Added Top-1 % | Task-Weighted Macro Diff / Added Top-1 % | "
            "HumanEval-164 (Δ Base) | GSM8K-100 (Δ Base) | DPO-7 Implicit Margin (Wins, in-sample) | "
            "DPO-7 Raw Tok Margin (Wins, in-sample) | Final `lora_B` Norm | Probe Shift | "
            "Post-Cons Max Raw Leak | Post-Cons Max Scale-Norm Leak | Peak Alloc / Res CUDA |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for a in cm["arms"]:
            tier_tag = "legacy" if a["receipt_tier"] == "legacy" else "new"
            if a["leak_measurement_status"] == "untrained_base":
                raw_s = "n/a (untrained)"
                scale_s = "n/a (untrained)"
            elif a["leak_measurement_status"] == "unmeasured_legacy_runner":
                raw_s = "unmeasured (legacy runner)"
                scale_s = "unmeasured (legacy runner)"
            elif a["leak_measurement_status"] == "unmeasured_new_runner_no_audit":
                raw_s = "unmeasured (naive arm, no audit)"
                scale_s = "unmeasured (naive arm, no audit)"
            else:
                raw_s = _fmt_sci(a.get("raw_leak_post_cons"))
                scale_s = _fmt_sci(a.get("scale_leak_post_cons"))

            if a["steps"] == 0:
                b_norm_s = "n/a (untrained)"
                probe_s = "0.00% (ref)"
            else:
                b_norm_s = f"`{a['lora_b_norm_total']:.6f}`" if a.get("lora_b_norm_total") is not None else "n/a"
                probe_s = (
                    f"{100.0 * a['probe_relative_delta']:.2f}%"
                    if a.get("probe_relative_delta") is not None
                    else "n/a"
                )
            cl_str = f"{a['clamped_params']}/{a['checked_params']}" if a.get("checked_params") else "0"
            lines.append(
                f"| `{a['arm']}` ({tier_tag}) | {'ON' if a['use_wonm_v3'] else 'OFF'} | "
                f"{'ON' if a['consolidation_clamp'] else 'OFF'} | `{a['consolidation_scale']}` | {cl_str} | "
                f"{a['oss53_micro_nll']:.4f} / {a['oss53_macro_nll']:.4f} ({a['oss53_perplexity']:.2f}) | "
                f"{a['oss53_micro_top1_acc_pct']:.2f}% / {a['oss53_micro_added_acc_pct']:.2f}% | "
                f"{a['oss53_macro_top1_acc_pct']:.2f}% / {a['oss53_macro_added_acc_pct']:.2f}% | "
                f"{a['humaneval_passed']}/164 ({a['humaneval_pct']:.2f}%, {a['humaneval_delta_pp']:+.2f} pp) | "
                f"{a['gsm8k_passed']}/100 ({a['gsm8k_pct']:.1f}%, {a['gsm8k_delta_pp']:+.2f} pp) | "
                f"{a['dpo7_reward_margin']:+.2f} ({a['dpo7_win_count']}/7) | "
                f"{a['dpo7_tok_margin']:+.4f} ({a['dpo7_tok_win_count']}/7) | "
                f"{b_norm_s} | {probe_s} | {raw_s} | {scale_s} | "
                f"{_fmt_mem_pair(a.get('peak_allocated_cuda_gib'), a.get('peak_reserved_cuda_gib'))} |"
            )
        lines.append("")
        lines.append(
            "Note on base reference values: untrained `arm0_base` receipts have no adapter weights or probe-shift "
            "records, so `lora_B` norm is `n/a (untrained)` and `0.00% (ref)` is the conventional zero-shift baseline."
        )
        lines.append("")

        # Dedicated Same-Arm Protected-Subspace Leak Audit
        lines.append("#### Protected-Subspace Leak Audit (Strictly Same-Arm Endpoints Only)")
        lines.append("")
        leak_tail_note = (
            "On this all-new-runner model, `arm4a` is an unprojected naive arm without post-hoc leak audit, while "
            "`arm4b`, `arm4c`, `arm4d`, and `arm4e` record both immediate pre-consolidation and post-consolidation endpoints."
            if cm_all_new
            else "Legacy `arm4a` is unmeasured and legacy `arm4b` lacks an immediate pre-consolidation snapshot."
        )
        lines.append(
            "For each registered LoRA tensor, let `Delta = W - W_anchor` and let the protected-subspace residual "
            "numerator `R` be `||Delta U||_F` for right-acting bases or `||U^T vec(Delta)||_2` for flat bases "
            "(tensors with `||Delta||_F <= 1e-12` are skipped). **Raw leak** uses denominator `||Delta||_F` "
            "(`R / ||Delta||_F`), whereas **scale-normalized leak** uses denominator `max(||W_anchor||_F, ||Delta||_F, 1e-12)`. "
            "Per-tensor maxima at different stages may occur on different tensors. Every ratio below divides like-defined "
            f"raw endpoints strictly within the same arm (never substituting `arm4c` telemetry into {'`arm4a`' if cm_all_new else 'legacy `arm4a`'} and "
            f"never dividing a raw numerator by a scale-normalized denominator). {leak_tail_note}"
        )
        lines.append("")
        lines.append(
            "| Arm | Leak Measurement Status | Immediate Pre-Cons Max Raw | Final Post-Cons Max Raw | "
            "Same-Arm Pre / Post Raw Ratio | Mean Raw Pre -> Post | Max Scale-Norm Pre -> Post |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for a in cm["arms"]:
            if a["steps"] == 0:
                continue
            status = a["leak_measurement_status"]
            if status == "unmeasured_legacy_runner":
                lines.append(
                    f"| `{a['arm']}` | unmeasured (legacy runner) | unmeasured | unmeasured | n/a | n/a | n/a |"
                )
            elif status == "unmeasured_new_runner_no_audit":
                lines.append(
                    f"| `{a['arm']}` | unmeasured (naive arm, no audit) | unmeasured | unmeasured | n/a | n/a | n/a |"
                )
            elif status == "partial_legacy_runner_no_immediate_pre_cons":
                lines.append(
                    f"| `{a['arm']}` | no immediate pre-cons snapshot (legacy runner) | unmeasured | "
                    f"{_fmt_sci(a['raw_leak_post_cons'])} | n/a | "
                    f"unmeasured -> {_fmt_sci(a['raw_leak_mean_post_cons'])} | "
                    f"unmeasured -> {_fmt_sci(a['scale_leak_post_cons'])} |"
                )
            else:
                lines.append(
                    f"| `{a['arm']}` | measured pre and post | {_fmt_sci(a['raw_leak_pre_cons'])} | "
                    f"{_fmt_sci(a['raw_leak_post_cons'])} | "
                    f"{_fmt_ratio(a['same_arm_immediate_pre_to_post_raw_ratio'])} | "
                    f"{_fmt_sci(a['raw_leak_mean_pre_cons'])} -> {_fmt_sci(a['raw_leak_mean_post_cons'])} | "
                    f"{_fmt_sci(a['scale_leak_pre_cons'])} -> {_fmt_sci(a['scale_leak_post_cons'])} |"
                )
        lines.append("")

        lines.append(
            "| Projected Arm | Sampled AdamW Pre-Proj Max Raw (steps 1, 10, 20, 30, 40) | Sampled Post-Step Max Raw | "
            "Same-Arm AdamW Pre / Post-Step | Final Post-Cons Max Raw | Same-Arm AdamW Pre / Final Raw |"
        )
        lines.append("|---|---|---|---|---|---|")
        for a in cm["arms"]:
            if not a["use_wonm_v3"]:
                continue
            lines.append(
                f"| `{a['arm']}` | {_fmt_sci(a['adamw_pre_proj_max_raw_leak'])} | "
                f"{_fmt_sci(a['post_step_max_raw_leak'])} | "
                f"{_fmt_ratio(a['same_arm_adamw_pre_to_post_step_raw_ratio'])} | "
                f"{_fmt_sci(a['raw_leak_post_cons'])} | "
                f"{_fmt_ratio(a['same_arm_adamw_pre_to_final_raw_ratio'])} |"
            )
        lines.append("")
        by_arm_lk = {a["arm"]: a for a in cm["arms"]}
        a4d_lk = by_arm_lk["arm4d_wonm_v3_scale100"]
        a4b_lk = by_arm_lk["arm4b_stress_wonm_v3_hlr"]
        a4c_lk = by_arm_lk["arm4c_naive_scale085"]
        d_imm_ratio = a4d_lk.get("same_arm_immediate_pre_to_post_raw_ratio")
        d_imm_drop_pct = (
            100.0 * (1.0 - (1.0 / d_imm_ratio)) if (d_imm_ratio is not None and d_imm_ratio > 0.0) else None
        )
        d_adamw_ratio = a4d_lk.get("same_arm_adamw_pre_to_final_raw_ratio")
        b_adamw_ratio = a4b_lk.get("same_arm_adamw_pre_to_final_raw_ratio")
        c_imm_ratio = a4c_lk.get("same_arm_immediate_pre_to_post_raw_ratio")
        lines.append(
            f"In `arm4c`, strong norm reduction leaves the directional raw leak essentially unchanged "
            f"(ratio {_fmt_ratio(c_imm_ratio)}). Within `arm4d` (and `arm4e`), final consolidation reduces "
            f"immediate pre-consolidation max raw leak by {_fmt_ratio(d_imm_ratio)} "
            f"(`{d_imm_drop_pct:.2f}%` reduction), while the {_fmt_ratio(b_adamw_ratio)} (`arm4b`) and "
            f"{_fmt_ratio(d_adamw_ratio)} (`arm4d`/`arm4e`) ratios measure same-arm reduction from sampled "
            f"optimizer-update pre-projection maxima across training steps to the final post-consolidation adapter "
            f"(not an immediate pre-to-post consolidation drop)."
        )
        lines.append("")

        # Exact Pairwise Contrasts Table
        lines.append("#### Exact Pairwise Contrasts (`seed = 42`, Exploratory Unadjusted)")
        lines.append("")
        lines.append(
            "| Contrast (`B` vs `A`) | Contrast Scope | OSS-53 Macro NLL `A -> B` (Δ, wins/53, Exact DP) | "
            "Unseen-Repo 49 NLL (wins/49, Exact DP) | Task-Weighted Macro Diff Top-1 Acc (Exact DP) | "
            "Token-Weighted Micro Diff Top-1 Δ | HumanEval-164 (Exact McNemar) | GSM8K-100 (Exact McNemar) |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for _label, c in cm["comparisons"].items():
            nll = c["oss53_nll_paired"]
            un = c.get("unseen_repo_nll_paired")
            acc = c["oss53_acc_paired"]
            he = c["humaneval_164_mcnemar"]
            gsm = c["gsm8k_100_mcnemar"]
            un_s = f"{un['n_b_lt_a']}/{un['n']}, {_fmt_p_wilcoxon(un)}" if un else "n/a"
            lines.append(
                f"| `{c['b']}` vs `{c['a']}` | {_contrast_scope_badge(c['contrast_type'])} | "
                f"{nll['mean_a']:.4f} -> {nll['mean_b']:.4f} (`{nll['mean_delta_b_minus_a']:+.4f}`, `{nll['n_b_lt_a']}/53`, {_fmt_p_wilcoxon(nll)}) | "
                f"{un_s} | `{c['oss53_macro_diff_acc_delta_pp']:+.2f} pp` (`{acc['n_b_gt_a']}/53`, {_fmt_p_wilcoxon(acc)}) | "
                f"`{c['oss53_micro_diff_acc_delta_pp']:+.2f} pp` | "
                f"`{he['delta_pp']:+.2f} pp` ({he['a_only']}A/{he['b_only']}B, `p = {_fmt_p_mcnemar(he['exact_mcnemar_p'])}`) | "
                f"`{gsm['delta_pp']:+.2f} pp` ({gsm['a_only']}A/{gsm['b_only']}B, `p = {_fmt_p_mcnemar(gsm['exact_mcnemar_p'])}`) |"
            )
        lines.append("")

        # 2x2 Factorial Decomposition Table (all computed from unrounded per-item Fraction values!)
        lines.append(
            "#### 2×2 Factorial Package Decomposition (`W = WONM v3 Package` × `C = 0.85 EMA + Clamping Package`)"
        )
        lines.append("")
        lines.append(
            "All cell differences, main effects (`Main W = [(4d - 4a) + (4b - 4c)] / 2`, "
            "`Main C = [(4c - 4a) + (4b - 4d)] / 2`), interactions (`4b - 4c - 4d + 4a`), and `arm4e` contrasts are "
            "computed directly from full-precision per-item records before rounding once to four decimal places. "
            "Only `4e - 4d` shares a single pre-consolidation trained state."
        )
        lines.append("")
        col_4b_4e = (
            "Same-Runner `0.85` vs Clamped (`4b - 4e`)" if cm_all_new else "Legacy `0.85` vs New Clamped (`4b - 4e`)"
        )
        lines.append(
            "| Metric | Total Pkg (`4b - 4a`) | WONM Pkg at `C=0` (`4d - 4a`) | Cons Pkg at `W=0` (`4c - 4a`) | "
            "WONM Pkg at `C=1` (`4b - 4c`) | Cons Pkg at `W=1` (`4b - 4d`) | Main W (Pkg) | Main C (Pkg) | "
            f"Interaction (`W x C`) | Shared-State Clamp Only (`4e - 4d`) | {col_4b_4e} |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        fact_rows = [
            ("OSS-53 Macro NLL (lower better)", "oss53_macro_nll"),
            ("OSS-53 Micro NLL (lower better)", "oss53_micro_nll"),
            ("Unseen-Repo 49 Macro NLL (lower better)", "unseen_repo_macro_nll"),
            ("OSS-53 Token-Weighted Micro Diff Top-1 Acc (pp)", "oss53_micro_top1_acc_pct"),
            ("OSS-53 Task-Weighted Macro Diff Top-1 Acc (pp)", "oss53_macro_top1_acc_pct"),
            ("HumanEval-164 (pp)", "humaneval_pct"),
            ("GSM8K-100 (pp)", "gsm8k_pct"),
            ("DPO-7 Implicit Reward Margin (in-sample)", "dpo7_reward_margin"),
            ("DPO-7 Raw Token Log-Prob Margin (in-sample)", "dpo7_tok_margin"),
            ("DPO-7 Raw Preference Wins /7 (in-sample)", "dpo7_raw_wins"),
        ]
        fact_src = cm.get("factorial_2x2_exact") or cm["factorial_2x2"]
        for mlabel, fkey in fact_rows:
            if fkey not in fact_src:
                continue
            fd = fact_src[fkey]
            e_d_s = (
                f"`{fd['shared_state_clamp_only_4e_minus_4d']:+.4f}`"
                if "shared_state_clamp_only_4e_minus_4d" in fd
                else "n/a"
            )
            b_e_s = (
                f"`{fd['legacy_scale085_vs_new_clamped_4b_minus_4e']:+.4f}`"
                if "legacy_scale085_vs_new_clamped_4b_minus_4e" in fd
                else "n/a"
            )
            lines.append(
                f"| {mlabel} | `{fd['total_4b_minus_4a']:+.4f}` | `{fd['wonm_pkg_unclamped_4d_minus_4a']:+.4f}` | "
                f"`{fd['cons_pkg_on_naive_4c_minus_4a']:+.4f}` | `{fd['wonm_pkg_given_cons_4b_minus_4c']:+.4f}` | "
                f"`{fd['cons_pkg_given_wonm_4b_minus_4d']:+.4f}` | `{fd['main_effect_wonm_pkg']:+.4f}` | "
                f"`{fd['main_effect_cons_pkg']:+.4f}` | `{fd['interaction_wonm_x_cons']:+.4f}` | {e_d_s} | {b_e_s} |"
            )
        lines.append("")

        # Direct Item-Level & Repository-Clustered Factorial Exact Tests
        fet = cm.get("factorial_exact_tests") or {}
        if fet:
            lines.append("#### Direct Factorial Contrasts and Repository-Clustered Sensitivity Checks (`seed = 42`)")
            lines.append("")
            lines.append(
                "| Unit and Outcome | Main W (`neg/pos/zero`, Exact DP) | Main C (`neg/pos/zero`, Exact DP) | "
                "Interaction `W x C` (`neg/pos/zero`, Exact DP) |"
            )
            lines.append("|---|---|---|---|")
            spec_fet = [
                ("Task-level OSS-53 Macro NLL (`53` tasks)", "oss53_macro_nll"),
                ("Task-level Unseen-Repo Macro NLL (`49` tasks)", "unseen_repo_49_macro_nll"),
                ("Task-level Macro Diff Top-1 Acc (`53` tasks)", "oss53_macro_diff_acc"),
                ("Task-level Macro Added Top-1 Acc (`53` tasks)", "oss53_macro_added_acc"),
                ("Repository-mean OSS NLL (`48` repos, 1 sign flip/repo)", "repo_clustered_nll_all"),
                ("Unseen-repository-mean OSS NLL (`44` repos, 1 sign flip/repo)", "repo_clustered_nll_unseen"),
            ]
            for label_f, key_f in spec_fet:
                if key_f not in fet:
                    continue
                entry = fet[key_f]
                cells: list[str] = []
                for cname in ("main_effect_wonm_pkg", "main_effect_cons_pkg", "interaction_wonm_x_cons"):
                    wr = entry[cname]
                    cells.append(f"`{wr['n_neg']}/{wr['n_pos']}/{wr['n_zero']}`, {_fmt_exact_wilcoxon_raw(wr)}")
                lines.append(f"| {label_f} | {cells[0]} | {cells[1]} | {cells[2]} |")
            lines.append("")

        # Honest Control-Win & Trade-Off Disclosure
        cw = cm["control_wins_summary"]
        lines.append("#### Honest Control-Win and Retention Trade-Off Disclosure")
        lines.append("")
        for ctrl_arm in ("arm4c_naive_scale085", "arm4a_stress_naive_hlr"):
            win_list = cw["wins_by_control"].get(ctrl_arm, [])
            if not win_list:
                continue
            beats_all = [w["label"] for w in win_list if w["beats_all_projected"]]
            beats_some = [
                f"{w['label']} (beats {', '.join(_short_arm(p, is_all_new=cm_all_new) for p in w['beats_projected_arms'])}"
                + (
                    f", ties {', '.join(_short_arm(p, is_all_new=cm_all_new) for p in w['ties_projected_arms'])}"
                    if w["ties_projected_arms"]
                    else ""
                )
                + ")"
                for w in win_list
                if not w["beats_all_projected"]
            ]
            parts_cw: list[str] = []
            if beats_all:
                parts_cw.append(f"outperforms all projected arms (`4d`, `4e`, `4b`) on {', '.join(beats_all)}")
            if beats_some:
                parts_cw.append(f"partially outperforms projected arms on {', '.join(beats_some)}")
            lines.append(f"- **Control `{ctrl_arm}` observed wins:** {', and '.join(parts_cw)}.")

        by_arm = {a["arm"]: a for a in cm["arms"]}
        a0 = by_arm["arm0_base"]
        a4c = by_arm["arm4c_naive_scale085"]
        a4d = by_arm["arm4d_wonm_v3_scale100"]
        a4e = by_arm.get("arm4e_wonm_v3_scale100_clamped")
        a4b = by_arm["arm4b_stress_wonm_v3_hlr"]
        c4_disc = cw["arm4c_vs_base_humaneval_discordance"]
        c_4b_4c_he = cm["comparisons"]["4b_vs_4c_wonm_pkg_vs_naive_given_cons085_clamp"]["humaneval_164_mcnemar"]
        c_4d_4c_nll = cm["comparisons"]["4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp"]["oss53_nll_paired"]
        c_4b_4c_nll = cm["comparisons"]["4b_vs_4c_wonm_pkg_vs_naive_given_cons085_clamp"]["oss53_nll_paired"]
        if a4c["oss53_macro_nll"] < a4d["oss53_macro_nll"]:
            c_4e_4c_gsm = (
                cm["comparisons"]["4e_vs_4c_wonm_clamped_scale100_vs_naive_cons085_clamp"]["gsm8k_100_mcnemar"]
                if a4e is not None
                else None
            )
            gsm_e_note = (
                f" and `arm4e` raises GSM8K to `{a4e['gsm8k_passed']}/100` "
                f"(`{a4e['gsm8k_delta_pp']:+.2f} pp` vs Base, `4e` vs `4c` exact McNemar "
                f"`p = {_fmt_p_mcnemar(c_4e_4c_gsm['exact_mcnemar_p'])}`)"
                if (a4e is not None and c_4e_4c_gsm is not None)
                else ""
            )
            lines.append(
                f"- **Observed NLL vs Retention Trade-Off:** On `{cm['model_id']}`, `arm4c` beats `arm4d` on OSS-53 "
                f"Macro NLL on `{c_4d_4c_nll['n_b_gt_a']}/53` tasks (`{a4c['oss53_macro_nll']:.4f}` vs "
                f"`{a4d['oss53_macro_nll']:.4f}`) and beats `arm4b` on `{c_4b_4c_nll['n_b_gt_a']}/53` tasks, "
                f"but suffers severe coding and math retention loss: HumanEval drops to `{a4c['humaneval_passed']}/164` "
                f"(`{a4c['humaneval_pct']:.2f}%`, `{a4c['humaneval_delta_pp']:+.2f} pp` vs Base `{a0['humaneval_passed']}/164`) "
                f"and GSM8K drops from `{a0['gsm8k_passed']}` to `{a4c['gsm8k_passed']}/100`. All three `WONM v3` arms "
                f"retain higher HumanEval (`{a4d['humaneval_passed']}`, `{a4e['humaneval_passed'] if a4e else 'n/a'}`, and "
                f"`{a4b['humaneval_passed']}/164`, with `4b` vs `4c` exact McNemar "
                f"`p = {_fmt_p_mcnemar(c_4b_4c_he['exact_mcnemar_p'])}`){gsm_e_note}. These are observed single-seed rankings."
            )
        else:
            proj_he_vals = sorted({a4d["humaneval_passed"], a4b["humaneval_passed"]} | ({a4e["humaneval_passed"]} if a4e else set()))
            proj_he_str = (
                f"`{proj_he_vals[0]}`"
                if len(proj_he_vals) == 1
                else f"`{proj_he_vals[0]}` to `{proj_he_vals[-1]}`"
            )
            if a4c["humaneval_passed"] > max(proj_he_vals):
                lines.append(
                    f"- **Observed NLL vs Retention Balance:** On `{cm['model_id']}`, `arm4d` achieves the lowest "
                    f"OSS-53 Macro NLL across all `6` arms (`{a4d['oss53_macro_nll']:.4f}`, beating `arm4c` on "
                    f"`{c_4d_4c_nll['n_b_lt_a']}/53` tasks), while `arm4c` ties Base on total HumanEval passes "
                    f"(`{a4c['humaneval_passed']}/164` vs `{a0['humaneval_passed']}/164`, with "
                    f"`{c4_disc['a_only_base_only']}` losses and `{c4_disc['b_only_4c_only']}` gains on individual items) "
                    f"and exceeds all three projected arms on HumanEval (`{a4c['humaneval_passed']}` vs {proj_he_str}), "
                    f"micro/macro Diff Top-1 accuracy, and in-sample DPO margins and raw wins."
                )
            else:
                best_nll_m = min(cm["arms"], key=lambda x: x["oss53_macro_nll"])
                lines.append(
                    f"- **Observed NLL vs Retention Balance:** On `{cm['model_id']}`, `{best_nll_m['arm']}` achieves the lowest "
                    f"OSS-53 Macro NLL across all `6` arms (`{best_nll_m['oss53_macro_nll']:.4f}`, with `arm4d` beating `arm4c` on "
                    f"`{c_4d_4c_nll['n_b_lt_a']}/53` tasks), while `arm4c` scores `{a4c['humaneval_passed']}/164` "
                    f"(`{a4c['humaneval_delta_pp']:+.2f} pp` vs Base `{a0['humaneval_passed']}/164`) on HumanEval and "
                    f"`{a4c['gsm8k_passed']}/100` on GSM8K compared with {proj_he_str} on HumanEval across the projected arms "
                    f"(`4b` vs `4c` exact McNemar `p = {_fmt_p_mcnemar(c_4b_4c_he['exact_mcnemar_p'])}`). These are observed single-seed rankings."
                )
        lines.append("")

    # Section 2: Priority 2 Multi-Seed Replication
    lines.append("## 2. Priority 2: Multi-Seed Replication (`seeds = 42, 43, 44`)")
    lines.append("")
    if not has_p2:
        lines.append(
            "Priority 2 multi-seed replication receipts (`results_multiseed/`) are not present in this snapshot. "
            "Accordingly, this report contains no multi-seed point estimate or across-seed standard deviation."
        )
        lines.append("")
    else:
        for idx, ms in enumerate(bundle["multiseed_replication"], start=1):
            agg = ms["aggregate"]
            lines.append(
                f"### 2.{idx} `{ms['model_id']}` (`{ms['quantization'].upper()}`): `{ms['arm_b']}` vs `{ms['arm_a']}`"
            )
            lines.append("")
            lines.append(
                f"Base reference (`arm0_base`, untrained): HumanEval `{agg['base_humaneval_pct']:.2f}%`, "
                f"GSM8K `{agg['base_gsm8k_pct']:.1f}%`, OSS-53 Micro / Macro NLL "
                f"`{agg['base_oss53_micro_nll']:.4f} / {agg['base_oss53_macro_nll']:.4f}`."
            )
            lines.append("")
            lines.append(
                f"| Seed | `{ms['arm_a']}` HE /164 (%) | `{ms['arm_b']}` HE /164 (%) | HE Δ (Exact McNemar) | "
                f"GSM8K `A -> B` (McNemar) | OSS-53 Macro NLL `A -> B` (Δ, wins/53, Exact DP) | "
                f"Token-Weighted Micro Diff Top-1 `A -> B` | Task-Weighted Macro Diff Top-1 Δ | "
                f"WONM Post-Cons Max Raw / Scale Leak | WONM Peak Alloc / Res CUDA |"
            )
            lines.append("|---:|---|---|---|---|---|---|---|---|---|")
            for p in ms["per_seed"]:
                sa, sb, c = p["arm_a"], p["arm_b"], p["comparison"]
                he = c["humaneval_164_mcnemar"]
                gsm = c["gsm8k_100_mcnemar"]
                nll = c["oss53_nll_paired"]
                lines.append(
                    f"| `{p['seed']}` | {sa['humaneval_passed']}/164 ({sa['humaneval_pct']:.2f}%) | "
                    f"{sb['humaneval_passed']}/164 ({sb['humaneval_pct']:.2f}%) | "
                    f"**`{he['delta_pp']:+.2f} pp`** ({he['a_only']}A/{he['b_only']}B, `p = {_fmt_p_mcnemar(he['exact_mcnemar_p'])}`) | "
                    f"{sa['gsm8k_passed']} -> {sb['gsm8k_passed']} (`{gsm['delta_pp']:+.1f} pp`, `p = {_fmt_p_mcnemar(gsm['exact_mcnemar_p'])}`) | "
                    f"{nll['mean_a']:.4f} -> {nll['mean_b']:.4f} (`{nll['mean_delta_b_minus_a']:+.4f}`, `{nll['n_b_lt_a']}/53`, {_fmt_p_wilcoxon(nll)}) | "
                    f"{sa['oss53_micro_top1_acc_pct']:.2f}% -> {sb['oss53_micro_top1_acc_pct']:.2f}% | "
                    f"`{c['oss53_macro_diff_acc_delta_pp']:+.2f} pp` | "
                    f"{_fmt_sci(sb['raw_leak_post_cons'])} / {_fmt_sci(sb['scale_leak_post_cons'])} | "
                    f"{_fmt_mem_pair(sb.get('peak_allocated_cuda_gib'), sb.get('peak_reserved_cuda_gib'))} |"
                )
            lines.append(
                f"| **Mean ± SD (`n = {agg['n_seeds']}`)** | "
                f"**{agg['arm_a_humaneval_pct']['mean']:.2f} ± {agg['arm_a_humaneval_pct']['sd']:.2f}%** | "
                f"**{agg['arm_b_humaneval_pct']['mean']:.2f} ± {agg['arm_b_humaneval_pct']['sd']:.2f}%** | "
                f"**`{agg['delta_humaneval_pp']['mean']:+.2f} ± {agg['delta_humaneval_pp']['sd']:.2f} pp`** | "
                f"`{agg['delta_gsm8k_pp']['mean']:+.2f} ± {agg['delta_gsm8k_pp']['sd']:.2f} pp` | "
                f"**`{agg['delta_oss53_macro_nll']['mean']:+.4f} ± {agg['delta_oss53_macro_nll']['sd']:.4f}`** | "
                f"`{agg['delta_oss53_micro_top1_acc_pp']['mean']:+.2f} ± {agg['delta_oss53_micro_top1_acc_pp']['sd']:.2f} pp` | "
                f"`{agg['delta_oss53_macro_top1_acc_pp']['mean']:+.2f} ± {agg['delta_oss53_macro_top1_acc_pp']['sd']:.2f} pp` | n/a | n/a |"
            )
            lines.append("")
            he_w = agg["he_item_avg_exact_wilcoxon"]
            p_he = agg["pooled_he_mcnemar"]
            nll3 = agg["oss53_3seed_avg_nll_paired"]
            un3 = agg.get("unseen_repo_3seed_avg_nll_paired")
            un_txt = (
                f" Unseen-Repo 49 multi-seed task-mean NLL: `{un3['n_b_lt_a']}/49` lower, {_fmt_p_wilcoxon(un3)}."
                if un3
                else ""
            )
            lines.append(
                f"**Multi-Seed Aggregate Exact Inference (`n = {agg['n_seeds']}` seeds):** "
                f"(1) **Item-independent HumanEval-164 exact Wilcoxon DP** over each item's multi-seed pass rate: "
                f"`{he_w['n_pos']}` items improved vs `{he_w['n_neg']}` regressed (`{he_w['n_zero']}` tied), "
                f"`W = {he_w['w_stat']:.1f}`, exact `p = {he_w['exact_p']:.6g}` "
                f"(pooled `{p_he['n']}`-trial exact McNemar: `{p_he['a_only']}A/{p_he['b_only']}B`, "
                f"`p = {_fmt_p_mcnemar(p_he['exact_mcnemar_p'])}`). "
                f"(2) **Task-independent OSS-53 multi-seed averaged NLL exact Wilcoxon DP**: "
                f"`{nll3['mean_a']:.4f} -> {nll3['mean_b']:.4f}` (Δ `{nll3['mean_delta_b_minus_a']:+.4f}`, "
                f"`{nll3['n_b_lt_a']}/53` lower, {_fmt_p_wilcoxon(nll3)}).{un_txt}"
            )
            lines.append("")

    # Section 3: Priority 3 Third Architecture
    lines.append("## 3. Priority 3: Third-Architecture Replication (`Qwen/Qwen3-8B NF4`)")
    lines.append("")
    if not has_p3:
        lines.append(
            "Priority 3 third-architecture receipts (`results_qwen3_8b_nf4/`) are not present in this snapshot."
        )
        lines.append("")
    else:
        t3 = bundle["third_architecture"]
        res_map = t3.get("peak_reserved_cuda_gib_by_arm") or {}
        lines.append(f"### 3.1 `{t3['model_id']}` (`{t3['quantization'].upper()}`, `seed = {t3['seed']}`)")
        lines.append("")
        lines.append(
            "| Arm | Regime | HumanEval-164 (Δ Base) | GSM8K-100 (Δ Base) | OSS-53 Micro / Macro NLL (PPL) | "
            "Token-Weighted Micro Diff / Added Top-1 % | Task-Weighted Macro Diff / Added Top-1 % | "
            "DPO-7 Implicit Margin (Wins, in-sample) | Post-Cons Max Raw / Scale Leak | Peak Alloc / Res CUDA |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for a in t3["arms"]:
            wt = a["wonm_v3_telemetry"]
            raw_l = wt["raw_leak"]["post_consolidation"] if wt["enabled"] else None
            sc_l = wt["scale_normalized_leak"]["post_consolidation"] if wt["enabled"] else None
            reg = "Untrained base" if a["steps"] == 0 else f"{a['steps']} @ `{a['lr']:.0e}`"
            res_v = res_map.get(a["arm"])
            lines.append(
                f"| `{a['arm']}` | {reg} | {a['humaneval_passed']}/164 ({a['humaneval_pct']:.2f}%, {a['humaneval_delta_pp']:+.2f} pp) | "
                f"{a['gsm8k_passed']}/100 ({a['gsm8k_pct']:.1f}%, {a['gsm8k_delta_pp']:+.2f} pp) | "
                f"{a['oss53_micro_nll']:.4f} / {a['oss53_macro_nll']:.4f} ({a['oss53_perplexity']:.2f}) | "
                f"{a['oss53_micro_top1_acc_pct']:.2f}% / {a['oss53_micro_added_acc_pct']:.2f}% | "
                f"{a['oss53_macro_top1_acc_pct']:.2f}% / {a['oss53_macro_added_acc_pct']:.2f}% | "
                f"{a['dpo7_reward_margin']:+.2f} ({a['dpo7_win_count']}/7) | "
                f"{_fmt_sci(raw_l)} / {_fmt_sci(sc_l)} | {_fmt_mem_pair(a['peak_vram_gib'], res_v)} |"
            )
        lines.append("")
        h4 = t3["head_to_head"].get("arm4b_vs_arm4a_hlr_stress")
        if h4:
            nll4 = h4["oss53_nll_paired"]
            un4 = h4.get("unseen_repo_nll_paired")
            acc4 = h4["oss53_acc_paired"]
            he4 = h4["humaneval_164_mcnemar"]
            gsm4 = h4["gsm8k_100_mcnemar"]
            un_clause = (
                f" Unseen-Repo 49 NLL: `{un4['n_b_lt_a']}/49` lower, {_fmt_p_wilcoxon(un4)}."
                if un4
                else ""
            )
            lines.append(
                f"**Exact Paired Tests (`arm4b` vs `arm4a` on `{t3['model_id']}` NF4):** "
                f"OSS-53 Macro NLL `{nll4['mean_a']:.4f} -> {nll4['mean_b']:.4f}` "
                f"(Δ `{nll4['mean_delta_b_minus_a']:+.4f}`, `{nll4['n_b_lt_a']}/53` lower, {_fmt_p_wilcoxon(nll4)}).{un_clause} "
                f"Task-Weighted Macro Diff Top-1 Acc `{100.0 * acc4['mean_delta_b_minus_a']:+.2f} pp` "
                f"(`{acc4['n_b_gt_a']}/53` higher, {_fmt_p_wilcoxon(acc4)}). "
                f"HumanEval-164 `{he4['delta_pp']:+.2f} pp` ({he4['a_only']}A/{he4['b_only']}B, exact McNemar "
                f"`p = {_fmt_p_mcnemar(he4['exact_mcnemar_p'])}`). "
                f"GSM8K-100 `{gsm4['delta_pp']:+.2f} pp` ({gsm4['a_only']}A/{gsm4['b_only']}B, exact McNemar "
                f"`p = {_fmt_p_mcnemar(gsm4['exact_mcnemar_p'])}`)."
            )
            lines.append("")

    # Section 4: Provenance, Dataset Digests, and Hardware Memory Audit
    lines.append("## 4. Dataset Digests, Provenance Attestation Scope, and CUDA Memory Audit")
    lines.append("")

    dpa = bundle.get("dataset_provenance_audit")
    if dpa:
        sp = dpa["split"]
        lines.append("### 4.1 Dataset Split and Digest Scope")
        lines.append("")
        lines.append(
            f"The local manifest contains `{sp['manifest_total_tasks']}` tasks split into `{sp['train_unique_task_ids']}` "
            f"training tasks (`{sp['sft_trajectories']}` SFT trajectories, `{sp['dpo_pairs']}` DPO training pairs across "
            f"`{sp['dpo_unique_task_ids']}` unique training task IDs) and `{sp['heldout_oss_tasks']}` held-out tasks "
            f"with `{sp['train_heldout_task_id_overlap']}` task-ID overlap. The `53` held-out tasks cover "
            f"`{sp['heldout_unique_repos']}` repositories (`{sp['strictly_unseen_repo_task_count']}` tasks across "
            f"`{sp['strictly_unseen_repo_count']}` strictly unseen repositories and `4` tasks in `4` overlapping "
            f"repositories), totaling `{sp['total_diff_tokens']:,}` diff tokens and `{sp['total_added_tokens']:,}` added tokens. "
            f"{dpa['attestation_scope']}"
        )
        lines.append("")
        lines.append("| Artifact or Split Identity | Digest Source | SHA-256 |")
        lines.append("|---|---|---|")
        for k_rec, v_rec in dpa["receipt_recorded_digests"].items():
            if v_rec:
                lines.append(f"| `{k_rec}` | Recorded in receipts | `{v_rec}` |")
        for k_f, v_f in dpa["local_posthoc_file_sha256"].items():
            lines.append(f"| `{k_f}` | Post-hoc local file hash | `{v_f}` |")
        for k_s, v_s in dpa["local_posthoc_split_sha256"].items():
            lines.append(f"| `{k_s}` | Post-hoc local sorted JSON array | `{v_s}` |")
        lines.append("")

    prov_rows = bundle.get("provenance_audit", [])
    if prov_rows:
        lines.append("### 4.2 Complete Receipt Provenance and CUDA Memory Audit (Legacy and New Receipts)")
        lines.append("")
        over_models = sorted(
            {
                f"`{pr['model_id']}` (`{str(pr['quantization']).upper()}`)"
                for pr in prov_rows
                if pr.get("exceeds_12gib_reserved") and pr.get("model_id")
            }
        )
        under_only_models = sorted(
            {
                f"`{pr['model_id']}` (`{str(pr['quantization']).upper()}`)"
                for pr in prov_rows
                if pr.get("model_id")
            }
            - set(over_models)
        )
        over_count = sum(1 for pr in prov_rows if pr.get("exceeds_12gib_reserved"))
        if over_models and under_only_models:
            mem_scope_clause = (
                f"while peak reserved CUDA memory exceeds `12 GiB` on `{over_count}` of `{len(prov_rows)}` receipts "
                f"(in {', '.join(over_models)}, whereas every {', '.join(under_only_models)} receipt remains below "
                f"`12 GiB` on both allocated and reserved counters)."
            )
        elif over_models:
            mem_scope_clause = (
                f"while peak reserved CUDA memory exceeds `12 GiB` on `{over_count}` of `{len(prov_rows)}` receipts "
                f"(across {', '.join(over_models)})."
            )
        else:
            mem_scope_clause = "and peak reserved CUDA memory also remains below `12 GiB` on every audited receipt."
        lines.append(
            "All legacy receipts (`results_qwen3_4b_bf16/` and `results_deepseek_r1_7b_nf4/`) lack "
            "`runner_sha256` and `base_revision` fields. Model-level revision and runner hashes in "
            "`analysis_causal_multiseed.json` come strictly from the verified new-runner receipts "
            "(`run_causal_multiseed_ablation.py`, which agree identically within each model on `runner_sha256`, "
            "`base_revision`, tokenizer/config hashes, `train_rlvr_recipe_sha256`, and `eval_retention_sha256`). "
            "Both peak allocated and peak reserved CUDA memory are listed below. Peak allocated CUDA memory stays "
            f"below `12 GiB` on every receipt, {mem_scope_clause}"
        )
        lines.append("")
        lines.append(
            "| Receipt | Tier | Model | Quant | Seed | `base_revision` | `runner_sha256` | "
            "Peak Allocated CUDA | Peak Reserved CUDA | Reserved > 12 GiB | End Temp |"
        )
        lines.append("|---|---|---|---|---:|---|---|---:|---:|---|---:|")
        for pr in prov_rows:
            temp_s = f"{pr['gpu_temp_end_c']:.1f}°C" if pr.get("gpu_temp_end_c") is not None else "n/a (legacy)"
            rev_s = f"`{str(pr['base_revision'])[:12]}`" if pr.get("base_revision") else "missing (legacy)"
            sha_s = f"`{str(pr['runner_sha256'])[:12]}`" if pr.get("runner_sha256") else "missing (legacy)"
            alloc_v = pr.get("peak_allocated_cuda_gib")
            res_v = pr.get("peak_reserved_cuda_gib")
            alloc_s = f"`{alloc_v:.4f} GiB`" if alloc_v is not None else "n/a"
            res_s = f"`{res_v:.4f} GiB`" if res_v is not None else "n/a"
            over_s = "YES" if pr.get("exceeds_12gib_reserved") else ("NO" if res_v is not None else "n/a")
            lines.append(
                f"| `{pr['rel_path']}` | `{pr['receipt_tier']}` | `{pr['model_id']}` | `{pr['quantization']}` | "
                f"`{pr['seed']}` | {rev_s} | {sha_s} | {alloc_s} | {res_s} | {over_s} | {temp_s} |"
            )
        lines.append("")

    fleet = bundle.get("colab_fleet_analysis")
    if isinstance(fleet, Mapping) and fleet.get("models"):
        lines.append("## 5. Colab Fleet Multi-Model and Multi-Seed Analysis")
        lines.append("")
        lines.append(
            f"Discovered `{fleet['total_fleet_receipts']}` verified arm receipt(s) across "
            f"`{len(fleet['models'])}` model configuration(s) from `{len(fleet['search_dirs'])}` "
            f"opt-in fleet/extra results director{'y' if len(fleet['search_dirs']) == 1 else 'ies'}."
        )
        lines.append("")
        for m_idx, m_entry in enumerate(fleet["models"], start=1):
            lines.append(
                f"### 5.{m_idx} `{m_entry['model_id']}` (`{str(m_entry['quantization']).upper()}`, "
                f"slug `{m_entry['model_slug']}`)"
            )
            lines.append("")
            for s_entry in m_entry["per_seed"]:
                lines.append(f"#### Seed `{s_entry['seed']}` ({len(s_entry['arms'])} arms)")
                lines.append("")
                lines.append(
                    "| Arm | Regime | HumanEval-164 (Δ Base) | GSM8K-100 (Δ Base) | "
                    "OSS-53 Micro / Macro NLL | Token-Weighted Micro Diff Top-1 % | "
                    "Task-Weighted Macro Diff Top-1 % | Post-Cons Max Raw / Scale Leak | Peak Alloc / Res CUDA |"
                )
                lines.append("|---|---|---|---|---|---|---|---|---|")
                for a in s_entry["arms"]:
                    reg = "Untrained base" if a["steps"] == 0 else f"{a['steps']} @ `{a['lr']:.0e}`"
                    lines.append(
                        f"| `{a['arm']}` | {reg} | "
                        f"{a['humaneval_passed']}/{a['humaneval_total']} ({a['humaneval_pct']:.2f}%, {a['humaneval_delta_pp']:+.2f} pp) | "
                        f"{a['gsm8k_passed']}/{a['gsm8k_total']} ({a['gsm8k_pct']:.1f}%, {a['gsm8k_delta_pp']:+.2f} pp) | "
                        f"{a['oss53_micro_nll']:.4f} / {a['oss53_macro_nll']:.4f} | "
                        f"{a['oss53_micro_top1_acc_pct']:.2f}% | {a['oss53_macro_top1_acc_pct']:.2f}% | "
                        f"{_fmt_sci(a.get('raw_leak_post_cons'))} / {_fmt_sci(a.get('scale_leak_post_cons'))} | "
                        f"{_fmt_mem_pair(a.get('peak_allocated_cuda_gib'), a.get('peak_reserved_cuda_gib'))} |"
                    )
                lines.append("")
                cmps = s_entry.get("comparisons") or {}
                if cmps:
                    lines.append("| Pairwise Contrast | Scope | OSS-53 Macro NLL Δ (wins/53, Exact DP) | HumanEval Δ (McNemar) | GSM8K Δ (McNemar) |")
                    lines.append("|---|---|---|---|---|")
                    for cname, cobj in cmps.items():
                        nll = cobj["oss53_nll_paired"]
                        he = cobj["humaneval_164_mcnemar"]
                        gsm = cobj["gsm8k_100_mcnemar"]
                        lines.append(
                            f"| `{cname}` | {_contrast_scope_badge(cobj['contrast_type'])} | "
                            f"`{nll['mean_delta_b_minus_a']:+.4f}` (`{nll['n_b_lt_a']}/53`, {_fmt_p_wilcoxon(nll)}) | "
                            f"`{he['delta_pp']:+.2f} pp` (`p = {_fmt_p_mcnemar(he['exact_mcnemar_p'])}`) | "
                            f"`{gsm['delta_pp']:+.1f} pp` (`p = {_fmt_p_mcnemar(gsm['exact_mcnemar_p'])}`) |"
                        )
                    lines.append("")
            ms_list = m_entry.get("multiseed_pairs") or []
            for ms in ms_list:
                agg = ms["aggregate"]
                lines.append(
                    f"**Multi-Seed Pair `{ms['label']}` (`n = {agg['n_seeds']}` seeds `{agg['seeds']}`):** "
                    f"OSS-53 Macro NLL Δ `{agg['delta_oss53_macro_nll']['mean']:+.4f} ± {agg['delta_oss53_macro_nll']['sd']:.4f}`, "
                    f"HumanEval Δ `{agg['delta_humaneval_pp']['mean']:+.2f} ± {agg['delta_humaneval_pp']['sd']:.2f} pp`, "
                    f"GSM8K Δ `{agg['delta_gsm8k_pp']['mean']:+.2f} ± {agg['delta_gsm8k_pp']['sd']:.2f} pp`."
                )
                lines.append("")

    return "\n".join(lines).strip() + "\n"


COLAB_FLEET_MODEL_SLUGS: tuple[str, ...] = (
    "qwen3_4b_bf16",
    "deepseek_r1_7b_bf16",
    "qwen3_8b_bf16",
    "qwen3_14b_bf16",
    "deepseek_r1_llama_8b_bf16",
    "deepseek_r1_7b_nf4",
    "qwen3_8b_nf4",
    "deepseek_r1_llama_8b_nf4",
)

COLAB_MODEL_ID_TO_SLUG_PREFIX: dict[str, str] = {
    "Qwen/Qwen3-4B": "qwen3_4b",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B": "deepseek_r1_7b",
    "unsloth/DeepSeek-R1-Distill-Qwen-7B": "deepseek_r1_7b",
    "Qwen/Qwen3-8B": "qwen3_8b",
    "Qwen/Qwen3-14B": "qwen3_14b",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "deepseek_r1_llama_8b",
}

FLEET_ARM_ORDER: tuple[str, ...] = (
    "arm0_base",
    "arm1_naive_sft",
    "arm2_naive_sft_dpo",
    "arm3_wonm_v3_sft_dpo",
    "arm4a_stress_naive_hlr",
    "arm4c_naive_scale085",
    "arm4d_wonm_v3_scale100",
    "arm4e_wonm_v3_scale100_clamped",
    "arm4b_stress_wonm_v3_hlr",
)

FLEET_PAIR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("4e_vs_4d_shared_state_clamp_only_at_scale100", "arm4d_wonm_v3_scale100", "arm4e_wonm_v3_scale100_clamped"),
    ("4d_vs_4a_wonm_pkg_scale100_unclamped_vs_naive", "arm4a_stress_naive_hlr", "arm4d_wonm_v3_scale100"),
    ("4c_vs_4a_cons085_clamp_vs_naive_pkg", "arm4a_stress_naive_hlr", "arm4c_naive_scale085"),
    ("4b_vs_4a_full_wonm_cons_pkg_vs_naive", "arm4a_stress_naive_hlr", "arm4b_stress_wonm_v3_hlr"),
    ("4b_vs_4c_wonm_pkg_vs_naive_given_cons085_clamp", "arm4c_naive_scale085", "arm4b_stress_wonm_v3_hlr"),
    ("4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp", "arm4c_naive_scale085", "arm4d_wonm_v3_scale100"),
    ("4e_vs_4c_wonm_clamped_scale100_vs_naive_cons085_clamp", "arm4c_naive_scale085", "arm4e_wonm_v3_scale100_clamped"),
    ("arm3_vs_arm2_lowlr_wonm_vs_naive", "arm2_naive_sft_dpo", "arm3_wonm_v3_sft_dpo"),
)

FLEET_MULTISEED_PAIR_SPECS: tuple[tuple[str, str, str], ...] = (
    ("stress_4b_vs_4a", "arm4a_stress_naive_hlr", "arm4b_stress_wonm_v3_hlr"),
    ("stress_4d_vs_4a", "arm4a_stress_naive_hlr", "arm4d_wonm_v3_scale100"),
    ("stress_4e_vs_4d", "arm4d_wonm_v3_scale100", "arm4e_wonm_v3_scale100_clamped"),
    ("std_arm3_vs_arm2", "arm2_naive_sft_dpo", "arm3_wonm_v3_sft_dpo"),
)


def _safe_rel_path(root: Path, rpath: Path) -> str:
    try:
        return str(rpath.relative_to(root))
    except ValueError:
        try:
            return str(rpath.resolve().relative_to(root.resolve()))
        except ValueError:
            return str(rpath.resolve())


def _infer_fleet_model_slug(rec: Mapping[str, Any], rpath: Path) -> str:
    """Resolve canonical model slug across Colab BF16 (4B/7B/8B/14B) and legacy NF4/BF16 layouts."""
    model_id = str(rec.get("model_id") or "").strip()
    quant = str(rec.get("quantization") or "bf16").strip().lower()
    if model_id in COLAB_MODEL_ID_TO_SLUG_PREFIX:
        return f"{COLAB_MODEL_ID_TO_SLUG_PREFIX[model_id]}_{quant}"
    # Fallback to directory slug if parent matches a known model slug
    for part in reversed(rpath.parts[:-1]):
        if part in COLAB_FLEET_MODEL_SLUGS:
            return part
    base_name = model_id.split("/")[-1].lower() if model_id else rpath.parent.name.lower()
    norm = re.sub(r"[^a-z0-9]+", "_", base_name).strip("_")
    return f"{norm}_{quant}" if not norm.endswith(f"_{quant}") else norm


def _is_valid_arm_receipt(rec: Any, rpath: Path) -> bool:
    if not isinstance(rec, Mapping):
        return False
    if rec.get("dry_run") is True:
        return False
    if "dry_run" in rpath.name.lower():
        return False
    arm_name = str(rec.get("arm_name") or "").strip()
    if not arm_name:
        if rpath.name.endswith("_receipt.json"):
            arm_name = rpath.name[: -len("_receipt.json")]
        else:
            return False
    if not arm_name.startswith("arm"):
        return False
    for req_key in ("eval_heldout_oss_53", "eval_humaneval_164", "eval_gsm8k_100"):
        blk = rec.get(req_key)
        if not isinstance(blk, Mapping) or not isinstance(blk.get("per_item"), list) or not blk["per_item"]:
            return False
    seed = rec.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        return False
    return True


def discover_fleet_receipts(search_dirs: Sequence[Path]) -> tuple[dict[str, dict[int, dict[str, Path]]], list[Path]]:
    """Discover all valid arm receipts across Colab fleet (`<slug>/seed<S>`, `results_colab_*`) and legacy dirs.

    Fails closed if any supplied directory does not exist or if conflicting duplicate receipts exist
    for the same `(model_slug, seed, arm_name)`.
    """
    discovered: dict[str, dict[int, dict[str, Path]]] = {}
    seen_shas: dict[tuple[str, int, str], tuple[str, Path]] = {}
    all_paths: list[Path] = []

    resolved_dirs: list[Path] = []
    for raw_d in search_dirs:
        dp = Path(raw_d)
        if not dp.exists() or not dp.is_dir():
            raise FileNotFoundError(f"FAIL-CLOSED: Supplied --fleet-dir / --extra-results-dir not found: {dp}")
        resolved_dirs.append(dp)

    candidate_files: list[Path] = []
    for dp in resolved_dirs:
        for rpath in sorted(dp.rglob("*_receipt.json")):
            if rpath.is_file():
                candidate_files.append(rpath)

    for rpath in candidate_files:
        try:
            rec = _load_receipt(rpath)
        except Exception as exc:
            raise ValueError(f"FAIL-CLOSED: Unreadable receipt JSON under fleet dir: {rpath} ({exc})") from exc
        if not _is_valid_arm_receipt(rec, rpath):
            continue
        slug = _infer_fleet_model_slug(rec, rpath)
        seed = int(rec["seed"])
        arm_name = str(rec.get("arm_name") or rpath.name[: -len("_receipt.json")]).strip()
        key = (slug, seed, arm_name)
        rsha = _sha256_file(rpath)
        if key in seen_shas:
            prev_sha, prev_path = seen_shas[key]
            if prev_sha != rsha:
                raise ValueError(
                    f"FAIL-CLOSED: Conflicting duplicate receipts for {key}: {prev_path} ({prev_sha[:12]}) vs {rpath} ({rsha[:12]})"
                )
            continue
        seen_shas[key] = (rsha, rpath)
        discovered.setdefault(slug, {}).setdefault(seed, {})[arm_name] = rpath
        all_paths.append(rpath)

    return discovered, all_paths


def analyze_fleet_model_seed(
    *,
    model_slug: str,
    seed: int,
    arm_paths: Mapping[str, Path],
    fallback_base_path: Path | None,
    data_dir: Path,
) -> dict[str, Any]:
    """Analyze ANY subset of arms (including base+4d+4e or full 8-arm suite) for one `(model_slug, seed)`."""
    ordered_arms = [a for a in FLEET_ARM_ORDER if a in arm_paths] + sorted(
        a for a in arm_paths if a not in FLEET_ARM_ORDER
    )
    if not ordered_arms:
        raise ValueError(f"Empty arm_paths for {model_slug} seed={seed}")

    base_path = arm_paths.get("arm0_base") or fallback_base_path
    has_untrained_base = base_path is not None and base_path.is_file()
    ref_rec = _load_receipt(base_path) if has_untrained_base else _load_receipt(arm_paths[ordered_arms[0]])

    oss_task_ids = [str(x["task_id"]) for x in ref_rec["eval_heldout_oss_53"]["per_item"]]
    split = analyze_dataset_split(data_dir, heldout_task_ids=oss_task_ids) if data_dir.is_dir() else None
    unseen_ids = sorted(split["strictly_unseen_repo_task_ids"]) if split else []

    base_aligned = _extract_aligned_arm(ref_rec, ref_rec, label=f"fleet.{model_slug}.s{seed}.ref")
    aligned: dict[str, dict[str, Any]] = {}
    exact_by_arm: dict[str, dict[str, Fraction]] = {}
    summaries: dict[str, dict[str, Any]] = {}

    for arm_name in ordered_arms:
        raw_rec = _load_receipt(arm_paths[arm_name])
        if arm_name == "arm0_base" and has_untrained_base and arm_paths[arm_name] == base_path:
            al = base_aligned
        else:
            al = _extract_aligned_arm(raw_rec, ref_rec, label=f"fleet.{model_slug}.s{seed}.{arm_name}")
        aligned[arm_name] = al
        exact_by_arm[arm_name] = _compute_exact_item_metrics(al, unseen_ids=unseen_ids)
        summaries[arm_name] = _summarize_arm_metrics(al, base_aligned, arm_label=arm_name, unseen_ids=unseen_ids)

    comparisons: dict[str, Any] = {}
    for cmp_name, a_name, b_name in FLEET_PAIR_SPECS:
        if a_name in aligned and b_name in aligned:
            ctype = "matched_seed_pair"
            cnote = f"Matched seed={seed} comparison ({b_name} vs {a_name})"
            if cmp_name == "4e_vs_4d_shared_state_clamp_only_at_scale100":
                s4e = summaries[b_name]
                if s4e.get("chained_from_arm") == a_name:
                    ctype = "exact_shared_trajectory"
                    cnote = f"Exact shared pre-consolidation state contrast ({b_name} chained from {a_name})"
            comparisons[cmp_name] = _compare_pair(
                aligned[a_name],
                aligned[b_name],
                a_name=a_name,
                b_name=b_name,
                unseen_ids=unseen_ids,
                contrast_type=ctype,
                contrast_note=cnote,
            )

    factorial_2x2: dict[str, dict[str, float]] | None = None
    factorial_2x2_exact: dict[str, dict[str, float]] | None = None
    if all(
        k in exact_by_arm
        for k in (
            "arm4a_stress_naive_hlr",
            "arm4c_naive_scale085",
            "arm4d_wonm_v3_scale100",
            "arm4b_stress_wonm_v3_hlr",
        )
    ):
        factorial_2x2 = {}
        factorial_2x2_exact = {}
        for mkey in (
            "oss53_macro_nll",
            "oss53_micro_nll",
            "unseen_repo_macro_nll",
            "oss53_micro_top1_acc_pct",
            "oss53_macro_top1_acc_pct",
            "humaneval_pct",
            "gsm8k_pct",
        ):
            va = exact_by_arm["arm4a_stress_naive_hlr"][mkey]
            vc = exact_by_arm["arm4c_naive_scale085"][mkey]
            vd = exact_by_arm["arm4d_wonm_v3_scale100"][mkey]
            vb = exact_by_arm["arm4b_stress_wonm_v3_hlr"][mkey]
            f_row: dict[str, Fraction] = {
                "arm4a": va,
                "arm4c": vc,
                "arm4d": vd,
                "arm4b": vb,
                "total_4b_minus_4a": vb - va,
                "wonm_pkg_unclamped_4d_minus_4a": vd - va,
                "cons_pkg_on_naive_4c_minus_4a": vc - va,
                "wonm_pkg_given_cons_4b_minus_4c": vb - vc,
                "cons_pkg_given_wonm_4b_minus_4d": vb - vd,
                "main_effect_wonm_pkg": (vd - va + vb - vc) / Fraction(2),
                "main_effect_cons_pkg": (vc - va + vb - vd) / Fraction(2),
                "interaction_wonm_x_cons": (vb - vc) - (vd - va),
            }
            if "arm4e_wonm_v3_scale100_clamped" in exact_by_arm:
                ve = exact_by_arm["arm4e_wonm_v3_scale100_clamped"][mkey]
                f_row["arm4e"] = ve
                f_row["shared_state_clamp_only_4e_minus_4d"] = ve - vd
                f_row["legacy_scale085_vs_new_clamped_4b_minus_4e"] = vb - ve
            factorial_2x2[mkey] = {k: round(float(v), 6) for k, v in f_row.items()}
            factorial_2x2_exact[mkey] = {k: float(v) for k, v in f_row.items()}

    return {
        "seed": seed,
        "has_untrained_base": has_untrained_base,
        "arm_order": ordered_arms,
        "arms": [summaries[a] for a in ordered_arms],
        "comparisons": comparisons,
        "factorial_2x2": factorial_2x2,
        "factorial_2x2_exact": factorial_2x2_exact,
    }


def _provenance_row(root: Path, rpath: Path) -> dict[str, Any]:
    rec = _load_receipt(rpath)
    cm = rec.get("cuda_memory") or {}
    alloc = cm.get("arm_peak_allocated_gib")
    res = cm.get("arm_peak_reserved_gib")
    return {
        "rel_path": _safe_rel_path(root, rpath),
        "receipt_tier": "new" if rec.get("runner_sha256") else "legacy",
        "model_id": rec.get("model_id"),
        "quantization": rec.get("quantization"),
        "seed": rec.get("seed"),
        "base_revision": rec.get("base_revision"),
        "runner_sha256": rec.get("runner_sha256"),
        "peak_allocated_cuda_gib": alloc,
        "peak_reserved_cuda_gib": res,
        "exceeds_12gib_reserved": (float(res) > 12.0) if res is not None else None,
        "gpu_temp_end_c": ((rec.get("environment") or {}).get("gpu_telemetry_end") or {}).get("temp_c"),
    }


def build_analysis_bundle(
    root: Path,
    *,
    fleet_dirs: Sequence[Path] | None = None,
    extra_results_dirs: Sequence[Path] | None = None,
    data_dir: Path | None = None,
    fail_on_empty_fleet: bool = False,
) -> dict[str, Any]:
    """Build the complete JSON analysis bundle from receipts under `root` (and optional opt-in fleet/extra dirs)."""
    if data_dir is not None:
        resolved_data_dir = data_dir
    elif (root / "data").is_dir():
        resolved_data_dir = root / "data"
    else:
        resolved_data_dir = THIS_DIR / "data"
    data_dir = resolved_data_dir
    bundle: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "causal_disentanglement": [],
        "multiseed_replication": [],
        "third_architecture": None,
        "dataset_provenance_audit": None,
        "provenance_audit": [],
        "memory_summary": {},
    }

    audited_paths: list[Path] = []
    sample_base_rec: dict[str, Any] | None = None
    sample_wonm_rec: dict[str, Any] | None = None

    # Priority 1: Seed-42 Factorial Component Analysis
    causal_specs = [
        ("qwen3_4b_bf16", root / "results_qwen3_4b_bf16", root / "results_causal_disentanglement" / "qwen3_4b_bf16"),
        (
            "deepseek_r1_7b_nf4",
            root / "results_deepseek_r1_7b_nf4",
            root / "results_causal_disentanglement" / "deepseek_r1_7b_nf4",
        ),
        (
            "qwen3_8b_nf4",
            root / "results_qwen3_8b_nf4",
            root / "results_causal_disentanglement" / "qwen3_8b_nf4",
        ),
        (
            "deepseek_r1_llama_8b_nf4",
            root / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4",
            root / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4",
        ),
    ]
    for slug, orig_dir, c_dir in causal_specs:
        if (
            (orig_dir / "arm0_base_receipt.json").is_file()
            and (orig_dir / "arm4a_stress_naive_hlr_receipt.json").is_file()
            and (orig_dir / "arm4b_stress_wonm_v3_hlr_receipt.json").is_file()
            and (c_dir / "arm4c_naive_scale085_receipt.json").is_file()
            and (c_dir / "arm4d_wonm_v3_scale100_receipt.json").is_file()
        ):
            bundle["causal_disentanglement"].append(
                analyze_causal_model(
                    model_slug=slug,
                    orig_suite_dir=orig_dir,
                    causal_dir=c_dir,
                    data_dir=data_dir,
                )
            )
            for p in (
                orig_dir / "arm0_base_receipt.json",
                orig_dir / "arm4a_stress_naive_hlr_receipt.json",
                orig_dir / "arm4b_stress_wonm_v3_hlr_receipt.json",
                c_dir / "arm4c_naive_scale085_receipt.json",
                c_dir / "arm4d_wonm_v3_scale100_receipt.json",
                c_dir / "arm4e_wonm_v3_scale100_clamped_receipt.json",
            ):
                if p.is_file():
                    audited_paths.append(p)
            if sample_base_rec is None and (orig_dir / "arm0_base_receipt.json").is_file():
                sample_base_rec = _load_receipt(orig_dir / "arm0_base_receipt.json")
            if sample_wonm_rec is None and (c_dir / "arm4d_wonm_v3_scale100_receipt.json").is_file():
                sample_wonm_rec = _load_receipt(c_dir / "arm4d_wonm_v3_scale100_receipt.json")

    # Priority 2: Multi-Seed Replication (42, 43, 44)
    ms_ds_dirs: dict[int, Path] = {42: root / "results_deepseek_r1_7b_nf4"}
    for s in (43, 44):
        d = root / "results_multiseed" / f"deepseek_r1_7b_nf4_seed{s}"
        if (d / "arm2_naive_sft_dpo_receipt.json").is_file() and (d / "arm3_wonm_v3_sft_dpo_receipt.json").is_file():
            ms_ds_dirs[s] = d
    if len(ms_ds_dirs) >= 2:
        bundle["multiseed_replication"].append(
            analyze_multiseed_pair(
                label="deepseek_r1_7b_nf4_std_lr5e5",
                model_id="unsloth/DeepSeek-R1-Distill-Qwen-7B",
                quantization="nf4",
                arm_a_name="arm2_naive_sft_dpo",
                arm_b_name="arm3_wonm_v3_sft_dpo",
                base_receipt_path=root / "results_deepseek_r1_7b_nf4" / "arm0_base_receipt.json",
                seed_dirs=ms_ds_dirs,
                data_dir=data_dir,
            )
        )
        for sdir in ms_ds_dirs.values():
            for fn in ("arm2_naive_sft_dpo_receipt.json", "arm3_wonm_v3_sft_dpo_receipt.json"):
                if (sdir / fn).is_file():
                    audited_paths.append(sdir / fn)

    ms_q4_dirs: dict[int, Path] = {42: root / "results_qwen3_4b_bf16"}
    for s in (43, 44):
        d = root / "results_multiseed" / f"qwen3_4b_bf16_seed{s}"
        if (d / "arm4a_stress_naive_hlr_receipt.json").is_file() and (
            d / "arm4b_stress_wonm_v3_hlr_receipt.json"
        ).is_file():
            ms_q4_dirs[s] = d
    if len(ms_q4_dirs) >= 2:
        bundle["multiseed_replication"].append(
            analyze_multiseed_pair(
                label="qwen3_4b_bf16_stress_lr2e4",
                model_id="Qwen/Qwen3-4B",
                quantization="bf16",
                arm_a_name="arm4a_stress_naive_hlr",
                arm_b_name="arm4b_stress_wonm_v3_hlr",
                base_receipt_path=root / "results_qwen3_4b_bf16" / "arm0_base_receipt.json",
                seed_dirs=ms_q4_dirs,
                data_dir=data_dir,
            )
        )
        for sdir in ms_q4_dirs.values():
            for fn in ("arm4a_stress_naive_hlr_receipt.json", "arm4b_stress_wonm_v3_hlr_receipt.json"):
                if (sdir / fn).is_file():
                    audited_paths.append(sdir / fn)

    # Priority 4B: Multi-Seed Replication on Qwen/Qwen3-8B NF4 (seeds 42, 43, 44)
    q8_orig = root / "results_qwen3_8b_nf4"
    q8_causal = root / "results_causal_disentanglement" / "qwen3_8b_nf4"
    if (q8_orig / "arm0_base_receipt.json").is_file():
        ms_q8_4b_dirs: dict[int, Path | tuple[Path, Path]] = {}
        if (q8_orig / "arm4a_stress_naive_hlr_receipt.json").is_file() and (
            q8_orig / "arm4b_stress_wonm_v3_hlr_receipt.json"
        ).is_file():
            ms_q8_4b_dirs[42] = q8_orig
        for s in (43, 44):
            d = root / "results_multiseed" / f"qwen3_8b_nf4_seed{s}"
            if (d / "arm4a_stress_naive_hlr_receipt.json").is_file() and (
                d / "arm4b_stress_wonm_v3_hlr_receipt.json"
            ).is_file():
                ms_q8_4b_dirs[s] = d
        if len(ms_q8_4b_dirs) >= 2:
            bundle["multiseed_replication"].append(
                analyze_multiseed_pair(
                    label="qwen3_8b_nf4_stress_lr2e4_4b_vs_4a",
                    model_id="Qwen/Qwen3-8B",
                    quantization="nf4",
                    arm_a_name="arm4a_stress_naive_hlr",
                    arm_b_name="arm4b_stress_wonm_v3_hlr",
                    base_receipt_path=q8_orig / "arm0_base_receipt.json",
                    seed_dirs=ms_q8_4b_dirs,
                    data_dir=data_dir,
                )
            )

        ms_q8_4d_dirs: dict[int, Path | tuple[Path, Path]] = {}
        if (q8_orig / "arm4a_stress_naive_hlr_receipt.json").is_file() and (
            q8_causal / "arm4d_wonm_v3_scale100_receipt.json"
        ).is_file():
            ms_q8_4d_dirs[42] = (q8_orig, q8_causal)
        for s in (43, 44):
            d = root / "results_multiseed" / f"qwen3_8b_nf4_seed{s}"
            if (d / "arm4a_stress_naive_hlr_receipt.json").is_file() and (
                d / "arm4d_wonm_v3_scale100_receipt.json"
            ).is_file():
                ms_q8_4d_dirs[s] = d
        if len(ms_q8_4d_dirs) >= 2:
            bundle["multiseed_replication"].append(
                analyze_multiseed_pair(
                    label="qwen3_8b_nf4_stress_lr2e4_4d_vs_4a",
                    model_id="Qwen/Qwen3-8B",
                    quantization="nf4",
                    arm_a_name="arm4a_stress_naive_hlr",
                    arm_b_name="arm4d_wonm_v3_scale100",
                    base_receipt_path=q8_orig / "arm0_base_receipt.json",
                    seed_dirs=ms_q8_4d_dirs,
                    data_dir=data_dir,
                )
            )

        ms_q8_4d_4b_dirs: dict[int, Path | tuple[Path, Path]] = {}
        if (q8_orig / "arm4b_stress_wonm_v3_hlr_receipt.json").is_file() and (
            q8_causal / "arm4d_wonm_v3_scale100_receipt.json"
        ).is_file():
            ms_q8_4d_4b_dirs[42] = (q8_orig, q8_causal)
        for s in (43, 44):
            d = root / "results_multiseed" / f"qwen3_8b_nf4_seed{s}"
            if (d / "arm4b_stress_wonm_v3_hlr_receipt.json").is_file() and (
                d / "arm4d_wonm_v3_scale100_receipt.json"
            ).is_file():
                ms_q8_4d_4b_dirs[s] = d
        if len(ms_q8_4d_4b_dirs) >= 2:
            bundle["multiseed_replication"].append(
                analyze_multiseed_pair(
                    label="qwen3_8b_nf4_stress_lr2e4_4d_vs_4b",
                    model_id="Qwen/Qwen3-8B",
                    quantization="nf4",
                    arm_a_name="arm4b_stress_wonm_v3_hlr",
                    arm_b_name="arm4d_wonm_v3_scale100",
                    base_receipt_path=q8_orig / "arm0_base_receipt.json",
                    seed_dirs=ms_q8_4d_4b_dirs,
                    data_dir=data_dir,
                )
            )

    # Priority 5: Cross-Family Multi-Seed Replication on Meta Llama-3.1-8B (DeepSeek-R1-Distill-Llama-8B NF4, seeds 42/43/44)
    llama8_causal = root / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4"
    if (llama8_causal / "arm0_base_receipt.json").is_file():
        llama8_pair_specs = [
            ("deepseek_r1_llama_8b_nf4_stress_lr2e4_4b_vs_4a", "arm4a_stress_naive_hlr", "arm4b_stress_wonm_v3_hlr"),
            ("deepseek_r1_llama_8b_nf4_stress_lr2e4_4d_vs_4a", "arm4a_stress_naive_hlr", "arm4d_wonm_v3_scale100"),
            ("deepseek_r1_llama_8b_nf4_stress_lr2e4_4d_vs_4b", "arm4b_stress_wonm_v3_hlr", "arm4d_wonm_v3_scale100"),
            ("deepseek_r1_llama_8b_nf4_stress_lr2e4_4e_vs_4d", "arm4d_wonm_v3_scale100", "arm4e_wonm_v3_scale100_clamped"),
        ]
        for pair_label, arm_a_n, arm_b_n in llama8_pair_specs:
            ms_l8_dirs: dict[int, Path | tuple[Path, Path]] = {}
            if (llama8_causal / f"{arm_a_n}_receipt.json").is_file() and (
                llama8_causal / f"{arm_b_n}_receipt.json"
            ).is_file():
                ms_l8_dirs[42] = llama8_causal
            for s in (43, 44):
                d = root / "results_multiseed" / f"deepseek_r1_llama_8b_nf4_seed{s}"
                if (d / f"{arm_a_n}_receipt.json").is_file() and (d / f"{arm_b_n}_receipt.json").is_file():
                    ms_l8_dirs[s] = d
            if len(ms_l8_dirs) >= 2:
                bundle["multiseed_replication"].append(
                    analyze_multiseed_pair(
                        label=pair_label,
                        model_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                        quantization="nf4",
                        arm_a_name=arm_a_n,
                        arm_b_name=arm_b_n,
                        base_receipt_path=llama8_causal / "arm0_base_receipt.json",
                        seed_dirs=ms_l8_dirs,
                        data_dir=data_dir,
                    )
                )

    # Priority 3: Third Architecture (Qwen/Qwen3-8B NF4)
    q8_dir = root / "results_qwen3_8b_nf4"
    if (q8_dir / "arm0_base_receipt.json").is_file():
        t3 = analyze_suite(q8_dir, data_dir=data_dir)
        res_by_arm: dict[str, float | None] = {}
        for a in t3["arms"]:
            rp = q8_dir / f"{a['arm']}_receipt.json"
            if rp.is_file():
                raw_r = _load_receipt(rp)
                res_by_arm[a["arm"]] = (raw_r.get("cuda_memory") or {}).get("arm_peak_reserved_gib")
                audited_paths.append(rp)
        t3["peak_reserved_cuda_gib_by_arm"] = res_by_arm
        bundle["third_architecture"] = t3

    # Also include any additional receipts under new-runner result directories
    for subdir_name in ("results_causal_disentanglement", "results_multiseed", "results_qwen3_8b_nf4"):
        sroot = root / subdir_name
        if not sroot.is_dir():
            continue
        for rpath in sorted(sroot.rglob("*_receipt.json")):
            audited_paths.append(rpath)

    # Opt-in Colab fleet / extra results discovery (fail-closed on 0 receipts when requested)
    combined_fleet_dirs: list[Path] = []
    for seq in (fleet_dirs, extra_results_dirs):
        if seq:
            combined_fleet_dirs.extend(Path(p) for p in seq)

    if combined_fleet_dirs or fail_on_empty_fleet:
        discovered_fleet, fleet_paths = discover_fleet_receipts(combined_fleet_dirs)
        if not fleet_paths:
            raise ValueError(
                "FAIL-CLOSED: Zero valid arm receipts discovered under supplied --fleet-dir / --extra-results-dir "
                f"path(s): {[str(p) for p in combined_fleet_dirs]}"
            )
        audited_paths.extend(fleet_paths)
        ordered_slugs = [s for s in COLAB_FLEET_MODEL_SLUGS if s in discovered_fleet] + sorted(
            s for s in discovered_fleet if s not in COLAB_FLEET_MODEL_SLUGS
        )
        fleet_models_out: list[dict[str, Any]] = []
        for slug in ordered_slugs:
            seeds_map = discovered_fleet[slug]
            # Pick a deterministic fallback arm0_base for this model slug if present in any seed
            fallback_base: Path | None = None
            first_receipt_path: Path | None = None
            for sd in sorted(seeds_map):
                if first_receipt_path is None:
                    first_receipt_path = next(iter(seeds_map[sd].values()))
                if "arm0_base" in seeds_map[sd] and fallback_base is None:
                    fallback_base = seeds_map[sd]["arm0_base"]
            assert first_receipt_path is not None
            first_rec = _load_receipt(fallback_base or first_receipt_path)
            if sample_base_rec is None and fallback_base is not None:
                sample_base_rec = first_rec
            if sample_wonm_rec is None:
                for sd in sorted(seeds_map):
                    for cand_w in ("arm4d_wonm_v3_scale100", "arm4b_stress_wonm_v3_hlr", "arm3_wonm_v3_sft_dpo"):
                        if cand_w in seeds_map[sd]:
                            sample_wonm_rec = _load_receipt(seeds_map[sd][cand_w])
                            break
                    if sample_wonm_rec is not None:
                        break

            per_seed_entries: list[dict[str, Any]] = []
            for sd in sorted(seeds_map):
                per_seed_entries.append(
                    analyze_fleet_model_seed(
                        model_slug=slug,
                        seed=sd,
                        arm_paths=seeds_map[sd],
                        fallback_base_path=fallback_base,
                        data_dir=data_dir,
                    )
                )

            multiseed_pairs: list[dict[str, Any]] = []
            if fallback_base is not None:
                for pair_tag, arm_a_n, arm_b_n in FLEET_MULTISEED_PAIR_SPECS:
                    pair_seed_dirs: dict[int, Path | tuple[Path, Path]] = {}
                    for sd in sorted(seeds_map):
                        if arm_a_n in seeds_map[sd] and arm_b_n in seeds_map[sd]:
                            da = seeds_map[sd][arm_a_n].parent
                            db = seeds_map[sd][arm_b_n].parent
                            pair_seed_dirs[sd] = da if da == db else (da, db)
                    if len(pair_seed_dirs) >= 2:
                        multiseed_pairs.append(
                            analyze_multiseed_pair(
                                label=f"{slug}_{pair_tag}",
                                model_id=str(first_rec.get("model_id") or slug),
                                quantization=str(first_rec.get("quantization") or "bf16"),
                                arm_a_name=arm_a_n,
                                arm_b_name=arm_b_n,
                                base_receipt_path=fallback_base,
                                seed_dirs=pair_seed_dirs,
                                data_dir=data_dir,
                            )
                        )

            fleet_models_out.append(
                {
                    "model_slug": slug,
                    "model_id": str(first_rec.get("model_id") or slug),
                    "quantization": str(first_rec.get("quantization") or "bf16"),
                    "seeds": sorted(seeds_map.keys()),
                    "per_seed": per_seed_entries,
                    "multiseed_pairs": multiseed_pairs,
                }
            )

        bundle["colab_fleet_analysis"] = {
            "search_dirs": [str(p.resolve()) for p in combined_fleet_dirs],
            "total_fleet_receipts": len(fleet_paths),
            "model_slugs": ordered_slugs,
            "models": fleet_models_out,
        }

    # Deduplicate and sort audited receipt paths deterministically
    unique_paths = sorted(set(audited_paths), key=lambda p: _safe_rel_path(root, p))
    bundle["provenance_audit"] = [_provenance_row(root, p) for p in unique_paths]

    allocs = [r["peak_allocated_cuda_gib"] for r in bundle["provenance_audit"] if r["peak_allocated_cuda_gib"] is not None]
    ress = [r["peak_reserved_cuda_gib"] for r in bundle["provenance_audit"] if r["peak_reserved_cuda_gib"] is not None]
    bundle["memory_summary"] = {
        "total_audited_receipts": len(bundle["provenance_audit"]),
        "max_peak_allocated_cuda_gib": max(allocs) if allocs else None,
        "all_allocated_below_12gib": all(v < 12.0 for v in allocs) if allocs else None,
        "max_peak_reserved_cuda_gib": max(ress) if ress else None,
        "receipts_exceeding_12gib_reserved": sum(1 for v in ress if v > 12.0),
        "caveat": (
            "PyTorch CUDA allocator counters (arm_peak_allocated_gib and arm_peak_reserved_gib) do not establish "
            "peak physical GPU VRAM residency under WSL2/WDDM."
        ),
    }

    if sample_base_rec is not None:
        bundle["dataset_provenance_audit"] = _build_dataset_provenance_audit(
            data_dir,
            sample_receipt=sample_base_rec,
            wonm_receipt=sample_wonm_rec,
        )

    return bundle


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Seed-42 Factorial, Multi-Seed, Third-Architecture, and Colab Fleet Receipts")
    ap.add_argument("--root-dir", type=Path, default=THIS_DIR)
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional dataset directory override (default: <root-dir>/data)")
    ap.add_argument(
        "--fleet-dir",
        action="append",
        type=Path,
        default=None,
        help="Opt-in Colab fleet results directory (repeatable; discovers results_colab_*, qwen3_4b_bf16, deepseek_r1_7b_bf16, qwen3_8b_bf16, qwen3_14b_bf16, and legacy dirs; fails closed on 0 receipts)",
    )
    ap.add_argument(
        "--extra-results-dir",
        action="append",
        type=Path,
        default=None,
        help="Opt-in additional results directory to include in fleet discovery (repeatable; fails closed on 0 receipts)",
    )
    ap.add_argument("--json-out", type=Path, default=THIS_DIR / "analysis_causal_multiseed.json")
    ap.add_argument("--report-out", type=Path, default=THIS_DIR / "CAUSAL_AND_MULTISEED_REPORT.md")
    args = ap.parse_args()

    has_opt_in_fleet = bool(args.fleet_dir or args.extra_results_dir)
    try:
        bundle = build_analysis_bundle(
            args.root_dir,
            fleet_dirs=args.fleet_dir,
            extra_results_dirs=args.extra_results_dir,
            data_dir=args.data_dir,
            fail_on_empty_fleet=has_opt_in_fleet,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    args.json_out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    md = render_causal_and_multiseed_report(bundle)
    args.report_out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.json_out} and {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
