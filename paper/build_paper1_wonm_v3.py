#!/usr/bin/env python3
"""Receipt-bound LaTeX table, figure, and fail-closed manifest generator for Paper 1 (WONM v3).

Reads empirical results directly from SHA-256 checksummed JSON receipts and audited
summary records, generating:
  - `tables_generated.tex`
  - `figures_generated.tex` (PGFPlots vector figures)
  - `paper1_verification_manifest.json` (explicit 105-measurement inventory,
    per-slot identity/schema/aggregate enforcement, summary cross-checks,
    35B run/adapter/gate derivation checks, and fail-closed completeness gate)

Works cleanly from BOTH:
  1. The repository layout (`paper/wonm_v3_paper/build_paper1_wonm_v3.py`), and
  2. An extracted standalone Zenodo release bundle (`paper/build_paper1_wonm_v3.py`
     with sanitized `receipts/` and `lean/` at the bundle root).

Compatible with Python 3.10+ (no backslashes inside f-string expressions).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import pathlib
import statistics
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent

PP_UNIT = "\\,pp"
TEX_PM = "\\pm"
TEX_TO = "\\to"
TEX_TIMES = "\\times"
TEX_PERCENT = "\\%"
TEX_WONM = "\\textsc{WONM v3}"

EXPECTED_HE_CASE_IDS_SHA256 = "2d255328db19006f04c2bc037b721b055908c5260943de2bf0a9caebc763128e"
EXPECTED_GSM_CASE_IDS_SHA256 = "d8340023b2d28c6f7febf5214074917532e178db55542466400164b6cdd70b88"
EXPECTED_35B_SCORER_SHA256 = "029457e5690af6c9b2b0dad61341993bb5e9e6d4a1b3f89446c24565d6e0def1"

EVAL_RETENTION_SHA_LEGACY_LOCAL = "5abae2ebe080d015dc777c9220190363f9af49166f1cbfaf4fd4e38c9551fa64"
EVAL_RETENTION_SHA_SHIPPED = "d60cac2a9c999882a73a2145f42e22ebc2bb3839a076eb3a279d09b2cd353147"

MODEL_BASE_REVISIONS: Dict[str, str] = {
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "6a6f4aa4197940add57724a7707d069478df56b1",
    "unsloth/DeepSeek-R1-Distill-Qwen-7B": "d53ce546e5539236bbadf12887371481c241ce6c",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen4-35B-A3B": "c06f0c19d9411aba77f8d5948f69ae825c7161cb",
}

SLUG_TO_MODEL_QUANT: Dict[str, Tuple[str, str]] = {
    "deepseek_r1_llama_8b_nf4": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "nf4"),
    "deepseek_r1_llama_8b_bf16": ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "bf16"),
    "deepseek_r1_7b_nf4": ("unsloth/DeepSeek-R1-Distill-Qwen-7B", "nf4"),
    "qwen3_8b_nf4": ("Qwen/Qwen3-8B", "nf4"),
    "qwen3_8b_bf16": ("Qwen/Qwen3-8B", "bf16"),
    "qwen3_4b_bf16": ("Qwen/Qwen3-4B", "bf16"),
    "qwen3_14b_bf16": ("Qwen/Qwen3-14B", "bf16"),
}

# Exact 8 legacy records lacking runner_sha256, base_revision, and eval_retention_sha256
LEGACY_NULL_PROVENANCE_SUBPATHS = frozenset(
    {
        "results_deepseek_r1_7b_nf4/arm0_base_receipt.json",
        "results_deepseek_r1_7b_nf4/arm2_naive_sft_dpo_receipt.json",
        "results_deepseek_r1_7b_nf4/arm3_wonm_v3_sft_dpo_receipt.json",
        "results_deepseek_r1_7b_nf4/arm4a_stress_naive_hlr_receipt.json",
        "results_deepseek_r1_7b_nf4/arm4b_stress_wonm_v3_hlr_receipt.json",
        "results_qwen3_4b_bf16/arm0_base_receipt.json",
        "results_qwen3_4b_bf16/arm4a_stress_naive_hlr_receipt.json",
        "results_qwen3_4b_bf16/arm4b_stress_wonm_v3_hlr_receipt.json",
    }
)

# Exact 6 Colab L4 BF16 records lacking eval_retention_sha256 (5 causal + 1 p6/4g)
L4_NULL_SCORER_SUBPATHS = frozenset(
    {
        "results_colab_L4_bf16_llama8b_s42/causal/arm0_base_receipt.json",
        "results_colab_L4_bf16_llama8b_s42/causal/arm4a_stress_naive_hlr_receipt.json",
        "results_colab_L4_bf16_llama8b_s42/causal/arm4c_naive_scale085_receipt.json",
        "results_colab_L4_bf16_llama8b_s42/causal/arm4d_wonm_v3_scale100_receipt.json",
        "results_colab_L4_bf16_llama8b_s42/causal/arm4e_wonm_v3_scale100_clamped_receipt.json",
        "results_colab_L4_bf16_llama8b_s42/p6/arm4g_ortho_proj_only_receipt.json",
    }
)

LEAN_SOURCE_REL_FILES = [
    "Moonshot1Theory/LinAlg.lean",
    "Moonshot1Theory/WonmSubspace.lean",
    "Moonshot1Theory/PrePatchSelection.lean",
    "Moonshot1Theory/HardNegativePreference.lean",
    "Moonshot1Theory/Witness.lean",
    "Moonshot1Theory.lean",
]

SEQ3_REQUIRED_ARMS = (
    "seq_naive",
    "seq_ortho_only",
    "seq_ewc_strong",
    "seq_wonm_v3",
)

BF16_DENSE_REQUIRED_ARMS = (
    "arm0_base",
    "arm4a_stress_naive_hlr",
    "arm4c_naive_scale085",
    "arm4d_wonm_v3_scale100",
    "arm4e_wonm_v3_scale100_clamped",
)

COMPONENT_BASELINE_ARMS = (
    "arm4f_ewc_fisher_matched",
    "arm4g_ortho_proj_only",
    "arm4h_kl_reg_only",
    "arm4i_ewc_fisher_strong",
)

L4_BF16_CAUSAL_ARMS = (
    "arm0_base",
    "arm4a_stress_naive_hlr",
    "arm4c_naive_scale085",
    "arm4d_wonm_v3_scale100",
    "arm4e_wonm_v3_scale100_clamped",
)

ALL_164_HE_IDS = frozenset(f"HumanEval/{i}" for i in range(164))
ALL_100_GSM_IDX = frozenset(range(100))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_p_inline(p: Optional[float]) -> str:
    if p is None:
        return "\\text{--}"
    if p < 1e-4:
        mant, exp = f"{p:.2e}".split("e")
        return f"{mant}{TEX_TIMES} 10^{{{int(exp)}}}"
    return f"{p:.4f}"


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "--"
    if p < 1e-4:
        return "$" + fmt_p_inline(p) + "$"
    return f"{p:.4f}"


def fmt_sci_inline(x: Optional[float]) -> str:
    if x is None:
        return "\\text{--}"
    mant, exp = f"{x:.2e}".split("e")
    return f"{mant}{TEX_TIMES} 10^{{{int(exp)}}}"


def fmt_leak(x: Optional[float]) -> str:
    if x is None:
        return "--"
    if x < 1e-3:
        return "$" + fmt_sci_inline(x) + "$"
    return f"{100.0 * x:.1f}{TEX_PERCENT}"


def fmt_signed(val: float, digits: int = 2, suffix: str = "") -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{digits}f}{suffix}"


def tex_bold(text: str) -> str:
    return "\\textbf{" + text + "}"


def tex_math_bold(expr: str) -> str:
    return "$\\mathbf{" + expr + "}$"


def tex_math(expr: str) -> str:
    return "$" + expr + "$"


def _short_model_label(model_id: str, quant: str) -> str:
    mapping = {
        "Qwen/Qwen3-4B": "Qwen3-4B",
        "unsloth/DeepSeek-R1-Distill-Qwen-7B": "R1-Qwen-7B",
        "Qwen/Qwen3-8B": "Qwen3-8B",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": "R1-Llama-8B",
        "Qwen/Qwen3-14B": "Qwen3-14B",
    }
    return f"{mapping.get(model_id, model_id)} ({quant.upper()})"


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def exact_wilcoxon_signed_rank_dp(diffs: Sequence[float]) -> float:
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    pairs = sorted([(abs(d), 1 if d > 0 else -1) for d in nz], key=lambda t: t[0])
    ranks2: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        j = i
        while j < n and abs(pairs[j][0] - pairs[i][0]) <= 1e-12:
            j += 1
        r2 = (i + 1) + j
        for k in range(i, j):
            ranks2.append((r2, pairs[k][1]))
        i = j
    total_r2 = sum(r2 for r2, _ in ranks2)
    w_pos = sum(r2 for r2, s in ranks2 if s > 0)
    w_obs = min(w_pos, total_r2 - w_pos)
    dp = [0] * (total_r2 + 1)
    dp[0] = 1
    for r2, _ in ranks2:
        for s in range(total_r2, r2 - 1, -1):
            dp[s] += dp[s - r2]
    tail = sum(dp[: w_obs + 1])
    return min(1.0, 2.0 * tail / float(2**n))


def _extract_passed_he_set(receipt: Dict[str, Any]) -> set[str]:
    he = receipt.get("eval_humaneval_164") or {}
    if "passed_task_ids" in he:
        return {str(x) for x in he["passed_task_ids"]}
    return {str(it["task_id"]) for it in he.get("per_item", []) if it.get("passed")}


def _compute_interaction_stats(
    s4d: set[str],
    s4f: set[str],
    s4g: set[str],
    s4a: set[str],
) -> Dict[str, Any]:
    all_ids = [f"HumanEval/{i}" for i in range(164)]
    vals = [
        (1 if tid in s4d else 0)
        - (1 if tid in s4f else 0)
        - (1 if tid in s4g else 0)
        + (1 if tid in s4a else 0)
        for tid in all_ids
    ]
    mean_pp = 100.0 * sum(vals) / 164.0
    se_pp = 100.0 * statistics.stdev(vals) / math.sqrt(164.0)
    p_sr = exact_wilcoxon_signed_rank_dp(vals)
    counts = {k: vals.count(k) for k in (-2, -1, 0, 1, 2)}
    return {
        "mean_pp": mean_pp,
        "ci_low_pp": mean_pp - 1.96 * se_pp,
        "ci_high_pp": mean_pp + 1.96 * se_pp,
        "signed_rank_p": p_sr,
        "counts": counts,
        "item_vals": vals,
    }


def _extract_lora_b_sum(receipt: Dict[str, Any]) -> Optional[float]:
    w3 = receipt.get("wonm_v3") or {}
    norms = (
        w3.get("norms_after_consolidation")
        or w3.get("norms_before_consolidation")
        or receipt.get("lora_ab_norms")
        or {}
    )
    lb = norms.get("lora_B")
    if isinstance(lb, dict) and lb.get("total") is not None:
        return float(lb["total"])
    return None


def _extract_raw_leak(receipt: Dict[str, Any]) -> Optional[float]:
    w3 = receipt.get("wonm_v3") or {}
    leak = w3.get("post_consolidation_leak") or w3.get("pre_consolidation_leak") or {}
    if leak.get("max_rel_leak") is not None:
        return float(leak["max_rel_leak"])
    return None


def _extract_scale_norm_leak(receipt: Dict[str, Any]) -> Optional[float]:
    w3 = receipt.get("wonm_v3") or {}
    leak = w3.get("post_consolidation_leak") or w3.get("pre_consolidation_leak") or {}
    if leak.get("max_scale_norm_leak") is not None:
        return float(leak["max_scale_norm_leak"])
    return None


def _extract_dpo_pair(receipt: Dict[str, Any]) -> Tuple[Optional[float], Optional[int]]:
    dpo = receipt.get("eval_dpo_7") or {}
    m = dpo.get("mean_tok_logprob_margin")
    w = dpo.get("mean_logprob_win_count")
    return (float(m) if m is not None else None, int(w) if w is not None else None)


class LayoutPaths:
    """Resolves paths cleanly from either a repository checkout or an extracted release bundle."""

    def __init__(self, root: pathlib.Path, mode: str) -> None:
        self.root = root.resolve()
        self.mode = mode  # "repo" or "bundle"
        if mode == "bundle":
            self.ablation_root = self.root / "receipts"
            self.summary_dir = self.root / "receipts" / "summary"
            self.bf16_dir = self.root / "receipts" / "spark_bf16"
            self.spark_35b_wonm_dir = self.root / "receipts" / "spark_35b_wonm_v3"
            self.spark_35b_naive_dir = self.root / "receipts" / "spark_35b_naive_control"
            self.lean_dir = self.root / "lean" / "moonshot1_theory"
            self.paper_dir = self.root / "paper"
        else:
            self.ablation_root = self.root / "ablations" / "win_rtx3060_ablation"
            self.summary_dir = self.ablation_root
            self.bf16_dir = self.root / "artifacts" / "paper1_spark_bf16"
            self.spark_35b_wonm_dir = self.root / "artifacts" / "sec_35b_a3b_iter2_promoted"
            self.spark_35b_naive_dir = self.root / "artifacts" / "paper1_spark_35b_naive_control"
            self.lean_dir = self.root / "lean" / "moonshot1_theory"
            self.paper_dir = self.root / "paper" / "wonm_v3_paper"

        self.causal_json = self.summary_dir / "analysis_causal_multiseed.json"
        self.p6_json = self.summary_dir / "priority6_component_analysis.json"
        self.p6b_json = self.summary_dir / "priority6b_qwen3_8b_analysis.json"
        self.p6_meta_json = self.summary_dir / "priority6_4model_meta.json"
        self.lean_summary = self.lean_dir / "VERIFICATION_SUMMARY.md"
        self.sanitization_map_path = self.paper_dir / "sanitization_digest_map.json"
        self.bf16_llama8b_dir = self.ablation_root / "results_colab_L4_bf16_llama8b_s42"
        self.seq3_nf4_seed_dirs = [
            self.ablation_root / "results_sequential_3round" / "deepseek_r1_llama_8b_nf4",
            self.ablation_root / "results_sequential_3round" / "deepseek_r1_llama_8b_nf4_seed43",
            self.ablation_root / "results_sequential_3round" / "deepseek_r1_llama_8b_nf4_seed44",
        ]
        self.seq3_qwen4b_dir = self.ablation_root / "results_sequential_3round" / "qwen3_4b_bf16"

    @classmethod
    def auto_detect(cls, explicit_root: Optional[pathlib.Path] = None) -> "LayoutPaths":
        if explicit_root is not None:
            r = explicit_root.resolve()
            if (r / "receipts" / "summary" / "analysis_causal_multiseed.json").is_file():
                return cls(r, "bundle")
            if (r / "ablations" / "win_rtx3060_ablation" / "analysis_causal_multiseed.json").is_file():
                return cls(r, "repo")
            raise FileNotFoundError(
                f"Cannot detect repo or release-bundle layout under explicit root: {r}"
            )
        parent1 = SCRIPT_DIR.parent
        if (parent1 / "receipts" / "summary" / "analysis_causal_multiseed.json").is_file():
            return cls(parent1, "bundle")
        parent2 = SCRIPT_DIR.parents[1]
        if (parent2 / "ablations" / "win_rtx3060_ablation" / "analysis_causal_multiseed.json").is_file():
            return cls(parent2, "repo")
        raise FileNotFoundError(
            "Unable to locate inputs automatically; pass --bundle-root pointing to either "
            "the repository root or an extracted release bundle root."
        )


def _safe_rel_path(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _validate_single_round_aggregates(data: Dict[str, Any], label: str) -> List[str]:
    """Verify aggregate counts and percentages match per-item rows on a single-round receipt."""
    errs: List[str] = []

    he = data.get("eval_humaneval_164")
    if not isinstance(he, dict):
        errs.append(f"{label}: missing eval_humaneval_164 block")
    else:
        total = he.get("total")
        passed = he.get("passed")
        pct = he.get("pct")
        items = he.get("per_item")
        if total != 164:
            errs.append(f"{label}: eval_humaneval_164.total={total}, expected 164")
        if not isinstance(items, list) or len(items) != 164:
            errs.append(
                f"{label}: eval_humaneval_164.per_item length="
                f"{len(items) if isinstance(items, list) else None}, expected 164"
            )
        else:
            seen_ids = {str(it.get("task_id")) for it in items}
            if seen_ids != ALL_164_HE_IDS:
                errs.append(f"{label}: eval_humaneval_164 per_item task_ids do not equal HumanEval/0..163")
            row_passed = sum(1 for it in items if bool(it.get("passed")))
            if passed != row_passed:
                errs.append(
                    f"{label}: eval_humaneval_164 aggregate/row mismatch: passed={passed} != sum(per_item)={row_passed}"
                )
            if pct is None or abs(float(pct) - (100.0 * row_passed / 164.0)) > 0.02:
                errs.append(
                    f"{label}: eval_humaneval_164 pct={pct} contradicts row_passed={row_passed}/164"
                )

    gsm = data.get("eval_gsm8k_100")
    if not isinstance(gsm, dict):
        errs.append(f"{label}: missing eval_gsm8k_100 block")
    else:
        total = gsm.get("total")
        passed = gsm.get("passed")
        pct = gsm.get("pct")
        items = gsm.get("per_item")
        if total != 100:
            errs.append(f"{label}: eval_gsm8k_100.total={total}, expected 100")
        if not isinstance(items, list) or len(items) != 100:
            errs.append(
                f"{label}: eval_gsm8k_100.per_item length="
                f"{len(items) if isinstance(items, list) else None}, expected 100"
            )
        else:
            seen_idx = {int(it.get("idx")) for it in items if it.get("idx") is not None}
            if seen_idx != ALL_100_GSM_IDX:
                errs.append(f"{label}: eval_gsm8k_100 per_item indices do not equal 0..99")
            row_passed = sum(1 for it in items if bool(it.get("passed")))
            if passed != row_passed:
                errs.append(
                    f"{label}: eval_gsm8k_100 aggregate/row mismatch: passed={passed} != sum(per_item)={row_passed}"
                )
            if pct is None or abs(float(pct) - (100.0 * row_passed / 100.0)) > 0.02:
                errs.append(
                    f"{label}: eval_gsm8k_100 pct={pct} contradicts row_passed={row_passed}/100"
                )

    oss = data.get("eval_heldout_oss_53")
    if not isinstance(oss, dict):
        errs.append(f"{label}: missing eval_heldout_oss_53 block")
    else:
        n_tasks = oss.get("n_tasks")
        items = oss.get("per_item")
        if n_tasks != 53:
            errs.append(f"{label}: eval_heldout_oss_53.n_tasks={n_tasks}, expected 53")
        if not isinstance(items, list) or len(items) != 53:
            errs.append(
                f"{label}: eval_heldout_oss_53.per_item length="
                f"{len(items) if isinstance(items, list) else None}, expected 53"
            )
        else:
            tids = {str(it.get("task_id")) for it in items if it.get("task_id")}
            if len(tids) != 53:
                errs.append(f"{label}: eval_heldout_oss_53 unique task_ids={len(tids)}, expected 53")
            mean_nll = statistics.mean(float(it["nll"]) for it in items)
            if oss.get("macro_nll") is None or abs(float(oss["macro_nll"]) - mean_nll) > 1e-3:
                errs.append(
                    f"{label}: eval_heldout_oss_53 macro_nll={oss.get('macro_nll')} != mean(per_item)={mean_nll:.6f}"
                )
    return errs


def _validate_seq3_aggregates(data: Dict[str, Any], label: str) -> List[str]:
    """Verify per-round passed IDs and aggregate counts on a 3-round sequential receipt."""
    errs: List[str] = []
    rounds = data.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != 3:
        return [f"{label}: expected 3 sequential rounds, found {len(rounds) if isinstance(rounds, list) else None}"]

    for r_i, rd in enumerate(rounds):
        r_tag = f"{label}[R{r_i + 1}]"
        he = rd.get("eval_humaneval_164")
        if not isinstance(he, dict):
            errs.append(f"{r_tag}: missing eval_humaneval_164")
        else:
            total = he.get("total")
            passed = he.get("passed")
            pct = he.get("pct")
            pids = he.get("passed_task_ids")
            if total != 164:
                errs.append(f"{r_tag}: eval_humaneval_164.total={total}, expected 164")
            if not isinstance(pids, list):
                errs.append(f"{r_tag}: eval_humaneval_164 missing passed_task_ids list")
            else:
                pset = {str(x) for x in pids}
                if len(pset) != len(pids) or not pset.issubset(ALL_164_HE_IDS):
                    errs.append(f"{r_tag}: eval_humaneval_164 passed_task_ids invalid or duplicated")
                if passed != len(pids):
                    errs.append(
                        f"{r_tag}: eval_humaneval_164 passed={passed} != len(passed_task_ids)={len(pids)}"
                    )
                if pct is None or abs(float(pct) - (100.0 * len(pids) / 164.0)) > 0.02:
                    errs.append(f"{r_tag}: eval_humaneval_164 pct={pct} contradicts {len(pids)}/164")

        gsm = rd.get("eval_gsm8k_100")
        if r_i < 2:
            if gsm is not None:
                errs.append(f"{r_tag}: expected eval_gsm8k_100=None at R{r_i + 1}, got {type(gsm).__name__}")
        else:
            if not isinstance(gsm, dict):
                errs.append(f"{r_tag}: missing R3 eval_gsm8k_100")
            else:
                total = gsm.get("total")
                passed = gsm.get("passed")
                pct = gsm.get("pct")
                pidx = gsm.get("passed_indices")
                if total != 100:
                    errs.append(f"{r_tag}: eval_gsm8k_100.total={total}, expected 100")
                if not isinstance(pidx, list):
                    errs.append(f"{r_tag}: eval_gsm8k_100 missing passed_indices list")
                else:
                    iset = {int(x) for x in pidx}
                    if len(iset) != len(pidx) or not iset.issubset(ALL_100_GSM_IDX):
                        errs.append(f"{r_tag}: eval_gsm8k_100 passed_indices invalid or duplicated")
                    if passed != len(pidx):
                        errs.append(
                            f"{r_tag}: eval_gsm8k_100 passed={passed} != len(passed_indices)={len(pidx)}"
                        )
                    if pct is None or abs(float(pct) - (100.0 * len(pidx) / 100.0)) > 0.02:
                        errs.append(f"{r_tag}: eval_gsm8k_100 pct={pct} contradicts {len(pidx)}/100")

        oss = rd.get("eval_heldout_oss_53")
        if not isinstance(oss, dict) or oss.get("n_tasks") != 53:
            errs.append(f"{r_tag}: eval_heldout_oss_53 n_tasks != 53")

    return errs


def _extract_and_validate_slot(
    path: pathlib.Path,
    root: pathlib.Path,
    *,
    family: str,
    suite: str,
    expected_model_id: str,
    expected_quant: str,
    expected_seed: int,
    expected_arm: str,
    expected_base_revision: Optional[str],
    expected_eval_retention_sha256: Optional[str],
    require_case_digests: bool,
    kind: str,  # "single_round", "seq3", or "gate_35b"
    sanitization_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Parse, extract identity, and strictly validate a single measurement slot."""
    errs: List[str] = []
    rel_s = _safe_rel_path(path, root)
    data = load_json(path)
    prov = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    dp = (
        data.get("data_provenance")
        if isinstance(data.get("data_provenance"), dict)
        else (data.get("dataset_provenance") if isinstance(data.get("dataset_provenance"), dict) else {})
    )

    runner_sha = data.get("runner_sha256") or prov.get("runner_sha256")
    base_rev = data.get("base_revision") or prov.get("base_revision")
    scorer_sha = (
        data.get("prompt_scorer_config_sha256")
        if kind == "gate_35b"
        else prov.get("eval_retention_sha256")
    )

    if kind == "gate_35b":
        model_id = expected_model_id
        quant = "bf16"
        seed = data.get("eval_seed")
        arm = expected_arm
    else:
        model_id = data.get("model_id") or prov.get("base_model_id")
        quant = data.get("quantization")
        seed = data.get("seed")
        arm = data.get("arm_name") or data.get("arm")

    he_case_sha = (
        data.get("humaneval_case_ids_sha256")
        or dp.get("humaneval_case_ids_sha256")
        or prov.get("humaneval_case_ids_sha256")
    )
    gsm_case_sha = (
        data.get("gsm8k_case_ids_sha256")
        or dp.get("gsm8k_case_ids_sha256")
        or prov.get("gsm8k_case_ids_sha256")
    )

    # Strict slot identity bindings
    if model_id != expected_model_id:
        errs.append(f"{rel_s}: expected model_id={expected_model_id!r}, got {model_id!r}")
    if quant != expected_quant:
        errs.append(f"{rel_s}: expected quantization={expected_quant!r}, got {quant!r}")
    if seed != expected_seed:
        errs.append(f"{rel_s}: expected seed={expected_seed!r}, got {seed!r}")
    if arm != expected_arm:
        errs.append(f"{rel_s}: expected arm={expected_arm!r}, got {arm!r}")

    if expected_base_revision is not None:
        if base_rev != expected_base_revision:
            errs.append(f"{rel_s}: expected base_revision={expected_base_revision!r}, got {base_rev!r}")
    else:
        if base_rev is not None:
            errs.append(f"{rel_s}: unexpected non-null base_revision={base_rev!r} on legacy null slot")

    if expected_eval_retention_sha256 is not None:
        if scorer_sha != expected_eval_retention_sha256:
            errs.append(f"{rel_s}: expected scorer digest={expected_eval_retention_sha256!r}, got {scorer_sha!r}")
    else:
        if scorer_sha is not None:
            errs.append(f"{rel_s}: unexpected non-null scorer digest={scorer_sha!r} on allowlisted null-scorer slot")

    if require_case_digests:
        if he_case_sha != EXPECTED_HE_CASE_IDS_SHA256:
            errs.append(f"{rel_s}: HumanEval case IDs digest={he_case_sha!r}, expected {EXPECTED_HE_CASE_IDS_SHA256!r}")
        if gsm_case_sha != EXPECTED_GSM_CASE_IDS_SHA256:
            errs.append(f"{rel_s}: GSM8K case IDs digest={gsm_case_sha!r}, expected {EXPECTED_GSM_CASE_IDS_SHA256!r}")
    else:
        if he_case_sha is not None and he_case_sha != EXPECTED_HE_CASE_IDS_SHA256:
            errs.append(f"{rel_s}: HumanEval case IDs digest mismatch: {he_case_sha!r}")
        if gsm_case_sha is not None and gsm_case_sha != EXPECTED_GSM_CASE_IDS_SHA256:
            errs.append(f"{rel_s}: GSM8K case IDs digest mismatch: {gsm_case_sha!r}")

    # Aggregate vs row validation
    if kind == "single_round":
        errs.extend(_validate_single_round_aggregates(data, rel_s))
    elif kind == "seq3":
        errs.extend(_validate_seq3_aggregates(data, rel_s))

    legacy_missing: List[str] = []
    if kind != "gate_35b":
        if not runner_sha:
            legacy_missing.append("runner_sha256")
        if not base_rev:
            legacy_missing.append("base_revision")

    file_sha = sha256_file(path)
    rec: Dict[str, Any] = {
        "id": f"{family}:{rel_s}",
        "family": family,
        "suite": suite,
        "rel_path": rel_s,
        "sha256": file_sha,
        "model_id": model_id,
        "quantization": quant,
        "seed": seed,
        "arm": arm,
        "base_revision": base_rev,
        "runner_sha256": runner_sha,
        "scorer_sha256": scorer_sha,
        "humaneval_case_ids_sha256": he_case_sha,
        "gsm8k_case_ids_sha256": gsm_case_sha,
        "legacy_missing_fields": legacy_missing,
    }
    if sanitization_map is not None:
        s_entry = sanitization_map.get(rel_s)
        if s_entry is None:
            errs.append(f"{rel_s}: missing entry in sanitization_digest_map.json")
        else:
            raw_h = s_entry.get("source_raw_sha256")
            pub_h = s_entry.get("public_sanitized_sha256")
            if not (isinstance(raw_h, str) and len(raw_h) == 64 and all(c in "0123456789abcdef" for c in raw_h)):
                errs.append(f"{rel_s}: invalid or null source_raw_sha256 in sanitization_digest_map.json: {raw_h!r}")
            if not (isinstance(pub_h, str) and len(pub_h) == 64 and all(c in "0123456789abcdef" for c in pub_h)):
                errs.append(f"{rel_s}: invalid or null public_sanitized_sha256 in sanitization_digest_map.json: {pub_h!r}")
            elif pub_h != file_sha:
                errs.append(
                    f"{rel_s}: disk sha256={file_sha} != sanitization_digest_map public_sanitized_sha256={pub_h}"
                )
            rec["source_raw_sha256"] = raw_h
            rec["public_sanitized_sha256"] = file_sha
    return rec, errs


def _find_35b_files(
    wonm_dir: Optional[pathlib.Path],
    naive_dir: Optional[pathlib.Path],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Load, bind, and derive-check BOTH 35B measured retention reports and training summaries."""
    errors: List[str] = []
    if wonm_dir is None or not wonm_dir.is_dir():
        errors.append(f"Missing 35B WONM directory: {wonm_dir}")
        return None, errors
    if naive_dir is None or not naive_dir.is_dir():
        errors.append(f"Missing 35B Naive directory: {naive_dir}")
        return None, errors

    def _pick_measured_gate(d: pathlib.Path, tag: str) -> Optional[Tuple[pathlib.Path, Dict[str, Any]]]:
        cands: List[Tuple[pathlib.Path, Dict[str, Any]]] = []
        for p in sorted(d.rglob("retention_gate_report_*.json")):
            obj = load_json(p)
            if (
                obj.get("status") == "ok"
                and obj.get("dry_run") is False
                and obj.get("served_model_verified") is True
                and int(obj.get("sandbox_infra_error_count", 1)) == 0
                and "humaneval_pct" in obj
                and "gsm8k_pct" in obj
            ):
                cands.append((p, obj))
        if not cands:
            errors.append(f"No valid measured retention gate report found for 35B {tag} in {d}")
            return None
        cands.sort(key=lambda pair: str(pair[1].get("report_timestamp_utc", "")))
        return cands[-1]

    def _pick_training_summary(
        d: pathlib.Path, expected_adapter_sha: str, expected_adapter_id: str, tag: str
    ) -> Optional[Tuple[pathlib.Path, Dict[str, Any]]]:
        cands = sorted(d.rglob("iteration_summary.json"))
        if not cands:
            errors.append(f"Missing iteration_summary.json for 35B {tag} in {d}")
            return None
        for p in cands:
            obj = load_json(p)
            tr = obj.get("training") or {}
            if tr.get("adapter_sha256") == expected_adapter_sha and tr.get("adapter_id") == expected_adapter_id:
                return p, obj
        errors.append(
            f"35B {tag} iteration_summary.json adapter identity mismatch against measured retention gate "
            f"(expected adapter_id={expected_adapter_id}, adapter_sha256={expected_adapter_sha})"
        )
        return None

    w_gate = _pick_measured_gate(wonm_dir, "WONM")
    n_gate = _pick_measured_gate(naive_dir, "Naive")
    if w_gate is None or n_gate is None:
        return None, errors

    w_gate_p, w_ret = w_gate
    n_gate_p, n_ret = n_gate

    w_sum = _pick_training_summary(
        wonm_dir, str(w_ret.get("adapter_sha256")), str(w_ret.get("adapter_id")), "WONM"
    )
    n_sum = _pick_training_summary(
        naive_dir, str(n_ret.get("adapter_sha256")), str(n_ret.get("adapter_id")), "Naive"
    )
    if w_sum is None or n_sum is None:
        return None, errors

    w_sum_p, w_sum_d = w_sum
    n_sum_p, n_sum_d = n_sum

    # 1. Verify training run_id matches adapter_id on BOTH arms!
    for tag, sum_p, sum_d, ret in (
        ("WONM", w_sum_p, w_sum_d, w_ret),
        ("Naive", n_sum_p, n_sum_d, n_ret),
    ):
        run_id = str(sum_d.get("run_id") or "")
        it_num = sum_d.get("iteration")
        expected_aid = f"fortress-sec-{run_id}-iter{it_num}"
        actual_aid = str(ret.get("adapter_id") or "")
        if not run_id or actual_aid != expected_aid:
            errors.append(
                f"35B {tag} ({sum_p}): run_id={run_id!r} (expected adapter_id={expected_aid!r}) "
                f"does not match measured gate adapter_id={actual_aid!r}"
            )
        # Also verify evaluated_model_id suffix matches adapter_sha256 prefix
        asha = str(ret.get("adapter_sha256") or "")
        expected_mid = f"fortress-sec-iter{it_num}-{asha[:8]}"
        if ret.get("evaluated_model_id") != expected_mid or ret.get("expected_model_id") != expected_mid:
            errors.append(
                f"35B {tag} ({w_gate_p if tag == 'WONM' else n_gate_p}): evaluated_model_id="
                f"{ret.get('evaluated_model_id')!r} does not match expected {expected_mid!r}"
            )

    # 2. Verify cross-arm compatibility and pinned digests
    for field in (
        "base_revision",
        "humaneval_case_ids_sha256",
        "gsm8k_case_ids_sha256",
        "prompt_scorer_config_sha256",
        "baseline_humaneval_passed",
        "baseline_gsm8k_passed",
        "max_drop_pp",
    ):
        if w_ret.get(field) != n_ret.get(field):
            errors.append(f"35B WONM vs Naive mismatch on {field}: {w_ret.get(field)} != {n_ret.get(field)}")

    if w_ret.get("base_revision") != MODEL_BASE_REVISIONS["Qwen/Qwen4-35B-A3B"]:
        errors.append(f"35B base_revision={w_ret.get('base_revision')} != {MODEL_BASE_REVISIONS['Qwen/Qwen4-35B-A3B']}")
    if w_ret.get("humaneval_case_ids_sha256") != EXPECTED_HE_CASE_IDS_SHA256:
        errors.append("35B HumanEval case IDs digest mismatch against suite standard")
    if w_ret.get("gsm8k_case_ids_sha256") != EXPECTED_GSM_CASE_IDS_SHA256:
        errors.append("35B GSM8K case IDs digest mismatch against suite standard")
    if w_ret.get("prompt_scorer_config_sha256") != EXPECTED_35B_SCORER_SHA256:
        errors.append(
            f"35B prompt_scorer_config_sha256={w_ret.get('prompt_scorer_config_sha256')} != {EXPECTED_35B_SCORER_SHA256}"
        )

    # 3. Derive retention_gate_passed from counts and threshold; fail closed on contradiction!
    derived_gates: Dict[str, bool] = {}
    for tag, gate_p, ret in (("WONM", w_gate_p, w_ret), ("Naive", n_gate_p, n_ret)):
        he_p = int(ret["humaneval_passed"])
        he_tot = int(ret["humaneval_total"])
        b_he_p = int(ret["baseline_humaneval_passed"])
        gsm_p = int(ret["gsm8k_passed"])
        gsm_tot = int(ret["gsm8k_total"])
        b_gsm_p = int(ret["baseline_gsm8k_passed"])
        max_drop = float(ret["max_drop_pp"])

        if he_tot != 164 or gsm_tot != 100:
            errors.append(f"35B {tag} ({gate_p}): unexpected totals HE={he_tot}, GSM={gsm_tot}")
        if abs(float(ret["humaneval_pct"]) - (100.0 * he_p / he_tot)) > 0.02:
            errors.append(f"35B {tag} ({gate_p}): humaneval_pct={ret['humaneval_pct']} contradicts {he_p}/{he_tot}")
        if abs(float(ret["gsm8k_pct"]) - (100.0 * gsm_p / gsm_tot)) > 0.02:
            errors.append(f"35B {tag} ({gate_p}): gsm8k_pct={ret['gsm8k_pct']} contradicts {gsm_p}/{gsm_tot}")

        he_delta = 100.0 * (he_p - b_he_p) / float(he_tot)
        gsm_delta = 100.0 * (gsm_p - b_gsm_p) / float(gsm_tot)
        derived_pass = (he_delta >= -max_drop - 1e-9) and (gsm_delta >= -max_drop - 1e-9)
        derived_gates[tag] = derived_pass
        recorded_pass = ret.get("retention_gate_passed")
        if not isinstance(recorded_pass, bool) or recorded_pass != derived_pass:
            errors.append(
                f"35B {tag} ({gate_p}): recorded retention_gate_passed={recorded_pass!r} contradicts "
                f"derived decision {derived_pass!r} (HE delta={he_delta:+.4f} pp, GSM delta={gsm_delta:+.4f} pp, "
                f"max_drop_pp={max_drop})"
            )

    cons = ((w_sum_d.get("training") or {}).get("wonm_v3") or {}).get("consolidation") or {}
    raw_disp_res = cons.get("max_raw_disp_consolidation_rel_residual")
    scale_norm_res = cons.get("max_post_consolidation_rel_residual")
    pre_cast_res = cons.get("max_pre_cast_consolidation_rel_residual")
    if raw_disp_res is None or scale_norm_res is None or pre_cast_res is None:
        errors.append("35B WONM iteration_summary.json missing one or more consolidation residual fields")

    if errors:
        return None, errors

    return (
        {
            "wonm_gate_path": w_gate_p,
            "wonm_gate": w_ret,
            "naive_gate_path": n_gate_p,
            "naive_gate": n_ret,
            "wonm_summary_path": w_sum_p,
            "wonm_summary": w_sum_d,
            "naive_summary_path": n_sum_p,
            "naive_summary": n_sum_d,
            "derived_wonm_gate_passed": derived_gates["WONM"],
            "derived_naive_gate_passed": derived_gates["Naive"],
            "raw_disp_residual": float(raw_disp_res),
            "scale_norm_residual": float(scale_norm_res),
            "pre_cast_residual": float(pre_cast_res),
        },
        errors,
    )


def _cross_check_audit_summary(paths: LayoutPaths, causal: Dict[str, Any]) -> List[str]:
    """Cross-check analysis_causal_multiseed.json aggregate/cell counts against parsed disk receipts."""
    errs: List[str] = []
    ab = paths.ablation_root

    # 1. Cross-check causal_disentanglement seed-42 arms
    model_to_dirs = {
        "Qwen/Qwen3-4B": (ab / "results_causal_disentanglement/qwen3_4b_bf16", ab / "results_qwen3_4b_bf16"),
        "unsloth/DeepSeek-R1-Distill-Qwen-7B": (ab / "results_causal_disentanglement/deepseek_r1_7b_nf4", ab / "results_deepseek_r1_7b_nf4"),
        "Qwen/Qwen3-8B": (ab / "results_causal_disentanglement/qwen3_8b_nf4", ab / "results_qwen3_8b_nf4"),
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": (
            ab / "results_causal_disentanglement/deepseek_r1_llama_8b_nf4",
            ab / "results_causal_disentanglement/deepseek_r1_llama_8b_nf4",
        ),
    }
    for ent in causal.get("causal_disentanglement", []):
        mid = ent["model_id"]
        cdir, bdir = model_to_dirs[mid]
        for arm_d in ent["arms"]:
            aname = arm_d["arm"]
            cand = cdir / f"{aname}_receipt.json"
            if not cand.is_file():
                cand = bdir / f"{aname}_receipt.json"
            if not cand.is_file():
                errs.append(f"Summary cross-check missing receipt for {mid} {aname}")
                continue
            r = load_json(cand)
            he_disk = int(r["eval_humaneval_164"]["passed"])
            gsm_disk = int(r["eval_gsm8k_100"]["passed"])
            if he_disk != int(arm_d["humaneval_passed"]):
                errs.append(
                    f"Summary mismatch ({cand}): causal_disentanglement HE={arm_d['humaneval_passed']} != disk={he_disk}"
                )
            if gsm_disk != int(arm_d["gsm8k_passed"]):
                errs.append(
                    f"Summary mismatch ({cand}): causal_disentanglement GSM={arm_d['gsm8k_passed']} != disk={gsm_disk}"
                )

    # 2. Cross-check multiseed_replication per-seed counts against actual seed 42/43/44 disk receipts
    slug_map = {
        "unsloth/DeepSeek-R1-Distill-Qwen-7B": ("deepseek_r1_7b_nf4", "results_deepseek_r1_7b_nf4"),
        "Qwen/Qwen3-4B": ("qwen3_4b_bf16", "results_qwen3_4b_bf16"),
        "Qwen/Qwen3-8B": ("qwen3_8b_nf4", "results_qwen3_8b_nf4"),
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B": ("deepseek_r1_llama_8b_nf4", "results_causal_disentanglement/deepseek_r1_llama_8b_nf4"),
    }
    for m_ent in causal.get("multiseed_replication", []):
        mid = m_ent["model_id"]
        slug, s42_base_sub = slug_map[mid]
        arm_a = m_ent["arm_a"]
        arm_b = m_ent["arm_b"]
        for ps in m_ent.get("per_seed", []):
            sd = int(ps["seed"])
            for role, aname in (("arm_a", arm_a), ("arm_b", arm_b)):
                if sd == 42:
                    p = ab / "results_causal_disentanglement" / slug / f"{aname}_receipt.json"
                    if not p.is_file():
                        p = ab / s42_base_sub / f"{aname}_receipt.json"
                else:
                    p = ab / "results_multiseed" / f"{slug}_seed{sd}" / f"{aname}_receipt.json"
                if not p.is_file():
                    errs.append(f"Multiseed summary cross-check missing receipt: {p}")
                    continue
                r = load_json(p)
                if r.get("seed") != sd:
                    errs.append(f"Multiseed summary cross-check ({p}): expected seed {sd}, got {r.get('seed')}")
                he_disk = int(r["eval_humaneval_164"]["passed"])
                gsm_disk = int(r["eval_gsm8k_100"]["passed"])
                if he_disk != int(ps[role]["humaneval_passed"]):
                    errs.append(
                        f"Multiseed summary mismatch ({p}): summary HE={ps[role]['humaneval_passed']} != disk={he_disk}"
                    )
                if gsm_disk != int(ps[role]["gsm8k_passed"]):
                    errs.append(
                        f"Multiseed summary mismatch ({p}): summary GSM={ps[role]['gsm8k_passed']} != disk={gsm_disk}"
                    )
        # Also verify multiseed aggregate mean delta matches per-seed disk counts
        per_seed = m_ent.get("per_seed", [])
        if per_seed:
            he_deltas = [100.0 * (int(ps["arm_b"]["humaneval_passed"]) - int(ps["arm_a"]["humaneval_passed"])) / 164.0 for ps in per_seed]
            gsm_deltas = [100.0 * (int(ps["arm_b"]["gsm8k_passed"]) - int(ps["arm_a"]["gsm8k_passed"])) / 100.0 for ps in per_seed]
            agg = m_ent.get("aggregate") or {}
            agg_he = float((agg.get("delta_humaneval_pp") or {}).get("mean", 999.0))
            agg_gsm = float((agg.get("delta_gsm8k_pp") or {}).get("mean", 999.0))
            if abs(agg_he - statistics.mean(he_deltas)) > 0.05:
                errs.append(
                    f"Multiseed aggregate HE mean mismatch ({m_ent.get('label')}): summary={agg_he:.4f} != computed={statistics.mean(he_deltas):.4f}"
                )
            if abs(agg_gsm - statistics.mean(gsm_deltas)) > 0.05:
                errs.append(
                    f"Multiseed aggregate GSM mean mismatch ({m_ent.get('label')}): summary={agg_gsm:.4f} != computed={statistics.mean(gsm_deltas):.4f}"
                )
    # 3. Verify causal_disentanglement comparison deltas match arm counts
    for ent in causal.get("causal_disentanglement", []):
        by_arm = {a["arm"]: a for a in ent.get("arms", [])}
        cmps = ent.get("comparisons") or {}
        for cname, a_key, b_key in (
            ("4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp", "arm4c_naive_scale085", "arm4d_wonm_v3_scale100"),
            ("4e_vs_4d_shared_state_clamp_only_at_scale100", "arm4d_wonm_v3_scale100", "arm4e_wonm_v3_scale100_clamped"),
        ):
            if cname in cmps and a_key in by_arm and b_key in by_arm:
                exp_dpp = 100.0 * (int(by_arm[b_key]["humaneval_passed"]) - int(by_arm[a_key]["humaneval_passed"])) / 164.0
                got_dpp = float((cmps[cname].get("humaneval_164_mcnemar") or {}).get("delta_pp", 999.0))
                if abs(exp_dpp - got_dpp) > 0.05:
                    errs.append(
                        f"Causal comparison delta mismatch ({ent.get('model_id')} {cname}): summary={got_dpp:.4f} != computed={exp_dpp:.4f}"
                    )
    return errs


def generate_multiseed_table(causal: Dict[str, Any]) -> str:
    """Table: Three-seed replication across four models (task-level signed-rank p first)."""
    keep = [
        (
            "deepseek_r1_llama_8b_nf4_stress_lr2e4_4d_vs_4a",
            "R1-Llama-8B (NF4, $2\\times 10^{-4}$, highlighted)",
            "\\texttt{4d vs 4a}",
        ),
        (
            "deepseek_r1_llama_8b_nf4_stress_lr2e4_4b_vs_4a",
            "R1-Llama-8B (NF4, $2\\times 10^{-4}$)",
            "\\texttt{4b vs 4a}",
        ),
        (
            "deepseek_r1_llama_8b_nf4_stress_lr2e4_4e_vs_4d",
            "R1-Llama-8B Shared-State Clamp (LoRA-$A$ binds)",
            "\\texttt{4e vs 4d}",
        ),
        (
            "qwen3_8b_nf4_stress_lr2e4_4d_vs_4a",
            "Qwen3-8B (NF4, $2\\times 10^{-4}$)",
            "\\texttt{4d vs 4a}",
        ),
        (
            "qwen3_4b_bf16_stress_lr2e4",
            "Qwen3-4B (BF16, $2\\times 10^{-4}$)",
            "\\texttt{4b vs 4a}",
        ),
        (
            "deepseek_r1_7b_nf4_std_lr5e5",
            "R1-Qwen-7B (NF4, $5\\times 10^{-5}$, 30 steps)",
            "\\texttt{3 vs 2}",
        ),
    ]
    by_lbl = {m["label"]: m for m in causal["multiseed_replication"]}
    primary = by_lbl["deepseek_r1_llama_8b_nf4_stress_lr2e4_4d_vs_4a"]["aggregate"]
    clamp = by_lbl["deepseek_r1_llama_8b_nf4_stress_lr2e4_4e_vs_4d"]["aggregate"]
    p_he_m = primary["delta_humaneval_pp"]["mean"]
    p_he_sd = primary["delta_humaneval_pp"]["sd"]
    p_sr = fmt_p_inline(primary["he_item_avg_exact_wilcoxon"]["exact_p"])
    c_he_m = clamp["delta_humaneval_pp"]["mean"]
    c_he_sd = clamp["delta_humaneval_pp"]["sd"]
    c_nll_m = clamp["delta_oss53_macro_nll"]["mean"]
    c_sr = fmt_p_inline(clamp["he_item_avg_exact_wilcoxon"]["exact_p"])

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Three-seed replication ($\\text{seeds}=\\{42,43,44\\}$) across four models. "
            "HumanEval inference leads with the task-level exact subset-sum DP Wilcoxon signed-rank test "
            "over per-item multi-seed pass rates ($n=164$ tasks); pooled exact McNemar $p$-values ($n=492$ "
            "repeated trials) are shown strictly as descriptive sensitivity checks. "
            "OSS-53 reports equal-task Macro NLL change (negative is better). "
            f"On the highlighted \\texttt{{R1-Llama-8B}} NF4 contrast (\\texttt{{4d vs 4a}}; selected post hoc "
            f"after observing outcomes, so post-selection and multiplicity caveats apply), unclamped {TEX_WONM} "
            f"gains ${fmt_signed(p_he_m, 2)} {TEX_PM} {p_he_sd:.2f}$\\,pp on HumanEval (task-level $p={p_sr}$). "
            "Holding the trained state fixed (\\texttt{4e vs 4d}), enabling both consolidation caps ($0.03$ relative, "
            "$1.0$ absolute; only the nonzero-anchor LoRA-$A$ cap binds on \\texttt{R1-Llama-8B}, $0$ zero-anchor clamps) "
            f"lowers Macro NLL by ${c_nll_m:+.4f}$ while reducing HumanEval by ${fmt_signed(c_he_m, 2)} {TEX_PM} {c_he_sd:.2f}$\\,pp "
            f"(task-level $p={c_sr}$). Only two cohorts compare canonical \\texttt{{4d vs 4a}}; \\texttt{{R1-Qwen-7B}} uses "
            "the 30-step $5\\times 10^{-5}$ standard protocol (\\texttt{3 vs 2}, where Macro NLL worsens across all $53$ tasks) "
            "and \\texttt{Qwen3-4B} uses \\texttt{4b vs 4a}.}"
        ),
        "\\label{tab:multiseed-replication}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Model / Regime & Arm & $\\Delta$ HE-164 & HE SR $p$ & Pool $p$ & $\\Delta$ GSM & $\\Delta$ OSS Macro \\\\",
        "\\midrule",
    ]
    for key, mlabel, contrast in keep:
        agg = by_lbl[key]["aggregate"]
        dhe = agg["delta_humaneval_pp"]
        dgsm = agg["delta_gsm8k_pp"]
        doss = agg["delta_oss53_macro_nll"]
        p_item = agg["he_item_avg_exact_wilcoxon"]["exact_p"]
        p_pool = agg["pooled_he_mcnemar"]["exact_mcnemar_p"]
        he_cell = f"${fmt_signed(dhe['mean'], 2)} {TEX_PM} {dhe['sd']:.2f}$\\,pp"
        gsm_cell = f"${fmt_signed(dgsm['mean'], 2)} {TEX_PM} {dgsm['sd']:.2f}$\\,pp"
        oss_cell = f"${fmt_signed(doss['mean'], 4)} {TEX_PM} {doss['sd']:.4f}$"
        lines.append(
            f"{mlabel} & {contrast} & {he_cell} & {fmt_p(p_item)} & {fmt_p(p_pool)} & {gsm_cell} & {oss_cell} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    return "\n".join(lines)


def _generate_single_model_component_table(
    *,
    title_model: str,
    label: str,
    caption_extra: str,
    arm_specs: Sequence[Tuple[str, str, pathlib.Path]],
    include_dpo: bool = True,
) -> Tuple[str, Dict[str, Any]]:
    loaded: Dict[str, Dict[str, Any]] = {}
    for key, _, path in arm_specs:
        loaded[key] = load_json(path)

    r0 = loaded["arm0_base"]
    r4a = loaded["arm4a_naive"]
    r4f = loaded["arm4f_ewc_matched"]
    r4g = loaded["arm4g_ortho_proj_only"]
    r4d = loaded["arm4d_wonm_unclamped"]

    base_he_pct = float(r0["eval_humaneval_164"]["pct"])
    s4d = _extract_passed_he_set(r4d)
    s4f = _extract_passed_he_set(r4f)
    s4g = _extract_passed_he_set(r4g)
    s4a = _extract_passed_he_set(r4a)

    inter = _compute_interaction_stats(s4d, s4f, s4g, s4a)
    b_dg, c_dg = len(s4d - s4g), len(s4g - s4d)
    p_dg = exact_mcnemar_p(b_dg, c_dg)
    b_df, c_df = len(s4d - s4f), len(s4f - s4d)
    p_df = exact_mcnemar_p(b_df, c_df)
    gap_dg_pp = float(r4d["eval_humaneval_164"]["pct"]) - float(r4g["eval_humaneval_164"]["pct"])

    trained_keys = [k for k, _, _ in arm_specs if k != "arm0_base"]
    best_he = max(int(loaded[k]["eval_humaneval_164"]["passed"]) for k in trained_keys)
    best_gsm = max(int(loaded[k]["eval_gsm8k_100"]["passed"]) for k in trained_keys)
    best_oss = min(float(loaded[k]["eval_heldout_oss_53"]["micro_nll"]) for k in trained_keys)

    if include_dpo:
        col_spec = "lcccccccc"
        header = (
            "Method / Arm & HE-164 (\\%) & $\\Delta$ Base & GSM & "
            "OSS Micro & DPO-7 (W) & $\\sum\\|B_\\ell\\|_F$ & Raw Leak & $p$ vs 4d \\\\"
        )
    else:
        col_spec = "lccccccc"
        header = (
            "Method / Arm & HE-164 (\\%) & $\\Delta$ Base & GSM & "
            "OSS Micro & $\\sum\\|B_\\ell\\|_F$ & Raw Leak & $p$ vs 4d \\\\"
        )

    caption = (
        f"Component unbundling and continual-learning baselines on {title_model}. "
        f"Pairwise {TEX_WONM} (\\texttt{{4d}}) vs internal projection-only (\\texttt{{4g}}) differs by "
        f"{fmt_signed(gap_dg_pp, 2, PP_UNIT)} ({b_dg}:{c_dg} discordant, exact McNemar $p={fmt_p_inline(p_dg)}$); "
        f"\\texttt{{4d}} vs matched importance regularization (\\texttt{{4f}}) has $p={fmt_p_inline(p_df)}$. "
        f"The exploratory four-arm interaction $I = \\texttt{{4d}} - \\texttt{{4f}} - \\texttt{{4g}} + \\texttt{{4a}}$ "
        f"is {fmt_signed(inter['mean_pp'], 2, PP_UNIT)} (approx. 95\\% CI "
        f"[{fmt_signed(inter['ci_low_pp'], 2)}, {fmt_signed(inter['ci_high_pp'], 2)}]\\,pp, "
        f"task-level signed-rank $p={fmt_p_inline(inter['signed_rank_p'])}$). "
        f"{caption_extra} "
        "Bold marks the best value (including ties) among trained arms in the HE-164, $\\Delta$ Base, GSM-100, and OSS Micro columns only."
    )

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        header,
        "\\midrule",
    ]

    for key, arm_label, _ in arm_specs:
        r = loaded[key]
        is_trained = key != "arm0_base"
        is_4d = key == "arm4d_wonm_unclamped"
        he_p = int(r["eval_humaneval_164"]["passed"])
        he_pct = float(r["eval_humaneval_164"]["pct"])
        d_base = he_pct - base_he_pct
        gsm_p = int(r["eval_gsm8k_100"]["passed"])
        oss_micro = float(r["eval_heldout_oss_53"]["micro_nll"])
        dpo_m, dpo_w = _extract_dpo_pair(r)
        dpo_s = f"{dpo_m:+.3f} ({dpo_w}/7)" if (dpo_m is not None and dpo_w is not None) else "--"
        lb = _extract_lora_b_sum(r)
        norm_s = f"{lb:.2f}" if lb is not None else "--"
        leak_s = fmt_leak(_extract_raw_leak(r))
        if is_4d:
            p_s = "--"
        else:
            arm_set = _extract_passed_he_set(r)
            p_s = fmt_p(exact_mcnemar_p(len(s4d - arm_set), len(arm_set - s4d)))

        he_s = f"{he_p}/164 ({he_pct:.2f}{TEX_PERCENT})"
        he_d = fmt_signed(d_base, 2, PP_UNIT)
        gsm_s = f"{gsm_p}/100"
        oss_s = f"{oss_micro:.4f}"

        if is_trained and he_p == best_he:
            he_s = tex_bold(he_s)
            he_d = tex_bold(he_d)
        if is_trained and gsm_p == best_gsm:
            gsm_s = tex_bold(gsm_s)
        if is_trained and abs(oss_micro - best_oss) < 1e-9:
            oss_s = tex_bold(oss_s)

        if include_dpo:
            lines.append(
                f"{arm_label} & {he_s} & {he_d} & {gsm_s} & {oss_s} & {dpo_s} & {norm_s} & {leak_s} & {p_s} \\\\"
            )
        else:
            lines.append(
                f"{arm_label} & {he_s} & {he_d} & {gsm_s} & {oss_s} & {norm_s} & {leak_s} & {p_s} \\\\"
            )

    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    stats = {
        "interaction": inter,
        "4d_vs_4g_bc": [b_dg, c_dg],
        "4d_vs_4g_p": p_dg,
        "4d_vs_4f_bc": [b_df, c_df],
        "4d_vs_4f_p": p_df,
        "loaded": loaded,
    }
    return "\n".join(lines), stats


def generate_4model_panel_table(paths: LayoutPaths) -> Tuple[str, Dict[str, Any]]:
    ab = paths.ablation_root
    model_specs = [
        (
            "R1-Llama-8B",
            "non_qk",
            ab / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4",
            ab / "results_component_baselines" / "deepseek_r1_llama_8b_nf4",
            ab / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4",
        ),
        (
            "R1-Qwen-7B",
            "non_qk",
            ab / "results_causal_disentanglement" / "deepseek_r1_7b_nf4",
            ab / "results_component_baselines" / "deepseek_r1_7b_nf4",
            ab / "results_deepseek_r1_7b_nf4",
        ),
        (
            "Qwen3-8B",
            "qk",
            ab / "results_causal_disentanglement" / "qwen3_8b_nf4",
            ab / "results_component_baselines" / "qwen3_8b_nf4",
            ab / "results_qwen3_8b_nf4",
        ),
        (
            "Qwen3-4B",
            "qk",
            ab / "results_causal_disentanglement" / "qwen3_4b_bf16",
            ab / "results_component_baselines" / "qwen3_4b_bf16",
            ab / "results_qwen3_4b_bf16",
        ),
    ]
    arm_order = [
        ("arm0_base", "Untrained Base", "base", "arm0_base_receipt.json"),
        ("arm4a_naive", "Naive SFT+DPO (\\texttt{4a})", "base", "arm4a_stress_naive_hlr_receipt.json"),
        ("arm4c_shrink_clamp", "Shrink+Clamp $0.85$ (\\texttt{4c})", "causal", "arm4c_naive_scale085_receipt.json"),
        ("arm4g_ortho_proj_only", "Internal Ortho Proj Only (\\texttt{4g})", "comp", "arm4g_ortho_proj_only_receipt.json"),
        ("arm4h_kl_reg", "Teacher-Forced Fwd-KL (\\texttt{4h})", "comp", "arm4h_kl_reg_only_receipt.json"),
        ("arm4f_ewc_matched", "Diag. Importance ($1\\times$, \\texttt{4f})", "comp", "arm4f_ewc_fisher_matched_receipt.json"),
        ("arm4i_ewc_strong", "Strong Diag. Importance ($10\\times$, \\texttt{4i})", "comp", "arm4i_ewc_fisher_strong_receipt.json"),
        ("arm4b_wonm_clamped", f"{TEX_WONM} $0.85$+Clamp (\\texttt{{4b}})", "base", "arm4b_stress_wonm_v3_hlr_receipt.json"),
        ("arm4d_wonm_unclamped", f"{TEX_WONM} Unclamped $1.00$ (\\texttt{{4d}})", "causal", "arm4d_wonm_v3_scale100_receipt.json"),
    ]

    recs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    he_sets: Dict[str, Dict[str, set[str]]] = {}
    for mname, _, cdir, pdir, bdir in model_specs:
        recs[mname] = {}
        he_sets[mname] = {}
        dir_map = {"causal": cdir, "comp": pdir, "base": bdir}
        for akey, _, where, fname in arm_order:
            p = dir_map[where] / fname
            if not p.is_file():
                p = cdir / fname
            d = load_json(p)
            recs[mname][akey] = d
            he_sets[mname][akey] = _extract_passed_he_set(d)

    all_ids = [f"HumanEval/{i}" for i in range(164)]

    inter_task_sums = []
    for tid in all_ids:
        val = 0
        for mname, _, _, _, _ in model_specs:
            val += (
                (1 if tid in he_sets[mname]["arm4d_wonm_unclamped"] else 0)
                - (1 if tid in he_sets[mname]["arm4f_ewc_matched"] else 0)
                - (1 if tid in he_sets[mname]["arm4g_ortho_proj_only"] else 0)
                + (1 if tid in he_sets[mname]["arm4a_naive"] else 0)
            )
        inter_task_sums.append(val)
    panel_inter_pp = 100.0 * sum(inter_task_sums) / 656.0
    panel_inter_p = exact_wilcoxon_signed_rank_dp(inter_task_sums)

    summary_rows: Dict[str, Dict[str, Any]] = {}
    for akey, _, _, _ in arm_order:
        he_all = sum(int(recs[m][akey]["eval_humaneval_164"]["passed"]) for m, _, _, _, _ in model_specs)
        he_nqk = sum(int(recs[m][akey]["eval_humaneval_164"]["passed"]) for m, g, _, _, _ in model_specs if g == "non_qk")
        he_qk = sum(int(recs[m][akey]["eval_humaneval_164"]["passed"]) for m, g, _, _, _ in model_specs if g == "qk")
        gsm_all = sum(int(recs[m][akey]["eval_gsm8k_100"]["passed"]) for m, _, _, _, _ in model_specs)
        oss_mean = statistics.mean(float(recs[m][akey]["eval_heldout_oss_53"]["micro_nll"]) for m, _, _, _, _ in model_specs)
        dpo_vals = [_extract_dpo_pair(recs[m][akey])[0] for m, _, _, _, _ in model_specs]
        dpo_mean = statistics.mean(v for v in dpo_vals if v is not None) if all(v is not None for v in dpo_vals) else None
        b_vals = [_extract_lora_b_sum(recs[m][akey]) for m, _, _, _, _ in model_specs]
        b_mean = statistics.mean(v for v in b_vals if v is not None) if all(v is not None for v in b_vals) else None

        if akey == "arm4d_wonm_unclamped":
            p_task = None
            p_pool = None
        else:
            b_tot = c_tot = 0
            for mname, _, _, _, _ in model_specs:
                ws = he_sets[mname]["arm4d_wonm_unclamped"]
                as_ = he_sets[mname][akey]
                b_tot += len(ws - as_)
                c_tot += len(as_ - ws)
            diffs = [
                sum(
                    (1 if tid in he_sets[mname]["arm4d_wonm_unclamped"] else 0)
                    - (1 if tid in he_sets[mname][akey] else 0)
                    for mname, _, _, _, _ in model_specs
                )
                for tid in all_ids
            ]
            p_task = exact_wilcoxon_signed_rank_dp(diffs)
            p_pool = exact_mcnemar_p(b_tot, c_tot)

        summary_rows[akey] = {
            "he_all": he_all,
            "he_pct": 100.0 * he_all / 656.0,
            "nqk_pct": 100.0 * he_nqk / 328.0,
            "qk_pct": 100.0 * he_qk / 328.0,
            "gsm_all": gsm_all,
            "oss_mean": oss_mean,
            "dpo_mean": dpo_mean,
            "b_mean": b_mean,
            "p_task": p_task,
            "p_pool": p_pool,
        }

    trained_keys = [k for k, _, _, _ in arm_order if k != "arm0_base"]
    best_he = max(summary_rows[k]["he_all"] for k in trained_keys)
    best_gsm = max(summary_rows[k]["gsm_all"] for k in trained_keys)
    best_oss = min(summary_rows[k]["oss_mean"] for k in trained_keys)
    r4i_p = summary_rows["arm4i_ewc_strong"]
    r4d_p = summary_rows["arm4d_wonm_unclamped"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Four-model seed-42 component panel ($36$ arm receipts across \\texttt{R1-Llama-8B} NF4, "
            "\\texttt{R1-Qwen-7B} NF4, \\texttt{Qwen3-8B} NF4, and \\texttt{Qwen3-4B} BF16; $656$ HumanEval and "
            "$400$ GSM8K evaluations sharing $164$ and $100$ underlying items). "
            "HumanEval $p$-values compare each arm against \\texttt{4d}, leading with task-level exact Wilcoxon signed-rank "
            "tests over per-task sums across the four models ($n=164$); pooled McNemar $p$-values are descriptive sensitivity checks. "
            "Non-QK (two R1 distills) vs QK-Norm (two Qwen3 models) is an exploratory family-based grouping confounded with "
            "distillation, lineage, scale, and precision. "
            f"The four-model panel interaction $I = \\texttt{{4d}} - \\texttt{{4f}} - \\texttt{{4g}} + \\texttt{{4a}}$ "
            f"is {fmt_signed(panel_inter_pp, 2, PP_UNIT)} (task-level signed-rank $p={fmt_p_inline(panel_inter_p)}$). "
            f"Strong importance regularization (\\texttt{{4i}}) ties \\texttt{{4d}} on HumanEval (${r4i_p['he_all']}/656$) "
            f"and leads mean OSS-53 Micro NLL (${r4i_p['oss_mean']:.4f}$ vs ${r4d_p['oss_mean']:.4f}$), with weaker "
            f"in-sample DPO-7 margin (${r4i_p['dpo_mean']:+.3f}$ vs ${r4d_p['dpo_mean']:+.3f}$). "
            "Bold marks the best value (including ties) among trained arms in the All-4 HE, GSM, and OSS columns only.}"
        ),
        "\\label{tab:component-4model-panel}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccccc}",
        "\\toprule",
        "Method / Arm & All-4 HE & NQK / QK & GSM & OSS & DPO-7 & $\\sum\\|B\\|_F$ & SR $p$ (4d) & Pool $p$ \\\\",
        "\\midrule",
    ]

    for akey, label_txt, _, _ in arm_order:
        r = summary_rows[akey]
        is_trained = akey != "arm0_base"
        he_s = f"{r['he_all']}/656 ({r['he_pct']:.2f}{TEX_PERCENT})"
        grp_s = f"{r['nqk_pct']:.2f} / {r['qk_pct']:.2f}{TEX_PERCENT}"
        gsm_s = f"{r['gsm_all']}/400"
        oss_s = f"{r['oss_mean']:.4f}"
        dpo_s = f"{r['dpo_mean']:+.3f}" if r["dpo_mean"] is not None else "--"
        b_s = f"{r['b_mean']:.1f}" if r["b_mean"] is not None else "--"
        if is_trained and r["he_all"] == best_he:
            he_s = tex_bold(he_s)
        if is_trained and r["gsm_all"] == best_gsm:
            gsm_s = tex_bold(gsm_s)
        if is_trained and abs(r["oss_mean"] - best_oss) < 1e-9:
            oss_s = tex_bold(oss_s)
        lines.append(
            f"{label_txt} & {he_s} & {grp_s} & {gsm_s} & {oss_s} & {dpo_s} & {b_s} & {fmt_p(r['p_task'])} & {fmt_p(r['p_pool'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    return "\n".join(lines), {
        "panel_interaction_pp": panel_inter_pp,
        "panel_interaction_p": panel_inter_p,
        "summary_rows": summary_rows,
    }


def generate_causal_table(paths: LayoutPaths, causal: Dict[str, Any]) -> str:
    """Full 2x2 consolidation factorial (4a, 4c, 4b, 4d) plus separate shared-state clamp (4e - 4d)."""
    ab = paths.ablation_root
    zero_clamps: Dict[str, int] = {}
    for slug in ("deepseek_r1_llama_8b_nf4", "deepseek_r1_7b_nf4", "qwen3_8b_nf4", "qwen3_4b_bf16"):
        r4e = load_json(ab / "results_causal_disentanglement" / slug / "arm4e_wonm_v3_scale100_clamped_receipt.json")
        cs = (r4e.get("wonm_v3") or {}).get("consolidation_summary") or {}
        zero_clamps[slug] = int(cs.get("clamped_zero_anchor_params", 0))

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Seed-42 $2\\times 2$ consolidation factorial across four models ($lr=2\\times 10^{-4}$, 40 steps), "
            "separating training package (\\textsc{WONM v3} vs Naive) from bundled consolidation "
            "($0.85$ scaling + drift clamping: \\texttt{4b, 4c} vs unclamped $1.00$: \\texttt{4d, 4a}). "
            "Column `2x2 Int.' reports $(4\\text{b}-4\\text{c})-(4\\text{d}-4\\text{a})$ on HumanEval-164. "
            "Contrast \\texttt{4d - 4c} compares complete configurations (changing training method, scale, and clamping), "
            "showing both HumanEval (exact McNemar $p$) and equal-task OSS-53 Macro NLL (exact signed-rank $p$). "
            "Columns \\texttt{4e - 4d} isolate enabling both consolidation caps ($0.03$ relative drift cap and $1.0$ absolute cap) "
            "on an identical pre-consolidation trained state: only the nonzero-anchor cap binds on \\texttt{R1-Llama-8B} "
            f"(${zero_clamps['deepseek_r1_llama_8b_nf4']}$ zero-anchor clamps), whereas ${zero_clamps['deepseek_r1_7b_nf4']}$, "
            f"${zero_clamps['qwen3_8b_nf4']}$, and ${zero_clamps['qwen3_4b_bf16']}$ zero-anchor tensors are also clamped on "
            "\\texttt{R1-Qwen-7B}, \\texttt{Qwen3-8B}, and \\texttt{Qwen3-4B} respectively. "
            "Bold marks the highest HumanEval score among the five trained arms (\\texttt{4a--4e}) per row.}"
        ),
        "\\label{tab:causal-disentanglement}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Model (Quant) & 0 / 4a / 4c HE & 4b / 4d / 4e HE & 2x2 Int. & 4d-4c HE ($p$) & 4d-4c OSS ($p$) & 4e-4d HE & 4e-4d OSS \\\\",
        "\\midrule",
    ]
    for entry in causal["causal_disentanglement"]:
        mlab = _short_model_label(entry["model_id"], entry["quantization"])
        by_arm = {a["arm"]: a for a in entry["arms"]}
        a0 = by_arm["arm0_base"]
        a4a = by_arm["arm4a_stress_naive_hlr"]
        a4b = by_arm["arm4b_stress_wonm_v3_hlr"]
        a4c = by_arm["arm4c_naive_scale085"]
        a4d = by_arm["arm4d_wonm_v3_scale100"]
        a4e = by_arm["arm4e_wonm_v3_scale100_clamped"]

        did_pp = (
            (a4b["humaneval_pct"] - a4c["humaneval_pct"])
            - (a4d["humaneval_pct"] - a4a["humaneval_pct"])
        )
        cmp_dc = entry["comparisons"]["4d_vs_4c_wonm_scale100_unclamped_vs_naive_cons085_clamp"]
        he_dc_pp = float(cmp_dc["humaneval_164_mcnemar"]["delta_pp"])
        he_dc_p = float(cmp_dc["humaneval_164_mcnemar"]["exact_mcnemar_p"])
        oss_dc = float(cmp_dc["oss53_nll_paired"]["mean_delta_b_minus_a"])
        oss_dc_p = float(cmp_dc["oss53_nll_paired"]["wilcoxon_exact_p"])

        cmp_ed = entry["comparisons"]["4e_vs_4d_shared_state_clamp_only_at_scale100"]
        clamp_he_pp = float(cmp_ed["humaneval_164_mcnemar"]["delta_pp"])
        clamp_oss = float(cmp_ed["oss53_nll_paired"]["mean_delta_b_minus_a"])

        best_he = max(x["humaneval_passed"] for x in (a4a, a4c, a4b, a4d, a4e))

        def _fmt_arm_he(arm_d: Dict[str, Any], allow_bold: bool = True) -> str:
            txt = f"{arm_d['humaneval_pct']:.2f}"
            if allow_bold and arm_d["humaneval_passed"] == best_he:
                return tex_bold(txt)
            return txt

        left_triplet = f"{_fmt_arm_he(a0, False)} / {_fmt_arm_he(a4a)} / {_fmt_arm_he(a4c)}"
        right_triplet = f"{_fmt_arm_he(a4b)} / {_fmt_arm_he(a4d)} / {_fmt_arm_he(a4e)}"

        lines.append(
            f"{mlab} & {left_triplet} & {right_triplet} & "
            f"{fmt_signed(did_pp, 2, PP_UNIT)} & "
            f"{fmt_signed(he_dc_pp, 2, PP_UNIT)} ({fmt_p(he_dc_p)}) & "
            f"{fmt_signed(oss_dc, 4)} ({fmt_p(oss_dc_p)}) & "
            f"{fmt_signed(clamp_he_pp, 2, PP_UNIT)} & {fmt_signed(clamp_oss, 4)} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    return "\n".join(lines)


def generate_sequential_tables_and_figure(
    paths: LayoutPaths,
    nf4_seed_dirs: Sequence[pathlib.Path],
    bf16_llama_seq3_dir: Optional[pathlib.Path],
    qwen4b_seq3_dir: Optional[pathlib.Path],
) -> Tuple[List[str], str, List[str], Dict[str, Any]]:
    errors: List[str] = []
    arm_meta = [
        ("seq_naive", "Naive AdamW (Sequential)"),
        ("seq_ortho_only", "Pure Nested Ortho (No Fisher)"),
        ("seq_ewc_strong", "Online EWC (Strong, $10\\times$)"),
        ("seq_wonm_v3", f"{TEX_WONM} (Nested $Q^{{(t)}}$ + Fisher)"),
    ]

    nf4_data: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _ in arm_meta}
    seen_seeds: set[int] = set()
    if len(nf4_seed_dirs) != 3:
        errors.append(f"Expected 3 NF4 Seq-3 seed directories, got {len(nf4_seed_dirs)}")
    for d in nf4_seed_dirs:
        if not d.is_dir():
            errors.append(f"Missing NF4 Seq-3 seed directory: {d}")
            continue
        dir_seeds: set[int] = set()
        for key, _ in arm_meta:
            rp = d / f"{key}_receipt.json"
            if not rp.is_file():
                errors.append(f"Missing NF4 Seq-3 receipt: {rp}")
                continue
            rec = load_json(rp)
            nf4_data[key].append(rec)
            if rec.get("seed") is not None:
                dir_seeds.add(int(rec["seed"]))
        if len(dir_seeds) == 1:
            seen_seeds.update(dir_seeds)
        else:
            errors.append(f"Inconsistent or missing seeds inside {d}: {sorted(dir_seeds)}")

    if seen_seeds != {42, 43, 44}:
        errors.append(f"NF4 Seq-3 distinct seeds must be {{42, 43, 44}}, found {sorted(seen_seeds)}")

    def _load_single_seq3(d: Optional[pathlib.Path], tag: str) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        if d is None or not d.is_dir():
            errors.append(f"Missing Seq-3 directory for {tag}: {d}")
            return out
        for key, _ in arm_meta:
            rp = d / f"{key}_receipt.json"
            if not rp.is_file():
                errors.append(f"Missing Seq-3 receipt for {tag}: {rp}")
                continue
            out[key] = load_json(rp)
        return out

    bf16_llama_data = _load_single_seq3(bf16_llama_seq3_dir, "R1-Llama-8B BF16")
    qwen4b_data = _load_single_seq3(qwen4b_seq3_dir, "Qwen3-4B BF16")

    if errors:
        return [], "", errors, {}

    all_ids = [f"HumanEval/{i}" for i in range(164)]

    nf4_base = load_json(
        paths.ablation_root / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4" / "arm0_base_receipt.json"
    )
    bf16_llama_base = load_json(paths.bf16_llama8b_dir / "causal" / "arm0_base_receipt.json")
    qwen4b_base = load_json(paths.ablation_root / "results_qwen3_4b_bf16" / "arm0_base_receipt.json")

    # ---- Table A: 3-Seed NF4 R1-Llama Seq-3 Performance ----
    nf4_best_he = max(sum(int(r["rounds"][2]["eval_humaneval_164"]["passed"]) for r in nf4_data[k]) for k, _ in arm_meta)
    nf4_best_gsm = max(sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in nf4_data[k]) for k, _ in arm_meta)
    nf4_best_oss = min(statistics.mean(float(r["rounds"][2]["eval_heldout_oss_53"]["micro_nll"]) for r in nf4_data[k]) for k, _ in arm_meta)
    nf4_best_go = min(statistics.mean(float(r["rounds"][2]["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"]) for r in nf4_data[k]) for k, _ in arm_meta)

    nf4_wonm_he_pcts = [float(r["rounds"][2]["eval_humaneval_164"]["pct"]) for r in nf4_data["seq_wonm_v3"]]
    nf4_base_he_pct = float(nf4_base["eval_humaneval_164"]["pct"])
    nf4_wonm_dpo3 = statistics.mean(float(r["rounds"][2]["eval_dpo_7"]["mean_tok_logprob_margin"]) for r in nf4_data["seq_wonm_v3"])
    nf4_ewc_dpo3 = statistics.mean(float(r["rounds"][2]["eval_dpo_7"]["mean_tok_logprob_margin"]) for r in nf4_data["seq_ewc_strong"])
    nf4_dpo_diff = nf4_wonm_dpo3 - nf4_ewc_dpo3
    nf4_wonm_gsm = sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in nf4_data["seq_wonm_v3"])
    nf4_naive_gsm = sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in nf4_data["seq_naive"])
    nf4_ortho_gsm = sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in nf4_data["seq_ortho_only"])
    nf4_ewc_gsm = sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in nf4_data["seq_ewc_strong"])

    t_nf4 = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Three-seed NF4 sequential continual learning (\\texttt{R1: Go} [21 SFT + 7 DPO] $\\to$ "
            "\\texttt{R2: C/C++} [11 SFT] $\\to$ \\texttt{R3: Python/JS} [8 SFT]; $30$ steps/round $=90$ cumulative steps, "
            "$lr=2\\times 10^{-4}$, \\texttt{DeepSeek-R1-Distill-Llama-8B} NF4, $\\text{seeds}=\\{42,43,44\\}$). "
            "The top reference row ($R_0$) reuses the separate single-round untrained base receipt ($/164$ HE and $/100$ GSM, "
            "explicitly distinguished from the 3-seed $/492$ and $/300$ totals); sequential GSM8K is evaluated at $R_3$ only ($R_1, R_2$ null). "
            "Column `R3 Go' reports $R_3$ micro NLL on the $R_1$ Go slice. "
            "HumanEval $p$-values compare each trained arm against \\textsc{WONM v3}, leading with task-level exact Wilcoxon signed-rank "
            "$p$-values ($n=164$) with descriptive pooled McNemar $p$-values ($n=492$) in parentheses. "
            f"{TEX_WONM} leads trained comparators on $3/3$ seeds for R3 HumanEval (${nf4_base_he_pct:.2f}\\% \\to {statistics.mean(nf4_wonm_he_pcts):.2f}\\%$), "
            "R3 OSS-53 Micro NLL, and $R_3$ NLL on the $R_1$ Go slice, and keeps a larger in-sample DPO-7 margin than $10\\times$ Online EWC "
            f"($+{nf4_wonm_dpo3:.3f}$ vs $+{nf4_ewc_dpo3:.3f}$, diff $+{nf4_dpo_diff:.3f}$), while trailing Naive, Pure Nested Ortho, "
            f"and EWC on R3 GSM8K (${nf4_wonm_gsm}/300$ vs ${nf4_naive_gsm}$, ${nf4_ortho_gsm}$, and ${nf4_ewc_gsm}/300$). "
            "Bold marks the best value (including ties) among trained methods in the R3 HE, R3 GSM, R3 OSS, and R3 Go columns only. "
            "Subspace diagnostics appear in Table~\\ref{tab:seq3-subspace}.}"
        ),
        "\\label{tab:seq3-llama-nf4}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & R3 HE & R3 HE (\\%) & R3 GSM & R3 OSS & R3 Go & DPO R1$\\to$R3 & SR $p$ vs WONM (Pool) \\\\",
        "\\midrule",
        (
            f"Single-round Base ref. ($R_0$, $n=1$) & {int(nf4_base['eval_humaneval_164']['passed'])}/164 & "
            f"{nf4_base_he_pct:.2f}{TEX_PERCENT} & {int(nf4_base['eval_gsm8k_100']['passed'])}/100 & "
            f"{float(nf4_base['eval_heldout_oss_53']['micro_nll']):.4f} & -- & "
            f"{float(nf4_base['eval_dpo_7']['mean_tok_logprob_margin']):+.3f} & -- \\\\"
        ),
        "\\midrule",
    ]

    style_map = {
        "seq_naive": ("red!75!black", "triangle*, line width=1.2pt, dashdotted", "Naive AdamW"),
        "seq_ortho_only": ("gray!70!black", "pentagon*, line width=1.2pt, densely dotted", "Pure Nested Ortho"),
        "seq_ewc_strong": ("orange!85!black", "square*, line width=1.2pt, dashed", "Online EWC (10x)"),
        "seq_wonm_v3": ("blue!75!black", "*, line width=1.6pt", "WONM v3 (Nested + Fisher)"),
    }
    nf4_fig_series: List[str] = []

    for key, label_txt in arm_meta:
        recs = nf4_data[key]
        r1_pcts = [float(r["rounds"][0]["eval_humaneval_164"]["pct"]) for r in recs]
        r2_pcts = [float(r["rounds"][1]["eval_humaneval_164"]["pct"]) for r in recs]
        r3_pcts = [float(r["rounds"][2]["eval_humaneval_164"]["pct"]) for r in recs]
        r3_pass = sum(int(r["rounds"][2]["eval_humaneval_164"]["passed"]) for r in recs)
        r3_gsm = sum(int(r["rounds"][2]["eval_gsm8k_100"]["passed"]) for r in recs)
        r3_oss = [float(r["rounds"][2]["eval_heldout_oss_53"]["micro_nll"]) for r in recs]
        r3_go = [float(r["rounds"][2]["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"]) for r in recs]
        r1_dpo = statistics.mean(float(r["rounds"][0]["eval_dpo_7"]["mean_tok_logprob_margin"]) for r in recs)
        r3_dpo = statistics.mean(float(r["rounds"][2]["eval_dpo_7"]["mean_tok_logprob_margin"]) for r in recs)

        if key == "seq_wonm_v3":
            p_cell = "--"
        else:
            w_sets = [_extract_passed_he_set({"eval_humaneval_164": wr["rounds"][2]["eval_humaneval_164"]}) for wr in nf4_data["seq_wonm_v3"]]
            a_sets = [_extract_passed_he_set({"eval_humaneval_164": ar["rounds"][2]["eval_humaneval_164"]}) for ar in recs]
            b_tot = sum(len(ws - as_) for ws, as_ in zip(w_sets, a_sets))
            c_tot = sum(len(as_ - ws) for ws, as_ in zip(w_sets, a_sets))
            diffs = [
                sum((1.0 if tid in ws else 0.0) - (1.0 if tid in as_ else 0.0) for ws, as_ in zip(w_sets, a_sets)) / 3.0
                for tid in all_ids
            ]
            p_cell = f"{fmt_p(exact_wilcoxon_signed_rank_dp(diffs))} ({fmt_p(exact_mcnemar_p(b_tot, c_tot))})"

        he_cnt_s = f"{r3_pass}/492"
        he_ms_expr = f"{statistics.mean(r3_pcts):.2f} {TEX_PM} {statistics.stdev(r3_pcts):.2f}{TEX_PERCENT}"
        he_ms_s = tex_math_bold(he_ms_expr) if r3_pass == nf4_best_he else tex_math(he_ms_expr)
        if r3_pass == nf4_best_he:
            he_cnt_s = tex_bold(he_cnt_s)

        gsm_s = f"{r3_gsm}/300"
        if r3_gsm == nf4_best_gsm:
            gsm_s = tex_bold(gsm_s)

        oss_expr = f"{statistics.mean(r3_oss):.4f} {TEX_PM} {statistics.stdev(r3_oss):.4f}"
        oss_s = tex_math_bold(oss_expr) if abs(statistics.mean(r3_oss) - nf4_best_oss) < 1e-9 else tex_math(oss_expr)

        go_expr = f"{statistics.mean(r3_go):.4f} {TEX_PM} {statistics.stdev(r3_go):.4f}"
        go_s = tex_math_bold(go_expr) if abs(statistics.mean(r3_go) - nf4_best_go) < 1e-9 else tex_math(go_expr)

        t_nf4.append(
            f"{label_txt} & {he_cnt_s} & {he_ms_s} & {gsm_s} & {oss_s} & {go_s} & "
            f"{r1_dpo:+.2f}${TEX_TO}${r3_dpo:+.2f} & {p_cell} \\\\"
        )

        col, sty, leg = style_map[key]
        jitter = {"seq_naive": -0.045, "seq_ortho_only": -0.015, "seq_ewc_strong": 0.015, "seq_wonm_v3": 0.045}[key]
        pts = [
            f"(0,{nf4_base_he_pct:.2f}) +- (0,0)",
            f"({1.0 + jitter:.3f},{statistics.mean(r1_pcts):.2f}) +- (0,{statistics.stdev(r1_pcts):.2f})",
            f"({2.0 + jitter:.3f},{statistics.mean(r2_pcts):.2f}) +- (0,{statistics.stdev(r2_pcts):.2f})",
            f"({3.0 + jitter:.3f},{statistics.mean(r3_pcts):.2f}) +- (0,{statistics.stdev(r3_pcts):.2f})",
        ]
        nf4_fig_series.append(
            f"\\addplot[color={col}, mark={sty}, error bars/.cd, y dir=both, y explicit] coordinates {{\n    "
            + " ".join(pts)
            + "\n};\n"
            + f"\\addlegendentry{{{leg}}}"
        )

    t_nf4.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])

    # ---- Table B: Pure-BF16 Single-Seed Seq-3 Performance ----
    def _build_single_seq3_block(
        block_title: str,
        base_rec: Dict[str, Any],
        arm_recs: Dict[str, Dict[str, Any]],
        collect_fig: bool = False,
    ) -> Tuple[List[str], List[str]]:
        wonm_r3_set = _extract_passed_he_set({"eval_humaneval_164": arm_recs["seq_wonm_v3"]["rounds"][2]["eval_humaneval_164"]})
        best_he3 = max(int(arm_recs[k]["rounds"][2]["eval_humaneval_164"]["passed"]) for k, _ in arm_meta)
        best_gsm3 = max(int(arm_recs[k]["rounds"][2]["eval_gsm8k_100"]["passed"]) for k, _ in arm_meta)
        best_oss3 = min(float(arm_recs[k]["rounds"][2]["eval_heldout_oss_53"]["micro_nll"]) for k, _ in arm_meta)
        best_go3 = min(float(arm_recs[k]["rounds"][2]["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"]) for k, _ in arm_meta)

        b_he = int(base_rec["eval_humaneval_164"]["passed"])
        b_he_pct = float(base_rec["eval_humaneval_164"]["pct"])
        b_gsm = int(base_rec["eval_gsm8k_100"]["passed"])
        b_oss = float(base_rec["eval_heldout_oss_53"]["micro_nll"])
        b_dpo_m, _ = _extract_dpo_pair(base_rec)
        b_dpo_s = f"{b_dpo_m:+.3f}" if b_dpo_m is not None else "--"

        blk = [
            f"\\multicolumn{{8}}{{l}}{{\\textit{{{block_title}}}}} \\\\",
            (
                f"Single-round Base ref. ($R_0$) & -- & {b_he}/164 ({b_he_pct:.2f}{TEX_PERCENT}) & "
                f"{b_gsm}/100 & {b_oss:.4f} & -- & {b_dpo_s} & -- \\\\"
            ),
        ]
        fser: List[str] = []
        for key, label_txt in arm_meta:
            rec = arm_recs[key]
            r1, r2, r3 = rec["rounds"][0], rec["rounds"][1], rec["rounds"][2]
            he1, he2, he3 = (
                int(r1["eval_humaneval_164"]["passed"]),
                int(r2["eval_humaneval_164"]["passed"]),
                int(r3["eval_humaneval_164"]["passed"]),
            )
            p1, p2, p3 = (
                float(r1["eval_humaneval_164"]["pct"]),
                float(r2["eval_humaneval_164"]["pct"]),
                float(r3["eval_humaneval_164"]["pct"]),
            )
            gsm3 = int(r3["eval_gsm8k_100"]["passed"])
            oss3 = float(r3["eval_heldout_oss_53"]["micro_nll"])
            go3 = float(r3["eval_oss_domain_slices"]["oss_go_24"]["micro_nll"])
            dpo1 = float(r1["eval_dpo_7"]["mean_tok_logprob_margin"])
            dpo3 = float(r3["eval_dpo_7"]["mean_tok_logprob_margin"])
            if key == "seq_wonm_v3":
                p_str = "--"
            else:
                aset = _extract_passed_he_set({"eval_humaneval_164": r3["eval_humaneval_164"]})
                p_str = fmt_p(exact_mcnemar_p(len(wonm_r3_set - aset), len(aset - wonm_r3_set)))

            he3_s = f"{he3}/164 ({p3:.2f}{TEX_PERCENT})"
            gsm3_s = f"{gsm3}/100"
            oss3_s = f"{oss3:.4f}"
            go3_s = f"{go3:.4f}"
            if he3 == best_he3:
                he3_s = tex_bold(he3_s)
            if gsm3 == best_gsm3:
                gsm3_s = tex_bold(gsm3_s)
            if abs(oss3 - best_oss3) < 1e-9:
                oss3_s = tex_bold(oss3_s)
            if abs(go3 - best_go3) < 1e-9:
                go3_s = tex_bold(go3_s)

            blk.append(
                f"{label_txt} & {he1} / {he2} & {he3_s} & {gsm3_s} & {oss3_s} & {go3_s} & "
                f"{dpo1:+.2f}${TEX_TO}${dpo3:+.2f} & {p_str} \\\\"
            )
            if collect_fig:
                col, sty, _ = style_map[key]
                fser.append(
                    f"\\addplot[color={col}, mark={sty}] coordinates {{(0,{b_he_pct:.2f}) (1,{p1:.2f}) (2,{p2:.2f}) (3,{p3:.2f})}};"
                )
        return blk, fser

    blk_llama, bf16_fig_series = _build_single_seq3_block(
        "Panel A: DeepSeek-R1-Distill-Llama-8B Pure BF16 (Colab L4, seed 42)",
        bf16_llama_base,
        bf16_llama_data,
        collect_fig=True,
    )
    blk_qwen4b, _ = _build_single_seq3_block(
        "Panel B: Qwen/Qwen3-4B Pure BF16 (QK-Norm, seed 42; counterexample where projection-only leads HE)",
        qwen4b_base,
        qwen4b_data,
        collect_fig=False,
    )

    l_r3_w = bf16_llama_data["seq_wonm_v3"]["rounds"][2]
    l_r3_o = bf16_llama_data["seq_ortho_only"]["rounds"][2]
    q_r3_w = qwen4b_data["seq_wonm_v3"]["rounds"][2]
    q_r3_o = qwen4b_data["seq_ortho_only"]["rounds"][2]
    q_r3_e = qwen4b_data["seq_ewc_strong"]["rounds"][2]
    q_ws = _extract_passed_he_set({"eval_humaneval_164": q_r3_w["eval_humaneval_164"]})
    q_os = _extract_passed_he_set({"eval_humaneval_164": q_r3_o["eval_humaneval_164"]})
    q_p_wo = fmt_p_inline(exact_mcnemar_p(len(q_ws - q_os), len(q_os - q_ws)))
    l_base_pct = float(bf16_llama_base["eval_humaneval_164"]["pct"])

    t_bf16 = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Single-seed pure-BF16 three-round sequential continual learning (90 cumulative steps, seed~42). "
            "Each panel's $R_0$ row reuses its separate single-round untrained base receipt as reference (hence `--' in `R1/R2 HE'). "
            "Column `R3 Go' reports $R_3$ micro NLL on the $R_1$ Go slice; GSM8K is evaluated at $R_3$ only ($R_1, R_2$ null). "
            "Panel~A (\\texttt{R1-Llama-8B} BF16): "
            f"{TEX_WONM} leads trained comparators on R3 HumanEval (${l_base_pct:.2f}\\% \\to {float(l_r3_w['eval_humaneval_164']['pct']):.2f}\\%$, "
            f"below base), R3 GSM8K (${int(l_r3_w['eval_gsm8k_100']['passed'])}/100$), "
            f"R3 OSS-53 Micro NLL (${float(l_r3_w['eval_heldout_oss_53']['micro_nll']):.4f}$), and $R_3$ NLL on the $R_1$ Go slice "
            f"(${float(l_r3_w['eval_oss_domain_slices']['oss_go_24']['micro_nll']):.4f}$), whereas Pure Nested Ortho "
            f"has higher in-sample DPO-7 margin ($+{float(l_r3_o['eval_dpo_7']['mean_tok_logprob_margin']):.2f}$ vs "
            f"$+{float(l_r3_w['eval_dpo_7']['mean_tok_logprob_margin']):.2f}$). "
            f"Panel~B (\\texttt{{Qwen3-4B}} BF16): Pure Nested Ortho leads R3 HumanEval (${int(q_r3_o['eval_humaneval_164']['passed'])}/164$ "
            f"vs ${int(q_r3_w['eval_humaneval_164']['passed'])}/164$ for {TEX_WONM}, exact McNemar $p={q_p_wo}$), "
            f"Strong EWC leads R3 OSS-53 Micro NLL (${float(q_r3_e['eval_heldout_oss_53']['micro_nll']):.4f}$ vs "
            f"${float(q_r3_w['eval_heldout_oss_53']['micro_nll']):.4f}$) and ties GSM8K (${int(q_r3_w['eval_gsm8k_100']['passed'])}/100$). "
            "Bold marks the best value (including ties) among trained methods in the R3 HE, R3 GSM, R3 OSS, and R3 Go columns only.}"
        ),
        "\\label{tab:seq3-bf16-perf}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & R1/R2 HE & R3 HE (/164) & R3 GSM & R3 OSS & R3 Go & DPO R1$\\to$R3 & $p$ vs WONM \\\\",
        "\\midrule",
        *blk_llama,
        "\\midrule",
        *blk_qwen4b,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ]

    # ---- Table C: Subspace & Factor-Norm Diagnostics across ALL 3 Seq-3 Cohorts ----
    def _max_merge_err(rec_list: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
        o_errs: List[float] = []
        i_errs: List[float] = []
        for rec in rec_list:
            for rd in rec.get("rounds", []):
                ma = rd.get("merge_audit")
                if isinstance(ma, dict):
                    if ma.get("max_merged_ortho_err") is not None:
                        o_errs.append(float(ma["max_merged_ortho_err"]))
                    if ma.get("max_prev_inclusion_err") is not None:
                        i_errs.append(float(ma["max_prev_inclusion_err"]))
        return (max(o_errs) if o_errs else None, max(i_errs) if i_errs else None)

    all_5_wonm = list(nf4_data["seq_wonm_v3"]) + [bf16_llama_data["seq_wonm_v3"], qwen4b_data["seq_wonm_v3"]]
    max_ortho_5, max_incl_5 = _max_merge_err(all_5_wonm)

    t_sub = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Numerical check of factor-level protected-subspace residuals and nested basis accuracy "
            "after Round~3 across all three sequential cohorts ($224$ LoRA-$A$ + $224$ LoRA-$B$ tensors on "
            "\\texttt{R1-Llama-8B}; $252$ LoRA-$A$ + $252$ LoRA-$B$ tensors on \\texttt{Qwen3-4B}). "
            "Residuals are measured relative to the corresponding anchor checkpoints: $W_0$ for $Q_{\\mathrm{cal}}$, "
            "$W_1$ (post-Round~1) for $Q_{R1}$, and $W_2$ (post-Round~2) for $Q_{R2}$. Across all five nested "
            f"{TEX_WONM} runs, maximum basis orthogonality error is ${fmt_sci_inline(max_ortho_5)}$ and maximum prior-basis "
            f"inclusion error is ${fmt_sci_inline(max_incl_5)}$ (both $\\le 1.55\\times 10^{{-14}}$); "
            "the same nested basis construction audits leakage on unprojected arms (Naive, EWC). "
            "Residuals measure per-tensor factor displacements $\\rho_\\theta$ (Section~\\ref{sec:protocol}), "
            "not effective product drift $(BA - B_0 A_0)Q_A$.}"
        ),
        "\\label{tab:seq3-subspace}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Cohort / Method & $\\sum\\|B_\\ell\\|_F$ & Max $Q_{\\mathrm{cal}}$ (vs $W_0$) & Max $Q_{R1}$ (vs $W_1$) & Max $Q_{R2}$ (vs $W_2$) & Basis Ortho Err & Prev-Incl Err \\\\",
        "\\midrule",
    ]

    cohorts_diag = [
        ("R1-Llama-8B NF4 (3-seed mean norm / worst-case leak)", {k: nf4_data[k] for k, _ in arm_meta}),
        ("R1-Llama-8B Pure BF16 (seed 42)", {k: [bf16_llama_data[k]] for k, _ in arm_meta}),
        ("Qwen3-4B Pure BF16 (seed 42)", {k: [qwen4b_data[k]] for k, _ in arm_meta}),
    ]
    for ci, (cname, cdict) in enumerate(cohorts_diag):
        if ci > 0:
            t_sub.append("\\midrule")
        t_sub.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{cname}}}}} \\\\")
        for key, label_txt in arm_meta:
            rlist = cdict[key]
            b_mean = statistics.mean(float(r["rounds"][2]["lora_ab_norms"]["lora_B"]["total"]) for r in rlist)
            lcal = max(float(r["rounds"][2]["leak_Q_cal_from_W0"]["max_rel_leak"]) for r in rlist)
            lr1 = max(float(r["rounds"][2]["leak_prior_rounds"]["Q_R1_from_W1"]["max_rel_leak"]) for r in rlist)
            lr2 = max(float(r["rounds"][2]["leak_prior_rounds"]["Q_R2_from_W2"]["max_rel_leak"]) for r in rlist)
            o_err, i_err = _max_merge_err(rlist)
            o_s = fmt_leak(o_err) if o_err is not None else "--"
            i_s = fmt_leak(i_err) if i_err is not None else "--"
            t_sub.append(
                f"{label_txt} & {b_mean:.1f} & {fmt_leak(lcal)} & {fmt_leak(lr1)} & {fmt_leak(lr2)} & {o_s} & {i_s} \\\\"
            )
    t_sub.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])

    # ---- Figure 2 ----
    nf4_plots = "\n".join(nf4_fig_series)
    bf16_plots = "\n".join(bf16_fig_series)
    bf16_wonm_r3_pct = float(bf16_llama_data["seq_wonm_v3"]["rounds"][2]["eval_humaneval_164"]["pct"])
    bf16_base_he_pct = float(bf16_llama_base["eval_humaneval_164"]["pct"])
    nf4_wonm_r3_mean = statistics.mean(nf4_wonm_he_pcts)

    fig2 = (
        "\\begin{figure*}[t]\n"
        "\\centering\n"
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[\n"
        "    name=leftpanel,\n"
        "    width=0.46\\textwidth,\n"
        "    height=5.2cm,\n"
        "    title={\\footnotesize NF4 3-Seed Mean $\\pm 1$ SD (seeds 42--44)},\n"
        "    xlabel={Sequential Round ($30$ steps/round)},\n"
        "    xlabel style={font=\\footnotesize},\n"
        "    ylabel={HumanEval-164 (\\%)},\n"
        "    ylabel style={font=\\footnotesize},\n"
        "    xtick={0,1,2,3},\n"
        "    xticklabels={$R_0$ Base, $R_1$ Go, $R_2$ C/C++, $R_3$ Py/JS},\n"
        "    x tick label style={font=\\scriptsize},\n"
        "    enlarge x limits=0.14,\n"
        "    ymin=45, ymax=71,\n"
        "    ymajorgrids=true,\n"
        "    grid style=dashed,\n"
        "    legend to name=seq3sharedlegend,\n"
        "    legend style={legend columns=4, font=\\scriptsize, /tikz/every even column/.append style={column sep=6pt}},\n"
        "]\n"
        f"{nf4_plots}\n"
        "\\end{axis}\n"
        "\\begin{axis}[\n"
        "    at={(leftpanel.east)},\n"
        "    anchor=west,\n"
        "    xshift=0.95cm,\n"
        "    width=0.46\\textwidth,\n"
        "    height=5.2cm,\n"
        "    title={\\footnotesize Pure BF16 (single run, Colab L4, seed~42)},\n"
        "    xlabel={Sequential Round ($30$ steps/round)},\n"
        "    xlabel style={font=\\footnotesize},\n"
        "    xtick={0,1,2,3},\n"
        "    xticklabels={$R_0$ Base, $R_1$ Go, $R_2$ C/C++, $R_3$ Py/JS},\n"
        "    x tick label style={font=\\scriptsize},\n"
        "    enlarge x limits=0.14,\n"
        "    ymin=45, ymax=71,\n"
        "    ymajorgrids=true,\n"
        "    grid style=dashed,\n"
        "]\n"
        f"{bf16_plots}\n"
        "\\end{axis}\n"
        "\\end{tikzpicture}\\\\[4pt]\n"
        "\\pgfplotslegendfromname{seq3sharedlegend}\n"
        f"\\caption{{Three-round sequential continual-learning HumanEval-164 trajectories ($90$ cumulative steps, "
        f"y-axis $45$--$71\\%$) on \\texttt{{DeepSeek-R1-Distill-Llama-8B}}. "
        f"Left: NF4 three-seed mean with $\\pm 1$ SD error bars across seeds $\\{{42,43,44\\}}$ (slightly offset horizontally for legibility). "
        f"Right: pure BF16 single run (Colab L4, seed~42). "
        f"Relative to the separate single-round untrained base references ($R_0$), {TEX_WONM} moves from "
        f"${nf4_base_he_pct:.2f}\\% \\to {nf4_wonm_r3_mean:.2f}\\%$ (NF4 mean) "
        f"and ${bf16_base_he_pct:.2f}\\% \\to {bf16_wonm_r3_pct:.2f}\\%$ (BF16 seed~42), showing stronger relative retention than "
        f"the trained comparators rather than full recovery to base.}}\n"
        "\\label{fig:seq3-trajectory}\n"
        "\\end{figure*}"
    )

    four_run_dirs = list(nf4_data["seq_wonm_v3"]) + [bf16_llama_data["seq_wonm_v3"]]
    four_run_stats: Dict[str, Any] = {}
    for arm_k in ("seq_naive", "seq_ortho_only", "seq_ewc_strong"):
        a_recs = list(nf4_data[arm_k]) + [bf16_llama_data[arm_k]]
        w_sets = [_extract_passed_he_set({"eval_humaneval_164": r["rounds"][2]["eval_humaneval_164"]}) for r in four_run_dirs]
        a_sets = [_extract_passed_he_set({"eval_humaneval_164": r["rounds"][2]["eval_humaneval_164"]}) for r in a_recs]
        b = sum(len(ws - as_) for ws, as_ in zip(w_sets, a_sets))
        c = sum(len(as_ - ws) for ws, as_ in zip(w_sets, a_sets))
        diffs = [sum((1 if t in ws else 0) - (1 if t in as_ else 0) for ws, as_ in zip(w_sets, a_sets)) for t in all_ids]
        four_run_stats[arm_k] = {
            "b": b,
            "c": c,
            "task_signed_rank_p": exact_wilcoxon_signed_rank_dp(diffs),
            "pooled_mcnemar_p": exact_mcnemar_p(b, c),
        }

    return (
        ["\n".join(t_nf4), "\n".join(t_bf16), "\n".join(t_sub)],
        fig2,
        errors,
        {
            "max_merged_ortho_err": max_ortho_5,
            "max_prev_inclusion_err": max_incl_5,
            "four_run_llama_stats": four_run_stats,
        },
    )


def generate_bf16_scaling_table(
    bf16_dir: Optional[pathlib.Path],
    bf16_llama_loaded: Optional[Dict[str, Dict[str, Any]]],
    spark_35b: Optional[Dict[str, Any]],
) -> Tuple[str, List[str]]:
    """Build pure-BF16 scaling table with readable font size and derived 35B gate/p-value."""
    errors: List[str] = []
    rows: List[str] = []

    if bf16_llama_loaded is None:
        errors.append("Missing Colab L4 BF16 R1-Llama-8B receipts for scaling table")
    else:
        r0 = bf16_llama_loaded["arm0_base"]
        r4a = bf16_llama_loaded["arm4a_naive"]
        r4c = bf16_llama_loaded["arm4c_shrink_clamp"]
        r4d = bf16_llama_loaded["arm4d_wonm_unclamped"]
        r4e = bf16_llama_loaded["arm4e_wonm_clamped"]
        d_he = float(r4d["eval_humaneval_164"]["pct"]) - float(r4a["eval_humaneval_164"]["pct"])
        d_gsm = float(r4d["eval_gsm8k_100"]["pct"]) - float(r4a["eval_gsm8k_100"]["pct"])
        s4d, s4a = _extract_passed_he_set(r4d), _extract_passed_he_set(r4a)
        p_val = exact_mcnemar_p(len(s4d - s4a), len(s4a - s4d))
        raw_res = _extract_raw_leak(r4d)
        scale_res = _extract_scale_norm_leak(r4d)
        arms_note = (
            f"0:{r0['eval_humaneval_164']['passed']}, a:{r4a['eval_humaneval_164']['passed']}, "
            f"c:{r4c['eval_humaneval_164']['passed']}, d:{r4d['eval_humaneval_164']['passed']}, "
            f"e:{r4e['eval_humaneval_164']['passed']}"
        )
        rows.append(
            f"R1-Llama-8B (40 st.) & \\texttt{{4d vs 4a}} & "
            f"{fmt_signed(d_he, 2, PP_UNIT)} ({fmt_p(p_val)}) & "
            f"{fmt_signed(d_gsm, 1, PP_UNIT)} & {fmt_leak(raw_res)} & {fmt_leak(scale_res)} & {arms_note} \\\\"
        )

    q14_objs: Dict[str, Dict[str, Any]] = {}
    if bf16_dir is None or not bf16_dir.is_dir():
        errors.append("Missing Spark BF16 dense directory")
    else:
        for slug, label_txt in (
            ("qwen3_8b_bf16", "Qwen3-8B (40 st.)"),
            ("qwen3_14b_bf16", "Qwen3-14B (40 st.)"),
        ):
            sdir = bf16_dir / slug / "seed42"
            arm_objs: Dict[str, Dict[str, Any]] = {}
            missing_arms = []
            for arm_name in BF16_DENSE_REQUIRED_ARMS:
                rp = sdir / f"{arm_name}_receipt.json"
                if not rp.is_file():
                    missing_arms.append(arm_name)
                else:
                    arm_objs[arm_name] = load_json(rp)
            if missing_arms:
                errors.append(f"Missing required BF16 dense arms in {sdir}: {missing_arms}")
                continue
            if slug == "qwen3_14b_bf16":
                q14_objs = arm_objs
            r0 = arm_objs["arm0_base"]
            r4a = arm_objs["arm4a_stress_naive_hlr"]
            r4c = arm_objs["arm4c_naive_scale085"]
            r4d = arm_objs["arm4d_wonm_v3_scale100"]
            r4e = arm_objs["arm4e_wonm_v3_scale100_clamped"]
            d_he = float(r4d["eval_humaneval_164"]["pct"]) - float(r4a["eval_humaneval_164"]["pct"])
            d_gsm = float(r4d["eval_gsm8k_100"]["pct"]) - float(r4a["eval_gsm8k_100"]["pct"])
            s4d, s4a = _extract_passed_he_set(r4d), _extract_passed_he_set(r4a)
            p_val = exact_mcnemar_p(len(s4d - s4a), len(s4a - s4d))
            raw_res = _extract_raw_leak(r4d)
            scale_res = _extract_scale_norm_leak(r4d)
            arms_note = (
                f"0:{r0['eval_humaneval_164']['passed']}, a:{r4a['eval_humaneval_164']['passed']}, "
                f"c:{r4c['eval_humaneval_164']['passed']}, d:{r4d['eval_humaneval_164']['passed']}, "
                f"e:{r4e['eval_humaneval_164']['passed']}"
            )
            rows.append(
                f"{label_txt} & \\texttt{{4d vs 4a}} & "
                f"{fmt_signed(d_he, 2, PP_UNIT)} ({fmt_p(p_val)}) & "
                f"{fmt_signed(d_gsm, 1, PP_UNIT)} & {fmt_leak(raw_res)} & {fmt_leak(scale_res)} & {arms_note} \\\\"
            )

    if spark_35b is None:
        errors.append("Missing validated 35B MoE+GDN control records")
    else:
        w_ret = spark_35b["wonm_gate"]
        n_ret = spark_35b["naive_gate"]
        w_he = float(w_ret["humaneval_pct"])
        n_he = float(n_ret["humaneval_pct"])
        w_he_p = int(w_ret["humaneval_passed"])
        n_he_p = int(n_ret["humaneval_passed"])
        w_gsm = float(w_ret["gsm8k_pct"])
        n_gsm = float(n_ret["gsm8k_pct"])
        d_he = w_he - n_he
        d_gsm = w_gsm - n_gsm

        # Derive gate outcome and McNemar p from counts (never hardcoded!)
        w_pass = bool(spark_35b["derived_wonm_gate_passed"])
        n_pass = bool(spark_35b["derived_naive_gate_passed"])
        gate_label = f"{'Pass' if w_pass else 'Fail'} vs {'Pass' if n_pass else 'Fail'}"
        net_diff = abs(w_he_p - n_he_p)
        if net_diff == 1:
            p35_str = f"{exact_mcnemar_p(1, 0):.4f}*"
        elif net_diff == 0:
            p35_str = f"{exact_mcnemar_p(0, 0):.4f}*"
        else:
            p35_str = "n/a*"

        rows.append(
            f"Qwen4-35B-A3B (76 st.) & {TEX_WONM} vs Naive & "
            f"{fmt_signed(d_he, 2, PP_UNIT)} ({p35_str}) & "
            f"{fmt_signed(d_gsm, 1, PP_UNIT)} & "
            f"{fmt_leak(spark_35b['raw_disp_residual'])} & "
            f"{fmt_leak(spark_35b['scale_norm_residual'])} & {gate_label} ({w_he_p} vs {n_he_p}) \\\\"
        )

    if errors:
        return "", errors

    pre_cast_s = fmt_leak(spark_35b["pre_cast_residual"]) if spark_35b else "--"
    q14_4c_he = int(q14_objs["arm4c_naive_scale085"]["eval_humaneval_164"]["passed"])
    q14_4d_he = int(q14_objs["arm4d_wonm_v3_scale100"]["eval_humaneval_164"]["passed"])
    q14_4d_oss = float(q14_objs["arm4d_wonm_v3_scale100"]["eval_heldout_oss_53"]["micro_nll"])
    q14_4d_acc = float(q14_objs["arm4d_wonm_v3_scale100"]["eval_heldout_oss_53"]["micro_top1_acc_pct"])
    b35_he = int(spark_35b["wonm_gate"]["baseline_humaneval_passed"])
    b35_gsm = int(spark_35b["wonm_gate"]["baseline_gsm8k_passed"])
    w35_he = int(spark_35b["wonm_gate"]["humaneval_passed"])
    n35_he = int(spark_35b["naive_gate"]["humaneval_passed"])
    l35_rows = int(spark_35b["wonm_gate"].get("ledger_rows", 0))
    net_items_35 = abs(w35_he - n35_he)
    p35_caption_clause = (
        f"forces any paired binary table's discordant counts to differ by ${net_items_35}$, "
        f"giving exact two-sided McNemar $p={p35_str.rstrip('*')}$"
        if net_items_35 <= 1
        else "cannot yield an exact paired McNemar $p$-value without item-level ledgers"
    )
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        (
            "\\caption{Pure-BF16 scaling validation with native \\texttt{torch.optim.AdamW} across dense $8\\text{B}$/$14\\text{B}$ "
            "models (\\texttt{R1-Llama-8B} on Colab L4; \\texttt{Qwen3-8B/14B} and \\texttt{Qwen/Qwen4-35B-A3B} on DGX Spark GB10; "
            "dense arms abbreviated \\texttt{0/a/c/d/e} for Base/\\texttt{4a}/\\texttt{4c}/\\texttt{4d}/\\texttt{4e}, seed~42). "
            "Raw displacement residual uses denominator $\\|\\theta-\\theta_0\\|_F$ across every row; "
            "scale-normalized residual uses denominator $\\max(\\|\\theta-\\theta_0\\|_F, \\|\\theta_0\\|_F)$ "
            f"(on 35B, pre-cast residual before float32 storage is {pre_cast_s}). "
            f"At 14B, \\texttt{{4c}} leads HumanEval (${q14_4c_he}/164$ vs ${q14_4d_he}/164$ for \\texttt{{4d}}) while "
            f"\\texttt{{4d}} attains the lowest OSS-53 Micro NLL (${q14_4d_oss:.4f}$) and highest diff-token accuracy "
            f"(${q14_4d_acc:.2f}\\%$); this demonstrates feasibility at scale rather than statistical superiority. "
            f"*On 35B (Dec~7 candidate, base ${b35_he}/164$ HE, ${b35_gsm}/100$ GSM, eval seed~42), the ${net_items_35}$-item net "
            f"difference (${w35_he}$ vs ${n35_he}/164$) {p35_caption_clause}; this is a binary $\\le 1.0$\\,pp Docker gate outcome "
            f"(aggregate-only reports, ${l35_rows}$ ledger rows), not statistical evidence of superiority.}}"
        ),
        "\\label{tab:bf16-scaling}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Model (BF16, Steps) & Contrast & $\\Delta$ HE ($p$) & $\\Delta$ GSM & Raw Res. & Scale Res. & Arms (/164) / Gate \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table*}",
    ]
    return "\n".join(lines), errors


def generate_component_dot_figure(
    nf4_loaded: Dict[str, Dict[str, Any]],
    bf16_loaded: Dict[str, Dict[str, Any]],
) -> str:
    nf4_order = [
        ("arm4g_ortho_proj_only", "Pure Ortho (4g)"),
        ("arm4a_naive", "Naive (4a)"),
        ("arm4c_shrink_clamp", "Shrink 0.85 (4c)"),
        ("arm4h_kl_reg", "Fwd-KL (4h)"),
        ("arm4e_wonm_clamped", "WONM Clamp 1.0 (4e)"),
        ("arm4f_ewc_matched", "Diag. Imp. 1x (4f)"),
        ("arm4b_wonm_clamped", "WONM 0.85+C (4b)"),
        ("arm4i_ewc_strong", "Diag. Imp. 10x (4i)"),
        ("arm4d_wonm_unclamped", "WONM Unclamp (4d)"),
    ]
    bf16_order = [
        ("arm4g_ortho_proj_only", "Pure Ortho (4g)"),
        ("arm4a_naive", "Naive (4a)"),
        ("arm4c_shrink_clamp", "Shrink 0.85 (4c)"),
        ("arm4f_ewc_matched", "Diag. Imp. 1x (4f)"),
        ("arm4h_kl_reg", "Fwd-KL (4h)"),
        ("arm4e_wonm_clamped", "WONM Clamp 1.0 (4e)"),
        ("arm4d_wonm_unclamped", "WONM Unclamp (4d)"),
        ("arm4i_ewc_strong", "Diag. Imp. 10x (4i)"),
    ]

    nf4_base_he = float(nf4_loaded["arm0_base"]["eval_humaneval_164"]["pct"])
    nf4_base_gsm = float(nf4_loaded["arm0_base"]["eval_gsm8k_100"]["pct"])
    bf16_base_he = float(bf16_loaded["arm0_base"]["eval_humaneval_164"]["pct"])
    bf16_base_gsm = float(bf16_loaded["arm0_base"]["eval_gsm8k_100"]["pct"])
    nf4_gap_4d_4g = float(nf4_loaded["arm4d_wonm_unclamped"]["eval_humaneval_164"]["pct"]) - float(
        nf4_loaded["arm4g_ortho_proj_only"]["eval_humaneval_164"]["pct"]
    )
    bf16_gap_4d_4g = float(bf16_loaded["arm4d_wonm_unclamped"]["eval_humaneval_164"]["pct"]) - float(
        bf16_loaded["arm4g_ortho_proj_only"]["eval_humaneval_164"]["pct"]
    )

    nf4_he_pts = " ".join(
        f"({float(nf4_loaded[k]['eval_humaneval_164']['pct']):.2f},{idx})"
        for idx, (k, _) in enumerate(nf4_order)
    )
    nf4_gsm_pts = " ".join(
        f"({float(nf4_loaded[k]['eval_gsm8k_100']['pct']):.2f},{idx})"
        for idx, (k, _) in enumerate(nf4_order)
    )
    nf4_yticks = ",".join(str(i) for i in range(len(nf4_order)))
    nf4_ylabels = ",".join(lbl for _, lbl in nf4_order)

    bf16_he_pts = " ".join(
        f"({float(bf16_loaded[k]['eval_humaneval_164']['pct']):.2f},{idx})"
        for idx, (k, _) in enumerate(bf16_order)
    )
    bf16_gsm_pts = " ".join(
        f"({float(bf16_loaded[k]['eval_gsm8k_100']['pct']):.2f},{idx})"
        for idx, (k, _) in enumerate(bf16_order)
    )
    bf16_yticks = ",".join(str(i) for i in range(len(bf16_order)))
    bf16_ylabels = ",".join(lbl for _, lbl in bf16_order)

    return (
        "\\begin{figure*}[t]\n"
        "\\centering\n"
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[\n"
        "    name=compnf4,\n"
        "    width=0.38\\textwidth,\n"
        "    height=5.9cm,\n"
        "    title={\\footnotesize NF4 (9 trained arms, seed~42)},\n"
        "    xlabel={Accuracy (\\%)},\n"
        "    xlabel style={font=\\footnotesize},\n"
        "    xmin=45, xmax=88,\n"
        f"    ytick={{{nf4_yticks}}},\n"
        f"    yticklabels={{{nf4_ylabels}}},\n"
        "    yticklabel pos=left,\n"
        "    y tick label style={font=\\scriptsize},\n"
        "    xmajorgrids=true,\n"
        "    ymajorgrids=true,\n"
        "    grid style=dashed,\n"
        "    enlarge y limits=0.09,\n"
        "    legend to name=compsharedlegend,\n"
        "    legend style={legend columns=4, font=\\scriptsize, /tikz/every even column/.append style={column sep=6pt}},\n"
        "]\n"
        f"\\addplot[only marks, mark=*, mark size=2.6pt, color=blue!75!black] coordinates {{{nf4_he_pts}}};\n"
        "\\addlegendentry{HumanEval-164 (\\%)}\n"
        f"\\addplot[only marks, mark=square*, mark size=2.4pt, color=teal!70!black] coordinates {{{nf4_gsm_pts}}};\n"
        "\\addlegendentry{GSM8K-100 (\\%)}\n"
        f"\\addplot[color=blue!75!black, dashed, line width=0.9pt] coordinates {{({nf4_base_he:.2f},-0.6) ({nf4_base_he:.2f},{len(nf4_order)-0.4:.1f})}};\n"
        "\\addlegendentry{Base HE}\n"
        f"\\addplot[color=teal!70!black, dotted, line width=1.0pt] coordinates {{({nf4_base_gsm:.2f},-0.6) ({nf4_base_gsm:.2f},{len(nf4_order)-0.4:.1f})}};\n"
        "\\addlegendentry{Base GSM}\n"
        "\\end{axis}\n"
        "\\begin{axis}[\n"
        "    at={(compnf4.east)},\n"
        "    anchor=west,\n"
        "    xshift=0.65cm,\n"
        "    width=0.38\\textwidth,\n"
        "    height=5.9cm,\n"
        "    title={\\footnotesize Pure BF16 (8 trained arms, L4, seed~42)},\n"
        "    xlabel={Accuracy (\\%)},\n"
        "    xlabel style={font=\\footnotesize},\n"
        "    xmin=45, xmax=88,\n"
        f"    ytick={{{bf16_yticks}}},\n"
        f"    yticklabels={{{bf16_ylabels}}},\n"
        "    yticklabel pos=right,\n"
        "    y tick label style={font=\\scriptsize},\n"
        "    xmajorgrids=true,\n"
        "    ymajorgrids=true,\n"
        "    grid style=dashed,\n"
        "    enlarge y limits=0.10,\n"
        "]\n"
        f"\\addplot[only marks, mark=*, mark size=2.6pt, color=blue!75!black] coordinates {{{bf16_he_pts}}};\n"
        f"\\addplot[only marks, mark=square*, mark size=2.4pt, color=teal!70!black] coordinates {{{bf16_gsm_pts}}};\n"
        f"\\addplot[color=blue!75!black, dashed, line width=0.9pt] coordinates {{({bf16_base_he:.2f},-0.6) ({bf16_base_he:.2f},{len(bf16_order)-0.4:.1f})}};\n"
        f"\\addplot[color=teal!70!black, dotted, line width=1.0pt] coordinates {{({bf16_base_gsm:.2f},-0.6) ({bf16_base_gsm:.2f},{len(bf16_order)-0.4:.1f})}};\n"
        "\\end{axis}\n"
        "\\end{tikzpicture}\\\\[4pt]\n"
        "\\pgfplotslegendfromname{compsharedlegend}\n"
        "\\caption{Component unbundling dot plot on \\texttt{DeepSeek-R1-Distill-Llama-8B} (seed~42, x-axis $45$--$88\\%$), "
        "including all evaluated trained arms (both unclamped \\texttt{4d} and clamped \\texttt{4e}; "
        "\\texttt{4b} was run on NF4 only). Vertical dashed/dotted lines mark untrained base HumanEval-164 and GSM8K-100 "
        f"(NF4: ${nf4_base_he:.2f}\\%$ / ${nf4_base_gsm:.1f}\\%$; BF16: ${bf16_base_he:.2f}\\%$ / ${bf16_base_gsm:.1f}\\%$). "
        "In both precisions, internal projection-only (\\texttt{4g}) drops sharply below base despite $10^{-8}$ factor residual, "
        f"whereas pairing projection with diagonal importance regularization (\\texttt{{4d}}) recovers ${fmt_signed(nf4_gap_4d_4g, 2)}$\\,pp "
        f"(NF4) and ${fmt_signed(bf16_gap_4d_4g, 2)}$\\,pp (BF16) over \\texttt{{4g}}. Note that on BF16, \\texttt{{4a/4c/4d/4e/4g}} used \\texttt{{torch.optim.AdamW}} "
        "while \\texttt{4f/4h/4i} used \\texttt{PagedAdamW8bit}.}\n"
        "\\label{fig:component-comparison}\n"
        "\\end{figure*}"
    )


def build_105_measurement_inventory(
    paths: LayoutPaths,
    causal: Dict[str, Any],
    bf16_dir: Optional[pathlib.Path],
    bf16_llama8b_dir: Optional[pathlib.Path],
    seq3_nf4_dirs: Sequence[pathlib.Path],
    seq3_qwen4b_dir: Optional[pathlib.Path],
    spark_35b: Optional[Dict[str, Any]],
    sanitization_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], List[str]]:
    """Enumerate, SHA-256 hash, and strictly validate ALL 105 distinct measurement slots."""
    errors: List[str] = []
    entries: List[Dict[str, Any]] = []
    family_counts: Dict[str, int] = {}

    def _add_slot(
        p: pathlib.Path,
        *,
        family: str,
        suite: str,
        expected_model_id: str,
        expected_quant: str,
        expected_seed: int,
        expected_arm: str,
        expected_base_revision: Optional[str],
        expected_eval_retention_sha256: Optional[str],
        require_case_digests: bool,
        kind: str,
    ) -> None:
        if not p.is_file():
            errors.append(f"Missing measurement receipt [{family}]: {p}")
            return
        rec, slot_errs = _extract_and_validate_slot(
            p,
            paths.root,
            family=family,
            suite=suite,
            expected_model_id=expected_model_id,
            expected_quant=expected_quant,
            expected_seed=expected_seed,
            expected_arm=expected_arm,
            expected_base_revision=expected_base_revision,
            expected_eval_retention_sha256=expected_eval_retention_sha256,
            require_case_digests=require_case_digests,
            kind=kind,
            sanitization_map=sanitization_map,
        )
        errors.extend(slot_errs)
        entries.append(rec)
        family_counts[family] = family_counts.get(family, 0) + 1

    # Families 1, 2, 3: 48 core records strictly from Audit.provenance_audit[]
    pa = causal.get("provenance_audit") or []
    if len(pa) != 48:
        errors.append(f"Expected 48 provenance_audit entries in analysis_causal_multiseed.json, found {len(pa)}")
    for item in pa:
        rel_str = str(item["rel_path"])
        rel_p = pathlib.Path(rel_str)
        top = rel_p.parts[0]
        if top == "results_causal_disentanglement":
            fam = "causal_disentanglement"
            suite = "causal_2x2"
        elif top == "results_multiseed":
            fam = "multiseed_replication"
            suite = "multiseed_3seeds"
        else:
            fam = "core_model_dirs"
            suite = "core_baseline_and_std"

        exp_mid = str(item["model_id"])
        exp_quant = str(item["quantization"])
        exp_seed = int(item["seed"])
        exp_arm = rel_p.stem.replace("_receipt", "")
        is_legacy_null = rel_str in LEGACY_NULL_PROVENANCE_SUBPATHS
        exp_rev = None if is_legacy_null else MODEL_BASE_REVISIONS[exp_mid]
        exp_scorer = None if is_legacy_null else EVAL_RETENTION_SHA_LEGACY_LOCAL

        _add_slot(
            paths.ablation_root / rel_p,
            family=fam,
            suite=suite,
            expected_model_id=exp_mid,
            expected_quant=exp_quant,
            expected_seed=exp_seed,
            expected_arm=exp_arm,
            expected_base_revision=exp_rev,
            expected_eval_retention_sha256=exp_scorer,
            require_case_digests=True,
            kind="single_round",
        )

    # Family 4: 16 component baseline receipts (4 models x 4 arms, seed 42)
    for mslug in ("deepseek_r1_7b_nf4", "deepseek_r1_llama_8b_nf4", "qwen3_4b_bf16", "qwen3_8b_nf4"):
        exp_mid, exp_quant = SLUG_TO_MODEL_QUANT[mslug]
        for arm in COMPONENT_BASELINE_ARMS:
            _add_slot(
                paths.ablation_root / "results_component_baselines" / mslug / f"{arm}_receipt.json",
                family="component_baselines",
                suite="component_unbundling",
                expected_model_id=exp_mid,
                expected_quant=exp_quant,
                expected_seed=42,
                expected_arm=arm,
                expected_base_revision=MODEL_BASE_REVISIONS[exp_mid],
                expected_eval_retention_sha256=EVAL_RETENTION_SHA_LEGACY_LOCAL,
                require_case_digests=True,
                kind="single_round",
            )

    # Family 5: 16 sequential 3-round receipts in Q (3 NF4 seeds + Qwen3-4B BF16, 4 arms each)
    for d, exp_seed in zip(seq3_nf4_dirs, (42, 43, 44)):
        for arm in SEQ3_REQUIRED_ARMS:
            _add_slot(
                d / f"{arm}_receipt.json",
                family="seq3_local_q",
                suite="sequential_3round",
                expected_model_id="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                expected_quant="nf4",
                expected_seed=exp_seed,
                expected_arm=arm,
                expected_base_revision=MODEL_BASE_REVISIONS["deepseek-ai/DeepSeek-R1-Distill-Llama-8B"],
                expected_eval_retention_sha256=EVAL_RETENTION_SHA_LEGACY_LOCAL,
                require_case_digests=False,
                kind="seq3",
            )
    if seq3_qwen4b_dir is None:
        errors.append("Missing seq3 Qwen3-4B BF16 directory")
    else:
        for arm in SEQ3_REQUIRED_ARMS:
            _add_slot(
                seq3_qwen4b_dir / f"{arm}_receipt.json",
                family="seq3_local_q",
                suite="sequential_3round",
                expected_model_id="Qwen/Qwen3-4B",
                expected_quant="bf16",
                expected_seed=42,
                expected_arm=arm,
                expected_base_revision=MODEL_BASE_REVISIONS["Qwen/Qwen3-4B"],
                expected_eval_retention_sha256=EVAL_RETENTION_SHA_LEGACY_LOCAL,
                require_case_digests=False,
                kind="seq3",
            )

    # Family 6: 13 Colab L4 BF16 R1-Llama-8B receipts (5 causal + 4 p6 + 4 seq3)
    l4_mid = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
    l4_rev = MODEL_BASE_REVISIONS[l4_mid]
    if bf16_llama8b_dir is None:
        errors.append("Missing Colab L4 BF16 R1-Llama-8B directory")
    else:
        for arm in L4_BF16_CAUSAL_ARMS:
            sub = f"results_colab_L4_bf16_llama8b_s42/causal/{arm}_receipt.json"
            _add_slot(
                bf16_llama8b_dir / "causal" / f"{arm}_receipt.json",
                family="colab_l4_bf16_llama8b",
                suite="bf16_single_round",
                expected_model_id=l4_mid,
                expected_quant="bf16",
                expected_seed=42,
                expected_arm=arm,
                expected_base_revision=l4_rev,
                expected_eval_retention_sha256=None if sub in L4_NULL_SCORER_SUBPATHS else EVAL_RETENTION_SHA_SHIPPED,
                require_case_digests=True,
                kind="single_round",
            )
        for arm in COMPONENT_BASELINE_ARMS:
            sub = f"results_colab_L4_bf16_llama8b_s42/p6/{arm}_receipt.json"
            _add_slot(
                bf16_llama8b_dir / "p6" / f"{arm}_receipt.json",
                family="colab_l4_bf16_llama8b",
                suite="bf16_component_unbundling",
                expected_model_id=l4_mid,
                expected_quant="bf16",
                expected_seed=42,
                expected_arm=arm,
                expected_base_revision=l4_rev,
                expected_eval_retention_sha256=None if sub in L4_NULL_SCORER_SUBPATHS else EVAL_RETENTION_SHA_SHIPPED,
                require_case_digests=True,
                kind="single_round",
            )
        for arm in SEQ3_REQUIRED_ARMS:
            _add_slot(
                bf16_llama8b_dir / "seq3" / f"{arm}_receipt.json",
                family="colab_l4_bf16_llama8b",
                suite="bf16_sequential_3round",
                expected_model_id=l4_mid,
                expected_quant="bf16",
                expected_seed=42,
                expected_arm=arm,
                expected_base_revision=l4_rev,
                expected_eval_retention_sha256=EVAL_RETENTION_SHA_SHIPPED,
                require_case_digests=False,
                kind="seq3",
            )

    # Family 7: 10 Spark BF16 dense receipts (Qwen3-8B & Qwen3-14B, all 5 arms each)
    if bf16_dir is None:
        errors.append("Missing Spark BF16 dense directory")
    else:
        for slug in ("qwen3_8b_bf16", "qwen3_14b_bf16"):
            exp_mid, exp_quant = SLUG_TO_MODEL_QUANT[slug]
            for arm in BF16_DENSE_REQUIRED_ARMS:
                _add_slot(
                    bf16_dir / slug / "seed42" / f"{arm}_receipt.json",
                    family="spark_bf16_dense",
                    suite="bf16_dense_scaling",
                    expected_model_id=exp_mid,
                    expected_quant=exp_quant,
                    expected_seed=42,
                    expected_arm=arm,
                    expected_base_revision=MODEL_BASE_REVISIONS[exp_mid],
                    expected_eval_retention_sha256=EVAL_RETENTION_SHA_SHIPPED,
                    require_case_digests=True,
                    kind="single_round",
                )

    # Family 8: 2 measured 35B retention gate reports (WONM + Naive)
    if spark_35b is None:
        errors.append("Missing validated 35B measured retention gates")
    else:
        _add_slot(
            spark_35b["wonm_gate_path"],
            family="spark_35b_measured_gates",
            suite="bf16_35b_control",
            expected_model_id="Qwen/Qwen4-35B-A3B",
            expected_quant="bf16",
            expected_seed=42,
            expected_arm="wonm_v3_iter1",
            expected_base_revision=MODEL_BASE_REVISIONS["Qwen/Qwen4-35B-A3B"],
            expected_eval_retention_sha256=EXPECTED_35B_SCORER_SHA256,
            require_case_digests=True,
            kind="gate_35b",
        )
        _add_slot(
            spark_35b["naive_gate_path"],
            family="spark_35b_measured_gates",
            suite="bf16_35b_control",
            expected_model_id="Qwen/Qwen4-35B-A3B",
            expected_quant="bf16",
            expected_seed=42,
            expected_arm="naive_control_iter1",
            expected_base_revision=MODEL_BASE_REVISIONS["Qwen/Qwen4-35B-A3B"],
            expected_eval_retention_sha256=EXPECTED_35B_SCORER_SHA256,
            require_case_digests=True,
            kind="gate_35b",
        )

    distinct_hashes = {e["sha256"] for e in entries}
    distinct_paths = {e["rel_path"] for e in entries}
    if len(entries) != 105:
        errors.append(f"Expected exactly 105 measurement receipts, collected {len(entries)}")
    if len(distinct_hashes) != len(entries):
        errors.append(
            f"Duplicate SHA-256 detected across measurements: {len(distinct_hashes)} distinct vs {len(entries)} total"
        )
    if len(distinct_paths) != len(entries):
        errors.append(f"Duplicate relative path detected across measurements: {len(distinct_paths)} vs {len(entries)}")

    entries.sort(key=lambda e: e["rel_path"])
    return entries, family_counts, errors


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build receipt-bound LaTeX tables, figures, and fail-closed 105-receipt manifest for Paper 1 (WONM v3)."
    )
    ap.add_argument(
        "--bundle-root",
        type=pathlib.Path,
        default=None,
        help="Optional explicit repo root or extracted Zenodo release bundle root (auto-detected if omitted).",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory for generated TeX and manifest (defaults to script directory).",
    )
    ap.add_argument("--bf16-dir", type=pathlib.Path, default=None)
    ap.add_argument("--spark-35b-wonm-dir", type=pathlib.Path, default=None)
    ap.add_argument("--spark-35b-naive-dir", type=pathlib.Path, default=None)
    ap.add_argument("--seq3-seed-dirs", type=pathlib.Path, nargs="+", default=None)
    ap.add_argument("--seq3-bf16-dir", type=pathlib.Path, default=None)
    ap.add_argument("--bf16-llama8b-dir", type=pathlib.Path, default=None)
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if release_complete is False or any validation error occurs.",
    )
    ap.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Omit wall-clock generated_at_utc for deterministic byte comparison.",
    )
    args = ap.parse_args()

    paths = LayoutPaths.auto_detect(args.bundle_root)
    out_dir = (args.out_dir or SCRIPT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bf16_dir = args.bf16_dir or paths.bf16_dir
    spark_wonm_dir = args.spark_35b_wonm_dir or paths.spark_35b_wonm_dir
    spark_naive_dir = args.spark_35b_naive_dir or paths.spark_35b_naive_dir
    seq3_seed_dirs = list(args.seq3_seed_dirs) if args.seq3_seed_dirs else list(paths.seq3_nf4_seed_dirs)
    seq3_bf16_dir = args.seq3_bf16_dir or paths.seq3_qwen4b_dir
    bf16_llama8b_dir = args.bf16_llama8b_dir or paths.bf16_llama8b_dir

    validation_errors: List[str] = []

    sanitization_map: Optional[Dict[str, Dict[str, Any]]] = None
    if paths.mode == "bundle":
        if paths.sanitization_map_path.is_file():
            smap_obj = load_json(paths.sanitization_map_path)
            smap_files = smap_obj.get("files") if isinstance(smap_obj, dict) else None
            if not isinstance(smap_files, dict):
                validation_errors.append(
                    f"Malformed sanitization_digest_map.json (missing 'files' mapping): {paths.sanitization_map_path}"
                )
            else:
                sanitization_map = smap_files
                if len(sanitization_map) != 111:
                    validation_errors.append(
                        f"sanitization_digest_map.json must enumerate exactly 111 receipt/supporting JSON files, found {len(sanitization_map)}"
                    )
                for skey, sval in sorted(sanitization_map.items()):
                    if not isinstance(sval, dict):
                        validation_errors.append(f"sanitization_digest_map.json[{skey}]: entry must be a JSON object")
                        continue
                    for dfield in ("source_raw_sha256", "public_sanitized_sha256"):
                        dh = sval.get(dfield)
                        if not (isinstance(dh, str) and len(dh) == 64 and all(c in "0123456789abcdef" for c in dh)):
                            validation_errors.append(
                                f"sanitization_digest_map.json[{skey}]: invalid or null {dfield}={dh!r}"
                            )
        elif args.strict:
            validation_errors.append(
                f"Missing required sanitization_digest_map.json for strict public bundle build: {paths.sanitization_map_path}"
            )

    for req_p, desc in (
        (paths.causal_json, "analysis_causal_multiseed.json"),
        (paths.p6_json, "priority6_component_analysis.json"),
        (paths.p6b_json, "priority6b_qwen3_8b_analysis.json"),
        (paths.p6_meta_json, "priority6_4model_meta.json"),
        (paths.lean_summary, "lean/moonshot1_theory/VERIFICATION_SUMMARY.md"),
    ):
        if not req_p.is_file():
            validation_errors.append(f"Missing required supporting record ({desc}): {req_p}")

    lean_source_hashes: Dict[str, str] = {}
    for lrel in LEAN_SOURCE_REL_FILES:
        lp = paths.lean_dir / lrel
        if not lp.is_file():
            validation_errors.append(f"Missing Lean source file: {lp}")
        else:
            lean_source_hashes[lrel] = sha256_file(lp)

    if not paths.causal_json.is_file():
        raise SystemExit(f"Fatal: missing {paths.causal_json}")
    causal = load_json(paths.causal_json)

    # Validate 35B matched records (gates + both training summaries + derived gate checks)
    spark_35b, err_35b = _find_35b_files(spark_wonm_dir, spark_naive_dir)
    validation_errors.extend(err_35b)

    # Validate complete 105-measurement inventory (strict per-slot + per-item checks)
    measurements, family_counts, err_inv = build_105_measurement_inventory(
        paths,
        causal,
        bf16_dir=bf16_dir,
        bf16_llama8b_dir=bf16_llama8b_dir,
        seq3_nf4_dirs=seq3_seed_dirs,
        seq3_qwen4b_dir=seq3_bf16_dir,
        spark_35b=spark_35b,
        sanitization_map=sanitization_map,
    )
    validation_errors.extend(err_inv)

    # Cross-check analysis_causal_multiseed.json against underlying receipts
    validation_errors.extend(_cross_check_audit_summary(paths, causal))

    tables: List[str] = []
    figures: List[str] = []

    # 1. Three-seed replication table
    tables.append(generate_multiseed_table(causal))

    # 2. Component unbundling: R1-Llama-8B NF4 (10 arms including 4b and 4e)
    ab = paths.ablation_root
    nf4_llama_cdir = ab / "results_causal_disentanglement" / "deepseek_r1_llama_8b_nf4"
    nf4_llama_pdir = ab / "results_component_baselines" / "deepseek_r1_llama_8b_nf4"
    nf4_llama_specs = [
        ("arm0_base", "Untrained Base", nf4_llama_cdir / "arm0_base_receipt.json"),
        ("arm4a_naive", "Naive SFT+DPO (\\texttt{4a})", nf4_llama_cdir / "arm4a_stress_naive_hlr_receipt.json"),
        ("arm4c_shrink_clamp", "Shrink+Clamp $0.85$ (\\texttt{4c})", nf4_llama_cdir / "arm4c_naive_scale085_receipt.json"),
        ("arm4g_ortho_proj_only", "Internal Ortho Proj Only (\\texttt{4g})", nf4_llama_pdir / "arm4g_ortho_proj_only_receipt.json"),
        ("arm4h_kl_reg", "Teacher-Forced Fwd-KL ($\\beta=0.10$, \\texttt{4h})", nf4_llama_pdir / "arm4h_kl_reg_only_receipt.json"),
        ("arm4f_ewc_matched", "Diag. Importance ($1\\times$, \\texttt{4f})", nf4_llama_pdir / "arm4f_ewc_fisher_matched_receipt.json"),
        ("arm4i_ewc_strong", "Strong Diag. Importance ($10\\times$, \\texttt{4i})", nf4_llama_pdir / "arm4i_ewc_fisher_strong_receipt.json"),
        ("arm4b_wonm_clamped", f"{TEX_WONM} $0.85$+Clamp (\\texttt{{4b}})", nf4_llama_cdir / "arm4b_stress_wonm_v3_hlr_receipt.json"),
        ("arm4e_wonm_clamped", f"{TEX_WONM} Clamp $1.00$ (\\texttt{{4e}})", nf4_llama_cdir / "arm4e_wonm_v3_scale100_clamped_receipt.json"),
        ("arm4d_wonm_unclamped", f"{TEX_WONM} Unclamped $1.00$ (\\texttt{{4d}})", nf4_llama_cdir / "arm4d_wonm_v3_scale100_receipt.json"),
    ]
    nf4_loaded = None
    nf4_stats: Dict[str, Any] = {}
    if all(p.is_file() for _, _, p in nf4_llama_specs):
        r4d_n = load_json(nf4_llama_cdir / "arm4d_wonm_v3_scale100_receipt.json")
        r4e_n = load_json(nf4_llama_cdir / "arm4e_wonm_v3_scale100_clamped_receipt.json")
        nf4_b_sum = _extract_lora_b_sum(r4d_n)
        nf4_raw_l = _extract_raw_leak(r4d_n)
        t_llama_nf4, nf4_stats = _generate_single_model_component_table(
            title_model="\\texttt{deepseek-ai/\\allowbreak DeepSeek-R1-\\allowbreak Distill-\\allowbreak Llama-8B} (NF4, seed~42, \\texttt{PagedAdamW8bit}, $lr=2\\times 10^{-4}$, 40 steps)",
            label="tab:component-r1-llama-nf4",
            caption_extra=(
                f"Arms \\texttt{{4d}} and \\texttt{{4e}} share an identical seed-42 pre-consolidation state "
                f"($\\sum\\|B_\\ell\\|_F = {nf4_b_sum:.2f}$, max raw leak ${fmt_sci_inline(nf4_raw_l)}$), yet enabling "
                f"consolidation clamping (only nonzero-anchor LoRA-$A$ binds here) moves HumanEval "
                f"from ${int(r4d_n['eval_humaneval_164']['passed'])}$ to ${int(r4e_n['eval_humaneval_164']['passed'])}$ "
                f"and OSS-53 Micro NLL from ${float(r4d_n['eval_heldout_oss_53']['micro_nll']):.4f}$ to "
                f"${float(r4e_n['eval_heldout_oss_53']['micro_nll']):.4f}$."
            ),
            arm_specs=nf4_llama_specs,
            include_dpo=True,
        )
        tables.append(t_llama_nf4)
        nf4_loaded = nf4_stats["loaded"]
    else:
        validation_errors.append("Missing one or more R1-Llama-8B NF4 component receipts")

    # 3. Component unbundling: R1-Llama-8B Pure BF16 (9 arms, Colab L4)
    bf16_llama_cdir = bf16_llama8b_dir / "causal"
    bf16_llama_pdir = bf16_llama8b_dir / "p6"
    bf16_llama_specs = [
        ("arm0_base", "Untrained Base", bf16_llama_cdir / "arm0_base_receipt.json"),
        ("arm4a_naive", "Naive SFT+DPO (\\texttt{4a}, AdamW)", bf16_llama_cdir / "arm4a_stress_naive_hlr_receipt.json"),
        ("arm4c_shrink_clamp", "Shrink+Clamp $0.85$ (\\texttt{4c}, AdamW)", bf16_llama_cdir / "arm4c_naive_scale085_receipt.json"),
        ("arm4g_ortho_proj_only", "Internal Ortho Proj Only (\\texttt{4g}, AdamW)", bf16_llama_pdir / "arm4g_ortho_proj_only_receipt.json"),
        ("arm4h_kl_reg", "Teacher-Forced Fwd-KL (\\texttt{4h}, 8-bit)", bf16_llama_pdir / "arm4h_kl_reg_only_receipt.json"),
        ("arm4f_ewc_matched", "Diag. Importance ($1\\times$, \\texttt{4f}, 8-bit)", bf16_llama_pdir / "arm4f_ewc_fisher_matched_receipt.json"),
        ("arm4i_ewc_strong", "Strong Diag. Importance ($10\\times$, \\texttt{4i}, 8-bit)", bf16_llama_pdir / "arm4i_ewc_fisher_strong_receipt.json"),
        ("arm4e_wonm_clamped", f"{TEX_WONM} Clamp $1.00$ (\\texttt{{4e}}, AdamW)", bf16_llama_cdir / "arm4e_wonm_v3_scale100_clamped_receipt.json"),
        ("arm4d_wonm_unclamped", f"{TEX_WONM} Unclamped $1.00$ (\\texttt{{4d}}, AdamW)", bf16_llama_cdir / "arm4d_wonm_v3_scale100_receipt.json"),
    ]
    bf16_loaded = None
    bf16_stats: Dict[str, Any] = {}
    if all(p.is_file() for _, _, p in bf16_llama_specs):
        r4i_b = load_json(bf16_llama_pdir / "arm4i_ewc_fisher_strong_receipt.json")
        r4d_b = load_json(bf16_llama_cdir / "arm4d_wonm_v3_scale100_receipt.json")
        dpo_i_m, dpo_i_w = _extract_dpo_pair(r4i_b)
        t_llama_bf16, bf16_stats = _generate_single_model_component_table(
            title_model="\\texttt{deepseek-ai/\\allowbreak DeepSeek-R1-\\allowbreak Distill-\\allowbreak Llama-8B} (pure BF16 base weights, Colab L4, seed~42, $lr=2\\times 10^{-4}$, 40 steps)",
            label="tab:component-r1-llama-bf16",
            caption_extra=(
                "Optimizer state precision differs across arms: \\texttt{4a/4c/4d/4e/4g} used native \\texttt{torch.optim.AdamW}, "
                "whereas \\texttt{4f/4h/4i} used \\texttt{PagedAdamW8bit}; therefore \\texttt{4d vs 4g} is optimizer-matched while "
                "the four-arm interaction includes \\texttt{4f}. Strong importance regularization (\\texttt{4i}) leads single-round "
                f"HumanEval (${int(r4i_b['eval_humaneval_164']['passed'])}/164$) and OSS-53 Micro NLL "
                f"(${float(r4i_b['eval_heldout_oss_53']['micro_nll']):.4f}$) at reduced GSM8K (${int(r4i_b['eval_gsm8k_100']['passed'])}/100$), "
                f"higher last-four SFT loss (${float(r4i_b['training']['sft_loss_last4_mean']):.3f}$ vs "
                f"${float(r4d_b['training']['sft_loss_last4_mean']):.3f}$ for \\texttt{{4d}}), and weaker DPO-7 margin "
                f"(${dpo_i_m:+.3f}$, ${dpo_i_w}/7$)."
            ),
            arm_specs=bf16_llama_specs,
            include_dpo=True,
        )
        tables.append(t_llama_bf16)
        bf16_loaded = bf16_stats["loaded"]
    else:
        validation_errors.append("Missing one or more Colab L4 BF16 R1-Llama-8B single-round receipts")

    # 4. Component unbundling: Qwen3-8B NF4 (10 arms including 4b and 4e)
    q8_cdir = ab / "results_causal_disentanglement" / "qwen3_8b_nf4"
    q8_bdir = ab / "results_qwen3_8b_nf4"
    q8_pdir = ab / "results_component_baselines" / "qwen3_8b_nf4"
    q8_specs = [
        ("arm0_base", "Untrained Base", q8_bdir / "arm0_base_receipt.json"),
        ("arm4a_naive", "Naive SFT+DPO (\\texttt{4a})", q8_bdir / "arm4a_stress_naive_hlr_receipt.json"),
        ("arm4c_shrink_clamp", "Shrink+Clamp $0.85$ (\\texttt{4c})", q8_cdir / "arm4c_naive_scale085_receipt.json"),
        ("arm4g_ortho_proj_only", "Internal Ortho Proj Only (\\texttt{4g})", q8_pdir / "arm4g_ortho_proj_only_receipt.json"),
        ("arm4h_kl_reg", "Teacher-Forced Fwd-KL ($\\beta=0.10$, \\texttt{4h})", q8_pdir / "arm4h_kl_reg_only_receipt.json"),
        ("arm4f_ewc_matched", "Diag. Importance ($1\\times$, \\texttt{4f})", q8_pdir / "arm4f_ewc_fisher_matched_receipt.json"),
        ("arm4i_ewc_strong", "Strong Diag. Importance ($10\\times$, \\texttt{4i})", q8_pdir / "arm4i_ewc_fisher_strong_receipt.json"),
        ("arm4b_wonm_clamped", f"{TEX_WONM} $0.85$+Clamp (\\texttt{{4b}})", q8_bdir / "arm4b_stress_wonm_v3_hlr_receipt.json"),
        ("arm4e_wonm_clamped", f"{TEX_WONM} Clamp $1.00$ (\\texttt{{4e}})", q8_cdir / "arm4e_wonm_v3_scale100_clamped_receipt.json"),
        ("arm4d_wonm_unclamped", f"{TEX_WONM} Unclamped $1.00$ (\\texttt{{4d}})", q8_cdir / "arm4d_wonm_v3_scale100_receipt.json"),
    ]
    q8_stats: Dict[str, Any] = {}
    if all(p.is_file() for _, _, p in q8_specs):
        r4e_q8 = load_json(q8_cdir / "arm4e_wonm_v3_scale100_clamped_receipt.json")
        r4b_q8 = load_json(q8_bdir / "arm4b_stress_wonm_v3_hlr_receipt.json")
        r4i_q8 = load_json(q8_pdir / "arm4i_ewc_fisher_strong_receipt.json")
        t_q8, q8_stats = _generate_single_model_component_table(
            title_model="\\texttt{Qwen/Qwen3-8B} (QK-Norm family, NF4, seed~42, \\texttt{PagedAdamW8bit}, $lr=2\\times 10^{-4}$, 40 steps)",
            label="tab:component-qwen3-8b-nf4",
            caption_extra=(
                "Observed interaction signs vary across checkpoints while intervals span both directions. "
                f"Clamped \\texttt{{4e}} leads HumanEval (${int(r4e_q8['eval_humaneval_164']['passed'])}/164$), "
                f"\\texttt{{4b}} leads GSM8K (${int(r4b_q8['eval_gsm8k_100']['passed'])}/100$), and \\texttt{{4i}} "
                f"leads OSS-53 Micro NLL (${float(r4i_q8['eval_heldout_oss_53']['micro_nll']):.4f}$)."
            ),
            arm_specs=q8_specs,
            include_dpo=True,
        )
        tables.append(t_q8)
    else:
        validation_errors.append("Missing one or more Qwen3-8B NF4 component receipts")

    # 5. Four-model panel table (36 receipts)
    panel_stats: Dict[str, Any] = {}
    try:
        t_panel, panel_stats = generate_4model_panel_table(paths)
        tables.append(t_panel)
    except FileNotFoundError as exc:
        validation_errors.append(f"4-model panel missing input: {exc}")

    # 6. Full 2x2 Consolidation Factorial + Shared-State Clamp table
    tables.append(generate_causal_table(paths, causal))

    # 7. Split Sequential 3-Round Tables & Figure 2
    seq3_tables, fig2, seq3_errors, seq3_meta = generate_sequential_tables_and_figure(
        paths,
        nf4_seed_dirs=seq3_seed_dirs,
        bf16_llama_seq3_dir=(bf16_llama8b_dir / "seq3") if bf16_llama8b_dir else None,
        qwen4b_seq3_dir=seq3_bf16_dir,
    )
    validation_errors.extend(seq3_errors)
    tables.extend(seq3_tables)

    # 8. Pure-BF16 Dense + 35B MoE+GDN Scaling Table
    t_scale, scale_errors = generate_bf16_scaling_table(bf16_dir, bf16_loaded, spark_35b)
    validation_errors.extend(scale_errors)
    if t_scale:
        tables.append(t_scale)

    if nf4_loaded is not None and bf16_loaded is not None:
        figures.append(generate_component_dot_figure(nf4_loaded, bf16_loaded))
    if fig2:
        figures.append(fig2)

    (out_dir / "tables_generated.tex").write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    (out_dir / "figures_generated.tex").write_text("\n\n".join(figures) + "\n", encoding="utf-8")

    def _sup_entry(p: pathlib.Path) -> Dict[str, Any]:
        if not p.is_file():
            return {"rel_path": None, "sha256": None}
        rel = _safe_rel_path(p, paths.root)
        h = sha256_file(p)
        out: Dict[str, Any] = {"rel_path": rel, "sha256": h}
        if sanitization_map is not None:
            if rel not in sanitization_map:
                validation_errors.append(f"{rel}: missing supporting entry in sanitization_digest_map.json")
            else:
                if sanitization_map[rel].get("public_sanitized_sha256") != h:
                    validation_errors.append(
                        f"{rel}: disk sha256={h} != sanitization_digest_map public_sanitized_sha256="
                        f"{sanitization_map[rel].get('public_sanitized_sha256')}"
                    )
                out["source_raw_sha256"] = sanitization_map[rel].get("source_raw_sha256")
                out["public_sanitized_sha256"] = h
        return out

    supporting_records: Dict[str, Any] = {
        "analysis_summaries": {
            "analysis_causal_multiseed.json": _sup_entry(paths.causal_json),
            "priority6_component_analysis.json": _sup_entry(paths.p6_json),
            "priority6b_qwen3_8b_analysis.json": _sup_entry(paths.p6b_json),
            "priority6_4model_meta.json": _sup_entry(paths.p6_meta_json),
        },
        "lean_verification": {
            "summary_rel_path": _safe_rel_path(paths.lean_summary, paths.root) if paths.lean_summary.is_file() else None,
            "summary_sha256": sha256_file(paths.lean_summary) if paths.lean_summary.is_file() else None,
            "source_files_sha256": lean_source_hashes,
        },
        "spark_35b_training_summaries": None,
    }
    if spark_35b is not None:
        w_sum_d = spark_35b["wonm_summary"]
        n_sum_d = spark_35b["naive_summary"]
        w_ret = spark_35b["wonm_gate"]
        n_ret = spark_35b["naive_gate"]
        w_rel = _safe_rel_path(spark_35b["wonm_summary_path"], paths.root)
        n_rel = _safe_rel_path(spark_35b["naive_summary_path"], paths.root)
        w_sha = sha256_file(spark_35b["wonm_summary_path"])
        n_sha = sha256_file(spark_35b["naive_summary_path"])
        if sanitization_map is not None:
            for srel, ssha in ((w_rel, w_sha), (n_rel, n_sha)):
                if srel not in sanitization_map:
                    validation_errors.append(f"{srel}: missing 35B summary entry in sanitization_digest_map.json")
                elif sanitization_map[srel].get("public_sanitized_sha256") != ssha:
                    validation_errors.append(
                        f"{srel}: disk sha256={ssha} != sanitization_digest_map public_sanitized_sha256="
                        f"{sanitization_map[srel].get('public_sanitized_sha256')}"
                    )
        supporting_records["spark_35b_training_summaries"] = {
            "wonm_v3": {
                "rel_path": w_rel,
                "sha256": w_sha,
                **({"source_raw_sha256": sanitization_map[w_rel]["source_raw_sha256"], "public_sanitized_sha256": w_sha} if (sanitization_map and w_rel in sanitization_map) else {}),
                "run_id": w_sum_d.get("run_id"),
                "adapter_id": (w_sum_d.get("training") or {}).get("adapter_id"),
                "adapter_sha256": (w_sum_d.get("training") or {}).get("adapter_sha256"),
                "bound_measured_gate_rel_path": _safe_rel_path(spark_35b["wonm_gate_path"], paths.root),
                "bound_measured_gate_sha256": sha256_file(spark_35b["wonm_gate_path"]),
                "initial_embedded_promoted": w_sum_d.get("promoted"),
                "initial_embedded_promotion_status": w_sum_d.get("promotion_status"),
                "measured_gate_passed": w_ret.get("retention_gate_passed"),
                "derived_gate_passed": spark_35b["derived_wonm_gate_passed"],
                "measured_gate_ledger_rows": w_ret.get("ledger_rows"),
                "measured_gate_ledger_sha256": w_ret.get("ledger_sha256"),
                "max_pre_cast_rel_residual": spark_35b["pre_cast_residual"],
                "max_scale_norm_rel_residual": spark_35b["scale_norm_residual"],
                "max_raw_disp_rel_residual": spark_35b["raw_disp_residual"],
            },
            "naive_control": {
                "rel_path": n_rel,
                "sha256": n_sha,
                **({"source_raw_sha256": sanitization_map[n_rel]["source_raw_sha256"], "public_sanitized_sha256": n_sha} if (sanitization_map and n_rel in sanitization_map) else {}),
                "run_id": n_sum_d.get("run_id"),
                "adapter_id": (n_sum_d.get("training") or {}).get("adapter_id"),
                "adapter_sha256": (n_sum_d.get("training") or {}).get("adapter_sha256"),
                "bound_measured_gate_rel_path": _safe_rel_path(spark_35b["naive_gate_path"], paths.root),
                "bound_measured_gate_sha256": sha256_file(spark_35b["naive_gate_path"]),
                "initial_embedded_promoted": n_sum_d.get("promoted"),
                "initial_embedded_promotion_status": n_sum_d.get("promotion_status"),
                "measured_gate_passed": n_ret.get("retention_gate_passed"),
                "derived_gate_passed": spark_35b["derived_naive_gate_passed"],
                "measured_gate_ledger_rows": n_ret.get("ledger_rows"),
                "measured_gate_ledger_sha256": n_ret.get("ledger_sha256"),
            },
        }

    # Verify sanitization_digest_map key set matches the exact 111 audited JSON files in bundle mode
    if sanitization_map is not None:
        expected_111: set[str] = {str(m["rel_path"]) for m in measurements}
        for sp in (paths.causal_json, paths.p6_json, paths.p6b_json, paths.p6_meta_json):
            if sp.is_file():
                expected_111.add(_safe_rel_path(sp, paths.root))
        if spark_35b is not None:
            expected_111.add(_safe_rel_path(spark_35b["wonm_summary_path"], paths.root))
            expected_111.add(_safe_rel_path(spark_35b["naive_summary_path"], paths.root))
        smap_keys = set(sanitization_map.keys())
        if smap_keys != expected_111:
            missing_k = sorted(expected_111 - smap_keys)
            extra_k = sorted(smap_keys - expected_111)
            validation_errors.append(
                f"sanitization_digest_map.json key set mismatch: missing={missing_k[:5]} extra={extra_k[:5]}"
            )

    dedup_errors: List[str] = []
    for err in validation_errors:
        if err not in dedup_errors:
            dedup_errors.append(err)

    release_complete = len(dedup_errors) == 0 and len(measurements) == 105
    legacy_missing_count = sum(1 for m in measurements if m["legacy_missing_fields"])
    case_digest_present_count = sum(
        1 for m in measurements if m["humaneval_case_ids_sha256"] and m["gsm8k_case_ids_sha256"]
    )

    manifest: Dict[str, Any] = {
        "schema_version": "2.1.0",
        "layout_mode": paths.mode,
        "public_sanitized_receipts": sanitization_map is not None,
        "release_complete": release_complete,
        "pending_slots": len(dedup_errors),
        "validation_errors": dedup_errors,
        "measurement_count": len(measurements),
        "distinct_measurement_sha256_count": len({m["sha256"] for m in measurements}),
        "expected_measurement_count": 105,
        "case_digest_pair_present_count": case_digest_present_count,
        "family_counts": family_counts,
        "legacy_missing_provenance_count": legacy_missing_count,
        "case_id_digests": {
            "humaneval_164": EXPECTED_HE_CASE_IDS_SHA256,
            "gsm8k_100": EXPECTED_GSM_CASE_IDS_SHA256,
        },
        "computed_diagnostics": {
            "r1_llama_nf4_interaction_pp": round(nf4_stats["interaction"]["mean_pp"], 4) if nf4_stats else None,
            "r1_llama_nf4_interaction_sr_p": round(nf4_stats["interaction"]["signed_rank_p"], 6) if nf4_stats else None,
            "r1_llama_bf16_interaction_pp": round(bf16_stats["interaction"]["mean_pp"], 4) if bf16_stats else None,
            "r1_llama_bf16_interaction_sr_p": round(bf16_stats["interaction"]["signed_rank_p"], 6) if bf16_stats else None,
            "qwen3_8b_nf4_interaction_pp": round(q8_stats["interaction"]["mean_pp"], 4) if q8_stats else None,
            "panel_4model_interaction_pp": round(panel_stats["panel_interaction_pp"], 4) if panel_stats else None,
            "panel_4model_interaction_sr_p": round(panel_stats["panel_interaction_p"], 6) if panel_stats else None,
            "seq3_max_basis_ortho_err": seq3_meta.get("max_merged_ortho_err"),
            "seq3_max_prev_inclusion_err": seq3_meta.get("max_prev_inclusion_err"),
            "seq3_four_run_llama_stats": seq3_meta.get("four_run_llama_stats"),
        },
        "supporting_records": supporting_records,
        "measurements": measurements,
    }
    if not args.no_timestamp:
        manifest["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

    (out_dir / "paper1_verification_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    summary_out = {
        "layout_mode": paths.mode,
        "public_sanitized_receipts": sanitization_map is not None,
        "release_complete": release_complete,
        "pending_slots": len(dedup_errors),
        "measurement_count": len(measurements),
        "distinct_measurement_sha256_count": manifest["distinct_measurement_sha256_count"],
        "case_digest_pair_present_count": case_digest_present_count,
        "family_counts": family_counts,
        "legacy_missing_provenance_count": legacy_missing_count,
        "validation_errors": dedup_errors,
    }
    print(json.dumps(summary_out, indent=2))
    if args.strict and not release_complete:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
