# Continual Low-Rank Adaptation with Orthogonal Displacement Projection and Diagonal Importance Regularization (WONM v3)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25114514.svg)](https://doi.org/10.5281/zenodo.25114514)

**Author:** Mustafa Ahmed (Independent Researcher, ORCID: `0009-0006-7874-8328`)  
**Release:** `v2.1.1` (`2026-12-12`)  
**Zenodo Record (`v2.1.1`):** [`10.5281/zenodo.25114514`](https://doi.org/10.5281/zenodo.25114514) (All versions: [`10.5281/zenodo.25114513`](https://doi.org/10.5281/zenodo.25114513))  
**Audited Measurement Receipts:** `105` (`105` distinct SHA-256 digests, `85/105` case-digest pairs populated, `release_complete=True`)

## Overview

This archival bundle provides the camera-ready manuscript, standalone Pure Lean 4.36.0 (`Init`-only) formal proofs, PyTorch implementation and experiment scripts, and publicly sanitized copies of all `105` SHA-256 checksummed GPU evaluation receipts for:

> **Continual Low-Rank Adaptation with Orthogonal Displacement Projection and Diagonal Importance Regularization**

See `paper/main.pdf` and `paper/tables_generated.tex` for all empirical tables, figures, and formal statements, and see `DATA_PROVENANCE_AND_DISTRIBUTION.md` for full licensing, sanitization, and provenance disclosures.

## 105-Measurement Inventory (`receipts/`)

| Family | Count | Location inside bundle |
|---|---:|---|
| Causal disentanglement (`Audit` allowlist) | 15 | `receipts/results_causal_disentanglement/` |
| Multi-seed replication (`Audit` allowlist) | 22 | `receipts/results_multiseed/` |
| Core model dirs (`Audit` allowlist only) | 11 | `receipts/results_{deepseek_r1_7b_nf4,qwen3_4b_bf16,qwen3_8b_nf4}/` |
| Component baselines | 16 | `receipts/results_component_baselines/` |
| Sequential 3-round (NF4 3-seed + Qwen3-4B) | 16 | `receipts/results_sequential_3round/` |
| Colab L4 BF16 R1-Llama-8B (9 single + 4 seq3) | 13 | `receipts/results_colab_L4_bf16_llama8b_s42/` |
| Spark BF16 dense (Qwen3-8B & 14B, 5 arms each) | 10 | `receipts/spark_bf16/` |
| Spark 35B MoE+GDN measured Docker gates | 2 | `receipts/spark_35b_{wonm_v3,naive_control}/` |
| **Total distinct measurement receipts** | **105** | All individually SHA-256 hashed in `paper/paper1_verification_manifest.json` |

Supporting records also archived under `receipts/` (sanitized with raw-to-public digests mapped in `paper/sanitization_digest_map.json`):
- `receipts/summary/`: Four fixed precomputed analysis JSON files (`analysis_causal_multiseed.json`, `priority6_component_analysis.json`, `priority6b_qwen3_8b_analysis.json`, `priority6_4model_meta.json`). `code/ablations/win_rtx3060_ablation/analyze_causal_multiseed.py` is included for inspection; offline regeneration verifies fixed-input consistency rather than rerunning original analyses or GPU training.
- Both 35B training summaries (`receipts/spark_35b_wonm_v3/iteration_summary.json` and `receipts/spark_35b_naive_control/run_20261207T225822Z_5af5903c/iter_1/iteration_summary.json`), linked to their measured Docker gate reports through `adapter_id` (embedding each `run_id`), `adapter_sha256`, and `base_revision` (while case-ID digests and `prompt_scorer_config_sha256` are checked across the two measured gate reports).

## Provenance and Scope Notes

- **Public receipt sanitization:** Prompt excerpts inside `provenance.rendered_prompt_samples` (`humaneval_0_full`, `gsm8k_0_full`, `oss53_0_tail`) have been stripped and local host path prefixes neutralized across `receipts/` (generic Colab `/content/` paths remain as recorded). Every numeric metric, per-item boolean outcome, and case-ID digest is intact; `paper/sanitization_digest_map.json` maps every file's `source_raw_sha256` to `public_sanitized_sha256` (the public verifier rehashes distributed files against `public_sanitized_sha256`, while verifying `source_raw_sha256` requires the original repository files).
- **Checksums, not signatures:** `SHA256SUMS.txt` provides SHA-256 integrity checksums verifying file identity within this archive; no detached cryptographic signatures are claimed.
- **Cohort-specific provenance:** Runtime full-file input hashes of `verified_sft.jsonl` and `paired_dpo.jsonl` are logged on all `10` dense Spark BF16 receipts (incomplete on earlier cohorts); `8` early receipts have null `runner_sha256` and `base_revision`; `eval_retention_sha256` records an earlier unavailable helper (`5abae2eb`) on `72` receipts, the shipped `code/lever_b/eval_retention.py` (`d60cac2a`) on `17` receipts, and null on `14` receipts; `code/scripts/run_35b_naive_control.py` matches the current script (header comments alone do not independently certify the December 7 historical revision). See `DATA_PROVENANCE_AND_DISTRIBUTION.md` for complete details.
- **Offline dependencies vs GPU retraining:** Offline regeneration from this archive requires preinstalled Python 3.10+ (standard library only for the builder and strict verifier), a TeX distribution providing `amsmath`, `amssymb`, `amsthm`, `booktabs`, `microtype`, `hyperref`, `xcolor`, `graphicx`, `pgfplots`, and `natbib` (e.g., TeX Live with `pdflatex` + `bibtex`, or Tectonic 0.17.0), and Lean 4.36.0 (`elan` + `lake` + `leanchecker`) for formal proof replay. Re-executing GPU training runs in `code/` additionally requires external pretrained weights, benchmark datasets, Docker sandboxes, and CUDA/PyTorch/Transformers/PEFT/bitsandbytes environments not bundled here.

## Offline Reproduction Commands (Run from Archive Root)

### 1. Verify SHA-256 Checksums of Every File
```bash
# Linux:
sha256sum -c SHA256SUMS.txt
# macOS:
shasum -a 256 -c SHA256SUMS.txt
```

### 2. Rebuild Tables, Figures, and 105-Receipt Manifest Offline (Python 3.10+ stdlib only)
```bash
python3 paper/build_paper1_wonm_v3.py --bundle-root . --out-dir /tmp/wonm_rebuild --strict --no-timestamp
diff -u paper/tables_generated.tex /tmp/wonm_rebuild/tables_generated.tex
diff -u paper/figures_generated.tex /tmp/wonm_rebuild/figures_generated.tex
diff -u paper/paper1_verification_manifest.json /tmp/wonm_rebuild/paper1_verification_manifest.json
```

### 3. Recompile the Paper PDF (Requires Preinstalled TeX Packages Above)
```bash
# Using pdfLaTeX + BibTeX:
(cd paper && pdflatex -interaction=nonstopmode -halt-on-error main.tex && bibtex main && pdflatex -interaction=nonstopmode -halt-on-error main.tex && pdflatex -interaction=nonstopmode -halt-on-error main.tex)

# Or using Tectonic (used for the bundled PDF build on macOS arm64):
(cd paper && tectonic main.tex)
```

### 4. Replay Lean 4.36.0 Kernel Proofs (Requires Preinstalled Lean 4.36.0 via elan)
```bash
(cd lean/moonshot1_theory && ./verify_lean.sh --clean)
```

## Citation

```bibtex
@misc{ahmed2026wonmv3,
  title={Continual Low-Rank Adaptation with Orthogonal Displacement Projection and Diagonal Importance Regularization},
  author={Ahmed, Mustafa},
  year={2026},
  month={dec},
  publisher={Zenodo},
  version={2.1.1},
  doi={10.5281/zenodo.25114514},
  url={https://doi.org/10.5281/zenodo.25114514}
}
```

## License

Apache License 2.0. See `LICENSE` for the unmodified standard license text (including Appendix) and `DATA_PROVENANCE_AND_DISTRIBUTION.md` for provenance, sanitization, and third-party notices.
