# Data Provenance, Sanitization, and Distribution Notice

**Artifact:** Continual Low-Rank Adaptation with Orthogonal Displacement Projection and Diagonal Importance Regularization (WONM v3)  
**Author:** Mustafa Ahmed (Independent Researcher, ORCID: `0009-0006-7874-8328`)  
**Release:** `v2.1.1` (`2026-12-12`)

## 1. Original Redistributable Materials (Apache-2.0)

Copyright 2026 Mustafa Ahmed (`ORCID: 0009-0006-7874-8328`). The following original works in this archive are licensed under the unmodified Apache License, Version 2.0 (see `LICENSE`):

- `paper/`: Manuscript LaTeX sources, compiled PDF, BibTeX/BBL references, receipt-bound offline builder (`build_paper1_wonm_v3.py`), bundle-relative `paper1_verification_manifest.json`, and `sanitization_digest_map.json`.
- `lean/moonshot1_theory/`: Pure Lean 4.36.0 (`Init`-only) formalization, verification runner, and verification summary.
- `code/`: Original Python training, evaluation, analysis, and packaging scripts, preserved verbatim from the repository so their SHA-256 checksums match the digests recorded in the experimental receipts where applicable.
- `receipts/`: Publicly sanitized numeric GPU evaluation receipts (`105` measurement records), `4` fixed summary analysis JSON files, and `2` 35B training summaries (`111` JSON files total).

## 2. Third-Party Materials NOT Redistributed

- **Pretrained model weights:** `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, `unsloth/DeepSeek-R1-Distill-Qwen-7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, and `Qwen/Qwen4-35B-A3B` are NOT included and remain subject to their upstream Hugging Face licenses.
- **Benchmark datasets and upstream repositories:** `openai/openai_humaneval`, `openai/gsm8k`, and upstream open-source repositories referenced by task IDs in OSS-53 are NOT redistributed in this archive and remain subject to their respective upstream licenses.

## 3. Public Receipt Sanitization and Raw-to-Public Digest Mapping

To avoid redistributing third-party benchmark prompt excerpts or local workstation/container filesystem paths in the public evidence tree while keeping the frozen raw repository files untouched, the packager applies two deterministic transformations when staging the `111` JSON files under `receipts/`:

1. **Prompt sample text removal:** Across `75` receipt files containing `provenance.rendered_prompt_samples`, the three text excerpt fields (`humaneval_0_full`, `gsm8k_0_full`, `oss53_0_tail`) are removed while retaining their cryptographic hashes (`humaneval_0_sha256`, `gsm8k_0_sha256`, `oss53_0_sha256`) and recording `"redacted_for_public_distribution": true`.
2. **Host path neutralization:** Local macOS user-home (`Users`), Linux home (`home`), and container root (`root`) filesystem prefixes inside `106` staged JSON files under `receipts/` are replaced with neutral placeholders (`<REPO_ROOT>`, `<WORKSPACE_ROOT>`, `<HF_CACHE>`, `<HOST_HOME>`, `<ABLATION_ROOT>`, `<CONTAINER_ROOT>`). Generic Colab `/content/` working-directory paths remain as recorded.

Every numeric metric, per-item boolean outcome, per-task NLL, case-ID digest, and adapter digest is preserved identically. `paper/sanitization_digest_map.json` records both `source_raw_sha256` (hash of the untouched repository original) and `public_sanitized_sha256` (hash of the distributed file) for all `111` JSON files under `receipts/`. In strict public bundle mode, `paper/build_paper1_wonm_v3.py --strict` requires this map, rehashes all `111` distributed public files against `public_sanitized_sha256`, verifies that every entry carries a well-formed 64-hex `source_raw_sha256` digest, and reproduces identical `tables_generated.tex` and `figures_generated.tex`; independently verifying the `source_raw_sha256` column requires access to the original raw repository files.

Note on verbatim `code/` files: The `11` scripts under `code/` are intentionally included unmodified so their SHA-256 hashes match logged `runner_sha256`, `train_rlvr_recipe_sha256`, and shipped `eval_retention_sha256` values; default CLI path strings written as string constants inside those verbatim scripts remain as authored.

## 4. Cohort-Specific Provenance Disclosures

- **Runtime training input hashes:** All `10` dense Spark BF16 receipts (`receipts/spark_bf16/`) log runtime full-file SHA-256 hashes for `verified_sft.jsonl` and `paired_dpo.jsonl` under `data_provenance.input_file_sha256`. Runtime full-file input hash coverage is incomplete for earlier RTX 3060 and Colab L4 cohorts. `SHA256SUMS.txt` establishes the identity of the distributed archive copies, not an external cryptographic signature.
- **Legacy null fields:** `8` early receipts in `receipts/results_deepseek_r1_7b_nf4/` (`5` files) and `receipts/results_qwen3_4b_bf16/` (`3` files) contain null `runner_sha256` and `base_revision` fields, explicitly enumerated in `paper/paper1_verification_manifest.json`.
- **Evaluation helper revision history (`eval_retention_sha256`):** Across the `103` non-gate receipts, `72` local RTX 3060 receipts record an earlier helper digest (`5abae2ebe080d015dc777c9220190363f9af49166f1cbfaf4fd4e38c9551fa64`, historical file revision unavailable in this snapshot), `17` later Spark and Colab L4 receipts match the shipped `code/lever_b/eval_retention.py` digest (`d60cac2a9c999882a73a2145f42e22ebc2bb3839a076eb3a279d09b2cd353147`), and `14` receipts lack the field (`8` legacy + `6` early L4 runs). A different file hash alone does not demonstrate a scoring change; all `83` single-round receipts agree on `humaneval_case_ids_sha256` and `gsm8k_case_ids_sha256`.
- **Training recipe and runner digests:** Among the `103` non-gate receipts, `89` match the shipped `code/lever_b/train_rlvr_recipe.py` SHA-256 (`14` lack the field) and `95` match the shipped runner digests (`8` legacy lack the field).
- **35B naive control script:** `code/scripts/run_35b_naive_control.py` matches the current repository script verbatim; its header comments alone do not independently certify the historical execution revision on December 7, 2026.
- **35B training-to-gate linkage and gate-to-gate parity:** Each 35B measured Docker retention gate report (`receipts/spark_35b_wonm_v3/` and `receipts/spark_35b_naive_control/measured_eval/`) links to its `iteration_summary.json` training summary via `adapter_id` (which embeds each `run_id`), `adapter_sha256`, and `base_revision`. Separately, gate-to-gate parity between the two measured reports checks matching `humaneval_case_ids_sha256`, `gsm8k_case_ids_sha256`, and `prompt_scorer_config_sha256` (fields logged on the measured gate reports rather than on the training summaries). Both measured gate reports are aggregate-only (`ledger_rows = 0`, `ledger_sha256 = null`), and both training summaries originally recorded `promoted: false` after initial embedded evaluation failures.
