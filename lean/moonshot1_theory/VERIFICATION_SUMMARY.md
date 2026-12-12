# Moonshot 1 (`Sec-35B-A3B`) Formal Verification Summary

`Moonshot1Theory` is a standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero external dependencies, zero `sorry`, zero `admit`, zero `native_decide`, zero custom axioms) formalization proving the three mathematical theorems underpinning Moonshot 1.

## Verification Command & Kernel Replay Result

- **Toolchain:** `Lean (version 4.36.0, arm64-apple-darwin24.6.0, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)`
- **Command:** `./verify_lean.sh --clean`
- **Build:** `lake build` — `14/14` jobs, `0` errors, `0` warnings.
- **Independent Kernel Checker:** `lake env leanchecker -v Moonshot1Theory` replayed all 6 modules (`Moonshot1Theory.LinAlg`, `Moonshot1Theory.WonmSubspace`, `Moonshot1Theory.PrePatchSelection`, `Moonshot1Theory.HardNegativePreference`, `Moonshot1Theory.Witness`, `Moonshot1Theory`) and exited `0`.
- **Full Declaration Axiom Audit:** Checked all `602` compiled declarations (`383` kernel theorems, `138` source-level theorems, `40` pinned core exported theorems/witnesses). Every declaration uses only Lean's standard axioms `{propext, Classical.choice, Quot.sound}` (`5` pinned theorems use only `{propext, Quot.sound}`, `35` use `{propext, Classical.choice, Quot.sound}`).

## Source Integrity (SHA-256)

| File | SHA-256 |
| --- | --- |
| `Moonshot1Theory/LinAlg.lean` | `41e4a8b153bf765e04f52e9a7187d0b233f726f0d8f3c065352f24bc913835e2` |
| `Moonshot1Theory/WonmSubspace.lean` | `5dce2c0a1d63a41e1b8cfdd2e57772abcb1b89de8bd7f5bee30b55abb6bcdd30` |
| `Moonshot1Theory/PrePatchSelection.lean` | `3ed3003f6fd2d8682545229f5035ea7b3662c419be548cde180cccb19a532e3a` |
| `Moonshot1Theory/HardNegativePreference.lean` | `b81cec7861f6fb94c55d93886d50eec611d03f9a11a8ebaf0521e3428f38d024` |
| `Moonshot1Theory/Witness.lean` | `c8256ac6818f5c4b91e3c0ee045c2409a8aa73e9565781b686b00f5cd3bb2344` |
| `Moonshot1Theory.lean` | `d5be63a6827e7ac0f13319f94bd88c6eaaacc42ae81224ba906150f7614d586d` |

## Scope of Verified Theorems

1. **Theorem 1 — Iterative `WONM v3` Multi-Round Subspace Preservation & EMA Contraction (`Moonshot1Theory.LinAlg`, `Moonshot1Theory.WonmSubspace`):**
   - Constructive exact rational orthogonal-complement projector $P_\perp(Q) = I_n - Q D^{-1} Q^\top$ (`orthCompProj_annihilates_span`, `orthCompProj_idempotent`, `frobNormSq_pythagoras_orthComp`, `frobNormSq_orthComp_le`, `frobNormSq_orthComp_lt`).
   - Exact equivalence of convex EMA consolidation `(1 - α) W_anchor + α (W_anchor + Δ)` and `W_anchor + α Δ` (`emaMerge_eq_anchor_add_scaled`).
   - Exact zero activation drift and exact zero first-order linear functional drift simultaneously across BOTH base-capability calibration directions (`span(Q_cal)`) AND ALL prior adaptation rounds' protected subspaces (`span(Q_p)` for every `p : Fin P`), plus arbitrary linear combinations `x_cal + x_prior` across both, whenever each relevant round includes those protected directions in its orthogonal basis span (`round_zero_first_order_drift`, `multiRound_calibration_exact_preservation`, `multiRound_prior_round_exact_preservation`, `multiRound_simultaneous_subspace_preservation`).
   - Exact Frobenius drift contraction under EMA consolidation and projection (`ema_frob_drift_exact`, `ema_frob_drift_contraction`, `ema_frob_drift_strict_contraction`, `wonm_round_frob_contraction`, `wonm_round_frob_strict_contraction` — requiring `0 ≤ α < 1` and nonzero raw update `rawDelta ≠ 0`) and exact geometric decay `(α²)^k` under `k` repeated EMA pulls toward a fixed anchor (`iterEma_frob_drift_exact`).

2. **Theorem 2 — Pre-Patch-Calibrated Candidate Selection Theorem (`Moonshot1Theory.PrePatchSelection`):**
   - Partitioned patch tournament over security checks $S$ and benign checks $B$, with pre-patch baseline calibration $B_{\mathrm{cal}} = B.\mathrm{filter}(\mathrm{passes}\;\mathrm{baseline})$.
   - Part (a): Exact uncalibrated false benign penalty equals the count of baseline-incompatible benign checks; any baseline-incompatible check rejects every exact behavior-preserving fix (`uncalibrated_false_penalty_and_rejection`), and whenever a flawed candidate's uncalibrated score exceeds a valid fix's uncalibrated score (`uncalibratedScore pFix < uncalibratedScore pBad`), uncalibrated tournament selection inverts ranking to pick the invalid candidate over the valid fix (`uncalibrated_ranking_inversion_cured`).
   - Part (b): Pre-patch baseline calibration eliminates ALL false benign penalties (`calBenPenalty = 0`) against every valid behavior-preserving fix (`calibrated_zero_false_penalty`, `calibratedAccept_iff_behaviorPreserving`); with positive weights (`0 < secWeight`, `0 < benWeight`), every valid behavior-preserving fix strictly outscores every invalid candidate (`calibrated_beats_any_invalid_candidate`), calibrated tournament selection always selects a valid fix whenever one exists in the pool (`calibrated_tournament_never_inverts`), never regresses any uncalibrated-solved task (`calibrated_weak_dominance`, `calibrated_no_task_regression`), and strictly dominates uncalibrated selection at cohort level (`calibrated_strict_cohort_dominance`) whenever at least one task in the cohort has a baseline-incompatible benign check (`passes baseline b = false`), no candidate in its pool satisfies any baseline-incompatible benign check (equivalently, every candidate in the pool fails every baseline-incompatible benign check), and the pool contains an exact behavior-preserving fix (`IsExactBehaviorPreservingFix`, hence a valid behavior-preserving fix).

3. **Theorem 3 — Verified Hard-Negative Preference Separation Theorem (`Moonshot1Theory.HardNegativePreference`):**
   - Formalizes execution-verified preference optimization over a finite candidate set with candidate roles supplied as distinct indices (`idxPos` for verified valid fixes, `idxHard` for syntactically valid failing hard negatives, `idxDeg` for degenerate/empty negatives) and positive rational weights `w_i > 0`, under the **local quadratic Fisher/KL trust-region surrogate cost** `klCost(Δ) = (1/2) ∑_i w_i Δ_i²` (a rational quadratic local surrogate, not an exact policy KL divergence).
   - Proves exact global optimality of `optDelta` via algebraic sum-of-squares completion (`optDelta_global_maximizer`), the exact closed-form formula for the local quadratic Fisher/KL trust-region surrogate cost `klCost(optDelta)` and a uniform bounded-surrogate-cost trust-region certificate `klCost ≤ κ` (`optDelta_klCost_exact`, `optDelta_klCost_bounded`).
   - Proves strict monotonic margin dominance in hard-negative mixture fraction `ρ ∈ [0, 1]` (`monotonic_margin_dominance`, `hard_strictly_dominates_degenerate`).
   - Proves universal **equal-surrogate-budget (`klCost = κ > 0`) strict squared-margin-gain dominance** comparing squared margin gains normalized to a common quadratic surrogate cost budget for all positive weights `w_pos, w_hard, w_deg > 0` (`optDelta_budgeted_marginGainSq`, `equal_kl_budget_strict_dominance`) and transfers strict margin dominance to any strictly decreasing pairwise preference loss plus policy ranking-flip recovery (`preference_loss_dominance_and_flip`).

4. **Non-Vacuity Witnesses (`Moonshot1Theory.Witness`):**
   - `wonm_multiRound_ema_witness`: Concrete 2-round rational WONM v3 witness (`α₁ = 4/5`, `α₂ = 17/20 = 0.85`) demonstrating simultaneous calibration + prior-round preservation, non-trivial Round-1 learning (changing one output coordinate by `8` in Round 1 and preserving it in Round 2), and strict Frobenius contraction.
   - `prePatch_ranking_inversion_witness`: Concrete tournament witness (computing the uncalibrated score ordering directly) where uncalibrated selection inverts ranking and rejects a valid fix (cohort pass rate `1/2`), cured by pre-patch calibration (cohort pass rate `1`).
   - `hardNegative_kl_dominance_witness`: Concrete equal-surrogate-cost (`klCost = κ = 1/4`) preference witness where degenerate negatives leave margin `M = 0` while verified hard negatives flip the ranking to `M = 1/2 > 0` with strictly higher surrogate-budget-normalized squared margin gain.
