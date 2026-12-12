import Moonshot1Theory.LinAlg
import Moonshot1Theory.WonmSubspace
import Moonshot1Theory.PrePatchSelection
import Moonshot1Theory.HardNegativePreference
import Moonshot1Theory.Witness

/-!
# Moonshot 1 (`Sec-35B-A3B`) Formal Verification Theory

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Root module exporting all three core Moonshot 1 theorems and their concrete non-vacuity
witnesses, along with transitive `#print axioms` checks.
-/

-- Theorem 1: Iterative WONM v3 Multi-Round Subspace Preservation & EMA Contraction
#print axioms Moonshot1.LinAlg.orthCompProj_annihilates_span
#print axioms Moonshot1.LinAlg.orthCompProj_idempotent
#print axioms Moonshot1.LinAlg.frobNormSq_pythagoras_orthComp
#print axioms Moonshot1.LinAlg.frobNormSq_orthComp_le
#print axioms Moonshot1.LinAlg.frobNormSq_orthComp_lt
#print axioms Moonshot1.WonmSubspace.emaMerge_eq_anchor_add_scaled
#print axioms Moonshot1.WonmSubspace.round_zero_first_order_drift
#print axioms Moonshot1.WonmSubspace.multiRound_calibration_exact_preservation
#print axioms Moonshot1.WonmSubspace.multiRound_prior_round_exact_preservation
#print axioms Moonshot1.WonmSubspace.multiRound_simultaneous_subspace_preservation
#print axioms Moonshot1.WonmSubspace.ema_frob_drift_exact
#print axioms Moonshot1.WonmSubspace.ema_frob_drift_contraction
#print axioms Moonshot1.WonmSubspace.ema_frob_drift_strict_contraction
#print axioms Moonshot1.WonmSubspace.wonm_round_frob_contraction
#print axioms Moonshot1.WonmSubspace.wonm_round_frob_strict_contraction
#print axioms Moonshot1.WonmSubspace.iterEma_frob_drift_exact

-- Theorem 2: Pre-Patch-Calibrated Candidate Selection Theorem
#print axioms Moonshot1.PrePatchSelection.calibrated_zero_false_penalty
#print axioms Moonshot1.PrePatchSelection.calibratedAccept_iff_behaviorPreserving
#print axioms Moonshot1.PrePatchSelection.calibrated_beats_any_invalid_candidate
#print axioms Moonshot1.PrePatchSelection.calibrated_tournament_never_inverts
#print axioms Moonshot1.PrePatchSelection.uncalibrated_false_penalty_and_rejection
#print axioms Moonshot1.PrePatchSelection.uncalibrated_ranking_inversion_cured
#print axioms Moonshot1.PrePatchSelection.calibrated_weak_dominance
#print axioms Moonshot1.PrePatchSelection.calibrated_no_task_regression
#print axioms Moonshot1.PrePatchSelection.calibrated_strict_cohort_dominance

-- Theorem 3: Verified Hard-Negative Preference Separation Theorem
#print axioms Moonshot1.HardNegativePreference.hardMargin_eq_ref_add_gain
#print axioms Moonshot1.HardNegativePreference.hard_negative_tighter_than_degenerate
#print axioms Moonshot1.HardNegativePreference.optDelta_global_maximizer
#print axioms Moonshot1.HardNegativePreference.optDelta_hardMarginGain
#print axioms Moonshot1.HardNegativePreference.optDelta_hardMargin
#print axioms Moonshot1.HardNegativePreference.optDelta_klCost_exact
#print axioms Moonshot1.HardNegativePreference.optDelta_klCost_bounded
#print axioms Moonshot1.HardNegativePreference.monotonic_margin_dominance
#print axioms Moonshot1.HardNegativePreference.hard_strictly_dominates_degenerate
#print axioms Moonshot1.HardNegativePreference.optDelta_budgeted_marginGainSq
#print axioms Moonshot1.HardNegativePreference.equal_kl_budget_strict_dominance
#print axioms Moonshot1.HardNegativePreference.preference_loss_dominance_and_flip

-- Concrete Non-Vacuity Witnesses
#print axioms Moonshot1.Witness.wonm_multiRound_ema_witness
#print axioms Moonshot1.Witness.prePatch_ranking_inversion_witness
#print axioms Moonshot1.Witness.hardNegative_kl_dominance_witness
