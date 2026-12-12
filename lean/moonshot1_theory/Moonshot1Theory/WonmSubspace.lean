import Moonshot1Theory.LinAlg

/-!
# Theorem 1: Iterative `WONM v3` Multi-Round Subspace Preservation & EMA Contraction

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Proves that projecting round-`t` parameter updates onto the orthogonal complement of the
merged protected subspace (covering both base-capability calibration directions and all
prior adaptation rounds' protected subspaces) guarantees:
1. Exact zero activation drift and exact zero first-order linear functional drift across
   BOTH base-capability calibration directions AND all prior adaptation rounds simultaneously.
2. Exact Frobenius drift contraction under both orthogonal-complement projection and
   EMA consolidation (`W_ema = (1 - α) W_anchor + α W_cand`), including strict contraction
   and exact geometric decay under iterated EMA pulls.
-/

set_option autoImplicit false

namespace Moonshot1.WonmSubspace

open Moonshot1.LinAlg

/-! ### EMA Consolidation & WONM v3 Round Specification -/

/-- Exact convex EMA consolidation `W_ema = (1 - α) W_anchor + α W_cand`. -/
def emaMerge {m n : Nat} (Wanchor Wcand : Mat m n) (α : Rat) : Mat m n :=
  matAdd (matScale (1 - α) Wanchor) (matScale α Wcand)

/-- Repeated EMA consolidation pulling `Wcand` toward `Wanchor` `k` times. -/
def iterEma {m n : Nat} : Nat → Mat m n → Mat m n → Rat → Mat m n
  | 0, _, Wcand, _ => Wcand
  | k + 1, Wanchor, Wcand, α => emaMerge Wanchor (iterEma k Wanchor Wcand α) α

/-- Exact rational natural-number power `r ^ k`. -/
def ratPow (r : Rat) : Nat → Rat
  | 0 => 1
  | k + 1 => r * ratPow r k

/-- Specification of one iterative `WONM v3` adaptation round. -/
structure RoundSpec (m n : Nat) where
  rank : Nat
  basis : Mat n rank
  orth : IsOrthBasis basis
  rawDelta : Mat m n
  emaAlpha : Rat

/-- Orthogonal-complement projected parameter update `ΔW_raw * P_perp(Q_merged)`. -/
def RoundSpec.projectedDelta {m n : Nat} (r : RoundSpec m n) : Mat m n :=
  matMul r.rawDelta (orthCompProj r.basis)

/-- EMA-consolidated round update `α * (ΔW_raw * P_perp(Q_merged))`. -/
def RoundSpec.consolidatedDelta {m n : Nat} (r : RoundSpec m n) : Mat m n :=
  matScale r.emaAlpha r.projectedDelta

/-- Apply a single WONM v3 round via orthogonal projection + EMA consolidation. -/
def applyRound {m n : Nat} (W : Mat m n) (r : RoundSpec m n) : Mat m n :=
  emaMerge W (matAdd W r.projectedDelta) r.emaAlpha

/-- Iteratively apply a list of WONM v3 rounds `r_1, ..., r_T` starting from `W0`. -/
def applyRounds {m n : Nat} (W0 : Mat m n) : List (RoundSpec m n) → Mat m n
  | [] => W0
  | r :: rs => applyRounds (applyRound W0 r) rs

/-! ### Equivalence of Convex EMA and Scaled Delta Form -/

theorem emaMerge_eq_anchor_add_scaled {m n : Nat} (Wanchor Δ : Mat m n) (α : Rat) :
    emaMerge Wanchor (matAdd Wanchor Δ) α = matAdd Wanchor (matScale α Δ) := by
  funext i j
  unfold emaMerge matAdd matScale
  grind

theorem emaMerge_sub_anchor {m n : Nat} (Wanchor Wcand : Mat m n) (α : Rat) :
    matSub (emaMerge Wanchor Wcand α) Wanchor = matScale α (matSub Wcand Wanchor) := by
  funext i j
  unfold emaMerge matSub matAdd matScale
  grind

theorem applyRound_eq_add_consolidated {m n : Nat} (W : Mat m n) (r : RoundSpec m n) :
    applyRound W r = matAdd W r.consolidatedDelta := by
  unfold applyRound RoundSpec.consolidatedDelta
  exact emaMerge_eq_anchor_add_scaled W r.projectedDelta r.emaAlpha

theorem applyRounds_append {m n : Nat} (W0 : Mat m n) (past future : List (RoundSpec m n)) :
    applyRounds W0 (past ++ future) = applyRounds (applyRounds W0 past) future := by
  induction past generalizing W0 with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.cons_append, applyRounds]
    exact ih (applyRound W0 r)

/-! ### Single-Round & Multi-Round Exact Zero First-Order Drift -/

theorem round_annihilates_span {m n : Nat} (r : RoundSpec m n) (x : Vec n)
    (hx : InSpan r.basis x) :
    matVec r.consolidatedDelta x = vecZero m := by
  unfold RoundSpec.consolidatedDelta RoundSpec.projectedDelta
  rw [matVec_scale_mat, matVec_matMul, orthCompProj_annihilates_span r.basis r.orth x hx,
      matVec_zero_vec, vecScale_zero]

theorem round_zero_first_order_drift {m n : Nat} (W : Mat m n) (r : RoundSpec m n)
    (x : Vec n) (g : Vec m) (hx : InSpan r.basis x) :
    matVec (applyRound W r) x = matVec W x ∧
      dot g (matVec r.consolidatedDelta x) = 0 ∧
      dot g (matVec (applyRound W r) x) = dot g (matVec W x) := by
  have hzero : matVec r.consolidatedDelta x = vecZero m := round_annihilates_span r x hx
  have hact : matVec (applyRound W r) x = matVec W x := by
    rw [applyRound_eq_add_consolidated, matVec_add_mat, hzero, vecAdd_zero_right]
  refine ⟨hact, ?_, congrArg (dot g) hact⟩
  rw [hzero, dot_zero_right]

theorem multiRound_preserves_vector {m n : Nat} (W0 : Mat m n) (rounds : List (RoundSpec m n))
    (x : Vec n) (hAll : ∀ r ∈ rounds, InSpan r.basis x) :
    matVec (applyRounds W0 rounds) x = matVec W0 x := by
  induction rounds generalizing W0 with
  | nil => rfl
  | cons r rs ih =>
    simp only [applyRounds]
    have hr : InSpan r.basis x := hAll r List.mem_cons_self
    have hrs : ∀ r' ∈ rs, InSpan r'.basis x := fun r' hm => hAll r' (List.mem_cons_of_mem _ hm)
    rw [ih (applyRound W0 r) hrs]
    exact (round_zero_first_order_drift W0 r x (vecZero m) hr).1

/-- **Theorem 1.1 (Multi-Round Base-Capability Calibration Preservation):**
    If every round's merged protected basis contains the base-capability calibration
    subspace `Q_cal`, then across arbitrarily many iterative WONM v3 rounds, every
    calibration direction `x ∈ span(Q_cal)` incurs literal zero activation drift and
    zero first-order linear functional drift. -/
theorem multiRound_calibration_exact_preservation {m n k0 : Nat}
    (W0 : Mat m n) (Qcal : Mat n k0) (rounds : List (RoundSpec m n))
    (hCal : ∀ r ∈ rounds, SubspaceIncluded Qcal r.basis)
    (x : Vec n) (hx : InSpan Qcal x) (g : Vec m) :
    matVec (applyRounds W0 rounds) x = matVec W0 x ∧
      dot g (matVec (applyRounds W0 rounds) x) = dot g (matVec W0 x) := by
  have hact : matVec (applyRounds W0 rounds) x = matVec W0 x :=
    multiRound_preserves_vector W0 rounds x (fun r hr => inSpan_of_included (hCal r hr) hx)
  exact ⟨hact, congrArg (dot g) hact⟩

/-- **Theorem 1.2 (Multi-Round Backward Preservation of Prior Adaptation Rounds):**
    For any split `past ++ future`, if every future round's merged protected basis
    contains a prior round's protected subspace `Q_prior`, then all future rounds leave
    every direction `x ∈ span(Q_prior)` invariant with zero activation and first-order drift. -/
theorem multiRound_prior_round_exact_preservation {m n kp : Nat}
    (W0 : Mat m n) (Qprior : Mat n kp) (past future : List (RoundSpec m n))
    (hFuture : ∀ r ∈ future, SubspaceIncluded Qprior r.basis)
    (x : Vec n) (hx : InSpan Qprior x) (g : Vec m) :
    matVec (applyRounds W0 (past ++ future)) x = matVec (applyRounds W0 past) x ∧
      dot g (matVec (applyRounds W0 (past ++ future)) x) =
        dot g (matVec (applyRounds W0 past) x) := by
  rw [applyRounds_append]
  have hact : matVec (applyRounds (applyRounds W0 past) future) x =
      matVec (applyRounds W0 past) x :=
    multiRound_preserves_vector (applyRounds W0 past) future x
      (fun r hr => inSpan_of_included (hFuture r hr) hx)
  exact ⟨hact, congrArg (dot g) hact⟩

/-- **Theorem 1.3 (Simultaneous Base-Calibration & All-Prior-Rounds Preservation):**
    Under iterative WONM v3 where every round protects the calibration subspace `Q_cal`
    and every round in `future` protects the merged subspace covering BOTH `Q_cal` AND
    every prior round's protected subspace `priorBases p` (`p : Fin P`), the consolidated
    weight matrix `W_T = applyRounds W0 (past ++ future)` simultaneously guarantees:
    (1) Exact zero drift from `W0` on every calibration direction `x_cal ∈ span(Q_cal)`.
    (2) Exact zero backward drift from `W_past` on every direction `x_p` in ANY prior
        round's protected subspace `priorBases p`.
    (3) Exact zero future activation drift and zero first-order gradient-inner-product drift
        on arbitrary sums `x_cal + x_p` spanning both subspaces simultaneously. -/
theorem multiRound_simultaneous_subspace_preservation {m n k0 P : Nat}
    (W0 : Mat m n) (Qcal : Mat n k0)
    (priorBases : Fin P → Sigma (fun k => Mat n k))
    (past future : List (RoundSpec m n))
    (hCalAll : ∀ r ∈ past ++ future, SubspaceIncluded Qcal r.basis)
    (hPriorFuture : ∀ p : Fin P, ∀ r ∈ future, SubspaceIncluded (priorBases p).2 r.basis) :
    (∀ x : Vec n, InSpan Qcal x →
      matVec (applyRounds W0 (past ++ future)) x = matVec W0 x) ∧
    (∀ p : Fin P, ∀ x : Vec n, InSpan (priorBases p).2 x →
      matVec (applyRounds W0 (past ++ future)) x = matVec (applyRounds W0 past) x) ∧
    (∀ p : Fin P, ∀ xCal xPrior : Vec n, ∀ g : Vec m,
      InSpan Qcal xCal → InSpan (priorBases p).2 xPrior →
      matVec (applyRounds W0 (past ++ future)) (vecAdd xCal xPrior) =
        matVec (applyRounds W0 past) (vecAdd xCal xPrior) ∧
      dot g (vecSub (matVec (applyRounds W0 (past ++ future)) (vecAdd xCal xPrior))
                    (matVec (applyRounds W0 past) (vecAdd xCal xPrior))) = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x hx
    exact (multiRound_calibration_exact_preservation W0 Qcal (past ++ future) hCalAll x hx (vecZero m)).1
  · intro p x hx
    exact (multiRound_prior_round_exact_preservation W0 (priorBases p).2 past future
      (hPriorFuture p) x hx (vecZero m)).1
  · intro p xCal xPrior g hxCal hxPrior
    have hCalFuture : ∀ r ∈ future, SubspaceIncluded Qcal r.basis :=
      fun r hr => hCalAll r (List.mem_append_right past hr)
    have hMerged : ∀ r ∈ future, InSpan r.basis (vecAdd xCal xPrior) := fun r hr =>
      inSpan_add (inSpan_of_included (hCalFuture r hr) hxCal)
                 (inSpan_of_included (hPriorFuture p r hr) hxPrior)
    have hact : matVec (applyRounds W0 (past ++ future)) (vecAdd xCal xPrior) =
        matVec (applyRounds W0 past) (vecAdd xCal xPrior) := by
      rw [applyRounds_append]
      exact multiRound_preserves_vector (applyRounds W0 past) future (vecAdd xCal xPrior) hMerged
    refine ⟨hact, ?_⟩
    rw [hact, vecSub_self, dot_zero_right]

/-! ### Exact Frobenius Drift Contraction under EMA Consolidation & Projection -/

theorem rat_sq_le_one {α : Rat} (h0 : (0 : Rat) ≤ α) (h1 : α ≤ 1) : α * α ≤ 1 := by
  have hmul : α * α ≤ α * 1 := Rat.mul_le_mul_of_nonneg_left h1 h0
  grind

theorem rat_sq_lt_one {α : Rat} (h0 : (0 : Rat) ≤ α) (h1 : α < 1) : α * α < 1 := by
  by_cases hz : α = 0
  · subst hz; grind
  · have hpos : (0 : Rat) < α := by grind
    have hmul : α * α < α * 1 := Rat.mul_lt_mul_of_pos_left h1 hpos
    grind

/-- **Exact EMA Frobenius-Squared Identity:**
    `‖emaMerge(W_anchor, W_cand, α) - W_anchor‖_F² = α² ‖W_cand - W_anchor‖_F²`. -/
theorem ema_frob_drift_exact {m n : Nat} (Wanchor Wcand : Mat m n) (α : Rat) :
    frobNormSq (matSub (emaMerge Wanchor Wcand α) Wanchor) =
      (α * α) * frobNormSq (matSub Wcand Wanchor) := by
  rw [emaMerge_sub_anchor, frobNormSq_scale]

/-- **Exact EMA Frobenius Drift Contraction (`0 ≤ α ≤ 1`).** -/
theorem ema_frob_drift_contraction {m n : Nat} (Wanchor Wcand : Mat m n) (α : Rat)
    (h0 : (0 : Rat) ≤ α) (h1 : α ≤ 1) :
    frobNormSq (matSub (emaMerge Wanchor Wcand α) Wanchor) ≤
      frobNormSq (matSub Wcand Wanchor) := by
  rw [ema_frob_drift_exact]
  have hsq : α * α ≤ 1 := rat_sq_le_one h0 h1
  have hnorm : (0 : Rat) ≤ frobNormSq (matSub Wcand Wanchor) := frobNormSq_nonneg _
  have hmul : (α * α) * frobNormSq (matSub Wcand Wanchor) ≤ 1 * frobNormSq (matSub Wcand Wanchor) :=
    Rat.mul_le_mul_of_nonneg_right hsq hnorm
  grind

/-- **Strict EMA Frobenius Drift Contraction (`0 ≤ α < 1` and `W_cand ≠ W_anchor`).** -/
theorem ema_frob_drift_strict_contraction {m n : Nat} (Wanchor Wcand : Mat m n) (α : Rat)
    (h0 : (0 : Rat) ≤ α) (h1 : α < 1) (hne : matSub Wcand Wanchor ≠ matZero m n) :
    frobNormSq (matSub (emaMerge Wanchor Wcand α) Wanchor) <
      frobNormSq (matSub Wcand Wanchor) := by
  rw [ema_frob_drift_exact]
  have hsq : α * α < 1 := rat_sq_lt_one h0 h1
  have hpos : (0 : Rat) < frobNormSq (matSub Wcand Wanchor) := frobNormSq_pos_of_ne_zero hne
  have hmul : (α * α) * frobNormSq (matSub Wcand Wanchor) < 1 * frobNormSq (matSub Wcand Wanchor) :=
    Rat.mul_lt_mul_of_pos_right hsq hpos
  grind

/-- **Combined WONM v3 Round Frobenius Contraction (Projection + EMA):**
    Every WONM v3 consolidated round satisfies the exact Pythagorean EMA identity and
    contracts Frobenius drift by at least factor `α² ≤ 1`. -/
theorem wonm_round_frob_contraction {m n : Nat} (W : Mat m n) (r : RoundSpec m n)
    (h0 : (0 : Rat) ≤ r.emaAlpha) (h1 : r.emaAlpha ≤ 1) :
    frobNormSq (matSub (applyRound W r) W) =
      (r.emaAlpha * r.emaAlpha) * frobNormSq r.projectedDelta ∧
    frobNormSq (matSub (applyRound W r) W) ≤
      (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta ∧
    frobNormSq (matSub (applyRound W r) W) ≤ frobNormSq r.rawDelta := by
  have hexact : frobNormSq (matSub (applyRound W r) W) =
      (r.emaAlpha * r.emaAlpha) * frobNormSq r.projectedDelta := by
    rw [applyRound_eq_add_consolidated, matSub_add_cancel]
    exact frobNormSq_scale r.emaAlpha r.projectedDelta
  have hproj : frobNormSq r.projectedDelta ≤ frobNormSq r.rawDelta :=
    frobNormSq_orthComp_le r.rawDelta r.basis r.orth
  have hsqNonneg : (0 : Rat) ≤ r.emaAlpha * r.emaAlpha := rat_sq_nonneg r.emaAlpha
  have hbound1 : (r.emaAlpha * r.emaAlpha) * frobNormSq r.projectedDelta ≤
      (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta :=
    Rat.mul_le_mul_of_nonneg_left hproj hsqNonneg
  have hbound2 : (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta ≤ frobNormSq r.rawDelta := by
    have hmul : (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta ≤ 1 * frobNormSq r.rawDelta :=
      Rat.mul_le_mul_of_nonneg_right (rat_sq_le_one h0 h1) (frobNormSq_nonneg r.rawDelta)
    grind
  refine ⟨hexact, ?_, ?_⟩
  · rw [hexact]; exact hbound1
  · rw [hexact]; exact Rat.le_trans hbound1 hbound2

/-- **Strict WONM v3 Round Frobenius Contraction:**
    Whenever `0 ≤ α < 1` and the raw update is nonzero, consolidated Frobenius drift is
    strictly smaller than the raw update's Frobenius drift. -/
theorem wonm_round_frob_strict_contraction {m n : Nat} (W : Mat m n) (r : RoundSpec m n)
    (h0 : (0 : Rat) ≤ r.emaAlpha) (h1 : r.emaAlpha < 1) (hne : r.rawDelta ≠ matZero m n) :
    frobNormSq (matSub (applyRound W r) W) < frobNormSq r.rawDelta := by
  have h := wonm_round_frob_contraction W r h0 (Rat.le_of_lt h1)
  have hsq : r.emaAlpha * r.emaAlpha < 1 := rat_sq_lt_one h0 h1
  have hpos : (0 : Rat) < frobNormSq r.rawDelta := frobNormSq_pos_of_ne_zero hne
  have hstrict : (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta < 1 * frobNormSq r.rawDelta :=
    Rat.mul_lt_mul_of_pos_right hsq hpos
  have hle : frobNormSq (matSub (applyRound W r) W) ≤
      (r.emaAlpha * r.emaAlpha) * frobNormSq r.rawDelta := h.2.1
  grind

/-- **Iterated Geometric EMA Contraction:**
    `k` successive EMA consolidations toward `W_anchor` contract squared Frobenius drift
    by exact geometric factor `(α²)^k`. -/
theorem iterEma_frob_drift_exact {m n : Nat} (k : Nat) (Wanchor Wcand : Mat m n) (α : Rat) :
    frobNormSq (matSub (iterEma k Wanchor Wcand α) Wanchor) =
      ratPow (α * α) k * frobNormSq (matSub Wcand Wanchor) := by
  induction k with
  | zero =>
    simp only [iterEma, ratPow]
    grind
  | succ j ih =>
    simp only [iterEma, ratPow]
    rw [ema_frob_drift_exact, ih]
    grind

end Moonshot1.WonmSubspace
