import Moonshot1Theory.WonmSubspace
import Moonshot1Theory.PrePatchSelection
import Moonshot1Theory.HardNegativePreference

/-!
# Concrete Non-Vacuity Witnesses (`Moonshot1Theory.Witness`)

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Instantiates each of the three Moonshot 1 theorems on concrete rational and discrete models
to prove every hypothesis is simultaneously satisfiable and every strict separation holds.
-/

set_option autoImplicit false

namespace Moonshot1.Witness

open Moonshot1.LinAlg
open Moonshot1.WonmSubspace
open Moonshot1.PrePatchSelection
open Moonshot1.HardNegativePreference

/-! ### Witness 1: Iterative WONM v3 Multi-Round Subspace Preservation + EMA Contraction -/

private def e0 : Vec 3 := fun i => if i.val = 0 then 1 else 0
private def e1 : Vec 3 := fun i => if i.val = 1 then 1 else 0

private def QcalW : Mat 3 1 := fun i _ => e0 i
private def Qprior1W : Mat 3 1 := fun i _ => e1 i
private def Qmerged2W : Mat 3 2 := fun i j => if j.val = 0 then e0 i else e1 i

private theorem QcalW_orth : IsOrthBasis QcalW := by
  constructor
  · intro r
    match r with
    | ⟨0, _⟩ =>
      have h : gramDiag QcalW ⟨0, by decide⟩ = 1 := by
        simp [gramDiag, normSq, dot, finSum, matCol, QcalW, e0]; grind
      rw [h]; grind
  · intro r s hne
    match r, s with
    | ⟨0, _⟩, ⟨0, _⟩ => exact absurd rfl hne

private theorem Qmerged2W_orth : IsOrthBasis Qmerged2W := by
  constructor
  · intro r
    match r with
    | ⟨0, _⟩ =>
      have h : gramDiag Qmerged2W ⟨0, by decide⟩ = 1 := by
        simp [gramDiag, normSq, dot, finSum, matCol, Qmerged2W, e0]; grind
      rw [h]; grind
    | ⟨1, _⟩ =>
      have h : gramDiag Qmerged2W ⟨1, by decide⟩ = 1 := by
        simp [gramDiag, normSq, dot, finSum, matCol, Qmerged2W, e1]; grind
      rw [h]; grind
  · intro r s hne
    match r, s with
    | ⟨0, _⟩, ⟨0, _⟩ => exact absurd rfl hne
    | ⟨1, _⟩, ⟨1, _⟩ => exact absurd rfl hne
    | ⟨0, _⟩, ⟨1, _⟩ =>
      simp [dot, finSum, matCol, Qmerged2W, e0, e1]; grind
    | ⟨1, _⟩, ⟨0, _⟩ =>
      simp [dot, finSum, matCol, Qmerged2W, e0, e1]; grind

private def W0W : Mat 2 3 := fun i j =>
  if i.val = 0 then (j.val : Rat) + 1 else 2

private def rawDelta1W : Mat 2 3 := fun _ j =>
  if j.val = 0 then 5 else if j.val = 1 then 10 else 0

private def rawDelta2W : Mat 2 3 := fun _ j =>
  if j.val = 0 then 3 else if j.val = 1 then 4 else 20

private def round1W : RoundSpec 2 3 where
  rank := 1
  basis := QcalW
  orth := QcalW_orth
  rawDelta := rawDelta1W
  emaAlpha := 4 / 5

private def round2W : RoundSpec 2 3 where
  rank := 2
  basis := Qmerged2W
  orth := Qmerged2W_orth
  rawDelta := rawDelta2W
  emaAlpha := 17 / 20

private theorem QcalW_inc_r1 : SubspaceIncluded QcalW round1W.basis :=
  ⟨matId 1, (matMul_id_right QcalW).symm⟩

private theorem QcalW_inc_r2 : SubspaceIncluded QcalW round2W.basis := by
  refine ⟨fun i _ => if i.val = 0 then 1 else 0, ?_⟩
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => simp only [QcalW, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind
  | ⟨1, _⟩, ⟨0, _⟩ => simp only [QcalW, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind
  | ⟨2, _⟩, ⟨0, _⟩ => simp only [QcalW, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind

private theorem Qprior1W_inc_r2 : SubspaceIncluded Qprior1W round2W.basis := by
  refine ⟨fun i _ => if i.val = 1 then 1 else 0, ?_⟩
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => simp only [Qprior1W, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind
  | ⟨1, _⟩, ⟨0, _⟩ => simp only [Qprior1W, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind
  | ⟨2, _⟩, ⟨0, _⟩ => simp only [Qprior1W, matMul, round2W, Qmerged2W, finSum, e0, e1]; grind

private def priorBasesW : Fin 1 → Sigma (fun k => Mat 3 k) := fun _ => ⟨1, Qprior1W⟩

/-- Concrete 2-round WONM v3 witness (`α₁ = 4/5`, `α₂ = 17/20 = 0.85`):
    - Calibration direction `e0` has exact zero drift across both rounds (`W_2 e0 = W_0 e0`).
    - Round-1 learned direction `e1` strictly changes in Round 1 (`W_1 e1 ≠ W_0 e1`) and is
      preserved with exact zero drift across Round 2 (`W_2 e1 = W_1 e1`).
    - Round 2 achieves strict Frobenius drift contraction (`‖W_2 - W_1‖_F² < ‖Δ_2^raw‖_F²`). -/
theorem wonm_multiRound_ema_witness :
    matVec (applyRounds W0W [round1W, round2W]) e0 = matVec W0W e0 ∧
    matVec (applyRounds W0W [round1W, round2W]) e1 = matVec (applyRounds W0W [round1W]) e1 ∧
    matVec (applyRounds W0W [round1W]) e1 ≠ matVec W0W e1 ∧
    frobNormSq (matSub (applyRound (applyRounds W0W [round1W]) round2W)
                       (applyRounds W0W [round1W])) < frobNormSq round2W.rawDelta := by
  have hCalAll : ∀ r ∈ [round1W] ++ [round2W], SubspaceIncluded QcalW r.basis := by
    intro r hr
    simp only [List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · exact QcalW_inc_r1
    · exact QcalW_inc_r2
  have hPriorFut : ∀ p : Fin 1, ∀ r ∈ [round2W], SubspaceIncluded (priorBasesW p).2 r.basis := by
    intro p r hr
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    subst hr
    exact Qprior1W_inc_r2
  have hSim := multiRound_simultaneous_subspace_preservation W0W QcalW
    priorBasesW [round1W] [round2W] hCalAll hPriorFut
  have he0 : InSpan QcalW e0 := inSpan_col QcalW ⟨0, by decide⟩
  have he1 : InSpan (priorBasesW ⟨0, by decide⟩).2 e1 := inSpan_col Qprior1W ⟨0, by decide⟩
  have hlearn : matVec (applyRounds W0W [round1W]) e1 ≠ matVec W0W e1 := by
    have hQt_e1 : matVec (matTranspose QcalW) e1 = vecZero 1 := by
      funext r
      match r with
      | ⟨0, _⟩ => simp [matVec, matTranspose, finSum, QcalW, e0, e1, vecZero]; grind
    have hPe1 : matVec (orthCompProj QcalW) e1 = e1 := by
      unfold orthCompProj orthProj
      rw [matVec_sub_mat, matVec_id, matVec_matMul, matVec_matMul, hQt_e1,
          matVec_zero_vec, matVec_zero_vec]
      funext i; unfold vecSub vecZero; grind
    have hDelta1 : matVec round1W.consolidatedDelta e1 ⟨0, by decide⟩ = 8 := by
      unfold RoundSpec.consolidatedDelta RoundSpec.projectedDelta
      rw [matVec_scale_mat, matVec_matMul]
      change round1W.emaAlpha * matVec round1W.rawDelta (matVec (orthCompProj QcalW) e1) ⟨0, by decide⟩ = 8
      rw [hPe1]
      have hraw : matVec round1W.rawDelta e1 ⟨0, by decide⟩ = 10 := by
        simp [round1W, rawDelta1W, matVec, finSum, e1]; grind
      rw [hraw]
      simp only [round1W]
      grind
    intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp only [applyRounds, applyRound_eq_add_consolidated, matVec_add_mat, vecAdd] at h0
    rw [hDelta1] at h0
    grind
  have hne2 : round2W.rawDelta ≠ matZero 2 3 := by
    intro heq
    have h0 := congrFun (congrFun heq ⟨0, by decide⟩) ⟨2, by decide⟩
    simp only [round2W, rawDelta2W, matZero] at h0
    grind
  have hcontract := wonm_round_frob_strict_contraction (applyRounds W0W [round1W]) round2W
    (by simp only [round2W]; grind) (by simp only [round2W]; grind) hne2
  exact ⟨hSim.1 e0 he0, hSim.2.1 ⟨0, by decide⟩ e1 he1, hlearn, hcontract⟩

/-! ### Witness 2: Uncalibrated Ranking Inversion Cured by Pre-Patch Calibration -/

inductive WitnessPatch where
  | baseline
  | validFix
  | securityHack
  deriving DecidableEq

inductive WitnessCheck where
  | sec0
  | benGood
  | benStale1
  | benStale2
  deriving DecidableEq

private def witnessSuite : PatchSuite WitnessPatch WitnessCheck where
  baseline := .baseline
  secChecks := [.sec0]
  benChecks := [.benGood, .benStale1, .benStale2]
  passes := fun p c =>
    match p, c with
    | .baseline, .benGood => true
    | .baseline, _ => false
    | .validFix, .sec0 => true
    | .validFix, .benGood => true
    | .validFix, _ => false
    | .securityHack, .sec0 => false
    | .securityHack, .benGood => true
    | .securityHack, .benStale1 => true
    | .securityHack, .benStale2 => true
  secWeight := 1
  benWeight := 1

private def cleanSuite : PatchSuite WitnessPatch WitnessCheck where
  baseline := .baseline
  secChecks := [.sec0]
  benChecks := [.benGood]
  passes := witnessSuite.passes
  secWeight := 1
  benWeight := 1

private def inversionTask : TournamentTask WitnessPatch WitnessCheck :=
  ⟨witnessSuite, .validFix, [.securityHack], by decide, by decide⟩

private def cleanTask : TournamentTask WitnessPatch WitnessCheck :=
  ⟨cleanSuite, .validFix, [.securityHack], by decide, by decide⟩

/-- Concrete patch-selection tournament witness:
    - Uncalibrated selection inverts ranking (`score(validFix) = 2 < 3 = score(securityHack)`),
      picks `.securityHack` over `.validFix`, and rejects `.validFix` with false penalty `2`.
    - Pre-patch baseline calibration drops `.benStale1`, `.benStale2`, gives `.validFix`
      zero penalty (`0`), strictly outscores `.securityHack` (`1 < 2`), selects `.validFix`,
      and lifts the 2-task cohort pass rate from `1/2` to `1`. -/
theorem prePatch_ranking_inversion_witness :
    uncalibratedScore witnessSuite .validFix < uncalibratedScore witnessSuite .securityHack ∧
    selectUncalibrated witnessSuite .validFix [.securityHack] = .securityHack ∧
    uncalibratedAccept witnessSuite .validFix = false ∧
    rawBenPenalty witnessSuite .validFix = 2 ∧
    calBenPenalty witnessSuite .validFix = 0 ∧
    calibratedScore witnessSuite .securityHack < calibratedScore witnessSuite .validFix ∧
    selectCalibrated witnessSuite .validFix [.securityHack] = .validFix ∧
    calibratedAccept witnessSuite .validFix = true ∧
    cohortPassRate [inversionTask, cleanTask] uncalibratedSolved = 1 / 2 ∧
    cohortPassRate [inversionTask, cleanTask] calibratedSolved = 1 := by
  have hu : [inversionTask, cleanTask].countP uncalibratedSolved = 1 := by decide
  have hc : [inversionTask, cleanTask].countP calibratedSolved = 2 := by decide
  refine ⟨by decide, by decide, by decide, by decide, by decide,
          by decide, by decide, by decide, ?_, ?_⟩
  · rw [cohortPassRate, hu]; rfl
  · rw [cohortPassRate, hc]; exact Rat.mul_inv_cancel 2 (by decide)

/-! ### Witness 3: Verified Hard-Negative Preference Separation & Equal-KL Dominance -/

private def prefProbW : PrefProblem 3 where
  w := fun _ => 1
  wPos := fun _ => by grind
  refLogProb := fun i =>
    if i.val = 0 then 0 else if i.val = 1 then 1 / 2 else -2
  idxPos := ⟨0, by decide⟩
  idxHard := ⟨1, by decide⟩
  idxDeg := ⟨2, by decide⟩
  posNeHard := by decide
  posNeDeg := by decide
  hardNeDeg := by decide

/-- Concrete KL-regularized preference witness (`η = 1`, `λ = 2`, `κ = 1/4`):
    - Under reference policy, `y-_hard` is preferred over `y+` (`M_ref = -1/2 < 0`), while
      degenerate `y-_deg` is already far below `y+` (`M_ref_deg = 2 > 0`).
    - Degenerate-negative DPO (`ρ = 0`) only reaches `M = 0` (still fails to prefer `y+`!),
      consuming KL budget `1/4`.
    - Execution-verified hard-negative DPO (`ρ = 1`) achieves `M = 1/2 > 0` (flips the
      ranking cleanly to `y+`!) at the EXACT SAME KL cost `1/4 ≤ 1/4`.
    - At equal KL budget `κ = 1/4`, `budgetedMarginGainSq(ρ = 0) = 1/4 < 1 = budgetedMarginGainSq(ρ = 1)`. -/
theorem hardNegative_kl_dominance_witness :
    refHardMargin prefProbW < 0 ∧
    0 < refDegMargin prefProbW ∧
    klCost prefProbW (optDelta prefProbW 1 2 0) = 1 / 4 ∧
    klCost prefProbW (optDelta prefProbW 1 2 1) = 1 / 4 ∧
    hardMargin prefProbW (optDelta prefProbW 1 2 0) = 0 ∧
    hardMargin prefProbW (optDelta prefProbW 1 2 1) = 1 / 2 ∧
    budgetedMarginGainSq prefProbW (1 / 4) 0 < budgetedMarginGainSq prefProbW (1 / 4) 1 := by
  have hLam : (0 : Rat) < 2 := by grind
  have h1 : refHardMargin prefProbW < 0 := by
    simp only [refHardMargin, prefProbW]; grind
  have h2 : (0 : Rat) < refDegMargin prefProbW := by
    simp only [refDegMargin, prefProbW]; grind
  have h3 : klCost prefProbW (optDelta prefProbW 1 2 0) = 1 / 4 := by
    rw [optDelta_klCost_exact prefProbW 1 2 0 hLam]
    simp only [prefProbW]; grind
  have h4 : klCost prefProbW (optDelta prefProbW 1 2 1) = 1 / 4 := by
    rw [optDelta_klCost_exact prefProbW 1 2 1 hLam]
    simp only [prefProbW]; grind
  have h5 : hardMargin prefProbW (optDelta prefProbW 1 2 0) = 0 := by
    rw [optDelta_hardMargin prefProbW 1 2 0 hLam]
    simp only [refHardMargin, prefProbW]; grind
  have h6 : hardMargin prefProbW (optDelta prefProbW 1 2 1) = 1 / 2 := by
    rw [optDelta_hardMargin prefProbW 1 2 1 hLam]
    simp only [refHardMargin, prefProbW]; grind
  have h7 : budgetedMarginGainSq prefProbW (1 / 4) 0 < budgetedMarginGainSq prefProbW (1 / 4) 1 :=
    equal_kl_budget_strict_dominance prefProbW (1 / 4) 0 (by grind) (by grind)
  exact ⟨h1, h2, h3, h4, h5, h6, h7⟩

end Moonshot1.Witness
