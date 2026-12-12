import Init

/-!
# Theorem 2: Pre-Patch-Calibrated Candidate Selection Theorem

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Formalizes a multi-candidate patch-selection tournament partitioned into:
- Security-specification checks `S`
- Benign-compatibility checks `B`

Proves:
(a) Uncalibrated benign checks that fail on the unpatched baseline inflict false benign
    penalties on every exact behavior-preserving fix, reject it under strict acceptance,
    and can invert tournament ranking to select a security-violating candidate over a
    valid behavior-preserving fix.
(b) Pre-patch baseline calibration (retaining only benign checks satisfied by the
    unpatched baseline: `B_cal = B.filter (passes baseline)`) eliminates ALL false
    benign penalties against every behavior-preserving fix, makes every valid
    behavior-preserving fix globally optimal (strictly beating every invalid candidate),
    eliminates ranking inversion, and strictly dominates uncalibrated selection whenever
    any baseline-incompatible benign check exists (both per-instance and at cohort level).
-/

set_option autoImplicit false

namespace Moonshot1.PrePatchSelection

/-! ### Patch-Selection Tournament Model -/

/-- A partitioned patch-verification suite over security checks `S` and benign checks `B`. -/
structure PatchSuite (Patch Check : Type) where
  baseline : Patch
  secChecks : List Check
  benChecks : List Check
  passes : Patch → Check → Bool
  secWeight : Nat
  benWeight : Nat

variable {Patch Check : Type}

/-- Pre-patch baseline calibration: retain ONLY benign checks satisfied by the unpatched baseline. -/
def calibratedBenChecks (suite : PatchSuite Patch Check) : List Check :=
  suite.benChecks.filter (suite.passes suite.baseline)

/-- Count of security checks passed by patch `p`. -/
def secPassed (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  suite.secChecks.countP (suite.passes p)

/-- Count of uncalibrated benign checks passed by patch `p`. -/
def rawBenPassed (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  suite.benChecks.countP (suite.passes p)

/-- Count of calibrated benign checks passed by patch `p`. -/
def calBenPassed (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  (calibratedBenChecks suite).countP (suite.passes p)

/-- Uncalibrated benign penalty: number of checks in `B` failed by `p`. -/
def rawBenPenalty (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  suite.benChecks.countP (fun b => !suite.passes p b)

/-- Calibrated benign penalty: number of baseline-passing checks in `B_cal` failed by `p`. -/
def calBenPenalty (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  (calibratedBenChecks suite).countP (fun b => !suite.passes p b)

/-- Number of baseline-incompatible benign checks in `B` (those already failing on `baseline`). -/
def baselineBrokenBenCount (suite : PatchSuite Patch Check) : Nat :=
  suite.benChecks.countP (fun b => !suite.passes suite.baseline b)

/-- Weighted tournament score under uncalibrated checks `S ∪ B`. -/
def uncalibratedScore (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  suite.secWeight * secPassed suite p + suite.benWeight * rawBenPassed suite p

/-- Weighted tournament score under pre-patch calibrated checks `S ∪ B_cal`. -/
def calibratedScore (suite : PatchSuite Patch Check) (p : Patch) : Nat :=
  suite.secWeight * secPassed suite p + suite.benWeight * calBenPassed suite p

/-- Strict pass acceptance under uncalibrated checks `S ∧ B`. -/
def uncalibratedAccept (suite : PatchSuite Patch Check) (p : Patch) : Bool :=
  suite.secChecks.all (suite.passes p) && suite.benChecks.all (suite.passes p)

/-- Strict pass acceptance under pre-patch calibrated checks `S ∧ B_cal`. -/
def calibratedAccept (suite : PatchSuite Patch Check) (p : Patch) : Bool :=
  suite.secChecks.all (suite.passes p) && (calibratedBenChecks suite).all (suite.passes p)

/-- A valid behavior-preserving fix satisfies every security specification check in `S`
    and preserves every benign check that passed on the unpatched baseline. -/
def IsBehaviorPreservingFix (suite : PatchSuite Patch Check) (p : Patch) : Prop :=
  (∀ s ∈ suite.secChecks, suite.passes p s = true) ∧
  (∀ b ∈ suite.benChecks, suite.passes suite.baseline b = true → suite.passes p b = true)

/-- An exact behavior-preserving fix satisfies every security check in `S` and reproduces
    the exact baseline pass/fail verdict on every benign check in `B`. -/
def IsExactBehaviorPreservingFix (suite : PatchSuite Patch Check) (p : Patch) : Prop :=
  (∀ s ∈ suite.secChecks, suite.passes p s = true) ∧
  (∀ b ∈ suite.benChecks, suite.passes p b = suite.passes suite.baseline b)

theorem exactFix_is_behaviorPreserving (suite : PatchSuite Patch Check) (p : Patch)
    (h : IsExactBehaviorPreservingFix suite p) : IsBehaviorPreservingFix suite p :=
  ⟨h.1, fun b hb hbase => by rw [h.2 b hb, hbase]⟩

/-! ### Tournament Winner Selection over Non-Empty Candidate Pools -/

/-- Select the highest-scoring candidate from a non-empty tournament pool `c :: cs`. -/
def selectBy (score : Patch → Nat) (head : Patch) (tail : List Patch) : Patch :=
  (head :: tail).maxOn score (List.cons_ne_nil _ _)

def selectUncalibrated (suite : PatchSuite Patch Check) (head : Patch) (tail : List Patch) : Patch :=
  selectBy (uncalibratedScore suite) head tail

def selectCalibrated (suite : PatchSuite Patch Check) (head : Patch) (tail : List Patch) : Patch :=
  selectBy (calibratedScore suite) head tail

theorem selectBy_mem (score : Patch → Nat) (head : Patch) (tail : List Patch) :
    selectBy score head tail ∈ head :: tail :=
  List.maxOn_mem

theorem selectBy_ge (score : Patch → Nat) (head : Patch) (tail : List Patch)
    (q : Patch) (hq : q ∈ head :: tail) :
    score q ≤ score (selectBy score head tail) := by
  letI : Std.IsLinearPreorder Nat := {
    le_refl := Nat.le_refl
    le_trans := fun _ _ _ => Nat.le_trans
    le_total := Nat.le_total }
  exact List.le_apply_maxOn_of_mem hq

/-! ### List Counting Helper Lemmas -/

private theorem countP_eq_zero_of_all {α : Type} (xs : List α) (f : α → Bool)
    (h : ∀ x ∈ xs, f x = true) : xs.countP (fun x => !f x) = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hx : f x = true := h x List.mem_cons_self
    have hrest := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp [hx, hrest]

private theorem countP_eq_length_of_all {α : Type} (xs : List α) (f : α → Bool)
    (h : ∀ x ∈ xs, f x = true) : xs.countP f = xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hx : f x = true := h x List.mem_cons_self
    have hrest := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp [hx, hrest]

private theorem countP_lt_length_of_exists_false {α : Type} (xs : List α) (f : α → Bool)
    (hex : ∃ x ∈ xs, f x = false) : xs.countP f < xs.length := by
  induction xs with
  | nil =>
    obtain ⟨_, hmem, _⟩ := hex
    cases hmem
  | cons x rest ih =>
    obtain ⟨y, hy, hfy⟩ := hex
    cases List.mem_cons.mp hy with
    | inl hxy =>
      subst hxy
      have hle : rest.countP f ≤ rest.length := List.countP_le_length
      simp [hfy]
      omega
    | inr hrest =>
      have hlt := ih ⟨y, hrest, hfy⟩
      cases hfx : f x <;> simp [hfx] <;> omega

private theorem countP_filter_le {α : Type} (xs : List α) (p q : α → Bool) :
    (xs.filter p).countP q ≤ xs.countP q := by
  induction xs with
  | nil => exact Nat.le_refl 0
  | cons x rest ih =>
    cases hp : p x <;> cases hq : q x <;> simp [hp, hq] <;> omega

private theorem countP_congr {α : Type} (xs : List α) (p q : α → Bool)
    (h : ∀ x ∈ xs, p x = q x) : xs.countP p = xs.countP q := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hx := h x List.mem_cons_self
    have hrest := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    simp only [List.countP_cons, hx, hrest]

/-! ### Part (b): Zero False Penalties, Global Optimality, and Elimination of Ranking Inversion -/

/-- **Theorem 2.1 (Elimination of False Benign Penalties):**
    Pre-patch baseline calibration assigns literal ZERO benign penalty and FULL
    calibrated benign score to EVERY valid behavior-preserving fix, and accepts it. -/
theorem calibrated_zero_false_penalty (suite : PatchSuite Patch Check) (p : Patch)
    (hfix : IsBehaviorPreservingFix suite p) :
    calBenPenalty suite p = 0 ∧
    calBenPassed suite p = (calibratedBenChecks suite).length ∧
    calibratedAccept suite p = true := by
  have hcal : ∀ b ∈ calibratedBenChecks suite, suite.passes p b = true := by
    intro b hb
    have hmem := List.mem_filter.mp hb
    exact hfix.2 b hmem.1 hmem.2
  refine ⟨countP_eq_zero_of_all _ _ hcal, countP_eq_length_of_all _ _ hcal, ?_⟩
  unfold calibratedAccept
  simp only [Bool.and_eq_true, List.all_eq_true]
  exact ⟨hfix.1, hcal⟩

/-- **Theorem 2.2 (Exact Characterization of Calibrated Acceptance):**
    A candidate patch passes pre-patch calibrated acceptance if and only if it is
    a valid behavior-preserving fix. -/
theorem calibratedAccept_iff_behaviorPreserving (suite : PatchSuite Patch Check) (p : Patch) :
    calibratedAccept suite p = true ↔ IsBehaviorPreservingFix suite p := by
  unfold calibratedAccept IsBehaviorPreservingFix calibratedBenChecks
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_filter]
  constructor
  · intro ⟨hsec, hben⟩
    exact ⟨hsec, fun b hb hbase => hben b ⟨hb, hbase⟩⟩
  · intro ⟨hsec, hben⟩
    exact ⟨hsec, fun b ⟨hb, hbase⟩ => hben b hb hbase⟩

/-- **Theorem 2.3 (Global Calibrated Optimality of Every Behavior-Preserving Fix):**
    Every valid behavior-preserving fix achieves the exact theoretical maximum calibrated
    tournament score, dominating every candidate weakly and strictly outscoring every
    invalid candidate (whenever `secWeight > 0` and `benWeight > 0`). -/
theorem calibrated_beats_any_invalid_candidate (suite : PatchSuite Patch Check) (p q : Patch)
    (hWsec : 0 < suite.secWeight) (hWben : 0 < suite.benWeight)
    (hfix : IsBehaviorPreservingFix suite p) :
    calibratedScore suite q ≤ calibratedScore suite p ∧
    (¬ IsBehaviorPreservingFix suite q → calibratedScore suite q < calibratedScore suite p) := by
  have hpSec : secPassed suite p = suite.secChecks.length :=
    countP_eq_length_of_all _ _ hfix.1
  have hpBen : calBenPassed suite p = (calibratedBenChecks suite).length :=
    (calibrated_zero_false_penalty suite p hfix).2.1
  have hqSecLe : secPassed suite q ≤ suite.secChecks.length := List.countP_le_length
  have hqBenLe : calBenPassed suite q ≤ (calibratedBenChecks suite).length := List.countP_le_length
  have hweak : calibratedScore suite q ≤ calibratedScore suite p := by
    unfold calibratedScore
    rw [hpSec, hpBen]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ hqSecLe) (Nat.mul_le_mul_left _ hqBenLe)
  refine ⟨hweak, ?_⟩
  intro hnotfix
  have hnotAcc : calibratedAccept suite q = false := by
    cases h : calibratedAccept suite q
    · rfl
    · exfalso; exact hnotfix ((calibratedAccept_iff_behaviorPreserving suite q).mp h)
  unfold calibratedAccept at hnotAcc
  cases hsecAll : suite.secChecks.all (suite.passes q)
  · have hex : ∃ s ∈ suite.secChecks, suite.passes q s = false := by
      have hne : ¬ ∀ s ∈ suite.secChecks, suite.passes q s = true := by
        intro hall
        have : suite.secChecks.all (suite.passes q) = true := List.all_eq_true.mpr hall
        rw [this] at hsecAll
        cases hsecAll
      -- Extract a witness from List.any
      have hany : suite.secChecks.any (fun s => !suite.passes q s) = true := by
        rw [List.any_eq_true]
        by_cases hfail : ∃ s ∈ suite.secChecks, suite.passes q s = false
        · obtain ⟨s, hs, hfs⟩ := hfail
          exact ⟨s, hs, by simp [hfs]⟩
        · exfalso
          apply hne
          intro s hs
          cases hps : suite.passes q s
          · exfalso; exact hfail ⟨s, hs, hps⟩
          · rfl
      obtain ⟨s, hs, hneg⟩ := List.any_eq_true.mp hany
      exact ⟨s, hs, by cases hps : suite.passes q s <;> simp_all⟩
    have hqSecLt : secPassed suite q < suite.secChecks.length :=
      countP_lt_length_of_exists_false _ _ hex
    unfold calibratedScore
    rw [hpSec, hpBen]
    have hm1 : suite.secWeight * secPassed suite q < suite.secWeight * suite.secChecks.length :=
      Nat.mul_lt_mul_of_pos_left hqSecLt hWsec
    have hm2 : suite.benWeight * calBenPassed suite q ≤
        suite.benWeight * (calibratedBenChecks suite).length :=
      Nat.mul_le_mul_left _ hqBenLe
    omega
  · simp only [hsecAll, Bool.true_and] at hnotAcc
    have hex : ∃ b ∈ calibratedBenChecks suite, suite.passes q b = false := by
      have hne : ¬ ∀ b ∈ calibratedBenChecks suite, suite.passes q b = true := by
        intro hall
        have : (calibratedBenChecks suite).all (suite.passes q) = true := List.all_eq_true.mpr hall
        rw [this] at hnotAcc
        cases hnotAcc
      by_cases hfail : ∃ b ∈ calibratedBenChecks suite, suite.passes q b = false
      · exact hfail
      · exfalso
        apply hne
        intro b hb
        cases hpb : suite.passes q b
        · exfalso; exact hfail ⟨b, hb, hpb⟩
        · rfl
    have hqBenLt : calBenPassed suite q < (calibratedBenChecks suite).length :=
      countP_lt_length_of_exists_false _ _ hex
    unfold calibratedScore
    rw [hpSec, hpBen]
    have hm1 : suite.secWeight * secPassed suite q ≤ suite.secWeight * suite.secChecks.length :=
      Nat.mul_le_mul_left _ hqSecLe
    have hm2 : suite.benWeight * calBenPassed suite q <
        suite.benWeight * (calibratedBenChecks suite).length :=
      Nat.mul_lt_mul_of_pos_left hqBenLt hWben
    omega

/-- **Theorem 2.4 (Tournament Safety & Zero Ranking Inversion under Calibration):**
    Whenever a candidate pool contains at least one valid behavior-preserving fix,
    pre-patch calibrated tournament selection ALWAYS selects a valid behavior-preserving fix
    (never inverted by any security-failing or regression-inducing candidate). -/
theorem calibrated_tournament_never_inverts (suite : PatchSuite Patch Check)
    (head : Patch) (tail : List Patch)
    (hWsec : 0 < suite.secWeight) (hWben : 0 < suite.benWeight)
    (hex : ∃ p ∈ head :: tail, IsBehaviorPreservingFix suite p) :
    IsBehaviorPreservingFix suite (selectCalibrated suite head tail) ∧
    calibratedAccept suite (selectCalibrated suite head tail) = true := by
  obtain ⟨p, hp, hfix⟩ := hex
  have hge : calibratedScore suite p ≤ calibratedScore suite (selectCalibrated suite head tail) :=
    selectBy_ge (calibratedScore suite) head tail p hp
  have hvalid : IsBehaviorPreservingFix suite (selectCalibrated suite head tail) := by
    by_cases hv : IsBehaviorPreservingFix suite (selectCalibrated suite head tail)
    · exact hv
    · exfalso
      have hlt := (calibrated_beats_any_invalid_candidate suite p
        (selectCalibrated suite head tail) hWsec hWben hfix).2 hv
      omega
  exact ⟨hvalid, (calibratedAccept_iff_behaviorPreserving suite _).mpr hvalid⟩

/-! ### Part (a) & Strict Dominance Whenever Any Baseline-Incompatible Benign Check Exists -/

/-- **Theorem 2.5 (Exact Uncalibrated False-Penalty & Rejection Law):**
    For any exact behavior-preserving fix `p`:
    1. Its uncalibrated benign penalty equals the EXACT count of baseline-incompatible
       benign checks (`baselineBrokenBenCount suite`).
    2. Whenever ANY baseline-incompatible benign check exists (`∃ b ∈ B, passes baseline b = false`),
       uncalibrated evaluation inflicts strictly positive false penalty (`0 < rawBenPenalty p`)
       and REJECTS `p` (`uncalibratedAccept p = false`), while calibrated evaluation gives
       ZERO penalty (`calBenPenalty p = 0`) and ACCEPTS `p` (`calibratedAccept p = true`). -/
theorem uncalibrated_false_penalty_and_rejection (suite : PatchSuite Patch Check) (p : Patch)
    (hexact : IsExactBehaviorPreservingFix suite p) :
    rawBenPenalty suite p = baselineBrokenBenCount suite ∧
    calBenPenalty suite p ≤ rawBenPenalty suite p ∧
    ((∃ b ∈ suite.benChecks, suite.passes suite.baseline b = false) →
      calBenPenalty suite p < rawBenPenalty suite p ∧
      uncalibratedAccept suite p = false ∧
      calibratedAccept suite p = true) := by
  have hpenEq : rawBenPenalty suite p = baselineBrokenBenCount suite := by
    unfold rawBenPenalty baselineBrokenBenCount
    exact countP_congr suite.benChecks _ _ (fun b hb => by rw [hexact.2 b hb])
  have hfix : IsBehaviorPreservingFix suite p := exactFix_is_behaviorPreserving suite p hexact
  have hcal := calibrated_zero_false_penalty suite p hfix
  refine ⟨hpenEq, by rw [hcal.1]; exact Nat.zero_le _, ?_⟩
  intro ⟨b, hb, hbf⟩
  have hpos : 0 < baselineBrokenBenCount suite := by
    unfold baselineBrokenBenCount
    exact List.countP_pos_iff.mpr ⟨b, hb, by simp [hbf]⟩
  have hrej : uncalibratedAccept suite p = false := by
    unfold uncalibratedAccept
    have hbenFalse : suite.benChecks.all (suite.passes p) = false := by
      cases hall : suite.benChecks.all (suite.passes p)
      · rfl
      · exfalso
        have htrue : suite.passes p b = true := List.all_eq_true.mp hall b hb
        rw [hexact.2 b hb, hbf] at htrue
        cases htrue
    simp [hbenFalse]
  exact ⟨by rw [hcal.1, hpenEq]; exact hpos, hrej, hcal.2.2⟩

/-- **Theorem 2.6 (General Uncalibrated Ranking Inversion Theorem):**
    In any suite where the number of baseline-incompatible benign checks passed by a flawed
    candidate `p_bad` outweighs its security/benign deficit under `(secWeight, benWeight)`,
    uncalibrated tournament selection STRICTLY INVERTS the ranking and selects `p_bad` over
    the valid behavior-preserving fix `p_fix`, while pre-patch calibrated selection strictly
    restores the correct ranking and selects `p_fix`. -/
theorem uncalibrated_ranking_inversion_cured (suite : PatchSuite Patch Check)
    (pFix pBad : Patch)
    (hWsec : 0 < suite.secWeight) (hWben : 0 < suite.benWeight)
    (hfix : IsBehaviorPreservingFix suite pFix)
    (hbad : ¬ IsBehaviorPreservingFix suite pBad)
    (hinvert : uncalibratedScore suite pFix < uncalibratedScore suite pBad) :
    selectUncalibrated suite pFix [pBad] = pBad ∧
    calibratedScore suite pBad < calibratedScore suite pFix ∧
    selectCalibrated suite pFix [pBad] = pFix := by
  have hcalStrict : calibratedScore suite pBad < calibratedScore suite pFix :=
    (calibrated_beats_any_invalid_candidate suite pFix pBad hWsec hWben hfix).2 hbad
  have hselUncal : selectUncalibrated suite pFix [pBad] = pBad := by
    have hmem : selectUncalibrated suite pFix [pBad] ∈ [pFix, pBad] :=
      selectBy_mem (uncalibratedScore suite) pFix [pBad]
    have hge : uncalibratedScore suite pBad ≤ uncalibratedScore suite (selectUncalibrated suite pFix [pBad]) :=
      selectBy_ge (uncalibratedScore suite) pFix [pBad] pBad (List.mem_cons_of_mem _ List.mem_cons_self)
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with hEq | hEq
    · rw [hEq] at hge; omega
    · exact hEq
  have hselCal : selectCalibrated suite pFix [pBad] = pFix := by
    have hmem : selectCalibrated suite pFix [pBad] ∈ [pFix, pBad] :=
      selectBy_mem (calibratedScore suite) pFix [pBad]
    have hge : calibratedScore suite pFix ≤ calibratedScore suite (selectCalibrated suite pFix [pBad]) :=
      selectBy_ge (calibratedScore suite) pFix [pBad] pFix List.mem_cons_self
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with hEq | hEq
    · exact hEq
    · rw [hEq] at hge; omega
  exact ⟨hselUncal, hcalStrict, hselCal⟩

/-! ### Weak Monotonicity & Strict Cohort Dominance -/

/-- Calibrated penalty never exceeds uncalibrated penalty, and every uncalibrated-accepted
    patch is also accepted after pre-patch baseline calibration. -/
theorem calibrated_weak_dominance (suite : PatchSuite Patch Check) (p : Patch) :
    calBenPenalty suite p ≤ rawBenPenalty suite p ∧
    (uncalibratedAccept suite p = true → calibratedAccept suite p = true) := by
  refine ⟨countP_filter_le suite.benChecks (suite.passes suite.baseline) (fun b => !suite.passes p b), ?_⟩
  intro hacc
  unfold uncalibratedAccept at hacc
  unfold calibratedAccept calibratedBenChecks
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_filter] at hacc ⊢
  exact ⟨hacc.1, fun b ⟨hb, _⟩ => hacc.2 b hb⟩

/-- A patch-repair benchmark task pairing a verification suite with a non-empty candidate pool. -/
structure TournamentTask (Patch Check : Type) where
  suite : PatchSuite Patch Check
  head : Patch
  tail : List Patch
  wSecPos : 0 < suite.secWeight
  wBenPos : 0 < suite.benWeight

/-- A task is solved by uncalibrated selection if the uncalibrated winner satisfies
    strict uncalibrated acceptance (hence is guaranteed valid). -/
def uncalibratedSolved (t : TournamentTask Patch Check) : Bool :=
  uncalibratedAccept t.suite (selectUncalibrated t.suite t.head t.tail)

/-- A task is solved by calibrated selection if the calibrated winner satisfies
    strict calibrated acceptance (equivalently, is a valid behavior-preserving fix). -/
def calibratedSolved (t : TournamentTask Patch Check) : Bool :=
  calibratedAccept t.suite (selectCalibrated t.suite t.head t.tail)

/-- Pre-patch calibrated tournament selection NEVER regresses on any task solved by
    uncalibrated selection. -/
theorem calibrated_no_task_regression (t : TournamentTask Patch Check)
    (h : uncalibratedSolved t = true) : calibratedSolved t = true := by
  have hcalAcc : calibratedAccept t.suite (selectUncalibrated t.suite t.head t.tail) = true :=
    (calibrated_weak_dominance t.suite _).2 h
  have hfix : IsBehaviorPreservingFix t.suite (selectUncalibrated t.suite t.head t.tail) :=
    (calibratedAccept_iff_behaviorPreserving t.suite _).mp hcalAcc
  have hmem : selectUncalibrated t.suite t.head t.tail ∈ t.head :: t.tail :=
    selectBy_mem _ _ _
  exact (calibrated_tournament_never_inverts t.suite t.head t.tail t.wSecPos t.wBenPos
    ⟨_, hmem, hfix⟩).2

/-- Uniform cohort pass rate over a finite list of tasks. -/
def cohortPassRate {α : Type} (cohort : List α) (solved : α → Bool) : Rat :=
  (cohort.countP solved : Rat) / (cohort.length : Rat)

private theorem countP_recovery_decomp {α : Type} (xs : List α) (before after : α → Bool)
    (hmono : ∀ x ∈ xs, before x = true → after x = true) :
    xs.countP after = xs.countP before + xs.countP (fun x => !before x && after x) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hrest := ih (fun y hy => hmono y (List.mem_cons_of_mem _ hy))
    have hx := hmono x List.mem_cons_self
    cases hb : before x <;> cases ha : after x <;>
      simp_all [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

/-- **Theorem 2.7 (Strict Cohort Dominance of Pre-Patch Baseline Calibration):**
    Across ANY benchmark cohort of patch-selection tournaments, pre-patch calibration:
    1. Never loses a single task solved by uncalibrated selection (`countP uncal ≤ countP cal`).
    2. Strictly increases BOTH the solved task count AND the rational cohort pass rate
       whenever at least one task in the cohort has a baseline-incompatible benign check
       that prevents uncalibrated acceptance while an exact behavior-preserving fix exists
       in the candidate pool. -/
theorem calibrated_strict_cohort_dominance
    (cohort : List (TournamentTask Patch Check))
    (hWitness : ∃ t ∈ cohort,
      (∃ b ∈ t.suite.benChecks, t.suite.passes t.suite.baseline b = false) ∧
      (∀ q ∈ t.head :: t.tail,
        ∀ b ∈ t.suite.benChecks, t.suite.passes t.suite.baseline b = false →
          t.suite.passes q b = false) ∧
      (∃ p ∈ t.head :: t.tail, IsExactBehaviorPreservingFix t.suite p)) :
    cohort.countP uncalibratedSolved < cohort.countP calibratedSolved ∧
    cohortPassRate cohort uncalibratedSolved < cohortPassRate cohort calibratedSolved := by
  obtain ⟨t, ht, ⟨b, hb, hbf⟩, hNoHack, ⟨p, hp, hexact⟩⟩ := hWitness
  have hcalWin : calibratedSolved t = true :=
    (calibrated_tournament_never_inverts t.suite t.head t.tail t.wSecPos t.wBenPos
      ⟨p, hp, exactFix_is_behaviorPreserving t.suite p hexact⟩).2
  have huncalFail : uncalibratedSolved t = false := by
    unfold uncalibratedSolved uncalibratedAccept
    have hmem : selectUncalibrated t.suite t.head t.tail ∈ t.head :: t.tail :=
      selectBy_mem _ _ _
    have hfailB : t.suite.passes (selectUncalibrated t.suite t.head t.tail) b = false :=
      hNoHack _ hmem b hb hbf
    have hallFalse : t.suite.benChecks.all
        (t.suite.passes (selectUncalibrated t.suite t.head t.tail)) = false := by
      cases hall : t.suite.benChecks.all
          (t.suite.passes (selectUncalibrated t.suite t.head t.tail))
      · rfl
      · exfalso
        have htrue := List.all_eq_true.mp hall b hb
        rw [hfailB] at htrue
        cases htrue
    simp [hallFalse]
  have hdecomp := countP_recovery_decomp cohort uncalibratedSolved calibratedSolved
    (fun q _ => calibrated_no_task_regression q)
  have hrecPos : 0 < cohort.countP (fun q => !uncalibratedSolved q && calibratedSolved q) :=
    List.countP_pos_iff.mpr ⟨t, ht, by simp [huncalFail, hcalWin]⟩
  have hlt : cohort.countP uncalibratedSolved < cohort.countP calibratedSolved := by omega
  have hlenPos : (0 : Rat) < (cohort.length : Rat) :=
    Rat.natCast_pos.mpr (List.length_pos_of_mem ht)
  exact ⟨hlt, Rat.mul_lt_mul_of_pos_right (Rat.natCast_lt_natCast.mpr hlt)
    (Rat.inv_pos.mpr hlenPos)⟩

end Moonshot1.PrePatchSelection
