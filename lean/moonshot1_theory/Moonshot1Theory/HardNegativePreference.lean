import Moonshot1Theory.LinAlg

/-!
# Theorem 3: Verified Hard-Negative Preference Separation Theorem

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Formalizes execution-verified preference optimization contrasting verified valid fixes
(`idxPos`) against syntactically valid failing candidate patches (`idxHard`) versus
degenerate/empty negatives (`idxDeg`), under quadratic Fisher / KL regularization:
  `klCost w Δ = (1/2) * ∑_i w_i * Δ_i²`
where `Δ_i = ℓ_θ(y_i) - ℓ_ref(y_i)` is the log-likelihood ratio shift of candidate `i`.

Proves:
1. Exact global optimality of the closed-form KL-regularized preference update `optDelta`
   via algebraic sum-of-squares completion (zero calculus axioms).
2. Exact KL-divergence certificate bounding `klCost w (optDelta ρ)` uniformly for all
   hard-negative mixture weights `ρ ∈ [0, 1]`.
3. **Strict Monotonic Margin Dominance in Hard-Negative Fraction `ρ`:**
   For fixed KL regularization `λ > 0` and preference strength `η > 0`, the true separation
   margin `M_θ(y+, y-_hard)` is strictly monotonically increasing in `ρ ∈ [0, 1]`, with exact
   advantage `η / (λ * w_hard) > 0` of verified hard negatives (`ρ = 1`) over degenerate/empty
   negatives (`ρ = 0`).
4. **Universal Equal-KL-Budget Strict Margin Dominance:**
   Even when a degenerate/mixed trainer (`ρ < 1`) rescales its preference step size to consume
   the EXACT SAME KL budget `κ > 0`, pure verified hard-negative optimization (`ρ = 1`) strictly
   maximizes the squared true separation margin `(ΔM_budget)²` for ALL positive weights
   `w_pos, w_hard, w_deg > 0` (exact algebraic Cauchy-Schwarz surplus).
5. **Monotonic Preference Loss & Ranking-Flip Recovery:**
   Transfers strict margin dominance to ANY strictly decreasing pairwise loss (e.g., DPO
   logistic loss) and proves exact conditions under which hard-negative training flips the
   policy from preferring a syntactically valid failing patch to preferring the verified fix.
-/

set_option autoImplicit false

namespace Moonshot1.HardNegativePreference

open Moonshot1.LinAlg

/-! ### Execution-Verified Preference Environment -/

/-- A finite execution-verified preference problem over `n` distinct candidate patches
    with positive Fisher/reference weights `w : Fin n → Rat`, reference log-probabilities
    `refLogProb : Fin n → Rat`, and three distinct distinguished candidate roles:
    - `idxPos`: verified valid fix (passes security + calibrated benign checks)
    - `idxHard`: syntactically valid failing candidate patch (hard negative)
    - `idxDeg`: degenerate / empty / unparseable candidate patch (degenerate negative) -/
structure PrefProblem (n : Nat) where
  w : Vec n
  wPos : ∀ i : Fin n, (0 : Rat) < w i
  refLogProb : Vec n
  idxPos : Fin n
  idxHard : Fin n
  idxDeg : Fin n
  posNeHard : idxPos ≠ idxHard
  posNeDeg : idxPos ≠ idxDeg
  hardNeDeg : idxHard ≠ idxDeg

variable {n : Nat}

/-- Quadratic Fisher / second-order KL divergence cost `(1/2) ∑_i w_i Δ_i²`. -/
def klCost (P : PrefProblem n) (Δ : Vec n) : Rat :=
  (1 / 2 : Rat) * finSum n (fun i => P.w i * (Δ i * Δ i))

/-- Policy log-probability under log-ratio shift `Δ`: `ℓ_θ(i) = ℓ_ref(i) + Δ_i`. -/
def policyLogProb (P : PrefProblem n) (Δ : Vec n) (i : Fin n) : Rat :=
  P.refLogProb i + Δ i

/-- True separation margin between the verified valid fix `y+` and the syntactically valid
    failing hard negative `y-_hard`: `M_θ(y+, y-_hard) = ℓ_θ(y+) - ℓ_θ(y-_hard)`. -/
def hardMargin (P : PrefProblem n) (Δ : Vec n) : Rat :=
  policyLogProb P Δ P.idxPos - policyLogProb P Δ P.idxHard

/-- Initial reference separation margin `M_ref(y+, y-_hard)`. -/
def refHardMargin (P : PrefProblem n) : Rat :=
  P.refLogProb P.idxPos - P.refLogProb P.idxHard

/-- Reference separation margin against the degenerate negative `M_ref(y+, y-_deg)`. -/
def refDegMargin (P : PrefProblem n) : Rat :=
  P.refLogProb P.idxPos - P.refLogProb P.idxDeg

/-- Margin gain induced by shift `Δ` on `(y+, y-_hard)`. -/
def hardMarginGain (P : PrefProblem n) (Δ : Vec n) : Rat :=
  Δ P.idxPos - Δ P.idxHard

/-- Exact decomposition `M_θ(y+, y-_hard) = M_ref(y+, y-_hard) + ΔM_θ(y+, y-_hard)`. -/
theorem hardMargin_eq_ref_add_gain (P : PrefProblem n) (Δ : Vec n) :
    hardMargin P Δ = refHardMargin P + hardMarginGain P Δ := by
  unfold hardMargin refHardMargin hardMarginGain policyLogProb
  grind

/-- When syntactically valid failing patches have higher reference log-probability than
    degenerate/empty patches, the reference margin against hard negatives is strictly tighter. -/
theorem hard_negative_tighter_than_degenerate (P : PrefProblem n)
    (hPlausible : P.refLogProb P.idxDeg < P.refLogProb P.idxHard) :
    refHardMargin P < refDegMargin P := by
  unfold refHardMargin refDegMargin
  grind

/-! ### KL-Regularized Mixture Preference Objective & Exact Global Optimizer -/

/-- Preference coefficient vector for mixture fraction `ρ ∈ [0, 1]` of verified hard negatives
    vs `(1 - ρ)` degenerate negatives:
    `coeff ρ i = +η` at `idxPos`, `-ρ η` at `idxHard`, `-(1 - ρ) η` at `idxDeg`, `0` else. -/
def prefCoeff (P : PrefProblem n) (η ρ : Rat) (i : Fin n) : Rat :=
  if i = P.idxPos then η
  else if i = P.idxHard then -(ρ * η)
  else if i = P.idxDeg then -((1 - ρ) * η)
  else 0

/-- KL-regularized preference optimization objective with preference strength `η > 0`,
    hard-negative fraction `ρ ∈ [0, 1]`, and KL regularization weight `λ > 0`:
    `J_ρ(Δ) = η [ ρ (Δ_+ - Δ_hard) + (1 - ρ) (Δ_+ - Δ_deg) ] - λ * klCost(Δ)`. -/
def prefObjective (P : PrefProblem n) (η lam ρ : Rat) (Δ : Vec n) : Rat :=
  η * (ρ * (Δ P.idxPos - Δ P.idxHard) + (1 - ρ) * (Δ P.idxPos - Δ P.idxDeg)) -
    lam * klCost P Δ

/-- Closed-form unique global maximizer `Δ*_ρ` of `prefObjective P η lam ρ`. -/
def optDelta (P : PrefProblem n) (η lam ρ : Rat) (i : Fin n) : Rat :=
  prefCoeff P η ρ i / (lam * P.w i)

private theorem rat_ne_zero_of_pos {a : Rat} (h : (0 : Rat) < a) : a ≠ 0 := by
  intro hz; rw [hz] at h; exact Rat.lt_irrefl h

private theorem rat_mul_inv {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = b⁻¹ * a⁻¹ := by
  have hab : a * b ≠ 0 := by
    intro hz
    have h1 : a⁻¹ * (a * b) = a⁻¹ * 0 := congrArg (fun x => a⁻¹ * x) hz
    have h2 : a⁻¹ * a = 1 := by rw [Rat.mul_comm, Rat.mul_inv_cancel a ha]
    have h3 : b = 0 := by
      calc
        b = 1 * b := by grind
        _ = (a⁻¹ * a) * b := by rw [h2]
        _ = a⁻¹ * (a * b) := by grind
        _ = a⁻¹ * 0 := h1
        _ = 0 := by grind
    exact hb h3
  have hL : (a * b) * (a * b)⁻¹ = 1 := Rat.mul_inv_cancel _ hab
  have hR : (a * b) * (b⁻¹ * a⁻¹) = 1 := by
    calc
      (a * b) * (b⁻¹ * a⁻¹) = a * (b * b⁻¹) * a⁻¹ := by grind
      _ = a * 1 * a⁻¹ := by rw [Rat.mul_inv_cancel b hb]
      _ = a * a⁻¹ := by grind
      _ = 1 := Rat.mul_inv_cancel a ha
  calc
    (a * b)⁻¹ = 1 * (a * b)⁻¹ := by grind
    _ = ((a * b) * (b⁻¹ * a⁻¹)) * (a * b)⁻¹ := by rw [hR]
    _ = (b⁻¹ * a⁻¹) * ((a * b) * (a * b)⁻¹) := by grind
    _ = (b⁻¹ * a⁻¹) * 1 := by rw [hL]
    _ = b⁻¹ * a⁻¹ := by grind

private theorem prefLinear_eq_finSum (P : PrefProblem n) (η ρ : Rat) (Δ : Vec n) :
    η * (ρ * (Δ P.idxPos - Δ P.idxHard) + (1 - ρ) * (Δ P.idxPos - Δ P.idxDeg)) =
      finSum n (fun i => prefCoeff P η ρ i * Δ i) := by
  have hsplit : ∀ i : Fin n,
      prefCoeff P η ρ i * Δ i =
        (if i = P.idxPos then η * Δ P.idxPos else 0) +
        ((if i = P.idxHard then -(ρ * η) * Δ P.idxHard else 0) +
         (if i = P.idxDeg then -((1 - ρ) * η) * Δ P.idxDeg else 0)) := by
    intro i
    unfold prefCoeff
    by_cases h1 : i = P.idxPos
    · subst h1
      simp only [ite_true, P.posNeHard, P.posNeDeg, ite_false]
      grind
    · by_cases h2 : i = P.idxHard
      · subst h2
        simp only [h1, ite_false, ite_true, P.hardNeDeg]
        grind
      · by_cases h3 : i = P.idxDeg
        · subst h3
          simp only [h1, h2, ite_false, ite_true]
          grind
        · simp only [h1, h2, h3, ite_false]
          grind
  rw [finSum_congr hsplit, finSum_add, finSum_add,
      finSum_single, finSum_single, finSum_single]
  grind

/-- **Theorem 3.1 (Exact Global Optimality via Algebraic Sum-of-Squares Completion):**
    For any `λ > 0`, `optDelta P η lam ρ` is the exact global maximizer of the
    KL-regularized preference objective `prefObjective P η lam ρ`, with exact quadratic
    optimality gap `J(Δ*) - J(Δ) = λ * klCost(Δ - Δ*) ≥ 0`. -/
theorem optDelta_global_maximizer (P : PrefProblem n) (η lam ρ : Rat)
    (hLam : (0 : Rat) < lam) (Δ : Vec n) :
    prefObjective P η lam ρ (optDelta P η lam ρ) - prefObjective P η lam ρ Δ =
      lam * klCost P (vecSub Δ (optDelta P η lam ρ)) ∧
    prefObjective P η lam ρ Δ ≤ prefObjective P η lam ρ (optDelta P η lam ρ) := by
  have hCoord : ∀ i : Fin n,
      (prefCoeff P η ρ i * optDelta P η lam ρ i -
        (1 / 2 : Rat) * (lam * P.w i) * (optDelta P η lam ρ i * optDelta P η lam ρ i)) -
      (prefCoeff P η ρ i * Δ i -
        (1 / 2 : Rat) * (lam * P.w i) * (Δ i * Δ i)) =
      (1 / 2 : Rat) * (lam * P.w i) *
        ((Δ i - optDelta P η lam ρ i) * (Δ i - optDelta P η lam ρ i)) := by
    intro i
    have hlwPos : (0 : Rat) < lam * P.w i := Rat.mul_pos hLam (P.wPos i)
    have hlwNe : lam * P.w i ≠ 0 := rat_ne_zero_of_pos hlwPos
    unfold optDelta
    have hcancel : (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i)) = prefCoeff P η ρ i := by
      rw [Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm (lam * P.w i) (prefCoeff P η ρ i),
          Rat.mul_assoc, Rat.mul_inv_cancel _ hlwNe, Rat.mul_one]
    have hsub :
        (lam * P.w i) * ((Δ i - prefCoeff P η ρ i / (lam * P.w i)) *
          (Δ i - prefCoeff P η ρ i / (lam * P.w i))) =
        (lam * P.w i) * (Δ i * Δ i) - 2 * prefCoeff P η ρ i * Δ i +
          prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i)) := by
      have hexp :
          (lam * P.w i) * ((Δ i - prefCoeff P η ρ i / (lam * P.w i)) *
            (Δ i - prefCoeff P η ρ i / (lam * P.w i))) =
          (lam * P.w i) * (Δ i * Δ i) -
            2 * ((lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i))) * Δ i +
            ((lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i))) *
              (prefCoeff P η ρ i / (lam * P.w i)) := by grind
      rw [hexp, hcancel]
    have hoptSq :
        (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i) *
          (prefCoeff P η ρ i / (lam * P.w i))) =
        prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i)) := by
      calc
        (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i)))
          = ((lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i))) *
              (prefCoeff P η ρ i / (lam * P.w i)) := by grind
        _ = prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i)) := by rw [hcancel]
    calc
      (prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i)) -
        (1 / 2 : Rat) * (lam * P.w i) *
          (prefCoeff P η ρ i / (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i)))) -
      (prefCoeff P η ρ i * Δ i - (1 / 2 : Rat) * (lam * P.w i) * (Δ i * Δ i))
        = (prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i)) -
            (1 / 2 : Rat) * ((lam * P.w i) *
              (prefCoeff P η ρ i / (lam * P.w i) * (prefCoeff P η ρ i / (lam * P.w i))))) -
          (prefCoeff P η ρ i * Δ i - (1 / 2 : Rat) * (lam * P.w i) * (Δ i * Δ i)) := by grind
      _ = (1 / 2 : Rat) * ((lam * P.w i) * (Δ i * Δ i) - 2 * prefCoeff P η ρ i * Δ i +
            prefCoeff P η ρ i * (prefCoeff P η ρ i / (lam * P.w i))) := by rw [hoptSq]; grind
      _ = (1 / 2 : Rat) * ((lam * P.w i) *
            ((Δ i - prefCoeff P η ρ i / (lam * P.w i)) *
              (Δ i - prefCoeff P η ρ i / (lam * P.w i)))) := by rw [← hsub]
      _ = (1 / 2 : Rat) * (lam * P.w i) *
            ((Δ i - prefCoeff P η ρ i / (lam * P.w i)) *
              (Δ i - prefCoeff P η ρ i / (lam * P.w i))) := by grind
  have hObjRewrite : ∀ v : Vec n,
      prefObjective P η lam ρ v =
        finSum n (fun i => prefCoeff P η ρ i * v i -
          (1 / 2 : Rat) * (lam * P.w i) * (v i * v i)) := by
    intro v
    unfold prefObjective klCost
    rw [prefLinear_eq_finSum, finSum_sub, ← finSum_mul_left, ← finSum_mul_left]
    have hmul :
        finSum n (fun i => lam * ((1 / 2 : Rat) * (P.w i * (v i * v i)))) =
          finSum n (fun i => (1 / 2 : Rat) * (lam * P.w i) * (v i * v i)) :=
      finSum_congr (fun i => by grind)
    rw [← hmul]
  have hgap : prefObjective P η lam ρ (optDelta P η lam ρ) - prefObjective P η lam ρ Δ =
      lam * klCost P (vecSub Δ (optDelta P η lam ρ)) := by
    rw [hObjRewrite (optDelta P η lam ρ), hObjRewrite Δ, ← finSum_sub, finSum_congr hCoord]
    unfold klCost vecSub
    rw [← finSum_mul_left, ← finSum_mul_left]
    exact finSum_congr (fun i => by grind)
  have hklNonneg : (0 : Rat) ≤ klCost P (vecSub Δ (optDelta P η lam ρ)) := by
    unfold klCost
    have hsum : (0 : Rat) ≤ finSum n (fun i =>
        P.w i * (vecSub Δ (optDelta P η lam ρ) i * vecSub Δ (optDelta P η lam ρ) i)) :=
      finSum_nonneg (fun i => Rat.mul_nonneg (Rat.le_of_lt (P.wPos i)) (rat_sq_nonneg _))
    exact Rat.mul_nonneg (by grind) hsum
  have hgapNonneg : (0 : Rat) ≤ lam * klCost P (vecSub Δ (optDelta P η lam ρ)) :=
    Rat.mul_nonneg (Rat.le_of_lt hLam) hklNonneg
  refine ⟨hgap, ?_⟩
  grind

/-! ### Exact Formulas for Margin Gain and KL Cost at `optDelta` -/

theorem optDelta_at_pos (P : PrefProblem n) (η lam ρ : Rat) :
    optDelta P η lam ρ P.idxPos = η / (lam * P.w P.idxPos) := by
  unfold optDelta prefCoeff; simp

theorem optDelta_at_hard (P : PrefProblem n) (η lam ρ : Rat) :
    optDelta P η lam ρ P.idxHard = -(ρ * η) / (lam * P.w P.idxHard) := by
  unfold optDelta prefCoeff
  have hne : P.idxHard ≠ P.idxPos := Ne.symm P.posNeHard
  simp [hne]

theorem optDelta_at_deg (P : PrefProblem n) (η lam ρ : Rat) :
    optDelta P η lam ρ P.idxDeg = -((1 - ρ) * η) / (lam * P.w P.idxDeg) := by
  unfold optDelta prefCoeff
  have h1 : P.idxDeg ≠ P.idxPos := Ne.symm P.posNeDeg
  have h2 : P.idxDeg ≠ P.idxHard := Ne.symm P.hardNeDeg
  simp [h1, h2]

/-- Exact true separation margin gain under `optDelta P η lam ρ`:
    `ΔM_hard(ρ) = (η / λ) * (1 / w_pos + ρ / w_hard)`. -/
theorem optDelta_hardMarginGain (P : PrefProblem n) (η lam ρ : Rat) (hLam : (0 : Rat) < lam) :
    hardMarginGain P (optDelta P η lam ρ) =
      (η / lam) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) := by
  unfold hardMarginGain
  rw [optDelta_at_pos, optDelta_at_hard]
  have hlamNe : lam ≠ 0 := rat_ne_zero_of_pos hLam
  have hposNe : P.w P.idxPos ≠ 0 := rat_ne_zero_of_pos (P.wPos P.idxPos)
  have hhardNe : P.w P.idxHard ≠ 0 := rat_ne_zero_of_pos (P.wPos P.idxHard)
  simp only [Rat.div_def]
  rw [rat_mul_inv hlamNe hposNe, rat_mul_inv hlamNe hhardNe]
  grind

/-- Exact realized true separation margin `M_θ(y+, y-_hard)` at `optDelta P η lam ρ`. -/
theorem optDelta_hardMargin (P : PrefProblem n) (η lam ρ : Rat) (hLam : (0 : Rat) < lam) :
    hardMargin P (optDelta P η lam ρ) =
      refHardMargin P + (η / lam) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) := by
  rw [hardMargin_eq_ref_add_gain, optDelta_hardMarginGain P η lam ρ hLam]

/-- Exact KL cost of `optDelta P η lam ρ`:
    `klCost(Δ*_ρ) = (η² / (2 λ²)) * (1/w_pos + ρ²/w_hard + (1 - ρ)²/w_deg)`. -/
theorem optDelta_klCost_exact (P : PrefProblem n) (η lam ρ : Rat) (hLam : (0 : Rat) < lam) :
    klCost P (optDelta P η lam ρ) =
      ((η * η) / (2 * (lam * lam))) *
        ((P.w P.idxPos)⁻¹ + (ρ * ρ) * (P.w P.idxHard)⁻¹ +
          ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹) := by
  unfold klCost
  have hlamNe : lam ≠ 0 := rat_ne_zero_of_pos hLam
  have hlamSqNe : lam * lam ≠ 0 := rat_ne_zero_of_pos (Rat.mul_pos hLam hLam)
  have h2Ne : (2 : Rat) ≠ 0 := by decide
  have hinvLamSq : (lam * lam)⁻¹ = lam⁻¹ * lam⁻¹ := rat_mul_inv hlamNe hlamNe
  have hterm : ∀ i : Fin n,
      P.w i * (optDelta P η lam ρ i * optDelta P η lam ρ i) =
        (if i = P.idxPos then (η * η) / (lam * lam) * (P.w P.idxPos)⁻¹ else 0) +
        ((if i = P.idxHard then (η * η) / (lam * lam) * ((ρ * ρ) * (P.w P.idxHard)⁻¹) else 0) +
         (if i = P.idxDeg then
            (η * η) / (lam * lam) * (((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹) else 0)) := by
    intro i
    have hwNe : P.w i ≠ 0 := rat_ne_zero_of_pos (P.wPos i)
    have hwCancel : P.w i * (P.w i)⁻¹ = 1 := Rat.mul_inv_cancel _ hwNe
    by_cases h1 : i = P.idxPos
    · subst h1
      rw [optDelta_at_pos]
      simp only [ite_true, P.posNeHard, P.posNeDeg, ite_false, Rat.div_def]
      rw [rat_mul_inv hlamNe hwNe, hinvLamSq]
      calc
        P.w P.idxPos * (η * ((P.w P.idxPos)⁻¹ * lam⁻¹) * (η * ((P.w P.idxPos)⁻¹ * lam⁻¹)))
          = (P.w P.idxPos * (P.w P.idxPos)⁻¹) * ((η * η) * (lam⁻¹ * lam⁻¹) * (P.w P.idxPos)⁻¹) := by grind
        _ = 1 * ((η * η) * (lam⁻¹ * lam⁻¹) * (P.w P.idxPos)⁻¹) := by rw [hwCancel]
        _ = (η * η) * (lam⁻¹ * lam⁻¹) * (P.w P.idxPos)⁻¹ + (0 + 0) := by grind
    · by_cases h2 : i = P.idxHard
      · subst h2
        rw [optDelta_at_hard]
        simp only [h1, ite_false, ite_true, P.hardNeDeg, Rat.div_def]
        rw [rat_mul_inv hlamNe hwNe, hinvLamSq]
        calc
          P.w P.idxHard *
              (-(ρ * η) * ((P.w P.idxHard)⁻¹ * lam⁻¹) * (-(ρ * η) * ((P.w P.idxHard)⁻¹ * lam⁻¹)))
            = (P.w P.idxHard * (P.w P.idxHard)⁻¹) *
                ((η * η) * (lam⁻¹ * lam⁻¹) * ((ρ * ρ) * (P.w P.idxHard)⁻¹)) := by grind
          _ = 1 * ((η * η) * (lam⁻¹ * lam⁻¹) * ((ρ * ρ) * (P.w P.idxHard)⁻¹)) := by rw [hwCancel]
          _ = 0 + ((η * η) * (lam⁻¹ * lam⁻¹) * ((ρ * ρ) * (P.w P.idxHard)⁻¹) + 0) := by grind
      · by_cases h3 : i = P.idxDeg
        · subst h3
          rw [optDelta_at_deg]
          simp only [h1, h2, ite_false, ite_true, Rat.div_def]
          rw [rat_mul_inv hlamNe hwNe, hinvLamSq]
          calc
            P.w P.idxDeg *
                (-((1 - ρ) * η) * ((P.w P.idxDeg)⁻¹ * lam⁻¹) *
                  (-((1 - ρ) * η) * ((P.w P.idxDeg)⁻¹ * lam⁻¹)))
              = (P.w P.idxDeg * (P.w P.idxDeg)⁻¹) *
                  ((η * η) * (lam⁻¹ * lam⁻¹) * (((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹)) := by grind
            _ = 1 * ((η * η) * (lam⁻¹ * lam⁻¹) * (((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹)) := by
                rw [hwCancel]
            _ = 0 + (0 + (η * η) * (lam⁻¹ * lam⁻¹) * (((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹)) := by
                grind
        · unfold optDelta prefCoeff
          simp only [h1, h2, h3, ite_false, Rat.div_def]
          grind
  rw [finSum_congr hterm, finSum_add, finSum_add,
      finSum_single, finSum_single, finSum_single]
  simp only [Rat.div_def]
  rw [rat_mul_inv h2Ne hlamSqNe]
  grind

/-- **Theorem 3.2 (Uniform Bounded-KL Certificate across All Mixtures `ρ ∈ [0, 1]`):**
    For every hard-negative fraction `ρ ∈ [0, 1]`, the KL cost of `optDelta P η lam ρ`
    is bounded by `(η² / (2 λ²)) * (1/w_pos + 1/w_hard + 1/w_deg)`, and strictly satisfies
    `klCost P (optDelta P η lam ρ) ≤ κ` whenever `λ` meets the explicit trust-region bound. -/
theorem optDelta_klCost_bounded (P : PrefProblem n) (η lam ρ κ : Rat)
    (hLam : (0 : Rat) < lam) (hρ0 : (0 : Rat) ≤ ρ) (hρ1 : ρ ≤ 1)
    (hTrust : ((η * η) / (2 * (lam * lam))) *
      ((P.w P.idxPos)⁻¹ + (P.w P.idxHard)⁻¹ + (P.w P.idxDeg)⁻¹) ≤ κ) :
    klCost P (optDelta P η lam ρ) ≤ κ := by
  rw [optDelta_klCost_exact P η lam ρ hLam]
  have hρSq : ρ * ρ ≤ 1 := by
    have hmul : ρ * ρ ≤ ρ * 1 := Rat.mul_le_mul_of_nonneg_left hρ1 hρ0
    grind
  have h1mρSq : (1 - ρ) * (1 - ρ) ≤ 1 := by
    have h0 : (0 : Rat) ≤ 1 - ρ := by grind
    have h1 : 1 - ρ ≤ 1 := by grind
    have hmul : (1 - ρ) * (1 - ρ) ≤ (1 - ρ) * 1 := Rat.mul_le_mul_of_nonneg_left h1 h0
    grind
  have hHardInvPos : (0 : Rat) < (P.w P.idxHard)⁻¹ := Rat.inv_pos.mpr (P.wPos P.idxHard)
  have hDegInvPos : (0 : Rat) < (P.w P.idxDeg)⁻¹ := Rat.inv_pos.mpr (P.wPos P.idxDeg)
  have hH : (ρ * ρ) * (P.w P.idxHard)⁻¹ ≤ (P.w P.idxHard)⁻¹ := by
    have hm := Rat.mul_le_mul_of_nonneg_right hρSq (Rat.le_of_lt hHardInvPos)
    grind
  have hD : ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹ ≤ (P.w P.idxDeg)⁻¹ := by
    have hm := Rat.mul_le_mul_of_nonneg_right h1mρSq (Rat.le_of_lt hDegInvPos)
    grind
  have hSumLe :
      (P.w P.idxPos)⁻¹ + (ρ * ρ) * (P.w P.idxHard)⁻¹ + ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹ ≤
      (P.w P.idxPos)⁻¹ + (P.w P.idxHard)⁻¹ + (P.w P.idxDeg)⁻¹ := by grind
  have hFacNonneg : (0 : Rat) ≤ (η * η) / (2 * (lam * lam)) := by
    rw [Rat.div_def]
    have hdenPos : (0 : Rat) < 2 * (lam * lam) :=
      Rat.mul_pos (by decide) (Rat.mul_pos hLam hLam)
    exact Rat.mul_nonneg (rat_sq_nonneg η) (Rat.le_of_lt (Rat.inv_pos.mpr hdenPos))
  have hLe := Rat.mul_le_mul_of_nonneg_left hSumLe hFacNonneg
  exact Rat.le_trans hLe hTrust

/-! ### Theorem 3.3: Monotonic Margin Dominance over Degenerate/Empty Negatives -/

/-- **Theorem 3.3 (Strict Monotonic Margin Dominance in Hard-Negative Fraction `ρ`):**
    Under KL regularization `λ > 0` and preference strength `η > 0`, for any `ρ₁ < ρ₂`,
    increasing the fraction of execution-verified hard negatives strictly increases the
    true separation margin `M_θ(y+, y-_hard)` by exact positive surplus
    `(ρ₂ - ρ₁) * η / (λ * w_hard) > 0`.
    In particular, pure verified hard negatives (`ρ = 1`) strictly dominate pure
    degenerate/empty negatives (`ρ = 0`) by exact margin `η / (λ * w_hard) > 0`. -/
theorem monotonic_margin_dominance (P : PrefProblem n) (η lam ρ₁ ρ₂ : Rat)
    (hη : (0 : Rat) < η) (hLam : (0 : Rat) < lam) (hρ : ρ₁ < ρ₂) :
    hardMargin P (optDelta P η lam ρ₂) - hardMargin P (optDelta P η lam ρ₁) =
      (ρ₂ - ρ₁) * (η / lam) * (P.w P.idxHard)⁻¹ ∧
    hardMargin P (optDelta P η lam ρ₁) < hardMargin P (optDelta P η lam ρ₂) := by
  have hdiff :
      hardMargin P (optDelta P η lam ρ₂) - hardMargin P (optDelta P η lam ρ₁) =
        (ρ₂ - ρ₁) * (η / lam) * (P.w P.idxHard)⁻¹ := by
    rw [optDelta_hardMargin P η lam ρ₂ hLam, optDelta_hardMargin P η lam ρ₁ hLam]
    grind
  have hPos1 : (0 : Rat) < ρ₂ - ρ₁ := by grind
  have hPos2 : (0 : Rat) < η / lam := by
    rw [Rat.div_def]
    exact Rat.mul_pos hη (Rat.inv_pos.mpr hLam)
  have hPos3 : (0 : Rat) < (P.w P.idxHard)⁻¹ := Rat.inv_pos.mpr (P.wPos P.idxHard)
  have hSurplus : (0 : Rat) < (ρ₂ - ρ₁) * (η / lam) * (P.w P.idxHard)⁻¹ :=
    Rat.mul_pos (Rat.mul_pos hPos1 hPos2) hPos3
  exact ⟨hdiff, by grind⟩

/-- **Corollary (Pure Hard-Negative vs Pure Degenerate/Empty Negative Margin Dominance):** -/
theorem hard_strictly_dominates_degenerate (P : PrefProblem n) (η lam : Rat)
    (hη : (0 : Rat) < η) (hLam : (0 : Rat) < lam) :
    hardMargin P (optDelta P η lam 1) - hardMargin P (optDelta P η lam 0) =
      (η / lam) * (P.w P.idxHard)⁻¹ ∧
    hardMargin P (optDelta P η lam 0) < hardMargin P (optDelta P η lam 1) := by
  have h := monotonic_margin_dominance P η lam 0 1 hη hLam (by decide)
  refine ⟨?_, h.2⟩
  rw [h.1]
  grind

/-! ### Theorem 3.4: Universal Equal-KL-Budget Strict Margin Dominance -/

/-- Squared margin gain per unit KL budget at mixture fraction `ρ`:
    `eff(ρ) = (ΔM_hard(ρ))² / klCost(Δ*_ρ) = 2 * (1/w_pos + ρ/w_hard)² / (1/w_pos + ρ²/w_hard + (1-ρ)²/w_deg)`.
    Thus at any fixed KL budget `κ > 0`, the maximum attainable squared margin gain is
    `budgetedMarginGainSq P κ ρ = κ * eff(ρ)`. -/
def budgetedMarginGainSq (P : PrefProblem n) (κ ρ : Rat) : Rat :=
  (2 * κ) *
    (((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
     ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹)) /
    ((P.w P.idxPos)⁻¹ + (ρ * ρ) * (P.w P.idxHard)⁻¹ +
      ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹)

/-- Exact link: when `optDelta P η lam ρ` saturates KL budget `klCost = κ`, its squared
    true margin gain equals `budgetedMarginGainSq P κ ρ`. -/
theorem optDelta_budgeted_marginGainSq (P : PrefProblem n) (η lam ρ : Rat)
    (hLam : (0 : Rat) < lam) :
    hardMarginGain P (optDelta P η lam ρ) * hardMarginGain P (optDelta P η lam ρ) =
      budgetedMarginGainSq P (klCost P (optDelta P η lam ρ)) ρ := by
  rw [optDelta_hardMarginGain P η lam ρ hLam, optDelta_klCost_exact P η lam ρ hLam]
  unfold budgetedMarginGainSq
  have hposInv : (0 : Rat) < (P.w P.idxPos)⁻¹ := Rat.inv_pos.mpr (P.wPos P.idxPos)
  have hhardNonneg : (0 : Rat) ≤ (ρ * ρ) * (P.w P.idxHard)⁻¹ :=
    Rat.mul_nonneg (rat_sq_nonneg ρ) (Rat.le_of_lt (Rat.inv_pos.mpr (P.wPos P.idxHard)))
  have hdegNonneg : (0 : Rat) ≤ ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹ :=
    Rat.mul_nonneg (rat_sq_nonneg (1 - ρ)) (Rat.le_of_lt (Rat.inv_pos.mpr (P.wPos P.idxDeg)))
  let D : Rat := (P.w P.idxPos)⁻¹ + (ρ * ρ) * (P.w P.idxHard)⁻¹ +
    ((1 - ρ) * (1 - ρ)) * (P.w P.idxDeg)⁻¹
  have hDpos : (0 : Rat) < D := by dsimp only [D]; grind
  have hDne : D ≠ 0 := rat_ne_zero_of_pos hDpos
  have hlamNe : lam ≠ 0 := rat_ne_zero_of_pos hLam
  have hlamSqNe : lam * lam ≠ 0 := rat_ne_zero_of_pos (Rat.mul_pos hLam hLam)
  have h2Ne : (2 : Rat) ≠ 0 := by decide
  have hCancelD : D * D⁻¹ = 1 := Rat.mul_inv_cancel D hDne
  have h2Cancel : (2 : Rat) * (2 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 2 h2Ne
  change (η / lam) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
      ((η / lam) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹)) =
    2 * ((η * η) / (2 * (lam * lam)) * D) *
      (((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
        ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹)) / D
  simp only [Rat.div_def]
  rw [rat_mul_inv h2Ne hlamSqNe, rat_mul_inv hlamNe hlamNe]
  calc
    (η * lam⁻¹) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
        ((η * lam⁻¹) * ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹))
      = 1 * 1 * ((η * η) * (lam⁻¹ * lam⁻¹) *
          (((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
            ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹))) := by grind
    _ = ((2 : Rat) * (2 : Rat)⁻¹) * (D * D⁻¹) *
          ((η * η) * (lam⁻¹ * lam⁻¹) *
            (((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
              ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹))) := by rw [h2Cancel, hCancelD]
    _ = 2 * ((η * η) * ((lam⁻¹ * lam⁻¹) * (2 : Rat)⁻¹) * D) *
          (((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹) *
            ((P.w P.idxPos)⁻¹ + ρ * (P.w P.idxHard)⁻¹)) * D⁻¹ := by grind

/-- **Theorem 3.4 (Universal Equal-KL-Budget Strict Margin Dominance):**
    At ANY fixed KL budget `κ > 0` and for ALL positive Fisher/reference weights
    `w_pos, w_hard, w_deg > 0`, pure execution-verified hard-negative training (`ρ = 1`)
    STRICTLY outperforms EVERY mixed or degenerate-negative regime (`ρ < 1`) in
    attainable squared margin gain `budgetedMarginGainSq P κ ρ < budgetedMarginGainSq P κ 1`.
    In particular, at equal KL budget `κ`, verified hard negatives strictly dominate
    degenerate/empty negatives (`ρ = 0`) with exact positive surplus
    `2 κ (1 / w_hard + 1 / (w_pos + w_deg)) > 0`. -/
theorem equal_kl_budget_strict_dominance (P : PrefProblem n) (κ ρ : Rat)
    (hκ : (0 : Rat) < κ) (hρ : ρ < 1) :
    budgetedMarginGainSq P κ ρ < budgetedMarginGainSq P κ 1 := by
  unfold budgetedMarginGainSq
  let a : Rat := (P.w P.idxPos)⁻¹
  let b : Rat := (P.w P.idxHard)⁻¹
  let c : Rat := (P.w P.idxDeg)⁻¹
  have ha : (0 : Rat) < a := Rat.inv_pos.mpr (P.wPos P.idxPos)
  have hb : (0 : Rat) < b := Rat.inv_pos.mpr (P.wPos P.idxHard)
  have hc : (0 : Rat) < c := Rat.inv_pos.mpr (P.wPos P.idxDeg)
  have h1mρ : (0 : Rat) < 1 - ρ := by grind
  have h1mρSq : (0 : Rat) < (1 - ρ) * (1 - ρ) := Rat.mul_pos h1mρ h1mρ
  let Dρ : Rat := a + (ρ * ρ) * b + ((1 - ρ) * (1 - ρ)) * c
  have hDρPos : (0 : Rat) < Dρ := by
    have h1 : (0 : Rat) ≤ (ρ * ρ) * b := Rat.mul_nonneg (rat_sq_nonneg ρ) (Rat.le_of_lt hb)
    have h2 : (0 : Rat) < ((1 - ρ) * (1 - ρ)) * c := Rat.mul_pos h1mρSq hc
    dsimp only [Dρ]; grind
  have hD1Eq : a + (1 * 1) * b + ((1 - 1) * (1 - 1)) * c = a + b := by grind
  have hD1Pos : (0 : Rat) < a + b := by grind
  have hD1Ne : a + b ≠ 0 := rat_ne_zero_of_pos hD1Pos
  change (2 * κ) * ((a + ρ * b) * (a + ρ * b)) / Dρ <
    (2 * κ) * ((a + 1 * b) * (a + 1 * b)) / (a + (1 * 1) * b + ((1 - 1) * (1 - 1)) * c)
  have hRhsSimpl :
      (2 * κ) * ((a + 1 * b) * (a + 1 * b)) / (a + (1 * 1) * b + ((1 - 1) * (1 - 1)) * c) =
        (2 * κ) * (a + b) := by
    rw [hD1Eq, Rat.div_def]
    have hcancel : (a + b) * (a + b)⁻¹ = 1 := Rat.mul_inv_cancel _ hD1Ne
    calc
      (2 * κ) * ((a + 1 * b) * (a + 1 * b)) * (a + b)⁻¹
        = (2 * κ) * (a + b) * ((a + b) * (a + b)⁻¹) := by grind
      _ = (2 * κ) * (a + b) * 1 := by rw [hcancel]
      _ = (2 * κ) * (a + b) := by grind
  rw [hRhsSimpl]
  have hCS : (a + ρ * b) * (a + ρ * b) < (a + b) * Dρ := by
    have hident : (a + b) * Dρ - (a + ρ * b) * (a + ρ * b) =
        ((1 - ρ) * (1 - ρ)) * (a * b + (a + b) * c) := by
      dsimp only [Dρ]
      grind
    have hsurplus : (0 : Rat) < ((1 - ρ) * (1 - ρ)) * (a * b + (a + b) * c) :=
      Rat.mul_pos h1mρSq (by
        have h1 : (0 : Rat) < a * b := Rat.mul_pos ha hb
        have h2 : (0 : Rat) < (a + b) * c := Rat.mul_pos hD1Pos hc
        grind)
    grind
  have h2κPos : (0 : Rat) < 2 * κ := Rat.mul_pos (by grind) hκ
  have hmul : (2 * κ) * ((a + ρ * b) * (a + ρ * b)) < (2 * κ) * ((a + b) * Dρ) :=
    Rat.mul_lt_mul_of_pos_left hCS h2κPos
  have hdiv := Rat.mul_lt_mul_of_pos_right hmul (Rat.inv_pos.mpr hDρPos)
  have hcancelDρ : Dρ * Dρ⁻¹ = 1 := Rat.mul_inv_cancel Dρ (rat_ne_zero_of_pos hDρPos)
  rw [Rat.div_def]
  have hrightEq : (2 * κ) * ((a + b) * Dρ) * Dρ⁻¹ = (2 * κ) * (a + b) := by
    calc
      (2 * κ) * ((a + b) * Dρ) * Dρ⁻¹
        = (2 * κ) * (a + b) * (Dρ * Dρ⁻¹) := by grind
      _ = (2 * κ) * (a + b) * 1 := by rw [hcancelDρ]
      _ = (2 * κ) * (a + b) := by grind
  rw [← hrightEq]
  exact hdiv

/-! ### Theorem 3.5: Strict Preference-Loss Improvement & Ranking-Flip Recovery -/

/-- **Theorem 3.5 (Loss-Agnostic Dominance & Policy Ranking-Flip Recovery):**
    For ANY strictly decreasing pairwise preference loss `loss : Rat → Rat` (such as
    logistic DPO loss `log(1 + exp(-β m))`), increasing the hard-negative fraction
    `ρ₁ < ρ₂` strictly decreases the hard-negative preference loss. Moreover, whenever
    degenerate-negative training leaves the policy preferring the failing patch
    (`hardMargin(Δ*_0) ≤ 0`) while the hard-negative surplus clears the deficit,
    verified hard-negative training flips the policy to strictly prefer the verified fix. -/
theorem preference_loss_dominance_and_flip (P : PrefProblem n) (η lam ρ₁ ρ₂ : Rat)
    (loss : Rat → Rat)
    (hDec : ∀ x y : Rat, x < y → loss y < loss x)
    (hη : (0 : Rat) < η) (hLam : (0 : Rat) < lam) (hρ : ρ₁ < ρ₂) :
    loss (hardMargin P (optDelta P η lam ρ₂)) < loss (hardMargin P (optDelta P η lam ρ₁)) ∧
    (hardMargin P (optDelta P η lam 0) ≤ 0 →
      -(hardMargin P (optDelta P η lam 0)) < (η / lam) * (P.w P.idxHard)⁻¹ →
      (0 : Rat) < hardMargin P (optDelta P η lam 1)) := by
  have hMono := (monotonic_margin_dominance P η lam ρ₁ ρ₂ hη hLam hρ).2
  have hHard := (hard_strictly_dominates_degenerate P η lam hη hLam).1
  refine ⟨hDec _ _ hMono, ?_⟩
  intro _ hclear
  grind

end Moonshot1.HardNegativePreference
