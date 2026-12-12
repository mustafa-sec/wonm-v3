import Init

/-!
# Exact Rational Linear Algebra (`Moonshot1Theory.LinAlg`)

Standalone Pure Lean 4.36.0 (`Init`-only, zero Mathlib, zero `sorry`, zero `native_decide`).

Provides exact finite-dimensional vector, matrix, inner-product, Frobenius-norm,
orthogonal-basis, and orthogonal-complement projector algebra over `Rat` (exact field ℚ)
for the Moonshot 1 (`Sec-35B-A3B`) formal theory.
-/

set_option autoImplicit false

namespace Moonshot1.LinAlg

/-! ### Exact Rational Arithmetic Helpers -/

theorem rat_sq_nonneg (a : Rat) : (0 : Rat) ≤ a * a := by
  by_cases h : (0 : Rat) ≤ a
  · exact Rat.mul_nonneg h h
  · have hlt : a < 0 := Rat.not_le.mp h
    have hneg : (0 : Rat) ≤ -a := by
      have := Rat.neg_lt_neg hlt
      simpa using Rat.le_of_lt this
    have hmul : (0 : Rat) ≤ (-a) * (-a) := Rat.mul_nonneg hneg hneg
    simpa [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using hmul

theorem rat_sq_pos_of_ne_zero {a : Rat} (ha : a ≠ 0) : (0 : Rat) < a * a := by
  by_cases hpos : (0 : Rat) < a
  · exact Rat.mul_pos hpos hpos
  · have hneg : (0 : Rat) < -a := by grind
    have hm : (0 : Rat) < (-a) * (-a) := Rat.mul_pos hneg hneg
    have heq : (-a) * (-a) = a * a := by grind
    rw [← heq]
    exact hm

/-! ### Finite Rational Sums over `Fin n` -/

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

def finSum : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => finSum n (fun i => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero (n : Nat) : finSum n (fun _ => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, Rat.zero_add]

theorem finSum_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h ⟨k, Nat.lt_succ_self k⟩]

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]; grind
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem finSum_sub {n : Nat} (f g : Fin n → Rat) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]; grind
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem finSum_neg {n : Nat} (f : Fin n → Rat) :
    finSum n (fun i => -f i) = -finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem finSum_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem finSum_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    finSum m (fun i => finSum n (fun j => f i j)) =
      finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j), ← finSum_add]

theorem finSum_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, (0 : Rat) ≤ f i) :
    (0 : Rat) ≤ finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨k, Nat.lt_succ_self k⟩
    grind

theorem finSum_le {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i ≤ g i) :
    finSum n f ≤ finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h ⟨k, Nat.lt_succ_self k⟩
    grind

theorem finSum_pos_of_nonneg_exists_pos {n : Nat} {f : Fin n → Rat}
    (hnonneg : ∀ i, (0 : Rat) ≤ f i) (hex : ∃ i, (0 : Rat) < f i) :
    (0 : Rat) < finSum n f := by
  induction n with
  | zero =>
    obtain ⟨i, _⟩ := hex
    exact Fin.elim0 i
  | succ k ih =>
    simp only [finSum]
    obtain ⟨idx, hidx⟩ := hex
    by_cases hlast : idx.val = k
    · have hEq : idx = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
      have h0 : (0 : Rat) ≤ finSum k (fun i => f i.castSucc) :=
        finSum_nonneg (fun i => hnonneg i.castSucc)
      have h1 : (0 : Rat) < f ⟨k, Nat.lt_succ_self k⟩ := hEq ▸ hidx
      grind
    · have hlt : idx.val < k := by omega
      have hprev : (0 : Rat) < finSum k (fun i => f i.castSucc) :=
        ih (fun i => hnonneg i.castSucc) ⟨⟨idx.val, hlt⟩, by
          have : (⟨idx.val, hlt⟩ : Fin k).castSucc = idx := Fin.ext rfl
          simpa [this] using hidx⟩
      have hlastNonneg : (0 : Rat) ≤ f ⟨k, Nat.lt_succ_self k⟩ := hnonneg ⟨k, Nat.lt_succ_self k⟩
      grind

theorem finSum_single {n : Nat} (idx : Fin n) (val : Rat) :
    finSum n (fun i => if i = idx then val else 0) = val := by
  induction n with
  | zero => exact Fin.elim0 idx
  | succ k ih =>
    simp only [finSum]
    by_cases hlast : idx.val = k
    · have hidx : idx = ⟨k, Nat.lt_succ_self k⟩ := Fin.ext hlast
      have hzero : finSum k (fun i => if i.castSucc = idx then val else 0) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero k
        · intro i
          have hne : i.castSucc ≠ idx := by
            intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            omega
          simp [hne]
      rw [hzero, hidx]
      simp [Rat.zero_add]
    · have hlt : idx.val < k := by omega
      let idx' : Fin k := ⟨idx.val, hlt⟩
      have hcast : idx'.castSucc = idx := Fin.ext rfl
      have hlastNe : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) ≠ idx := by
        intro heq
        exact hlast (congrArg Fin.val heq).symm
      have hpred : finSum k (fun i => if i.castSucc = idx then val else 0) =
                   finSum k (fun i => if i = idx' then val else 0) := by
        apply finSum_congr
        intro i
        by_cases hi : i = idx'
        · subst hi; simp [hcast]
        · have hne : i.castSucc ≠ idx := by
            intro heq
            have hv : i.val = idx.val := congrArg Fin.val heq
            exact hi (Fin.ext hv)
          simp [hi, hne]
      rw [hpred, ih idx']
      simp [hlastNe, Rat.add_zero]

/-! ### Vector & Matrix Operations -/

def vecZero (n : Nat) : Vec n := fun _ => 0
def vecAdd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i
def vecSub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i
def vecScale {n : Nat} (c : Rat) (u : Vec n) : Vec n := fun i => c * u i

def dot {n : Nat} (u v : Vec n) : Rat := finSum n (fun i => u i * v i)
def normSq {n : Nat} (u : Vec n) : Rat := dot u u

def matZero (m n : Nat) : Mat m n := fun _ _ => 0
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def matScale {m n : Nat} (c : Rat) (A : Mat m n) : Mat m n := fun i j => c * A i j
def matId (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0
def matTranspose {m n : Nat} (A : Mat m n) : Mat n m := fun j i => A i j
def matCol {m n : Nat} (A : Mat m n) (j : Fin n) : Vec m := fun i => A i j
def matRow {m n : Nat} (A : Mat m n) (i : Fin m) : Vec n := fun j => A i j

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum n (fun j => A i j * x j)

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun t => A i t * B t j)

def frobInner {m n : Nat} (A B : Mat m n) : Rat :=
  finSum m (fun i => finSum n (fun j => A i j * B i j))

def frobNormSq {m n : Nat} (A : Mat m n) : Rat :=
  frobInner A A

/-! ### Vector Algebraic Identities -/

theorem vecAdd_zero_right {n : Nat} (u : Vec n) : vecAdd u (vecZero n) = u := by
  funext i; unfold vecAdd vecZero; grind

theorem vecAdd_zero_left {n : Nat} (u : Vec n) : vecAdd (vecZero n) u = u := by
  funext i; unfold vecAdd vecZero; grind

theorem vecSub_self {n : Nat} (u : Vec n) : vecSub u u = vecZero n := by
  funext i; unfold vecSub vecZero; grind

theorem vecScale_zero {n : Nat} (c : Rat) : vecScale c (vecZero n) = vecZero n := by
  funext i; simp [vecScale, vecZero]

theorem dot_comm {n : Nat} (u v : Vec n) : dot u v = dot v u := by
  unfold dot
  exact finSum_congr (fun i => Rat.mul_comm (u i) (v i))

theorem dot_zero_right {n : Nat} (u : Vec n) : dot u (vecZero n) = 0 := by
  unfold dot vecZero
  simp [finSum_zero]

theorem dot_zero_left {n : Nat} (v : Vec n) : dot (vecZero n) v = 0 := by
  rw [dot_comm, dot_zero_right]

theorem dot_add_right {n : Nat} (u v w : Vec n) :
    dot u (vecAdd v w) = dot u v + dot u w := by
  unfold dot vecAdd
  rw [← finSum_add]
  apply finSum_congr; intro i; grind

theorem dot_scale_right {n : Nat} (c : Rat) (u v : Vec n) :
    dot u (vecScale c v) = c * dot u v := by
  unfold dot vecScale
  rw [← finSum_mul_left]
  apply finSum_congr; intro i; grind

theorem normSq_nonneg {n : Nat} (u : Vec n) : (0 : Rat) ≤ normSq u :=
  finSum_nonneg (fun i => rat_sq_nonneg (u i))

/-! ### Matrix Algebraic Identities -/

theorem matAdd_zero_right {m n : Nat} (A : Mat m n) : matAdd A (matZero m n) = A := by
  funext i j; unfold matAdd matZero; grind

theorem matAdd_zero_left {m n : Nat} (A : Mat m n) : matAdd (matZero m n) A = A := by
  funext i j; unfold matAdd matZero; grind

theorem matSub_add_cancel {m n : Nat} (A B : Mat m n) :
    matSub (matAdd A B) A = B := by
  funext i j; unfold matSub matAdd; grind

theorem matAdd_sub_cancel {m n : Nat} (A B : Mat m n) :
    matAdd (matSub A B) B = A := by
  funext i j; unfold matAdd matSub; grind

theorem matTranspose_transpose {m n : Nat} (A : Mat m n) :
    matTranspose (matTranspose A) = A := rfl

theorem matTranspose_id (n : Nat) : matTranspose (matId n) = matId n := by
  funext i j
  unfold matTranspose matId
  by_cases h : j = i
  · subst h; simp
  · have h' : i ≠ j := fun heq => h heq.symm
    simp [h, h']

theorem matTranspose_sub {m n : Nat} (A B : Mat m n) :
    matTranspose (matSub A B) = matSub (matTranspose A) (matTranspose B) := rfl

theorem matTranspose_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matTranspose (matMul A B) = matMul (matTranspose B) (matTranspose A) := by
  funext i j
  unfold matTranspose matMul
  exact finSum_congr (fun t => Rat.mul_comm (A j t) (B t i))

theorem matMul_assoc {m k l n : Nat} (A : Mat m k) (B : Mat k l) (C : Mat l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  calc
    finSum l (fun r => finSum k (fun t => A i t * B t r) * C r j)
      = finSum l (fun r => finSum k (fun t => A i t * B t r * C r j)) :=
          finSum_congr (fun r => (finSum_mul_right _ _).symm)
    _ = finSum k (fun t => finSum l (fun r => A i t * B t r * C r j)) :=
          finSum_swap _
    _ = finSum k (fun t => finSum l (fun r => A i t * (B t r * C r j))) :=
          finSum_congr (fun t => finSum_congr (fun r => Rat.mul_assoc _ _ _))
    _ = finSum k (fun t => A i t * finSum l (fun r => B t r * C r j)) :=
          finSum_congr (fun t => finSum_mul_left _ _)

theorem matMul_id_right {m n : Nat} (A : Mat m n) : matMul A (matId n) = A := by
  funext i j
  unfold matMul matId
  have h : ∀ t : Fin n, A i t * (if t = j then (1 : Rat) else 0) = if t = j then A i j else 0 := by
    intro t
    by_cases ht : t = j
    · subst ht; simp
    · simp [ht]
  rw [finSum_congr h, finSum_single]

theorem matMul_id_left {m n : Nat} (A : Mat m n) : matMul (matId m) A = A := by
  funext i j
  unfold matMul matId
  have h : ∀ t : Fin m, (if i = t then (1 : Rat) else 0) * A t j = if t = i then A i j else 0 := by
    intro t
    by_cases ht : t = i
    · subst ht; simp
    · have ht' : i ≠ t := fun h => ht h.symm
      simp [ht, ht']
  rw [finSum_congr h, finSum_single]

theorem matMul_sub_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matSub
  rw [← finSum_sub]
  apply finSum_congr; intro t; grind

theorem matMul_sub_left {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matSub
  rw [← finSum_sub]
  apply finSum_congr; intro t; grind

theorem matMul_add_right {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matAdd
  rw [← finSum_add]
  apply finSum_congr; intro t; grind

theorem matMul_zero_right {m k n : Nat} (A : Mat m k) :
    matMul A (matZero k n) = matZero m n := by
  funext i j
  unfold matMul matZero
  simp [finSum_zero]

theorem matMul_zero_left {m k n : Nat} (B : Mat k n) :
    matMul (matZero m k) B = matZero m n := by
  funext i j
  unfold matMul matZero
  simp [finSum_zero]

theorem matVec_zero_mat {m n : Nat} (x : Vec n) : matVec (matZero m n) x = vecZero m := by
  funext i; unfold matVec matZero vecZero; simp [finSum_zero]

theorem matVec_zero_vec {m n : Nat} (A : Mat m n) : matVec A (vecZero n) = vecZero m := by
  funext i; unfold matVec vecZero; simp [finSum_zero]

theorem matVec_id {n : Nat} (x : Vec n) : matVec (matId n) x = x := by
  funext i
  unfold matVec matId
  have h : ∀ j : Fin n, (if i = j then (1 : Rat) else 0) * x j = if j = i then x i else 0 := by
    intro j
    by_cases hj : j = i
    · subst hj; simp
    · have hj' : i ≠ j := fun h => hj h.symm
      simp [hj, hj']
  rw [finSum_congr h, finSum_single]

theorem matVec_add_mat {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matAdd A B) x = vecAdd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vecAdd
  rw [← finSum_add]
  apply finSum_congr; intro j; grind

theorem matVec_sub_mat {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matSub A B) x = vecSub (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matSub vecSub
  rw [← finSum_sub]
  apply finSum_congr; intro j; grind

theorem matVec_add_vec {m n : Nat} (A : Mat m n) (x y : Vec n) :
    matVec A (vecAdd x y) = vecAdd (matVec A x) (matVec A y) := by
  funext i
  unfold matVec vecAdd
  rw [← finSum_add]
  apply finSum_congr; intro j; grind

theorem matVec_scale_mat {m n : Nat} (c : Rat) (A : Mat m n) (x : Vec n) :
    matVec (matScale c A) x = vecScale c (matVec A x) := by
  funext i
  unfold matVec matScale vecScale
  rw [← finSum_mul_left]
  apply finSum_congr; intro j; grind

theorem matVec_scale_vec {m n : Nat} (c : Rat) (A : Mat m n) (x : Vec n) :
    matVec A (vecScale c x) = vecScale c (matVec A x) := by
  funext i
  unfold matVec vecScale
  rw [← finSum_mul_left]
  apply finSum_congr; intro j; grind

theorem matVec_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  calc
    finSum n (fun j => finSum k (fun t => A i t * B t j) * x j)
      = finSum n (fun j => finSum k (fun t => A i t * B t j * x j)) :=
          finSum_congr (fun j => (finSum_mul_right _ _).symm)
    _ = finSum k (fun t => finSum n (fun j => A i t * B t j * x j)) :=
          finSum_swap _
    _ = finSum k (fun t => finSum n (fun j => A i t * (B t j * x j))) :=
          finSum_congr (fun t => finSum_congr (fun j => Rat.mul_assoc _ _ _))
    _ = finSum k (fun t => A i t * finSum n (fun j => B t j * x j)) :=
          finSum_congr (fun t => finSum_mul_left _ _)

/-! ### Frobenius Inner Product & Norm Identities -/

theorem frobInner_comm {m n : Nat} (A B : Mat m n) : frobInner A B = frobInner B A := by
  unfold frobInner
  exact finSum_congr (fun i => finSum_congr (fun j => Rat.mul_comm (A i j) (B i j)))

theorem frobInner_add_left {m n : Nat} (A B C : Mat m n) :
    frobInner (matAdd A B) C = frobInner A C + frobInner B C := by
  unfold frobInner matAdd
  rw [← finSum_add]
  apply finSum_congr; intro i
  rw [← finSum_add]
  apply finSum_congr; intro j; grind

theorem frobInner_add_right {m n : Nat} (A B C : Mat m n) :
    frobInner A (matAdd B C) = frobInner A B + frobInner A C := by
  rw [frobInner_comm, frobInner_add_left, frobInner_comm B A, frobInner_comm C A]

theorem frobInner_zero_right {m n : Nat} (A : Mat m n) :
    frobInner A (matZero m n) = 0 := by
  unfold frobInner matZero
  simp [finSum_zero]

theorem frobInner_mul_right_adj {m n p : Nat} (A : Mat m n) (B : Mat m p) (C : Mat n p) :
    frobInner (matMul A C) B = frobInner A (matMul B (matTranspose C)) := by
  unfold frobInner matMul matTranspose
  calc
    finSum m (fun i => finSum p (fun j => finSum n (fun t => A i t * C t j) * B i j))
      = finSum m (fun i => finSum p (fun j => finSum n (fun t => A i t * C t j * B i j))) :=
          finSum_congr (fun i => finSum_congr (fun j => (finSum_mul_right _ _).symm))
    _ = finSum m (fun i => finSum n (fun t => finSum p (fun j => A i t * C t j * B i j))) :=
          finSum_congr (fun i => finSum_swap _)
    _ = finSum m (fun i => finSum n (fun t => finSum p (fun j => A i t * (B i j * C t j)))) :=
          finSum_congr (fun i => finSum_congr (fun t => finSum_congr (fun j => by grind)))
    _ = finSum m (fun i => finSum n (fun t => A i t * finSum p (fun j => B i j * C t j))) :=
          finSum_congr (fun i => finSum_congr (fun t => finSum_mul_left _ _))

theorem frobNormSq_nonneg {m n : Nat} (A : Mat m n) : (0 : Rat) ≤ frobNormSq A := by
  unfold frobNormSq frobInner
  exact finSum_nonneg (fun i => finSum_nonneg (fun j => rat_sq_nonneg (A i j)))

private theorem exists_fin_of_not_forall {n : Nat} (P : Fin n → Prop) [DecidablePred P]
    (h : ¬ ∀ i, P i) : ∃ i, ¬ P i := by
  induction n with
  | zero =>
    exfalso
    exact h (fun i => Fin.elim0 i)
  | succ k ih =>
    by_cases hlast : P ⟨k, Nat.lt_succ_self k⟩
    · have hprev : ¬ ∀ i : Fin k, P i.castSucc := by
        intro hall
        apply h
        intro i
        by_cases hi : i.val = k
        · exact (Fin.ext hi : i = ⟨k, Nat.lt_succ_self k⟩) ▸ hlast
        · have hlt : i.val < k := by omega
          have heq : (⟨i.val, hlt⟩ : Fin k).castSucc = i := Fin.ext rfl
          exact heq ▸ hall ⟨i.val, hlt⟩
      obtain ⟨j, hj⟩ := ih (fun i => P i.castSucc) hprev
      exact ⟨j.castSucc, hj⟩
    · exact ⟨⟨k, Nat.lt_succ_self k⟩, hlast⟩

theorem frobNormSq_pos_of_ne_zero {m n : Nat} {A : Mat m n} (h : A ≠ matZero m n) :
    (0 : Rat) < frobNormSq A := by
  have hnotAllRow : ¬ ∀ i : Fin m, ∀ j : Fin n, A i j = 0 := by
    intro hall
    apply h
    funext i j
    exact hall i j
  have hexRow : ∃ i : Fin m, ¬ ∀ j : Fin n, A i j = 0 :=
    exists_fin_of_not_forall (fun i => ∀ j : Fin n, A i j = 0) hnotAllRow
  obtain ⟨i0, hi0⟩ := hexRow
  obtain ⟨j0, hij⟩ := exists_fin_of_not_forall (fun j => A i0 j = 0) hi0
  unfold frobNormSq frobInner
  apply finSum_pos_of_nonneg_exists_pos
  · intro i; exact finSum_nonneg (fun j => rat_sq_nonneg (A i j))
  · refine ⟨i0, finSum_pos_of_nonneg_exists_pos (fun j => rat_sq_nonneg (A i0 j)) ?_⟩
    exact ⟨j0, rat_sq_pos_of_ne_zero hij⟩

theorem frobNormSq_scale {m n : Nat} (c : Rat) (A : Mat m n) :
    frobNormSq (matScale c A) = (c * c) * frobNormSq A := by
  unfold frobNormSq frobInner matScale
  calc
    finSum m (fun i => finSum n (fun j => (c * A i j) * (c * A i j)))
      = finSum m (fun i => finSum n (fun j => (c * c) * (A i j * A i j))) :=
          finSum_congr (fun i => finSum_congr (fun j => by grind))
    _ = finSum m (fun i => (c * c) * finSum n (fun j => A i j * A i j)) :=
          finSum_congr (fun i => finSum_mul_left _ _)
    _ = (c * c) * finSum m (fun i => finSum n (fun j => A i j * A i j)) :=
          finSum_mul_left _ _

theorem frobNormSq_add {m n : Nat} (A B : Mat m n) :
    frobNormSq (matAdd A B) = frobNormSq A + 2 * frobInner A B + frobNormSq B := by
  unfold frobNormSq
  rw [frobInner_add_left, frobInner_add_right, frobInner_add_right, frobInner_comm B A]
  grind

/-! ### Exact Rational Orthogonal Basis & Orthogonal Complement Projector -/

/-- A matrix `Q : Mat n k` has pairwise orthogonal nonzero columns iff its Gram matrix
    `Q^T Q` is diagonal with strictly positive diagonal entries `gramDiag Q r = ‖q_r‖² > 0`. -/
def gramDiag {n k : Nat} (Q : Mat n k) (r : Fin k) : Rat :=
  normSq (matCol Q r)

def IsOrthBasis {n k : Nat} (Q : Mat n k) : Prop :=
  (∀ r : Fin k, (0 : Rat) < gramDiag Q r) ∧
  (∀ r s : Fin k, r ≠ s → dot (matCol Q r) (matCol Q s) = 0)

/-- Diagonal inverse-norm scaling matrix `D⁻¹` for an orthogonal basis `Q`. -/
def invGramDiagMat {n k : Nat} (Q : Mat n k) : Mat k k :=
  fun r s => if r = s then (gramDiag Q r)⁻¹ else 0

/-- Orthogonal projector onto `span(Q)`: `P_par(Q) = Q * D⁻¹ * Q^T`. -/
def orthProj {n k : Nat} (Q : Mat n k) : Mat n n :=
  matMul Q (matMul (invGramDiagMat Q) (matTranspose Q))

/-- Orthogonal-complement projector onto `span(Q)⊥`: `P_perp(Q) = I_n - Q * D⁻¹ * Q^T`. -/
def orthCompProj {n k : Nat} (Q : Mat n k) : Mat n n :=
  matSub (matId n) (orthProj Q)

/-- Vector `x` lies in the column span of `Q` (`x = Q c`). -/
def InSpan {n k : Nat} (Q : Mat n k) (x : Vec n) : Prop :=
  ∃ c : Vec k, x = matVec Q c

/-- Every column of `B` lies in `span(Q)` (`B = Q M`). -/
def SubspaceIncluded {n r k : Nat} (B : Mat n r) (Q : Mat n k) : Prop :=
  ∃ M : Mat k r, B = matMul Q M

theorem inSpan_of_included {n r k : Nat} {B : Mat n r} {Q : Mat n k} {x : Vec n}
    (hInc : SubspaceIncluded B Q) (hx : InSpan B x) : InSpan Q x := by
  obtain ⟨M, hBM⟩ := hInc
  obtain ⟨c, hxc⟩ := hx
  refine ⟨matVec M c, ?_⟩
  rw [hxc, hBM, matVec_matMul]

theorem inSpan_col {n k : Nat} (Q : Mat n k) (j : Fin k) : InSpan Q (matCol Q j) := by
  refine ⟨fun t => if t = j then 1 else 0, ?_⟩
  funext i
  unfold matCol matVec
  have h : ∀ t : Fin k, Q i t * (if t = j then (1 : Rat) else 0) = if t = j then Q i j else 0 := by
    intro t
    by_cases ht : t = j
    · subst ht; simp
    · simp [ht]
  rw [finSum_congr h, finSum_single]

theorem inSpan_add {n k : Nat} {Q : Mat n k} {x y : Vec n}
    (hx : InSpan Q x) (hy : InSpan Q y) : InSpan Q (vecAdd x y) := by
  obtain ⟨cx, rfl⟩ := hx
  obtain ⟨cy, rfl⟩ := hy
  exact ⟨vecAdd cx cy, (matVec_add_vec Q cx cy).symm⟩

theorem invGramDiagMat_symm {n k : Nat} (Q : Mat n k) :
    matTranspose (invGramDiagMat Q) = invGramDiagMat Q := by
  funext r s
  unfold matTranspose invGramDiagMat
  by_cases h : s = r
  · subst h; simp
  · have h' : r ≠ s := fun heq => h heq.symm
    simp [h, h']

theorem orthProj_symm {n k : Nat} (Q : Mat n k) :
    matTranspose (orthProj Q) = orthProj Q := by
  unfold orthProj
  rw [matTranspose_mul, matTranspose_mul, matTranspose_transpose, invGramDiagMat_symm, matMul_assoc]

theorem orthCompProj_symm {n k : Nat} (Q : Mat n k) :
    matTranspose (orthCompProj Q) = orthCompProj Q := by
  unfold orthCompProj
  rw [matTranspose_sub, matTranspose_id, orthProj_symm]

theorem gram_invGram_eq_id {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (invGramDiagMat Q) (matMul (matTranspose Q) Q) = matId k := by
  funext r s
  unfold matMul invGramDiagMat matTranspose matId
  have hstep :
      ∀ t : Fin k,
        (if r = t then (gramDiag Q r)⁻¹ else 0) * finSum n (fun u => Q u t * Q u s) =
          if t = r then (gramDiag Q r)⁻¹ * dot (matCol Q r) (matCol Q s) else 0 := by
    intro t
    by_cases htr : t = r
    · subst htr; simp [dot, matCol]
    · have hrt : r ≠ t := fun h => htr h.symm
      simp [htr, hrt]
  rw [finSum_congr hstep, finSum_single]
  by_cases hrs : r = s
  · subst hrs
    have hpos : (0 : Rat) < gramDiag Q r := hOrth.1 r
    have hne : gramDiag Q r ≠ 0 := fun hz => by
      rw [hz] at hpos
      exact Rat.lt_irrefl hpos
    simp only [ite_true]
    change (gramDiag Q r)⁻¹ * gramDiag Q r = 1
    rw [Rat.mul_comm, Rat.mul_inv_cancel _ hne]
  · simp [hrs, hOrth.2 r s hrs]

theorem orthProj_fixes_basis {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthProj Q) Q = Q := by
  unfold orthProj
  rw [matMul_assoc, matMul_assoc, gram_invGram_eq_id Q hOrth, matMul_id_right]

theorem orthCompProj_annihilates_basis {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthCompProj Q) Q = matZero n k := by
  unfold orthCompProj
  rw [matMul_sub_left, matMul_id_left, orthProj_fixes_basis Q hOrth]
  funext i j; unfold matSub matZero; grind

theorem orthCompProj_annihilates_span {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q)
    (x : Vec n) (hx : InSpan Q x) :
    matVec (orthCompProj Q) x = vecZero n := by
  obtain ⟨c, rfl⟩ := hx
  rw [← matVec_matMul, orthCompProj_annihilates_basis Q hOrth, matVec_zero_mat]

theorem orthProj_idempotent {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthProj Q) (orthProj Q) = orthProj Q := by
  unfold orthProj
  calc
    matMul (matMul Q (matMul (invGramDiagMat Q) (matTranspose Q)))
           (matMul Q (matMul (invGramDiagMat Q) (matTranspose Q)))
      = matMul Q (matMul (matMul (invGramDiagMat Q) (matMul (matTranspose Q) Q))
                         (matMul (invGramDiagMat Q) (matTranspose Q))) := by
          simp only [matMul_assoc]
    _ = matMul Q (matMul (matId k) (matMul (invGramDiagMat Q) (matTranspose Q))) := by
          rw [gram_invGram_eq_id Q hOrth]
    _ = matMul Q (matMul (invGramDiagMat Q) (matTranspose Q)) := by
          rw [matMul_id_left]

theorem orthCompProj_idempotent {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthCompProj Q) (orthCompProj Q) = orthCompProj Q := by
  unfold orthCompProj
  rw [matMul_sub_left, matMul_id_left, matMul_sub_right, matMul_id_right, orthProj_idempotent Q hOrth]
  funext i j; unfold matSub; grind

theorem orthProj_orthCompProj_zero {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthCompProj Q) (orthProj Q) = matZero n n := by
  unfold orthCompProj
  rw [matMul_sub_left, matMul_id_left, orthProj_idempotent Q hOrth]
  funext i j; unfold matSub matZero; grind

theorem orthProj_mul_orthCompProj_zero {n k : Nat} (Q : Mat n k) (hOrth : IsOrthBasis Q) :
    matMul (orthProj Q) (orthCompProj Q) = matZero n n := by
  unfold orthCompProj
  rw [matMul_sub_right, matMul_id_right, orthProj_idempotent Q hOrth]
  funext i j; unfold matSub matZero; grind

/-- **Exact Matrix Pythagorean Decomposition:**
    For any update matrix `Δ` and orthogonal basis `Q`,
    `‖Δ‖_F² = ‖Δ P_perp(Q)‖_F² + ‖Δ P_par(Q)‖_F²`. -/
theorem frobNormSq_pythagoras_orthComp {m n k : Nat} (Δ : Mat m n) (Q : Mat n k)
    (hOrth : IsOrthBasis Q) :
    frobNormSq Δ = frobNormSq (matMul Δ (orthCompProj Q)) + frobNormSq (matMul Δ (orthProj Q)) := by
  have hdecomp : Δ = matAdd (matMul Δ (orthCompProj Q)) (matMul Δ (orthProj Q)) := by
    rw [← matMul_add_right]
    have hsum : matAdd (orthCompProj Q) (orthProj Q) = matId n := by
      unfold orthCompProj
      exact matAdd_sub_cancel (matId n) (orthProj Q)
    rw [hsum, matMul_id_right]
  have hcross : frobInner (matMul Δ (orthCompProj Q)) (matMul Δ (orthProj Q)) = 0 := by
    rw [frobInner_mul_right_adj, matMul_assoc, orthCompProj_symm,
        orthProj_mul_orthCompProj_zero Q hOrth,
        matMul_zero_right, frobInner_zero_right]
  calc
    frobNormSq Δ = frobNormSq (matAdd (matMul Δ (orthCompProj Q)) (matMul Δ (orthProj Q))) :=
      congrArg frobNormSq hdecomp
    _ = frobNormSq (matMul Δ (orthCompProj Q)) +
          2 * frobInner (matMul Δ (orthCompProj Q)) (matMul Δ (orthProj Q)) +
          frobNormSq (matMul Δ (orthProj Q)) := frobNormSq_add _ _
    _ = frobNormSq (matMul Δ (orthCompProj Q)) + frobNormSq (matMul Δ (orthProj Q)) := by
      rw [hcross]; grind

/-- Exact non-expansiveness of orthogonal-complement projection in Frobenius norm. -/
theorem frobNormSq_orthComp_le {m n k : Nat} (Δ : Mat m n) (Q : Mat n k)
    (hOrth : IsOrthBasis Q) :
    frobNormSq (matMul Δ (orthCompProj Q)) ≤ frobNormSq Δ := by
  rw [frobNormSq_pythagoras_orthComp Δ Q hOrth]
  have hnonneg : (0 : Rat) ≤ frobNormSq (matMul Δ (orthProj Q)) := frobNormSq_nonneg _
  grind

/-- Strict Frobenius contraction when `Δ` has any nonzero component on the protected subspace. -/
theorem frobNormSq_orthComp_lt {m n k : Nat} (Δ : Mat m n) (Q : Mat n k)
    (hOrth : IsOrthBasis Q) (hLeak : matMul Δ (orthProj Q) ≠ matZero m n) :
    frobNormSq (matMul Δ (orthCompProj Q)) < frobNormSq Δ := by
  rw [frobNormSq_pythagoras_orthComp Δ Q hOrth]
  have hpos : (0 : Rat) < frobNormSq (matMul Δ (orthProj Q)) := frobNormSq_pos_of_ne_zero hLeak
  grind

end Moonshot1.LinAlg
