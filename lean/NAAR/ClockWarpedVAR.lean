import Mathlib.Data.Matrix.Basic
import Mathlib.Basic.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

/-!
# Formal Verification of Idea 1: Clock-Warped Vector Autoregression (`ClockWarpedVAR`)

This file formally proves the core mathematical invariants implemented in
`naar/clock_warped_var.py`:

1. `clockSpeed_pos_and_bounded`: For any unconstrained neural network output `raw : ℝ`
   and `maxLogDt > 0`, the economic clock increment `dt = exp(maxLogDt * tanh(raw))`
   is strictly positive and strictly inside `(exp(-maxLogDt), exp(maxLogDt))`.
2. `clockSpeed_zero_nesting`: When the neural clock output is zero (`raw = 0`),
   `dt = 1` identically, so the Clock-Warped VAR reduces identically to its
   constant-coefficient linear VAR backbone.
3. `generator_frobNormSq_lt_cMax_sq`: The smooth Frobenius norm bound
   `G = (cMax / sqrt(cMax^2 + ‖G_raw‖_F^2)) • G_raw` strictly bounds `‖G‖_F^2 < cMax^2`
   for all unconstrained matrices `(M, W, L)`, ruling out Padé `expm` overflow.
4. `hurwitz_complex_eigenvalue_neg_re`: For every dimension `n`, every unconstrained
   real matrix triple `(M, W, L)`, and every `epsR > 0`, `epsQ > 0`, `cMax > 0`,
   every complex eigenvalue `λ ∈ ℂ` of `G` has strictly negative real part `λ.re < 0`.
5. `subordinated_ou_nll_unique_min`: For any squared residual `s > 0`, the subordinated
   Ornstein-Uhlenbeck negative log-likelihood term `log(dt) + s / dt` attains its
   unique global minimum at `dt = s`, identifying the economic clock gauge.
-/

namespace NAAR.ClockWarped

open Matrix BigOperators

/-! ### 1. Economic Clock Positivity, Bounds, and Exact Nesting -/

noncomputable def clockSpeed (maxLogDt raw : ℝ) : ℝ :=
  Real.exp (maxLogDt * Real.tanh raw)

lemma abs_tanh_lt_one (x : ℝ) : |Real.tanh x| < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, abs_div]
  have hcosh_pos : 0 < Real.cosh x := Real.cosh_pos x
  rw [abs_of_pos hcosh_pos, div_lt_one hcosh_pos]
  rw [abs_lt, Real.sinh_eq, Real.cosh_eq]
  have h1 : 0 < Real.exp x := Real.exp_pos x
  have h2 : 0 < Real.exp (-x) := Real.exp_pos (-x)
  constructor <;> linarith

theorem clockSpeed_pos_and_bounded (maxLogDt raw : ℝ) (hM : 0 < maxLogDt) :
    0 < clockSpeed maxLogDt raw ∧
      Real.exp (-maxLogDt) < clockSpeed maxLogDt raw ∧
      clockSpeed maxLogDt raw < Real.exp maxLogDt := by
  unfold clockSpeed
  have h_abs : |Real.tanh raw| < 1 := abs_tanh_lt_one raw
  have h_lo : -1 < Real.tanh raw := (abs_lt.mp h_abs).1
  have h_hi : Real.tanh raw < 1 := (abs_lt.mp h_abs).2
  refine ⟨Real.exp_pos _, Real.exp_lt_exp.mpr ?_, Real.exp_lt_exp.mpr ?_⟩
  · nlinarith
  · nlinarith

theorem clockSpeed_zero_nesting (maxLogDt : ℝ) :
    clockSpeed maxLogDt 0 = 1 := by
  unfold clockSpeed
  simp [Real.tanh_zero]

/-! ### 2. Hurwitz-Stable Norm-Bounded Generator `G = -c * (R + J) * Q` -/

def RMat {n : ℕ} (M : Matrix (Fin n) (Fin n) ℝ) (epsR : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  M * Mᵀ + epsR • (1 : Matrix (Fin n) (Fin n) ℝ)

def JMat {n : ℕ} (W : Matrix (Fin n) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  W - Wᵀ

def QMat {n : ℕ} (L : Matrix (Fin n) (Fin n) ℝ) (epsQ : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  L * Lᵀ + epsQ • (1 : Matrix (Fin n) (Fin n) ℝ)

def GRaw {n : ℕ} (M W L : Matrix (Fin n) (Fin n) ℝ) (epsR epsQ : ℝ) :
    Matrix (Fin n) (Fin n) ℝ :=
  -(RMat M epsR + JMat W) * QMat L epsQ

def frobNormSq {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, (A i j) ^ 2

noncomputable def normScale {n : ℕ} (cMax : ℝ) (A : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  cMax / Real.sqrt (cMax ^ 2 + frobNormSq A)

noncomputable def GMat {n : ℕ} (M W L : Matrix (Fin n) (Fin n) ℝ)
    (epsR epsQ cMax : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  normScale cMax (GRaw M W L epsR epsQ) • GRaw M W L epsR epsQ

lemma frobNormSq_nonneg {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) : 0 ≤ frobNormSq A := by
  unfold frobNormSq
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma normScale_pos {n : ℕ} (cMax : ℝ) (hc : 0 < cMax) (A : Matrix (Fin n) (Fin n) ℝ) :
    0 < normScale cMax A := by
  unfold normScale
  have hfn : 0 ≤ frobNormSq A := frobNormSq_nonneg A
  have hden : 0 < Real.sqrt (cMax ^ 2 + frobNormSq A) := Real.sqrt_pos.mpr (by positivity)
  exact div_pos hc hden

theorem generator_frobNormSq_lt_cMax_sq {n : ℕ} (M W L : Matrix (Fin n) (Fin n) ℝ)
    (epsR epsQ cMax : ℝ) (hc : 0 < cMax) :
    frobNormSq (GMat M W L epsR epsQ cMax) < cMax ^ 2 := by
  set A := GRaw M W L epsR epsQ
  set s := normScale cMax A
  have hfn : 0 ≤ frobNormSq A := frobNormSq_nonneg A
  have h_scale_sq : frobNormSq (s • A) = s ^ 2 * frobNormSq A := by
    unfold frobNormSq
    simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
  change frobNormSq (s • A) < cMax ^ 2
  rw [h_scale_sq]
  have hrad_pos : 0 < cMax ^ 2 + frobNormSq A := by positivity
  have hs_sq : s ^ 2 = cMax ^ 2 / (cMax ^ 2 + frobNormSq A) := by
    change (cMax / Real.sqrt (cMax ^ 2 + frobNormSq A)) ^ 2 = _
    rw [div_pow, Real.sq_sqrt (le_of_lt hrad_pos)]
  rw [hs_sq, div_mul_eq_mul_div, div_lt_iff₀ hrad_pos]
  have hc4 : 0 < cMax ^ 4 := by positivity
  linarith [show cMax ^ 2 * (cMax ^ 2 + frobNormSq A) = cMax ^ 4 + cMax ^ 2 * frobNormSq A by ring]

/-! ### 3. Complex Hermitian Quadratic-Form Lemmas & Hurwitz Theorem -/

private lemma complex_normSq_vec_pos {n : ℕ} (v : Fin n → ℂ) (hv : v ≠ 0) :
    0 < ∑ i : Fin n, Complex.normSq (v i) := by
  have h_ex : ∃ i : Fin n, v i ≠ 0 := by
    by_contra h
    push Not at h
    exact hv (funext h)
  rcases h_ex with ⟨i0, hi0⟩
  have h_pos : 0 < Complex.normSq (v i0) := Complex.normSq_pos.mpr hi0
  have h_le : Complex.normSq (v i0) ≤ ∑ i : Fin n, Complex.normSq (v i) :=
    Finset.single_le_sum (fun i _ => Complex.normSq_nonneg (v i)) (Finset.mem_univ i0)
  linarith

private lemma real_gram_hermitian_re {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℂ) :
    (∑ i : Fin n, ∑ j : Fin n,
      starRingEnd ℂ (v i) * (((A * Aᵀ) i j : ℝ) : ℂ) * v j).re =
      ∑ k : Fin n, Complex.normSq (∑ i : Fin n, ((A i k : ℝ) : ℂ) * v i) := by
  have h_lhs :
      ∑ i : Fin n, ∑ j : Fin n,
        starRingEnd ℂ (v i) * (((A * Aᵀ) i j : ℝ) : ℂ) * v j =
      ∑ k : Fin n,
        starRingEnd ℂ (∑ i : Fin n, ((A i k : ℝ) : ℂ) * v i) *
          (∑ j : Fin n, ((A j k : ℝ) : ℂ) * v j) := by
    calc
      ∑ i : Fin n, ∑ j : Fin n,
          starRingEnd ℂ (v i) * (((A * Aᵀ) i j : ℝ) : ℂ) * v j
          = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n,
              starRingEnd ℂ (((A i k : ℝ) : ℂ) * v i) * (((A j k : ℝ) : ℂ) * v j) := by
              congr 1; ext i; congr 1; ext j
              simp only [Matrix.mul_apply, Matrix.transpose_apply, Complex.ofReal_sum,
                Complex.ofReal_mul, Finset.mul_sum, Finset.sum_mul]
              congr 1; ext k
              simp only [map_mul, Complex.conj_ofReal]
              ring
      _ = ∑ i : Fin n, ∑ k : Fin n, ∑ j : Fin n,
              starRingEnd ℂ (((A i k : ℝ) : ℂ) * v i) * (((A j k : ℝ) : ℂ) * v j) := by
              congr 1; ext i
              exact Finset.sum_comm
      _ = ∑ k : Fin n, ∑ i : Fin n, ∑ j : Fin n,
              starRingEnd ℂ (((A i k : ℝ) : ℂ) * v i) * (((A j k : ℝ) : ℂ) * v j) :=
              Finset.sum_comm
      _ = ∑ k : Fin n,
              starRingEnd ℂ (∑ i : Fin n, ((A i k : ℝ) : ℂ) * v i) *
                (∑ j : Fin n, ((A j k : ℝ) : ℂ) * v j) := by
              congr 1; ext k
              rw [map_sum, Finset.sum_mul]
              congr 1; ext i
              rw [Finset.mul_sum]
  rw [h_lhs, Complex.re_sum]
  congr 1; ext k
  rw [Complex.mul_re, Complex.conj_re, Complex.conj_im, Complex.normSq_apply]
  ring

private lemma real_symm_hermitian_im_zero {n : ℕ} (S : Matrix (Fin n) (Fin n) ℝ)
    (hS : ∀ i j, S i j = S j i) (v : Fin n → ℂ) :
    (∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((S i j : ℝ) : ℂ) * v j).im = 0 := by
  have h_neg :
      (∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((S i j : ℝ) : ℂ) * v j).im =
      -(∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((S i j : ℝ) : ℂ) * v j).im := by
    simp only [Complex.im_sum]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    congr 1; ext j
    rw [← Finset.sum_neg_distrib]
    congr 1; ext i
    rw [hS i j]
    simp only [Complex.mul_im, Complex.mul_re, Complex.conj_re, Complex.conj_im,
      Complex.ofReal_re, Complex.ofReal_im]
    ring
  linarith

private lemma real_skew_hermitian_re_zero {n : ℕ} (J : Matrix (Fin n) (Fin n) ℝ)
    (hJ : ∀ i j, J j i = -J i j) (v : Fin n → ℂ) :
    (∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((J i j : ℝ) : ℂ) * v j).re = 0 := by
  have h_neg :
      (∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((J i j : ℝ) : ℂ) * v j).re =
      -(∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((J i j : ℝ) : ℂ) * v j).re := by
    simp only [Complex.re_sum]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    congr 1; ext j
    rw [← Finset.sum_neg_distrib]
    congr 1; ext i
    rw [hJ j i]
    simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im,
      Complex.ofReal_re, Complex.ofReal_im]
    ring
  linarith

private lemma pd_gram_form_re_ge {n : ℕ} (A : Matrix (Fin n) (Fin n) ℝ) (eps : ℝ)
    (v : Fin n → ℂ) :
    (∑ i : Fin n, ∑ j : Fin n,
        starRingEnd ℂ (v i) * (((A * Aᵀ + eps • (1 : Matrix (Fin n) (Fin n) ℝ)) i j : ℝ) : ℂ) *
          v j).re ≥
      eps * ∑ i : Fin n, Complex.normSq (v i) := by
  have h1 :
      ∑ i : Fin n, ∑ j : Fin n,
        starRingEnd ℂ (v i) *
          (((eps • (1 : Matrix (Fin n) (Fin n) ℝ)) i j : ℝ) : ℂ) * v j =
      (eps : ℂ) * ∑ i : Fin n, starRingEnd ℂ (v i) * v i := by
    rw [Finset.mul_sum]
    congr 1; ext i
    rw [Finset.sum_eq_single i]
    · simp only [Matrix.smul_apply, Matrix.one_apply_eq, smul_eq_mul, mul_one]
      ring
    · intro j _ hji
      simp [Matrix.smul_apply, Matrix.one_apply_ne (Ne.symm hji)]
    · intro hi
      exact absurd (Finset.mem_univ i) hi
  have hsplit :
      ∑ i : Fin n, ∑ j : Fin n,
        starRingEnd ℂ (v i) * (((A * Aᵀ + eps • (1 : Matrix (Fin n) (Fin n) ℝ)) i j : ℝ) : ℂ) *
          v j =
      (∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * (((A * Aᵀ) i j : ℝ) : ℂ) * v j) +
      (eps : ℂ) * ∑ i : Fin n, starRingEnd ℂ (v i) * v i := by
    rw [← h1, ← Finset.sum_add_distrib]
    congr 1; ext i
    rw [← Finset.sum_add_distrib]
    congr 1; ext j
    simp only [Matrix.add_apply, Complex.ofReal_add]
    ring
  rw [hsplit, Complex.add_re, real_gram_hermitian_re]
  have h_id_re : ((eps : ℂ) * ∑ i : Fin n, starRingEnd ℂ (v i) * v i).re =
      eps * ∑ i : Fin n, Complex.normSq (v i) := by
    rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero, Complex.re_sum]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    rw [Complex.mul_re, Complex.conj_re, Complex.conj_im, Complex.normSq_apply]
    ring
  rw [h_id_re]
  have h_nonneg : 0 ≤ ∑ k : Fin n, Complex.normSq (∑ i : Fin n, ((A i k : ℝ) : ℂ) * v i) :=
    Finset.sum_nonneg fun _ _ => Complex.normSq_nonneg _
  linarith

/--
**Complex Hurwitz Stability Theorem for `ClockWarpedVAR`.**

For EVERY dimension `n`, EVERY unconstrained real matrix triple `(M, W, L)`,
and EVERY `epsR > 0`, `epsQ > 0`, `cMax > 0`, every complex eigenvalue `λ ∈ ℂ`
of the norm-bounded generator `G = GMat M W L epsR epsQ cMax` satisfies `λ.re < 0`.
-/
theorem hurwitz_complex_eigenvalue_neg_re {n : ℕ}
    (M W L : Matrix (Fin n) (Fin n) ℝ)
    (epsR epsQ cMax : ℝ) (hR : 0 < epsR) (hQ : 0 < epsQ) (hc : 0 < cMax)
    (v : Fin n → ℂ) (hv : v ≠ 0) (lam : ℂ)
    (heig : ∀ i : Fin n, ∑ j : Fin n, ((GMat M W L epsR epsQ cMax i j : ℝ) : ℂ) * v j = lam * v i) :
    lam.re < 0 := by
  set Q := QMat L epsQ
  set R := RMat M epsR
  set J := JMat W
  set s := normScale cMax (GRaw M W L epsR epsQ)
  have hs : 0 < s := normScale_pos cMax hc (GRaw M W L epsR epsQ)
  set q : Fin n → ℂ := fun i => ∑ j : Fin n, ((Q i j : ℝ) : ℂ) * v j

  -- Step 1: α = ⟨v, Q v⟩ is strictly positive and purely real
  have hQ_symm : ∀ i j, Q i j = Q j i := by
    intro i j
    simp only [Q, QMat, Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, eq_comm]
    congr 1
    exact Finset.sum_congr rfl fun k _ => mul_comm _ _
  set alphaC : ℂ := ∑ i : Fin n, ∑ j : Fin n, starRingEnd ℂ (v i) * ((Q i j : ℝ) : ℂ) * v j
  have h_alpha_re_ge : alphaC.re ≥ epsQ * ∑ i : Fin n, Complex.normSq (v i) :=
    pd_gram_form_re_ge L epsQ v
  have hv_norm_pos : 0 < ∑ i : Fin n, Complex.normSq (v i) := complex_normSq_vec_pos v hv
  have h_alpha_re_pos : 0 < alphaC.re := by nlinarith
  have h_alpha_im : alphaC.im = 0 := real_symm_hermitian_im_zero Q hQ_symm v

  -- Step 2: q = Q v is nonzero (otherwise alphaC = 0)
  have hq_ne : q ≠ 0 := by
    intro hq0
    have h_zero : alphaC = 0 := by
      have h_eq : alphaC = ∑ i : Fin n, starRingEnd ℂ (v i) * q i := by
        unfold alphaC q
        congr 1; ext i
        rw [Finset.mul_sum]
        congr 1; ext j; ring
      rw [h_eq]
      simp [hq0]
    rw [h_zero] at h_alpha_re_pos
    simp at h_alpha_re_pos

  -- Step 3: ⟨q, v⟩ = conj(alphaC) = alphaC.re (real and positive)
  have h_qv : (∑ i : Fin n, starRingEnd ℂ (q i) * v i) = (alphaC.re : ℂ) := by
    have h_conj : ∑ i : Fin n, starRingEnd ℂ (q i) * v i = starRingEnd ℂ alphaC := by
      unfold q alphaC
      rw [map_sum]
      congr 1; ext i
      rw [map_sum, map_sum, Finset.sum_mul]
      congr 1; ext j
      simp only [map_mul, Complex.conj_ofReal, starRingEnd_self_apply]
      ring
    rw [h_conj]
    apply Complex.ext
    · simp
    · simp [h_alpha_im]

  -- Step 4: Evaluate ⟨q, G v⟩ both via eigenpair (lam * alphaC.re) and via G = -s (R + J) Q
  have h_lhs : (∑ i : Fin n, starRingEnd ℂ (q i) * (lam * v i)).re = lam.re * alphaC.re := by
    have h_pull : ∑ i : Fin n, starRingEnd ℂ (q i) * (lam * v i) =
        lam * ∑ i : Fin n, starRingEnd ℂ (q i) * v i := by
      rw [Finset.mul_sum]
      congr 1; ext i; ring
    rw [h_pull, h_qv, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero, sub_zero]

  have h_Gv_eq : ∀ i : Fin n,
      ∑ j : Fin n, ((GMat M W L epsR epsQ cMax i j : ℝ) : ℂ) * v j =
        -(s : ℂ) * ∑ k : Fin n, (((R i k + J i k : ℝ) : ℂ) * q k) := by
    intro i
    have hG_entry : ∀ j : Fin n,
        GMat M W L epsR epsQ cMax i j =
          -s * ∑ k : Fin n, (R i k + J i k) * Q k j := by
      intro j
      change s * ((-(R + J) * Q) i j) = -s * ∑ k : Fin n, (R i k + J i k) * Q k j
      have h_inner : (-(R + J) * Q) i j = -∑ k : Fin n, (R i k + J i k) * Q k j := by
        rw [Matrix.neg_mul, Matrix.neg_apply, Matrix.mul_apply]
        congr 1
      rw [h_inner]
      ring
    calc
      ∑ j : Fin n, ((GMat M W L epsR epsQ cMax i j : ℝ) : ℂ) * v j
          = ∑ j : Fin n,
              (-(s : ℂ) * ∑ k : Fin n, (((R i k + J i k : ℝ) : ℂ) * ((Q k j : ℝ) : ℂ))) * v j := by
              congr 1; ext j
              rw [hG_entry j]
              simp only [Complex.ofReal_mul, Complex.ofReal_neg, Complex.ofReal_sum,
                Complex.ofReal_add]
      _ = -(s : ℂ) * ∑ k : Fin n, (((R i k + J i k : ℝ) : ℂ) * q k) := by
              simp only [q, Finset.mul_sum, Finset.sum_mul]
              rw [Finset.sum_comm]
              congr 1; ext k; congr 1; ext j; ring

  have h_rhs_eq :
      ∑ i : Fin n, starRingEnd ℂ (q i) * (lam * v i) =
      -(s : ℂ) *
        ((∑ i : Fin n, ∑ k : Fin n, starRingEnd ℂ (q i) * ((R i k : ℝ) : ℂ) * q k) +
         (∑ i : Fin n, ∑ k : Fin n, starRingEnd ℂ (q i) * ((J i k : ℝ) : ℂ) * q k)) := by
    have h_step : ∑ i : Fin n, starRingEnd ℂ (q i) * (lam * v i) =
        ∑ i : Fin n, starRingEnd ℂ (q i) *
          (-(s : ℂ) * ∑ k : Fin n, (((R i k + J i k : ℝ) : ℂ) * q k)) := by
      congr 1; ext i
      rw [← heig i, h_Gv_eq i]
    rw [h_step, ← Finset.sum_add_distrib, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    rw [← Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro k _
    simp only [Complex.ofReal_add]
    ring

  have hJ_skew : ∀ i j, J j i = -J i j := by
    intro i j
    simp only [J, JMat, Matrix.sub_apply, Matrix.transpose_apply]
    ring
  have hJ_zero :
      (∑ i : Fin n, ∑ k : Fin n, starRingEnd ℂ (q i) * ((J i k : ℝ) : ℂ) * q k).re = 0 :=
    real_skew_hermitian_re_zero J hJ_skew q
  have hR_ge :
      (∑ i : Fin n, ∑ k : Fin n, starRingEnd ℂ (q i) * ((R i k : ℝ) : ℂ) * q k).re ≥
        epsR * ∑ i : Fin n, Complex.normSq (q i) :=
    pd_gram_form_re_ge M epsR q
  have hq_norm_pos : 0 < ∑ i : Fin n, Complex.normSq (q i) := complex_normSq_vec_pos q hq_ne
  have hR_pos :
      0 < (∑ i : Fin n, ∑ k : Fin n, starRingEnd ℂ (q i) * ((R i k : ℝ) : ℂ) * q k).re := by
    have hprod : 0 < epsR * ∑ i : Fin n, Complex.normSq (q i) := mul_pos hR hq_norm_pos
    linarith

  have h_prod_neg : lam.re * alphaC.re < 0 := by
    rw [← h_lhs, h_rhs_eq]
    rw [Complex.mul_re, Complex.neg_re, Complex.ofReal_re, Complex.neg_im, Complex.ofReal_im,
      neg_zero, zero_mul, sub_zero, Complex.add_re, hJ_zero, add_zero]
    nlinarith

  nlinarith

/-! ### 4. Subordinated Ornstein-Uhlenbeck Clock Identification -/

/--
For any positive squared residual `s > 0`, the subordinated OU negative log-likelihood
term `log(dt) + s / dt` has unique global minimum `1 + log(s)` at `dt = s`.
-/
theorem subordinated_ou_nll_unique_min (s dt : ℝ) (hs : 0 < s) (hdt : 0 < dt) :
    1 + Real.log s ≤ Real.log dt + s / dt ∧
      (dt ≠ s → 1 + Real.log s < Real.log dt + s / dt) := by
  have hx_pos : 0 < s / dt := div_pos hs hdt
  have h_log_div : Real.log (s / dt) = Real.log s - Real.log dt :=
    Real.log_div (ne_of_gt hs) (ne_of_gt hdt)
  constructor
  · have h_le : Real.log (s / dt) ≤ s / dt - 1 := Real.log_le_sub_one_of_pos hx_pos
    linarith
  · intro hne
    have hx_ne : s / dt ≠ 1 := by
      intro h1
      have : s = dt := (div_eq_one_iff_eq (ne_of_gt hdt)).mp h1
      exact hne this.symm
    have h_lt_exp : s / dt < Real.exp (s / dt - 1) := by
      have hsub_ne : s / dt - 1 ≠ 0 := sub_ne_zero.mpr hx_ne
      have h := Real.add_one_lt_exp hsub_ne
      linarith
    have h_lt_log : Real.log (s / dt) < s / dt - 1 := by
      have h := Real.log_lt_log hx_pos h_lt_exp
      rwa [Real.log_exp] at h
    linarith

/-! ### 5. Euclidean-Dissipative Hurwitz Contraction (`Q = I`, Zero Non-Normal Transient Growth) -/

/--
When `Q = I` (`L = 0`, `epsQ = 1`), the generator `G_euclid = -s * (R + J)` satisfies strict
Euclidean quadratic dissipation `xᵀ G_euclid x ≤ -s * epsR * ‖x‖₂² < 0` for EVERY nonzero
real state `x ≠ 0`. By Lumer-Phillips, `‖exp(G_euclid * dt)‖₂ ≤ exp(-s * epsR * dt) < 1`
at every finite horizon `h` and under arbitrary clock warping `dt_t > 0`, eliminating
non-normal transient growth completely.
-/
theorem euclidean_hurwitz_strict_dissipation {n : ℕ}
    (M W : Matrix (Fin n) (Fin n) ℝ)
    (epsR cMax : ℝ) (hR : 0 < epsR) (hc : 0 < cMax)
    (x : Fin n → ℝ) (hx : x ≠ 0) :
    ∑ i : Fin n, x i * (∑ j : Fin n, GMat M W 0 epsR 1 cMax i j * x j) ≤
      -(normScale cMax (GRaw M W 0 epsR 1) * epsR * ∑ i : Fin n, (x i) ^ 2) ∧
    ∑ i : Fin n, x i * (∑ j : Fin n, GMat M W 0 epsR 1 cMax i j * x j) < 0 := by
  set R := RMat M epsR
  set J := JMat W
  set s := normScale cMax (GRaw M W 0 epsR 1)
  have hs : 0 < s := normScale_pos cMax hc (GRaw M W 0 epsR 1)
  have hQ_id : QMat (0 : Matrix (Fin n) (Fin n) ℝ) 1 = (1 : Matrix (Fin n) (Fin n) ℝ) := by
    simp [QMat]
  have hG_entry : ∀ i j : Fin n, GMat M W 0 epsR 1 cMax i j = -s * (R i j + J i j) := by
    intro i j
    change s * ((-(R + J) * QMat (0 : Matrix (Fin n) (Fin n) ℝ) 1) i j) = -s * (R i j + J i j)
    rw [hQ_id, Matrix.mul_one, Matrix.neg_apply, Matrix.add_apply]
    ring
  have hJ_zero : ∑ i : Fin n, ∑ j : Fin n, x i * J i j * x j = 0 := by
    have h_neg :
        ∑ i : Fin n, ∑ j : Fin n, x i * J i j * x j =
        -(∑ i : Fin n, ∑ j : Fin n, x i * J i j * x j) := by
      conv_lhs => rw [Finset.sum_comm]
      rw [← Finset.sum_neg_distrib]
      congr 1; ext j
      rw [← Finset.sum_neg_distrib]
      congr 1; ext i
      simp only [J, JMat, Matrix.sub_apply, Matrix.transpose_apply]
      ring
    linarith
  have hR_ge : ∑ i : Fin n, ∑ j : Fin n, x i * R i j * x j ≥ epsR * ∑ i : Fin n, (x i) ^ 2 := by
    have h_gram :
        ∑ i : Fin n, ∑ j : Fin n, x i * (M * Mᵀ) i j * x j =
        ∑ k : Fin n, (∑ i : Fin n, M i k * x i) ^ 2 := by
      calc
        ∑ i : Fin n, ∑ j : Fin n, x i * (M * Mᵀ) i j * x j
            = ∑ i : Fin n, ∑ j : Fin n, ∑ k : Fin n, (M i k * x i) * (M j k * x j) := by
              congr 1; ext i; congr 1; ext j
              simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul]
              congr 1; ext k; ring
        _ = ∑ i : Fin n, ∑ k : Fin n, ∑ j : Fin n, (M i k * x i) * (M j k * x j) := by
              congr 1; ext i; exact Finset.sum_comm
        _ = ∑ k : Fin n, ∑ i : Fin n, ∑ j : Fin n, (M i k * x i) * (M j k * x j) :=
              Finset.sum_comm
        _ = ∑ k : Fin n, (∑ i : Fin n, M i k * x i) ^ 2 := by
              congr 1; ext k
              rw [sq, Finset.sum_mul]
              congr 1; ext i
              rw [Finset.mul_sum]
    have h_id :
        ∑ i : Fin n, ∑ j : Fin n,
          x i * ((epsR • (1 : Matrix (Fin n) (Fin n) ℝ)) i j) * x j =
        epsR * ∑ i : Fin n, (x i) ^ 2 := by
      rw [Finset.mul_sum]
      congr 1; ext i
      rw [Finset.sum_eq_single i]
      · simp [Matrix.smul_apply, Matrix.one_apply_eq]; ring
      · intro j _ hji
        simp [Matrix.smul_apply, Matrix.one_apply_ne (Ne.symm hji)]
      · intro hi
        exact absurd (Finset.mem_univ i) hi
    have h_split :
        ∑ i : Fin n, ∑ j : Fin n, x i * R i j * x j =
        (∑ i : Fin n, ∑ j : Fin n, x i * (M * Mᵀ) i j * x j) +
        (∑ i : Fin n, ∑ j : Fin n,
          x i * ((epsR • (1 : Matrix (Fin n) (Fin n) ℝ)) i j) * x j) := by
      rw [← Finset.sum_add_distrib]
      congr 1; ext i
      rw [← Finset.sum_add_distrib]
      congr 1; ext j
      simp only [R, RMat, Matrix.add_apply]
      ring
    rw [h_split, h_gram, h_id]
    have h_sq_nonneg : 0 ≤ ∑ k : Fin n, (∑ i : Fin n, M i k * x i) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    linarith
  have h_quad :
      ∑ i : Fin n, x i * (∑ j : Fin n, GMat M W 0 epsR 1 cMax i j * x j) =
      -s * (∑ i : Fin n, ∑ j : Fin n, x i * R i j * x j) := by
    have h_expand :
        ∑ i : Fin n, x i * (∑ j : Fin n, GMat M W 0 epsR 1 cMax i j * x j) =
        -s * ((∑ i : Fin n, ∑ j : Fin n, x i * R i j * x j) +
              (∑ i : Fin n, ∑ j : Fin n, x i * J i j * x j)) := by
      rw [← Finset.sum_add_distrib, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [← Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro j _
      rw [hG_entry i j]
      ring
    rw [h_expand, hJ_zero, add_zero]
  have hx_norm_pos : 0 < ∑ i : Fin n, (x i) ^ 2 := by
    have h_ex : ∃ i : Fin n, x i ≠ 0 := by
      by_contra h
      push Not at h
      exact hx (funext h)
    rcases h_ex with ⟨i0, hi0⟩
    have h_pos : 0 < (x i0) ^ 2 := sq_pos_of_ne_zero hi0
    have h_le : (x i0) ^ 2 ≤ ∑ i : Fin n, (x i) ^ 2 :=
      Finset.single_le_sum (fun i _ => sq_nonneg (x i)) (Finset.mem_univ i0)
    linarith
  rw [h_quad]
  constructor
  · nlinarith
  · have h_pos : 0 < s * (epsR * ∑ i : Fin n, (x i) ^ 2) := mul_pos hs (mul_pos hR hx_norm_pos)
    nlinarith

end NAAR.ClockWarped
