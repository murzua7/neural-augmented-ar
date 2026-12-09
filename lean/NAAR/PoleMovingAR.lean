import Mathlib.Basic.Complex.Basic
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic

/-!
# Formal Verification of Idea 2: Pole-Moving Schur-Stable AR with Budgeted Bubble Escape

This file formally proves the core mathematical theorems implemented in
`naar/pole_moving_ar.py`:

1. `poles_to_ar4_exact_factorization` and `ar4_schur_stable_when_poles_in_disk`:
   The explicit real-arithmetic AR(4) formula `poles_to_ar4_coeffs(lam1, lam2, r_c, omega)`
   factors the characteristic polynomial identically over `ℂ` into roots
   `{lam1, lam2, r_c * exp(i * omega), r_c * exp(-i * omega)}`, guaranteeing exact
   Schur stability (`‖z‖ < 1` for every root) whenever `|lam1| < 1`, `|lam2| < 1`,
   and `0 ≤ r_c < 1`.
2. `bubble_tank_exact_invariant`: The instability energy tank update
   `E_{t+1} = (1 - drain * u_t) * E_t + refill * (1 - u_t)^2 * (E_max - E_t)`
   stays algebraically inside `[0, E_max]` with ZERO clipping and ZERO branching.
3. `bubble_tank_adversarial_geometric_drain` and `bubble_cumulative_spend_bounded`:
   Under sustained maximum escape (`u_t = 1`), `E_n = (1 - drain)^n * E_0 → 0`
   and total cumulative spend over ANY finite horizon `N` is bounded by `E_0 ≤ E_max`.
4. `bubble_pole_upper_bound`, `bubble_pole_can_cross_unit_circle`, and
   `bubble_pole_guaranteed_snap_back`: The dominant pole can genuinely cross the
   unit circle (`|lam1| > 1`) when the tank is charged, is strictly capped at
   `r_stable + max_excess`, and is guaranteed to snap strictly back inside the
   unit circle (`|lam1| < 1`) after a finite number of steps even under adversarial `u_t = 1`.
5. `levinson_durbin_order2_schur_stable`: Order-2 Levinson-Durbin coefficients
   `phi1 = r1 * (1 - r2)`, `phi2 = r2` with `|r1| < 1`, `|r2| < 1` have every
   complex characteristic root strictly inside the unit disk.
-/

namespace NAAR.PoleMoving

open Complex Filter Topology BigOperators

/-! ### 1. Exact AR(4) Pole Factorization and Schur Stability -/

noncomputable def phi1 (lam1 lam2 rC omega : ℝ) : ℝ :=
  (lam1 + lam2) + 2 * rC * Real.cos omega

noncomputable def phi2 (lam1 lam2 rC omega : ℝ) : ℝ :=
  -(lam1 * lam2 + rC ^ 2 + (lam1 + lam2) * (2 * rC * Real.cos omega))

noncomputable def phi3 (lam1 lam2 rC omega : ℝ) : ℝ :=
  (lam1 + lam2) * rC ^ 2 + (lam1 * lam2) * (2 * rC * Real.cos omega)

noncomputable def phi4 (lam1 lam2 rC _omega : ℝ) : ℝ :=
  -(lam1 * lam2) * rC ^ 2

private lemma complex_conjugate_pair_sum (rC omega : ℝ) :
    ((rC : ℂ) * Complex.exp (Complex.I * omega)) +
      ((rC : ℂ) * Complex.exp (-(Complex.I * omega))) =
      ((2 * rC * Real.cos omega : ℝ) : ℂ) := by
  have h1 : Complex.exp (Complex.I * (omega : ℂ)) =
      (Real.cos omega : ℂ) + (Real.sin omega : ℂ) * Complex.I := by
    rw [mul_comm, Complex.exp_mul_I]
    simp [Complex.ofReal_cos, Complex.ofReal_sin]
  have h2 : Complex.exp (-(Complex.I * (omega : ℂ))) =
      (Real.cos omega : ℂ) - (Real.sin omega : ℂ) * Complex.I := by
    have : -(Complex.I * (omega : ℂ)) = ((-omega : ℝ) : ℂ) * Complex.I := by push_cast; ring
    rw [this, Complex.exp_mul_I]
    simp [Complex.ofReal_cos, Complex.ofReal_sin]
    ring
  rw [h1, h2]
  push_cast
  ring

private lemma complex_conjugate_pair_prod (rC omega : ℝ) :
    ((rC : ℂ) * Complex.exp (Complex.I * omega)) *
      ((rC : ℂ) * Complex.exp (-(Complex.I * omega))) =
      ((rC ^ 2 : ℝ) : ℂ) := by
  calc
    ((rC : ℂ) * Complex.exp (Complex.I * omega)) *
        ((rC : ℂ) * Complex.exp (-(Complex.I * omega)))
        = (rC : ℂ) ^ 2 * (Complex.exp (Complex.I * omega) * Complex.exp (-(Complex.I * omega))) := by
            ring
    _ = (rC : ℂ) ^ 2 * Complex.exp ((Complex.I * omega) + -(Complex.I * omega)) := by
            rw [← Complex.exp_add]
    _ = ((rC ^ 2 : ℝ) : ℂ) := by
            simp

/-- Exact lag-polynomial identity over `ℂ` matching `poles_to_ar4_coeffs`. -/
theorem poles_to_ar4_exact_factorization (lam1 lam2 rC omega : ℝ) (z : ℂ) :
    1 - (phi1 lam1 lam2 rC omega : ℂ) * z
      - (phi2 lam1 lam2 rC omega : ℂ) * z ^ 2
      - (phi3 lam1 lam2 rC omega : ℂ) * z ^ 3
      - (phi4 lam1 lam2 rC omega : ℂ) * z ^ 4 =
    (1 - (lam1 : ℂ) * z) * (1 - (lam2 : ℂ) * z) *
      (1 - (rC : ℂ) * Complex.exp (Complex.I * omega) * z) *
      (1 - (rC : ℂ) * Complex.exp (-(Complex.I * omega)) * z) := by
  set p1 : ℂ := (rC : ℂ) * Complex.exp (Complex.I * omega)
  set p2 : ℂ := (rC : ℂ) * Complex.exp (-(Complex.I * omega))
  have hsum : p1 + p2 = ((2 * rC * Real.cos omega : ℝ) : ℂ) := complex_conjugate_pair_sum rC omega
  have hprod : p1 * p2 = ((rC ^ 2 : ℝ) : ℂ) := complex_conjugate_pair_prod rC omega
  have h_quad : (1 - p1 * z) * (1 - p2 * z) =
      1 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ) * z ^ 2 := by
    calc
      (1 - p1 * z) * (1 - p2 * z) = 1 - (p1 + p2) * z + (p1 * p2) * z ^ 2 := by ring
      _ = 1 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ) * z ^ 2 := by
            rw [hsum, hprod]
  calc
    1 - (phi1 lam1 lam2 rC omega : ℂ) * z
      - (phi2 lam1 lam2 rC omega : ℂ) * z ^ 2
      - (phi3 lam1 lam2 rC omega : ℂ) * z ^ 3
      - (phi4 lam1 lam2 rC omega : ℂ) * z ^ 4
        = (1 - (lam1 : ℂ) * z) * (1 - (lam2 : ℂ) * z) *
            (1 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ) * z ^ 2) := by
            unfold phi1 phi2 phi3 phi4
            push_cast
            ring
    _ = (1 - (lam1 : ℂ) * z) * (1 - (lam2 : ℂ) * z) * ((1 - p1 * z) * (1 - p2 * z)) := by
            rw [← h_quad]
    _ = (1 - (lam1 : ℂ) * z) * (1 - (lam2 : ℂ) * z) * (1 - p1 * z) * (1 - p2 * z) := by ring

/-- Exact monic companion characteristic polynomial factorization over `ℂ`. -/
theorem ar4_companion_poly_factorization (lam1 lam2 rC omega : ℝ) (z : ℂ) :
    z ^ 4 - (phi1 lam1 lam2 rC omega : ℂ) * z ^ 3
      - (phi2 lam1 lam2 rC omega : ℂ) * z ^ 2
      - (phi3 lam1 lam2 rC omega : ℂ) * z
      - (phi4 lam1 lam2 rC omega : ℂ) =
    (z - (lam1 : ℂ)) * (z - (lam2 : ℂ)) *
      (z - (rC : ℂ) * Complex.exp (Complex.I * omega)) *
      (z - (rC : ℂ) * Complex.exp (-(Complex.I * omega))) := by
  set p1 : ℂ := (rC : ℂ) * Complex.exp (Complex.I * omega)
  set p2 : ℂ := (rC : ℂ) * Complex.exp (-(Complex.I * omega))
  have hsum : p1 + p2 = ((2 * rC * Real.cos omega : ℝ) : ℂ) := complex_conjugate_pair_sum rC omega
  have hprod : p1 * p2 = ((rC ^ 2 : ℝ) : ℂ) := complex_conjugate_pair_prod rC omega
  have h_quad : (z - p1) * (z - p2) =
      z ^ 2 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ) := by
    calc
      (z - p1) * (z - p2) = z ^ 2 - (p1 + p2) * z + p1 * p2 := by ring
      _ = z ^ 2 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ) := by
            rw [hsum, hprod]
  calc
    z ^ 4 - (phi1 lam1 lam2 rC omega : ℂ) * z ^ 3
      - (phi2 lam1 lam2 rC omega : ℂ) * z ^ 2
      - (phi3 lam1 lam2 rC omega : ℂ) * z
      - (phi4 lam1 lam2 rC omega : ℂ)
        = (z - (lam1 : ℂ)) * (z - (lam2 : ℂ)) *
            (z ^ 2 - ((2 * rC * Real.cos omega : ℝ) : ℂ) * z + ((rC ^ 2 : ℝ) : ℂ)) := by
            unfold phi1 phi2 phi3 phi4
            push_cast
            ring
    _ = (z - (lam1 : ℂ)) * (z - (lam2 : ℂ)) * ((z - p1) * (z - p2)) := by
            rw [← h_quad]
    _ = (z - (lam1 : ℂ)) * (z - (lam2 : ℂ)) * (z - p1) * (z - p2) := by ring

/-- Exact Schur stability: every complex root lies strictly inside the open unit disk. -/
theorem ar4_schur_stable_when_poles_in_disk (lam1 lam2 rC omega : ℝ)
    (h1 : |lam1| < 1) (h2 : |lam2| < 1) (hr0 : 0 ≤ rC) (hr1 : rC < 1)
    (z : ℂ)
    (hroot : z ^ 4 - (phi1 lam1 lam2 rC omega : ℂ) * z ^ 3
      - (phi2 lam1 lam2 rC omega : ℂ) * z ^ 2
      - (phi3 lam1 lam2 rC omega : ℂ) * z
      - (phi4 lam1 lam2 rC omega : ℂ) = 0) :
    ‖z‖ < 1 := by
  rw [ar4_companion_poly_factorization] at hroot
  simp only [mul_eq_zero, sub_eq_zero] at hroot
  rcases hroot with ((rfl | rfl) | rfl) | rfl
  · simpa [Complex.norm_real] using h1
  · simpa [Complex.norm_real] using h2
  · rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hr0]
    have hexp : ‖Complex.exp (Complex.I * (omega : ℂ))‖ = 1 := by
      rw [mul_comm]
      exact Complex.norm_exp_ofReal_mul_I omega
    rw [hexp, mul_one]
    exact hr1
  · rw [norm_mul, Complex.norm_real, Real.norm_of_nonneg hr0]
    have hexp : ‖Complex.exp (-(Complex.I * (omega : ℂ)))‖ = 1 := by
      have : -(Complex.I * (omega : ℂ)) = ((-omega : ℝ) : ℂ) * Complex.I := by push_cast; ring
      rw [this]
      exact Complex.norm_exp_ofReal_mul_I (-omega)
    rw [hexp, mul_one]
    exact hr1

/-! ### 2. Budgeted Bubble-Escape Instability Tank Invariants & Snap-Back -/

def tankNext (drain refill eMax E u : ℝ) : ℝ :=
  (1 - drain * u) * E + refill * (1 - u) ^ 2 * (eMax - E)

/-- Exact algebraic invariant `0 ≤ E_{t+1} ≤ E_max` with ZERO clipping or branching. -/
theorem bubble_tank_exact_invariant (drain refill eMax E u : ℝ)
    (hd0 : 0 < drain) (hd1 : drain < 1)
    (hr0 : 0 ≤ refill) (hr1 : refill ≤ 1)
    (_heMax : 0 < eMax)
    (hE0 : 0 ≤ E) (hE1 : E ≤ eMax)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1) :
    0 ≤ tankNext drain refill eMax E u ∧ tankNext drain refill eMax E u ≤ eMax := by
  unfold tankNext
  have h1 : 0 ≤ 1 - drain * u := by nlinarith
  have h2 : 0 ≤ eMax - E := by linarith
  have h3 : 0 ≤ (1 - u) ^ 2 := sq_nonneg _
  have h4 : (1 - u) ^ 2 ≤ 1 := by nlinarith
  have h5 : 0 ≤ refill * (1 - u) ^ 2 := mul_nonneg hr0 h3
  have h6 : refill * (1 - u) ^ 2 ≤ 1 := by nlinarith
  have hdu : 0 ≤ drain * u := mul_nonneg (le_of_lt hd0) hu0
  have h_term1_nn : 0 ≤ (1 - drain * u) * E := mul_nonneg h1 hE0
  have h_term2_nn : 0 ≤ refill * (1 - u) ^ 2 * (eMax - E) := mul_nonneg h5 h2
  have h_term1_le : (1 - drain * u) * E ≤ E := by nlinarith [mul_nonneg hdu hE0]
  have h_term2_le : refill * (1 - u) ^ 2 * (eMax - E) ≤ eMax - E := by nlinarith
  constructor <;> linarith

/-- Recursive tank state under sustained adversarial maximum escape (`u_t = 1`). -/
def tankAdversarial (drain E0 : ℝ) : ℕ → ℝ
  | 0 => E0
  | n + 1 => tankNext drain 0 1 (tankAdversarial drain E0 n) 1

/-- Notice that at `u = 1`, `refill` vanishes identically for EVERY `refill, eMax`. -/
lemma tankNext_at_one (drain refill eMax E : ℝ) :
    tankNext drain refill eMax E 1 = (1 - drain) * E := by
  unfold tankNext
  ring

theorem bubble_tank_adversarial_geometric_drain (drain E0 : ℝ) (n : ℕ) :
    tankAdversarial drain E0 n = (1 - drain) ^ n * E0 := by
  induction n with
  | zero => simp [tankAdversarial]
  | succ k ih =>
      simp only [tankAdversarial, tankNext_at_one, ih, pow_succ']
      ring

theorem bubble_cumulative_spend_exact (drain E0 : ℝ) (N : ℕ) :
    ∑ t ∈ Finset.range N, drain * tankAdversarial drain E0 t =
      E0 * (1 - (1 - drain) ^ N) := by
  induction N with
  | zero => simp
  | succ k ih =>
      rw [Finset.sum_range_succ, ih, bubble_tank_adversarial_geometric_drain, pow_succ]
      ring

theorem bubble_cumulative_spend_bounded (drain E0 eMax : ℝ)
    (hd0 : 0 < drain) (hd1 : drain < 1) (hE0 : 0 ≤ E0) (hE1 : E0 ≤ eMax) (N : ℕ) :
    ∑ t ∈ Finset.range N, drain * tankAdversarial drain E0 t ≤ eMax := by
  rw [bubble_cumulative_spend_exact]
  have hpow : 0 ≤ (1 - drain) ^ N := pow_nonneg (by linarith) N
  nlinarith

/-- Dominant pole with budgeted bubble escape matching `naar/pole_moving_ar.py`. -/
noncomputable def escapedLam1 (rStable maxExcess eMax lam1Stable u E : ℝ) : ℝ :=
  lam1Stable * (1 + (maxExcess / rStable) * (u * E / eMax))

theorem bubble_pole_upper_bound (rStable maxExcess eMax lam1Stable u E : ℝ)
    (hr : 0 < rStable) (hx : 0 ≤ maxExcess) (heMax : 0 < eMax)
    (hl : |lam1Stable| ≤ rStable)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1)
    (hE0 : 0 ≤ E) (hE1 : E ≤ eMax) :
    |escapedLam1 rStable maxExcess eMax lam1Stable u E| ≤ rStable + maxExcess := by
  unfold escapedLam1
  have h_frac_nonneg : 0 ≤ u * E / eMax := div_nonneg (mul_nonneg hu0 hE0) (le_of_lt heMax)
  have h_frac_le : u * E / eMax ≤ 1 := by
    rw [div_le_one heMax]
    nlinarith
  have h_boost_nonneg : 0 ≤ (maxExcess / rStable) * (u * E / eMax) :=
    mul_nonneg (div_nonneg hx (le_of_lt hr)) h_frac_nonneg
  have h_boost_le : (maxExcess / rStable) * (u * E / eMax) ≤ maxExcess / rStable := by
    have := mul_le_mul_of_nonneg_left h_frac_le (div_nonneg hx (le_of_lt hr))
    simpa using this
  have h_fac_nonneg : 0 ≤ 1 + (maxExcess / rStable) * (u * E / eMax) := by linarith
  rw [abs_mul, abs_of_nonneg h_fac_nonneg]
  have h_step : |lam1Stable| * (1 + (maxExcess / rStable) * (u * E / eMax)) ≤
      rStable * (1 + maxExcess / rStable) :=
    mul_le_mul hl (by linarith) h_fac_nonneg (le_of_lt hr)
  have h_simp : rStable * (1 + maxExcess / rStable) = rStable + maxExcess := by
    field_simp [ne_of_gt hr]
  linarith

theorem bubble_pole_can_cross_unit_circle (rStable maxExcess eMax : ℝ)
    (hr : 0 < rStable) (heMax : 0 < eMax) (h_cross : 1 < rStable + maxExcess) :
    1 < |escapedLam1 rStable maxExcess eMax rStable 1 eMax| := by
  unfold escapedLam1
  have h_simp : rStable * (1 + maxExcess / rStable * (1 * eMax / eMax)) = rStable + maxExcess := by
    field_simp [ne_of_gt hr, ne_of_gt heMax]
  rw [h_simp, abs_of_pos (by linarith)]
  exact h_cross

/--
**Guaranteed Finite-Horizon Snap-Back Theorem.**

Even if an adversarial neural network holds the escape gate permanently wide open (`u_t = 1`),
there exists a finite step `N*` after which the dominant pole snaps strictly back inside the
open unit disk (`|lam1(n)| < 1`) for EVERY `n ≥ N*`.
-/
theorem bubble_pole_guaranteed_snap_back (rStable maxExcess eMax drain E0 : ℝ)
    (hr0 : 0 < rStable) (hr1 : rStable < 1) (hx : 0 ≤ maxExcess)
    (heMax : 0 < eMax) (hd0 : 0 < drain) (hd1 : drain < 1)
    (hE0 : 0 ≤ E0) :
    ∃ N : ℕ, ∀ n ≥ N, ∀ lam1Stable : ℝ, |lam1Stable| ≤ rStable →
      |escapedLam1 rStable maxExcess eMax lam1Stable 1 (tankAdversarial drain E0 n)| < 1 := by
  have h_tendsto : Tendsto (fun n : ℕ => (1 - drain) ^ n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)
  have h_gap : 0 < 1 - rStable := by linarith
  set C : ℝ := maxExcess * E0 / eMax + 1
  have hC_pos : 0 < C := by
    have : 0 ≤ maxExcess * E0 / eMax := div_nonneg (mul_nonneg hx hE0) (le_of_lt heMax)
    linarith
  have h_eps_pos : 0 < (1 - rStable) / C := div_pos h_gap hC_pos
  rw [Metric.tendsto_atTop] at h_tendsto
  rcases h_tendsto ((1 - rStable) / C) h_eps_pos with ⟨N, hN⟩
  refine ⟨N, fun n hn lam1Stable hlam => ?_⟩
  have h_dist := hN n hn
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (pow_nonneg (by linarith) n)] at h_dist
  unfold escapedLam1
  rw [bubble_tank_adversarial_geometric_drain]
  have h_pow_nonneg : 0 ≤ (1 - drain) ^ n := pow_nonneg (by linarith) n
  have h_term_nonneg : 0 ≤ (maxExcess / rStable) * (1 * ((1 - drain) ^ n * E0) / eMax) := by
    positivity
  have h_fac_nonneg : 0 ≤ 1 + (maxExcess / rStable) * (1 * ((1 - drain) ^ n * E0) / eMax) := by
    linarith
  rw [abs_mul, abs_of_nonneg h_fac_nonneg]
  have h_mul_le :
      |lam1Stable| * (1 + (maxExcess / rStable) * (1 * ((1 - drain) ^ n * E0) / eMax)) ≤
      rStable * (1 + (maxExcess / rStable) * (1 * ((1 - drain) ^ n * E0) / eMax)) :=
    mul_le_mul_of_nonneg_right hlam h_fac_nonneg
  have h_alg :
      rStable * (1 + (maxExcess / rStable) * (1 * ((1 - drain) ^ n * E0) / eMax)) =
        rStable + (maxExcess * E0 / eMax) * (1 - drain) ^ n := by
    field_simp [ne_of_gt hr0, ne_of_gt heMax]
  have h_bound : (maxExcess * E0 / eMax) * (1 - drain) ^ n < 1 - rStable := by
    have h1 : (maxExcess * E0 / eMax) ≤ C := by linarith
    have h2 : (maxExcess * E0 / eMax) * (1 - drain) ^ n ≤ C * (1 - drain) ^ n :=
      mul_le_mul_of_nonneg_right h1 h_pow_nonneg
    have h3 : C * (1 - drain) ^ n < C * ((1 - rStable) / C) :=
      mul_lt_mul_of_pos_left h_dist hC_pos
    have h4 : C * ((1 - rStable) / C) = 1 - rStable := by field_simp [ne_of_gt hC_pos]
    linarith
  linarith

/-! ### 3. Order-2 Levinson-Durbin Schur Stability -/

/--
For order-2 Levinson-Durbin reflection coefficients `r1, r2 ∈ (-1, 1)`, the AR(2)
polynomial `z^2 - r1*(1 - r2)*z - r2` has every complex root strictly inside the unit circle.
-/
theorem levinson_durbin_order2_schur_stable (r1 r2 : ℝ)
    (hr1 : |r1| < 1) (hr2 : |r2| < 1) (z : ℂ)
    (hroot : z ^ 2 - ((r1 * (1 - r2) : ℝ) : ℂ) * z - (r2 : ℂ) = 0) :
    ‖z‖ < 1 := by
  have hr1_lo : -1 < r1 := (abs_lt.mp hr1).1
  have hr1_hi : r1 < 1 := (abs_lt.mp hr1).2
  have hr2_lo : -1 < r2 := (abs_lt.mp hr2).1
  have hr2_hi : r2 < 1 := (abs_lt.mp hr2).2
  set p1 : ℝ := r1 * (1 - r2)
  have hre : z.re ^ 2 - z.im ^ 2 - p1 * z.re - r2 = 0 := by
    have := congrArg Complex.re hroot
    simp only [Complex.sub_re, Complex.mul_re, sq, Complex.ofReal_re, Complex.ofReal_im,
      Complex.zero_re, zero_mul, sub_zero] at this
    linarith
  have him : z.im * (2 * z.re - p1) = 0 := by
    have := congrArg Complex.im hroot
    simp only [Complex.sub_im, Complex.mul_im, sq, Complex.ofReal_re, Complex.ofReal_im,
      Complex.zero_im, zero_mul, add_zero, sub_zero] at this
    linarith
  have hnsq_lt : Complex.normSq z < 1 := by
    rw [Complex.normSq_apply]
    rcases mul_eq_zero.mp him with him0 | h2re
    · -- Real root case: z.im = 0
      rw [him0] at hre ⊢
      have hquad : z.re ^ 2 - r1 * (1 - r2) * z.re - r2 = 0 := by
        simpa [p1] using hre
      have hx_lt1 : z.re < 1 := by
        by_contra hge
        push Not at hge
        have h_a : 0 ≤ (z.re - 1) * (z.re + r2) := mul_nonneg (by linarith) (by linarith)
        have h_b : 0 < (1 - r1) * (1 - r2) * z.re :=
          mul_pos (mul_pos (by linarith) (by linarith)) (by linarith)
        have hid : z.re ^ 2 - r1 * (1 - r2) * z.re - r2 =
            (z.re - 1) * (z.re + r2) + (1 - r1) * (1 - r2) * z.re := by ring
        linarith
      have hx_gt_neg1 : -1 < z.re := by
        by_contra hle
        push Not at hle
        have h_a : 0 ≤ (z.re + 1) * (z.re - r2) :=
          mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith)
        have h_b : 0 < (1 + r1) * (1 - r2) * (-z.re) :=
          mul_pos (mul_pos (by linarith) (by linarith)) (by linarith)
        have hid : z.re ^ 2 - r1 * (1 - r2) * z.re - r2 =
            (z.re + 1) * (z.re - r2) + (1 + r1) * (1 - r2) * (-z.re) := by ring
        linarith
      nlinarith
    · -- Complex conjugate root case: 2 * z.re = p1, so |z|^2 = -r2 < 1
      have h_id : z.re * z.re + z.im * z.im + r2 =
          z.re * (2 * z.re - p1) - (z.re ^ 2 - z.im ^ 2 - p1 * z.re - r2) := by ring
      rw [h2re, hre] at h_id
      linarith
  have hnorm_sq : ‖z‖ ^ 2 = Complex.normSq z := Complex.sq_norm z
  nlinarith [norm_nonneg z]

/-! ### 4. Uniform Joint Spectral Radius Contraction for Switched Coupled VAR(4) -/

/-- Order-16 smooth l1-row contraction scale matching `contract_coupled_rows`. -/
noncomputable def smoothL1Scale (c s : ℝ) : ℝ :=
  Real.exp (-Real.log (1 + (s / c) ^ 16) / 16)

/--
For every cap `c > 0` and positive smooth row norm `s > 0`, the smooth contraction
scale satisfies `0 < scale ≤ 1` and strictly caps `scale * s < c`.
-/
theorem smooth_l1_cap_lt_c (c s : ℝ) (hc : 0 < c) (hs : 0 < s) :
    0 < smoothL1Scale c s ∧ smoothL1Scale c s ≤ 1 ∧ smoothL1Scale c s * s < c := by
  unfold smoothL1Scale
  have h_ratio_pos : 0 < s / c := div_pos hs hc
  have h_pow_pos : 0 < (s / c) ^ 16 := pow_pos h_ratio_pos 16
  have h_arg_gt1 : 1 < 1 + (s / c) ^ 16 := by linarith
  have h_arg_pos : 0 < 1 + (s / c) ^ 16 := by linarith
  have h_log_pos : 0 < Real.log (1 + (s / c) ^ 16) := Real.log_pos h_arg_gt1
  refine ⟨Real.exp_pos _, ?_, ?_⟩
  · exact Real.exp_le_one_iff.mpr (by linarith)
  · have h_scale_pow :
        (Real.exp (-Real.log (1 + (s / c) ^ 16) / 16)) ^ 16 = (1 + (s / c) ^ 16)⁻¹ := by
      rw [← Real.exp_natCast_mul]
      have h_mul : (16 : ℕ) * (-Real.log (1 + (s / c) ^ 16) / 16) =
          -Real.log (1 + (s / c) ^ 16) := by
        push_cast
        ring
      rw [h_mul, Real.exp_neg, Real.exp_log h_arg_pos]
    have h_prod_pow_lt : (Real.exp (-Real.log (1 + (s / c) ^ 16) / 16) * s) ^ 16 < c ^ 16 := by
      rw [mul_pow, h_scale_pow, inv_mul_eq_div, div_lt_iff₀ h_arg_pos]
      have h_alg : c ^ 16 * (1 + (s / c) ^ 16) = c ^ 16 + s ^ 16 := by
        rw [div_pow]
        field_simp [ne_of_gt hc]
      rw [h_alg]
      have hc16 : 0 < c ^ 16 := pow_pos hc 16
      linarith
    by_contra h_ge
    push Not at h_ge
    have h_ge_pow : c ^ 16 ≤ (Real.exp (-Real.log (1 + (s / c) ^ 16) / 16) * s) ^ 16 :=
      pow_le_pow_left₀ (le_of_lt hc) h_ge 16
    linarith

/--
**Uniform Joint Spectral Radius Contraction Theorem for Switched Coupled VAR(4).**

If every row `j` of a time-varying coupled VAR(4) satisfies
`∑ l, |phi j l| + ∑ m, |B j m| ≤ c`, then regardless of how poles switch over time,
the one-step update contracts the supremum norm by factor `c`:
`|∑ l, phi j l * x l j + ∑ m, B j m * x 0 m| ≤ c * M`.
-/
theorem switched_var_l1_contraction {K : ℕ}
    (phi : Fin K → Fin 4 → ℝ) (B : Fin K → Fin K → ℝ)
    (x : Fin 4 → Fin K → ℝ) (c M : ℝ)
    (hM : 0 ≤ M)
    (hx : ∀ l : Fin 4, ∀ j : Fin K, |x l j| ≤ M)
    (hrow : ∀ j : Fin K, (∑ l : Fin 4, |phi j l|) + (∑ m : Fin K, |B j m|) ≤ c)
    (j : Fin K) :
    |(∑ l : Fin 4, phi j l * x l j) + (∑ m : Fin K, B j m * x 0 m)| ≤ c * M := by
  have h1 : |∑ l : Fin 4, phi j l * x l j| ≤ (∑ l : Fin 4, |phi j l|) * M := by
    calc
      |∑ l : Fin 4, phi j l * x l j|
          ≤ ∑ l : Fin 4, |phi j l * x l j| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ l : Fin 4, |phi j l| * |x l j| := by
            apply Finset.sum_congr rfl; intro l _; exact abs_mul _ _
      _ ≤ ∑ l : Fin 4, |phi j l| * M :=
            Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left (hx l j) (abs_nonneg _)
      _ = (∑ l : Fin 4, |phi j l|) * M := (Finset.sum_mul _ _ _).symm
  have h2 : |∑ m : Fin K, B j m * x 0 m| ≤ (∑ m : Fin K, |B j m|) * M := by
    calc
      |∑ m : Fin K, B j m * x 0 m|
          ≤ ∑ m : Fin K, |B j m * x 0 m| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ m : Fin K, |B j m| * |x 0 m| := by
            apply Finset.sum_congr rfl; intro m _; exact abs_mul _ _
      _ ≤ ∑ m : Fin K, |B j m| * M :=
            Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_left (hx 0 m) (abs_nonneg _)
      _ = (∑ m : Fin K, |B j m|) * M := (Finset.sum_mul _ _ _).symm
  have htri :
      |(∑ l : Fin 4, phi j l * x l j) + (∑ m : Fin K, B j m * x 0 m)| ≤
        |∑ l : Fin 4, phi j l * x l j| + |∑ m : Fin K, B j m * x 0 m| := abs_add_le _ _
  have hcomb :
      ((∑ l : Fin 4, |phi j l|) + (∑ m : Fin K, |B j m|)) * M ≤ c * M :=
    mul_le_mul_of_nonneg_right (hrow j) hM
  linarith

/-! ### 6. Factored Normal-Form Pole-Cascade Common Lyapunov Contraction -/

/-- Weighted common Lyapunov norm `V(z, u, c, s) = max(|z|, w_u |u|, w_c √(c² + s²))`. -/
noncomputable def cascadeNorm (wu wc z u c s : ℝ) : ℝ :=
  max |z| (max (wu * |u|) (wc * Real.sqrt (c ^ 2 + s ^ 2)))

lemma cascadeNorm_nonneg (wu wc z u c s : ℝ) : 0 ≤ cascadeNorm wu wc z u c s := by
  unfold cascadeNorm
  exact le_trans (abs_nonneg z) (le_max_left _ _)

/--
**Common Weighted Lyapunov Contraction Theorem for Switched 4-Pole Normal-Form Cascade.**

For ANY pole bounds `0 ≤ r1 < 1`, `0 ≤ r2 < 1`, `0 ≤ rcm < 1` (including near-unit-root
daily persistence `r1 = 0.995` and sharp cycles `rcm = 0.95` whose direct-form `ℓ₁` sum
exceeds `1`), the block upper-triangular normal-form cascade
  `c' = rc (cos ω · c - sin ω · s)`
  `s' = rc (sin ω · c + cos ω · s)`
  `u' = l2 · u + bc · c`
  `z' = l1 · z + bu · u`
strictly contracts the CONSTANT (time-independent) weighted norm `V(z, u, c, s)` by factor
`ρ = max((1 + r1)/2, max((1 + r2)/2, rcm)) < 1` at EVERY step under arbitrary pole switching.
-/
theorem pole_cascade_common_lyapunov_contraction
    (r1 r2 rcm Bu Bc : ℝ)
    (hr1_lo : 0 ≤ r1) (hr1_hi : r1 < 1)
    (hr2_lo : 0 ≤ r2) (hr2_hi : r2 < 1)
    (hrcm_hi : rcm < 1)
    (hBu : 0 ≤ Bu) (hBc : 0 ≤ Bc)
    (l1 l2 rc om bu bc z u c s : ℝ)
    (hl1 : |l1| ≤ r1) (hl2 : |l2| ≤ r2)
    (hrc_lo : 0 ≤ rc) (hrc_hi : rc ≤ rcm)
    (hbu : |bu| ≤ Bu) (hbc : |bc| ≤ Bc) :
    let wu := 2 * (Bu + 1) / (1 - r1)
    let wc := 2 * wu * (Bc + 1) / (1 - r2)
    let rho := max ((1 + r1) / 2) (max ((1 + r2) / 2) rcm)
    rho < 1 ∧
      cascadeNorm wu wc
        (l1 * z + bu * u)
        (l2 * u + bc * c)
        (rc * (Real.cos om * c - Real.sin om * s))
        (rc * (Real.sin om * c + Real.cos om * s))
      ≤ rho * cascadeNorm wu wc z u c s := by
  intro wu wc rho
  have h1r1 : 0 < 1 - r1 := by linarith
  have h1r2 : 0 < 1 - r2 := by linarith
  have hwu_pos : 0 < wu := by
    dsimp only [wu]; positivity
  have hwc_pos : 0 < wc := by
    dsimp only [wc]; positivity
  have hrho_lt : rho < 1 := by
    dsimp only [rho]
    exact max_lt (by linarith) (max_lt (by linarith) hrcm_hi)
  set V := cascadeNorm wu wc z u c s
  have hV_nonneg : 0 ≤ V := cascadeNorm_nonneg wu wc z u c s
  have hz_le : |z| ≤ V := le_max_left _ _
  have hu_le : wu * |u| ≤ V := le_trans (le_max_left _ _) (le_max_right _ _)
  have hcs_le : wc * Real.sqrt (c ^ 2 + s ^ 2) ≤ V :=
    le_trans (le_max_right _ _) (le_max_right _ _)

  -- Component 3: Exact Euclidean rotation contraction on (c, s)
  have h_rot_sq :
      (rc * (Real.cos om * c - Real.sin om * s)) ^ 2 +
        (rc * (Real.sin om * c + Real.cos om * s)) ^ 2 =
      rc ^ 2 * (c ^ 2 + s ^ 2) := by
    have htrig : Real.cos om ^ 2 + Real.sin om ^ 2 = 1 := Real.cos_sq_add_sin_sq om
    calc
      (rc * (Real.cos om * c - Real.sin om * s)) ^ 2 +
          (rc * (Real.sin om * c + Real.cos om * s)) ^ 2
          = rc ^ 2 * ((Real.cos om ^ 2 + Real.sin om ^ 2) * (c ^ 2 + s ^ 2)) := by ring
      _ = rc ^ 2 * (c ^ 2 + s ^ 2) := by rw [htrig, one_mul]
  have h_comp3 :
      wc * Real.sqrt
        ((rc * (Real.cos om * c - Real.sin om * s)) ^ 2 +
         (rc * (Real.sin om * c + Real.cos om * s)) ^ 2) ≤ rho * V := by
    rw [h_rot_sq, Real.sqrt_mul (sq_nonneg rc), Real.sqrt_sq hrc_lo]
    have h1 : wc * (rc * Real.sqrt (c ^ 2 + s ^ 2)) = rc * (wc * Real.sqrt (c ^ 2 + s ^ 2)) := by
      ring
    rw [h1]
    have hrc_le_rho : rc ≤ rho := le_trans hrc_hi (le_trans (le_max_right _ _) (le_max_right _ _))
    calc
      rc * (wc * Real.sqrt (c ^ 2 + s ^ 2))
          ≤ rc * V := mul_le_mul_of_nonneg_left hcs_le hrc_lo
      _ ≤ rho * V := mul_le_mul_of_nonneg_right hrc_le_rho hV_nonneg

  -- Component 2: Weighted momentum stage contraction
  have hc_abs_le : |c| ≤ Real.sqrt (c ^ 2 + s ^ 2) := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (by linarith [sq_nonneg s])
  have hbc_ratio : wu * Bc ≤ ((1 - r2) / 2) * wc := by
    dsimp only [wc]
    have h_eq : ((1 - r2) / 2) * (2 * wu * (Bc + 1) / (1 - r2)) = wu * (Bc + 1) := by
      field_simp [ne_of_gt h1r2]
    rw [h_eq]
    nlinarith
  have h_comp2 : wu * |l2 * u + bc * c| ≤ rho * V := by
    have htri : |l2 * u + bc * c| ≤ |l2| * |u| + |bc| * |c| := by
      calc
        |l2 * u + bc * c| ≤ |l2 * u| + |bc * c| := abs_add_le _ _
        _ = |l2| * |u| + |bc| * |c| := by rw [abs_mul, abs_mul]
    have hstep1 :
        wu * |l2 * u + bc * c| ≤ r2 * (wu * |u|) + (wu * Bc) * Real.sqrt (c ^ 2 + s ^ 2) := by
      have h1 : wu * |l2 * u + bc * c| ≤ wu * (|l2| * |u| + |bc| * |c|) :=
        mul_le_mul_of_nonneg_left htri (le_of_lt hwu_pos)
      have h2 : |l2| * |u| ≤ r2 * |u| := mul_le_mul_of_nonneg_right hl2 (abs_nonneg u)
      have h3 : |bc| * |c| ≤ Bc * Real.sqrt (c ^ 2 + s ^ 2) :=
        mul_le_mul hbc hc_abs_le (abs_nonneg c) hBc
      nlinarith
    have hstep2 : (wu * Bc) * Real.sqrt (c ^ 2 + s ^ 2) ≤ ((1 - r2) / 2) * V := by
      have hsqrt_nn : 0 ≤ Real.sqrt (c ^ 2 + s ^ 2) := Real.sqrt_nonneg _
      have h1 :
          (wu * Bc) * Real.sqrt (c ^ 2 + s ^ 2) ≤
            (((1 - r2) / 2) * wc) * Real.sqrt (c ^ 2 + s ^ 2) :=
        mul_le_mul_of_nonneg_right hbc_ratio hsqrt_nn
      have h2 :
          (((1 - r2) / 2) * wc) * Real.sqrt (c ^ 2 + s ^ 2) =
            ((1 - r2) / 2) * (wc * Real.sqrt (c ^ 2 + s ^ 2)) := by
        ring
      have h3 : ((1 - r2) / 2) * (wc * Real.sqrt (c ^ 2 + s ^ 2)) ≤ ((1 - r2) / 2) * V :=
        mul_le_mul_of_nonneg_left hcs_le (by linarith)
      linarith
    have hstep3 : r2 * (wu * |u|) ≤ r2 * V := mul_le_mul_of_nonneg_left hu_le hr2_lo
    have hr2_mid_le : (1 + r2) / 2 ≤ rho :=
      le_trans (le_max_left _ _) (le_max_right _ _)
    have hstep4 : ((1 + r2) / 2) * V ≤ rho * V :=
      mul_le_mul_of_nonneg_right hr2_mid_le hV_nonneg
    linarith

  -- Component 1: Observable stage contraction
  have hbu_ratio : Bu ≤ ((1 - r1) / 2) * wu := by
    dsimp only [wu]
    have h_eq : ((1 - r1) / 2) * (2 * (Bu + 1) / (1 - r1)) = Bu + 1 := by
      field_simp [ne_of_gt h1r1]
    rw [h_eq]
    linarith
  have h_comp1 : |l1 * z + bu * u| ≤ rho * V := by
    have htri : |l1 * z + bu * u| ≤ |l1| * |z| + |bu| * |u| := by
      calc
        |l1 * z + bu * u| ≤ |l1 * z| + |bu * u| := abs_add_le _ _
        _ = |l1| * |z| + |bu| * |u| := by rw [abs_mul, abs_mul]
    have h1 : |l1| * |z| ≤ r1 * V :=
      le_trans (mul_le_mul_of_nonneg_right hl1 (abs_nonneg z))
        (mul_le_mul_of_nonneg_left hz_le hr1_lo)
    have h2 : |bu| * |u| ≤ ((1 - r1) / 2) * V := by
      have ha : |bu| * |u| ≤ Bu * |u| := mul_le_mul_of_nonneg_right hbu (abs_nonneg u)
      have hb : Bu * |u| ≤ (((1 - r1) / 2) * wu) * |u| :=
        mul_le_mul_of_nonneg_right hbu_ratio (abs_nonneg u)
      have hc' : (((1 - r1) / 2) * wu) * |u| = ((1 - r1) / 2) * (wu * |u|) := by ring
      have hd : ((1 - r1) / 2) * (wu * |u|) ≤ ((1 - r1) / 2) * V :=
        mul_le_mul_of_nonneg_left hu_le (by linarith)
      linarith
    have hr1_mid_le : (1 + r1) / 2 ≤ rho := le_max_left _ _
    have h3 : ((1 + r1) / 2) * V ≤ rho * V :=
      mul_le_mul_of_nonneg_right hr1_mid_le hV_nonneg
    linarith

  refine ⟨hrho_lt, ?_⟩
  unfold cascadeNorm
  exact max_le h_comp1 (max_le h_comp2 h_comp3)

/--
**Multi-Step Geometric Decay Under Arbitrary Pole Switching.**

Applying `pole_cascade_common_lyapunov_contraction` inductively over any switching sequence
guarantees `|z_t| ≤ ρ^t * V(z_0, u_0, c_0, s_0)` for every horizon `t : ℕ`, ruling out
non-normal switching blow-ups at every finite and infinite horizon.
-/
theorem pole_cascade_geometric_decay
    (r1 r2 rcm Bu Bc : ℝ)
    (hr1_lo : 0 ≤ r1) (hr1_hi : r1 < 1)
    (hr2_lo : 0 ≤ r2) (hr2_hi : r2 < 1)
    (hrcm_hi : rcm < 1)
    (hBu : 0 ≤ Bu) (hBc : 0 ≤ Bc)
    (l1 l2 rc om bu bc : ℕ → ℝ)
    (hl1 : ∀ k, |l1 k| ≤ r1) (hl2 : ∀ k, |l2 k| ≤ r2)
    (hrc_lo : ∀ k, 0 ≤ rc k) (hrc_hi : ∀ k, rc k ≤ rcm)
    (hbu : ∀ k, |bu k| ≤ Bu) (hbc : ∀ k, |bc k| ≤ Bc)
    (z u c s : ℕ → ℝ)
    (hz_step : ∀ k, z (k + 1) = l1 k * z k + bu k * u k)
    (hu_step : ∀ k, u (k + 1) = l2 k * u k + bc k * c k)
    (hc_step : ∀ k, c (k + 1) = rc k * (Real.cos (om k) * c k - Real.sin (om k) * s k))
    (hs_step : ∀ k, s (k + 1) = rc k * (Real.sin (om k) * c k + Real.cos (om k) * s k))
    (t : ℕ) :
    let wu := 2 * (Bu + 1) / (1 - r1)
    let wc := 2 * wu * (Bc + 1) / (1 - r2)
    let rho := max ((1 + r1) / 2) (max ((1 + r2) / 2) rcm)
    |z t| ≤ rho ^ t * cascadeNorm wu wc (z 0) (u 0) (c 0) (s 0) := by
  intro wu wc rho
  have hrho_nn : 0 ≤ rho := by
    dsimp only [rho]
    exact le_trans (by linarith) (le_max_left _ _)
  suffices hV : ∀ n : ℕ,
      cascadeNorm wu wc (z n) (u n) (c n) (s n) ≤
        rho ^ n * cascadeNorm wu wc (z 0) (u 0) (c 0) (s 0) by
    exact le_trans (le_max_left _ _) (hV t)
  intro n
  induction n with
  | zero => simp
  | succ k ih =>
    have hstep := (pole_cascade_common_lyapunov_contraction
      r1 r2 rcm Bu Bc hr1_lo hr1_hi hr2_lo hr2_hi hrcm_hi hBu hBc
      (l1 k) (l2 k) (rc k) (om k) (bu k) (bc k) (z k) (u k) (c k) (s k)
      (hl1 k) (hl2 k) (hrc_lo k) (hrc_hi k) (hbu k) (hbc k)).2
    rw [hz_step k, hu_step k, hc_step k, hs_step k]
    calc
      cascadeNorm wu wc
          (l1 k * z k + bu k * u k)
          (l2 k * u k + bc k * c k)
          (rc k * (Real.cos (om k) * c k - Real.sin (om k) * s k))
          (rc k * (Real.sin (om k) * c k + Real.cos (om k) * s k))
          ≤ rho * cascadeNorm wu wc (z k) (u k) (c k) (s k) := hstep
      _ ≤ rho * (rho ^ k * cascadeNorm wu wc (z 0) (u 0) (c 0) (s 0)) :=
            mul_le_mul_of_nonneg_left ih hrho_nn
      _ = rho ^ (k + 1) * cascadeNorm wu wc (z 0) (u 0) (c 0) (s 0) := by
            rw [pow_succ]; ring

end NAAR.PoleMoving
