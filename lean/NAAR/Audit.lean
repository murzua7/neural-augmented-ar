import NAAR.ClockWarpedVAR
import NAAR.PoleMovingAR

/-!
# Formal Axiom Audit for `neural-augmented-ar`

Prints the axiom dependencies of every theorem across both Idea 1 (`ClockWarpedVAR`)
and Idea 2 (`PoleMovingAR`). A clean build must show ONLY standard Lean/Mathlib axioms
(`propext`, `Classical.choice`, `Quot.sound`) and ZERO `sorryAx`.
-/

#print axioms NAAR.ClockWarped.clockSpeed_pos_and_bounded
#print axioms NAAR.ClockWarped.clockSpeed_zero_nesting
#print axioms NAAR.ClockWarped.generator_frobNormSq_lt_cMax_sq
#print axioms NAAR.ClockWarped.hurwitz_complex_eigenvalue_neg_re
#print axioms NAAR.ClockWarped.subordinated_ou_nll_unique_min
#print axioms NAAR.ClockWarped.euclidean_hurwitz_strict_dissipation

#print axioms NAAR.PoleMoving.poles_to_ar4_exact_factorization
#print axioms NAAR.PoleMoving.ar4_companion_poly_factorization
#print axioms NAAR.PoleMoving.ar4_schur_stable_when_poles_in_disk
#print axioms NAAR.PoleMoving.bubble_tank_exact_invariant
#print axioms NAAR.PoleMoving.bubble_tank_adversarial_geometric_drain
#print axioms NAAR.PoleMoving.bubble_cumulative_spend_bounded
#print axioms NAAR.PoleMoving.bubble_pole_upper_bound
#print axioms NAAR.PoleMoving.bubble_pole_can_cross_unit_circle
#print axioms NAAR.PoleMoving.bubble_pole_guaranteed_snap_back
#print axioms NAAR.PoleMoving.levinson_durbin_order2_schur_stable
#print axioms NAAR.PoleMoving.smooth_l1_cap_lt_c
#print axioms NAAR.PoleMoving.switched_var_l1_contraction
#print axioms NAAR.PoleMoving.pole_cascade_common_lyapunov_contraction
#print axioms NAAR.PoleMoving.pole_cascade_geometric_decay
