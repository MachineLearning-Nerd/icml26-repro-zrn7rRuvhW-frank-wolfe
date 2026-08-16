# Claim-to-evidence audit

This file explains how each paper-facing claim becomes a finite, inspectable
result. claims.json is the machine-readable ledger.

## C1 — Hardmax is Frank-Wolfe

hardmax_step evaluates the hardmax oracle on the current token cloud.
fw_step evaluates the Frank-Wolfe linear minimization oracle with the
positive-semidefinite matrix B_*. Under B = -B_*, their selected leaders
and updates must agree. run_generic_and_fw tests dimensions 2, 3, 5, and 8,
six seeds, and three step sizes, producing 72 rows.

The rate path uses 40 runs over constant and decreasing matrix schedules. Each
run checks the theorem's signed objective inequality at 60 iterations and
records the maximum violation and objective-to-bound ratio. The committed
result is 0/72 identity mismatches and 57,600/57,600 inequalities passing.

Evidence: outputs/full/hardmax_fw_identity.csv,
outputs/full/negative_fw_rate_bounds.csv, the C1 object in
outputs/full/summary.json, and negative_fw_evidence.png.

## C2 — Positive-definite geometry and convergence

The runner maps interior points to hardmax cells with cell_indices and to
B-norm Voronoi cells with b_voronoi_indices. Four geometries are tested,
with 1,600 total strict-cell points. It then applies hardmax updates under
constant schedules and under a permitted schedule
gamma_t = 1 - exp(-a(t+1)), checking both cell invariance and the closed-form
product rate.

The result is 0/1,600 cell mismatches, 12/12 constant-schedule runs with no
cell changes, and 8/8 special-schedule runs with no cell changes. The
wording is deliberately qualified: the general paper result is at least
exponential, while the super-exponential behavior depends on the schedule's
product of (1 - gamma_t).

Evidence: positive_geometry.csv, positive_dynamics.csv,
positive_trajectories.csv, positive_vertex_convergence.png, and the C2
object in summary.json.

## C3 — Finite-beta metastability

stochastic_attention_step implements the paper's categorical SA_P chain:
each particle samples independently from its current softmax attention row and
then takes the residual step with gamma. run_finite_beta separately measures
the first phase, exact geometric residence times, direct chain medians,
theorem-compatible gamma/epsilon horizons, and eventual collapse.

The first-phase grid has 84 configuration/seed rows. For beta at least 16,
the minimum success fraction is 0.921875 and the mean is 0.9781901. The
residence bundle contains 417,792 samples; log-median slopes are 1.4581
(R²=0.999659) for the regular triangle and 0.9763 (R²=0.999209) for the
regular square. Six direct-chain checks compare sampled medians with exact
geometric medians; the maximum ratio error is 11.93%.

The automatic verdict is scoped to the paper-compatible regular-polytope
protocol, B=I, and the explicit finite beta/seed grids. It does not claim
that a finite experiment proves the theorem's universal probability bound.

Evidence: finite_beta_early_phase.csv, finite_beta_residence.csv,
finite_beta_direct_chain.csv, finite_beta_gamma_epsilon_grid.csv,
metastability_bound_grid.csv, finite_beta_collapse.csv, the C3 object in
summary.json, and the two finite-beta plots.

## C4 — Hardmax ODE

The ODE path uses the paper's strict-cell closed-form trajectory and checks
continuity under small perturbations, Euler convergence order, and the
separation of two selectors at a tie boundary. There are 20 continuity
checks across four geometries, no target changes, minimum Euler order
1.01056, and minimum fit R² 0.999984.

This is supporting numerical evidence, not a proof of well-posedness or
uniqueness.

Evidence: ode_wellposedness_checks.csv, ode_tie_boundary_cases.csv, and
the C4 object in summary.json.

## C5 — Genericity and shrinkage controls

The genericity path samples 32 nonsingular matrix/token configurations and
counts top-two argmax ties. The boundary path checks three step sizes in
(0,1) and two deliberately invalid step sizes outside that interval. All
32 generic trials are unique; all three valid hull checks pass; both invalid
checks leave the original hull as expected.

These controls make the assumptions visible. A zero tie count on a finite
sample is not a proof of a measure-theoretic genericity statement, and the
boundary tie test is intentionally not a passing claim.

Evidence: generic_argmax_trials.csv, boundary_cases.csv, and the C5
object in summary.json.

## What a passing status does not mean

The evidence demonstrates the recorded finite protocols under the stated
assumptions. It does not replace the paper's proofs, establish universal
quantifiers from a grid, or imply that the author repository and this
independent implementation are the same code.
