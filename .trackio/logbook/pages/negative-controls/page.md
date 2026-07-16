# Negative controls


---
<!-- trackio-cell
{"type": "code", "id": "cell_1774b6db32fd", "created_at": "2026-07-16T15:16:22+00:00", "title": "Run: python (exit 0)", "command": ["python", "-m", "unittest", "-v", "repro.tests.test_reproduction"], "exit_code": 0, "duration_s": 0.157}
-->
````bash
$ python -m unittest -v repro.tests.test_reproduction
````

exit 0 · 0.2s


````output
test_boundary_tie_is_not_singleton (repro.tests.test_reproduction.ReproductionTests.test_boundary_tie_is_not_singleton) ... ok
test_cluster_hazard_matches_softmax_rows (repro.tests.test_reproduction.ReproductionTests.test_cluster_hazard_matches_softmax_rows) ... ok
test_constant_schedule_closed_form (repro.tests.test_reproduction.ReproductionTests.test_constant_schedule_closed_form) ... ok
test_convex_hull_range_and_failure (repro.tests.test_reproduction.ReproductionTests.test_convex_hull_range_and_failure) ... ok
test_equal_b_norm_cells_are_voronoi (repro.tests.test_reproduction.ReproductionTests.test_equal_b_norm_cells_are_voronoi) ... ok
test_expected_softmax_preserves_regular_symmetry (repro.tests.test_reproduction.ReproductionTests.test_expected_softmax_preserves_regular_symmetry) ... ok
test_hardmax_is_frank_wolfe_oracle (repro.tests.test_reproduction.ReproductionTests.test_hardmax_is_frank_wolfe_oracle) ... ok
test_ode_closed_solution_stays_in_cell (repro.tests.test_reproduction.ReproductionTests.test_ode_closed_solution_stays_in_cell) ... ok
test_stochastic_step_is_seed_deterministic (repro.tests.test_reproduction.ReproductionTests.test_stochastic_step_is_seed_deterministic) ... ok
test_superexponential_schedule_closed_form (repro.tests.test_reproduction.ReproductionTests.test_superexponential_schedule_closed_form) ... ok

----------------------------------------------------------------------
Ran 10 tests in 0.040s

OK

````
