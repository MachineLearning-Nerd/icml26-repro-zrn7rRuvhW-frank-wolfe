# ICML 2026 — Attention's Forward Pass and Frank-Wolfe

Independent, CPU-only reproduction and claim audit for **“Attention's forward
pass and Frank-Wolfe”** by Albert Alcalde, Borjan Geshkovski, and Domènec
Ruiz-Balet.

- Paper: [arXiv 2508.09628v1](https://arxiv.org/abs/2508.09628v1)
- OpenReview: [zrn7rRuvhW](https://openreview.net/forum?id=zrn7rRuvhW)
- Author code: [borjanG/2025-transformers-frank-wolfe](https://github.com/borjanG/2025-transformers-frank-wolfe), pinned to commit 2107c4b5
- This repository: [MachineLearning-Nerd/icml26-attention-frank-wolfe](https://github.com/MachineLearning-Nerd/icml26-attention-frank-wolfe)
- Historical repository name: **icml26-repro-zrn7rRuvhW-frank-wolfe**

The committed paper snapshot is arXiv v1. The PDF, source archive, and
extracted main.tex are pinned under paper_2508.09628.pdf and source/arxiv/.
The reproduction code is independent of the author plotting scripts; the
exact author-code comparison is recorded in SOURCE_AUDIT.md.

## What the paper studies

The paper analyzes self-attention token dynamics in the hardmax
zero-temperature limit and connects the update to Frank-Wolfe optimization
over the current token hull. It studies negative-semidefinite interactions,
positive-definite geometry and Voronoi cells, the associated hardmax ODE, and
finite-temperature Markov-chain metastability.

## Reproduction scorecard

The results below are finite, theorem-scoped checks. They do not replace the
paper's proofs or turn a finite grid into a universal theorem.

| ID | Paper-facing claim group | Evidence produced here | Status |
|---|---|---|---|
| C1 | Hardmax attention is a Frank-Wolfe step; negative-semidefinite rate | 72 identity configurations: 0 leader mismatches and zero update residual; 40 rate runs with 57,600/57,600 inequalities passing | VERIFIED_SCOPED |
| C2 | Positive-definite cells are B-norm Voronoi cells and trajectories converge | 0/1,600 cell mismatches; 12/12 constant-step and 8/8 permitted special-schedule trajectories keep their cells | VERIFIED_SCOPED |
| C3 | Finite-beta dynamic metastability | 417,792 residence samples; high-beta first phase succeeds from 92.2% to 97.8%; regular-3 and regular-4 log-median fits have R² 0.99966 and 0.99921 | VERIFIED_SCOPED |
| C4 | Hardmax ODE well-posedness under strict-cell assumptions | 20 continuity checks, 4 geometry fits, no target changes; numerical support only | NUMERICALLY_SUPPORTED |
| C5 | Generic singleton argmax and convex-hull shrinkage | 32/32 generic trials unique; 3/3 valid step-size checks pass; 2/2 excluded step-size checks fail as expected | VERIFIED_WITH_CONTROLS |

## How each claim is produced

| Claim | Code path | Evidence path | Paper anchor |
|---|---|---|---|
| C1 | hardmax_step, fw_step, and run_generic_and_fw in repro/src/dynamics.py and repro/src/run_reproduction.py | hardmax_fw_identity.csv, negative_fw_rate_bounds.csv, summary.json | v1 TeX §3, Theorem 3.1; lines 375–401 |
| C2 | cell_indices, b_voronoi_indices, and positive-geometry/dynamics runners | positive_geometry.csv, positive_dynamics.csv, positive_vertex_convergence.png, summary.json | v1 TeX §4, Theorem 4.2 and Proposition 4.5; lines 405–565 |
| C3 | stochastic_attention_step and run_finite_beta | finite_beta_early_phase.csv, finite_beta_residence.csv, finite_beta_direct_chain.csv, finite_beta_collapse.csv, summary.json | v1 TeX §5, Theorems 5.2 and 5.4; lines 723–908 |
| C4 | run_ode_and_ties plus closed-form and Euler checks | ode_wellposedness_checks.csv, ode_tie_boundary_cases.csv, summary.json | v1 TeX §4, Theorem 4.8; lines 695–719 |
| C5 | generic argmax and step-size boundary controls | generic_argmax_trials.csv, boundary_cases.csv, summary.json | v1 TeX §2, Lemmas 2.1 and 2.2; lines 281–373 |

Run the lightweight, fail-closed evidence verifier with:

~~~bash
python3 verify_final.py
~~~

For a fresh reproduction of the committed output bundle:

~~~bash
python3 -m repro.src.run_reproduction --output-dir outputs/full
~~~

The recorded run used local CPU execution and took 28.69 seconds. The ten
small property/regression tests recorded in the Trackio logbook can be run
with python3 -m unittest -v repro.tests.test_reproduction.

## Branches

This repository originally contained only main; there were no orx/*, master,
or experiment branches to rename. main is the complete publication surface:
source snapshot, independent implementation, raw evidence, plots, claim
ledger, and audit documents. See BRANCH_AUDIT.md.

## Reproduction boundaries

- The paper snapshot is arXiv v1; the evidence is not a reproduction of a
  later manuscript revision.
- C1 is evaluated under the symmetric negative-semidefinite assumptions and
  the explicit dimensions, seeds, and schedules in the runner.
- C2 requires positive-definite matrices and strict-cell, equal-B-norm
  polytopes. The paper's wording says at least exponential convergence;
  super-exponential behavior is checked only for schedules whose product
  product(1 - gamma_t) has that behavior.
- C3 uses the paper-compatible regular polytopes, B=I, and the stochastic
  categorical SA_P chain. It verifies a finite grid, not the universal
  quantifiers in the theorem.
- C4 is numerical support for the ODE theorem and does not prove uniqueness.
- Negative controls intentionally include ties and out-of-range step sizes;
  their failures are evidence that assumptions are active.
- No GPU, paid API, or external training service was used.

## Citation

~~~bibtex
@inproceedings{alcalde2026attention,
  title={Attention's forward pass and Frank-Wolfe},
  author={Albert Alcalde and Borjan Geshkovski and Domènec Ruiz-Balet},
  booktitle={Forty-third International Conference on Machine Learning},
  year={2026},
  eprint={2508.09628},
  archivePrefix={arXiv},
  primaryClass={math.OC},
  url={https://arxiv.org/abs/2508.09628}
}
~~~

Please also see CITATION.cff.

## Thank you

Thank you to Albert Alcalde, Borjan Geshkovski, and Domènec Ruiz-Balet for the
clear mathematical development, carefully stated assumptions, and public paper
and code materials that make an independent reproduction and audit possible.
This repository is an unaffiliated reproducibility companion maintained by
MachineLearning-Nerd.
