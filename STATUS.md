# STATUS — Attention's Forward Pass and Frank-Wolfe

Paper: arXiv 2508.09628v1 · OpenReview zrn7rRuvhW
Repository: MachineLearning-Nerd/icml26-attention-frank-wolfe
Updated: 2026-08-16

Historical repository: icml26-repro-zrn7rRuvhW-frank-wolfe
Author code: borjanG/2025-transformers-frank-wolfe at
2107c4b5bae6614478150aba915252674bc796de

The committed CPU evidence bundle records all three automatic claims as GO
within explicit theorem-compatible grids. The additional ODE and genericity
audits are numerical/supporting checks with their limitations documented in
claims.json and CLAIM_EVIDENCE.md.

Recorded evidence:

- C1: 0/72 hardmax/Frank-Wolfe leader mismatches, zero update residual, and
  57,600/57,600 rate inequalities passing.
- C2: 0/1,600 Voronoi cell mismatches; 12/12 constant-schedule and 8/8
  special-schedule trajectories retain their cells.
- C3: 417,792 residence samples; high-beta first-phase success from 92.2% to
  97.8%; regular-3 and regular-4 exponential fits with R² above 0.999.
- C4/C5: 20 ODE continuity checks and explicit genericity/step-size boundary
  controls.

The full recorded run was local CPU-only, used no paid API or GPU, and took
28.69 seconds. verify_final.py checks the paper identity, output metrics,
source hashes, evidence manifest, documentation surface, branch names, and
commit attribution.
