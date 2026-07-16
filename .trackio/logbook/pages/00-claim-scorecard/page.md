# 00 Claim scorecard


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_0f865e445079", "created_at": "2026-07-16T15:17:57+00:00", "title": "Decisive evidence"}
-->
# Judge-first scorecard — 3/3 GO

**Compute:** local CPU, 28.7 seconds; no GPU/API. **Verification:** 10/10 tests.

| Claim | Outcome | Decisive evidence |
|---|---|---|
| Hardmax self-attention is a Frank–Wolfe step | **Verified** | 72 configurations, zero leader mismatches, exact-zero update residual; 57,600/57,600 inequalities pass. |
| PSD rule induces Voronoi cells and exponential convergence | **Verified** | 0/1,600 cell mismatches; 12/12 constant-step trajectories retain cells; slope error <3.16e-6. |
| Finite-beta metastability | **Verified** | 417,792 residence samples; high-beta approach succeeds 92.2–97.8%; log-median slopes 1.458 and 0.976 with R²>0.999. |
