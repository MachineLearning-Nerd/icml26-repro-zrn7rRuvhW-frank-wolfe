# Methods


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_3a0d6f903bee", "created_at": "2026-07-16T15:18:01+00:00", "title": "Protocol and boundaries"}
-->
# Methods

Paper: OpenReview `zrn7rRuvhW`, arXiv `2508.09628`; author code pinned at `2107c4b`. Independent NumPy implementation does not import author scripts. Prespecified dimensions, seeds, schedules, geometries, beta grid, and stochastic samples are emitted as raw CSV. Failure controls cover argmax ties, invalid step sizes, cell boundaries, nonsymmetric/sign-mismatched matrices, and deterministic expected-softmax versus stochastic categorical dynamics. Results support the claims only within the paper’s stated assumptions.
