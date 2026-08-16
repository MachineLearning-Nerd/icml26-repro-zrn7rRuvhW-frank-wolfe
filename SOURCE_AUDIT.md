# Paper and source audit

## Pinned paper identity

| Field | Pinned record |
|---|---|
| Title | Attention's forward pass and Frank-Wolfe |
| Authors | Albert Alcalde; Borjan Geshkovski; Domènec Ruiz-Balet |
| arXiv | [2508.09628v1](https://arxiv.org/abs/2508.09628v1) |
| OpenReview | [zrn7rRuvhW](https://openreview.net/forum?id=zrn7rRuvhW) |
| PDF | paper_2508.09628.pdf, 24 pages |
| Source archive | source/arxiv/2508.09628.tar |
| Extracted source | source/arxiv/main.tex |

The paper source archive is hashed and retained rather than reconstructed from
the repository README. The source anchors used by this audit are recorded in
outputs/full/source_audit.json:

- metadata and abstract: lines 116–148
- contributions and theorem map: lines 192–222
- singleton argmax and convex-hull shrinkage: lines 281–373
- negative-definite Frank-Wolfe theorem: lines 375–401
- positive-definite convergence and cell geometry: lines 405–565
- ODE theorem: lines 695–719
- finite-beta clustering and metastability: lines 723–908

## Official-code audit

The author repository is
[borjanG/2025-transformers-frank-wolfe](https://github.com/borjanG/2025-transformers-frank-wolfe),
pinned to commit
2107c4b5bae6614478150aba915252674bc796de. At that commit:

- numerics.py contains the deterministic finite-beta softmax simulator,
  hardmax cell partition, and plotting utilities.
- The official README identifies the same paper and authors.
- The official code contains a deterministic expected-attention path but no
  categorical Markov-chain SA_P sampler.

This repository therefore uses the author code as a provenance/reference
anchor, while repro/src/dynamics.py and run_reproduction.py provide an
independent NumPy implementation. The finite-beta C3 audit explicitly
implements the categorical process described in the paper rather than
silently treating deterministic expected attention as the same stochastic
process.

## Scope and limitations

- The committed evidence is tied to arXiv v1 and does not silently relabel
  results as a later version.
- The numerical claims are finite checks under explicit theorem assumptions,
  dimensions, seeds, schedules, geometries, and beta grids.
- C2's super-exponential observation is schedule-dependent; the general
  theorem statement is at least exponential.
- C4's numerical checks do not prove ODE well-posedness or uniqueness.
- The paper's mathematical proofs remain the source of universal claims.

Cryptographic hashes for the pinned materials and generated evidence are in
outputs/full/source_audit.json and EVIDENCE_MANIFEST.json.
