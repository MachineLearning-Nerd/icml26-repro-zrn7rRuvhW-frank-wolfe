# Environment and provenance

## Recorded run

| Field | Value |
|---|---|
| Execution | local CPU only |
| GPU used | no |
| Paid API/service | no |
| Platform | Linux-7.0.9-arch2-1-x86_64-with-glibc2.43 |
| Python | 3.12.13 |
| NumPy | 2.5.1 |
| Matplotlib | 3.10.3 |
| OMP threads | 1 |
| OpenBLAS threads | 1 |
| VECLIB threads | 1 |
| Recorded wall time | 28.689999313792214 seconds |
| Recorded timestamp | 2026-07-16T15:16:14.459184+00:00 |

The raw machine-readable record is outputs/full/environment.json. The runner
sets CUDA_VISIBLE_DEVICES to the empty string and limits numerical-library
threads to one so the evidence bundle is deterministic and CPU-only.

## Commands

~~~bash
python3 -m repro.src.run_reproduction --output-dir outputs/full
python3 -m unittest -v repro.tests.test_reproduction
python3 verify_final.py
~~~

The committed Trackio logbook records one full run with exit code 0 and ten
property/regression tests passing. Re-running the experiment may update the
timestamp and generated hashes; the pinned snapshot remains the one verified
by EVIDENCE_MANIFEST.json.

## Reproducibility notes

The independent implementation uses NumPy and Matplotlib already available in
the recorded environment. No GPU kernels, paid APIs, hidden network calls, or
author Python imports are used by the reproduction runner.
