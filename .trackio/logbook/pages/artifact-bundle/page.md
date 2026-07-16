# Artifact bundle


---
<!-- trackio-cell
{"type": "dashboard", "id": "cell_f614bc63ff49", "created_at": "2026-07-16T15:17:20+00:00", "title": "Dashboard: attention-frank-wolfe-repro", "dashboard_project": "attention-frank-wolfe-repro"}
-->
**🎯 Trackio dashboard** `attention-frank-wolfe-repro`

trackio-local-dashboard://attention-frank-wolfe-repro


---
<!-- trackio-cell
{"type": "code", "id": "cell_4f27880b0213", "created_at": "2026-07-16T15:17:21+00:00", "title": "Run: python log_bundle.py (exit 0)", "command": ["python", "repro/src/log_bundle.py"], "exit_code": 0, "duration_s": 0.891}
-->
````bash
$ python repro/src/log_bundle.py
````

exit 0 · 0.9s


````python title=log_bundle.py
"""Register the compact Frank–Wolfe evidence bundle."""

from pathlib import Path
import trackio

ROOT = Path(__file__).resolve().parents[2]

def main() -> None:
    trackio.init(project="attention-frank-wolfe-repro", name="cpu-full", auto_log_cpu=False)
    artifact = trackio.Artifact(
        name="repro-bundle", type="dataset",
        metadata={"openreview_id": "zrn7rRuvhW", "arxiv_id": "2508.09628"},
    )
    artifact.add_dir(ROOT / "outputs" / "full", name="outputs/full")
    artifact.add_dir(ROOT / "repro", name="repro")
    trackio.log_artifact(artifact, aliases=["full"])
    trackio.finish()

if __name__ == "__main__":
    main()

````


````output
* Trackio project initialized: attention-frank-wolfe-repro
* Trackio metrics logged to the local Trackio cache.
* View dashboard by running in your terminal:
[1m[38;5;208mtrackio show --project "attention-frank-wolfe-repro"[0m
* or by running in Python: trackio.show(project="attention-frank-wolfe-repro")
* Created new run: cpu-full
* Run finished. Uploading logs to Trackio (please wait...)

````
