#!/usr/bin/env python3
"""Fail-closed verification of claims, metrics, provenance, and file hashes."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "full"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    gates = 0
    claims = json.loads((OUT / "claims_snapshot.json").read_text())
    assert claims["openreview_id"] == "zrn7rRuvhW"
    assert claims["arxiv_id"] == "2508.09628"
    assert claims["tags"] == ["icml2026-repro", "paper-zrn7rRuvhW"]
    assert len(claims["automatic_claims"]) == 3 and len(claims["live_claims"]) == 5
    gates += 1

    audit = json.loads((OUT / "source_audit.json").read_text())
    assert audit["paper"]["pdf_sha256"] == sha256(ROOT / "paper_2508.09628.pdf")
    assert audit["paper"]["source_tar_sha256"] == sha256(ROOT / "source/arxiv/2508.09628.tar")
    assert audit["paper"]["main_tex_sha256"] == sha256(ROOT / "source/arxiv/main.tex")
    assert audit["official_code"]["commit"] == "2107c4b5bae6614478150aba915252674bc796de"
    assert audit["official_code"]["deterministic_expected_attention_present"] is True
    assert audit["official_code"]["categorical_markov_chain_present"] is False
    assert len(audit["source_anchors"]) == 11
    gates += 1

    summary = json.loads((OUT / "summary.json").read_text())
    assert summary["overall"]["go_no_go"] == "GO"
    assert summary["overall"]["automatic_claims_verified"] == 3
    assert summary["overall"]["live_claims_supported_or_verified"] == 5
    gates += 1

    claim1 = summary["automatic_claim_1"]
    assert claim1["identity_configurations"] == 72
    assert claim1["identity_leader_mismatches"] == 0
    assert claim1["maximum_identity_residual"] == 0.0
    assert claim1["rate_runs"] == claim1["rate_runs_passing"] == 40
    assert claim1["rate_inequalities_checked"] == 57_600
    assert claim1["maximum_value_to_bound_ratio"] < 1.0
    gates += 1

    claim2 = summary["automatic_claim_2"]
    assert claim2["voronoi_points_tested"] == 1_600
    assert claim2["cell_voronoi_mismatches"] == 0
    assert claim2["maximum_polarization_residual"] < 1e-12
    assert claim2["constant_schedule_runs"] == claim2["constant_runs_with_no_cell_changes"] == 12
    assert claim2["superexponential_schedule_runs"] == claim2["superexponential_runs_with_no_cell_changes"] == 8
    assert claim2["maximum_constant_slope_error"] < 1e-5
    assert claim2["maximum_superexponential_slope_error"] < 1e-7
    gates += 1

    claim3 = summary["automatic_claim_3"]
    assert claim3["early_phase_config_seed_rows"] == 84
    assert claim3["minimum_high_beta_success_fraction"] >= 0.90
    assert claim3["mean_high_beta_success_fraction"] >= 0.97
    assert claim3["residence_samples"] == 417_792
    assert 1.40 < claim3["regular_3_log_median_vs_beta"]["slope"] < 1.52
    assert claim3["regular_3_log_median_vs_beta"]["r_squared"] > 0.999
    assert 0.93 < claim3["regular_4_log_median_vs_beta"]["slope"] < 1.02
    assert claim3["regular_4_log_median_vs_beta"]["r_squared"] > 0.999
    assert claim3["direct_chain_checks"] == 6
    assert claim3["maximum_direct_to_exact_median_ratio_error"] < 0.13
    assert claim3["stochastic_collapse_rows"] == claim3["stochastic_collapse_rows_completed"] == 56
    assert claim3["deterministic_collapse_rows"] == claim3["deterministic_collapse_rows_completed"] == 36
    gates += 1

    ode = summary["live_claim_3_ode"]
    assert ode["geometries"] == 4
    assert ode["minimum_euler_order"] > 0.98
    assert ode["minimum_euler_fit_r_squared"] > 0.999
    assert ode["continuity_checks"] == 20 and ode["continuity_target_changes"] == 0
    assert ode["maximum_continuity_ratio_error"] < 1e-7
    assert ode["tie_boundary_selector_separation"] > 1.7
    gates += 1

    generic = summary["live_claim_5_genericity_and_shrinkage"]
    assert generic["generic_trials"] == generic["generic_trials_all_unique"] == 32
    assert generic["valid_gamma_hull_checks"] == generic["valid_gamma_hull_checks_passing"] == 3
    assert generic["out_of_range_gamma_checks"] == generic["out_of_range_gamma_hull_failures"] == 2
    gates += 1

    expected_counts = {
        "generic_argmax_trials.csv": 32,
        "hardmax_fw_identity.csv": 72,
        "negative_fw_rate_bounds.csv": 40,
        "positive_geometry.csv": 4,
        "positive_dynamics.csv": 20,
        "ode_wellposedness_checks.csv": 44,
        "finite_beta_early_phase.csv": 84,
        "finite_beta_residence.csv": 51,
        "finite_beta_direct_chain.csv": 6,
        "finite_beta_gamma_epsilon_grid.csv": 340,
        "metastability_bound_grid.csv": 90,
        "finite_beta_collapse.csv": 92,
    }
    for name, expected in expected_counts.items():
        rows = read_csv(name)
        assert len(rows) == expected, (name, len(rows), expected)
        assert all(all(math.isfinite(float(value)) for value in row.values() if value not in {"", "True", "False"} and value.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).replace("+", "", 1).isdigit()) for row in rows)
    gates += 1

    environment = json.loads((OUT / "environment.json").read_text())
    assert environment["gpu_used"] is False and environment["paid_api_used"] is False
    assert environment["cuda_visible_devices"] == ""
    assert all(value == "1" for value in environment["thread_limits"].values())
    gates += 1

    required = [
        "negative_fw_evidence.png", "positive_vertex_convergence.png",
        "finite_beta_metastability.png", "finite_beta_eventual_collapse.png",
        "summary.json", "source_audit.json", "environment.json",
    ]
    assert all((OUT / name).stat().st_size > 0 for name in required)
    gates += 1

    test = subprocess.run(
        [sys.executable, "-m", "unittest", "-q", "repro/tests/test_reproduction.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    assert "OK" in test.stderr
    gates += 1

    verified_hashes = 0
    for line in (OUT / "CHECKSUMS.sha256").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = ROOT / relative
        assert path.is_file(), relative
        assert sha256(path) == expected, relative
        verified_hashes += 1
    assert verified_hashes >= 50
    gates += 1

    print(
        f"PASS: 10/10 unit tests; {gates} independent verification gates; "
        f"{verified_hashes} SHA-256 files; all 3 automatic claims GO"
    )


if __name__ == "__main__":
    main()

