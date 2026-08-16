#!/usr/bin/env python3
"""Fail-closed verification of the paper identity and evidence surface."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "full"
CANONICAL_IDENTITY = (
    "MachineLearning-Nerd",
    "MachineLearning-Nerd@users.noreply.github.com",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def git_lines(*args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in result.stdout.splitlines() if line]


def read_rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require_finite_csv(name: str, expected: int) -> None:
    rows = read_rows(name)
    require(len(rows) == expected, f"{name} row count")
    for row in rows:
        for value in row.values():
            if value in {"", "True", "False"}:
                continue
            try:
                require(math.isfinite(float(value)), f"{name} non-finite value")
            except ValueError:
                pass


def main() -> None:
    checks = 0

    claims = read_json(ROOT / "claims.json")
    require(claims["paper"]["arxiv_id"] == "2508.09628", "claim ledger paper id")
    require(claims["paper"]["arxiv_version"] == "v1", "claim ledger version")
    require(claims["paper"]["openreview_id"] == "zrn7rRuvhW", "claim ledger OpenReview id")
    require(len(claims["claims"]) == 5, "claim ledger must contain five claim groups")
    require({claim["id"] for claim in claims["claims"]} == {"C1", "C2", "C3", "C4", "C5"}, "claim ids")
    checks += 1

    snapshot = read_json(OUT / "claims_snapshot.json")
    require(snapshot["openreview_id"] == "zrn7rRuvhW", "claims snapshot OpenReview id")
    require(snapshot["arxiv_id"] == "2508.09628", "claims snapshot arXiv id")
    require(len(snapshot["automatic_claims"]) == 3, "automatic claim count")
    require(len(snapshot["live_claims"]) == 5, "live claim count")
    checks += 1

    audit = read_json(OUT / "source_audit.json")
    paper = audit["paper"]
    require(paper["pdf_sha256"] == sha256(ROOT / paper["pdf_path"]), "paper PDF hash")
    require(paper["source_tar_sha256"] == sha256(ROOT / paper["source_tar_path"]), "source archive hash")
    require(paper["main_tex_sha256"] == sha256(ROOT / paper["main_tex_path"]), "main TeX hash")
    require(audit["official_code"]["commit"] == "2107c4b5bae6614478150aba915252674bc796de", "official code commit")
    require(audit["official_code"]["deterministic_expected_attention_present"] is True, "official deterministic path")
    require(audit["official_code"]["categorical_markov_chain_present"] is False, "official categorical path audit")
    require(len(audit["source_anchors"]) == 11, "source anchor count")
    checks += 1

    summary = read_json(OUT / "summary.json")
    require(summary["overall"]["go_no_go"] == "GO", "overall verdict")
    require(summary["overall"]["automatic_claims_verified"] == 3, "automatic verdict count")
    require(summary["overall"]["live_claims_supported_or_verified"] == 5, "live verdict count")
    checks += 1

    c1 = summary["automatic_claim_1"]
    require(c1["identity_configurations"] == 72, "C1 identity rows")
    require(c1["identity_leader_mismatches"] == 0, "C1 leader mismatches")
    require(c1["maximum_identity_residual"] == 0.0, "C1 update residual")
    require(c1["rate_runs"] == c1["rate_runs_passing"] == 40, "C1 rate runs")
    require(c1["rate_inequalities_checked"] == 57600, "C1 inequalities")
    require(c1["maximum_value_to_bound_ratio"] < 1.0, "C1 bound ratio")
    checks += 1

    c2 = summary["automatic_claim_2"]
    require(c2["voronoi_points_tested"] == 1600, "C2 geometry rows")
    require(c2["cell_voronoi_mismatches"] == 0, "C2 cell mismatches")
    require(c2["maximum_polarization_residual"] < 1e-12, "C2 polarization")
    require(c2["constant_schedule_runs"] == c2["constant_runs_with_no_cell_changes"] == 12, "C2 constant schedules")
    require(c2["superexponential_schedule_runs"] == c2["superexponential_runs_with_no_cell_changes"] == 8, "C2 special schedules")
    require(c2["maximum_constant_slope_error"] < 1e-5, "C2 constant slope")
    require(c2["maximum_superexponential_slope_error"] < 1e-7, "C2 special slope")
    checks += 1

    c3 = summary["automatic_claim_3"]
    require(c3["early_phase_config_seed_rows"] == 84, "C3 first-phase rows")
    require(c3["minimum_high_beta_success_fraction"] >= 0.90, "C3 minimum success")
    require(c3["mean_high_beta_success_fraction"] >= 0.97, "C3 mean success")
    require(c3["residence_samples"] == 417792, "C3 residence samples")
    require(1.40 < c3["regular_3_log_median_vs_beta"]["slope"] < 1.52, "C3 triangle slope")
    require(c3["regular_3_log_median_vs_beta"]["r_squared"] > 0.999, "C3 triangle fit")
    require(0.93 < c3["regular_4_log_median_vs_beta"]["slope"] < 1.02, "C3 square slope")
    require(c3["regular_4_log_median_vs_beta"]["r_squared"] > 0.999, "C3 square fit")
    require(c3["direct_chain_checks"] == 6, "C3 direct checks")
    require(c3["maximum_direct_to_exact_median_ratio_error"] < 0.13, "C3 direct-chain error")
    require(c3["stochastic_collapse_rows"] == c3["stochastic_collapse_rows_completed"] == 56, "C3 stochastic collapse")
    require(c3["deterministic_collapse_rows"] == c3["deterministic_collapse_rows_completed"] == 36, "C3 deterministic collapse")
    checks += 1

    ode = summary["live_claim_3_ode"]
    require(ode["geometries"] == 4, "C4 geometries")
    require(ode["minimum_euler_order"] > 0.98, "C4 order")
    require(ode["minimum_euler_fit_r_squared"] > 0.999, "C4 fit")
    require(ode["continuity_checks"] == 20 and ode["continuity_target_changes"] == 0, "C4 continuity")
    require(ode["maximum_continuity_ratio_error"] < 1e-7, "C4 continuity error")
    require(ode["tie_boundary_selector_separation"] > 1.7, "C4 boundary separation")
    checks += 1

    generic = summary["live_claim_5_genericity_and_shrinkage"]
    require(generic["generic_trials"] == generic["generic_trials_all_unique"] == 32, "C5 genericity")
    require(generic["valid_gamma_hull_checks"] == generic["valid_gamma_hull_checks_passing"] == 3, "C5 valid gamma")
    require(generic["out_of_range_gamma_checks"] == generic["out_of_range_gamma_hull_failures"] == 2, "C5 invalid gamma")
    checks += 1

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
        require_finite_csv(name, expected)
    checks += 1

    environment = read_json(OUT / "environment.json")
    require(environment["gpu_used"] is False and environment["paid_api_used"] is False, "CPU-only provenance")
    require(environment["cuda_visible_devices"] == "", "CUDA provenance")
    require(all(value == "1" for value in environment["thread_limits"].values()), "thread limits")
    checks += 1

    required_outputs = [
        "negative_fw_evidence.png",
        "positive_vertex_convergence.png",
        "finite_beta_metastability.png",
        "finite_beta_eventual_collapse.png",
        "summary.json",
        "source_audit.json",
        "environment.json",
    ]
    require(all((OUT / name).stat().st_size > 0 for name in required_outputs), "output bundle")
    checks += 1

    manifest = read_json(ROOT / "EVIDENCE_MANIFEST.json")
    verified = 0
    for artifact in manifest["artifacts"]:
        path = ROOT / artifact["path"]
        require(path.is_file(), f"missing manifest artifact: {artifact['path']}")
        require(sha256(path) == artifact["sha256"], f"manifest hash: {artifact['path']}")
        verified += 1
    require(verified >= 20, "evidence manifest too small")
    checks += 1

    required_docs = [
        "README.md",
        "STATUS.md",
        "CITATION.cff",
        "claims.json",
        "CLAIM_EVIDENCE.md",
        "BRANCH_AUDIT.md",
        "SOURCE_AUDIT.md",
        "ENVIRONMENT.md",
    ]
    require(all((ROOT / path).stat().st_size > 0 for path in required_docs), "documentation surface")
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    require(remote.endswith("MachineLearning-Nerd/icml26-attention-frank-wolfe.git"), "final remote")
    checks += 1

    commits = git_lines("rev-list", "--all")
    require(commits, "reachable commits")
    for commit in commits:
        fields = git_lines("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", commit)
        require(tuple(fields[:2]) == CANONICAL_IDENTITY, f"author identity: {commit}")
        require(tuple(fields[2:4]) == CANONICAL_IDENTITY, f"committer identity: {commit}")
        require(not any("co-authored-by:" in line.lower() for line in fields[4:]), f"co-author trailer: {commit}")
    checks += 1

    local_heads = git_lines("for-each-ref", "--format=%(refname:short)", "refs/heads")
    require(local_heads == ["main"], "local branch set")
    require(not any(head.startswith("orx/") for head in local_heads), "legacy local branch name")
    checks += 1

    print(f"PASS: {checks} evidence gates + {verified} manifest hashes; all 3 automatic claims GO")


if __name__ == "__main__":
    main()
