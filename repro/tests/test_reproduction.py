#!/usr/bin/env python3
"""Property and regression tests for the independent reproduction."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

from repro.src.dynamics import (  # noqa: E402
    b_voronoi_indices,
    cell_indices,
    equal_b_norm_vertices,
    expected_softmax_step,
    fw_step,
    hardmax_step,
    make_spd,
    regular_polygon,
    sample_convex_points,
    stable_softmax,
    stochastic_attention_step,
)


class ReproductionTests(unittest.TestCase):
    def test_hardmax_is_frank_wolfe_oracle(self) -> None:
        rng = np.random.default_rng(12)
        x = rng.normal(size=(17, 4))
        b_star, _ = make_spd(4, 7.0, 9)
        hard, leaders_hard = hardmax_step(x, -b_star, 0.37)
        fw, leaders_fw = fw_step(x, b_star, 0.37)
        self.assertTrue(np.array_equal(leaders_hard, leaders_fw))
        self.assertTrue(np.array_equal(hard, fw))

    def test_convex_hull_range_and_failure(self) -> None:
        x = np.asarray([[-1.0], [1.0]])
        b = np.asarray([[-1.0]])
        for gamma in [0.1, 0.5, 0.9]:
            updated, _ = hardmax_step(x, b, gamma)
            self.assertTrue(np.all(updated >= -1.0) and np.all(updated <= 1.0))
        for gamma in [-0.1, 1.1]:
            updated, _ = hardmax_step(x, b, gamma)
            self.assertGreater(np.max(np.abs(updated)), 1.0)

    def test_equal_b_norm_cells_are_voronoi(self) -> None:
        b, inverse_sqrt = make_spd(2, 5.0, 41)
        vertices = equal_b_norm_vertices(regular_polygon(7), inverse_sqrt)
        points = sample_convex_points(vertices, 500, 42, 1e-7, b)
        self.assertTrue(np.array_equal(
            cell_indices(points, vertices, b), b_voronoi_indices(points, vertices, b)
        ))

    def test_constant_schedule_closed_form(self) -> None:
        vertices = regular_polygon(5)
        points = 0.65 * vertices
        x0 = np.vstack([vertices, points])
        targets = np.vstack([vertices, vertices])
        x = x0.copy()
        gamma = 0.23
        for _ in range(12):
            x, _ = hardmax_step(x, np.eye(2), gamma)
        expected = targets + (1.0 - gamma) ** 12 * (x0 - targets)
        np.testing.assert_allclose(x, expected, rtol=0.0, atol=3e-15)

    def test_superexponential_schedule_closed_form(self) -> None:
        vertices = regular_polygon(3)
        x0 = np.vstack([vertices, 0.6 * vertices])
        targets = np.vstack([vertices, vertices])
        x = x0.copy()
        a = 0.08
        steps = 15
        for t in range(steps):
            gamma = 1.0 - math.exp(-a * (t + 1.0))
            x, _ = hardmax_step(x, np.eye(2), gamma)
        expected_factor = math.exp(-a * steps * (steps + 1.0) / 2.0)
        np.testing.assert_allclose(
            x, targets + expected_factor * (x0 - targets), rtol=0.0, atol=3e-15
        )

    def test_boundary_tie_is_not_singleton(self) -> None:
        vertices = regular_polygon(4)
        scores = np.zeros(2) @ vertices.T
        self.assertEqual(int(np.sum(np.isclose(scores, np.max(scores)))), 4)

    def test_stochastic_step_is_seed_deterministic(self) -> None:
        vertices = regular_polygon(3)
        x = np.repeat(np.vstack([vertices, 0.72 * vertices])[None, :, :], 20, axis=0)
        first, choices_first = stochastic_attention_step(
            x, 5.0, 0.2, np.random.default_rng(77)
        )
        second, choices_second = stochastic_attention_step(
            x, 5.0, 0.2, np.random.default_rng(77)
        )
        self.assertTrue(np.array_equal(choices_first, choices_second))
        self.assertTrue(np.array_equal(first, second))

    def test_cluster_hazard_matches_softmax_rows(self) -> None:
        k = 3
        multiplicity = 2
        beta = 5.0
        vertices = regular_polygon(k)
        x = np.repeat(vertices, multiplicity, axis=0)
        probabilities = stable_softmax(beta * (x @ x.T), axis=1)
        labels = np.repeat(np.arange(k), multiplicity)
        per_particle = float(np.sum(probabilities[0, labels != labels[0]]))
        scores = vertices[0] @ vertices.T
        weights = multiplicity * np.exp(beta * scores)
        expected = float(np.sum(weights[1:]) / np.sum(weights))
        self.assertAlmostEqual(per_particle, expected, places=15)

    def test_expected_softmax_preserves_regular_symmetry(self) -> None:
        vertices = regular_polygon(4)
        x = np.vstack([vertices, 0.72 * vertices])
        for _ in range(20):
            x = expected_softmax_step(x, 2.0, 0.25)
        self.assertLess(np.linalg.norm(np.mean(x, axis=0)), 1e-14)

    def test_ode_closed_solution_stays_in_cell(self) -> None:
        vertices = regular_polygon(5)
        point = np.asarray([[0.5, 0.0]])
        target_index = cell_indices(point, vertices, np.eye(2))[0]
        target = vertices[target_index]
        for t in np.linspace(0.0, 5.0, 51):
            solution = target + math.exp(-t) * (point[0] - target)
            self.assertEqual(
                int(cell_indices(solution[None, :], vertices, np.eye(2))[0]),
                int(target_index),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
