"""Deterministic and stochastic self-attention dynamics used by the reproduction.

The implementations here are independent of the authors' plotting scripts.  Array
rows are particles.  Every hardmax operation uses the whole current token cloud,
which is equivalent to optimizing over its convex hull for a linear objective.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def stable_softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=axis, keepdims=True)


def hardmax_indices(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lowest-index selection from argmax_j <B x_i, x_j>."""
    scores = (x @ b.T) @ x.T
    return np.argmax(scores, axis=1)


def fw_oracle_indices(x: np.ndarray, b_star: np.ndarray) -> np.ndarray:
    """Lowest-index selection from argmin_j <B_* x_i, x_j>."""
    scores = (x @ b_star.T) @ x.T
    return np.argmin(scores, axis=1)


def hardmax_step(
    x: np.ndarray, b: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    leaders = hardmax_indices(x, b)
    return (1.0 - gamma) * x + gamma * x[leaders], leaders


def fw_step(
    x: np.ndarray, b_star: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray]:
    leaders = fw_oracle_indices(x, b_star)
    return (1.0 - gamma) * x + gamma * x[leaders], leaders


def cell_indices(points: np.ndarray, vertices: np.ndarray, b: np.ndarray) -> np.ndarray:
    scores = (points @ b.T) @ vertices.T
    return np.argmax(scores, axis=1)


def cell_score_gaps(points: np.ndarray, vertices: np.ndarray, b: np.ndarray) -> np.ndarray:
    scores = (points @ b.T) @ vertices.T
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def b_squared_distances(
    points: np.ndarray, vertices: np.ndarray, b: np.ndarray
) -> np.ndarray:
    delta = points[:, None, :] - vertices[None, :, :]
    return np.einsum("nkd,de,nke->nk", delta, b, delta)


def b_voronoi_indices(
    points: np.ndarray, vertices: np.ndarray, b: np.ndarray
) -> np.ndarray:
    return np.argmin(b_squared_distances(points, vertices, b), axis=1)


def quadratic_values(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * np.einsum("nd,de,ne->n", x, b, x)


def make_spd(dimension: int, condition: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    eigenvalues = np.geomspace(1.0, condition, dimension)
    b = (q * eigenvalues) @ q.T
    b_inverse_sqrt = (q * (1.0 / np.sqrt(eigenvalues))) @ q.T
    return b, b_inverse_sqrt


def regular_polygon(count: int) -> np.ndarray:
    theta = 2.0 * math.pi * np.arange(count) / count
    return np.column_stack([np.cos(theta), np.sin(theta)])


def cross_polytope(dimension: int) -> np.ndarray:
    eye = np.eye(dimension)
    return np.vstack([eye, -eye])


def regular_simplex(dimension: int) -> np.ndarray:
    """Return d+1 unit vectors in R^d with pairwise inner product -1/d."""
    count = dimension + 1
    centering = np.eye(count) - np.ones((count, count)) / count
    eigenvalues, eigenvectors = np.linalg.eigh(centering)
    basis = eigenvectors[:, eigenvalues > 0.5]
    return basis * math.sqrt(count / dimension)


def equal_b_norm_vertices(
    unit_vertices: np.ndarray, b_inverse_sqrt: np.ndarray
) -> np.ndarray:
    return unit_vertices @ b_inverse_sqrt.T


def sample_convex_points(
    vertices: np.ndarray,
    count: int,
    seed: int,
    min_gap: float,
    b: np.ndarray,
) -> np.ndarray:
    """Sample strict-cell interior points using Dirichlet convex weights."""
    rng = np.random.default_rng(seed)
    accepted: list[np.ndarray] = []
    while len(accepted) < count:
        weights = rng.dirichlet(np.ones(len(vertices)), size=max(4 * count, 256))
        points = weights @ vertices
        gaps = cell_score_gaps(points, vertices, b)
        accepted.extend(points[gaps > min_gap])
    return np.asarray(accepted[:count])


def stochastic_attention_step(
    x: np.ndarray,
    beta: float,
    gamma: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """One exact batched SA_P Markov step for B=I.

    x has shape (replicates, particles, dimension).  Each particle makes one
    independent categorical draw using its current softmax attention row.
    """
    scores = beta * np.einsum("rnd,rmd->rnm", x, x)
    probabilities = stable_softmax(scores, axis=2)
    cumulative = np.cumsum(probabilities, axis=2)
    uniforms = rng.random(x.shape[:2])
    choices = np.sum(uniforms[:, :, None] > cumulative, axis=2)
    choices = np.minimum(choices, x.shape[1] - 1)
    selected = x[np.arange(x.shape[0])[:, None], choices]
    return (1.0 - gamma) * x + gamma * selected, choices


def expected_softmax_step(x: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    scores = beta * (x @ x.T)
    weights = stable_softmax(scores, axis=1)
    return (1.0 - gamma) * x + gamma * (weights @ x)


def diameter(x: np.ndarray) -> float:
    differences = x[:, None, :] - x[None, :, :]
    return float(np.max(np.linalg.norm(differences, axis=2)))


def batched_diameters(x: np.ndarray) -> np.ndarray:
    differences = x[:, :, None, :] - x[:, None, :, :]
    return np.max(np.linalg.norm(differences, axis=3), axis=(1, 2))


def fit_line(x: Iterable[float], y: Iterable[float]) -> dict[str, float]:
    x_array = np.asarray(list(x), dtype=float)
    y_array = np.asarray(list(y), dtype=float)
    slope, intercept = np.polyfit(x_array, y_array, 1)
    prediction = slope * x_array + intercept
    residual = float(np.sum((y_array - prediction) ** 2))
    total = float(np.sum((y_array - np.mean(y_array)) ** 2))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": 1.0 if total == 0.0 else 1.0 - residual / total,
    }


