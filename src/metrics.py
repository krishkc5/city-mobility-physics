"""Reusable statistical and concentration metrics."""

from __future__ import annotations

import numpy as np


def safe_divide(numerator, denominator):
    """Elementwise division with zeros where the denominator is zero."""

    numerator_array = np.asarray(numerator, dtype=float)
    denominator_array = np.asarray(denominator, dtype=float)
    result = np.zeros_like(numerator_array, dtype=float)
    np.divide(numerator_array, denominator_array, out=result, where=denominator_array != 0)
    return result


def shannon_entropy(values) -> float:
    """Compute the Shannon entropy of a nonnegative vector."""

    array = np.asarray(values, dtype=float)
    array = array[array > 0]
    if array.size == 0:
        return float("nan")

    probabilities = array / array.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def herfindahl_index(values) -> float:
    """Compute the Herfindahl-Hirschman concentration index."""

    array = np.asarray(values, dtype=float)
    if array.sum() <= 0:
        return float("nan")

    shares = array / array.sum()
    return float((shares**2).sum())


def gini_coefficient(values) -> float:
    """Compute a standard Gini coefficient for a nonnegative vector."""

    array = np.asarray(values, dtype=float)
    array = array[array >= 0]
    if array.size == 0 or np.isclose(array.sum(), 0.0):
        return float("nan")

    sorted_values = np.sort(array)
    cumulative = np.cumsum(sorted_values)
    n = sorted_values.size
    gini = (n + 1 - 2 * cumulative.sum() / cumulative[-1]) / n
    return float(gini)


def robust_zscore(values) -> np.ndarray:
    """Compute a median absolute deviation based z-score."""

    array = np.asarray(values, dtype=float)
    median = np.nanmedian(array)
    mad = np.nanmedian(np.abs(array - median))
    if np.isclose(mad, 0.0) or np.isnan(mad):
        return np.zeros_like(array)
    return 0.6745 * (array - median) / mad

