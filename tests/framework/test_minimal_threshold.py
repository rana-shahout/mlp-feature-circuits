"""Inclusive validation thresholds with expected counts derived in integer space."""

from fractions import Fraction
from statistics import mean

import pytest

from src.framework.direction1.minimal_teachers.search import passes


def measurements(scores):
    return [{"measurements": {"width": {"score": v}}} for v in scores]


@pytest.mark.parametrize(
    "correct",
    [
        (2935, 2938, 2943, 2935, 2930),  # MNIST scratch width 96
        (2941, 2938, 2940, 2932, 2933),  # MNIST scratch width 95
        (2942, 2936, 2939, 2938, 2935),  # MNIST refit width 89
        (2934, 2934, 2934, 2934, 2934),
    ],
)
def test_mnist_inclusive_gap(correct):
    n = 3000
    reference = (2945, 2955)
    exact_cutoff = Fraction(sum(reference), 2 * n) - Fraction(5, 1000)
    expected = sum(Fraction(k, n) >= exact_cutoff for k in correct)
    stored_cutoff = mean(k / n for k in reference) - 0.005
    # CUDA mean may multiply by a rounded reciprocal.
    assert passes(measurements(k * (1 / n) for k in correct), stored_cutoff, False) == expected


def test_continuous_threshold_stays_one_sided():
    scores = [0.000999, 0.001, 0.001001, 0.01, 1.0]
    assert passes(measurements(scores), 0.001, True) == 2
