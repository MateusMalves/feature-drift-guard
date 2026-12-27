import math

import pytest

from feature_drift_guard import stats


def test_quantile_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]
    assert stats.quantile(values, 0.0) == 1.0
    assert stats.quantile(values, 0.5) == 2.5
    assert stats.quantile(values, 1.0) == 4.0
    assert stats.quantile([7.0], 0.9) == 7.0
    with pytest.raises(ValueError):
        stats.quantile([], 0.5)
    with pytest.raises(ValueError):
        stats.quantile(values, 1.5)


def test_mean_and_std_population():
    mean, std = stats.mean_and_std([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    assert mean == 5.0
    assert std == 2.0


def test_quantile_bin_edges_dedupe_and_drop_max():
    constant = [3.0] * 100
    assert stats.quantile_bin_edges(constant, 10) == []
    skewed = [0.0] * 90 + [float(i) for i in range(1, 11)]
    edges = stats.quantile_bin_edges(skewed, 10)
    assert edges == sorted(set(edges))
    assert all(edge < skewed[-1] for edge in edges)


def test_bin_proportions_sum_to_one():
    proportions = stats.bin_proportions([0.5, 1.5, 2.5, 2.5], [1.0, 2.0])
    assert proportions == [0.25, 0.25, 0.5]


def test_psi_identical_is_zero_and_shift_is_large():
    assert stats.population_stability_index([0.5, 0.5], [0.5, 0.5]) == 0.0
    shifted = stats.population_stability_index([0.5, 0.5], [0.9, 0.1])
    assert shifted == pytest.approx(0.8789, abs=1e-3)
    # Empty bins stay finite thanks to the epsilon floor.
    assert math.isfinite(stats.population_stability_index([1.0, 0.0], [0.0, 1.0]))
    with pytest.raises(ValueError):
        stats.population_stability_index([0.5], [0.5, 0.5])


def test_ks_statistic_known_values():
    assert stats.ks_statistic([1, 2, 3], [1, 2, 3]) == 0.0
    assert stats.ks_statistic([1, 2, 3], [4, 5, 6]) == 1.0
    assert stats.ks_statistic([1, 2, 3, 4], [3, 4, 5, 6]) == 0.5


def test_ks_p_value_behaviour():
    assert stats.ks_p_value(0.0, 100, 100) == 1.0
    # Same D, more data -> stronger evidence -> smaller p.
    assert stats.ks_p_value(0.2, 1000, 1000) < stats.ks_p_value(0.2, 50, 50)
    assert stats.ks_p_value(1.0, 100, 100) < 1e-9
    assert 0.0 <= stats.ks_p_value(0.05, 100, 100) <= 1.0


def test_jensen_shannon_bounds():
    assert stats.jensen_shannon_divergence(
        {"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5}
    ) == pytest.approx(0.0, abs=1e-3)
    disjoint = stats.jensen_shannon_divergence({"a": 1.0}, {"b": 1.0})
    assert disjoint == pytest.approx(1.0, abs=0.01)
    partial = stats.jensen_shannon_divergence({"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9})
    assert 0.5 < partial < 1.0


def test_reservoir_sample_is_deterministic_and_bounded():
    values = [float(i) for i in range(10_000)]
    first = stats.reservoir_sample(values, 100, seed=42)
    second = stats.reservoir_sample(values, 100, seed=42)
    assert first == second
    assert len(first) == 100
    assert set(first) <= set(values)
    assert stats.reservoir_sample([1.0, 2.0], 100, seed=1) == [1.0, 2.0]
    # Roughly uniform: the sample mean should sit near the population mean.
    assert abs(sum(first) / len(first) - 4999.5) < 1500


def test_stable_seed_differs_per_name():
    assert stats.stable_seed("cpu") == stats.stable_seed("cpu")
    assert stats.stable_seed("cpu") != stats.stable_seed("memory")
