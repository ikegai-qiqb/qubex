# ruff: noqa: SLF001

"""Trace environment-specific soft readout discrepancies at operation level."""

from __future__ import annotations

import math
import os
import platform
import sys
import sysconfig
from importlib.metadata import version

import numpy as np
from diagnose_soft_readout import _compare, _information
from scipy.special import roots_legendre, xlog1py

from qubex.contrib.experiment import soft_readout as sr


def _matrix_boundaries(matrix: np.ndarray) -> np.ndarray:
    return np.r_[matrix[0, 1:-1], matrix[1:-1, -1]]


def _scalar_reference(g: np.ndarray, e: np.ndarray) -> np.ndarray:
    pairs = zip(_matrix_boundaries(g), _matrix_boundaries(e), strict=True)
    return np.array([_information(np.array(pair)) for pair in pairs])


def _trace_information(g: np.ndarray, e: np.ndarray) -> None:
    expected_g = _matrix_boundaries(g)
    expected_e = _matrix_boundaries(e)
    expected_total = np.array(
        [float(a) + float(b) for a, b in zip(expected_g, expected_e, strict=True)]
    )
    expected_diff = np.array(
        [float(a) - float(b) for a, b in zip(expected_g, expected_e, strict=True)]
    )
    expected_contrast = np.array(
        [
            float(d) / float(t) if t else 0.0
            for d, t in zip(expected_diff, expected_total, strict=True)
        ]
    )
    total = g + e
    diff = g - e
    contrast = np.divide(diff, total, out=np.zeros_like(total), where=total > 0)
    square = contrast**2
    exp_square = np.array([float(c) ** 2 for c in expected_contrast])
    _compare("g+e", _matrix_boundaries(total), expected_total)
    _compare("g-e", _matrix_boundaries(diff), expected_diff)
    _compare("masked divide", _matrix_boundaries(contrast), expected_contrast)
    _compare("contrast**2", _matrix_boundaries(square), exp_square)
    _compare(
        "unmasked divide",
        _matrix_boundaries(np.divide(diff, np.where(total > 0, total, 1))),
        expected_contrast,
    )
    posterior = sr._binary_posterior_information(contrast)
    for sign in (1, -1):
        c = sign * contrast
        s = [sign * float(value) for value in expected_contrast]
        expected_x = np.array([1 + value for value in s])
        expected_log = np.array(
            [math.log1p(value) if value > -1 else -np.inf for value in s]
        )
        expected_term = np.array(
            [(1 + value) * math.log1p(value) if value > -1 else 0 for value in s]
        )
        _compare(
            f"1 {'+' if sign == 1 else '-'} contrast",
            _matrix_boundaries(1 + c),
            expected_x,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            logged = _matrix_boundaries(np.log1p(c))
            finite = np.isfinite(expected_log)
            _compare(f"np.log1p sign {sign:+}", logged[finite], expected_log[finite])
            _compare(
                f"scipy.xlog1py sign {sign:+}",
                _matrix_boundaries(xlog1py(1 + c, c)),
                expected_term,
            )
            scalar_ufunc = np.array([float(xlog1py(1 + value, value)) for value in s])
            _compare(f"scipy.xlog1py scalar sign {sign:+}", scalar_ufunc, expected_term)
    expected = _scalar_reference(g, e)
    entropy = np.divide(
        2 * expected,
        expected_total,
        out=np.zeros_like(expected),
        where=expected_total > 0,
    )
    _compare("posterior information", _matrix_boundaries(posterior), entropy)
    costs = sr._information_contribution(g, e)
    _compare("complete MI matrix call", _matrix_boundaries(costs), expected)
    _compare(
        "complete MI vector call",
        sr._information_contribution(expected_g, expected_e),
        expected,
    )
    scalar_costs = np.array(
        [
            float(sr._information_contribution(a, b))
            for a, b in zip(expected_g, expected_e, strict=True)
        ]
    )
    _compare("complete MI scalar call", scalar_costs, expected)


def _probe_quadrature() -> None:
    means = np.array([[-2.0, 0.0], [2.0, 0.0]])
    covariances = np.array([np.eye(2), np.diag([1.0, 4.0])])
    *_, distributions = sr._polynomial(means, covariances, 2)
    edges = sr._candidate_edges(distributions, 256)
    thresholds = edges[1:-1]
    for order in (16, 32, 64, 128, 256):
        nodes, weights = roots_legendre(order)
        print(
            f"Legendre {order}: weight sum={math.fsum(weights):.16g}, min/max node=({min(nodes):.16g},{max(nodes):.16g})"
        )
    for state, distribution in enumerate(distributions):
        try:
            cdf, sf = distribution.log_tails(thresholds)
        except ValueError as exc:  # noqa: PERF203
            print(f"quadratic state {state}, {len(thresholds)} candidates: {exc}")
        else:
            print(
                f"quadratic state {state}, {len(thresholds)} candidates: max closure error={float(np.max(np.abs(np.exp(cdf) + np.exp(sf) - 1))):.3g}"
            )


def main() -> None:
    """Probe each arithmetic operation and compare shapes and runtimes."""
    print(
        f"Python={sys.version}; prefix={sys.base_prefix}; compiler={platform.python_compiler()}"
    )
    print(
        f"NumPy={version('numpy')} from {np.__file__}; SciPy={version('scipy')}; CFLAGS={sysconfig.get_config_var('CFLAGS')}"
    )
    print(f"NPY_DISABLE_CPU_FEATURES={os.environ.get('NPY_DISABLE_CPU_FEATURES')}")
    np.show_runtime()
    means = np.array([[-2.0, 0.0], [2.0, 0.0]])
    covariances = np.array([np.eye(2), np.diag([4.0, 1.0])])
    *_, distributions = sr._polynomial(means, covariances, 1)
    edges = sr._candidate_edges(distributions, 256)
    cdf, sf = sr._log_tails(distributions, edges)
    g, e = (
        np.exp(
            sr._log_interval(
                cdf[:, s, None], cdf[None, :, s], sf[:, s, None], sf[None, :, s]
            )
        )
        for s in range(2)
    )
    _trace_information(g, e)
    chosen = sr._optimal_partition(cdf, sf, 2)[1]
    print(f"selected threshold={edges[chosen]:+.12g}")
    _probe_quadrature()


if __name__ == "__main__":
    main()
