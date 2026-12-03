"""Compare one-bit soft readout candidate costs against scalar Gaussian math."""

from __future__ import annotations

import math
import platform
import sys

import numpy as np
import scipy

from qubex.contrib.experiment import soft_readout as calibration


def _normal_tails(
    threshold: float, mean: float, deviation: float
) -> tuple[float, float]:
    standardized = (threshold - mean) / (deviation * math.sqrt(2))
    return math.erfc(-standardized) / 2, math.erfc(standardized) / 2


def _information(probabilities: np.ndarray) -> float:
    total = math.fsum(probabilities)
    return math.fsum(p * math.log2(2 * p / total) / 2 for p in probabilities if p > 0)


def _compare(name: str, actual: np.ndarray, expected: np.ndarray) -> bool:
    close = np.isclose(actual, expected, rtol=0, atol=5e-12)
    difference = np.abs(actual - expected)
    worst = np.unravel_index(np.argmax(difference), difference.shape)
    print(
        f"{name}: mismatches={np.count_nonzero(~close)}/{close.size}, "
        f"worst={worst}, actual={actual[worst]:.16g}, "
        f"expected={expected[worst]:.16g}, abs_error={difference[worst]:.3g}"
    )
    return bool(close.all())


def main() -> int:
    """Report disagreements for CDF, bin masses, MI costs and optimizer output."""
    print(f"Python={sys.version}, executable={sys.executable}, base={sys.base_prefix}")
    print(
        f"platform={platform.platform()}, NumPy={np.__version__}, SciPy={scipy.__version__}"
    )
    np.show_config()
    np.show_runtime()

    means = np.array([[-2.0, 0.0], [2.0, 0.0]])
    covariances = np.array([np.eye(2), np.diag([4.0, 1.0])])
    _, resolution = calibration._validate_options(1, 1)  # noqa: SLF001
    *_, distributions = calibration._polynomial(means, covariances, 1)  # noqa: SLF001
    edges = calibration._candidate_edges(distributions, resolution)  # noqa: SLF001
    log_cdf, log_sf = calibration._log_tails(distributions, edges)  # noqa: SLF001

    # Analytic projected means and standard deviations for this model.
    reference_tails = np.array(
        [
            [
                _normal_tails(float(t), mean, deviation)
                for mean, deviation in ((3.2, 1.6), (-3.2, 3.2))
            ]
            for t in edges
        ]
    )
    reference_cdf, reference_sf = reference_tails[:, :, 0], reference_tails[:, :, 1]
    outcomes = [
        _compare("CDF", np.exp(log_cdf), reference_cdf),
        _compare("survival", np.exp(log_sf), reference_sf),
    ]

    # Match the broadcasting and array sizes used by the production DP.
    g, e = (
        np.exp(
            calibration._log_interval(  # noqa: SLF001
                log_cdf[:, state, None],
                log_cdf[None, :, state],
                log_sf[:, state, None],
                log_sf[None, :, state],
            )
        )
        for state in range(2)
    )
    lower = np.column_stack([g[0, 1:-1], e[0, 1:-1]])
    upper = np.column_stack([g[1:-1, -1], e[1:-1, -1]])
    outcomes.extend(
        [
            _compare("lower bin masses", lower, reference_cdf[1:-1]),
            _compare("upper bin masses", upper, reference_sf[1:-1]),
        ]
    )

    costs = calibration._information_contribution(g, e)  # noqa: SLF001
    scores = costs[0, 1:-1] + costs[1:-1, -1]
    reference_scores = np.array(
        [
            _information(left) + _information(right)
            for left, right in zip(reference_cdf[1:-1], reference_sf[1:-1], strict=True)
        ]
    )
    outcomes.append(_compare("candidate MI", scores, reference_scores))

    chosen = int(calibration._optimal_partition(log_cdf, log_sf, 2)[1])  # noqa: SLF001
    ref_best = 1 + int(np.argmax(reference_scores))
    matrix_best = 1 + int(np.argmax(scores))
    print(f"Number of finite candidate thresholds: {scores.size}")
    for label, index in (
        ("reported failing threshold", int(np.argmin(np.abs(edges + 0.3)))),
        ("zero", int(np.searchsorted(edges, 0))),
        ("DP selection", chosen),
        ("maximum matrix score", matrix_best),
        ("scalar reference optimum", ref_best),
    ):
        print(
            f"{label}: threshold={edges[index]:+.12g}, "
            f"matrix_MI={scores[index - 1]:.12g}, scalar_MI={reference_scores[index - 1]:.12g}"
        )
    outcomes.append(
        math.isclose(
            reference_scores[chosen - 1],
            reference_scores[ref_best - 1],
            abs_tol=5e-12,
            rel_tol=0,
        )
    )
    return int(not all(outcomes))


if __name__ == "__main__":
    sys.exit(main())
