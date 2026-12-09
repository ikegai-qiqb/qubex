"""Fit and plot the population sweeps used by f0g1 reset calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from scipy.optimize import curve_fit

from qubex.analysis.fitting import COLORS, func_exp_decay


class _UnresolvedCalibration(ValueError):
    """Indicate that acquired data could not resolve a calibration stage."""


@dataclass
class _Sweep:
    """Store the measured GEF populations and an optional fit overlay."""

    x: NDArray[np.float64]
    populations: NDArray[np.float64]
    standard_error: NDArray[np.float64]
    axis: str
    fit: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None
    drive_duration_ns: float | None = None


def _peak_index(sweep: _Sweep, column: int, stage: str, *, dip: bool = False) -> int:
    """Require an interior peak distinguishable from both sides of the sweep."""
    signal = sweep.populations[:, column]
    score = -signal if dip else signal
    peak = int(np.argmax(score))
    if not 0 < peak < score.size - 1:
        raise _UnresolvedCalibration(f"{stage}: maximum is at the sweep boundary.")

    left = int(np.argmin(score[:peak]))
    right = peak + 1 + int(np.argmin(score[peak + 1 :]))
    errors = sweep.standard_error[:, column]
    for shoulder in (left, right):
        noise = np.hypot(errors[peak], errors[shoulder])
        if score[peak] - score[shoulder] <= max(2.0 * noise, 1e-8):
            raise _UnresolvedCalibration(f"{stage}: peak contrast is unresolved.")
    return peak


def _quadratic_center(sweep: _Sweep, index: int) -> float:
    """Interpolate the f0g1 peak using up to five nearby measured samples."""
    x = sweep.x
    window = slice(max(index - 2, 0), index + 3)
    reference = x[index]
    dx = (x[window] - reference) * 1e3
    curvature, slope, offset = np.polyfit(dx, sweep.populations[window, 0], 2)
    if curvature >= 0:
        raise _UnresolvedCalibration("f0g1_fine: no downward curvature at the peak.")
    center = reference - slope / (2 * curvature) * 1e-3
    if not x[index - 1] < center < x[index + 1]:
        raise _UnresolvedCalibration("f0g1_fine: fitted peak is outside its bracket.")
    fine = np.linspace(dx[0], dx[-1], 101)
    sweep.fit = (reference + fine * 1e-3, np.polyval((curvature, slope, offset), fine))
    return float(center)


def _join_sweeps(first: _Sweep, second: _Sweep) -> _Sweep:
    """Combine a frequency sweep and its additional points in frequency order."""
    x = np.r_[first.x, second.x]
    order = np.argsort(x)
    return _Sweep(
        x[order],
        np.concatenate((first.populations, second.populations))[order],
        np.concatenate((first.standard_error, second.standard_error))[order],
        first.axis,
        drive_duration_ns=first.drive_duration_ns,
    )


def _gaussian(
    x: NDArray[np.float64], baseline: float, height: float, center: float, width: float
) -> NDArray[np.float64]:
    """Evaluate a positive Gaussian peak above a constant background."""
    return baseline + height * np.exp(-0.5 * ((x - center) / width) ** 2)


def _gaussian_center(sweep: _Sweep, index: int) -> float:
    """Fit an interior ef reset peak using the fine and additional populations."""
    reference = sweep.x[index]
    dx = (sweep.x - reference) * 1e3
    y = sweep.populations[:, 0]
    baseline = float(np.min(y))
    span = float(np.ptp(dx))
    minimum_width = float(np.min(np.diff(dx))) / 2
    try:
        params, covariance = curve_fit(
            _gaussian,
            dx,
            y,
            p0=(baseline, float(y[index] - baseline), 0, span / 8),
            bounds=((0, 0, dx[0], minimum_width), (1, 1, dx[-1], span)),
        )
    except (ValueError, RuntimeError) as exc:
        raise _UnresolvedCalibration("ef_fine: Gaussian fit did not converge.") from exc
    fitted_baseline, _, center, width = params
    above_baseline = y - fitted_baseline > 2 * sweep.standard_error[:, 0]
    if not np.any(above_baseline[:index]) or not np.any(above_baseline[index + 1 :]):
        raise _UnresolvedCalibration("ef_fine: peak flanks are unresolved.")
    main_spacing = float(np.median(np.diff(dx)))
    if (
        not dx[0] < center < dx[-1]
        or abs(center) > main_spacing
        or not minimum_width < width < span
        or not np.isfinite(covariance[2, 2])
    ):
        raise _UnresolvedCalibration(
            "ef_fine: fitted peak center or width is unresolved."
        )
    fine = np.linspace(dx[0], dx[-1], 201)
    sweep.fit = (reference + fine * 1e-3, _gaussian(fine, *params))
    return float(reference + center * 1e-3)


def _decay_time(sweep: _Sweep) -> float:
    """Fit the f0g1-only loss of total excitation over the measured time window."""
    x = sweep.x
    ground = sweep.populations[:, 0]
    error = sweep.standard_error[:, 0]
    if ground[-1] - ground[0] <= max(2 * np.hypot(error[0], error[-1]), 1e-8):
        raise _UnresolvedCalibration(
            "f0g1_decay: increase in ground population is unresolved."
        )
    try:
        parameters, covariance = curve_fit(
            func_exp_decay,
            x,
            1 - ground,
            p0=(ground[-1] - ground[0], x[-1] / 3, 1 - ground[-1]),
            bounds=((0, np.finfo(float).eps, 0), (1, np.inf, 1)),
        )
    except (RuntimeError, ValueError) as exc:
        raise _UnresolvedCalibration(
            "f0g1_decay: exponential fit did not converge."
        ) from exc
    tau = parameters[1]
    tau_variance = covariance[1, 1]
    if not 0 < tau <= x[-1] or not 0 <= tau_variance < tau**2:
        raise _UnresolvedCalibration("f0g1_decay: fitted time constant is unresolved.")
    fine = np.linspace(x[0], x[-1], 201)
    excitation = np.asarray(func_exp_decay(fine, *parameters), dtype=np.float64)
    sweep.fit = (fine, 1.0 - excitation)
    return float(tau)


def _sweep_figures(sweeps: dict[str, _Sweep]) -> dict[str, go.Figure]:
    """Build named figures for all measured stages, including failed fits."""
    groups = {
        "f0g1_frequency": ("f0g1_coarse", "f0g1_fine"),
        "f0g1_decay": ("f0g1_decay",),
        "ef_frequency": ("ef_coarse", "ef_fine"),
    }
    figures = {}
    for group, stages in groups.items():
        measured = [key for key in stages if key in sweeps]
        if not measured:
            continue
        figure = make_subplots(rows=len(measured), cols=1, subplot_titles=measured)
        for row, key in enumerate(measured, start=1):
            sweep = sweeps[key]
            for index, state in enumerate("gef"):
                figure.add_trace(
                    go.Scatter(
                        x=sweep.x,
                        y=sweep.populations[:, index],
                        error_y={"array": sweep.standard_error[:, index]},
                        mode="markers",
                        name=f"P_{state}",
                        legendgroup=state,
                        showlegend=row == 1,
                        marker={"color": COLORS[index]},
                    ),
                    row=row,
                    col=1,
                )
            if sweep.fit is not None:
                figure.add_trace(
                    go.Scatter(
                        x=sweep.fit[0], y=sweep.fit[1], mode="lines", name="Fit"
                    ),
                    row=row,
                    col=1,
                )
            figure.update_xaxes(title_text=sweep.axis, row=row, col=1)
            figure.update_yaxes(title_text="Population", row=row, col=1)
        figure.update_layout(template="plotly_white", height=330 * len(measured))
        figures[group] = figure
    return figures
