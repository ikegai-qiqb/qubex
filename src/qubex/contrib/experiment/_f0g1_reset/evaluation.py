"""Measure GEF populations as a function of f0g1 drive duration."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import cast

import numpy as np
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from qxpulse import Blank, PulseSchedule

from qubex.analysis import fitting
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    _DEFAULT_N_SHOTS,
    GefPopulationBootstrap,
    GefPopulationCalibration,
    GefPopulationFit,
    _normalize_bootstrap_calibration_iq,
    _resolve_shot_count,
    _resolve_shot_interval,
    _validate_calibration,
    _validate_nonnegative_integer,
    measure_gef_populations,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result

from .pulses import (
    _build_reset_schedule,
    _grid_duration,
    _load_configured_reset,
    _prepare_reset_targets,
)

_STATES = ("g", "e", "f")


def _drive_durations(
    ramp: float, maximum: float, sampling_period: float
) -> NDArray[np.float64]:
    """Double the minimum drive length and include the exact endpoint."""
    if isinstance(maximum, bool) or not isinstance(maximum, Real):
        raise TypeError("max_drive_duration_ns must be a real number.")
    samples = 2 * round(
        _grid_duration("ramp_duration_ns", ramp, sampling_period) / sampling_period
    )
    last = round(
        _grid_duration("max_drive_duration_ns", maximum, sampling_period)
        / sampling_period
    )
    if samples == 0:
        raise ValueError("ramp_duration_ns must span at least one sample.")
    if last < samples:
        raise ValueError(
            "max_drive_duration_ns must cover two ramp_duration_ns intervals."
        )

    durations = [0]
    while samples < last:
        durations.append(samples)
        samples *= 2
    durations.append(last)
    return np.asarray(durations, dtype=np.float64) * sampling_period


def _preparations(exp: Experiment, target: str) -> dict[str, PulseSchedule]:
    """Prepare G, E, and F with the usual calibrated GE and EF pi pulses."""
    ge = exp.ctx.resolve_ge_label(target)
    ef = exp.ctx.resolve_ef_label(target)
    ground = PulseSchedule([ge, ef])
    with ground.copy() as excited:
        excited.add(ge, exp.pulse.x180(ge))
    with excited.copy() as second_excited:
        second_excited.add(ef, exp.pulse.x180(ef))
    return dict(zip(_STATES, (ground, excited, second_excited), strict=True))


def _append_reset(preparation: PulseSchedule, reset: PulseSchedule) -> PulseSchedule:
    """Place the reset after preparation and carry the reset-tone carriers forward."""
    with preparation.copy() as schedule:
        schedule.barrier()
        schedule.call(reset)
        schedule.set_frequencies(reset.get_frequencies())
    return schedule


def _blank_reference(reset: PulseSchedule, sampling_period: float) -> PulseSchedule:
    """Keep the endpoint timing and carriers with both reset tones idle."""
    with PulseSchedule(reset.labels) as reference:
        for label in reference.labels:
            reference.add(label, Blank(reset.duration, sampling_period=sampling_period))
        reference.set_frequencies(reset.get_frequencies())
    return reference


def _population_figure(
    target: str,
    durations: NDArray[np.float64],
    populations: NDArray[np.float64],
    final_standard_error: NDArray[np.float64],
) -> go.Figure:
    """Plot positive times on a log axis and show analytic errors at the endpoint."""
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=tuple(f"Initial {state}" for state in _STATES),
    )
    for row, _ in enumerate(_STATES):
        for column, state in enumerate(_STATES):
            error = np.zeros(durations.size - 1)
            error[-1] = final_standard_error[row, column]
            figure.add_trace(
                go.Scatter(
                    x=durations[1:],
                    y=populations[1:, row, column],
                    error_y={"type": "data", "array": error},
                    mode="lines+markers",
                    line={"color": fitting.COLORS[column]},
                    name=f"P_{state}",
                    legendgroup=state,
                    showlegend=row == 0,
                ),
                row=row + 1,
                col=1,
            )
    lower = min(0.0, float(np.min(populations[-1] - final_standard_error)))
    upper = max(1.0, float(np.max(populations[-1] + final_standard_error)))
    figure.update_yaxes(title_text="Population", range=[lower - 0.03, upper + 0.03])
    figure.update_xaxes(type="log")
    figure.update_xaxes(title_text="Drive duration (ns)", row=3, col=1)
    figure.update_layout(
        title=f"f0g1 reset: {target}", template="plotly_white", height=750
    )
    return figure


def evaluate_f0g1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    max_drive_duration_ns: float | None = None,
    calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    final_n_shots: int | None = None,
    final_n_bootstrap: int = 0,
    shot_interval: float | None = None,
    measure_reference: bool = False,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Evaluate a saved f0g1 reset from each of the GEF preparation states.

    Parameters
    ----------
    exp : Experiment
        Connected and configured QuEL-3 experiment with calibrated GE/EF pi pulses.
    target : str
        Active qubit label.
    path : Path | str | None, optional
        Saved reset settings. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.
    max_drive_duration_ns : float | None, optional
        Last drive duration on the sampling grid. Defaults to the saved drive duration.
    calibration : Mapping[str, GefPopulationCalibration] | None, optional
        Reusable GEF calibration keyed by qubit. When omitted, calibrate once.
        A reused calibration must include raw IQ shots when bootstrapping.
    n_shots : int, optional
        Shots per GEF measurement configuration at zero and intermediate times.
    calibration_n_shots : int, optional
        Shots per GEF calibration configuration when acquiring a new calibration.
    final_n_shots : int | None, optional
        Shots per GEF configuration at the endpoint, including the optional reference.
        Defaults to four times `n_shots`.
    final_n_bootstrap : int, optional
        Resamples for endpoint confidence intervals, including calibration shot noise.
        Defaults to zero. Includes the drive-off control when requested.
    shot_interval : float | None, optional
        Shot interval in ns. Defaults to the configured measurement interval.
    measure_reference : bool, optional
        Acquire a drive-off control with the endpoint timing for each preparation.
    enable_tqdm : bool, optional
        Whether to show GEF acquisition progress.
    plot : bool, optional
        Whether to display the returned population figure.

    Returns
    -------
    Result
        Population trajectories indexed by duration, prepared state, and measured
        state, with both state axes ordered g/e/f. Endpoint population and
        residual-excitation summaries include analytic standard errors. The
        result also holds the saved YAML parameters, reusable GEF calibration,
        requested controls, and log-time figure. The dwell-free zero point is
        stored in the data.

    Notes
    -----
    This function may deploy missing reset aliases. The GEF acquisition uses
    the explicitly constructed pulses under a local `use_reset("off")` scope.
    Analytic errors treat the GEF calibration as fixed.
    """
    n_shots = _resolve_shot_count(n_shots, name="n_shots", default=_DEFAULT_N_SHOTS)
    final_n_shots = _resolve_shot_count(
        final_n_shots, name="final_n_shots", default=4 * n_shots
    )
    if calibration is None:
        calibration_n_shots = _resolve_shot_count(
            calibration_n_shots,
            name="calibration_n_shots",
            default=_DEFAULT_CALIBRATION_N_SHOTS,
        )
    final_n_bootstrap = _validate_nonnegative_integer(
        final_n_bootstrap, name="final_n_bootstrap"
    )
    interval = _resolve_shot_interval(exp, shot_interval)
    for name, value in (
        ("measure_reference", measure_reference),
        ("enable_tqdm", enable_tqdm),
        ("plot", plot),
    ):
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be boolean.")

    backend, parameters = _load_configured_reset(exp, target, path)
    targets = [target]
    if calibration is not None:
        calibration = _validate_calibration(targets, calibration)
        if final_n_bootstrap:
            _normalize_bootstrap_calibration_iq(calibration, targets)

    sampling_period = exp.ctx.measurement.sampling_period
    durations = _drive_durations(
        parameters.ramp_duration_ns,
        parameters.drive_duration_ns
        if max_drive_duration_ns is None
        else max_drive_duration_ns,
        sampling_period,
    )
    preparations = _preparations(exp, target)
    endpoint = _build_reset_schedule(
        target, parameters, sampling_period, drive_duration_ns=float(durations[-1])
    )
    sweep_schedules = {f"{state}/0": prep for state, prep in preparations.items()}
    for index, duration in enumerate(durations[1:-1], start=1):
        reset = _build_reset_schedule(
            target, parameters, sampling_period, drive_duration_ns=float(duration)
        )
        for state, prep in preparations.items():
            sweep_schedules[f"{state}/{index}"] = _append_reset(prep, reset)

    last = len(durations) - 1
    final_schedules: dict[str, PulseSchedule] = {}
    reference = (
        _blank_reference(endpoint, sampling_period) if measure_reference else None
    )
    for state, prep in preparations.items():
        final_schedules[f"{state}/{last}"] = _append_reset(prep, endpoint)
        if reference is not None:
            final_schedules[f"{state}/off"] = _append_reset(prep, reference)

    _prepare_reset_targets(exp, backend, target, endpoint)
    with exp.use_reset("off"):
        sweep = measure_gef_populations(
            exp,
            targets=targets,
            sequences=sweep_schedules,
            calibration=calibration,
            calibration_n_shots=calibration_n_shots,
            n_shots=n_shots,
            shot_interval=interval,
            n_bootstrap=0,
            enable_tqdm=enable_tqdm,
            progress_label="f0g1 reset sweep",
        )
        gef_calibration = cast(
            Mapping[str, GefPopulationCalibration], sweep.data["calibration"]
        )
        final = measure_gef_populations(
            exp,
            targets=targets,
            sequences=final_schedules,
            calibration=gef_calibration,
            n_shots=final_n_shots,
            shot_interval=interval,
            n_bootstrap=final_n_bootstrap,
            enable_tqdm=enable_tqdm,
            progress_label="f0g1 reset endpoint",
        )

    fits = {
        **cast(Mapping[str, Mapping[str, GefPopulationFit]], sweep.data["fits"]),
        **cast(Mapping[str, Mapping[str, GefPopulationFit]], final.data["fits"]),
    }
    grid = [
        [fits[f"{state}/{index}"][target] for state in _STATES]
        for index in range(last + 1)
    ]
    populations = np.stack([[fit.population for fit in row] for row in grid])
    standard_error = np.stack(
        [[fit.population_standard_error for fit in row] for row in grid]
    )
    final_covariance = np.stack([fit.population_covariance for fit in grid[-1]])
    figure = _population_figure(target, durations, populations, standard_error[-1])
    data: dict[str, object] = {
        "target": target,
        "state_order": _STATES,
        "drive_durations_ns": durations,
        "populations": populations,
        "population_standard_error": standard_error,
        "final_populations": populations[-1],
        "final_population_standard_error": standard_error[-1],
        "final_excitation": populations[-1, :, 1:].sum(axis=-1),
        "final_excitation_standard_error": np.sqrt(
            np.maximum(0.0, final_covariance[:, 1:, 1:].sum(axis=(1, 2)))
        ),
        "calibration": gef_calibration,
        "reset_parameters": parameters.model_dump(),
        "measurement_options": {
            "n_shots": n_shots,
            "calibration_n_shots": calibration_n_shots if calibration is None else None,
            "final_n_shots": final_n_shots,
            "final_n_bootstrap": final_n_bootstrap,
            "shot_interval_ns": interval,
        },
    }
    bootstrap = None
    if final_n_bootstrap:
        bootstrap = cast(
            Mapping[str, Mapping[str, GefPopulationBootstrap]], final.data["bootstrap"]
        )
        data["final_bootstrap"] = {
            state: bootstrap[f"{state}/{last}"][target] for state in _STATES
        }
    if measure_reference:
        reference_fits = [fits[f"{state}/off"][target] for state in _STATES]
        off_reference: dict[str, object] = {
            "populations": np.stack([fit.population for fit in reference_fits]),
            "population_standard_error": np.stack(
                [fit.population_standard_error for fit in reference_fits]
            ),
        }
        if bootstrap is not None:
            off_reference["bootstrap"] = {
                state: bootstrap[f"{state}/off"][target] for state in _STATES
            }
        data["off_reference"] = off_reference
    if plot:
        figure.show()
    return Result(data=data, figure=figure)
