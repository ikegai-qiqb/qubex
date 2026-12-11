"""Calibrate a two-tone f0g1 reset on a configured QuEL-3 experiment."""

from __future__ import annotations

import math
import os
import stat
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import cast

import numpy as np
import plotly.graph_objects as go
import yaml
from numpy.typing import ArrayLike, NDArray
from qxpulse.waveform import floor_to_sampling_period

from qubex.contrib.experiment._reset_support import (
    _grid_duration,
    _prepare_reset_targets,
    _validate_instrument,
)
from qubex.contrib.experiment.gef_population_estimation import (
    _DEFAULT_CALIBRATION_N_SHOTS,
    GefPopulationCalibration,
    GefPopulationFit,
    _resolve_shot_count,
    _resolve_shot_interval,
    _validate_calibration,
    measure_gef_populations,
)
from qubex.experiment import Experiment
from qubex.experiment.models.result import Result

from ._calibration_analysis import (
    _decay_time,
    _gaussian_center,
    _join_sweeps,
    _peak_index,
    _quadratic_center,
    _Sweep,
    _sweep_figures,
    _UnresolvedCalibration,
)
from .pulses import (
    _append_reset,
    _build_drive_block,
    _configured_backend,
    _preparations,
    _read_reset_file,
    _reset_path,
    _ResetFile,
    _ResetParameters,
    _ResetTone,
    _validate_diagnostic_carriers,
)

_F0G1_COARSE_OFFSETS = tuple(x / 1000 for x in range(-60, 61, 6))
_F0G1_FINE_OFFSETS = tuple(x / 1000 for x in range(-10, 11))
_EF_COARSE_OFFSETS = tuple(x / 1000 for x in range(-60, 13, 4))
_EF_FINE_OFFSETS = tuple(x / 4000 for x in range(-16, 17))
_EF_REFINEMENT_OFFSETS = (-0.000375, -0.000125, 0.000125, 0.000375)
_DECAY_FACTORS = (0, 0.25, 0.5, 1, 2, 4)
_DEFAULT_N_SHOTS = 2048
_RESET_FILE_LOCK = Lock()


@dataclass(frozen=True)
class F0G1DriveCalibration:
    """Keep the single-tone measurements and settings needed to resume at ef."""

    system_id: str
    target: str
    amplitude: float
    frequency_ghz: float | None
    tau_fg_ns: float | None
    ramp_duration_ns: float
    wait_duration_ns: float
    calibration: Mapping[str, GefPopulationCalibration] | None
    sweeps: dict[str, _Sweep]
    figures: dict[str, go.Figure]
    failed_stage: str | None = None
    message: str | None = None

    @property
    def success(self) -> bool:
        """Report whether both the frequency and time constant were resolved."""
        return self.frequency_ghz is not None and self.tau_fg_ns is not None


def _positive(name: str, value: float) -> float:
    """Validate one physical or sweep parameter that must be positive."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return resolved


def _grid(name: str, values: ArrayLike, minimum_size: int = 3) -> NDArray[np.float64]:
    """Require finite, strictly increasing sweep coordinates."""
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size < minimum_size:
        raise ValueError(f"{name} must contain at least {minimum_size} coordinates.")
    if any(isinstance(value, bool) or not isinstance(value, Real) for value in raw):
        raise TypeError(f"{name} must contain real numbers.")
    grid = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must be finite and strictly increasing.")
    return grid


def _ceil_duration(duration: float, period: float) -> float:
    """Round a derived duration upward, preserving values already on the grid."""
    samples = duration / period
    nearest = round(samples)
    if math.isclose(samples, nearest, rel_tol=0, abs_tol=1e-8):
        return nearest * period
    return math.ceil(samples) * period


class _CalibrationRun:
    """Build, acquire and retain sweeps that share one GEF calibration."""

    def __init__(
        self,
        exp: Experiment,
        target: str,
        *,
        ramp_duration_ns: float,
        wait_duration_ns: float,
        calibration: Mapping[str, GefPopulationCalibration] | None,
        n_shots: int,
        calibration_n_shots: int,
        shot_interval: float | None,
        enable_tqdm: bool,
    ) -> None:
        self.exp = exp
        self.target = target
        self.backend = _configured_backend(exp, target)
        self.period = exp.ctx.measurement.sampling_period
        self.ramp = _grid_duration(
            "ramp_duration_ns",
            _positive("ramp_duration_ns", ramp_duration_ns),
            self.period,
        )
        if isinstance(wait_duration_ns, bool) or not isinstance(wait_duration_ns, Real):
            raise TypeError("wait_duration_ns must be a real number.")
        self.wait = _grid_duration("wait_duration_ns", wait_duration_ns, self.period)
        if self.ramp == 0 or wait_duration_ns < 0:
            raise ValueError("A reset requires a positive ramp and nonnegative wait.")
        if calibration is not None:
            _validate_calibration([target], calibration)
        self.calibration = calibration
        self.n_shots = _resolve_shot_count(
            n_shots, name="n_shots", default=_DEFAULT_N_SHOTS
        )
        self.calibration_n_shots = None
        if calibration is None:
            self.calibration_n_shots = _resolve_shot_count(
                calibration_n_shots,
                name="calibration_n_shots",
                default=_DEFAULT_CALIBRATION_N_SHOTS,
            )
        self.shot_interval = _resolve_shot_interval(exp, shot_interval)
        self.enable_tqdm = enable_tqdm
        self.preparations = _preparations(exp, target)
        self.sweeps: dict[str, _Sweep] = {}
        self.stage = ""

    def duration(self, value: float) -> float:
        """Make room for both ramps and align a derived duration to the backend grid."""
        return _ceil_duration(max(2 * self.ramp, value), self.period)

    def frequency_sweep(
        self,
        stage: str,
        state: str,
        fixed: tuple[_ResetTone, ...],
        swept: _ResetTone,
        frequencies: NDArray[np.float64],
        duration: float,
    ) -> _Sweep:
        """Sweep the last tone in baseband while keeping its carrier fixed."""
        sweep = self.measure(
            stage,
            state,
            frequencies,
            "Frequency (GHz)",
            [
                (
                    duration,
                    (*fixed, replace(swept, detuning_ghz=float(f - swept.carrier_ghz))),
                )
                for f in frequencies
            ],
        )
        sweep.drive_duration_ns = duration
        return sweep

    def measure(
        self,
        stage: str,
        state: str,
        coordinates: NDArray[np.float64],
        axis: str,
        points: Sequence[tuple[float, tuple[_ResetTone, ...]]],
    ) -> _Sweep:
        """Validate sweep frequencies before acquiring one batch of prepared shots."""
        self.stage = stage
        try:
            self._validate_sweep_band(points)
        except ValueError as exc:
            if stage in ("f0g1_fine", "ef_fine", "ef_refinement"):
                raise _UnresolvedCalibration(f"{stage}: {exc}") from exc
            raise

        schedules = {
            str(index): _append_reset(
                self.preparations[state],
                _build_drive_block(
                    tones,
                    drive=duration,
                    ramp=self.ramp,
                    wait=self.wait,
                    sampling_period=self.period,
                ),
            )
            for index, (duration, tones) in enumerate(points)
        }
        with self.exp.use_reset("off"):
            result = measure_gef_populations(
                self.exp,
                targets=[self.target],
                sequences=schedules,
                calibration=self.calibration,
                n_shots=self.n_shots,
                calibration_n_shots=self.calibration_n_shots,
                shot_interval=self.shot_interval,
                n_bootstrap=0,
                enable_tqdm=self.enable_tqdm,
                progress_label=stage.replace("_", " "),
            )
        self.calibration = cast(
            Mapping[str, GefPopulationCalibration], result.data["calibration"]
        )
        fits = cast(Mapping[str, Mapping[str, GefPopulationFit]], result.data["fits"])
        selected = [fits[name][self.target] for name in schedules]
        sweep = _Sweep(
            coordinates,
            np.stack([fit.population for fit in selected]),
            np.stack([fit.population_standard_error for fit in selected]),
            axis,
        )
        self.sweeps[stage] = sweep
        return sweep

    def _validate_sweep_band(
        self, points: Sequence[tuple[float, tuple[_ResetTone, ...]]]
    ) -> None:
        """Check RF frequencies and baseband offsets against the deployed instruments."""
        carriers = {tone.label: tone.carrier_ghz for tone in points[0][1]}
        instruments = _prepare_reset_targets(
            self.exp, self.backend, self.target, carriers
        )
        instrument_periods = self.backend.instrument_sampling_periods_fs
        periods = {
            label: max(self.period, instrument_periods.get(label, 0) * 1e-6)
            for label in instruments
        }
        for _, tones in points:
            for tone in tones:
                spec = instruments[tone.label]
                _validate_instrument(
                    spec, spec.port_id, tone.carrier_ghz + tone.detuning_ghz
                )
                if abs(tone.detuning_ghz) >= 0.5 / periods[tone.label]:
                    raise ValueError(
                        f"{tone.label!r} sweep exceeds the sampled baseband."
                    )


def _find_f0g1_frequency(
    run: _CalibrationRun,
    tone: _ResetTone,
    coarse_offsets: NDArray[np.float64],
    fine_offsets: NDArray[np.float64],
    coarse_duration: float,
    target_population: float,
    duration_bounds: tuple[float, float],
) -> tuple[float, float]:
    """Resolve the single-tone frequency with a contrast-adjusted fine sweep."""
    coarse = run.frequency_sweep(
        "f0g1_coarse", "f", (), tone, tone.carrier_ghz + coarse_offsets, coarse_duration
    )
    peak = _peak_index(coarse, 0, "f0g1_coarse")
    ground = float(coarse.populations[peak, 0])
    # Clip the population only for evaluating the logarithm at 0 or 1.
    epsilon = np.finfo(float).eps
    estimate = (
        coarse_duration
        * math.log1p(-target_population)
        / math.log1p(-float(np.clip(ground, epsilon, 1 - epsilon)))
    )
    duration = run.duration(float(np.clip(estimate, *duration_bounds)))
    fine = run.frequency_sweep(
        "f0g1_fine", "f", (), tone, coarse.x[peak] + fine_offsets, duration
    )
    return _quadratic_center(fine, _peak_index(fine, 0, "f0g1_fine")), duration


def _measure_f0g1_decay(
    run: _CalibrationRun,
    tone: _ResetTone,
    duration: float,
    factors: NDArray[np.float64],
) -> float:
    """Resolve the population time constant at the selected f0g1 frequency."""
    durations = np.unique(
        [run.duration(duration * scale) if scale else 0.0 for scale in factors]
    )
    if durations.size < 4:
        raise _UnresolvedCalibration(
            "f0g1_decay: too few distinct durations on the sample grid."
        )
    return _decay_time(
        run.measure(
            "f0g1_decay",
            "f",
            durations,
            "Drive duration (ns)",
            [(float(time), (tone,)) for time in durations],
        )
    )


def calibrate_f0g1_drive(
    exp: Experiment,
    target: str,
    *,
    f0g1_amplitude: float = 0.95,
    reset_resonator_frequency_ghz: float | None = None,
    ramp_duration_ns: float = 16,
    wait_duration_ns: float = 256,
    f0g1_coarse_offsets_ghz: ArrayLike = _F0G1_COARSE_OFFSETS,
    f0g1_coarse_duration_ns: float = 512,
    f0g1_fine_offsets_ghz: ArrayLike = _F0G1_FINE_OFFSETS,
    f0g1_fine_target_population: float = 0.5,
    f0g1_fine_duration_bounds_ns: tuple[float, float] = (128, 2048),
    f0g1_decay_duration_factors: ArrayLike = _DECAY_FACTORS,
    calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> F0G1DriveCalibration:
    """
    Calibrate the f0g1-only frequency and decay in a configured QuEL-3 session.

    Parameters
    ----------
    exp, target : Experiment, str
        Connected and configured experiment and active qubit label.
    f0g1_amplitude : float
        Normalized drive amplitude between zero and one.
    reset_resonator_frequency_ghz : float | None
        Frequency subtracted from GE + EF to seed the sweep. Defaults to the
        configured readout frequency.
    ramp_duration_ns, wait_duration_ns : float
        Time of each ramp and the post-drive wait in ns.
    f0g1_coarse_offsets_ghz, f0g1_fine_offsets_ghz : array_like
        Offsets relative to the seed and to the coarse peak, respectively.
    f0g1_coarse_duration_ns : float
        Coarse pulse duration including the ramps.
    f0g1_fine_target_population, f0g1_fine_duration_bounds_ns : float, tuple
        Desired ground population and allowed interval for fine pulse duration.
    f0g1_decay_duration_factors : array_like
        Multipliers of the fine duration. Zero gives a drive-off point with
        the same post-drive wait.
    calibration : Mapping | None
        Optional reusable GEF calibration keyed by qubit.
    n_shots, calibration_n_shots : int
        Shots per GEF measurement and calibration configuration, respectively.
    shot_interval : float | None
        Shot interval in ns. Defaults to the configured measurement interval.
    enable_tqdm, plot : bool
        Control acquisition progress and figure display.

    Returns
    -------
    F0G1DriveCalibration
        Single-tone settings, decay time in ns, and all acquired sweeps and figures.
        An unresolved stage includes its reason and any measured data.

    Notes
    -----
    May deploy a reset-tone alias and acquire a GEF calibration. Acquires
    shots with automatic reset temporarily off. Temporary frequency overrides
    on the calibrated GE, EF, or readout channels raise an error.
    """
    amplitude = _positive("f0g1_amplitude", f0g1_amplitude)
    if amplitude >= 1:
        raise ValueError("f0g1_amplitude must leave room for the ef reset tone.")
    if _positive("f0g1_fine_target_population", f0g1_fine_target_population) >= 1:
        raise ValueError("f0g1_fine_target_population must be between zero and one.")
    coarse_offsets = _grid("f0g1_coarse_offsets_ghz", f0g1_coarse_offsets_ghz)
    fine_offsets = _grid("f0g1_fine_offsets_ghz", f0g1_fine_offsets_ghz, 5)
    bounds = _grid("f0g1_fine_duration_bounds_ns", f0g1_fine_duration_bounds_ns, 2)
    factors = _grid("f0g1_decay_duration_factors", f0g1_decay_duration_factors, 4)
    if bounds.size != 2 or bounds[0] <= 0 or factors[0] < 0:
        raise ValueError(
            "Fine duration bounds must be positive and decay factors nonnegative."
        )

    _validate_diagnostic_carriers(exp, [target])
    run = _CalibrationRun(
        exp,
        target,
        ramp_duration_ns=ramp_duration_ns,
        wait_duration_ns=wait_duration_ns,
        calibration=calibration,
        n_shots=n_shots,
        calibration_n_shots=calibration_n_shots,
        shot_interval=shot_interval,
        enable_tqdm=enable_tqdm,
    )
    coarse_duration = _grid_duration(
        "f0g1_coarse_duration_ns",
        _positive("f0g1_coarse_duration_ns", f0g1_coarse_duration_ns),
        run.period,
    )
    if coarse_duration < 2 * run.ramp:
        raise ValueError("f0g1_coarse_duration_ns must allow for both ramps.")
    fine_bounds = (
        run.duration(float(bounds[0])),
        _grid_duration(
            "fine duration upper bound",
            floor_to_sampling_period(float(bounds[1]), run.period),
            run.period,
        ),
    )
    if fine_bounds[0] > fine_bounds[1]:
        raise ValueError(
            "Fine duration bounds must include a sample grid point allowing both ramps."
        )
    ge = exp.targets[exp.ctx.resolve_ge_label(target)].frequency
    ef = exp.targets[exp.ctx.resolve_ef_label(target)].frequency
    resonator = reset_resonator_frequency_ghz
    if resonator is None:
        resonator = exp.targets[exp.ctx.resolve_read_label(target)].frequency
    seed = _positive(
        "f0g1 seed frequency",
        _positive("ge frequency", ge)
        + _positive("ef frequency", ef)
        - _positive("reset_resonator_frequency_ghz", resonator),
    )
    tone = _ResetTone(f"{target}-f0g1", seed, amplitude)
    frequency = tau = None
    failed_stage = message = None
    try:
        frequency, duration = _find_f0g1_frequency(
            run,
            tone,
            coarse_offsets,
            fine_offsets,
            coarse_duration,
            f0g1_fine_target_population,
            fine_bounds,
        )
        run.stage = "f0g1_decay"
        tau = _measure_f0g1_decay(
            run, replace(tone, carrier_ghz=frequency), duration, factors
        )
    except _UnresolvedCalibration as exc:
        failed_stage, message = run.stage, str(exc)

    figures = _sweep_figures(run.sweeps)
    if plot:
        for figure in figures.values():
            figure.show()
    return F0G1DriveCalibration(
        exp.config_loader.system_id,
        target,
        amplitude,
        frequency,
        tau,
        run.ramp,
        run.wait,
        run.calibration,
        run.sweeps,
        figures,
        failed_stage,
        message,
    )


def _calibrate_ef_tone(
    run: _CalibrationRun,
    f0g1: _ResetTone,
    ef: _ResetTone,
    amplitudes: dict[str, float],
    coarse_offsets: NDArray[np.float64],
    fine_offsets: NDArray[np.float64],
    refinement_offsets: NDArray[np.float64],
    coarse_duration: float,
    fine_duration: float,
) -> float:
    """Find ef with a coarse probe followed by the production two-tone pulse."""
    coarse = run.frequency_sweep(
        "ef_coarse",
        "e",
        (f0g1,),
        replace(ef, amplitude=amplitudes["coarse_applied"]),
        ef.carrier_ghz + coarse_offsets,
        coarse_duration,
    )
    candidate = coarse.x[_peak_index(coarse, 1, "ef_coarse", dip=True)]
    fine = run.frequency_sweep(
        "ef_fine", "e", (f0g1,), ef, candidate + fine_offsets, fine_duration
    )
    peak = _peak_index(fine, 0, "ef_fine")
    extra = fine.x[peak] + refinement_offsets
    extra = extra[(extra > fine.x[0]) & (extra < fine.x[-1])]
    extra = extra[
        ~np.any(np.isclose(extra[:, None], fine.x, atol=1e-12, rtol=0), axis=1)
    ]
    if extra.size:
        added = run.frequency_sweep(
            "ef_refinement", "e", (f0g1,), ef, extra, fine_duration
        )
        fine = run.sweeps["ef_fine"] = _join_sweeps(fine, added)
    return _gaussian_center(fine, _peak_index(fine, 0, "ef_fine"))


def _load_or_create_reset_file(destination: Path, system_id: str) -> _ResetFile:
    """Allow a new output file while validating the identity of existing data."""
    try:
        return _read_reset_file(destination, system_id)
    except FileNotFoundError:
        return _ResetFile(schema_version=1, system_id=system_id, data={})


def _save_reset_calibration(
    destination: Path, system_id: str, target: str, parameters: _ResetParameters
) -> None:
    """Merge one qubit and publish the validated YAML with atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with _RESET_FILE_LOCK, ExitStack() as scope:
        if os.name == "posix":
            import fcntl

            # Serialize read/merge/replace across processes without a lock file.
            directory = os.open(destination.parent, os.O_RDONLY)
            scope.callback(os.close, directory)
            fcntl.flock(directory, fcntl.LOCK_EX)
        document = _load_or_create_reset_file(destination, system_id)
        document.data[target] = parameters
        try:
            mode = stat.S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            mode = None
        temporary = None
        try:
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent, delete=False
            ) as stream:
                temporary = Path(stream.name)
                yaml.safe_dump(document.model_dump(), stream, sort_keys=False)
            if mode is not None:
                temporary.chmod(mode)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def calibrate_f0g1_reset(
    exp: Experiment,
    target: str,
    *,
    path: Path | str | None = None,
    f0g1_calibration: F0G1DriveCalibration | None = None,
    f0g1_amplitude: float = 0.95,
    reset_resonator_frequency_ghz: float | None = None,
    drive_duration_factor: float = 20.0,
    ramp_duration_ns: float = 16,
    wait_duration_ns: float = 256,
    f0g1_coarse_offsets_ghz: ArrayLike = _F0G1_COARSE_OFFSETS,
    f0g1_coarse_duration_ns: float = 512,
    f0g1_fine_offsets_ghz: ArrayLike = _F0G1_FINE_OFFSETS,
    f0g1_fine_target_population: float = 0.5,
    f0g1_fine_duration_bounds_ns: tuple[float, float] = (128, 2048),
    f0g1_decay_duration_factors: ArrayLike = _DECAY_FACTORS,
    ef_reset_rabi_scale: float = 1.0,
    ef_coarse_rabi_frequency_ghz: float = 0.004,
    ef_coarse_offsets_ghz: ArrayLike = _EF_COARSE_OFFSETS,
    ef_coarse_duration_factor: float = 5.0,
    ef_fine_offsets_ghz: ArrayLike = _EF_FINE_OFFSETS,
    ef_fine_duration_factor: float = 5.0,
    ef_refinement_offsets_ghz: ArrayLike = _EF_REFINEMENT_OFFSETS,
    calibration: Mapping[str, GefPopulationCalibration] | None = None,
    n_shots: int = _DEFAULT_N_SHOTS,
    calibration_n_shots: int = _DEFAULT_CALIBRATION_N_SHOTS,
    shot_interval: float | None = None,
    enable_tqdm: bool = True,
    plot: bool = True,
) -> Result:
    """
    Calibrate a two-tone reset and save the settings after both stages succeed.

    Parameters
    ----------
    exp, target : Experiment, str
        Connected and configured experiment and active qubit label.
    path : Path | str | None
        Output file. Defaults to `.calibration/<system_id>/f0g1_reset.yaml`.
    f0g1_calibration : F0G1DriveCalibration | None
        Resume at ef using a successful single-tone result, including its
        ramp, wait and GEF calibration.
    drive_duration_factor : float
        Saved drive duration in units of the fitted single-tone decay time.
    ef_reset_rabi_scale : float
        Multiplier of `1 / (4 * pi * tau_fg_ns)` for the production ef Rabi frequency.
    ef_coarse_rabi_frequency_ghz : float
        Rabi frequency used to calculate the coarse probe amplitude.
    ef_coarse_offsets_ghz, ef_fine_offsets_ghz, ef_refinement_offsets_ghz : array_like
        Offsets from the configured EF carrier, coarse peak and fine peak,
        respectively. An empty refinement grid skips additional points.
    ef_coarse_duration_factor, ef_fine_duration_factor : float
        Coarse and fine pulse lengths in units of the single-tone decay time.
    calibration : Mapping | None
        Optional GEF calibration for acquisition, including after resuming at ef.
    plot : bool
        Whether to display the generated figures.

    Returns
    -------
    Result
        Measured sweeps, figures, success status, and `data["f0g1_calibration"]`
        for resuming after an unresolved ef peak. A successful result includes
        the saved parameters and output path.

    Notes
    -----
    Single-tone and acquisition options follow `calibrate_f0g1_drive()`.
    May deploy reset-tone aliases. Limits both ef amplitudes to the remaining
    port budget and merges the target entry into the YAML on success.
    """
    _configured_backend(exp, target)
    _validate_diagnostic_carriers(exp, [target])
    system_id = exp.config_loader.system_id
    destination = _reset_path(exp, path).resolve()
    _load_or_create_reset_file(destination, system_id)
    drive_factor = _positive("drive_duration_factor", drive_duration_factor)
    rabi_scale = _positive("ef_reset_rabi_scale", ef_reset_rabi_scale)
    coarse_rate = _positive(
        "ef_coarse_rabi_frequency_ghz", ef_coarse_rabi_frequency_ghz
    )
    coarse_factor = _positive("ef_coarse_duration_factor", ef_coarse_duration_factor)
    fine_factor = _positive("ef_fine_duration_factor", ef_fine_duration_factor)
    coarse_offsets = _grid("ef_coarse_offsets_ghz", ef_coarse_offsets_ghz)
    fine_offsets = _grid("ef_fine_offsets_ghz", ef_fine_offsets_ghz, 5)
    refinement_offsets = _grid(
        "ef_refinement_offsets_ghz", ef_refinement_offsets_ghz, 0
    )
    ef_label = exp.ctx.resolve_ef_label(target)
    ef_carrier = _positive("ef frequency", exp.targets[ef_label].frequency)
    amplitude_per_ghz = _positive(
        "ef Rabi amplitude conversion", exp.calc_control_amplitude(ef_label, 1.0)
    )

    drive = f0g1_calibration
    if drive is None:
        drive = calibrate_f0g1_drive(
            exp,
            target,
            f0g1_amplitude=f0g1_amplitude,
            reset_resonator_frequency_ghz=reset_resonator_frequency_ghz,
            ramp_duration_ns=ramp_duration_ns,
            wait_duration_ns=wait_duration_ns,
            f0g1_coarse_offsets_ghz=f0g1_coarse_offsets_ghz,
            f0g1_coarse_duration_ns=f0g1_coarse_duration_ns,
            f0g1_fine_offsets_ghz=f0g1_fine_offsets_ghz,
            f0g1_fine_target_population=f0g1_fine_target_population,
            f0g1_fine_duration_bounds_ns=f0g1_fine_duration_bounds_ns,
            f0g1_decay_duration_factors=f0g1_decay_duration_factors,
            calibration=calibration,
            n_shots=n_shots,
            calibration_n_shots=calibration_n_shots,
            shot_interval=shot_interval,
            enable_tqdm=enable_tqdm,
            plot=False,
        )
        calibration = drive.calibration
    elif (drive.system_id, drive.target) != (system_id, target) or not drive.success:
        raise ValueError(
            "f0g1_calibration must be successful and match the system and target."
        )

    data: dict[str, object] = {"target": target, "f0g1_calibration": drive}
    figures = dict(drive.figures)
    failed_stage, message = drive.failed_stage, drive.message
    if drive.frequency_ghz is not None and drive.tau_fg_ns is not None:
        run = _CalibrationRun(
            exp,
            target,
            ramp_duration_ns=drive.ramp_duration_ns,
            wait_duration_ns=drive.wait_duration_ns,
            calibration=drive.calibration if calibration is None else calibration,
            n_shots=n_shots,
            calibration_n_shots=calibration_n_shots,
            shot_interval=shot_interval,
            enable_tqdm=enable_tqdm,
        )
        budget = 1 - _positive("calibrated f0g1 amplitude", drive.amplitude)
        if budget <= 0:
            raise ValueError(
                "Calibrated f0g1 amplitude must leave room for the ef reset tone."
            )
        _positive("calibrated f0g1 frequency", drive.frequency_ghz)
        tau = _positive("tau_fg_ns", drive.tau_fg_ns)
        coarse_requested = coarse_rate * amplitude_per_ghz
        reset_requested = rabi_scale / (4 * math.pi * tau) * amplitude_per_ghz
        amplitudes = {
            "coarse_requested": coarse_requested,
            "coarse_applied": min(coarse_requested, budget),
            "reset_requested": reset_requested,
            "reset_applied": min(reset_requested, budget),
        }
        data["ef_amplitudes"] = amplitudes
        try:
            ef_frequency = _calibrate_ef_tone(
                run,
                _ResetTone(f"{target}-f0g1", drive.frequency_ghz, drive.amplitude),
                _ResetTone(
                    f"{target}-ef-reset", ef_carrier, amplitudes["reset_applied"]
                ),
                amplitudes,
                coarse_offsets,
                fine_offsets,
                refinement_offsets,
                run.duration(coarse_factor * tau),
                run.duration(fine_factor * tau),
            )
        except _UnresolvedCalibration as exc:
            failed_stage = "ef_fine" if run.stage == "ef_refinement" else run.stage
            message = str(exc)
        else:
            parameters = _ResetParameters(
                f0g1_amplitude=drive.amplitude,
                f0g1_frequency_ghz=drive.frequency_ghz,
                ef_reset_amplitude=amplitudes["reset_applied"],
                ef_reset_frequency_ghz=ef_frequency,
                drive_duration_ns=run.duration(drive_factor * tau),
                ramp_duration_ns=run.ramp,
                wait_duration_ns=run.wait,
                calibrated_at=datetime.now(timezone.utc).isoformat(),
            )
            _save_reset_calibration(destination, system_id, target, parameters)
            data.update(path=destination, reset_parameters=parameters.model_dump())
        data["ef_sweeps"] = run.sweeps
        figures.update(_sweep_figures(run.sweeps))

    if plot:
        for figure in figures.values():
            figure.show()
    data.update(
        success=failed_stage is None, failed_stage=failed_stage, message=message
    )
    primary = figures.get("ef_frequency") or next(iter(figures.values()), None)
    return Result(data=data, figure=primary, figures=figures)
