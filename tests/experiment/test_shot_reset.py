"""Tests for optional reset blocks in async Experiment measurements."""

import asyncio
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pytest
import tunits.units as units
from qxpulse import Arbitrary, Blank, PulseSchedule, Waveform

from qubex.experiment import Experiment
from qubex.experiment.services.measurement_service import MeasurementService
from qubex.measurement import Measurement
from qubex.measurement.measurement_constraint_profile import (
    MeasurementConstraintProfile,
)
from qubex.measurement.measurement_schedule_builder import MeasurementScheduleBuilder
from qubex.measurement.services.measurement_execution_service import (
    MeasurementExecutionService,
)


@pytest.fixture
def experiment(monkeypatch):
    """Use the real facade, service, and builder with fake acquisition."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    targets = {
        label: SimpleNamespace(
            is_pump=label == "MUX00",
            is_read=label.startswith("R"),
            is_2q=False,
            frequency=4.1,
        )
        for label in ("Q00", "Q01", "RQ00", "RQ01", "Q01-ef", "MUX00")
    }
    builder = MeasurementScheduleBuilder(
        control_params=cast(
            Any, SimpleNamespace(readout_amplitude={}, get_pump_amplitude=lambda _: 0.1)
        ),
        pulse_factory=cast(
            Any,
            SimpleNamespace(
                readout_pulse=lambda **_: Arbitrary([0.1]),
                pump_pulse=lambda *, duration, **_: Blank(duration),
            ),
        ),
        targets=cast(Any, targets),
        mux_dict={"Q00": cast(Any, SimpleNamespace(label="MUX00", index=0))},
        constraint_profile=MeasurementConstraintProfile.quel3(2.0),
    )

    async def run_measurement(*, schedule, config):
        return schedule, config

    async def run_sweep_measurement(schedule, *, sweep_values, config, on_point):
        return [(schedule(value), config) for value in sweep_values]

    async def run_ndsweep_measurement(schedule, *, sweep_points, sweep_axes, config):
        return [
            (schedule(dict(zip(sweep_points, values, strict=True))), config)
            for values in product(*sweep_points.values())
        ]

    measurement = object.__new__(Measurement)
    measurement.__dict__["_execution_service"] = object.__new__(
        MeasurementExecutionService
    )
    monkeypatch.setattr(
        MeasurementExecutionService, "schedule_builder", property(lambda _: builder)
    )
    monkeypatch.setattr(measurement, "create_measurement_config", dict)
    monkeypatch.setattr(measurement, "run_measurement", run_measurement)
    monkeypatch.setattr(measurement, "run_sweep_measurement", run_sweep_measurement)
    monkeypatch.setattr(measurement, "run_ndsweep_measurement", run_ndsweep_measurement)
    context = SimpleNamespace(
        measurement=measurement,
        modified_frequencies=lambda _: nullcontext(),
        experiment_system=object(),
        qubit_labels=["Q00", "Q01"],
        reset_schedules={},
        targets=targets,
        resolve_qubit_label=lambda label: label.removeprefix("R").split("-")[0],
    )
    pulse_service = SimpleNamespace(
        readout_duration=2.0, readout_pre_margin=0.0, readout_post_margin=0.0
    )
    service = MeasurementService(
        experiment_context=cast(Any, context), pulse_service=cast(Any, pulse_service)
    )
    exp = object.__new__(Experiment)
    exp.__dict__["_measurement_service"] = service
    return exp


def _body(value: float = 0.3) -> PulseSchedule:
    """Create a shot body on Q00."""
    body = PulseSchedule()
    body.add("Q00", Arbitrary([value]))
    return body


@pytest.fixture
def reset_schedule():
    """Create a reset drive with a wait and a blank on the body label."""
    reset = PulseSchedule()
    reset.add("Q01-ef", Arbitrary([0.2]))
    reset.add("Q01-ef", Blank(2.0))
    reset.add("Q00", Blank(4.0))
    return reset


@pytest.mark.parametrize("entrypoint", ["single", "sweep", "nd_sweep"])
def test_reset_prefix_applies_once_and_preserves_readout(
    experiment, reset_schedule, entrypoint
):
    """Each shot inserts the registered reset once, with the original captures and interval."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    reset_schedule.set_frequency("Q01-ef", 4.2)

    match entrypoint:
        case "single":
            results = [
                asyncio.run(
                    experiment.run_measurement(
                        _body(), reset="required", shot_interval=20
                    )
                )
            ]
        case "sweep":
            results = asyncio.run(
                experiment.run_sweep_measurement(
                    _body, sweep_values=[0.3, 0.3], reset="auto", shot_interval=20
                )
            )
        case _:
            results = asyncio.run(
                experiment.run_ndsweep_measurement(
                    lambda point: _body(float(point["value"])),
                    sweep_points={"value": [0.3, 0.3], "index": [0, 1]},
                    reset="required",
                    shot_interval=20,
                )
            )

    assert len(results) == {"single": 1, "sweep": 2, "nd_sweep": 4}[entrypoint]
    for schedule, config in results:
        assert schedule.pulse_schedule.get_sampled_sequence("Q00") == pytest.approx(
            [0, 0, 0.3, 0]
        )
        assert schedule.pulse_schedule.get_sampled_sequence("Q01-ef") == pytest.approx(
            [0.2, 0, 0, 0]
        )
        assert schedule.pulse_schedule.get_frequency("Q01-ef") == 4.1
        [capture] = schedule.capture_schedule.captures
        assert capture.channels == ["RQ00"]
        assert capture.start_time == pytest.approx(6.0)
        assert config["shot_interval"] == 20


def test_auto_skips_missing_reset_and_off_skips_registered_reset(
    experiment, reset_schedule
):
    """Missing registrations and the default off policy leave the shot unchanged."""
    without, _ = asyncio.run(experiment.run_measurement(_body(), reset="auto"))
    experiment.register_reset_schedule("Q00", reset_schedule)
    off, _ = asyncio.run(experiment.run_measurement(_body()))

    assert off.pulse_schedule.labels == without.pulse_schedule.labels == ["Q00", "RQ00"]
    assert off.capture_schedule == without.capture_schedule


def test_required_reset_rejects_missing_registration(experiment):
    """Required mode reports which qubit needs a registration."""
    with pytest.raises(ValueError, match="Q00"):
        asyncio.run(experiment.run_measurement(_body(), reset="required"))


def test_empty_sweep_rejects_invalid_reset_policy(experiment):
    """Reset policy is checked even when the sweep callback is never called."""
    with pytest.raises(ValueError, match="reset must be"):
        asyncio.run(
            experiment.run_sweep_measurement(
                _body, sweep_values=[], reset=cast(Any, "invalid")
            )
        )


def test_reset_rejects_registrations_from_a_replaced_system(experiment, reset_schedule):
    """A different Experiment can replace the shared system configuration."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    experiment.measurement_service.ctx.experiment_system = object()

    with pytest.raises(ValueError, match="Q00"):
        asyncio.run(experiment.run_measurement(_body(), reset="required"))


def test_reset_invalidates_registration_when_a_target_is_replaced(
    experiment, reset_schedule
):
    """Re-registering a reset channel invalidates the calibration using it."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    targets = experiment.measurement_service.ctx.targets
    targets["Q01-ef"] = targets["Q01"]

    with pytest.raises(ValueError, match="Q00"):
        asyncio.run(experiment.run_measurement(_body(), reset="required"))


def test_reset_rejects_prebuilt_schedule(experiment):
    """Explicit reset on a completed pulse and capture schedule raises."""
    schedule, _ = asyncio.run(experiment.run_measurement(_body()))
    with pytest.raises(ValueError, match="MeasurementSchedule"):
        asyncio.run(experiment.run_measurement(schedule, reset="auto"))


def test_reset_rejects_multi_qubit_body(experiment, reset_schedule):
    """Single-qubit reset does not silently initialize only part of a multi-qubit shot."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    body = _body()
    body.add("Q01", Arbitrary([0.2]))

    with pytest.raises(ValueError, match="single-qubit"):
        asyncio.run(experiment.run_measurement(body, reset="auto"))


def test_reset_rejects_an_override_of_its_carrier(experiment, reset_schedule):
    """An explicit frequency override cannot detune the registered reset drive."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    with pytest.raises(ValueError, match="Q01-ef"):
        asyncio.run(
            experiment.run_measurement(
                _body(), reset="required", frequencies={"Q01-ef": 4.2}
            )
        )

    run, _ = asyncio.run(
        experiment.run_measurement(_body(), reset="required", frequencies={"Q00": 4.2})
    )
    assert run.pulse_schedule.get_frequency("Q00") == 4.2


def test_reset_accepts_its_carrier_in_mhz(experiment, reset_schedule):
    """Unit conversion roundoff does not create a carrier conflict."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    run, _ = asyncio.run(
        experiment.run_measurement(
            _body(), reset="required", frequencies={"Q01-ef": 4100 * units.MHz}
        )
    )
    assert run.pulse_schedule.get_frequency("Q01-ef") == pytest.approx(4.1, abs=1e-12)


def test_reset_rejects_sharing_a_channel_with_an_automatic_pump(experiment):
    """A reset drive cannot displace the automatic pump waveform on the same label."""
    reset = PulseSchedule()
    reset.add("MUX00", Arbitrary([0.2]))
    experiment.register_reset_schedule("Q00", reset)

    with pytest.raises(ValueError, match=r"MUX00.*amplification"):
        asyncio.run(
            experiment.run_measurement(
                _body(), reset="required", readout_amplification=True
            )
        )


def test_reset_shifts_explicit_capture_without_adding_readout(
    experiment, reset_schedule
):
    """An explicit readout in the shot body moves by the reset duration."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    body = PulseSchedule()
    body.add("RQ00", Arbitrary([0.3]))

    run, _ = asyncio.run(
        experiment.run_measurement(body, reset="required", final_measurement=False)
    )

    [capture] = run.capture_schedule.captures
    assert capture.channels == ["RQ00"]
    assert capture.start_time == pytest.approx(4.0)


def test_register_rejects_readout_in_reset_block(experiment):
    """Reset drives must use a generator label that does not trigger capture."""
    reset = PulseSchedule()
    reset.add("RQ00", Arbitrary([0.2]))
    with pytest.raises(ValueError, match=r"readout.*RQ00"):
        experiment.register_reset_schedule("Q00", reset)
