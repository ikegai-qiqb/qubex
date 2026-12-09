"""Tests for optional reset blocks in Experiment measurements."""

import asyncio
from contextlib import contextmanager, nullcontext
from itertools import product
from types import SimpleNamespace
from typing import Any, cast

import pytest
import tunits.units as units
from qxpulse import Arbitrary, Blank, PulseSchedule, Waveform

from qubex.analysis import FitResult, FitStatus, fitting
from qubex.experiment import Experiment
from qubex.experiment.experiment_context import ExperimentContext
from qubex.experiment.services.characterization_service import CharacterizationService
from qubex.experiment.services.measurement_service import MeasurementService
from qubex.measurement import Measurement, MeasurementSchedule
from qubex.measurement.measurement_constraint_profile import (
    MeasurementConstraintProfile,
)
from qubex.measurement.measurement_result_converter import MeasurementResultConverter
from qubex.measurement.measurement_schedule_builder import MeasurementScheduleBuilder
from qubex.measurement.services.measurement_execution_service import (
    MeasurementExecutionService,
)


class _Context(SimpleNamespace):
    modified_frequencies = ExperimentContext.modified_frequencies
    frequency_overrides = ExperimentContext.frequency_overrides


@pytest.fixture
def experiment(monkeypatch):
    """Use the real facade, service, and builder with fake acquisition."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)
    targets = {
        label: SimpleNamespace(
            is_pump=label == "MUX00",
            is_read=label.startswith("R"),
            is_2q=label in ("Q00-Q01", "Q00-CR"),
            frequency=4.1,
            channel=SimpleNamespace(
                port=SimpleNamespace(box_id="box", number=label.removeprefix("R")[:3])
            ),
        )
        for label in (
            "Q00",
            "Q01",
            "RQ00",
            "RQ01",
            "Q00-ef",
            "Q01-ef",
            "Q00-Q01",
            "Q00-CR",
            "MUX00",
        )
    }
    pairs = {"Q00-Q01": ("Q00", "Q01")}

    def resolve_2q_qubits(label):
        if label not in pairs:
            raise ValueError(f"2Q target `{label}` is not registered.")
        return pairs[label]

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
    monkeypatch.setattr(
        MeasurementExecutionService,
        "sampling_period",
        property(lambda _: builder.sampling_period),
    )
    monkeypatch.setattr(measurement, "create_measurement_config", dict)
    monkeypatch.setattr(measurement, "run_measurement", run_measurement)
    monkeypatch.setattr(measurement, "run_sweep_measurement", run_sweep_measurement)
    monkeypatch.setattr(measurement, "run_ndsweep_measurement", run_ndsweep_measurement)
    context = _Context(
        measurement=measurement,
        system_manager=SimpleNamespace(modified_frequencies=lambda _: nullcontext()),
        experiment_system=object(),
        qubit_labels=["Q00", "Q01"],
        reset_schedules={},
        targets=targets,
        resolve_qubit_label=lambda label: label.removeprefix("R").split("-")[0],
        resolve_2q_qubits=resolve_2q_qubits,
    )
    pulse_service = SimpleNamespace(
        readout_duration=2.0, readout_pre_margin=0.0, readout_post_margin=0.0
    )
    service = MeasurementService(
        experiment_context=cast(Any, context), pulse_service=cast(Any, pulse_service)
    )
    exp = object.__new__(Experiment)
    exp.__dict__["_experiment_context"] = context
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
    reset.add("Q00-ef", Arbitrary([0.2]))
    reset.add("Q00-ef", Blank(2.0))
    reset.add("Q00", Blank(4.0))
    return reset


@pytest.mark.parametrize("entrypoint", ["single", "sweep", "nd_sweep"])
def test_reset_prefix_applies_once_and_preserves_readout(
    experiment, reset_schedule, entrypoint
):
    """Each shot inserts the registered reset once, with the original captures and interval."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    reset_schedule.set_frequency("Q00-ef", 4.2)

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
        assert schedule.pulse_schedule.get_sampled_sequence("Q00-ef") == pytest.approx(
            [0.2, 0, 0, 0]
        )
        assert schedule.pulse_schedule.get_frequency("Q00-ef") == 4.1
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


def test_reset_scope_restores_nested_policy_after_exception(experiment, reset_schedule):
    """Inner scopes and explicit overrides restore or bypass the outer policy."""
    experiment.register_reset_schedule("Q00", reset_schedule)

    async def measure_labels(**options):
        shot, _ = await experiment.run_measurement(_body(), **options)
        return shot.pulse_schedule.labels

    def abort_measurement():
        assert "Q00-ef" not in asyncio.run(measure_labels())
        raise RuntimeError("aborted")

    with experiment.use_reset("required"):
        assert "Q00-ef" in asyncio.run(measure_labels())
        with pytest.raises(RuntimeError, match="aborted"), experiment.use_reset("off"):
            abort_measurement()
        assert "Q00-ef" in asyncio.run(measure_labels())
        assert "Q00-ef" not in asyncio.run(measure_labels(reset="off"))
    assert "Q00-ef" not in asyncio.run(measure_labels())


def test_reset_scope_is_local_to_its_experiment(experiment, reset_schedule):
    """The reset scope does not follow a different Experiment instance."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    other = object.__new__(Experiment)
    other.__dict__["_measurement_service"] = MeasurementService(
        experiment_context=experiment.measurement_service.ctx,
        pulse_service=experiment.measurement_service.pulse,
    )

    with experiment.use_reset("required"):
        shot, _ = cast(
            tuple[MeasurementSchedule, object],
            asyncio.run(other.run_measurement(_body())),
        )
    assert "Q00-ef" not in shot.pulse_schedule.labels


def test_reset_policies_are_isolated_between_async_tasks(experiment, reset_schedule):
    """Overlapping tasks on the same Experiment keep their own reset scopes."""
    experiment.register_reset_schedule("Q00", reset_schedule)

    async def measure(policy):
        with experiment.use_reset(policy):
            await asyncio.sleep(0)
            shot, _ = await experiment.run_measurement(_body())
            return "Q00-ef" in shot.pulse_schedule.labels

    async def measure_both():
        return await asyncio.gather(measure("required"), measure("off"))

    assert asyncio.run(measure_both()) == [True, False]


@pytest.fixture
def sync_sweep(experiment, monkeypatch, tmp_path):
    """Record schedules and raw saves at the real synchronous execution boundary."""
    service = experiment.measurement_service
    context = service.ctx
    measurement = context.measurement
    shots = []
    saved = []
    frequency_scopes = []

    @contextmanager
    def modified_frequencies(frequencies):
        if frequencies is not None:
            frequency_scopes.append(frequencies)
        yield

    def execute_sync(*, schedule, config):
        shots.append(schedule)
        return SimpleNamespace(save=saved.append)

    async def run_batch(schedule, *, sweep_values, config, on_point):
        shots.extend(schedule(value) for value in sweep_values)
        return SimpleNamespace(results=[object() for _ in sweep_values])

    signal = SimpleNamespace(kerneled=0.2j)
    for name, value in {
        "measurement_schedule_runner": SimpleNamespace(execute_sync=execute_sync),
        "measurement_config_factory": SimpleNamespace(create=dict),
        "system_manager": SimpleNamespace(rawdata_dir=tmp_path),
        "backend_controller": SimpleNamespace(box_config={}),
        "classifiers": {},
    }.items():
        monkeypatch.setattr(
            MeasurementExecutionService, name, property(lambda _, value=value: value)
        )
    monkeypatch.setattr(measurement, "run_sweep_measurement", run_batch)
    monkeypatch.setattr(
        MeasurementResultConverter,
        "to_measure_result",
        lambda _: SimpleNamespace(data={"Q00": signal}),
    )
    monkeypatch.setattr(
        MeasurementResultConverter,
        "to_multiple_measure_result",
        lambda *_, **__: SimpleNamespace(data={"Q00": [signal]}, mode="avg", config={}),
    )
    context.system_manager.modified_frequencies = modified_frequencies
    context.state_centers = {}
    context.ordered_qubit_labels = list
    context.reset_awg_and_capunits = lambda **_: None
    context.get_rabi_param = lambda _: SimpleNamespace(
        normalize=lambda values: values.imag
    )
    context.config_loader = SimpleNamespace(
        experiment_config={"sweep_execution": "sequential"}
    )
    context.util = SimpleNamespace(
        create_qubit_subgroups=lambda targets: [targets],
        discretize_time_range=lambda values, **_: values,
    )
    service.pulse.validate_rabi_params = lambda _: None
    service.pulse.get_hpi_pulse = lambda _: Arbitrary([0.3])
    service.pulse.get_pulse_for_state = lambda *_: Arbitrary([0.4])
    experiment.__dict__["_characterization_service"] = CharacterizationService(
        experiment_context=context,
        measurement_service=service,
        calibration_service=cast(Any, None),
        pulse_service=service.pulse,
    )
    monkeypatch.setattr(
        fitting,
        "fit_exp_decay",
        lambda **_: FitResult(
            status=FitStatus.SUCCESS,
            data={"tau": 20.0, "tau_err": 1.0, "r2": 0.99},
            figure=cast(Any, object()),
        ),
    )
    return SimpleNamespace(shots=shots, saved=saved, frequency_scopes=frequency_scopes)


@pytest.mark.parametrize("execution", ["sequential", "batch"])
def test_t1_inherits_reset_in_each_sweep_mode(
    experiment, reset_schedule, sync_sweep, execution
):
    """Existing T1 appends one reset per shot and preserves its synchronous result."""
    experiment.measurement_service.ctx.config_loader.experiment_config[
        "sweep_execution"
    ] = execution
    experiment.register_reset_schedule("Q00", reset_schedule)

    async def t1_in_notebook():
        with experiment.use_reset("required"):
            return experiment.t1_experiment("Q00", time_range=[2, 4], plot=False)

    assert asyncio.run(t1_in_notebook()).data["Q00"].t1 == 20.0
    assert len(sync_sweep.shots) == 2
    assert len(sync_sweep.saved) == (2 if execution == "sequential" else 0)
    for shot, capture_start in zip(sync_sweep.shots, (10.0, 12.0), strict=True):
        assert shot.pulse_schedule.get_sampled_sequence("Q00-ef")[0] == pytest.approx(
            0.2
        )
        assert shot.pulse_schedule.get_pulse_ranges(["Q00-ef"])["Q00-ef"] == [range(1)]
        [capture] = shot.capture_schedule.captures
        assert capture.channels == ["RQ00"]
        assert capture.start_time == pytest.approx(capture_start)


def test_sequential_sweep_preserves_preparation_and_checks_scoped_carrier(
    experiment, reset_schedule, sync_sweep
):
    """Outer frequency overrides reach prefix validation without a second hardware scope."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    with experiment.use_reset("required"):
        with pytest.raises(ValueError, match="Q00-ef"):
            experiment.sweep_parameter(
                _body, sweep_range=[0.3], frequencies={"Q00-ef": 4.2}, plot=False
            )
        assert not sync_sweep.shots
        experiment.sweep_parameter(
            _body,
            sweep_range=[0.3],
            initial_states={"Q00": "e"},
            repetitions=2,
            frequencies={"Q00": 4.2},
            plot=False,
        )

    assert sync_sweep.frequency_scopes == [{"Q00-ef": 4.2}, {"Q00": 4.2}]
    [shot] = sync_sweep.shots
    assert shot.pulse_schedule.get_sampled_sequence("Q00") == pytest.approx(
        [0, 0, 0.4, 0.3, 0.3, 0]
    )
    assert shot.pulse_schedule.get_frequency("Q00") == 4.2


def test_sequential_reset_keeps_unrelated_frequency_settings(
    experiment, reset_schedule, sync_sweep
):
    """A temporary setting can include a channel outside the shot."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    with experiment.use_reset("required"):
        experiment.sweep_parameter(
            _body, sweep_range=[0.3], frequencies={"Q01": 4.2}, plot=False
        )

    [shot] = sync_sweep.shots
    assert "Q01" not in shot.pulse_schedule.labels
    assert sync_sweep.frequency_scopes == [{"Q01": 4.2}]


@pytest.mark.parametrize("synchronous", [False, True])
def test_reset_checks_frequency_overrides_from_an_enclosing_scope(
    experiment, reset_schedule, sync_sweep, synchronous
):
    """An enclosing frequency scope cannot detune a registered reset drive."""
    experiment.register_reset_schedule("Q00", reset_schedule)

    def measure():
        if synchronous:
            return experiment.measure(_body())
        return asyncio.run(experiment.run_measurement(_body()))

    with experiment.use_reset("required"):
        with experiment.modified_frequencies({"Q00-ef": 4.2}):
            with pytest.raises(ValueError, match="Q00-ef"):
                measure()
            with experiment.modified_frequencies({"Q00-ef": 4.1}):
                measure()
            with pytest.raises(ValueError, match="Q00-ef"):
                measure()
        measure()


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
    targets["Q00-ef"] = targets["Q01"]

    with pytest.raises(ValueError, match="Q00"):
        asyncio.run(experiment.run_measurement(_body(), reset="required"))


def test_reset_rejects_prebuilt_schedule(experiment):
    """Explicit reset on a completed pulse and capture schedule raises."""
    schedule, _ = asyncio.run(experiment.run_measurement(_body()))
    with pytest.raises(ValueError, match="MeasurementSchedule"):
        asyncio.run(experiment.run_measurement(schedule, reset="auto"))


def test_reset_requires_complete_coverage_for_a_multi_qubit_body(
    experiment, reset_schedule
):
    """Auto skips a partially covered shot and required reports missing qubits."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    body = _body()
    body.add("Q01", Blank(2.0))

    shot, _ = asyncio.run(experiment.run_measurement(body, reset="auto"))
    assert "Q00-ef" not in shot.pulse_schedule.labels
    with pytest.raises(ValueError, match="Q01"):
        asyncio.run(experiment.run_measurement(body, reset="required"))


def test_reset_prefers_exact_group_and_falls_back_after_unregister(
    experiment, reset_schedule
):
    """Removing an exact group restores end-aligned singleton resets."""
    short_reset = PulseSchedule()
    short_reset.add("Q01-ef", Arbitrary([0.4]))
    short_reset.set_frequency("Q01-ef", 3.9)
    pair_reset = PulseSchedule()
    pair_reset.add("Q00-Q01", Arbitrary([0.5]))
    experiment.register_reset_schedule("Q00", reset_schedule)
    experiment.register_reset_schedule(("Q01",), short_reset)
    experiment.register_reset_schedule(("Q01", "Q00"), pair_reset)
    body = _body()
    body.add("Q01", Arbitrary([0.3]))

    exact, _ = asyncio.run(experiment.run_measurement(body, reset="required"))
    experiment.unregister_reset_schedule(("Q00", "Q01"))
    experiment.unregister_reset_schedule(("Q01", "Q00"))
    combined, _ = asyncio.run(experiment.run_measurement(body, reset="required"))

    assert "Q00-ef" not in exact.pulse_schedule.labels
    assert exact.pulse_schedule.get_sampled_sequence("Q00-Q01") == pytest.approx(
        [0.5, 0, 0], abs=1e-12
    )
    assert combined.pulse_schedule.get_sampled_sequence("Q00-ef") == pytest.approx(
        [0.2, 0, 0, 0], abs=1e-12
    )
    assert combined.pulse_schedule.get_sampled_sequence("Q01-ef") == pytest.approx(
        [0, 0.4, 0, 0], abs=1e-12
    )
    assert combined.pulse_schedule.get_sampled_sequence("Q01") == pytest.approx(
        [0, 0, 0.3, 0], abs=1e-12
    )
    assert combined.pulse_schedule.get_frequency("Q01-ef") == pytest.approx(
        3.9, abs=1e-12
    )
    assert (
        [capture.channels for capture in exact.capture_schedule.captures]
        == [capture.channels for capture in combined.capture_schedule.captures]
        == [["RQ00"], ["RQ01"]]
    )


@pytest.mark.parametrize("policy", ["auto", "required"])
def test_reset_rejects_unresolved_two_qubit_target(experiment, policy):
    """Active reset requires both endpoints of a two-qubit target to be known."""
    body = PulseSchedule()
    body.add("Q00-CR", Arbitrary([0.3]))
    with pytest.raises(ValueError, match="Q00-CR"):
        asyncio.run(experiment.run_measurement(body, reset=policy))


def test_two_qubit_channel_counts_both_endpoints(experiment):
    """A shot with only a CR label selects the exact two-qubit reset."""
    reset = PulseSchedule()
    reset.add("Q01-ef", Arbitrary([0.4]))
    experiment.register_reset_schedule(("Q00", "Q01"), reset)
    body = PulseSchedule()
    body.add("Q00-Q01", Arbitrary([0.3]))

    shot, _ = asyncio.run(experiment.run_measurement(body, reset="required"))

    assert shot.pulse_schedule.get_sampled_sequence("Q01-ef")[0] == pytest.approx(
        0.4, abs=1e-12
    )


@pytest.mark.parametrize("entrypoint", ["measure", "execute"])
def test_hardware_initialization_includes_both_qubits_of_a_reset_shot(
    experiment, sync_sweep, monkeypatch, entrypoint
):
    """Hardware initialization includes both endpoints of an active 2Q reset shot."""
    reset = PulseSchedule()
    reset.add("Q01-ef", Arbitrary([0.4]))
    experiment.register_reset_schedule(("Q00", "Q01"), reset)
    body = PulseSchedule()
    body.add("Q00-Q01", Arbitrary([0.3]))
    initialized = []
    monkeypatch.setattr(
        experiment.ctx,
        "reset_awg_and_capunits",
        lambda *, qubits: initialized.append(set(qubits)),
    )

    with experiment.use_reset("required"):
        if entrypoint == "measure":
            experiment.measure(body, reset_awg_and_capunits=True)
        else:
            experiment.execute(
                body, reset_awg_and_capunits=True, final_measurement=True
            )

    assert initialized == [{"Q00", "Q01"}]
    assert len(sync_sweep.shots) == 1


def test_parallel_reset_rejects_shared_physical_port(experiment, reset_schedule):
    """Distinct drive aliases cannot share an output between parallel resets."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    targets = experiment.measurement_service.ctx.targets
    targets["Q01-ef"].channel.port = targets["Q00-ef"].channel.port
    short_reset = PulseSchedule()
    short_reset.add("Q01-ef", Arbitrary([0.4]))
    experiment.register_reset_schedule("Q01", short_reset)
    body = _body()
    body.add("Q01", Blank(2.0))

    with pytest.raises(ValueError, match=r"port.*Q00.*Q01"):
        asyncio.run(experiment.run_measurement(body, reset="auto"))


@pytest.mark.parametrize(
    ("targets", "message"),
    [((), "nonempty"), (("Q00", "Q00"), "distinct"), (("Q00", "Q02"), "Q02")],
)
def test_register_reset_rejects_invalid_qubit_sets(
    experiment, reset_schedule, targets, message
):
    """Every reset registration key contains distinct active qubits."""
    with pytest.raises(ValueError, match=message):
        experiment.register_reset_schedule(targets, reset_schedule)


@pytest.mark.parametrize("label", ["Q01-ef", "Q00-Q01"])
def test_register_reset_rejects_drives_outside_its_qubits(experiment, label):
    """A reset registration cannot drive another qubit."""
    reset = PulseSchedule()
    reset.add(label, Arbitrary([0.4]))
    with pytest.raises(ValueError, match=label):
        experiment.register_reset_schedule("Q00", reset)


def test_reset_reregistration_replaces_only_after_validation(
    experiment, reset_schedule
):
    """Singleton aliases address the same key and a failed overwrite keeps the reset."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    updated = PulseSchedule()
    updated.add("Q00-ef", Arbitrary([0.4]))
    experiment.register_reset_schedule(("Q00",), updated)
    invalid = PulseSchedule()
    invalid.add("Q01-ef", Arbitrary([0.5]))
    with pytest.raises(ValueError, match="Q01-ef"):
        experiment.register_reset_schedule("Q00", invalid)

    shot, _ = asyncio.run(experiment.run_measurement(_body(), reset="required"))

    assert shot.pulse_schedule.get_sampled_sequence("Q00-ef")[0] == pytest.approx(
        0.4, abs=1e-12
    )


@pytest.mark.parametrize("periods", [(1.0,), (2.0, 1.0)])
def test_reset_reregistration_rejects_wrong_sampling_period(
    experiment, reset_schedule, periods
):
    """A reset built on a different or mixed sample grid cannot replace a usable one."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    invalid = PulseSchedule()
    for period in periods:
        invalid.add("Q00-ef", Arbitrary([0.5], sampling_period=period))

    with pytest.raises(ValueError, match=r"Q00-ef.*sampling period"):
        experiment.register_reset_schedule("Q00", invalid)
    shot, _ = asyncio.run(experiment.run_measurement(_body(), reset="required"))

    assert shot.pulse_schedule.get_sampled_sequence("Q00-ef")[0] == pytest.approx(
        0.2, abs=1e-12
    )


def test_reset_rejects_an_override_of_its_carrier(experiment, reset_schedule):
    """An explicit frequency override cannot detune the registered reset drive."""
    experiment.register_reset_schedule("Q00", reset_schedule)
    with pytest.raises(ValueError, match="Q00-ef"):
        asyncio.run(
            experiment.run_measurement(
                _body(), reset="required", frequencies={"Q00-ef": 4.2}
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
            _body(), reset="required", frequencies={"Q00-ef": 4100 * units.MHz}
        )
    )
    assert run.pulse_schedule.get_frequency("Q00-ef") == pytest.approx(4.1, abs=1e-12)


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
