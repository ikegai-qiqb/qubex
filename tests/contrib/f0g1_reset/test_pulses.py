"""Tests for preparing a calibrated QuEL-3 reset waveform."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from qxpulse import Arbitrary, Waveform

from qubex import contrib
from qubex.backend.quel3 import Quel3BackendController
from qubex.backend.quel3.models import InstrumentConfiguration, InstrumentSpec
from qubex.contrib import experiment as experiment_contrib
from qubex.contrib.experiment.f0g1_reset import prepare_f0g1_reset
from qubex.system import TargetType


@pytest.fixture
def reset_entry():
    """Supply version 1 settings for a two-tone reset."""
    return {
        "f0g1_amplitude": 0.95,
        "f0g1_frequency_ghz": 1.645472,
        "ef_reset_amplitude": 0.0055,
        "ef_reset_frequency_ghz": 3.836944,
        "drive_duration_ns": 4096,
        "ramp_duration_ns": 16,
        "wait_duration_ns": 256,
        "calibrated_at": "2026-12-08T05:00:00Z",
    }


@pytest.fixture
def experiment(monkeypatch):
    """Record deployments and expose the resulting QuEL-3 profiles."""
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 0.4)
    port = SimpleNamespace(box_id="quel3-test", number=16)
    targets: dict[str, Any] = {
        "Q064": SimpleNamespace(channel=SimpleNamespace(port=port))
    }
    instruments: dict[str, InstrumentSpec] = {}
    deployed: list[InstrumentSpec] = []
    backend = object.__new__(Quel3BackendController)
    monkeypatch.setattr(
        backend,
        "get_instrument_configuration",
        lambda: InstrumentConfiguration(instruments=tuple(instruments.values())),
    )

    def register_custom_target(
        *, label, frequency, box_id, port_number, qubit_label, target_type
    ):
        spec = InstrumentSpec(
            alias=label,
            port_id=f"{box_id}:tx_p{port_number:02d}",
            role="TRANSMITTER",
            frequency_range_min_hz=frequency * 1e9 - 1e8,
            frequency_range_max_hz=frequency * 1e9 + 1e8,
        )
        instruments[label] = spec
        targets[label] = SimpleNamespace(
            qubit=qubit_label, type=target_type, channel=SimpleNamespace(port=port)
        )
        deployed.append(spec)

    exp = SimpleNamespace(
        backend_controller=backend,
        config_loader=SimpleNamespace(system_id="144Qv3-quel3"),
        experiment_system=SimpleNamespace(gen_targets=targets),
        ctx=SimpleNamespace(measurement=SimpleNamespace(sampling_period=0.4)),
        is_connected=lambda: True,
        qubit_labels=["Q064"],
        targets=targets,
        register_custom_target=register_custom_target,
    )
    return SimpleNamespace(exp=exp, instruments=instruments, deployed=deployed)


def _write_reset_file(path, entry, **overrides):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {
        "schema_version": 1,
        "system_id": "144Qv3-quel3",
        "data": {"Q064": entry},
    }
    path.write_text(yaml.safe_dump({**document, **overrides}), encoding="utf-8")
    return path


def test_prepare_reset_uses_local_yaml_and_reuses_both_aliases(
    experiment, reset_entry, tmp_path, monkeypatch
):
    """The saved frequencies and timings produce aligned reusable two-tone schedules."""
    monkeypatch.chdir(tmp_path)
    path = _write_reset_file(
        Path(".calibration/144Qv3-quel3/f0g1_reset.yaml"), reset_entry
    )
    original_text = path.read_text()

    schedule = prepare_f0g1_reset(experiment.exp, "Q064")
    second = prepare_f0g1_reset(experiment.exp, "Q064")

    assert schedule is not second
    assert schedule.duration == pytest.approx(4352)
    assert schedule.is_valid()
    assert schedule.labels == ["Q064-f0g1", "Q064-ef-reset"]
    for label, frequency, amplitude in (
        ("Q064-f0g1", 1.645472, 0.95),
        ("Q064-ef-reset", 3.836944, 0.0055),
    ):
        assert schedule.get_frequency(label) == frequency
        assert abs(schedule.get_sampled_sequence(label)[60]) == pytest.approx(amplitude)
        assert not schedule.get_sampled_sequence(label)[10240:].any()
        assert experiment.exp.targets[label].type == TargetType.CTRL_FH
    assert [(spec.alias, spec.port_id) for spec in experiment.deployed] == [
        ("Q064-f0g1", "quel3-test:tx_p16"),
        ("Q064-ef-reset", "quel3-test:tx_p16"),
    ]
    assert path.read_text() == original_text
    schedule.add("Q064", Arbitrary([0.3]))
    assert schedule.get_sampled_sequence("Q064")[-1] == pytest.approx(0.3)
    assert schedule.get_sampled_sequence("Q064").size == 10881


def test_prepare_reset_uses_the_backend_grid(
    experiment, reset_entry, tmp_path, monkeypatch
):
    """The returned schedule keeps the backend's grid even with a different global default."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry)
    monkeypatch.setattr(Waveform, "SAMPLING_PERIOD", 2.0)

    schedule = prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert schedule.length == 10880
    assert {
        sequence.sampling_period for sequence in schedule.get_sequences().values()
    } == {0.4}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ef_reset_amplitude", 0.06),
        ("wait_duration_ns", 256.1),
        ("calibrated_at", "2026-12-08T05:00:00"),
        ("f0g1_frequency_ghz", True),
        ("ramp_duration_ns", 2200),
    ],
)
def test_invalid_saved_settings_fail_before_deployment(
    experiment, reset_entry, tmp_path, key, value
):
    """Malformed pulse parameters leave the instrument configuration untouched."""
    path = _write_reset_file(tmp_path / "shared.yaml", {**reset_entry, key: value})

    with pytest.raises(ValueError, match=key):
        prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert not experiment.deployed


@pytest.mark.parametrize(
    ("key", "value"),
    [("schema_version", 2), ("system_id", "other-system"), ("data", {})],
)
def test_yaml_must_match_the_requested_system_and_qubit(
    experiment, reset_entry, tmp_path, key, value
):
    """A saved entry belongs to one supported schema, system, and qubit."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry, **{key: value})

    with pytest.raises(ValueError, match=r"schema_version|system_id|Q064"):
        prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert not experiment.deployed


def test_reusing_an_instrument_requires_a_matching_port_and_frequency(
    experiment, reset_entry, tmp_path
):
    """A conflicting second alias is reported before the first alias is deployed."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry)
    alias = "Q064-ef-reset"
    spec = InstrumentSpec(
        alias=alias,
        port_id="quel3-test:tx_p04",
        role="TRANSMITTER",
        frequency_range_min_hz=4.0e9,
        frequency_range_max_hz=4.1e9,
    )
    experiment.instruments[alias] = spec

    with pytest.raises(ValueError, match=f"{alias}.*port"):
        prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    experiment.instruments[alias] = spec.model_copy(
        update={"port_id": "quel3-test:tx_p16"}
    )
    with pytest.raises(ValueError, match=f"{alias}.*frequency"):
        prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert not experiment.deployed


def test_reuse_includes_both_frequency_range_endpoints(
    experiment, reset_entry, tmp_path
):
    """Saved GHz values at the range endpoints survive GHz-to-Hz roundoff."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry)
    prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    for alias, key, frequency, bounds in (
        ("Q064-f0g1", "f0g1_frequency_ghz", 1.0000002, (1_000_000_200, 1_100_000_000)),
        (
            "Q064-ef-reset",
            "ef_reset_frequency_ghz",
            4.0000001,
            (3_900_000_000, 4_000_000_100),
        ),
    ):
        experiment.instruments[alias] = experiment.instruments[alias].model_copy(
            update={
                "frequency_range_min_hz": bounds[0],
                "frequency_range_max_hz": bounds[1],
            }
        )
        reset_entry[key] = frequency
    _write_reset_file(path, reset_entry)

    schedule = prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert schedule.get_frequencies() == {
        "Q064-f0g1": 1.0000002,
        "Q064-ef-reset": 4.0000001,
    }
    assert len(experiment.deployed) == 2


def test_prepare_reset_is_exported_from_contrib():
    """Expose the public prepare function through both contrib entry points."""
    assert contrib.prepare_f0g1_reset is prepare_f0g1_reset
    assert experiment_contrib.prepare_f0g1_reset is prepare_f0g1_reset


def test_rejects_alias_owned_by_an_inactive_qubit(experiment, reset_entry, tmp_path):
    """Preflight catches conflicting ownership even for targets outside the active view."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry)
    alias = "Q064-ef-reset"
    targets = experiment.exp.targets
    experiment.exp.experiment_system.gen_targets = {
        **targets,
        alias: SimpleNamespace(qubit="Q000", type=TargetType.CTRL_FH),
    }

    with pytest.raises(ValueError, match=f"{alias}.*conflicts"):
        prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert not experiment.deployed


def test_retry_deploys_only_missing_tone_after_partial_failure(
    experiment, reset_entry, tmp_path, monkeypatch
):
    """The confirmed first tone survives a second-tone deployment failure and retry."""
    path = _write_reset_file(tmp_path / "shared.yaml", reset_entry)
    deploy = experiment.exp.register_custom_target

    def fail_second_tone(**settings):
        if settings["label"] == "Q064-ef-reset":
            raise RuntimeError("ef deployment failed")
        deploy(**settings)

    with monkeypatch.context() as patch:
        patch.setattr(experiment.exp, "register_custom_target", fail_second_tone)
        with pytest.raises(RuntimeError, match="ef deployment failed"):
            prepare_f0g1_reset(experiment.exp, "Q064", path=path)

    assert [spec.alias for spec in experiment.deployed] == ["Q064-f0g1"]
    assert prepare_f0g1_reset(experiment.exp, "Q064", path=path).is_valid()
    assert [spec.alias for spec in experiment.deployed] == [
        "Q064-f0g1",
        "Q064-ef-reset",
    ]
