"""Saved reset settings for g0e1 tests."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def save_reset_settings(tmp_path):
    """Write one versioned g0e1 reset entry."""

    def write(target: str, **overrides) -> Path:
        path = tmp_path / "g0e1_reset.yaml"
        settings = {
            "g0e1_frequency_ghz": 5.6,
            "g0e1_amplitude": 1.0,
            "drive_duration_ns": 20,
            "ramp_duration_ns": 4,
            "wait_duration_ns": 6,
            "calibrated_at": "2026-12-11T00:00:00+00:00",
        }
        path.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "system_id": "TEST",
                    "data": {target: settings | overrides},
                }
            ),
            encoding="utf-8",
        )
        return path

    return write
